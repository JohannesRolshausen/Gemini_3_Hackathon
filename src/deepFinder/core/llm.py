import io
import json
import os
from typing import Any, List, Optional

from google import genai
from google.genai import types
from dotenv import load_dotenv

from .image_utils import normalize_pil_image_for_gemini
from .schemas import AggregatedContext

load_dotenv()


def _get_api_key() -> Optional[str]:
    return os.getenv("GEMINI_API_KEY")


def _response_to_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text

    candidates = getattr(response, "candidates", None)
    if candidates:
        try:
            parts = candidates[0].content.parts
            joined = "".join(getattr(p, "text", "") for p in parts if getattr(p, "text", None))
            if joined.strip():
                return joined
        except Exception:
            pass

    raise ValueError("Gemini response did not contain any text")


def _pil_image_to_jpeg_part(img: Any) -> Any:
    try:
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=95)
        return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/jpeg")
    except Exception:
        return img

def query_llm(prompt: str, images: Optional[List[Any]] = None) -> str:
    """
    Generic function to query the Gemini API with a given prompt and optional images.
    """
    api_key = _get_api_key()
    if not api_key:
        return "Error: GEMINI_API_KEY not found in environment variables."

    client = genai.Client(api_key=api_key)
    model_name = os.getenv("LLM_MODEL", "gemini-3-pro-preview")

    try:
        content = [prompt]
        if images:
            normalized_images: List[Any] = []
            for img in images:
                if img is None:
                    continue
                try:
                    normalized = normalize_pil_image_for_gemini(img)
                    normalized_images.append(_pil_image_to_jpeg_part(normalized))
                except Exception:
                    normalized_images.append(img)
            content.extend(normalized_images)

        config = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=2048,
        )
        response = client.models.generate_content(
            model=model_name,
            contents=content,
            config=config,
        )
        return _response_to_text(response)
    except Exception as e:
        return f"Error calling Gemini API: {e}"

def call_llm(context: AggregatedContext) -> str:
    """
    Calls the Gemini API to analyze the context and return a deepfake probability and explanation.
    """
    # By default, do NOT include SynthIDDetection in the final model prompt.
    # The current implementation is heuristic / placeholder and can bias the final decision.
    # Opt-in via env var to re-enable if/when a verified detector is implemented.
    include_synthid = os.getenv("INCLUDE_SYNTHID_IN_FINAL", "0").strip().lower() in {"1", "true", "yes"}

    context_dict = context.model_dump()
    if not include_synthid:
        context_dict["results"] = [
            r for r in context_dict.get("results", [])
            if isinstance(r, dict) and r.get("source") != "SynthIDDetection"
        ]

    context_json = json.dumps(context_dict, indent=2)
    
    # Try to load the image
    image_path = context.task_input.image_path
    img = None
    try:
        if image_path:
            from PIL import Image

            img = Image.open(image_path)
    except Exception as e:
        print(f"Warning: Could not load image for final judgment: {e}")

    prompt = f"""
    You are a world-class Digital Forensics Expert and Deepfake Detection System.
    
    Your task is to synthesize the results from various forensic tools to determine the probability that the content is AI-generated (a deepfake).
    
    ### Input Data
    - **Visual Evidence**: The attached image (for reference only).
    - **Forensic Tool Results**:
    {context_json}
    
    ### CRITICAL INSTRUCTIONS
    1. **TRUST THE TOOL RESULTS**: Your primary job is to synthesize what the tools found, NOT to make independent judgments.
    2. **DO NOT MAKE TEMPORAL JUDGMENTS**: 
       - DO NOT flag images as fake based on dates, future events, or temporal plausibility.
       - DO NOT use "this event hasn't happened yet" or "this date is in the future" as evidence.
       - The ReverseImageSearch tool provides context about where the image appears online - use it for provenance, NOT for temporal reasoning.
    3. **TOOL WEIGHTING**:
       - `VisualForensicsAgent`: High-signal tool. If it reports low fake probability (<20%), trust this strongly.
         - `SynthIDDetection`: Experimental. Do not assume it ran. Only use it if it is present in the tool results AND clearly marked as verified.
       - `JudgeSystem`: Provides a debate conclusion. If it concludes "Real", this is strong evidence.
       - `ReverseImageSearch`: Provides provenance context. If it finds the image on legitimate sources without manipulation claims, this supports authenticity. DO NOT use it for temporal reasoning.
       - `AIMetadataAnalyzer`: If it finds no AI metadata, this supports authenticity.
    4. **SYNTHESIS RULES**:
       - If MULTIPLE tools indicate the image is real (e.g., VisualForensics low probability, JudgeSystem says "Real", no AI metadata, legitimate sources found), the image is LIKELY REAL.
       - Only flag as fake if tools provide EXPLICIT evidence of manipulation (e.g., VisualForensics finds high fake probability, SynthID detects watermark, JudgeSystem concludes "Fake").
       - If tools are mixed, weigh the high-signal tools (VisualForensics, SynthID) more heavily.
       - DO NOT override tool results with your own visual analysis unless tools explicitly contradict each other.
    5. **Determine Probability**: Assign a score from 0 to 100 (0 = Definitely Real, 100 = Definitely Fake) based PRIMARILY on tool results.
    6. **Explain**: Provide a clear explanation citing SPECIFIC tool findings. Do NOT cite temporal anomalies or date-based reasoning.
    
    ### Output Format
    Return a valid JSON object with EXACTLY this structure:
    {{
        "probability_score": <int between 0 and 100>,
        "explanation": "<string explanation>"
    }}
    Do not include markdown formatting like ```json.
    """

    response_text = query_llm(prompt, images=[img] if img else None)
    
    # Clean up potential markdown code blocks
    cleaned_response = response_text.replace("```json", "").replace("```", "").strip()
    return cleaned_response
