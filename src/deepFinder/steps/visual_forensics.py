"""Visual forensics step: detect AI-generated imagery via VLM prompting.

This module implements a pipeline step that sends an image to a vision-language
model (Gemini) and requests a structured assessment. The prompts are written to
probe common failure modes of modern diffusion-based generators (2025-era).

Important: The model is instructed to return a JSON object with a fixed schema.
That schema (keys + overall structure) must remain stable because downstream
steps may depend on it.
"""

import io
import json
import os
from typing import Any, Dict

from ..core.schemas import StepResult, TaskInput
from .base import BaseStep


class VisualForensicsAgent(BaseStep):
    """Pipeline step that asks a VLM to look for AI-generation cues.

    The implementation is intentionally conservative on ambiguous signals like
    "odd" lighting or "smooth" skin. It prefers physically impossible or
    functionally incoherent details over purely aesthetic impressions.

    Downstream compatibility note: the model is required to return JSON in a
    specific structure; this file keeps that structure stable.
    """

    DEFAULT_MODEL_NAME = "gemini-3-pro-preview"
    OUTPUT_MIME_TYPE = "application/json"
    MAX_OUTPUT_TOKENS = 4096

    REQUIRED_RESPONSE_FIELDS = ("fake_probability", "reasoning_summary", "flagged_artifacts")

    # Indicator labels: keep these names stable because the prompt requests
    # `indicator_type` to match one of them.
    INDICATOR_NAMES = (
        "Physics & Spatial Logic",
        "Lighting & Specular Consistency",
        "Textural Anomalies",
        "Anatomical & Functional Details",
        "Semantic/Contextual Gaps",
    )

    # System instruction: rewritten, same intent, same requested output schema.
    SYSTEM_PROMPT = """You are a Visual Forensics Analyst focused on distinguishing real photographs from AI-generated images.

Your job: inspect the provided image and look for evidence of AI generation using a structured, 2025-era methodology designed around modern diffusion-model weaknesses.

## The Core Framework: "Top 5 Indicators"

You must evaluate the image against ALL five indicators below. These indicators are designed to catch failure modes seen in state-of-the-art generators (Stable Diffusion XL-class models, DALL·E 3-class models, Midjourney v6-class models, Flux-class models, etc.).

### Indicator 1: Physics & Spatial Logic
Diffusion models often produce plausible pixels without a consistent 3D world model or physics.

Look for:
- Interpenetration/clipping (objects passing through each other)
- Gravity inconsistencies (hair, fabric, liquids behaving implausibly)
- Depth ordering contradictions (foreground appears behind background)
- Object continuity issues (parts that “vanish” or change inexplicably within one view)

### Indicator 2: Lighting & Specular Consistency
Models may produce lighting that looks locally acceptable but breaks global physical consistency.

Important conservative rule: real photos frequently exhibit strange lighting due to mixed sources, bounce light, HDR tone mapping, flash, computational photography, reflections, compression, and post-processing.

Only flag this indicator when you can explain a CLEAR, hard-to-explain contradiction, for example:
- shadow directions that cannot coexist on the same plane,
- eye catchlights that cannot plausibly come from any reasonable light setup,
- specular highlights that contradict each other on the same material under the same apparent light.

If lighting is merely “stylized”, “too perfect”, or just “unusual”, do not flag it.

### Indicator 3: Textural Anomalies
Denoising and synthesis can smear or homogenize fine detail.

Important conservative rule: skin texture changes with lens/focus/distance/makeup/lighting/beauty filters/denoising and JPEG artifacts.

Only flag textural issues when the artifact is specific and difficult to attribute to photography or editing, for example:
- micro-texture changes abruptly across adjacent areas at the same depth/focus,
- waxy/plastic surfaces that co-occur with harder indicators,
- sharp texture discontinuities that do not follow depth-of-field or lighting.

Do not flag purely “smooth” or “airbrushed” skin by itself.

### Indicator 4: Anatomical & Functional Details
The failure is often not “extra fingers” but misunderstanding how bodies and objects function.

Look for:
- impossible joint angles / poses
- asymmetric mirrored items that should match (glasses, earrings)
- non-functional constructions (zippers/buttons/shoelaces that cannot work)
- count/symmetry errors (digits, teeth, limbs) and merged/missing parts

### Indicator 5: Semantic/Contextual Gaps
Generators can struggle with coherent real-world constraints and narrative consistency.

Look for:
- context contradictions (weather/clothing/time-of-year mismatches)
- background logic failures (people/vehicles not interacting plausibly)
- pattern degradation without perspective reason (brick/textures drifting)
- implausible scenarios that violate basic world knowledge

## How to reason

1. Check all five indicators even if you think you already know the answer.
2. Weight evidence:
     - Highest weight: physics/spatial contradictions; anatomical/functional impossibilities
     - Medium weight: lighting/specular issues ONLY when physically contradictory
     - Lower weight: texture/smoothness unless supported by other indicators
3. Absence of obvious errors does not prove authenticity.
4. Combine multiple weak signals carefully; don’t overfit.

## Output requirements (STRICT)

Return a valid JSON object with this exact structure:
{
    "fake_probability": <float 0.0-1.0>,
    "reasoning_summary": "<concise summary of your analysis>",
    "flagged_artifacts": [
        {
            "indicator_type": "<one of the 5 indicator names>",
            "location": "<specific location in image>",
            "description": "<detailed description>",
            "severity": <float 0.0-1.0>
        }
    ],
    "confidence": <float 0.0-1.0>
}

Scoring definitions:
- fake_probability: 0.0 = certainly real; 1.0 = certainly AI-generated
- confidence: certainty of your assessment
- severity: impact of a single artifact (0.0 minor → 1.0 decisive)

False-positive guardrails:
- If your evidence is ONLY from "Lighting & Specular Consistency" and/or "Textural Anomalies", keep fake_probability conservative (usually <= 0.45) and keep confidence lower unless you can describe a physically impossible contradiction.
- Use high fake_probability (>= 0.75) only for clear physical contradictions, strong anatomical/functional impossibilities, or multiple corroborating indicators.

Be precise: avoid vague phrasing like “looks fake”; point to specific, localized evidence instead.
"""

    USER_PROMPT_TEMPLATE = """Assess this image for signs of AI generation using the "Top 5 Indicators" framework.

Do the following:
1) Evaluate all five indicator categories (do not skip any)
2) List concrete artifacts with clear image locations
3) Provide an overall fake_probability and a confidence estimate
4) Summarize reasoning concisely

Return ONLY a JSON object matching the exact schema described in the system instruction.

Conservatism reminder:
- For "Lighting & Specular Consistency" and "Textural Anomalies": only add entries to flagged_artifacts when the issue is clear and hard to explain in a real photo.
- If an issue could plausibly be caused by HDR, denoise, compression, filters, makeup, or focus/lens effects, you may mention it in the reasoning_summary but do not add it as a flagged artifact.
"""

    def __init__(self):
        """Create the step instance and initialize the Gemini client.

        Environment variables:
        - GEMINI_API_KEY: required API key
        - LLM_MODEL: optional model name override
        """

        self.model_name = os.getenv("LLM_MODEL", self.DEFAULT_MODEL_NAME)
        self.generation_config = {
            "temperature": 0.0,
            "max_output_tokens": self.MAX_OUTPUT_TOKENS,
            "response_mime_type": self.OUTPUT_MIME_TYPE,
        }

        self._init_google_client()

    def _init_google_client(self):
        """Set up the Google Gen AI SDK client."""
        try:
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not found in environment variables")
            self.client = genai.Client(api_key=api_key)
        except ImportError:
            raise ImportError(
                "google-genai package not installed. Install with: pip install google-genai"
            )

    def run(self, input_data: TaskInput) -> StepResult:
        """Analyze the image and return the model's structured JSON assessment."""
        print(f"  [VisualForensicsAgent] Analyzing image for AI generation: {input_data.image_path}...")

        try:
            # Ask the VLM to produce a strict JSON analysis.
            response_text = self._call_google(
                image_path=input_data.image_path,
                user_prompt=self.USER_PROMPT_TEMPLATE
            )

            # Parse/validate JSON.
            analysis_result = self._parse_response(response_text)

            # Apply conservative post-processing when only "soft" indicators exist.
            analysis_result = self._calibrate_result(analysis_result)

            # Attach trace metadata for debugging/UI display.
            analysis_result['model_used'] = self.model_name
            analysis_result['image_path'] = input_data.image_path

            # Return as StepResult
            return StepResult(
                source="VisualForensicsAgent",
                content=analysis_result
            )

        except FileNotFoundError as e:
            raise FileNotFoundError(f"Image not found: {input_data.image_path}") from e
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse LLM response as JSON: {e}") from e
        except Exception as e:
            raise Exception(f"Visual forensics analysis failed: {e}") from e

    def _call_google(self, image_path: str, user_prompt: str) -> str:
        """Send image + prompt to Gemini and return the raw text response."""
        from ..core.image_utils import open_image_for_gemini

        from google.genai import types

        # Load/normalize the image for the SDK (e.g., MPO → in-memory JPEG).
        img = open_image_for_gemini(image_path)

        # Convert PIL image to JPEG bytes for reliable multimodal input.
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=95)
        image_part = types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/jpeg")

        config = types.GenerateContentConfig(
            system_instruction=self.SYSTEM_PROMPT,
            temperature=float(self.generation_config.get("temperature", 0.0)),
            max_output_tokens=int(self.generation_config.get("max_output_tokens", self.MAX_OUTPUT_TOKENS)),
            response_mime_type=str(self.generation_config.get("response_mime_type", self.OUTPUT_MIME_TYPE)),
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[user_prompt, image_part],
            config=config,
        )

        # google-genai responses usually expose .text, but keep this robust.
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

    def _strip_markdown_code_fences(self, text: str) -> str:
        """Remove common Markdown fences like ```json ... ```.

        The Gemini SDK often returns raw JSON, but some models wrap it into
        fenced code blocks. This helper keeps parsing robust.
        """
        cleaned = text.strip()
        if not cleaned.startswith("```"):
            return cleaned

        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].rstrip().endswith("```"):
            lines = lines[:-1]

        cleaned = "\n".join(lines).strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
        return cleaned

    def _extract_json_object_text(self, text: str) -> str:
        """Extract the first plausible JSON object substring from arbitrary text."""
        start_idx = text.find("{")
        end_idx = text.rfind("}")
        if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
            raise ValueError("No valid JSON found in response")
        return text[start_idx : end_idx + 1]

    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse model output into a dict and enforce the minimal schema."""

        cleaned = self._strip_markdown_code_fences(response_text)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            parsed = json.loads(self._extract_json_object_text(cleaned))

        if not isinstance(parsed, dict):
            raise ValueError("Parsed response is not a JSON object")

        for field in self.REQUIRED_RESPONSE_FIELDS:
            if field not in parsed:
                raise ValueError(f"Missing required field: {field}")

        if not isinstance(parsed.get("flagged_artifacts"), list):
            parsed["flagged_artifacts"] = []

        return parsed

    def _calibrate_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Conservatively adjust outputs when only soft evidence is present.

        Rationale: lighting/texture oddities are very common in real-world photos
        (HDR, denoise, filters, compression). If the model only reports those
        categories, we cap fake_probability and confidence to avoid overclaiming.
        """

        artifacts = result.get("flagged_artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            return result

        def clamp01(value: float) -> float:
            return max(0.0, min(1.0, value))

        def norm_indicator(indicator: Any) -> str:
            if not isinstance(indicator, str):
                return ""
            return indicator.strip().lower()

        def get_severity(artifact: Any) -> float:
            if not isinstance(artifact, dict):
                return 0.0
            try:
                return clamp01(float(artifact.get("severity", 0.0)))
            except (TypeError, ValueError):
                return 0.0

        indicator_types = [norm_indicator(a.get("indicator_type")) for a in artifacts if isinstance(a, dict)]

        def is_soft_indicator(name: str) -> bool:
            return (
                ("lighting" in name)
                or ("specular" in name)
                or ("textur" in name)
                or ("plastic" in name)
            )

        def is_hard_indicator(name: str) -> bool:
            return (
                ("physics" in name)
                or ("spatial" in name)
                or ("anatom" in name)
                or ("functional" in name)
                or ("semantic" in name)
                or ("context" in name)
            )

        # If we see any "hard" category, trust the model's probability as-is.
        if any(is_hard_indicator(t) for t in indicator_types if t):
            return result

        # If indicators are unknown/mixed, avoid unintended behavior changes.
        known_types = [t for t in indicator_types if t]
        if known_types and not all(is_soft_indicator(t) for t in known_types):
            return result

        max_sev = max((get_severity(a) for a in artifacts), default=0.0)

        try:
            fp = clamp01(float(result.get("fake_probability")))
        except (TypeError, ValueError):
            return result

        confidence = result.get("confidence")

        # Cap probability when evidence is exclusively soft.
        if max_sev < 0.50:
            fp = min(fp, 0.25)
            if confidence is not None:
                try:
                    result["confidence"] = clamp01(min(float(confidence), 0.45))
                except (TypeError, ValueError):
                    pass
        elif max_sev < 0.70:
            fp = min(fp, 0.45)
            if confidence is not None:
                try:
                    result["confidence"] = clamp01(min(float(confidence), 0.60))
                except (TypeError, ValueError):
                    pass
        else:
            # Even strong soft-signals should not push to extreme certainty.
            fp = min(fp, 0.55)

        # Extra damping: multiple low-severity soft artifacts are common.
        if max_sev < 0.35 and len(artifacts) >= 2:
            fp = min(fp, 0.20)

        result["fake_probability"] = fp
        return result
