import base64
import os
import urllib.parse

import requests
from google import genai

from ..core.schemas import StepResult, TaskInput
from .base import BaseStep


def _host_from_url(url: str) -> str:
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.netloc or "Unknown source"
    except Exception:
        return "Unknown source"


def _normalized_host(url: str) -> str:
    """Return a lowercased host without common prefixes."""
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def _is_youtube_url(url: str) -> bool:
    host = _normalized_host(url)
    # Filter YouTube video pages and short links; those are typically not useful as provenance.
    return host in {
        "youtube.com",
        "m.youtube.com",
        "youtu.be",
        "music.youtube.com",
    }


def _read_image_bytes_for_vision(image_path: str) -> bytes:
    """Reads local image bytes. Converts WEBP to PNG if Pillow is available.

    Cloud Vision generally supports common formats, but WEBP support can vary.
    Converting locally keeps the request purely within Cloud Vision (no hosting uploads).
    """
    _, ext = os.path.splitext(image_path)
    ext = (ext or "").lower()

    if ext == ".webp":
        try:
            import io

            from PIL import Image

            img = Image.open(image_path)
            if img.mode == "RGBA":
                rgb_img = Image.new("RGB", img.size, (255, 255, 255))
                rgb_img.paste(img, mask=img.split()[3])
                img = rgb_img
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception:
            # Fall back to raw bytes if conversion fails.
            pass

    with open(image_path, "rb") as f:
        return f.read()


def reverse_image_search(
    image_input: str,
    api_key: str | None = None,
    *,
    exclude_youtube: bool = True,
) -> dict:
    """Perform a reverse image search-like lookup via Google Cloud Vision Web Detection.

    This replaces the previous SerpAPI + Imgur workflow. The API key is read from
    the env var `CLOUD_VISION_API_KEY` unless passed explicitly.

    Args:
        image_input: URL of the image or path to a local image file
        api_key: Google Cloud Vision API key. If None, uses CLOUD_VISION_API_KEY.

    Returns:
        Dict containing (at least) `image_results` compatible with the existing pipeline.
    """
    if api_key is None:
        api_key = os.getenv("CLOUD_VISION_API_KEY")
    if not api_key:
        raise ValueError(
            "Cloud Vision API key not provided. Set CLOUD_VISION_API_KEY environment variable or pass api_key."
        )

    # Vision API endpoint
    endpoint = f"https://vision.googleapis.com/v1/images:annotate?key={api_key}"

    # Build image payload: either `content` (base64) for local file or `source.imageUri` for URL.
    image_payload: dict
    if os.path.isfile(image_input):
        image_bytes = _read_image_bytes_for_vision(image_input)
        image_payload = {"content": base64.b64encode(image_bytes).decode("utf-8")}
    else:
        image_payload = {"source": {"imageUri": image_input}}

    body = {
        "requests": [
            {
                "image": image_payload,
                "features": [
                    {
                        "type": "WEB_DETECTION",
                        # A bit higher than default to get enough pages/results.
                        "maxResults": 20,
                    }
                ],
            }
        ]
    }

    response = requests.post(endpoint, json=body, timeout=30)
    if response.status_code != 200:
        raise Exception(
            f"Cloud Vision request failed: {response.status_code} - {response.text}"
        )

    payload = response.json() or {}
    responses = payload.get("responses", [])
    first = responses[0] if responses else {}

    if "error" in first:
        err = first.get("error", {})
        raise Exception(f"Cloud Vision error: {err.get('message', err)}")

    web_detection = first.get("webDetection", {})
    pages = web_detection.get("pagesWithMatchingImages", [])
    visually_similar = web_detection.get("visuallySimilarImages", [])
    full = web_detection.get("fullMatchingImages", [])
    partial = web_detection.get("partialMatchingImages", [])
    entities = web_detection.get("webEntities", [])
    best_guess_labels = web_detection.get("bestGuessLabels", [])

    image_results: list[dict] = []
    for page in pages:
        url = page.get("url")
        if not url:
            continue
        if exclude_youtube and _is_youtube_url(url):
            continue
        image_results.append(
            {
                "title": page.get("pageTitle") or "No title",
                "link": url,
                "source": _host_from_url(url),
            }
        )

    # Fallback: if pages are empty, use matching image URLs.
    if not image_results:
        for img in visually_similar:
            url = img.get("url")
            if not url:
                continue
            if exclude_youtube and _is_youtube_url(url):
                continue
            image_results.append(
                {
                    "title": "Visually similar image",
                    "link": url,
                    "source": _host_from_url(url),
                }
            )

    # Fallback: if still empty, use full/partial matching image URLs.
    if not image_results:
        for img in full + partial:
            url = img.get("url")
            if not url:
                continue
            if exclude_youtube and _is_youtube_url(url):
                continue
            image_results.append(
                {
                    "title": "Matching image",
                    "link": url,
                    "source": _host_from_url(url),
                }
            )

    # Preserve the raw Vision response for debugging/inspection.
    return {
        "image_results": image_results,
        "best_guess_labels": [
            {
                "label": l.get("label"),
                "language_code": l.get("languageCode"),
            }
            for l in best_guess_labels
        ],
        "visually_similar_images": [
            {
                "url": i.get("url"),
            }
            for i in visually_similar
            if i.get("url") and not (exclude_youtube and _is_youtube_url(i.get("url")))
        ],
        "web_entities": [
            {
                "description": e.get("description"),
                "score": e.get("score"),
                "entity_id": e.get("entityId"),
            }
            for e in entities
        ],
        "raw": payload,
    }


def query_gemini_with_search_results(search_results, prompt_template=None, gemini_api_key=None, model_name="gemini-3-pro-preview"):
    """
    Query Gemini API with reverse image search results.

    Args:
        search_results: Dictionary from reverse_image_search() containing image_results
        prompt_template: Custom prompt template. If None, uses a default template.
                         The template should include {search_results} placeholder.
        gemini_api_key: Gemini API key.
        model_name: Name of the Gemini model to use (default: "gemini-3-pro-preview")

    Returns:
        Response text from Gemini API
    """
    # Get API key from parameter or environment variable
    if gemini_api_key is None:
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if gemini_api_key is None:
            raise ValueError("Gemini API key not provided. Set GEMINI_API_KEY environment variable or pass gemini_api_key parameter.")

    # Create Gemini client
    client = genai.Client(api_key=gemini_api_key)

    # Extract image/page results from search results
    image_results = search_results.get("image_results", [])
    best_guess_labels = search_results.get("best_guess_labels", [])
    web_entities = search_results.get("web_entities", [])
    visually_similar = search_results.get("visually_similar_images", [])

    parts: list[str] = []
    if image_results:
        formatted_results = []
        for i, result in enumerate(image_results, 1):
            title = result.get("title", "No title")
            link = result.get("link", "No link")
            source = result.get("source", "Unknown source")
            formatted_results.append(
                f"{i}. Title: {title}\n   Source: {source}\n   Link: {link}"
            )
        parts.append("Matches / Results:\n" + "\n\n".join(formatted_results))

    if best_guess_labels:
        labels_text = ", ".join(
            [l.get("label") for l in best_guess_labels if l.get("label")]
        )
        if labels_text:
            parts.append("Best guess labels:\n" + labels_text)

    if web_entities:
        top_entities = []
        for e in sorted(web_entities, key=lambda x: x.get("score") or 0, reverse=True)[:10]:
            desc = e.get("description") or "(no description)"
            score = e.get("score")
            top_entities.append(f"- {desc} (score={score})")
        if top_entities:
            parts.append("Top web entities:\n" + "\n".join(top_entities))

    if visually_similar:
        urls = [v.get("url") for v in visually_similar if v.get("url")]
        if urls:
            parts.append(
                "Visually similar image URLs (may not be source pages):\n"
                + "\n".join(urls[:10])
            )

    if not parts:
        raise ValueError(
            "Cloud Vision returned no usable web detection results (no matches, labels, or entities)."
        )

    search_results_text = "\n\n".join(parts)

    # Use default prompt template if none provided
    if prompt_template is None:
        prompt_template = """Based on the following reverse image search / web-detection evidence, assess whether the uploaded image is likely a deepfake.

{search_results}

CRITICAL INSTRUCTIONS:
- You MUST base your assessment ONLY on the provided search results, links, labels, and entities above.
- DO NOT make temporal judgments (e.g., "this event hasn't happened yet" or "this date is in the future").
- DO NOT flag an image as a deepfake based on temporal plausibility or date-related reasoning.
- Only flag as a deepfake if the search results themselves provide evidence of manipulation, such as:
  * Multiple sources explicitly identifying it as AI-generated, deepfake, or manipulated
  * Evidence of the image being created by known AI tools or deepfake software
  * Reports or articles discussing this specific image as fake
- If the search results show legitimate sources hosting the image without manipulation claims, the image is likely real.
- If the evidence is insufficient to determine manipulation, state that clearly and do NOT default to calling it a deepfake.
- Browse the web and actually visit the links to verify what they say about the image.

Analysis:"""

    # Format the prompt with search results
    prompt = prompt_template.format(search_results=search_results_text)

    # Generate response from Gemini
    response = client.models.generate_content(
        model=model_name,
        contents=[prompt]
    )

    return response.text


class ReverseImageSearch(BaseStep):
    def run(self, input_data: TaskInput) -> StepResult:
        # PUT YOUR LOGIC IN HERE
        print(f"  [Tool3] Performing reverse image search on {input_data.image_path}...")
        
        try:
            # Perform reverse image search
            search_results = reverse_image_search(input_data.image_path)
            
            if "image_results" in search_results:
                image_results = search_results["image_results"]
                print(f"  Found {len(image_results)} image results")
                
                # Query Gemini with the search results
                try:
                    gemini_response = query_gemini_with_search_results(search_results)
                    
                    return StepResult(
                        source="ReverseImageSearch",
                        content={
                            "num_results": len(image_results),
                            "analysis": gemini_response,
                            "top_results": [
                                {
                                    "title": img.get('title', 'No title'),
                                    "link": img.get('link', 'No link'),
                                    "source": img.get('source', 'Unknown source')
                                }
                                for img in image_results[:5]
                            ]
                            ,
                            "best_guess_labels": search_results.get("best_guess_labels", [])[:5],
                            "web_entities": search_results.get("web_entities", [])[:10],
                        }
                    )
                except ValueError as e:
                    return StepResult(
                        source="ReverseImageSearch",
                        content={
                            "error": str(e),
                            "num_results": len(image_results)
                        }
                    )
                except Exception as e:
                    return StepResult(
                        source="ReverseImageSearch",
                        content={
                            "error": f"Error calling Gemini API: {str(e)}",
                            "num_results": len(image_results)
                        }
                    )
            else:
                return StepResult(
                    source="ReverseImageSearch",
                    content={
                        "error": "No image results found",
                        "available_keys": list(search_results.keys())
                    }
                )
        except Exception as e:
            return StepResult(
                source="ReverseImageSearch",
                content={
                    "error": f"Error performing reverse image search: {str(e)}"
                }
            )


if __name__ == "__main__":
    image_url = "real.webp"

    results = reverse_image_search(image_url)

    if "image_results" in results:
        image_results = results["image_results"]
        print(f"Found {len(image_results)} image results")
        print("\nResults:")
        for i, img in enumerate(image_results[:5], 1):  # Show first 5
            print(f"{i}. {img.get('title', 'No title')} - {img.get('link', 'No link')}")
        
        # Query Gemini with the search results
        print("\n" + "="*50)
        print("Querying Gemini API...")
        print("="*50 + "\n")
        try:
            gemini_response = query_gemini_with_search_results(results)
            print("Gemini Analysis:")
            print("-" * 50)
            print(gemini_response)
        except ValueError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Error calling Gemini API: {e}")
    else:
        print("No image results found")
        print(f"Available keys: {results.keys()}")
