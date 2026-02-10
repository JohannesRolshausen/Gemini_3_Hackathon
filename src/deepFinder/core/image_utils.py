import io
from typing import Optional


def _flatten_to_rgb(img):
    from PIL import Image

    if img.mode == "RGB":
        return img

    has_alpha = (
        img.mode in ("RGBA", "LA")
        or (img.mode == "P" and "transparency" in getattr(img, "info", {}))
    )
    if not has_alpha:
        return img.convert("RGB")

    rgba = img.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    background.alpha_composite(rgba)
    return background.convert("RGB")


def normalize_pil_image_for_gemini(img, *, output_format: str = "JPEG", quality: int = 95):
    """
    Normalize a PIL image to a Gemini-friendly format.

    Some formats like MPO end up being sent as image/mpo which the Gemini API rejects.
    This function converts unsupported formats to a JPEG PIL image (in-memory).
    """
    from PIL import Image

    fmt = (getattr(img, "format", None) or "").upper()
    if fmt in {"JPEG", "PNG", "WEBP"}:
        return img

    buffer = io.BytesIO()
    rgb = _flatten_to_rgb(img)
    rgb.save(buffer, format=output_format, quality=quality)
    buffer.seek(0)

    converted = Image.open(buffer)
    converted.load()
    # Keep the buffer alive for the lifetime of the PIL image object.
    converted.info["_deepfinder_buffer"] = buffer
    return converted


def open_image_for_gemini(image_path: str, *, quality: int = 95):
    """
    Open an image from disk and normalize it for Gemini (handles MPO, etc.).
    """
    from PIL import Image, ImageOps

    img = Image.open(image_path)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    # Ensure first frame for multi-picture formats (e.g. MPO) / animations.
    try:
        img.seek(0)
    except Exception:
        pass

    img.load()
    return normalize_pil_image_for_gemini(img, quality=quality)
