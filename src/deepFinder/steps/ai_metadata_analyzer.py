import json
import os
from typing import Any, Dict, Optional

from ..core.schemas import StepResult, TaskInput
from .base import BaseStep


# Soft dependency check: sd-parsers + Pillow
try:
    from sd_parsers import ParserManager, Eagerness  # type: ignore
    from PIL import Image, ExifTags  # type: ignore

    SD_PARSERS_AVAILABLE = True
except Exception:
    ParserManager = None  # type: ignore
    Eagerness = None  # type: ignore
    Image = None  # type: ignore
    ExifTags = None  # type: ignore

    SD_PARSERS_AVAILABLE = False


class AIMetadataAnalyzer(BaseStep):
    """Extracts AI-generation and classic file/EXIF metadata from an image.

    - AI metadata: via `sd_parsers` (Stable Diffusion style prompts/params)
    - Classic metadata: via Pillow (EXIF, PNG text chunks) and filesystem stats

    The step is intentionally fault-tolerant and returns structured error payloads
    in `StepResult.content` rather than raising, to avoid crashing the pipeline.
    """

    def __init__(self):
        if not SD_PARSERS_AVAILABLE:
            print(
                "  [AIMetadataAnalyzer] Warning: Optional dependencies missing: "
                "sd-parsers and/or Pillow. Step will return dependency_missing."
            )
            self.parser_manager = None
            return

        # Initialize sd-parsers manager with DEFAULT eagerness (balanced)
        self.parser_manager = None
        try:
            # Common signature in sd-parsers
            self.parser_manager = ParserManager(eagerness=Eagerness.DEFAULT)  # type: ignore
        except Exception:
            try:
                # Fallback if signature differs
                self.parser_manager = ParserManager(Eagerness.DEFAULT)  # type: ignore
            except Exception:
                self.parser_manager = ParserManager()  # type: ignore

    def run(self, input_data: TaskInput) -> StepResult:
        image_path = input_data.image_path
        print(f"  [AIMetadataAnalyzer] Extracting metadata: {image_path}...")

        analysis_type = "metadata_extraction"

        if not SD_PARSERS_AVAILABLE:
            return StepResult(
                source="AIMetadataAnalyzer",
                content={
                    "status": "error",
                    "analysis_type": analysis_type,
                    "error_type": "dependency_missing",
                    "message": "Missing optional dependencies: install sd-parsers and Pillow to enable AIMetadataAnalyzer.",
                    "sd_parsers_report": {
                        "metadata_found": False,
                        "generator": None,
                        "prompts": {"positive": None, "negative": None},
                        "models": [],
                        "samplers": [],
                        "raw_metadata": {"error": "dependency_missing"},
                    },
                    "file_system_report": {
                        "has_exif": False,
                        "has_png_info": False,
                        "image_format": "",
                        "image_mode": "",
                        "image_size": [0, 0],
                        "file_size_bytes": 0,
                        "exif_data": {"error": "dependency_missing"},
                        "png_info": {},
                    },
                },
            )

        if not image_path or not os.path.exists(image_path):
            return StepResult(
                source="AIMetadataAnalyzer",
                content={
                    "status": "error",
                    "analysis_type": analysis_type,
                    "error_type": "file_not_found",
                    "message": f"Image file not found: {image_path}",
                    "sd_parsers_report": {
                        "metadata_found": False,
                        "generator": None,
                        "prompts": {"positive": None, "negative": None},
                        "models": [],
                        "samplers": [],
                        "raw_metadata": {"error": "file_not_found"},
                    },
                    "file_system_report": {
                        "has_exif": False,
                        "has_png_info": False,
                        "image_format": "",
                        "image_mode": "",
                        "image_size": [0, 0],
                        "file_size_bytes": 0,
                        "exif_data": {"error": "file_not_found"},
                        "png_info": {},
                    },
                },
            )

        try:
            sd_report = self._extract_sd_metadata(image_path)
            fs_report = self._extract_file_metadata(image_path)

            content: Dict[str, Any] = {
                "status": "success",
                "analysis_type": analysis_type,
                "sd_parsers_report": sd_report,
                "file_system_report": fs_report,
            }

            return StepResult(source="AIMetadataAnalyzer", content=content)

        except Exception as e:
            return StepResult(
                source="AIMetadataAnalyzer",
                content={
                    "status": "error",
                    "analysis_type": analysis_type,
                    "error_type": "unexpected_error",
                    "message": str(e),
                    "sd_parsers_report": {
                        "metadata_found": False,
                        "generator": None,
                        "prompts": {"positive": None, "negative": None},
                        "models": [],
                        "samplers": [],
                        "raw_metadata": {"error": str(e)},
                    },
                    "file_system_report": {
                        "has_exif": False,
                        "has_png_info": False,
                        "image_format": "",
                        "image_mode": "",
                        "image_size": [0, 0],
                        "file_size_bytes": 0,
                        "exif_data": {"error": str(e)},
                        "png_info": {},
                    },
                },
            )

    def _extract_sd_metadata(self, image_path: str) -> Dict[str, Any]:
        """Extract Stable Diffusion / AI tool metadata via sd-parsers."""

        if self.parser_manager is None:
            return {
                "metadata_found": False,
                "generator": None,
                "prompts": {"positive": None, "negative": None},
                "models": [],
                "samplers": [],
                "raw_metadata": {
                    "error": "sd-parsers unavailable or parser manager not initialized"
                },
            }

        try:
            prompt_info = self.parser_manager.parse(image_path)
            if not prompt_info:
                return {
                    "metadata_found": False,
                    "generator": None,
                    "prompts": {"positive": None, "negative": None},
                    "models": [],
                    "samplers": [],
                    "raw_metadata": None,
                }

            generator = getattr(prompt_info, "generator", None)

            positive_prompt = self._join_prompt_list(getattr(prompt_info, "prompts", None))
            negative_prompt = self._join_prompt_list(
                getattr(prompt_info, "negative_prompts", None)
            )

            models: list[str] = []
            raw_models = getattr(prompt_info, "models", None)
            if raw_models:
                for m in raw_models:
                    try:
                        models.append(getattr(m, "name", None) or str(m))
                    except Exception:
                        models.append(str(m))

            samplers_out: list[Dict[str, Any]] = []
            raw_samplers = getattr(prompt_info, "samplers", None)
            if raw_samplers:
                for s in raw_samplers:
                    sampler_dict: Dict[str, Any] = {
                        "name": getattr(s, "name", None) or getattr(s, "sampler", None) or str(s),
                        "cfg_scale": getattr(s, "cfg_scale", None),
                        "seed": getattr(s, "seed", None),
                        "steps": getattr(s, "steps", None),
                    }

                    params = getattr(s, "parameters", None)
                    if isinstance(params, dict):
                        sampler_dict["parameters"] = params
                    else:
                        # Fallback: try to capture remaining interesting attributes
                        extra: Dict[str, Any] = {}
                        for key in (
                            "denoising_strength",
                            "scheduler",
                            "clip_skip",
                            "sampler",
                            "eta",
                        ):
                            val = getattr(s, key, None)
                            if val is not None:
                                extra[key] = val
                        if extra:
                            sampler_dict["parameters"] = extra

                    samplers_out.append(sampler_dict)

            raw_metadata: Optional[str] = None
            try:
                raw_metadata = getattr(prompt_info, "metadata", None)
            except Exception:
                raw_metadata = None

            raw_metadata_out: Optional[Dict[str, Any]]
            if raw_metadata is None:
                raw_metadata_out = None
            elif isinstance(raw_metadata, dict):
                raw_metadata_out = raw_metadata
            elif isinstance(raw_metadata, str):
                try:
                    parsed = json.loads(raw_metadata)
                    raw_metadata_out = parsed if isinstance(parsed, dict) else {"value": parsed}
                except Exception:
                    raw_metadata_out = {"text": raw_metadata}
            else:
                raw_metadata_out = {"value": raw_metadata}

            return {
                "metadata_found": True,
                "generator": None if generator is None else str(generator),
                "prompts": {
                    "positive": positive_prompt,
                    "negative": negative_prompt,
                },
                "models": models,
                "samplers": samplers_out,
                "raw_metadata": raw_metadata_out,
            }

        except Exception as e:
            return {
                "metadata_found": False,
                "generator": None,
                "prompts": {"positive": None, "negative": None},
                "models": [],
                "samplers": [],
                "raw_metadata": {"error": str(e)},
            }

    def _extract_file_metadata(self, image_path: str) -> Dict[str, Any]:
        """Extract filesystem stats + Pillow EXIF/PNG info for classic forensics."""

        report: Dict[str, Any] = {
            "has_exif": False,
            "has_png_info": False,
            "image_format": "",
            "image_mode": "",
            "image_size": [0, 0],
            "file_size_bytes": 0,
            "exif_data": {},
            "png_info": {},
        }

        try:
            st = os.stat(image_path)
            report["file_size_bytes"] = int(st.st_size)
        except Exception as e:
            report["file_size_bytes"] = 0
            report["exif_data"] = {"error": str(e)}

        # Pillow is part of the same soft dependency guard
        try:
            with Image.open(image_path) as img:  # type: ignore
                img_format = getattr(img, "format", None)
                img_mode = getattr(img, "mode", None)
                img_size = getattr(img, "size", (0, 0))

                report["image_format"] = "" if img_format is None else str(img_format)
                report["image_mode"] = "" if img_mode is None else str(img_mode)
                report["image_size"] = [int(img_size[0]), int(img_size[1])]

                # EXIF filtering: keep only insightful tags
                insightful_tag_ids = {
                    305,  # Software
                    306,  # DateTime
                    36867,  # DateTimeOriginal
                    271,  # Make
                    272,  # Model
                    42036,  # LensModel (common)
                    315,  # Artist
                    33432,  # Copyright
                    37510,  # UserComment
                }
                include_names = {
                    "BodySerialNumber",
                    "SerialNumber",
                    "LensModel",
                    "Software",
                    "DateTime",
                    "DateTimeOriginal",
                    "Make",
                    "Model",
                    "Artist",
                    "Copyright",
                    "UserComment",
                }

                exif_out: Dict[str, Any] = {}
                try:
                    exif = img.getexif()
                    if exif:
                        for tag_id, value in exif.items():
                            tag_name = None
                            try:
                                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))  # type: ignore
                            except Exception:
                                tag_name = str(tag_id)

                            if (tag_id in insightful_tag_ids) or (tag_name in include_names):
                                exif_out[tag_name] = self._clean_exif_value(value)

                    if exif_out:
                        report["has_exif"] = True
                        report["exif_data"] = exif_out
                except Exception as e:
                    report["exif_data"] = {"error": str(e)}

                # PNG text chunks / info (often used by AI tools)
                try:
                    if str(getattr(img, "format", "") or "").upper() == "PNG":
                        info_out: Dict[str, Any] = {}
                        for k, v in (getattr(img, "info", {}) or {}).items():
                            # Skip large binary blobs
                            if isinstance(v, (bytes, bytearray)):
                                continue
                            info_out[str(k)] = v

                        if info_out:
                            report["has_png_info"] = True
                            report["png_info"] = info_out
                except Exception as e:
                    report["png_info"] = {"error": str(e)}

        except Exception as e:
            report["image_format"] = ""
            report["image_mode"] = ""
            report["image_size"] = [0, 0]
            if not report.get("exif_data"):
                report["exif_data"] = {}
            report["exif_data"] = {"error": str(e)}

        return report

    @staticmethod
    def _clean_exif_value(value: Any) -> Any:
        if isinstance(value, (bytes, bytearray)):
            try:
                return value.decode("utf-8", errors="replace")
            except Exception:
                return repr(value)
        if isinstance(value, tuple):
            return [AIMetadataAnalyzer._clean_exif_value(v) for v in value]
        return value

    @staticmethod
    def _join_prompt_list(prompts: Any) -> Optional[str]:
        if not prompts:
            return None

        parts: list[str] = []
        try:
            for p in prompts:
                # sd-parsers may use prompt objects; fall back to string
                if hasattr(p, "text"):
                    parts.append(str(getattr(p, "text")))
                else:
                    parts.append(str(p))
        except Exception:
            return str(prompts)

        joined = "\n".join([p for p in parts if p is not None]).strip()
        return joined or None
