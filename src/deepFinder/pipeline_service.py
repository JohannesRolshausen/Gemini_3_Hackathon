from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .core.llm import call_llm
from .core.schemas import AggregatedContext, TaskInput
from .steps.ai_metadata_analyzer import AIMetadataAnalyzer
from .steps.base import BaseStep
from .steps.judge_system import JudgeSystem
from .steps.reverse_image_search import ReverseImageSearch
from .steps.synthid_detection import SynthIDDetection
from .steps.visual_forensics import VisualForensicsAgent


@dataclass(frozen=True)
class PipelineResult:
    context: AggregatedContext
    final_answer_raw: str
    final_answer_cleaned: str
    final_answer_json: Optional[dict]
    probability_score: Optional[int]
    explanation: str
    raw_output: bool


DEFAULT_STEP_DISPLAY_NAMES: dict[str, str] = {
    "ReverseImageSearch": "Reverse Image Search",
    "SynthIDDetection": "SynthID Detection",
    "VisualForensicsAgent": "Visual Forensics",
    "JudgeSystem": "Judge System Debate",
    "AIMetadataAnalyzer": "Metadata Analysis",
}


def build_default_steps() -> list[BaseStep]:
    return [
        ReverseImageSearch(),
        SynthIDDetection(),
        VisualForensicsAgent(),
        JudgeSystem(),
        AIMetadataAnalyzer(),
    ]


def _clean_llm_answer(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned.replace("```json", "").replace("```", "").strip()


def _parse_final_answer(final_answer: str) -> tuple[str, Optional[dict], Optional[int], str, bool]:
    cleaned = _clean_llm_answer(final_answer)

    parsed: Optional[dict] = None
    probability_score: Optional[int] = None
    explanation: str = cleaned if cleaned else final_answer
    raw_output = False

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = None

    if parsed is not None and isinstance(parsed, dict):
        probability_score = parsed.get("probability_score")
        explanation = parsed.get("explanation") or explanation
        return cleaned, parsed, probability_score, explanation, raw_output

    json_patterns = [
        r'\{[^{}]*(?:"probability_score"[^{}]*"explanation"[^{}]*|"explanation"[^{}]*"probability_score"[^{}]*)[^{}]*\}',
        r'\{[^{}]*"probability_score"[^{}]*\}',
        r'\{.*?"probability_score".*?"explanation".*?\}',
    ]
    for pattern in json_patterns:
        json_match = re.search(pattern, cleaned, re.DOTALL)
        if not json_match:
            continue
        try:
            candidate = json.loads(json_match.group())
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(candidate, dict):
            parsed = candidate
            probability_score = parsed.get("probability_score")
            explanation = parsed.get("explanation") or explanation
            return cleaned, parsed, probability_score, explanation, raw_output

    prob_match = re.search(r"probability[_\s]*score[:\s]*(\d+)", cleaned, re.IGNORECASE)
    if prob_match:
        try:
            probability_score = int(prob_match.group(1))
        except ValueError:
            probability_score = None

    explanation_text = re.sub(
        r'\{[^{}]*"probability_score"[^{}]*\}',
        "",
        cleaned,
        flags=re.DOTALL,
    ).strip()
    explanation = explanation_text if explanation_text else (cleaned if cleaned else final_answer)
    raw_output = True
    return cleaned, parsed, probability_score, explanation, raw_output


def _extract_error_details(error_msg: object, error_dict: Optional[dict] = None) -> dict:
    if error_dict is None:
        error_dict = {}

    message = str(error_msg) if error_msg else "Unknown error"
    error_type = error_dict.get("error_type", "unknown")
    status_code = None
    details: dict = {}

    status_match = re.search(r"\b(429|503|500|502|504|400|401|403|404|408)\b", message)
    if status_match:
        status_code = int(status_match.group(1))

    if "status_code" in error_dict:
        status_code = error_dict["status_code"]

    status_messages = {
        429: "Rate limit exceeded - too many requests. Please try again later.",
        503: "Service temporarily unavailable - the service is down or overloaded.",
        500: "Internal server error - the service encountered an unexpected error.",
        502: "Bad gateway - the service is temporarily unavailable.",
        504: "Gateway timeout - the request took too long to process.",
        400: "Bad request - invalid parameters were sent.",
        401: "Unauthorized - authentication failed.",
        403: "Forbidden - access denied.",
        404: "Not found - the requested resource doesn't exist.",
        408: "Request timeout - the request took too long.",
    }

    if status_code:
        details["status_code"] = status_code
        details["status_message"] = status_messages.get(status_code, f"HTTP {status_code} error")

    for key in ["message", "reason", "response", "url", "method"]:
        if key in error_dict and key not in details:
            details[key] = error_dict[key]

    return {
        "message": message,
        "error_type": error_type,
        "status_code": status_code,
        "details": details,
    }


def _extract_error_details_from_exception(exception: Exception) -> dict:
    error_msg = str(exception)
    exception_type = type(exception).__name__
    status_code = None
    details: dict = {}

    status_match = re.search(r"\b(429|503|500|502|504|400|401|403|404|408)\b", error_msg)
    if status_match:
        status_code = int(status_match.group(1))

    if hasattr(exception, "response") and hasattr(exception.response, "status_code"):
        status_code = exception.response.status_code
        try:
            details["response_text"] = exception.response.text[:500]
        except Exception:
            pass

    if hasattr(exception, "status_code"):
        status_code = getattr(exception, "status_code")

    status_messages = {
        429: "Rate limit exceeded - too many requests. Please try again later.",
        503: "Service temporarily unavailable - the service is down or overloaded.",
        500: "Internal server error - the service encountered an unexpected error.",
        502: "Bad gateway - the service is temporarily unavailable.",
        504: "Gateway timeout - the request took too long to process.",
        400: "Bad request - invalid parameters were sent.",
        401: "Unauthorized - authentication failed.",
        403: "Forbidden - access denied.",
        404: "Not found - the requested resource doesn't exist.",
        408: "Request timeout - the request took too long.",
    }

    if status_code:
        details["status_code"] = status_code
        details["status_message"] = status_messages.get(status_code, f"HTTP {status_code} error")

    generic_exception_types = ["Exception", "ValueError", "TypeError", "RuntimeError", "AttributeError"]
    error_type = None if exception_type in generic_exception_types else exception_type

    return {
        "message": error_msg if error_msg else "Unknown error",
        "error_type": error_type,
        "status_code": status_code,
        "details": details,
    }


def _detect_step_error(step_name: str, content: object) -> Optional[dict]:
    if isinstance(content, dict):
        # JudgeSystem can produce a best-effort structured result even when the model
        # didn't return strict JSON. The explanation may contain words like "failed" or
        # "invalid" which would otherwise trip the generic heuristic below.
        # If we have a structured judge decision, treat it as a successful step.
        if step_name == "JudgeSystem" and content.get("decision") in {"TERMINATE", "CONTINUE"}:
            return None

        if "error" in content:
            return _extract_error_details(content.get("error"), content)
        if content.get("status") == "error":
            error_msg = content.get("message", content.get("error", "Unknown error"))
            return _extract_error_details(error_msg, content)
        if "error_type" in content:
            error_msg = content.get("message", content.get("error", "Unknown error"))
            return _extract_error_details(error_msg, content)

        explanation = content.get("explanation")
        if explanation and any(
            phrase in str(explanation).lower() for phrase in ["failed", "error", "invalid", "unable"]
        ):
            explanation_str = str(explanation)
            if any(phrase in explanation_str.lower() for phrase in ["failed to", "error", "invalid json", "unable to"]):
                error_dict = content.copy()
                if "error_type" not in error_dict:
                    error_dict["error_type"] = f"{step_name.lower()}_error"
                return _extract_error_details(explanation_str, error_dict)

    if isinstance(content, str):
        error_indicators = ["Error calling", "Error:", "error:", "429", "503", "500", "502", "504"]
        if any(indicator in content for indicator in error_indicators):
            if content.startswith("Error") or "Error calling" in content:
                return _extract_error_details(content, {})

    return None


def run_pipeline(
    task_input: TaskInput,
    *,
    steps: Optional[Sequence[BaseStep]] = None,
    on_step_result: Optional[Callable[[str, object], None]] = None,
    on_step_error: Optional[Callable[[str, Exception], None]] = None,
    continue_on_error: bool = True,
) -> PipelineResult:
    context = AggregatedContext(task_input=task_input)
    steps_to_run = list(steps) if steps is not None else build_default_steps()

    for step in steps_to_run:
        try:
            result = step.run(task_input)
            context.results.append(result)
            if on_step_result is not None:
                on_step_result(result.source, result.content)
        except Exception as exc:
            if on_step_error is not None:
                on_step_error(step.__class__.__name__, exc)
            if not continue_on_error:
                raise

    final_answer = call_llm(context)
    cleaned, parsed, probability_score, explanation, raw_output = _parse_final_answer(final_answer)

    return PipelineResult(
        context=context,
        final_answer_raw=final_answer,
        final_answer_cleaned=cleaned,
        final_answer_json=parsed,
        probability_score=probability_score,
        explanation=explanation,
        raw_output=raw_output,
    )


def run_pipeline_with_progress_events(
    image_path: str,
    user_text: str = "",
    *,
    send_event: Callable[[str, dict], None],
    steps: Optional[Sequence[BaseStep]] = None,
    step_display_names: Optional[dict[str, str]] = None,
) -> Optional[PipelineResult]:
    try:
        task_input = TaskInput(image_path=image_path, text=user_text)
        context = AggregatedContext(task_input=task_input)

        steps_to_run = list(steps) if steps is not None else build_default_steps()
        display_names = dict(DEFAULT_STEP_DISPLAY_NAMES)
        if step_display_names:
            display_names.update(step_display_names)

        send_event(
            "start",
            {
                "message": "Pipeline started",
                "total_steps": len(steps_to_run),
            },
        )

        for idx, step in enumerate(steps_to_run):
            step_name = step.__class__.__name__
            display_name = display_names.get(step_name, step_name)

            send_event(
                "step_start",
                {
                    "step": step_name,
                    "display_name": display_name,
                    "step_number": idx + 1,
                    "total_steps": len(steps_to_run),
                },
            )

            try:
                result = step.run(task_input)
                context.results.append(result)

                error_info = _detect_step_error(step_name, result.content)
                if error_info:
                    send_event(
                        "step_error",
                        {
                            "step": step_name,
                            "display_name": display_name,
                            "error": error_info["message"],
                            "error_type": error_info.get("error_type"),
                            "status_code": error_info.get("status_code"),
                            "details": error_info.get("details"),
                        },
                    )
                    continue

                result_data = {
                    "source": result.source,
                    "content": result.content,
                }
                send_event(
                    "step_complete",
                    {
                        "step": step_name,
                        "display_name": display_name,
                        "result": result_data,
                    },
                )
            except Exception as exc:
                error_info = _extract_error_details_from_exception(exc)
                send_event(
                    "step_error",
                    {
                        "step": step_name,
                        "display_name": display_name,
                        "error": error_info["message"],
                        "error_type": error_info.get("error_type"),
                        "status_code": error_info.get("status_code"),
                        "details": error_info.get("details"),
                    },
                )

        send_event(
            "final_analysis_start",
            {
                "message": "Performing final analysis...",
            },
        )

        final_answer = call_llm(context)
        cleaned, parsed, probability_score, explanation, raw_output = _parse_final_answer(final_answer)

        final_result_payload = {
            "probability_score": probability_score,
            "explanation": explanation,
            "full_context": context.model_dump(),
        }
        if raw_output:
            final_result_payload["raw_output"] = True

        send_event("final_result", final_result_payload)
        send_event(
            "complete",
            {
                "message": "Pipeline completed successfully",
            },
        )

        return PipelineResult(
            context=context,
            final_answer_raw=final_answer,
            final_answer_cleaned=cleaned,
            final_answer_json=parsed,
            probability_score=probability_score,
            explanation=explanation,
            raw_output=raw_output,
        )
    except Exception as exc:
        send_event("error", {"error": str(exc)})
        return None
