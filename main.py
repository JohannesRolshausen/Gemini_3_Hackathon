# main.py
import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")


def resource_path(relative_path: str) -> str:
    """Return an absolute path to a resource in dev or PyInstaller onefile mode."""

    base_path = getattr(sys, "_MEIPASS", _REPO_ROOT)
    candidate = os.path.join(base_path, relative_path)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(base_path, "src", "deepFinder", relative_path)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(base_path, "deepFinder", relative_path)
    if os.path.exists(candidate):
        return candidate
    return os.path.join(base_path, relative_path)


def _ensure_src_on_syspath_for_dev() -> None:
    if _SRC_ROOT not in sys.path and os.path.isdir(_SRC_ROOT):
        sys.path.insert(0, _SRC_ROOT)


try:
    from deepFinder.core.schemas import TaskInput
    from deepFinder.core.env_prompts import ensure_env_vars_present
    from deepFinder.pipeline_service import run_pipeline
except ModuleNotFoundError:
    _ensure_src_on_syspath_for_dev()
    from deepFinder.core.schemas import TaskInput
    from deepFinder.core.env_prompts import ensure_env_vars_present
    from deepFinder.pipeline_service import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Hackathon Gemini Pipeline")
    parser.add_argument(
        "--img",
        type=str,
        default=resource_path(os.path.join("data", "examples", "images", "anypic.png")),
        help="Path to the image file",
    )
    parser.add_argument("--text", type=str, default="instagram", help="instagram picture")

    args = parser.parse_args()

    image_path = args.img
    user_text = args.text

    ensure_env_vars_present(
        ["GEMINI_API_KEY", "CLOUD_VISION_API_KEY"]
    )

    print(f"Starting pipeline for img: {image_path} and text: '{user_text}'\n")

    task_input = TaskInput(image_path=image_path, text=user_text)

    def on_step_result(source: str, content: object) -> None:
        print(f"[OK] {source} done.")
        print(content)

    def on_step_error(step_name: str, exc: Exception) -> None:
        print(f"[ERROR] error in step {step_name}: {exc}")

    result = run_pipeline(task_input, on_step_result=on_step_result, on_step_error=on_step_error)

    print("\n--- FINAL LLM CALL ---")
    if result.probability_score is not None:
        print(f"\nDeepfake Probability: {result.probability_score}%")
        print(f"Explanation: {result.explanation}")
    elif result.final_answer_json is not None:
        print(f"\nDeepfake Probability: {result.final_answer_json.get('probability_score')}%")
        print(f"Explanation: {result.final_answer_json.get('explanation')}")
    else:
        print(f"Raw Output: {result.final_answer_raw}")


if __name__ == "__main__":
    main()
