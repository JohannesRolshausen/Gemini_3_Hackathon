from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pytest


def _iter_sse_json_events(chunks: Iterable[bytes], *, yield_heartbeats: bool = False) -> Iterable[dict]:
    """Parse a Flask SSE response stream and yield decoded JSON events.

    The server uses the simple SSE format:
      data: {json}\n\n
    and heartbeats:
      : heartbeat\n\n
    If `yield_heartbeats=True`, this yields a pseudo event:
      {"type": "heartbeat", "data": {}}
    so callers can enforce timeouts even when only heartbeats are received.
    """
    buffer = ""
    for chunk in chunks:
        if not chunk:
            continue
        buffer += chunk.decode("utf-8", errors="replace")

        while "\n\n" in buffer:
            raw_event, buffer = buffer.split("\n\n", 1)
            lines = [ln.strip("\r") for ln in raw_event.split("\n") if ln.strip("\r")]  # drop empty
            for line in lines:
                if line.startswith(":"):
                    if yield_heartbeats:
                        yield {"type": "heartbeat", "data": {}}
                    continue
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if not payload:
                    continue
                yield json.loads(payload)


def _pretty_compact(obj: Any, limit: int = 800) -> str:
    try:
        text = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    except TypeError:
        text = str(obj)
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _install_stubbed_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the pipeline deterministic and fast (no network / API keys required)."""

    from deepFinder.core.schemas import StepResult
    from deepFinder.steps.base import BaseStep
    from deepFinder import pipeline_service

    class ReverseImageSearch(BaseStep):
        def run(self, input_data):  # type: ignore[override]
            return StepResult(
                source="ReverseImageSearch",
                content={
                    "query": input_data.text or "",
                    "image": Path(input_data.image_path).name,
                    "matches": [],
                    "note": "stubbed",
                },
            )

    class SynthIDDetection(BaseStep):
        def run(self, input_data):  # type: ignore[override]
            return StepResult(
                source="SynthIDDetection",
                content={"synthid_detected": False, "confidence": 0.0, "note": "stubbed"},
            )

    class VisualForensicsAgent(BaseStep):
        def run(self, input_data):  # type: ignore[override]
            return StepResult(
                source="VisualForensicsAgent",
                content={"artifacts": [], "overall": "no_obvious_artifacts", "note": "stubbed"},
            )

    class JudgeSystem(BaseStep):
        def run(self, input_data):  # type: ignore[override]
            return StepResult(
                source="JudgeSystem",
                content={
                    "verdict": "likely_real",
                    "reasons": ["stubbed debate"],
                },
            )

    class AIMetadataAnalyzer(BaseStep):
        def run(self, input_data):  # type: ignore[override]
            return StepResult(
                source="AIMetadataAnalyzer",
                content={"metadata": {}, "ai_markers": [], "note": "stubbed"},
            )

    def build_default_steps_stub():
        return [
            ReverseImageSearch(),
            SynthIDDetection(),
            VisualForensicsAgent(),
            JudgeSystem(),
            AIMetadataAnalyzer(),
        ]

    def call_llm_stub(context) -> str:  # type: ignore[no-untyped-def]
        return json.dumps(
            {
                "probability_score": 12,
                "explanation": "Stubbed final answer (no external LLM call).",
            }
        )

    monkeypatch.setattr(pipeline_service, "build_default_steps", build_default_steps_stub)
    monkeypatch.setattr(pipeline_service, "call_llm", call_llm_stub)


@pytest.mark.integration
def test_e2e_image_upload_pipeline_progress_prints_steps(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end smoke/benchmark: upload image, run pipeline, print step outputs.

    Default mode runs a stubbed pipeline (fast + deterministic). To run the real
    pipeline (network/API keys), set `DEEPNET_E2E_REAL=1` in your environmental variables.
    """

    # Ensure `.env` is loaded before we decide whether to run the real pipeline.
    # (VS Code/pytest won't automatically load `.env` unless configured.)
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except Exception:
        # If python-dotenv isn't installed, we fall back to plain environment vars.
        pass

    if os.environ.get("DEEPNET_E2E_REAL", "").strip() != "1":
        _install_stubbed_pipeline(monkeypatch)
        print("Using stubbed pipeline (no external API calls). Set DEEPNET_E2E_REAL=1 in your environment to test the real pipeline.")
    import app as webapp

    webapp.app.config.update(TESTING=True)
    client = webapp.app.test_client()

    # Pick a stable example image that exists in the repo.
    repo_root = Path(__file__).resolve().parents[1]
    img_path = repo_root / "data" / "examples" / "images" / "fake.jpeg"
    assert img_path.exists(), f"Missing example image: {img_path}"

    t0 = time.perf_counter()
    with img_path.open("rb") as f:
        resp = client.post(
            "/api/analyze",
            data={
                "image": (f, img_path.name),
                "text": "instagram",
            },
            content_type="multipart/form-data",
        )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload and payload.get("status") == "started"

    # Stream progress events until we see `complete` (or fail on `error`).
    progress_resp = client.get("/api/progress", buffered=False)

    def out(message: str = "") -> None:
        with capsys.disabled():
            print(message)

    step_started_at: Dict[str, float] = {}
    step_durations: List[Tuple[str, float]] = []
    step_results: List[dict] = []
    final_result: Optional[dict] = None
    saw_complete = False

    # Real mode can be much slower due to network + LLM latency.
    # Override via `DEEPNET_E2E_DEADLINE_S` if needed.
    if os.environ.get("DEEPNET_E2E_REAL", "").strip() == "1":
        default_deadline_s = 180.0
    else:
        default_deadline_s = 30.0
    try:
        deadline_s = float(os.environ.get("DEEPNET_E2E_DEADLINE_S", str(default_deadline_s)))
    except ValueError:
        deadline_s = default_deadline_s
    start_wait = time.perf_counter()

    try:
        for evt in _iter_sse_json_events(progress_resp.response, yield_heartbeats=True):
            now = time.perf_counter()
            if now - start_wait > deadline_s:
                break

            evt_type = evt.get("type")
            data = evt.get("data") or {}

            if evt_type == "step_start":
                step = data.get("step")
                if step:
                    step_started_at[step] = now
                out(f"\n[STEP_START] {data.get('display_name') or step}")

            elif evt_type == "step_complete":
                step = data.get("step")
                started = step_started_at.get(step or "")
                if step and started is not None:
                    step_durations.append((step, now - started))

                result = data.get("result") or {}
                step_results.append(result)
                out(f"\n[STEP_COMPLETE] {data.get('display_name') or step}")
                out(_pretty_compact(result.get("content")))

            elif evt_type == "step_error":
                # Still print the error details for debugging/benchmarking.
                out(f"\n[STEP_ERROR] {data.get('display_name') or data.get('step')}")
                out(_pretty_compact(data))
                pytest.fail(f"Pipeline step error: {data.get('error')}")

            elif evt_type == "final_result":
                final_result = data
                out("\n[FINAL_RESULT]")
                out(
                    _pretty_compact(
                        {"probability_score": data.get("probability_score"), "explanation": data.get("explanation")}
                    )
                )

            elif evt_type == "complete":
                saw_complete = True
                out("\n[PIPELINE_COMPLETE]")
                break

            elif evt_type == "error":
                out("\n[PIPELINE_ERROR]")
                out(_pretty_compact(data))
                pytest.fail(f"Pipeline error: {data.get('error')}")

    finally:
        try:
            progress_resp.close()
        except Exception:
            pass

    total_s = time.perf_counter() - t0

    # Minimal assertions that still validate "complete run".
    assert saw_complete, "Did not receive 'complete' SSE event within deadline"
    assert final_result is not None, "Did not receive 'final_result' SSE event"
    assert final_result.get("probability_score") is not None
    assert len(step_results) >= 1

    # Benchmark-ish output (visible with `pytest -s`).
    out("\n--- BENCHMARK ---")
    for step, dur in step_durations:
        out(f"{step}: {dur * 1000:.1f} ms")
    out(f"TOTAL: {total_s * 1000:.1f} ms")

    # Final summary output: overall probability score.
    # (Useful even if the stream output scrolled past.)
    out("\n--- RESULT ---")
    out(f"Gesamtwahrscheinlichkeit (probability_score): {final_result.get('probability_score')}")
    explanation = final_result.get("explanation")
    if explanation:
        out(f"Explanation: {explanation}")
