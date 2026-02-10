from __future__ import annotations

from pathlib import Path

import pytest

from deepFinder.core.image_utils import open_image_for_gemini
from deepFinder.core.schemas import AggregatedContext, StepResult, TaskInput


def test_aggregated_context_results_are_not_shared_between_instances() -> None:
    a = AggregatedContext(task_input=TaskInput(image_path="a.jpg"))
    b = AggregatedContext(task_input=TaskInput(image_path="b.jpg"))

    a.results.append(StepResult(source="t", content={"ok": True}))

    assert len(a.results) == 1
    assert b.results == []


def test_open_image_for_gemini_loads_and_normalizes(tmp_path: Path) -> None:
    # Create a tiny image on disk (no network, no API calls)
    pillow = pytest.importorskip("PIL")
    Image = pillow.Image

    img_path = tmp_path / "sample.png"
    Image.new("RGBA", (10, 10), (255, 0, 0, 128)).save(img_path)

    img = open_image_for_gemini(str(img_path))

    assert img.size == (10, 10)
    assert img.mode == "RGB"
