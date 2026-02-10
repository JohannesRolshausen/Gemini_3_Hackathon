"""deepFinder package.

This package lives under the `src/` layout.

For running top-level scripts (like `main.py` / `app.py`) directly, make sure
`src/` is on `PYTHONPATH` (the scripts in this repo add it automatically).
"""

from .core.schemas import AggregatedContext, StepResult, TaskInput

__all__ = [
	"AggregatedContext",
	"StepResult",
	"TaskInput",
]

