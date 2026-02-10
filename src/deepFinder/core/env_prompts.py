import os
import sys
from getpass import getpass
from typing import Iterable


_SECRET_KEYS: set[str] = {"GEMINI_API_KEY", "CLOUD_VISION_API_KEY"}


def _is_missing(value: str | None) -> bool:
    return value is None or value.strip() == ""


def ensure_env_vars_present(required_keys: Iterable[str]) -> None:
    """Ensure required env vars exist; prompt interactively only if missing.

    - Prompts only when stdin is a TTY.
    - Uses hidden input for known secret keys.
    - Sets values into os.environ for current process.

    Raises:
        RuntimeError: if a required variable is missing in a non-interactive context.
    """

    missing = [k for k in required_keys if _is_missing(os.environ.get(k))]
    if not missing:
        return

    if not sys.stdin.isatty():
        raise RuntimeError(
            "Missing required environment variables in non-interactive mode: "
            + ", ".join(missing)
        )

    for key in missing:
        while True:
            try:
                if key in _SECRET_KEYS:
                    value = getpass(f"Enter {key}: ")
                else:
                    value = input(f"Enter {key}: ")
            except KeyboardInterrupt:
                raise RuntimeError(f"Aborted while prompting for {key}.")

            if not _is_missing(value):
                os.environ[key] = value.strip()
                break
