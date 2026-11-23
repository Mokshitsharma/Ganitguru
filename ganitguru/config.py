"""Runtime feature flags (read from the environment or the project's .env file).

ENABLE_VISION  default false. When false, GanitGuru is text-only: the server rejects images, both
               engines return image_check = null and handwriting = null, engine 2 never needs a vision
               model, and vision tests are skipped. The vision/OCR/handwriting code is kept as-is;
               set ENABLE_VISION=true to turn it back on.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_TRUE = {"1", "true", "yes", "on"}
_loaded = False


def _load_env() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:  # pragma: no cover - python-dotenv is in requirements
        pass


def vision_enabled() -> bool:
    """Read on every call, so tests and a running server can flip it via the environment."""
    _load_env()
    return os.environ.get("ENABLE_VISION", "false").strip().lower() in _TRUE
