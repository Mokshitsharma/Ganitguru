"""Tests marked `vision` (photo input, OpenCV checks, OCR, handwriting) are skipped while the project
is text-only (ENABLE_VISION=false, the default). Set ENABLE_VISION=true to run them.

Test files that need torch are not collected when torch is not installed (a CPU-only dev PC without the
training stack). Install torch to run them; the GPU PC always does."""
import importlib.util
import os

import pytest

os.environ.setdefault("GANITGURU_TRACE", "off")  # tests that check tracing turn it on with a temp dir

from ganitguru.config import vision_enabled


TORCH_TESTS = ["test_engine1.py", "test_model.py", "test_tokenizer.py", "test_vision.py"]
collect_ignore = [] if importlib.util.find_spec("torch") else TORCH_TESTS


def pytest_configure(config):
    config.addinivalue_line("markers", "vision: needs ENABLE_VISION=true (photo input)")


def pytest_collection_modifyitems(config, items):
    if vision_enabled():
        return
    skip = pytest.mark.skip(reason="vision parked: ENABLE_VISION=false (text-only scope)")
    for item in items:
        if "vision" in item.keywords:
            item.add_marker(skip)
