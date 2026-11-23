"""Tests marked `vision` (photo input, OpenCV checks, OCR, handwriting) are skipped while the project
is text-only (ENABLE_VISION=false, the default). Set ENABLE_VISION=true to run them."""
import pytest

from ganitguru.config import vision_enabled


def pytest_configure(config):
    config.addinivalue_line("markers", "vision: needs ENABLE_VISION=true (photo input)")


def pytest_collection_modifyitems(config, items):
    if vision_enabled():
        return
    skip = pytest.mark.skip(reason="vision parked: ENABLE_VISION=false (text-only scope)")
    for item in items:
        if "vision" in item.keywords:
            item.add_marker(skip)
