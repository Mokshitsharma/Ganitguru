"""The scorer in scripts/eval_class6.py (synthetic answers only; never the frozen set's results)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_class6 import check  # noqa: E402


@pytest.mark.parametrize("got,want,kind,ok", [
    ("19/12", "19/12", "num", True), ("1 7/12", "19/12", "num", True), ("₹8000", "₹8000", "num", True),
    ("20 m", "20 m", "num", True), ("21", "20 m", "num", False), ("4 1/2", "4 1/2", "num", True),
    ("Yes", "yes", "bool", True), ("No, because 3 is common", "no", "bool", True), ("Yes", "no", "bool", False), ("No", "no", "bool", True),
    ("320, 360, 400", "320, 360, 400", "set", True), ("400, 320, 360", "320, 360, 400", "set", True),
    ("320, 360", "320, 360, 400", "set", False),
    ("2/5, 7/10, 11/15", "2/5, 7/10, 11/15", "seq", True), ("7/10, 2/5, 11/15", "2/5, 7/10, 11/15", "seq", False),
    ("-6, -5, -4, -3, -2, -1", "-6, -5, -4, -3, -2, -1", "seq", True), ("– 16, – 10, – 4", "-16, -10, -4", "seq", True),
    ("-2 < +5", "<", "symbol", True), (">", "<", "symbol", False), ("", "<", "symbol", False),
    ("Group 1 gets more", "group 1", "group", True), ("group 2", "group 1", "group", False),
    ("2 × 2 × 2 × 13", "2 × 2 × 2 × 13", "factorisation", True), ("2 × 4 × 13", "2 × 2 × 2 × 13", "factorisation", False),
])
def test_check(got, want, kind, ok):
    assert check(got, want, kind) is ok
