"""Helpers for typed student work, shared by both engines (no torch needed)."""
from __future__ import annotations

from typing import Optional


def clean_student_work(steps: Optional[list[str]], answer: Optional[str]) -> tuple[Optional[list[str]], Optional[str]]:
    """Typed working -> (steps, answer). None/None when the student only asked a question.
    If only steps are given, the answer is taken from the last '=' of the last step."""
    steps = [s.strip() for s in (steps or []) if s and s.strip()]
    answer = (answer or "").strip()
    if not steps and not answer:
        return None, None
    if not answer and steps:
        answer = steps[-1].rsplit("=", 1)[-1].strip()
    if not steps:
        steps = [answer]
    return steps, answer
