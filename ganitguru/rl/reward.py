"""Verifier-based rewards for RL (GRPO). Pure Python: the same functions score completions on any PC.

Solve prompts (column task='solve', with answer and kind):
  correctness  +1.0 if the final answer is right (equivalent forms accepted), else 0
  format       +0.1 for 'Solution:' steps and a 'Final answer:' line; -0.5 if there is no final answer
  steps        +0.2 x share of checkable steps the step checker marks correct; -0.2 if any step is wrong
               even though the answer is right (a lucky answer should not be fully rewarded)
  length       -0.1 if the reply has more than max_steps steps
Mark prompts (task='mark', with verdict and first_wrong_step):
  +0.6 right verdict, +0.4 right first wrong step (both 'none' counts), plus the format reward.
"""
from __future__ import annotations

from ..eval.sets import score
from ..finetune.format import parse_completion
from ..verifier import check_steps

MAX_STEPS = 12


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return completion[-1].get("content", "")
    return str(completion)


def solve_reward(text: str, question: str, answer: str, kind: str = "auto") -> dict:
    p = parse_completion(text)
    parts = {"correct": 0.0, "format": 0.0, "steps": 0.0, "length": 0.0}
    if not p["final_answer"]:
        parts["format"] = -0.5
        return parts | {"total": sum(parts.values())}
    ok = score(p["final_answer"], answer, kind)
    parts["correct"] = 1.0 if ok else 0.0
    parts["format"] = 0.1 if p["well_formed"] else 0.0
    if p["steps"]:
        try:
            st = check_steps(question, p["steps"]).statuses
        except Exception:  # noqa: BLE001 - an unreadable reply earns no step reward
            st = []
        checkable = [s for s in st if s != "unparseable"]
        if checkable:
            parts["steps"] = 0.2 * checkable.count("correct") / len(checkable)
            if ok and "wrong" in checkable:
                parts["steps"] -= 0.2
    if len(p["steps"]) > MAX_STEPS:
        parts["length"] = -0.1
    return parts | {"total": round(sum(parts.values()), 4)}


def mark_reward(text: str, verdict: str, first_wrong_step) -> dict:
    p = parse_completion(text)
    want_fws = None if first_wrong_step in (None, "", "none") else int(first_wrong_step)
    parts = {"verdict": 0.6 if p["verdict"] == verdict else 0.0,
             "first_wrong_step": 0.4 if p["first_wrong_step"] == want_fws and p["verdict"] is not None else 0.0,
             "format": 0.1 if p["well_formed"] else (-0.5 if not p["final_answer"] else 0.0)}
    return parts | {"total": round(sum(parts.values()), 4)}


def grpo_reward(prompts, completions, task=None, question=None, answer=None, kind=None, verdict=None,
                first_wrong_step=None, **_) -> list[float]:
    """TRL GRPOTrainer reward function: dataset columns arrive as lists aligned with completions."""
    n = len(completions)
    col = lambda c, i, d=None: (c[i] if c is not None else d)  # noqa: E731
    out = []
    for i in range(n):
        t = _text(completions[i])
        if col(task, i, "solve") == "mark":
            out.append(mark_reward(t, col(verdict, i), col(first_wrong_step, i))["total"])
        else:
            out.append(solve_reward(t, col(question, i, ""), col(answer, i, ""), col(kind, i, "auto"))["total"])
    return out
