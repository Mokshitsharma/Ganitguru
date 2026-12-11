"""Chat format for fine-tuning pretrained models (Qwen, Llama ...) on GanitGuru's verified corpus.

Solve rows   user: the question                      assistant: numbered steps + 'Final answer: ...'
Attempt rows user: the question + the student's work  assistant: verdict, first wrong step, feedback, then the solution

The same parser reads the output of every model at evaluation and RL time, so the format is the contract.
"""
from __future__ import annotations

import re
from typing import Optional

from ..verifier import strip_calc

SYSTEM = ("You are GanitGuru, a maths teacher for CBSE Classes 6-8 (NCERT Ganita Prakash). Solve step by step, "
          "one short line per step, using exact fractions where possible. End with 'Final answer: <answer>'.")
SYSTEM_HI = SYSTEM + " Reply in Hindi when the question is in Hindi."


def user_text(question: str, student_steps: Optional[list[str]] = None, student_answer: str = "") -> str:
    if not student_steps:
        return f"Question: {question}"
    work = "\n".join(f"{i}. {s}" for i, s in enumerate(student_steps, 1))
    return (f"Question: {question}\n\nStudent's working:\n{work}\nStudent's answer: {student_answer}\n\n"
            "Mark the student's work: say if it is correct, give the first wrong step (or none), short feedback, "
            "then your own solution.")


def solution_text(steps: list[str], final_answer: str) -> str:
    lines = [f"{i}. {strip_calc(s)}" for i, s in enumerate(steps, 1)]
    return "Solution:\n" + "\n".join(lines) + f"\nFinal answer: {final_answer}"


def assistant_text(row: dict) -> str:
    sol = solution_text(row["steps"], row["final_answer"])
    if row.get("kind") != "attempt":
        return sol
    fws = row.get("first_wrong_step")
    verdict = "correct" if row.get("student_correct") else "wrong"
    return (f"Verdict: {verdict}\nFirst wrong step: {fws if fws else 'none'}\nFeedback: {row.get('critique', '')}\n"
            f"Hint: {row.get('hint', '')}\n\n{sol}")


def to_messages(row: dict) -> list[dict]:
    """A corpus row (data_gen sample) as chat messages."""
    sys = SYSTEM_HI if row.get("lang") == "hi" else SYSTEM
    if row.get("kind") == "attempt":
        user = user_text(row["question"], [strip_calc(s) for s in row["student_steps"]], row.get("student_answer", ""))
    else:
        user = user_text(row["question"])
    return [{"role": "system", "content": sys}, {"role": "user", "content": user},
            {"role": "assistant", "content": assistant_text(row)}]


_FINAL = re.compile(r"(?im)^\s*(?:final answer|अंतिम उत्तर|answer)\s*[:：]\s*(.+?)\s*$")
_VERDICT = re.compile(r"(?im)^\s*verdict\s*:\s*(correct|wrong)")
_FWS = re.compile(r"(?im)^\s*first wrong step\s*:\s*(none|\d+)")
_STEP = re.compile(r"^\s*(\d+)[.)]\s*(.+)$")


def parse_completion(text: str) -> dict:
    """{'final_answer', 'steps', 'verdict', 'first_wrong_step', 'well_formed'} from any model's reply."""
    text = text or ""
    finals = _FINAL.findall(text)
    final = finals[-1].strip().rstrip(".") if finals else ""
    final = re.sub(r"^\$+|\$+$", "", final).strip()
    final = re.sub(r"\\boxed\{(.+)\}", r"\1", final)
    sol = text.split("Solution:", 1)[-1]
    steps = [m.group(2).strip() for ln in sol.splitlines() if (m := _STEP.match(ln))]
    v = _VERDICT.search(text)
    f = _FWS.search(text)
    fws = None if not f or f.group(1).lower() == "none" else int(f.group(1))
    return {"final_answer": final, "steps": steps, "verdict": v.group(1).lower() if v else None,
            "first_wrong_step": fws, "well_formed": bool(finals) and bool(steps)}
