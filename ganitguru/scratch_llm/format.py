"""Text layout of training sequences, shared by tokenizer training, packing, training and inference.

Solve sample (pretrain + SFT):
  <bos><en><q>QUESTION<steps><step>S1<step>S2...<ans>ANSWER<eos>

Attempt sample (SFT): the model first solves, then judges the student's work.
  <bos><en><q>QUESTION<student><step>T1<step>T2...<student_ans>THEIR_ANSWER
  <steps><step>S1...<ans>ANSWER<critique><wrong><wrong_step>K<marks>x/y FEEDBACK<hint>HINT<eos>
  (<correct> instead of <wrong><wrong_step>K when the student is right)

Each segment carries a loss flag:
  * prompt segments (question, student work) are context only in SFT (flag 0)
  * text injected by the <calc> tool (the result right after </calc>) is never a target (flag 0):
    at inference time the verifier writes it, so the model need not learn long arithmetic.
Segments are tokenised separately, so the token boundaries at </calc> are identical at training
and inference time.
"""
from __future__ import annotations

import re

SPECIAL = [
    "<pad>", "<bos>", "<eos>", "<en>", "<hi>", "<q>", "<steps>", "<step>", "<ans>", "<student>",
    "<student_ans>", "<critique>", "<correct>", "<wrong>", "<wrong_step>", "<marks>", "<hint>",
    "<calc>", "</calc>",
]
CALC_SPAN = re.compile(r"(<calc>.*?</calc>)")


def _with_calc(text: str, train: int) -> list[tuple[str, int]]:
    """Split a step around calc spans: '<calc>e</calc>' is a target, the result after it is not."""
    from ganitguru.verifier.safe_eval import calc

    out: list[tuple[str, int]] = []
    parts = CALC_SPAN.split(text)
    for i, part in enumerate(parts):
        if not part:
            continue
        if i % 2 == 1:  # a calc span
            out.append((part, train))
            result = calc(part[len("<calc>"):-len("</calc>")])
            nxt = parts[i + 1] if i + 1 < len(parts) else ""
            if not nxt.startswith(result):
                raise ValueError(f"calc result missing after {part!r}")
            out.append((result, 0))
            parts[i + 1] = nxt[len(result):]
        else:
            out.append((part, train))
    return out


def segments(s: dict, sft: bool) -> list[tuple[str, int]]:
    """(text, loss_flag) pieces for one corpus sample. In pretraining every piece except injected
    calc results is a target; in SFT the prompt is context only."""
    p = 0 if sft else 1  # prompt flag
    lang = "<hi>" if s.get("lang") == "hi" else "<en>"
    segs: list[tuple[str, int]] = [("<bos>" + lang + "<q>", p), (s["question"], p)]
    if s.get("kind") == "attempt":
        segs.append(("<student>", p))
        for st in s["student_steps"]:
            segs += [("<step>", p), (st, p)]
        segs += [("<student_ans>", p), (s["student_answer"], p)]
    segs.append(("<steps>", 1))
    for st in s["steps"]:
        segs.append(("<step>", 1))
        segs += _with_calc(st, 1)
    segs += [("<ans>", 1), (s["final_answer"], 1)]
    if s.get("kind") == "attempt":
        verdict = "<correct>" if s["student_correct"] else f"<wrong><wrong_step>{s['first_wrong_step']}"
        segs += [("<critique>" + verdict + "<marks>", 1), (s["marks"] + " " + s["critique"], 1),
                 ("<hint>", 1), (s["hint"], 1)]
    segs.append(("<eos>", 1))
    return segs


def prompt_text(question: str, lang: str = "en", student_steps: list[str] | None = None,
                student_answer: str | None = None) -> str:
    """Inference prompt: the model continues from here (<steps> is appended so it starts solving)."""
    t = "<bos>" + ("<hi>" if lang == "hi" else "<en>") + "<q>" + question
    if student_steps is not None:
        t += "<student>" + "".join("<step>" + s for s in student_steps) + "<student_ans>" + (student_answer or "")
    return t + "<steps>"


def plain_text(s: dict, sft: bool = True) -> str:
    """Whole sequence as one string (for tokenizer training and debugging)."""
    return "".join(t for t, _ in segments(s, sft))


def parse_output(text: str) -> dict:
    """Parse a generated continuation (after '<steps>') back into fields."""
    from ganitguru.verifier.check import strip_calc

    out: dict = {"steps": [], "final_answer": None, "verdict": None, "first_wrong_step": None,
                 "marks": None, "feedback": None, "hint": None}
    body = text.split("<eos>")[0]
    sol, _, crit = body.partition("<critique>")
    steps_part, _, ans = sol.partition("<ans>")
    out["steps"] = [strip_calc(x).strip() for x in steps_part.split("<step>") if x.strip()]
    out["final_answer"] = ans.strip() or None
    if crit:
        crit, _, hint = crit.partition("<hint>")
        out["hint"] = hint.strip() or None
        if crit.startswith("<correct>"):
            out["verdict"] = "correct"
        elif crit.startswith("<wrong>"):
            out["verdict"] = "wrong"
            m = re.search(r"<wrong_step>(\d+)", crit)
            out["first_wrong_step"] = int(m.group(1)) if m else None
        m = re.search(r"<marks>(\d+/\d+)\s*(.*)", crit, re.S)
        if m:
            out["marks"], out["feedback"] = m.group(1), m.group(2).strip()
    return out
