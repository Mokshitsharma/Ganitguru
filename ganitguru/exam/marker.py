"""Award step marks for one answer against the marking scheme (CBSE style), with a confidence score.

Rules, in order:
1. Blank (no steps, no answer): 0 marks, confident.
2. Correct final answer and no wrong step: full marks ("any correct method gets full marks"). Value points the
   student's lines do not match are marked 'alternative_method'. If require_working and no working is shown,
   only answer_marks are given and the answer goes to review.
3. Otherwise each value point is checked in order:
   * matched: a student line contains the expected expression (same numbers and operators, any order) or,
     for A marks and plain values, the same value. A line the step checker marked wrong cannot match.
   * follow_through: M marks only. After the first wrong step, every later line the step checker found
     consistent with the student's own previous value earns one unmatched M point. Only points after the one
     the error broke (the first point not shown) qualify. A marks are never given by follow-through.
   * B marks: the formula text appears in a student line.
   Answer marks only for a correct final answer (or one of the scheme's alternatives).
4. Confidence starts at 1 and drops for unreadable lines, low OCR confidence, follow-through, a question the
   verifier cannot check, and an answer the verifier cannot read. Below REVIEW_BELOW it goes to the teacher.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Optional

from ..verifier import check_steps, compare
from ..verifier.safe_eval import normalize, safe_eval
from ..verifier.steps import _sides
from .models import QuestionAward, SchemeQuestion, StepAward, StudentAnswer

REVIEW_BELOW = 0.75
OCR_REVIEW_BELOW = 0.8

_NUM = re.compile(r"\d+(?:\.\d+)?")
_OPS = re.compile(r"[+\-*/]")


def _norm_text(s: str) -> str:
    s = normalize(s).lower().replace("**", "^")
    s = re.sub(r"(?<=[a-z0-9)])\s*x\s*(?=[a-z0-9(])", "*", s)  # 'l x b' -> 'l*b'
    return re.sub(r"\s+", "", s)


def _times(s: str) -> str:
    """School notation -> Python operators, including 'x' used as a times sign between numbers."""
    return re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", "*", normalize(s))


def _tokens(expr: str) -> Counter:
    s = _times(expr)
    return Counter(_NUM.findall(s)) + Counter(_OPS.findall(re.sub(r"(?<![\d)])-", "", s)))


def _is_formula_line(step: str) -> bool:
    """'Area = l × b' or 'SI = P × R × T / 100': a formula, nothing numeric to check. Needs '=', at least two
    letter tokens (a 'x' between numbers is a times sign) and no coefficient like '2x' (that is algebra)."""
    s = step.strip()
    if "=" not in s or re.search(r"\d\s*[A-Za-z]\b", _UNIT_WORDS.sub(" ", s)):
        return False
    t = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", " * ", _UNIT_WORDS.sub(" ", s))
    return len(set(re.findall(r"[A-Za-z]+", t))) >= 2 and bool(re.search(r"=\s*.*[A-Za-z]", t))


def side_matches(side: str, expect: str, value_ok: bool) -> bool:
    """Does one '=' side of a student line show the expected value point?"""
    if not side.strip():
        return False
    has_ops = bool(_OPS.search(_times(expect).lstrip("-")))
    if has_ops:  # a method line: the same numbers and operators, in any order
        if _tokens(side) == _tokens(expect):
            return True
        if not value_ok:
            return False
    try:
        return compare(side, expect, "auto").equal or (
            (a := _num_value(side)) is not None and a == _num_value(expect))
    except Exception:  # noqa: BLE001 - an unreadable side simply does not match
        return False


def _value_equal(a: str, b: str) -> bool:
    try:
        return compare(a, b, "expr").equal or compare(a, b, "auto").equal
    except Exception:  # noqa: BLE001
        return False


def line_matches(line: str, expect: str, value_ok: bool) -> bool:
    """value_ok=False (M, method): same numbers and operators. value_ok=True (A, accuracy): same value, and for an
    equation value point the right-hand side must be shown simplified ('2x = 8', not '2x = 11 - 3')."""
    cont, sides, _ = _sides(line)
    if "=" in expect:  # an equation value point, e.g. '2x = 11 - 3' or '2x = 8'
        el, er = [x.strip() for x in expect.split("=", 1)]
        if cont or len(sides) < 2:
            return False
        ll, lr = sides[0], sides[-1]
        if value_ok:
            simplified = not _OPS.search(_times(lr).lstrip("-"))
            return simplified and _value_equal(ll, el) and _value_equal(lr, er)
        return (_tokens(ll) == _tokens(el) and _tokens(lr) == _tokens(er)) or \
            (_tokens(ll) == _tokens(el) and _value_equal(lr, er) and _tokens(lr) == _tokens(er))
    return any(side_matches(x, expect, value_ok) for x in sides)


_UNIT_WORDS = re.compile(r"(?i)\b(rs\.?|inr|sq\.?\s*(?:cm|m|km|mm)|cm|mm|km|m|kg|g|l|ml|units?|years?|days?|"
                         r"hours?|minutes?|degrees?)\b|[₹°%²³]")


def _num_value(side: str):
    """Exact value of a purely numeric side ('12 x 7', 'Rs 84', '120000/100'), else None."""
    t = _UNIT_WORDS.sub(" ", side)
    t = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", "*", t).strip()
    if not t or re.search(r"[A-Za-z]", t.replace("sqrt", "")):
        return None
    try:
        return safe_eval(t)
    except Exception:  # noqa: BLE001
        return None


def chain_statuses(lines: list[str]) -> list[str]:
    """Fallback check for numeric working the step checker could not read (e.g. a question it does not parse):
    every side must evaluate, all sides of a line must agree, and a line starting with '=' must equal the
    value of the line above. Lines with any non-numeric side stay 'unparseable'."""
    out, prev = [], None
    for line in lines:
        cont, sides, _ = _sides(line)
        vals = [_num_value(x) for x in sides]
        if not sides or any(v is None for v in vals):
            out.append("unparseable")
            prev = None
            continue
        ok = all(v == vals[0] for v in vals[1:]) and (not cont or prev is None or vals[0] == prev)
        out.append("correct" if ok else "wrong")
        prev = vals[-1]
    return out


def _answer_matches(candidates: list[str], truth: str, kind: str):
    """Best compare() result over the ways a student may have written the answer ('4' or 'x = 4')."""
    best = None
    for c in candidates:
        if not c:
            continue
        for k in dict.fromkeys([kind, "auto", "solution"] if "=" in truth else [kind, "auto"]):
            try:
                r = compare(c, truth, k)
            except Exception:  # noqa: BLE001
                continue
            if r.equal:
                return r
            best = best or r
    return best


def mark_answer(q: SchemeQuestion, a: Optional[StudentAnswer],
                judge: Optional[Callable[[SchemeQuestion, StudentAnswer, QuestionAward], dict]] = None) -> QuestionAward:
    if a is None or (not any(s.strip() for s in a.steps) and not a.answer.strip()):
        return QuestionAward(qno=q.qno, max_marks=q.max_marks, awarded=0, attempted=False, answer_correct=None,
                             feedback="Not attempted.")

    steps = [s for s in a.steps if s.strip()]
    answer = a.answer.strip() or (steps[-1].rsplit("=", 1)[-1].strip() if steps else "")
    last = steps[-1].strip() if steps else ""
    candidates = [answer] + ([last] if last and not a.answer.strip() and not last.startswith("=") else [])
    reasons: list[str] = []
    conf = 1.0

    # --- final answer
    truths = [q.answer] + list(q.alternatives) if q.answer else list(q.alternatives)
    answer_correct: Optional[bool] = None
    answer_note = ""
    if truths:
        res = [r for r in (_answer_matches(candidates, t, q.answer_kind if i == 0 else "auto")
                           for i, t in enumerate(truths)) if r is not None]
        answer_correct = any(r.equal for r in res)
        if not answer_correct and res and all("could not read" in r.note for r in res):
            reasons.append("the final answer could not be read")
            conf -= 0.4
        if answer_correct and not all(r.exact_form for r in res if r.equal):
            answer_note = next((r.note for r in res if r.equal and r.note), "not in simplest form")
    else:
        reasons.append("the scheme has no final answer for this question")
        conf -= 0.5

    # --- the student's working, checked line by line
    check_lines = [s for s in steps if not _is_formula_line(s)]
    sc = check_steps(q.question, check_lines) if check_lines else None
    status_by_line: dict[int, str] = {}
    j = 0
    for i, s in enumerate(steps):
        if _is_formula_line(s):
            status_by_line[i] = "formula"
        else:
            status_by_line[i] = sc.steps[j].status if sc else "unparseable"
            j += 1
    statuses = [status_by_line[i] for i in range(len(steps))]
    fallback_used: set[int] = set()
    if check_lines and "unparseable" in statuses:  # numeric fallback for lines the step checker could not read
        fb = iter(chain_statuses(check_lines))
        new = []
        for i, st in enumerate(statuses):
            if st == "formula":
                new.append(st)
                continue
            f = next(fb)
            if st == "unparseable" and f != "unparseable":
                fallback_used.add(i)
                new.append(f)
            else:
                new.append(st)
        statuses = new
    wrong_idx = [i for i, st in enumerate(statuses) if st == "wrong"]
    first_wrong = wrong_idx[0] + 1 if wrong_idx else None
    n_unparse = statuses.count("unparseable")
    if sc and sc.mode == "consistency" and not q.steps:
        reasons.append("the verifier cannot check this question's working")
        conf -= 0.3
    if n_unparse:
        share = n_unparse / max(1, len(statuses))
        conf -= min(0.4, 0.25 * share + 0.1)
        reasons.append(f"{n_unparse} line(s) could not be checked automatically")
    if a.ocr_confidence < OCR_REVIEW_BELOW:
        conf -= 0.3
        reasons.append(f"handwriting was hard to read (OCR confidence {a.ocr_confidence:.2f})")

    awards: list[StepAward] = []
    shown = bool(steps) and not (len(steps) == 1 and steps[0].strip() == answer)

    # --- rule 2: right answer, nothing wrong
    if answer_correct and not wrong_idx:
        if q.require_working and q.steps and not shown:
            awards = [StepAward(desc=s.desc or (s.expect or s.formula or ""), kind=s.kind, marks=s.marks, awarded=0,
                                how="not_shown") for s in q.steps]
            reasons.append("correct answer without working")
            conf = min(conf, 0.6)
        else:
            for s in q.steps:
                hit = _point_hit(s, steps, statuses)
                awards.append(StepAward(desc=s.desc or (s.expect or s.formula or ""), kind=s.kind, marks=s.marks,
                                        awarded=s.marks, how="matched" if hit is not None else "alternative_method"))
        ans_marks = q.answer_marks or 0
    else:
        # --- rule 3: value points one by one
        last_matched = -1
        hits: list[Optional[int]] = []
        for k, s in enumerate(q.steps):
            hit = _point_hit(s, steps, statuses)
            hits.append(hit)
            if hit is not None:
                last_matched = k
        # the value point the error broke: the first one not shown. Follow-through only helps the points after it.
        broken = next((k for k, h in enumerate(hits) if h is None), len(hits))
        ft_lines = [i for i in range(len(steps)) if first_wrong is not None and i + 1 > first_wrong
                    and statuses[i] == "correct"]
        ft_budget = len(ft_lines)
        used_ft = False
        for k, s in enumerate(q.steps):
            desc = s.desc or (s.expect or s.formula or "")
            if hits[k] is not None:
                awards.append(StepAward(desc=desc, kind=s.kind, marks=s.marks, awarded=s.marks, how="matched"))
            elif s.kind == "M" and k > max(last_matched, broken) and ft_budget > 0:
                ft_budget -= 1
                used_ft = True
                awards.append(StepAward(desc=desc, kind=s.kind, marks=s.marks, awarded=s.marks, how="follow_through"))
            else:
                awards.append(StepAward(desc=desc, kind=s.kind, marks=s.marks, awarded=0,
                                        how="wrong" if wrong_idx else "not_shown"))
        if used_ft:
            conf -= 0.2
            reasons.append("follow-through marks given after an error: please confirm")
        ans_marks = (q.answer_marks or 0) if answer_correct else 0
        if not q.steps and not answer_correct and n_unparse:
            reasons.append("no value points in the scheme and the working could not be checked")
            conf = min(conf, 0.5)

    awarded = round(min(q.max_marks, sum(x.awarded for x in awards) + ans_marks), 2)
    if answer_note and answer_correct:
        reasons.append(f"answer {answer_note}: check the scheme's rule on form")
        conf = min(conf, 0.85)

    conf = round(max(0.0, min(1.0, conf)), 2)
    award = QuestionAward(
        qno=q.qno, max_marks=q.max_marks, awarded=awarded, attempted=True, answer_correct=answer_correct,
        first_wrong_step=first_wrong, step_status=statuses, step_awards=awards, answer_awarded=ans_marks,
        confidence=conf, needs_review=conf < REVIEW_BELOW, review_reasons=reasons,
        feedback=_feedback(q, answer_correct, first_wrong, steps, sc, awarded, fallback_used),
    )
    if judge is not None and award.needs_review:
        try:
            award.judge_suggestion = judge(q, a, award)
        except Exception as e:  # noqa: BLE001 - a judge failure must never block marking
            award.judge_suggestion = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
    return award


def _point_hit(s, steps: list[str], statuses: list[str]) -> Optional[int]:
    """Index of the first student line showing this value point, or None."""
    for i, line in enumerate(steps):
        if statuses[i] == "wrong":
            continue
        if s.formula:
            if _norm_text(s.formula) in _norm_text(line):
                return i
            continue
        if s.expect and line_matches(line, s.expect, value_ok=(s.kind == "A")):
            return i
    return None


def _feedback(q: SchemeQuestion, answer_correct, first_wrong, steps, sc, awarded, fallback_used=frozenset()) -> str:
    if answer_correct and first_wrong is None:
        return "Correct." if awarded >= q.max_marks else "Correct answer; show the working to get full marks."
    if first_wrong is not None:
        reason = ""
        if sc is not None:
            k = first_wrong - 1
            # map the line index back to the checker's own list (formula lines were skipped)
            checked = [i for i, s in enumerate(steps) if not _is_formula_line(s)]
            if k in fallback_used:
                reason = "this value does not equal the line before"
            elif k in checked:
                reason = sc.steps[checked.index(k)].reason
        tail = f" ({reason})" if reason else ""
        return f"Mistake in step {first_wrong}{tail}. Correct answer: {q.answer}."
    if answer_correct is False:
        return f"Final answer is wrong. Correct answer: {q.answer}."
    return "Please check this answer."
