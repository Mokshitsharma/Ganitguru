"""Sample-level verification used by the data generators and both engines."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .compare import CompareResult, compare
from .parse import parse_question
from .safe_eval import CalcError, calc
from .solvers import Answer, solve

CALC_RE = re.compile(r"<calc>(.*?)</calc>")


@dataclass
class CheckReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    truth: Answer | None = None

    @property
    def ok(self) -> bool:
        return not self.errors


def strip_calc(text: str) -> str:
    """'12 × 7 = <calc>12*7</calc>84' -> '12 × 7 = 84' (display form)."""
    return CALC_RE.sub("", text)


def check_calc_spans(step: str) -> list[str]:
    errs = []
    for m in CALC_RE.finditer(step):
        expr = m.group(1)
        try:
            want = calc(expr)
        except CalcError as e:
            errs.append(f"calc error in {expr!r}: {e}")
            continue
        after = step[m.end():]
        nxt = after[len(want): len(want) + 2]
        if not after.startswith(want) or (nxt[:1].isdigit() or
                                         (nxt[:1] == "." and nxt[1:2].isdigit())):
            errs.append(f"calc result mismatch: {expr!r} should give {want!r}, text has {after[:12]!r}")
    return errs


def verify_answer(answer_text: str, qtype: str, params: dict) -> tuple[CompareResult, Answer]:
    truth = solve(qtype, params)
    return compare(answer_text, truth.text, truth.kind), truth


def check_sample(s: dict, cross_parse: bool = True) -> CheckReport:
    rep = CheckReport()
    try:
        res, truth = verify_answer(s["final_answer"], s["qtype"], s["params"])
    except Exception as e:  # noqa: BLE001 - any solver failure invalidates the sample
        rep.errors.append(f"solver failed: {type(e).__name__}: {e}")
        return rep
    rep.truth = truth
    if not res.equal:
        rep.errors.append(f"final_answer {s['final_answer']!r} != truth {truth.text!r} ({res.note})")
    elif not res.exact_form:
        rep.errors.append(f"final_answer {s['final_answer']!r} not in required form ({res.note})")
    for i, st in enumerate(s.get("steps", []), 1):
        rep.errors += [f"step {i}: {e}" for e in check_calc_spans(st)]
    if cross_parse and s.get("parseable") and s.get("lang", "en") == "en":
        p = parse_question(s["question"])
        if p is None:
            rep.warnings.append("parser did not recognise question")
        else:
            try:
                t2 = solve(p.qtype, p.params)
                if not compare(t2.text, truth.text, truth.kind).equal:
                    rep.errors.append(f"parser ({p.qtype}) gives {t2.text!r}, generator truth {truth.text!r}")
            except Exception as e:  # noqa: BLE001
                rep.warnings.append(f"parsed {p.qtype} but solver failed: {e}")
    if s.get("kind") == "attempt":
        sc = compare(s["student_answer"], truth.text, truth.kind)
        if sc.equal != s["student_correct"]:
            rep.errors.append(f"student_correct={s['student_correct']} but verifier says {sc.equal}")
        fws, n = s.get("first_wrong_step"), len(s.get("student_steps", []))
        if s["student_correct"] and fws is not None:
            rep.errors.append("correct attempt must have first_wrong_step = null")
        if not s["student_correct"] and not (isinstance(fws, int) and 1 <= fws <= n):
            rep.errors.append(f"first_wrong_step {fws} out of range 1..{n}")
        if not re.fullmatch(r"\d+/\d+", s.get("marks", "")):
            rep.errors.append("marks must look like 'x/y'")
    return rep
