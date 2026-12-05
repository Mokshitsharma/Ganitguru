"""Deterministic verification of one notebook item. No LLM.

check_item(item) -> CheckResult with
  model_correct: "true" | "false" | "not_checkable"
  expected:      the recomputed answer (text)
  kind:          which rule checked it (expression, relation, rounding, place_value, conversion, ...)
  first_wrong_step, error_type, error_reason (only when model_correct == "false")

The checker is conservative: if it does not recognise the question it says not_checkable rather than guess.
Exact arithmetic uses fractions.Fraction (verifier.safe_eval); algebraic identities use SymPy.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any

import sympy as sp

from ..verifier.fmt import indian_commas, international_commas
from ..verifier.safe_eval import CalcError, safe_eval, to_sympy
from .numbers import PLACES, grouping, parse_numeral, parse_quantity, round_to

ERROR_TYPES = ("conceptual", "procedural", "calculation", "place_value_notation", "transcription", "incomplete")
REL = {"<": lambda a, b: a < b, ">": lambda a, b: a > b, "=": lambda a, b: a == b,
       "≤": lambda a, b: a <= b, "≥": lambda a, b: a >= b, "≠": lambda a, b: a != b}


@dataclass
class CheckResult:
    model_correct: str = "not_checkable"
    expected: str | None = None
    kind: str = "none"
    detail: str = ""
    first_wrong_step: int | None = None   # 1-based index into student_steps
    error_type: str | None = None
    error_reason: str | None = None
    notation_flag: str | None = None
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ text normalisation
def norm(s: str | None) -> str:
    if not s:
        return ""
    s = str(s)
    for a, b in (("×", "*"), ("✕", "*"), ("·", "*"), ("÷", "/"), ("−", "-"), ("–", "-"), ("—", "-"),
                 ("[", "("), ("]", ")"), ("{", "("), ("}", ")"), ("＝", "="), ("&lt;", "<"), ("&gt;", ">")):
        s = s.replace(a, b)
    # 'x' / 'X' used as times between numbers or brackets
    s = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", " * ", s)
    return s.strip()


def _strip_commas_in_numbers(s: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", s)


_ARITH = re.compile(r"^[\d\s.,+\-*/()]+$")


def numeric_value(seg: str) -> Fraction | None:
    """Exact value of an arithmetic expression or a written quantity; None if it is neither."""
    t = norm(seg).strip().rstrip(".").strip()
    t = re.sub(r"^(?:rs\.?|₹)\s*", "", t, flags=re.I)
    if not t:
        return None
    if _ARITH.match(t) and re.search(r"\d", t):
        if "," in t and not re.search(r"[+\-*/()]", t.lstrip("-")):
            return parse_numeral(t)  # a lone numeral: commas must be a valid grouping
        try:
            return safe_eval(_strip_commas_in_numbers(t))
        except (CalcError, ZeroDivisionError, SyntaxError, ValueError, OverflowError):
            return None
    return parse_quantity(t)


def symbolic_value(seg: str):
    t = norm(seg)
    # algebra only: letters as variables ('ab' = a*b), operators present, no word of 4+ letters
    if not re.search(r"[a-z]", t) or re.search(r"[a-z]{4,}", t, flags=re.I)             or not re.fullmatch(r"[a-z0-9\s+\-*/().^]+", t) or not re.search(r"[+\-*/()^]|\d[a-z]|[a-z]{2}", t):
        return None
    try:
        return to_sympy(_strip_commas_in_numbers(t))
    except Exception:  # noqa: BLE001
        return None


def equal_values(a, b) -> bool:
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return a == b
    try:
        return sp.simplify(sp.sympify(a) - sp.sympify(b)) == 0
    except Exception:  # noqa: BLE001
        return False


def value_any(seg: str):
    v = numeric_value(seg)
    return v if v is not None else symbolic_value(seg)


def fmt(v) -> str:
    if isinstance(v, Fraction):
        if v.denominator == 1:
            n = int(v)
            return f"{n}" if abs(n) < 10000 else f"{indian_commas(n)} (intl {international_commas(n)})"
        return f"{v.numerator}/{v.denominator}"
    return str(v)


_EXPR_IN_TEXT = re.compile(r"[\d(][\d\s.,+\-*/()]*[+\-*/][\d\s.,+\-*/()]*[\d)]")


def find_expression(text: str) -> str | None:
    """Longest arithmetic expression inside a sentence ('Find 5 × (3 + 2) + 7 × 8 + 3.')."""
    t = norm(text)
    best = None
    for m in _EXPR_IN_TEXT.finditer(t):
        cand = m.group(0).strip()
        if cand.count("(") != cand.count(")"):
            continue
        if numeric_value(cand) is not None and (best is None or len(cand) > len(best)):
            best = cand
    return best


# ------------------------------------------------------------------ wrong-procedure models (for error types)
def left_to_right(expr: str) -> Fraction | None:
    """Value if the student ignores operator precedence (but respects brackets)."""
    t = _strip_commas_in_numbers(norm(expr)).replace(" ", "")

    def flat(s: str) -> Fraction | None:
        toks = re.findall(r"\d+(?:\.\d+)?|[+\-*/]", s)
        if not toks or "".join(toks) != s:
            return None
        try:
            acc = Fraction(toks[0])
            for op, n in zip(toks[1::2], toks[2::2]):
                n = Fraction(n)
                acc = acc + n if op == "+" else acc - n if op == "-" else acc * n if op == "*" else acc / n
            return acc
        except (ValueError, ZeroDivisionError):
            return None

    for _ in range(20):
        m = re.search(r"\(([^()]*)\)", t)
        if not m:
            break
        inner = flat(m.group(1))
        if inner is None:
            return None
        t = t[:m.start()] + (str(inner) if inner >= 0 else f"0{inner}") + t[m.end():]
        if inner.denominator != 1:
            return None
    return flat(t)


def ignore_brackets(expr: str) -> Fraction | None:
    t = _strip_commas_in_numbers(norm(expr)).replace("(", "").replace(")", "")
    try:
        return safe_eval(t)
    except Exception:  # noqa: BLE001
        return None


def _digits(v: Fraction) -> str:
    return str(abs(v.numerator)).rstrip("0") if v.denominator == 1 else ""


def classify_wrong_value(got: Fraction, exp: Fraction, expr: str | None = None) -> tuple[str, str]:
    """Error type for a wrong numeric answer, with the reason."""
    if expr:
        ltr = left_to_right(expr)
        if ltr is not None and ltr == got and ltr != exp:
            return "procedural", f"matches left-to-right evaluation ignoring precedence ({fmt(ltr)})"
        ib = ignore_brackets(expr)
        if ib is not None and ib == got and ib != exp:
            return "procedural", f"matches the value with brackets ignored ({fmt(ib)})"
    if got == -exp and exp != 0:
        return "conceptual", "sign error: magnitude correct, sign wrong"
    if got != 0 and exp != 0 and got.denominator == exp.denominator == 1:
        ratio = got / exp
        k = ratio if abs(ratio) >= 1 else 1 / ratio
        if k > 1 and k.denominator == 1 and re.fullmatch(r"10+", str(k.numerator)):
            return "place_value_notation", f"right digits, off by a factor of {k.numerator} (place value)"
        if _digits(got) == _digits(exp) and _digits(got):
            return "place_value_notation", "same digits, different place value"
        if sorted(str(abs(got.numerator))) == sorted(str(abs(exp.numerator))) and got != exp:
            return "transcription", "same digits in a different order (digits swapped)"
    return "calculation", "arithmetic slip: value differs from the recomputed result"


# ------------------------------------------------------------------ step chain checking
def split_relation(s: str) -> list[tuple[str, str]]:
    """'a = b < c' -> [('', 'a'), ('=', 'b'), ('<', 'c')]"""
    parts = re.split(r"(<=|>=|≤|≥|≠|=|<|>)", s)
    out, op = [], ""
    for p in parts:
        if p in ("<=", ">=", "≤", "≥", "≠", "=", "<", ">"):
            op = {"<=": "≤", ">=": "≥"}.get(p, p)
        else:
            out.append((op, p.strip()))
            op = ""
    return out


def check_chain(steps: list[str], expected, start_expr: str | None) -> tuple[int | None, str]:
    """First step (1-based) whose value breaks the equality chain from the question to the answer.

    A step that starts with '=' or whose first part equals the running value continues the chain; every
    part of it must equal the expected value. Any other step is a side calculation ('7 × 8 = 56') and must
    only be consistent with itself.
    """
    for i, raw in enumerate(steps, 1):
        segs = [(op, s) for op, s in split_relation(norm(raw)) if s]
        if not segs:
            continue
        if any(op in "<>≤≥≠" and op for op, _ in segs):
            continue  # relation steps are checked by the relation rule
        vals = [value_any(s) for _, s in segs]
        known = [(s, v) for (_, s), v in zip(segs, vals) if v is not None]
        if not known:
            continue
        continues = norm(raw).lstrip().startswith("=") or equal_values(known[0][1], expected) or (
            i == 1 and start_expr is not None and norm(known[0][0]).replace(" ", "") == norm(start_expr).replace(" ", ""))
        if continues:
            for s, v in known:
                if not equal_values(v, expected):
                    return i, f"step {i}: '{s}' = {fmt(v)}, should equal {fmt(expected)}"
        else:
            base = known[0][1]
            for s, v in known[1:]:
                if not equal_values(v, base):
                    return i, f"step {i} (side calculation): '{known[0][0]}' = {fmt(base)}, not '{s}'"
    return None, ""


# ------------------------------------------------------------------ rules
def _texts(item: dict) -> tuple[str, list[str], str]:
    q = item.get("question_text") or ""
    steps = [s for s in (item.get("student_steps") or []) if s and s.strip() and s.strip().lower() != "unclear"]
    fa = item.get("final_answer") or ""
    if fa.strip().lower() == "unclear":
        fa = ""
    return q, steps, fa


def _answer_value(fa: str):
    """The value the student finally gave: last side of 'a = b' if there is one."""
    if not fa:
        return None
    segs = [s for _, s in split_relation(norm(fa)) if s]
    for s in reversed(segs):
        v = value_any(s)
        if v is not None:
            return v
    return None


def rule_rounding(q: str, steps: list[str], fa: str) -> CheckResult | None:
    ql = q.lower()
    m = re.search(r"(?:nearest|round(?:ed|ing)?\s*(?:off)?\s*to(?:\s*the)?(?:\s*nearest)?)\s+"
                  r"(ten\s+thousands?|ten\s+lakhs?|ten\s+crores?|hundred\s+thousand|ten\s+million|hundred\s+million|"
                  r"tens?|hundreds?|thousands?|lakhs?|crores?|million|billion)", ql)
    if not m:
        return None
    place_word = re.sub(r"\s+", " ", m.group(1))
    place = PLACES.get(place_word)
    nums = [n for n in re.findall(r"\d[\d,]*", q) if parse_numeral(n) is not None and len(n.replace(",", "")) >= 2]
    if not place or len(nums) != 1:
        return None
    n = parse_numeral(nums[0])
    exp = round_to(n, place)
    r = CheckResult(kind="rounding", expected=fmt(Fraction(exp)), detail=f"{nums[0]} to nearest {place_word} = {exp}")
    got = _answer_value(fa)
    if got is None:
        return _incomplete(r, fa, steps)
    if got == exp:
        r.model_correct = "true"
        return r
    r.model_correct = "false"
    other = {p: round_to(n, v) for p, v in PLACES.items()}
    wrong_place = next((p for p, v in other.items() if v == got and PLACES[p] != place), None)
    if wrong_place:
        r.error_type, r.error_reason = "conceptual", f"rounded to the nearest {wrong_place} instead of {place_word}"
    elif got == (n // place) * place:
        r.error_type, r.error_reason = "procedural", "truncated (cut off digits) instead of rounding"
    else:
        r.error_type, r.error_reason = classify_wrong_value(Fraction(got), Fraction(exp))
    return r


def rule_place_value(q: str, steps: list[str], fa: str) -> CheckResult | None:
    m = re.search(r"(place|face)\s+value\s+of\s+(?:the\s+digit\s+)?(\d)\s+in\s+(\d[\d,]*)", q.lower())
    if not m:
        return None
    kind, d, num = m.group(1), m.group(2), m.group(3).replace(",", "")
    if num.count(d) != 1:
        return None  # digit occurs more than once: which one is meant is on the page (underline), not in the text
    pos = len(num) - 1 - num.index(d)
    exp = int(d) if kind == "face" else int(d) * 10**pos
    r = CheckResult(kind=f"{kind}_value", expected=fmt(Fraction(exp)), detail=f"{kind} value of {d} in {m.group(3)}")
    got = _answer_value(fa)
    if got is None:
        return _incomplete(r, fa, steps)
    if got == exp:
        r.model_correct = "true"
        return r
    r.model_correct = "false"
    if kind == "place" and got == int(d):
        r.error_type, r.error_reason = "conceptual", "gave the face value instead of the place value"
    else:
        r.error_type, r.error_reason = "place_value_notation", f"place value given as {fmt(got)}, expected {exp}"
    return r


_GREATER = r"(?:greater|greatest|bigger|biggest|larger|largest|more)"
_SMALLER = r"(?:smaller|smallest|less|lesser|least)"


def rule_relation(q: str, steps: list[str], fa: str) -> CheckResult | None:
    """'640 crore < 60 billion', '1 lakh = 100 thousands', '5 × (3+2) = 5×3 + 5×2' (distributive), or a blank
    in the question filled with a symbol."""
    stmt = None
    fan = norm(fa)
    if re.search(r"[<>=≤≥≠]", fan) and len([s for _, s in split_relation(fan) if s]) >= 2:
        stmt = fan
    elif fan in ("<", ">", "=") and re.search(r"_{2,}|\?|\.\.\.|…|\bbox\b|□", q):
        stmt = re.sub(r"_{2,}|\?|\.\.\.|…|□", f" {fan} ", norm(q), count=1)
    if stmt is None:
        return None
    segs = [(op, s) for op, s in split_relation(stmt) if s]
    vals = [value_any(s) for _, s in segs]
    if len(segs) < 2 or any(v is None for v in vals):
        return None
    ops = [op for op, _ in segs[1:]]
    has_ineq = any(op in "<>≤≥≠" for op in ops)
    symbolic = any(not isinstance(v, Fraction) for v in vals)
    if has_ineq and symbolic:
        return None
    kind = "comparison" if has_ineq else ("identity" if symbolic else "equality")
    r = CheckResult(kind=kind, detail="; ".join(f"{s} = {fmt(v)}" for (_, s), v in zip(segs, vals)))
    truth = True
    for (op, s), a, b in zip(segs[1:], vals[:-1], vals[1:]):
        ok = equal_values(a, b) if op == "=" else REL[op](a, b)
        truth &= bool(ok)
    if has_ineq:
        a, b = vals[0], vals[-1]
        r.expected = f"{segs[0][1]} {'<' if a < b else '>' if a > b else '='} {segs[-1][1]}"
    else:
        r.expected = fmt(vals[0])
    r.model_correct = "true" if truth else "false"
    if not truth:
        conv_err = _wrong_conversion(steps)
        if conv_err:
            r.error_type, r.error_reason = "place_value_notation", conv_err
        elif has_ineq:
            r.error_type, r.error_reason = "conceptual", "comparison sign does not match the values"
        elif symbolic:
            r.error_type, r.error_reason = "procedural", "expansion / distributive step does not give an equal expression"
        else:
            r.error_type, r.error_reason = classify_wrong_value(vals[-1], vals[0], segs[0][1])
    return r


def _wrong_conversion(steps: list[str]) -> str | None:
    """A step converting between forms ('640 crore = 640,00,000') whose sides differ by a power of ten."""
    for i, raw in enumerate(steps, 1):
        segs = [s for op, s in split_relation(norm(raw)) if s and (op in ("", "="))]
        vals = [numeric_value(s) for s in segs]
        if len(vals) >= 2 and all(isinstance(v, Fraction) and v for v in vals[:2]) and vals[0] != vals[1]:
            k = max(vals[0], vals[1]) / min(vals[0], vals[1])
            if k.denominator == 1 and re.fullmatch(r"10+", str(k.numerator)):
                return f"step {i}: '{segs[0]}' written as '{segs[1]}' (off by a factor of {k.numerator})"
    return None


def rule_which(q: str, steps: list[str], fa: str) -> CheckResult | None:
    """'Which is greater: 5,00,000 or 4,99,999?' answered with one of the two."""
    ql = norm(q).lower()
    want = "max" if re.search(_GREATER, ql) else "min" if re.search(_SMALLER, ql) else None
    if not want or " or " not in ql:
        return None
    left, right = ql.rsplit(" or ", 1)
    left = re.split(r":|,(?!\d)|\b(?:is|between)\b", left)[-1]   # not the commas inside 5,00,000
    right = right.rstrip("?. ")
    a, b = numeric_value(left), numeric_value(right)
    got = _answer_value(fa)
    if a is None or b is None or a == b:
        return None
    exp = max(a, b) if want == "max" else min(a, b)
    r = CheckResult(kind="comparison", expected=fmt(exp), detail=f"{left.strip()} = {fmt(a)}; {right.strip()} = {fmt(b)}")
    if got is None:
        return _incomplete(r, fa, steps)
    r.model_correct = "true" if got == exp else "false"
    if got != exp:
        if got in (a, b):
            r.error_type, r.error_reason = "conceptual", "chose the other number"
        else:
            r.error_type, r.error_reason = classify_wrong_value(Fraction(got), Fraction(exp))
    return r


def rule_conversion(q: str, steps: list[str], fa: str) -> CheckResult | None:
    """Number names <-> numerals, regrouping between Indian and international systems."""
    ql = q.lower()
    if not re.search(r"\b(words?|figures?|numerals?|number names?|indian|international|american|commas?|"
                     r"place value chart|expanded|standard form)\b", ql):
        return None
    body = re.sub(r"^.*?(?:words?|figures?|numerals?|names?|system|commas?|form)\s*[:\-]?\s*", "", norm(q), flags=re.I)
    src = numeric_value(body.rstrip("?. ")) if body else None
    if src is None:
        nums = [n for n in re.findall(r"\d[\d,]{3,}", q) if parse_numeral(n) is not None]
        src = parse_numeral(nums[0]) if len(nums) == 1 else None
    if src is None:
        return None
    r = CheckResult(kind="conversion", expected=fmt(src), detail=f"value of the given number = {fmt(src)}")
    got = _answer_value(fa)
    if got is None:
        return _incomplete(r, fa, steps)
    want_sys = "indian" if "indian" in ql else "international" if re.search("international|american", ql) else None
    fa_num = next((n for n in re.findall(r"\d[\d,]*", fa) if "," in n), None)
    if fa_num:
        g = grouping(fa_num)
        if want_sys and g not in (want_sys, "both"):
            r.model_correct = "false"
            r.error_type = "place_value_notation"
            r.error_reason = f"commas in '{fa_num}' are not {want_sys} grouping (expected " \
                             f"{indian_commas(int(src)) if want_sys == 'indian' else international_commas(int(src))})"
            return r
    if got == src:
        r.model_correct = "true"
        return r
    r.model_correct = "false"
    r.error_type, r.error_reason = classify_wrong_value(Fraction(got), Fraction(src))
    if r.error_type == "calculation":
        r.error_type, r.error_reason = "place_value_notation", "number name and numeral do not match"
    return r


def join_vertical(steps: list[str]) -> list[str]:
    """Column working: ['1,06,000', '- 1,00,000', '6,000'] -> ['1,06,000 - 1,00,000', '6,000']."""
    out: list[str] = []
    for line in steps:
        t = norm(line).strip()
        if out and re.fullmatch(r"[+\-*]\s*\d[\d,]*", t) and re.fullmatch(r"(?:.*[+\-*]\s*)?\d[\d,]*", norm(out[-1]).strip()):
            out[-1] = f"{norm(out[-1]).strip()} {t}"
        else:
            out.append(line)
    return out


def rule_expression(q: str, steps: list[str], fa: str) -> CheckResult | None:
    """An arithmetic expression in the question (or the first step), evaluated exactly; steps chained."""
    expr = find_expression(q) if q else None
    src = "question"
    if expr is None and steps:
        for n, line in enumerate(join_vertical(steps), 1):
            first = [s for op, s in split_relation(norm(line)) if s]
            if first and numeric_value(first[0]) is not None and re.search(r"[+\-*/]", first[0].lstrip("-")):
                expr, src = first[0], f"working line {n}"
                break
    if expr is None:
        return None
    exp = numeric_value(expr)
    if exp is None:
        return None
    r = CheckResult(kind="expression", expected=fmt(exp), detail=f"{expr} = {fmt(exp)} (from {src})")
    got = _answer_value(fa) if fa else None
    if got is None and steps:
        # no final answer written: accept a plain result at the end of the working ('= 84'), not an expression
        last = [s for _, s in split_relation(norm(steps[-1])) if s]
        if last and not re.search(r"[+*/()]|(?<=\d)\s*-", last[-1]):
            got = numeric_value(last[-1])
    if got is None:
        return _incomplete(r, fa, steps)
    k, why = check_chain(steps, exp, expr)
    if equal_values(got, exp):
        r.model_correct = "true"
        if k:
            r.notation_flag = f"final answer right but {why}"
        return r
    r.model_correct = "false"
    r.first_wrong_step = k
    if q and steps and src == "question":
        first = [s for _, s in split_relation(norm(steps[0])) if s]
        fv = numeric_value(first[0]) if first else None
        if fv is not None and fv != exp and re.search(r"[+\-*/]", first[0]) and \
                sorted(re.findall(r"\d+", first[0])) != sorted(re.findall(r"\d+", _strip_commas_in_numbers(expr))):
            r.error_type, r.error_reason = "transcription", f"question copied into step 1 as '{first[0]}' (numbers differ from '{expr}')"
            return r
    if isinstance(got, Fraction):
        r.error_type, r.error_reason = classify_wrong_value(got, exp, expr)
        if r.error_type == "calculation" and k:
            r.error_reason = why
        if steps and r.error_type == "calculation":
            last = _answer_value(steps[-1])
            if isinstance(last, Fraction) and last == exp and fa:
                r.error_type, r.error_reason = "transcription", f"last step reaches {fmt(exp)} but final answer is written as '{fa}'"
    else:
        r.error_type, r.error_reason = "procedural", "answer is not an equivalent expression"
    return r


_BUTTON_WORDS = {"ten": 10, "hundred": 100, "thousand": 1000, "lakh": 100000}


def rule_button_presses(q: str, steps: list[str], fa: str, context: str = "") -> CheckResult | None:
    """Ganita Prakash 7, Ch 1: 'The Tedious Ten has only a +10 button. How many times must it be pressed to show
    3,700?' Sub-items often carry only the target ('3,700 ?'); the button comes from the parent question."""
    both = f"{context} {q}"
    if not re.search(r"how\s+many\s+times", both, flags=re.I):
        return None
    m = re.search(r"\+\s*(\d[\d,]*)", norm(both))
    button = parse_numeral(m.group(1)) if m else None
    if button is None:
        w = re.search(r"\b(ten|hundred|thousand|lakh)\b", both, flags=re.I)
        button = Fraction(_BUTTON_WORDS[w.group(1).lower()]) if w else None
    target = numeric_value(re.sub(r"[?]", "", q).strip()) if q else None
    if not button or target is None:
        return None
    exp = target / button
    r = CheckResult(kind="button_presses", expected=f"{fmt(exp)} times",
                    detail=f"{fmt(target)} / +{fmt(button)} button = {fmt(exp)} presses (button from the question)")
    ans = re.sub(r"\btimes?\b", "", fa or "", flags=re.I).strip()
    got = numeric_value(ans) if ans else None
    if got is None:
        return _incomplete(r, fa, steps)
    r.model_correct = "true" if got == exp else "false"
    if got != exp:
        r.error_type, r.error_reason = classify_wrong_value(Fraction(got), Fraction(exp))
    return r


def _incomplete(r: CheckResult, fa: str, steps: list[str]) -> CheckResult:
    if not fa and not steps:
        r.model_correct, r.detail = "not_checkable", r.detail + "; nothing written"
        return r
    r.model_correct = "false"
    r.error_type, r.error_reason = "incomplete", "no final answer could be read from the working"
    return r


RULES = (rule_button_presses, rule_rounding, rule_place_value, rule_which, rule_relation, rule_conversion,
         rule_expression)


def check_item(item: dict[str, Any]) -> CheckResult:
    """Verify one extracted item (dict with question_text, student_steps, final_answer, item_type, ...)."""
    itype = item.get("item_type")
    if itype == "definition":
        return CheckResult(kind="definition", detail="scored by the definition rubric")
    q, steps, fa = _texts(item)
    if item.get("left_blank_or_question_mark") == "yes" and not fa and not steps:
        r = CheckResult(kind="blank", detail="left blank or marked '?'")
        return r
    for rule in RULES:
        try:
            r = rule(q, steps, fa, item.get("context") or "") if rule is rule_button_presses else rule(q, steps, fa)
        except (ArithmeticError, ValueError, TypeError) as e:  # a malformed page must not stop the run
            r = CheckResult(kind=rule.__name__.removeprefix("rule_"), detail=f"checker error: {type(e).__name__}: {e}")
        if r is not None:
            if r.model_correct == "false" and r.error_type not in ERROR_TYPES:
                r.error_type, r.error_reason = "calculation", r.error_reason or "value differs"
            return r
    return CheckResult(kind="none", detail="no deterministic rule recognises this item")
