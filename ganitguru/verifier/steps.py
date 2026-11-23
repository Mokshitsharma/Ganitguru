"""Deterministic checking of a student's working, step by step.

check_steps(question, student_steps) parses every '=' side of every step and checks it with the same
equivalence rules as the answer checker (exact fractions, mixed numbers, decimals, percentages, units,
algebraic equivalence via SymPy, equation solution sets).

Rules
  * A step that starts with '=' continues the previous step: every side must equal the previous value.
  * A standalone step must be internally consistent (all its sides equal). Its value must then match the
    previous step, or the question's own expression for step 1. One exception: a consistent multi-side step
    that matches neither is treated as a side calculation (e.g. 'LCM = 12' or '3 × 3 = 9'). It counts as
    correct and does not move the chain.
  * Equation questions ('2x + 3 = 11'): each step that is an equation in the variable must have the same
    solution as the previous equation; purely numeric lines are checked for internal consistency.
  * A step containing words, or anything else the parser cannot read, is 'unparseable'. Pure labels such as
    'Area' or 'HCF' in 'Area = 12 × 5' are ignored, not counted as unparseable.
Statuses: 'correct' | 'wrong' | 'unparseable'.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Union

import sympy as sp

from .compare import _PREFIX_MONEY, _UNIT_RE, _UNITS, clean
from .parse import parse_question
from .safe_eval import CalcError, normalize, safe_eval, to_sympy
from .solvers import solve

Value = Union[Fraction, sp.Expr]

LABEL = re.compile(r"^[A-Za-z][A-Za-z .'’()-]*$")  # 'Area', 'HCF', 'Cost of one pen', 'Perimeter (P)'
# questions whose working is a chain of values equal to the answer (formulas, sums, percentages, money)
NUMERIC_QTYPES = {"arith", "fraction_op", "percent_of", "evaluate_expr", "power", "sqrt", "cbrt", "to_decimal",
                  "simple_interest", "unitary", "inverse_unitary", "percent_change", "percent_change_abs",
                  "profit_loss", "profit_loss_percent", "discount_price", "divide_in_ratio", "perimeter_rect",
                  "area_rect", "perimeter_square", "area_square", "area_triangle", "area_parallelogram",
                  "area_trapezium", "rect_missing_side", "fencing_cost", "complement", "supplement",
                  "triangle_third_angle", "quadrilateral_fourth_angle", "hypotenuse", "leg", "mean", "sum_odd"}


@dataclass
class Q:
    """A parsed side of a step: value plus optional unit (dimension + factor to base unit)."""
    v: Value
    dim: Optional[str] = None
    factor: Fraction = Fraction(1)
    unit: Optional[str] = None


@dataclass
class StepResult:
    index: int  # 1-based
    text: str
    status: str  # correct | wrong | unparseable
    reason: str = ""


@dataclass
class StepCheck:
    steps: list[StepResult]
    mode: str  # numeric | expression | equation | consistency
    reference: Optional[str] = None

    @property
    def first_wrong(self) -> Optional[int]:
        return next((s.index for s in self.steps if s.status == "wrong"), None)

    @property
    def first_unparseable(self) -> Optional[int]:
        return next((s.index for s in self.steps if s.status == "unparseable"), None)

    @property
    def statuses(self) -> list[str]:
        return [s.status for s in self.steps]


# ------------------------------------------------------------------------------------------ parsing
def _prep(s: str, numeric_x: bool) -> str:
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/").replace("·", "*")
    if numeric_x:  # in a sum with no unknown, '12 x 7' means 12 × 7
        s = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", "*", s)
    s = re.sub(r"\bof\b", "*", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    s = re.sub(r"(?<![\d./])(\d+)\s+(\d+)\s*/\s*(\d+)(?![\d.])", r"(\1+\2/\3)", s)  # mixed number 1 7/12
    s = re.sub(r"(?<![\d.)])(\d+)\s*/\s*(\d+)(?![\d.(])", r"(\1/\2)", s)  # 3/4 ÷ 2/5 = (3/4) ÷ (2/5)
    s = re.sub(r"(\d),(\d{2,3})\b", r"\1\2", s)  # 1,23,456
    return s


def parse_side(text: str, numeric_x: bool = True) -> Optional[Q]:
    s = clean(text).strip().rstrip(",;")
    if not s:
        return None
    unit = None
    if "°" in s:  # angles: '90° − 27°' -> degrees for the whole side
        unit, s = "°", s.replace("°", "").strip()
    m = _PREFIX_MONEY.match(s)
    if m:
        unit, s = "₹", s[m.end():]
    m = _UNIT_RE.search(s)
    if m:
        unit = unit or m.group(1)
        s = s[: m.start()].strip()
    s = _prep(s, numeric_x)
    if re.search(r"[A-Za-z]{2,}", re.sub(r"sqrt|cbrt", "", s)):
        return None  # words: not something we can check
    dim, factor = (None, Fraction(1))
    if unit:
        dim, factor = _UNITS.get(unit.lower(), _UNITS.get(unit, (None, Fraction(1))))
    try:
        return Q(safe_eval(s), dim, factor, unit)
    except (CalcError, ZeroDivisionError, ValueError, SyntaxError):
        pass
    try:
        e = to_sympy(s)
    except (CalcError, ZeroDivisionError, ValueError, SyntaxError, TypeError):
        return None
    if numeric_x and e.free_symbols:
        return None  # a formula like 'l × b' in a plain-number sum: readable, but not checkable
    return Q(e, dim, factor, unit)


def _is_label(side: str) -> bool:
    side = side.strip()
    return bool(side) and bool(LABEL.match(side)) and not re.fullmatch(r"[a-z]", side) and \
        not re.search(r"\d", side)


def _sides(step: str) -> tuple[bool, list[str], Optional[str]]:
    """(continues the line above?, value sides, label) - 'Area = 12 × 5' -> (False, ['12 × 5'], 'Area')."""
    s = step.strip()
    cont = s.startswith("=")
    parts = [p.strip() for p in s.split("=")]
    parts = [p for p in parts if p]
    label = None
    if parts and _is_label(parts[0]) and len(parts) > 1:
        label, parts = parts[0], parts[1:]
    return cont, parts, label


_STOP = {"the", "of", "a", "an", "and", "to", "in", "for", "on", "is", "one", "each", "per", "total", "new", "final",
         "answer", "ans"}


def _names_asked_quantity(label: Optional[str], question: str) -> bool:
    """'Mean' in 'Find the mean of ...' -> the asked quantity; 'Sum' or 'LCM' there -> a side quantity.
    'Answer'/'Ans' always names the asked quantity."""
    if label is None:
        return True
    words = [w for w in re.findall(r"[a-z]+", label.lower())]
    if any(w in ("answer", "ans") for w in words):
        return True
    q = question.lower()
    content = [w for w in words if w not in _STOP]
    return bool(content) and all(re.search(rf"\b{re.escape(w)}", q) for w in content)


def _as_sympy(v: Value):
    return sp.Rational(v.numerator, v.denominator) if isinstance(v, Fraction) else v


def equal(a: Q, b: Q, target: Optional[Q] = None) -> bool:
    """Same equivalence rules as the answer checker, with units."""
    if a.dim and b.dim:
        if a.dim != b.dim:
            return False
        return _val_eq(a.v * a.factor if isinstance(a.v, Fraction) else _as_sympy(a.v) * _as_sympy(a.factor),
                       b.v * b.factor if isinstance(b.v, Fraction) else _as_sympy(b.v) * _as_sympy(b.factor))
    if _val_eq(a.v, b.v):
        return True
    # one side without a unit: allow it to be the value in the question's target unit
    if target is not None and target.dim and (a.dim or b.dim) and isinstance(a.v, Fraction) and isinstance(b.v, Fraction):
        u, n = (a, b) if a.dim else (b, a)
        return u.dim == target.dim and u.v * u.factor == n.v * target.factor
    return False


def _val_eq(x: Value, y: Value) -> bool:
    if isinstance(x, Fraction) and isinstance(y, Fraction):
        return x == y
    try:
        return sp.simplify(sp.expand(_as_sympy(x) - _as_sympy(y))) == 0
    except (TypeError, ValueError, sp.SympifyError):
        return False


# ------------------------------------------------------------------------------------------ reference
_CONVERT = re.compile(r"(?:convert|express|change|write)\s+(-?\d+(?:\.\d+)?)\s*([a-z²³^0-9.]+)\s+(?:in|into|to|as)\s+([a-z²³^0-9.]+)",
                      re.IGNORECASE)


def _reference(question: str) -> tuple[str, Optional[Q], Optional[str], Optional[Q]]:
    """(mode, reference value, equation variable, target unit) for a question."""
    m = _CONVERT.search(question)
    if m and m.group(2).lower() in _UNITS and m.group(3).lower() in _UNITS:
        ref = parse_side(f"{m.group(1)} {m.group(2)}")
        tgt_dim, tgt_f = _UNITS[m.group(3).lower()]
        return "numeric", ref, None, Q(Fraction(1), tgt_dim, tgt_f, m.group(3))
    p = parse_question(question)
    if p is None:
        eq = _embedded_equation(question)  # e.g. a Hindi question around '5m + 8 = -8m + 34'
        if eq:
            p = parse_question(f"Solve: {eq}")
    if p is None:
        return "consistency", None, None, None
    if p.qtype == "solve_linear":
        lhs, rhs = p.params["equation"].split("=")
        x = sp.Symbol(p.params["var"])
        sol = sp.solve(sp.Eq(to_sympy(lhs), to_sympy(rhs)), x)
        return "equation", (Q(sp.nsimplify(sol[0])) if len(sol) == 1 else None), p.params["var"], None
    if p.qtype == "expand":
        return "expression", Q(to_sympy(p.params["expr"])), None, None
    if p.qtype in NUMERIC_QTYPES:
        try:
            ans = solve(p.qtype, p.params)
            ref = parse_side(ans.text.replace(" ", " "))
            if ref is None:
                ref = parse_side(p.params.get("expr", ""))
            return "numeric", ref, None, None
        except Exception:  # noqa: BLE001
            return "consistency", None, None, None
    return "consistency", None, None, None  # e.g. HCF: steps are factorisations, not equal to the answer


def _embedded_equation(question: str) -> Optional[str]:
    """An equation in one letter written inside text in any language."""
    for m in re.finditer(r"[0-9a-z+\-−×÷*/(). ]*=[0-9a-z+\-−×÷*/(). ]*", question):
        seg = m.group(0).strip()
        letters = set(re.findall(r"[a-z]", seg))
        if len(letters) == 1 and re.search(r"\d", seg) and seg.count("=") == 1 and not seg.startswith("="):
            return seg
    return None


# ------------------------------------------------------------------------------------------ main
def _solve_equation(lhs: str, rhs: str, var: str) -> Optional[sp.Expr]:
    try:
        x = sp.Symbol(var)
        sol = sp.solve(sp.Eq(to_sympy(_prep(lhs, False)), to_sympy(_prep(rhs, False))), x)
    except (CalcError, ValueError, TypeError, NotImplementedError, SyntaxError, ZeroDivisionError):
        return None
    return sp.nsimplify(sol[0]) if len(sol) == 1 else None


def check_steps(question: str, student_steps: list[str]) -> StepCheck:
    mode, ref, var, target = _reference(question)
    numeric_x = mode in ("numeric", "consistency")  # no unknowns: letters are formulas, 'x' means times
    out: list[StepResult] = []
    side_vals: dict[int, Q] = {}
    prev: Optional[Q] = ref
    for i, raw in enumerate(student_steps, 1):
        text = raw.strip()
        cont, sides_txt, label = _sides(text)
        if not sides_txt:
            out.append(StepResult(i, raw, "unparseable", "empty step"))
            continue
        if mode == "equation" and var and not cont and len(sides_txt) >= 2 and re.search(rf"\b{var}\b|\d{var}\b", text):
            sol = _solve_equation(sides_txt[0], sides_txt[1], var)
            if sol is None:
                out.append(StepResult(i, raw, "unparseable", "could not solve this equation"))
                continue
            rest = [parse_side(s, False) for s in sides_txt[1:]]
            if len(rest) > 1 and (None in rest or not all(equal(rest[0], r) for r in rest[1:])):
                out.append(StepResult(i, raw, "wrong", "the two sides of the working do not match"))
                prev = Q(sol)
                continue
            if prev is not None and not _val_eq(sol, prev.v):
                out.append(StepResult(i, raw, "wrong", f"this equation gives {var} = {sol}, but the step before "
                                                       f"gives {var} = {prev.v}"))
            else:
                out.append(StepResult(i, raw, "correct"))
            prev = Q(sol)
            continue
        if cont and out and out[-1].status == "unparseable":
            out.append(StepResult(i, raw, "unparseable", "continues a line the checker could not read"))
            continue
        vals = [parse_side(s, numeric_x) for s in sides_txt]
        if None in vals:
            out.append(StepResult(i, raw, "unparseable", "contains words or symbols the checker cannot read"))
            continue
        if mode == "equation" and len(vals) == 1:  # e.g. '= 8' under an equation: not checkable
            out.append(StepResult(i, raw, "unparseable", "single value under an equation"))
            continue
        bad = next((k for k in range(1, len(vals)) if not equal(vals[k - 1], vals[k], target)), None)
        if cont:
            if prev is not None and not equal(prev, vals[0], target):
                out.append(StepResult(i, raw, "wrong", "this is not equal to the line above"))
            elif bad is not None:
                out.append(StepResult(i, raw, "wrong", "the two sides are not equal"))
            elif prev is None:
                out.append(StepResult(i, raw, "unparseable", "nothing above to compare with"))
            else:
                out.append(StepResult(i, raw, "correct"))
            prev = vals[-1]
            continue
        if bad is not None:
            out.append(StepResult(i, raw, "wrong", "the two sides are not equal"))
            prev = vals[-1]
            continue
        if prev is None:
            status = "correct" if len(vals) > 1 else "unparseable"
            out.append(StepResult(i, raw, status, "" if len(vals) > 1 else "nothing to compare with"))
            if len(vals) > 1 or status == "correct":
                prev = vals[-1]
            continue
        if equal(prev, vals[0], target):
            out.append(StepResult(i, raw, "correct"))
            prev = vals[-1]
        elif len(vals) > 1 or not _names_asked_quantity(label, question):
            out.append(StepResult(i, raw, "correct", "side calculation"))  # consistent, but a different quantity
            side_vals[i] = vals[-1]
        else:
            out.append(StepResult(i, raw, "wrong", "this is not equal to the previous step"))
            prev = vals[-1]
    _blame_side_calculation(out, side_vals, mode, ref, target)
    return StepCheck(out, mode, str(ref.v) if ref is not None else None)


def _blame_side_calculation(out: list[StepResult], side_vals: dict[int, Q], mode: str, ref: Optional[Q],
                            target: Optional[Q]) -> None:
    """A consistent line that differs from the reference was taken as a side calculation. If nothing was
    proven wrong but the working ENDS on such a value (e.g. '180° - 27° = 153°' for a complement), that
    line was not a side calculation: it is where the wrong answer came from."""
    if mode != "numeric" or ref is None or any(s.status == "wrong" for s in out):
        return
    last = next((s for s in reversed(out) if s.status != "unparseable"), None)
    if last is None or last.index not in side_vals:
        return
    final = side_vals[last.index]
    if equal(final, ref, target):
        return
    first = min(k for k, v in side_vals.items() if equal(v, final, target))
    out[first - 1].status, out[first - 1].reason = "wrong", "this leads to the wrong final answer"
