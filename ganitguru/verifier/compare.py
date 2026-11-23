"""Answer comparison across equivalent forms.

3/6 == 1/2 == 0.5;  2x+3 == 3+2x;  '₹ 450' == 'Rs. 450';  '1 m' == '100 cm';
'x = 5' == '5';  '2:3' == '4:6' (flagged not simplest);  '2 × 2 × 3' == '2² × 3'.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import sympy as sp

from .safe_eval import CalcError, safe_eval, to_sympy

# unit alias -> (dimension, factor to base unit)
_UNITS: dict[str, tuple[str, Fraction]] = {}


def _add(dim: str, factor, *aliases: str) -> None:
    for a in aliases:
        _UNITS[a] = (dim, Fraction(factor))


_add("length", Fraction(1, 1000), "mm", "millimetre", "millimetres", "millimeter", "millimeters")
_add("length", Fraction(1, 100), "cm", "centimetre", "centimetres", "centimeter", "centimeters", "सेमी")
_add("length", 1, "m", "metre", "metres", "meter", "meters", "मी")
_add("length", 1000, "km", "kilometre", "kilometres", "kilometer", "kilometers", "किमी")
_add("area", Fraction(1, 10**6), "mm²", "mm^2", "mm2", "sq mm", "square mm")
_add("area", Fraction(1, 10**4), "cm²", "cm^2", "cm2", "sq cm", "sq. cm", "square cm", "sq.cm", "वर्ग सेमी")
_add("area", 1, "m²", "m^2", "m2", "sq m", "sq. m", "square m", "square metres", "sq.m", "वर्ग मी")
_add("area", 10**6, "km²", "km^2", "km2", "sq km", "square km")
_add("volume", Fraction(1, 10**6), "cm³", "cm^3", "cm3", "cubic cm", "cc", "ml", "millilitre", "millilitres")
_add("volume", 1, "m³", "m^3", "m3", "cubic m")
_add("volume", Fraction(1, 1000), "l", "litre", "litres", "liter", "liters", "लीटर")
_add("mass", Fraction(1, 1000), "g", "gram", "grams", "ग्राम")
_add("mass", 1, "kg", "kilogram", "kilograms", "किग्रा", "किलोग्राम")
_add("money", 1, "₹", "rs", "rs.", "rupees", "rupee", "inr", "रुपये", "रु", "रु.")
_add("angle", 1, "°", "deg", "degree", "degrees", "डिग्री")
_add("percent", 1, "%", "percent", "per cent", "प्रतिशत")
_add("time", Fraction(1, 60), "s", "sec", "second", "seconds")
_add("time", 1, "min", "mins", "minute", "minutes", "मिनट")
_add("time", 60, "h", "hr", "hrs", "hour", "hours", "घंटे")
_add("time", 1440, "day", "days", "दिन")
_add("temperature", 1, "°c", "°C", "degree celsius", "degrees celsius")
_add("count", 1, "runs", "mangoes", "students", "pens", "books", "apples", "balls", "रन")  # labels

_UNIT_RE = re.compile(
    r"(?:^|(?<=[\d\s)]))(" + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True)) + r")\s*$",
    re.IGNORECASE,
)
_PREFIX_MONEY = re.compile(r"^(₹|rs\.?|inr|रु\.?)\s*", re.IGNORECASE)

_YES = {"yes", "true", "y", "हाँ", "हां", "prime", "is prime", "divisible", "right", "right-angled", "correct"}
_NO = {"no", "false", "n", "नहीं", "not prime", "composite", "not divisible", "not right", "not right-angled"}


@dataclass
class Quantity:
    value: object  # Fraction for numbers, sympy expr otherwise
    unit: str | None = None
    dim: str | None = None
    factor: Fraction = Fraction(1)
    raw: str = ""


@dataclass
class CompareResult:
    equal: bool
    exact_form: bool = True  # e.g. fraction in lowest terms, ratio simplified
    unit_ok: bool = True
    note: str = ""

    def __bool__(self) -> bool:  # convenient in asserts
        return self.equal


def clean(text: str) -> str:
    s = str(text).strip()
    s = re.sub(r"^(ans(wer)?|उत्तर)\s*[:.=-]?\s*", "", s, flags=re.IGNORECASE)
    s = s.replace("/-", "").rstrip(" .।")
    s = s.replace("−", "-").replace("–", "-")
    return s.strip()


def _strip_indian_commas(s: str) -> str:
    if re.fullmatch(r"-?\d{1,3}(,\d{2,3})+(\.\d+)?", s):
        return s.replace(",", "")
    return s


def parse_quantity(text: str) -> Quantity:
    raw = clean(text)
    s = raw
    unit = None
    m = _PREFIX_MONEY.match(s)
    if m:
        unit, s = "₹", s[m.end():]
    m = _UNIT_RE.search(s)
    if m and unit is None:
        unit = m.group(1)
        s = s[: m.start()].strip()
    elif m:
        s = s[: m.start()].strip()
    s = s.strip()
    dim, factor = (None, Fraction(1))
    if unit is not None:
        dim, factor = _UNITS[unit.lower()] if unit.lower() in _UNITS else _UNITS[unit]
    s = _strip_indian_commas(s)
    mm = re.fullmatch(r"(-?)(\d+)\s+(\d+)\s*/\s*(\d+)", s)  # mixed number
    if mm:
        v = Fraction(int(mm.group(2))) + Fraction(int(mm.group(3)), int(mm.group(4)))
        return Quantity(-v if mm.group(1) else v, unit, dim, factor, raw)
    try:
        return Quantity(safe_eval(s), unit, dim, factor, raw)
    except CalcError:
        pass
    return Quantity(to_sympy(s), unit, dim, factor, raw)


def _num_equal(a: Quantity, b: Quantity) -> CompareResult:
    if not isinstance(a.value, Fraction) or not isinstance(b.value, Fraction):
        try:
            va, vb = sp.nsimplify(a.value), sp.nsimplify(b.value)
            eq = sp.simplify(va - vb) == 0
        except Exception:
            return CompareResult(False, note="not a number")
        return CompareResult(bool(eq))
    if a.dim and b.dim:
        if a.dim != b.dim:
            return CompareResult(False, unit_ok=False, note=f"unit mismatch: {a.unit} vs {b.unit}")
        eq = a.value * a.factor == b.value * b.factor
        return CompareResult(eq, unit_ok=True)
    eq = a.value == b.value
    unit_ok = not (b.dim and not a.dim) or b.dim == "count"
    return CompareResult(eq, unit_ok=unit_ok, note="" if unit_ok else f"unit missing (expected {b.unit})")


def _lowest_terms(text: str) -> bool:
    m = re.search(r"(-?\d+)\s*/\s*(\d+)", text)
    if m and "." not in text:
        return math.gcd(int(m.group(1)), int(m.group(2))) == 1
    return True


def _split_equation(text: str):
    if text.count("=") != 1:
        return None
    lhs, rhs = text.split("=")
    return lhs.strip(), rhs.strip()


def compare_expr(a: str, b: str) -> CompareResult:
    try:
        ea, eb = to_sympy(clean(a)), to_sympy(clean(b))
    except (CalcError, ZeroDivisionError) as e:
        return CompareResult(False, note=f"parse error: {e}")
    eq = sp.expand(sp.simplify(ea - eb)) == 0
    return CompareResult(bool(eq))


def compare_equation(a: str, b: str) -> CompareResult:
    pa, pb = _split_equation(clean(a)), _split_equation(clean(b))
    if not pa or not pb:
        return CompareResult(False, note="not an equation")
    try:
        da = to_sympy(pa[0]) - to_sympy(pa[1])
        db = to_sympy(pb[0]) - to_sympy(pb[1])
    except CalcError as e:
        return CompareResult(False, note=f"parse error: {e}")
    if sp.expand(da) == 0 or sp.expand(db) == 0:
        return CompareResult(sp.expand(da) == 0 and sp.expand(db) == 0)
    ratio = sp.simplify(da / db)
    return CompareResult(bool(ratio.is_number and ratio != 0))


def _solution_value(text: str) -> str:
    s = clean(text)
    m = re.fullmatch(r"\s*[A-Za-z]\s*=\s*(.+)", s)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(.+?)\s*=\s*[A-Za-z]\s*", s)
    return m.group(1) if m else s


def _ratio(text: str):
    parts = [p.strip() for p in clean(text).split(":")]
    if len(parts) < 2:
        raise CalcError("not a ratio")
    return [safe_eval(p) for p in parts]


def _factor_list(text: str) -> list[int]:
    s = clean(text).replace("·", "×").replace("*", "×").replace(" x ", " × ")
    for sup, e in (("²", "^2"), ("³", "^3"), ("⁴", "^4"), ("⁵", "^5")):
        s = s.replace(sup, e)
    out: list[int] = []
    for part in s.split("×"):
        part = part.strip()
        m = re.fullmatch(r"(\d+)\s*(?:\^|\*\*)\s*(\d+)", part)
        if m:
            out += [int(m.group(1))] * int(m.group(2))
        elif re.fullmatch(r"\d+", part):
            out.append(int(part))
        else:
            raise CalcError(f"bad factor {part!r}")
    return out


def _bool(text: str):
    s = clean(text).lower()
    if s in _YES:
        return True
    if s in _NO:
        return False
    if s.startswith(("no", "not", "नहीं")):
        return False
    if s.startswith(("yes", "हाँ", "हां")):
        return True
    return None


def compare(student: str, truth: str, kind: str = "auto") -> CompareResult:
    """Compare a student's (or model's) answer text with the ground-truth answer text."""
    if student is None or str(student).strip() == "":
        return CompareResult(False, note="empty answer")
    try:
        if kind == "bool":
            a, b = _bool(student), _bool(truth)
            return CompareResult(a is not None and a == b)
        if kind == "text":
            norm = lambda t: re.sub(r"\s+", "", clean(t))  # noqa: E731
            return CompareResult(norm(student) == norm(truth))
        if kind == "factorisation":
            fa, fb = _factor_list(student), _factor_list(truth)
            ok = Counter(fa) == Counter(fb)
            return CompareResult(ok, exact_form=all(sp.isprime(x) for x in fa))
        if kind == "ratio":
            ra, rb = _ratio(student), _ratio(truth)
            if len(ra) != len(rb):
                return CompareResult(False)
            k = [x / y for x, y in zip(ra, rb) if y != 0]
            eq = len(set(k)) == 1 and k[0] > 0
            ints = all(x.denominator == 1 for x in ra)
            simplest = ints and math.gcd(*[int(x) for x in ra]) == 1
            return CompareResult(eq, exact_form=simplest, note="" if simplest else "not in simplest form")
        if kind == "expr":
            return compare_expr(student, truth)
        if kind == "equation":
            return compare_equation(student, truth)
        if kind == "solution":
            return compare(_solution_value(student), _solution_value(truth), "number")
        if kind in ("number", "fraction_simplest", "auto"):
            if kind == "auto" and "=" in str(truth) and "=" in str(student):
                if _split_equation(clean(truth))[0].strip().isalpha():
                    return compare(student, truth, "solution")
                return compare_equation(student, truth)
            if kind == "auto" and ":" in str(truth):
                return compare(student, truth, "ratio")
            s_txt = _solution_value(student)
            qa, qb = parse_quantity(s_txt), parse_quantity(truth)
            res = _num_equal(qa, qb)
            if kind == "fraction_simplest" and res.equal and not _lowest_terms(qa.raw):
                res.exact_form, res.note = False, "not in lowest terms"
            return res
    except (CalcError, ZeroDivisionError, TypeError, ValueError, sp.SympifyError) as e:
        return CompareResult(False, note=f"could not read answer: {e}")
    raise ValueError(f"unknown answer kind {kind!r}")


def answers_equal(student: str, truth: str, kind: str = "auto") -> bool:
    return compare(student, truth, kind).equal
