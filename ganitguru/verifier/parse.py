"""Free-text question -> (qtype, params). Best-effort regex parser for canonical NCERT-style
phrasings (English, plus key Hindi terms). Returns None when the type is not recognised;
callers then fall back (engine 2 uses an LLM checker pass)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from .safe_eval import CalcError, normalize, safe_eval, to_sympy
from .solvers import Answer, solve
from .class6 import parse_class6


@dataclass
class Parsed:
    qtype: str
    params: dict


_NUM = r"-?\d+(?:\.\d+)?"
_UNIT = r"(mm|cm|km|m)\b"


def _ints(s: str) -> list[int]:
    return [int(x) for x in re.findall(r"(?<![\d.])\d+(?!\d|\.\d)", s.replace(",", " "))]


def _nums(s: str) -> list[str]:
    return re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)


def _unit(s: str) -> str | None:
    m = re.search(r"\d\s*" + _UNIT, s)
    return m.group(1) if m else None


def _labelled(s: str, *labels: str) -> str | None:
    for lab in labels:
        m = re.search(rf"(?:{lab})\w*\s*(?:is|=|of|:)?\s*({_NUM})", s)
        if m:
            return m.group(1)
    return None


_PREFIX = re.compile(
    r"^\s*(?:q\.?\s*\d*[.):]?\s*)?(?:please\s+)?(?:evaluate|simplify|find(?: the value of)?|calculate|compute|"
    r"work out|what is|solve|मान ज्ञात कीजिए|सरल कीजिए|हल कीजिए)\s*(?::|-(?=\s))?\s*",
    re.IGNORECASE,
)


def parse_question(text: str) -> Parsed | None:
    q = text.strip()
    s = q.lower().replace("−", "-").replace("×", "*").replace("÷", "/")
    for hi, en in _HINDI_WORDS:  # key Hindi words -> English, so the English rules apply
        s = s.replace(hi, en)
    try:
        return _parse(q, s)
    except (CalcError, ValueError, IndexError, ZeroDivisionError):
        return None


def _parse(q: str, s: str) -> Parsed | None:
    # Hindi abbreviations म.स. / ल.स. must stand alone: 'लघुत्तम समापवर्त्य' (LCM) contains 'म स'.
    if re.search(r"\b(hcf|gcd|highest common factor|greatest common divisor)\b|"
                 r"(?<![ऀ-ॿ])म\.?\s?स\.?(?![ऀ-ॿ])|महत्तम", s):
        n = _ints(s)
        return Parsed("hcf", {"nums": n}) if len(n) >= 2 else None
    if re.search(r"\b(lcm|lowest common multiple|least common multiple)\b|"
                 r"(?<![ऀ-ॿ])ल\.?\s?स\.?(?![ऀ-ॿ])|लघुत्तम", s):
        n = _ints(s)
        return Parsed("lcm", {"nums": n}) if len(n) >= 2 else None
    if re.search(r"cube root|घनमूल|∛", s):
        return Parsed("cbrt", {"n": _ints(s)[0]})
    if re.search(r"square root|वर्गमूल|√", s):
        return Parsed("sqrt", {"n": _ints(s)[0]})
    if re.search(r"prime factori[sz]ation|prime factors|अभाज्य गुणनखंड", s):
        return Parsed("prime_factorisation", {"n": _ints(s)[0]})
    m = re.search(r"is (\d+) (?:a )?prime", s)
    if m:
        return Parsed("is_prime", {"n": int(m.group(1))})
    m = re.search(r"is (\d[\d,]*) divisible by (\d+)", s)
    if m:
        return Parsed("divisible", {"n": int(m.group(1).replace(",", "")), "d": int(m.group(2))})
    m =re.search(r"\b(square|cube) of (\d+)", s)
    if m:
        return Parsed("power", {"base": int(m.group(2)), "exp": 2 if m.group(1) == "square" else 3})
    if "simple interest" in s or "साधारण ब्याज" in s:
        pm = re.search(rf"(?:₹|rs\.?|principal\D{{0,12}})\s*({_NUM})", s)
        p = pm.group(1) if pm else None
        r = re.search(rf"({_NUM})\s*%", s)
        t = re.search(rf"({_NUM})\s*(?:years|year|वर्ष)", s)
        if p and r and t:
            return Parsed("simple_interest", {"p": p, "r": r.group(1), "t": t.group(1)})
    m = re.search(rf"({_NUM})\s*%\s*of\s*(?:₹|rs\.?)?\s*({_NUM})", s)
    if m:
        return Parsed("percent_of", {"pct": m.group(1), "n": m.group(2)})
    m = re.search(r"\b(mean|average|median|mode|range)\b[^:\d-]*(?:of|:)?\s*([-\d.,\s]+(?:and\s+[-\d.]+)?)", s)
    if m:
        data = _nums(m.group(2).replace("and", ","))
        if len(data) >= 2:
            kind = "mean" if m.group(1) == "average" else m.group(1)
            return Parsed(kind, {"data": data})
    if "hypotenuse" in s or "कर्ण" in s:
        n = _nums(s)
        if re.search(r"other (?:side|leg)|how high|find the (?:side|leg)", s) and len(n) >= 2:
            vals = sorted(n[:2], key=lambda x: safe_eval(x))
            return Parsed("leg", {"c": vals[1], "a": vals[0], "unit": _unit(s)})
        if len(n) >= 2:
            return Parsed("hypotenuse", {"a": n[0], "b": n[1], "unit": _unit(s)})
    if re.search(r"right[- ]angled triangle\?|form a right", s):
        n = _nums(s)
        if len(n) == 3:
            return Parsed("is_right_triangle", {"a": n[0], "b": n[1], "c": n[2]})
    m = re.search(rf"(complement|supplement)\w*\s+(?:angle\s+)?(?:of\s+)?(?:an angle of\s+)?({_NUM})", s)
    if m:
        return Parsed(m.group(1), {"angle": m.group(2)})
    m = re.search(r"\b(complement|supplement)\b", s)
    if m and len(_nums(s)) == 1:
        return Parsed(m.group(1), {"angle": _nums(s)[0]})
    if "triang" in s and re.search(r"two angles|third angle", s):
        n = _nums(s)
        if len(n) >= 2:
            return Parsed("triangle_third_angle", {"a": n[0], "b": n[1]})
    for shape, keys in (("rect", ("length", "breadth|width")), ("square", ("side",)),
                        ("triangle", ("base", "height")), ("parallelogram", ("base", "height"))):
        if re.search({"rect": "rectang", "triangle": "triang"}.get(shape, shape), s):
            vals = [_labelled(s, k) for k in keys]
            if None in vals:
                continue
            unit = _unit(s)
            if shape == "rect":
                qt = "perimeter_rect" if "perimeter" in s else "area_rect" if "area" in s else None
                params = {"l": vals[0], "b": vals[1], "unit": unit}
            elif shape == "square":
                qt = "perimeter_square" if "perimeter" in s else "area_square" if "area" in s else None
                params = {"s": vals[0], "unit": unit}
            else:
                qt = f"area_{shape}" if "area" in s else None
                params = {"b": vals[0], "h": vals[1], "unit": unit}
            if qt:
                return Parsed(qt, params)
    m = re.search(r"(greater|larger|bigger|smaller)\b.*?(-?\d+/\d+)\s*(?:or|,|and)\s*(-?\d+/\d+)", s)
    if m:
        which = "greater" if m.group(1) != "smaller" else "smaller"
        return Parsed("compare_fractions", {"a": m.group(2), "b": m.group(3), "which": which})
    m = re.search(r"(-?\d+/\d+)\s*(?:in)?to (?:a )?decimal|decimal (?:form|equivalent) of (-?\d+/\d+)", s)
    if m:
        return Parsed("to_decimal", {"frac": m.group(1) or m.group(2)})
    m = re.search(r"(\d+)\s*:\s*(\d+)", s)
    if m and re.search(r"split|divid|shared?\b|distribut|बँट|बाँट|विभाजित", s):
        # 'split ₹585 between A and B in the ratio 7:6. What is A's part?' -> A's share, not the ratio
        total = re.search(rf"(?:₹|rs\.?)\s*({_NUM})", s) or re.search(rf"({_NUM})\s*(?:₹|rupees|रुपये)", s)
        names = re.search(r"between (\w+) and (\w+)", s) or re.search(r"(\w+) और (\w+) में", s)
        asked = re.search(r"(\w+)'s (?:part|share|amount)", s) or re.search(r"(\w+) का (?:भाग|हिस्सा)", s)
        if total and names and asked and asked.group(1) in names.groups():
            a, b = m.group(1), m.group(2)
            if asked.group(1) == names.group(2) and asked.group(1) != names.group(1):
                a, b = b, a
            return Parsed("divide_in_ratio", {"total": total.group(1), "a": a, "b": b, "unit": "₹"})
        return None  # a split we cannot read: let the model answer (unverified) rather than return the ratio
    if m and "ratio" in s:
        return Parsed("simplify_ratio", {"a": m.group(1), "b": m.group(2)})
    m = re.search(r"indian (?:system|place value)|commas.*indian", s)
    if m:
        return Parsed("indian_commas", {"n": int("".join(re.findall(r"\d", q)))})
    m = re.search(r"next (?:term|number)|comes next|what next", s)
    if m:
        seq = _nums(s.split(":", 1)[-1] if ":" in s else s)
        if len(seq) >= 3:
            return Parsed("next_term", {"seq": [int(x) for x in seq]})
    # value of expression when x = 3
    m = re.search(r"(?:value of|evaluate)\s+(.+?)\s+(?:when|if|for)\s+([a-z])\s*=\s*(-?\d+(?:/\d+)?)", s)
    if m:
        return Parsed("evaluate_expr", {"expr": m.group(1), "values": {m.group(2): m.group(3)}})
    p = parse_class6(q, s)  # Class 6 word problems (verifier/class6.py)
    if p is not None:
        return p
    for body in _bodies(q):
        try:
            p = _parse_body(body, s)
        except (CalcError, ValueError, ZeroDivisionError, SyntaxError):
            continue
        if p is not None:
            return p
    return None


_KEYWORD = re.compile(r"\b(?:evaluate|simplify|find|value of|calculate|compute|expand|solve|multiply)\b", re.IGNORECASE)
_FILLER = re.compile(r"^(?:the equation|the expression|the value of|and find the value|and simplify|the product|[a-z] if|for)"
                     r"\s*(?::|-(?=\s))?\s*", re.IGNORECASE)


_HINDI_WORDS = [("लंबाई", "length"), ("लम्बाई", "length"), ("चौड़ाई", "breadth"), ("चौड़ाई", "breadth"),
                ("परिमाप", "perimeter"), ("क्षेत्रफल", "area"), ("आयत", "rectangle")]
# '3/4 + 5/6 का मान ज्ञात कीजिए' / '... को सरल कीजिए': Hindi puts the instruction after the sum
_HINDI_SUFFIX = re.compile(r"\s*(?:का|के|को)?\s*(?:मान\s*)?(?:ज्ञात|निकालिए|निकालो|बताइए|बताओ|हल|सरल)\s*(?:कीजिए|करें|करो|कीजिये)?\s*[।.?]*\s*$")


def _bodies(q: str) -> list[str]:
    """Candidate maths bodies: text minus prefix, text after ':' and text after each keyword."""
    base = _HINDI_SUFFIX.sub("", _PREFIX.sub("", q)).strip()
    cands = [base]
    if ":" in base and not re.search(r"\d\s*:\s*\d", base):
        cands.append(base.rsplit(":", 1)[1])
    cands += [q[m.end():] for m in _KEYWORD.finditer(q)]
    out: list[str] = []
    for c in cands:
        c = c.strip().rstrip("?.।").strip()
        for _ in range(3):
            c = _FILLER.sub("", c).strip()
        if c and c not in out:
            out.append(c)
    return out


def _parse_body(body: str, s: str) -> Parsed | None:
    letters = set(re.findall(r"[a-zA-Z]", re.sub(r"sqrt|cbrt", "", normalize(body))))
    if body.count("=") == 1 and len(letters) == 1:
        lhs, rhs = body.split("=")
        to_sympy(lhs), to_sympy(rhs)
        return Parsed("solve_linear", {"equation": body, "var": letters.pop()})
    if letters and "=" not in body and re.search(r"expand|multiply|simplify|product|विस्तार", s):
        to_sympy(body)
        return Parsed("expand", {"expr": body})
    if not letters and re.fullmatch(r"[\d\s+\-*/×÷−().^²³√,]+", body.replace("sqrt", "").replace("cbrt", "")):
        # school notation: '3/4 ÷ 2/5' means (3/4) ÷ (2/5)
        body = re.sub(r"(?<![\d.])(\d+)\s*/\s*(\d+)(?![\d.])", r"(\1/\2)", body)
        safe_eval(body)
        dec = bool(re.search(r"\d\.\d", body))
        if re.search(r"\d/\d", body) and not dec:
            return Parsed("fraction_op", {"expr": body})
        return Parsed("arith", {"expr": body, "decimal": dec})
    return None


def ground_truth(text: str) -> Answer | None:
    """Parse a question and return its verified answer, or None if unsupported."""
    p = parse_question(text)
    if p is None:
        return None
    try:
        return solve(p.qtype, p.params)
    except (CalcError, KeyError, ValueError, ZeroDivisionError):
        return None
