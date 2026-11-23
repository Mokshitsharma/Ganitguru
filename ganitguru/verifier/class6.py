"""Extra question patterns and solvers for Class 6 (Ganita Prakash) word problems.

parse.py tries these rules after its own keyword rules and before the generic "maths body" parser.
Every solver here computes from structured params (never from the question text), like solvers.py.
Each rule is deliberately narrow: an unrecognised question must return None (the model answers and
is flagged unverified) rather than a wrong "verified" answer.
"""
from __future__ import annotations

import re
from fractions import Fraction

import sympy as sp

from .fmt import fmt_frac, fmt_mixed
from .solvers import Answer, _F, _num, _sq, solver

_NUM = r"-?\d+(?:\.\d+)?"
_UNIT = r"(mm|cm|km|m)\b"

# --------------------------------------------------------------------------- shape facts
_POLY = {"triangle": 3, "quadrilateral": 4, "pentagon": 5, "hexagon": 6, "heptagon": 7, "octagon": 8,
         "nonagon": 9, "decagon": 10}
# lines of symmetry, order of rotational symmetry (None = infinitely many)
_SYM = {
    "circle": (None, None), "square": (4, 4), "rectangle": (2, 2), "rhombus": (2, 2),
    "parallelogram": (0, 2), "kite": (1, 1), "isosceles trapezium": (1, 1),
    "equilateral triangle": (3, 3), "isosceles triangle": (1, 1), "scalene triangle": (0, 1),
    "semicircle": (1, 1),
}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
        "ninth": 9, "tenth": 10}
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10}


def _nums(s: str) -> list[str]:
    return re.findall(_NUM, s)


def _unit(s: str) -> str | None:
    m = re.search(r"\d\s*" + _UNIT, s)
    return m.group(1) if m else None


def _shape(s: str) -> str | None:
    """Longest shape name in the text ('equilateral triangle' before 'triangle'), or 'regular N-gon'."""
    m = re.search(r"regular (" + "|".join(_POLY) + r")", s)
    if m:
        return f"regular {m.group(1)}"
    for name in sorted(_SYM, key=len, reverse=True):
        if name in s:
            return name
    return None


# --------------------------------------------------------------------------- solvers
@solver("const")
def _const(p):
    return Answer(str(p["value"]), p.get("kind", "number"))


@solver("nth_term")
def _nth_term(p):  # arithmetic or geometric sequence
    seq, n = [Fraction(x) for x in p["seq"]], int(p["n"])
    d = {seq[i + 1] - seq[i] for i in range(len(seq) - 1)}
    if len(d) == 1:
        return _num(seq[0] + (n - 1) * d.pop())
    if all(x != 0 for x in seq):
        r = {seq[i + 1] / seq[i] for i in range(len(seq) - 1)}
        if len(r) == 1:
            return _num(seq[0] * r.pop() ** (n - 1))
    raise ValueError("not arithmetic or geometric")


@solver("series_sum")
def _series_sum(p):  # a, a+d, ..., last: brute force
    a, b, last = int(p["a"]), int(p["b"]), int(p["last"])
    d = b - a
    if d == 0 or (last - a) % d or (last - a) // d < 0:
        raise ValueError("last term not in the series")
    return Answer(str(sum(range(a, last + (1 if d > 0 else -1), d))), "number")


@solver("sum_first")
def _sum_first(p):  # first n odd / even / natural numbers, brute force
    n, kind = int(p["n"]), p["kind"]
    seq = {"odd": range(1, 2 * n, 2), "even": range(2, 2 * n + 1, 2), "natural": range(1, n + 1)}[kind]
    return Answer(str(sum(seq)), "number")


@solver("clock_angle")
def _clock_angle(p):
    h, m = int(p["h"]) % 12, int(p.get("m", 0))
    a = abs(Fraction(60 * h - 11 * m, 2))
    return _num(min(a, 360 - a), "°")


@solver("hand_turn")
def _hand_turn(p):  # degrees turned by the minute hand in m minutes or the hour hand in h hours
    return _num(_F(p["minutes"]) * 6 if p["hand"] == "minute" else _F(p["hours"]) * 30, "°")


@solver("classify_angle")
def _classify_angle(p):
    a = _F(p["a"])
    name = ("zero" if a == 0 else "acute" if a < 90 else "right" if a == 90 else "obtuse" if a < 180
            else "straight" if a == 180 else "reflex" if a < 360 else "complete")
    return Answer(name, "text")


@solver("arrange_digits")
def _arrange_digits(p):
    ds = sorted(int(d) for d in p["digits"])
    if p["which"] == "largest":
        return Answer("".join(map(str, reversed(ds))), "number")
    if ds[0] == 0:  # smallest: no leading zero
        k = next(i for i, d in enumerate(ds) if d != 0)
        ds = [ds[k]] + ds[:k] + ds[k + 1:]
    return Answer("".join(map(str, ds)), "number")


@solver("ndigit_extreme")
def _ndigit_extreme(p):
    n = int(p["n"])
    return Answer(str(10 ** (n - 1) if p["which"] == "smallest" else 10 ** n - 1), "number")


@solver("count_ndigit")
def _count_ndigit(p):
    n = int(p["n"])
    return Answer(str(10 ** n - 10 ** (n - 1)), "number")


@solver("digit_sum")
def _digit_sum(p):
    return Answer(str(sum(int(c) for c in str(abs(int(p["n"]))))), "number")


@solver("place_value_digit")
def _place_value_digit(p):  # place value of the first (leftmost) occurrence of digit d in n
    s, d = str(int(p["n"])), str(p["d"])
    i = s.index(d)
    return Answer(str(int(d) * 10 ** (len(s) - 1 - i)), "number")


@solver("pick_extreme")
def _pick_extreme(p):
    vals = [_F(x) for x in p["vals"]]
    v = max(vals) if p["which"] == "greatest" else min(vals)
    return _num(v, decimal=True)


@solver("data_total")
def _data_total(p):
    return _num(sum(_F(x) for x in p["data"]), p.get("unit"))


@solver("scale_count")
def _scale_count(p):  # pictograph / bar graph: one symbol (unit) = k, n symbols -> n*k
    return _num(_F(p["k"]) * _F(p["n"]))


@solver("tally")
def _tally(p):
    return Answer(str(5 * int(p["groups"]) + int(p["extra"])), "number")


@solver("primes_between")
def _primes_between(p):
    a, b = int(p["a"]), int(p["b"])
    return Answer(", ".join(str(x) for x in sp.primerange(a + 1, b)), "text")


@solver("lcm_word")
def _lcm_word(p):
    out = 1
    for x in p["nums"]:
        out = out * int(x) // sp.gcd(out, int(x))
    return _num(Fraction(out), p.get("unit"))


@solver("perimeter_regular")
def _perimeter_regular(p):
    return _num(int(p["sides"]) * _F(p["s"]), p.get("unit"))


@solver("square_side_from_perimeter")
def _sq_side_p(p):
    return _num(_F(p["p"]) / 4, p.get("unit"))


@solver("square_side_from_area")
def _sq_side_a(p):
    v = sp.sqrt(sp.Rational(str(_F(p["area"]))))
    if not v.is_rational:
        raise ValueError("area is not a perfect square")
    return _num(Fraction(str(v)), p.get("unit"))


@solver("rect_side_from_perimeter")
def _rect_side_p(p):
    return _num(_F(p["p"]) / 2 - _F(p["l"]), p.get("unit"))


@solver("tiles")
def _tiles(p):  # floor l x b covered by square tiles of side t (or rectangular tiles tl x tb)
    floor = _F(p["l"]) * _F(p["b"])
    tile = _F(p["tl"]) * _F(p["tb"])
    n = floor / tile
    if n.denominator != 1:
        raise ValueError("tiles do not fit exactly")
    return Answer(str(n.numerator), "number")


@solver("fraction_of")
def _fraction_of(p):
    return _num(_F(p["frac"]) * _F(p["n"]), p.get("unit"), decimal=False)


@solver("to_mixed")
def _to_mixed(p):
    return Answer(fmt_mixed(Fraction(int(p["num"]), int(p["den"]))), "number")


@solver("to_improper")
def _to_improper(p):
    v = int(p["whole"]) + Fraction(int(p["num"]), int(p["den"]))
    return Answer(fmt_frac(v), "number")


@solver("int_change")
def _int_change(p):  # start, then a signed change (up/rise = +, down/fall = -)
    return _num(_F(p["start"]) + _F(p["change"]), p.get("unit"))


@solver("diameter")
def _diameter(p):
    return _num(_F(p["r"]) * 2 if p["want"] == "diameter" else _F(p["d"]) / 2, p.get("unit"))


@solver("symmetry")
def _symmetry(p):
    shape, what = p["shape"], p["what"]
    if shape.startswith("regular "):
        n = _POLY[shape.split()[1]]
        lines = order = n
    else:
        lines, order = _SYM[shape]
    if what == "lines":
        return Answer("infinitely many" if lines is None else str(lines), "number" if lines is not None else "text")
    if what == "order":
        return Answer("infinitely many" if order is None else str(order), "number" if order is not None else "text")
    if order is None:  # angle of a circle: any angle
        return Answer("any angle", "text")
    return _num(Fraction(360, order), "°")


# --------------------------------------------------------------------------- parser
def _list_after(s: str, *keys: str) -> list[str]:
    for k in keys:
        m = re.search(k + r"\s*:?\s*((?:" + _NUM + r"\s*(?:,|and|&)?\s*){2,})", s)
        if m:
            return _nums(m.group(1))
    return []


def parse_class6(q: str, s: str):  # noqa: C901 - one flat list of narrow rules reads best
    from .parse import Parsed  # local import: parse.py imports this module

    unit = _unit(s)

    # ---- symmetry
    if "symmetr" in s:
        shape = _shape(s)
        if shape:
            if re.search(r"lines? of symmetry|axes of symmetry|axis of symmetry", s):
                return Parsed("symmetry", {"shape": shape, "what": "lines"})
            if re.search(r"order of rotational", s):
                return Parsed("symmetry", {"shape": shape, "what": "order"})
            if re.search(r"(?:smallest|minimum) angle of (?:rotation|rotational symmetry)|angle of rotational symmetry", s):
                return Parsed("symmetry", {"shape": shape, "what": "angle"})

    # ---- angle facts
    if re.search(r"(?:measure of|how many degrees|degrees? (?:are )?(?:there )?in|what is) (?:a |an |one )?"
                 r"(right|straight|complete|full) angle", s) or re.search(r"degrees in a (right|straight|complete|full) angle", s):
        kind = re.search(r"(right|straight|complete|full) angle", s).group(1)
        return Parsed("const", {"value": {"right": "90°", "straight": "180°"}.get(kind, "360°")})
    m = re.search(r"together (?:make|form)s? an? (right|straight) angle|(complementary|supplementary)|"
                  r"on a straight line|(?:make|form) a linear pair", s)
    if m and re.search(r"one (?:of them|angle)? ?(?:is|measures|=)", s) and re.search(r"other|second|find", s):
        n = _nums(s)
        if len(n) == 1:
            right = m.group(1) == "right" or m.group(2) == "complementary"
            return Parsed("complement" if right else "supplement", {"angle": n[0]})
    m = re.search(r"angle between the (?:two )?hands of a clock at (\d{1,2})(?::(\d{2}))?\s*(?:o'?\s?clock|am|pm)?", s)
    if m:
        return Parsed("clock_angle", {"h": m.group(1), "m": m.group(2) or 0})
    m = re.search(r"minute hand.*?\bin (\d+) minutes", s) or re.search(r"in (\d+) minutes.*?minute hand", s)
    if m and re.search(r"turn|degree|angle|rotate", s):
        return Parsed("hand_turn", {"hand": "minute", "minutes": m.group(1)})
    m = re.search(r"hour hand.*?\bin (\d+) hours?", s) or re.search(r"in (\d+) hours?.*?hour hand", s)
    if m and re.search(r"turn|degree|angle|rotate", s):
        return Parsed("hand_turn", {"hand": "hour", "hours": m.group(1)})
    m = re.search(r"(?:angle of|is an angle of|an angle (?:of|measuring)) (" + _NUM + r")\s*°?.*?\b(acute|obtuse|right|reflex|straight)\b", s)
    if m:
        return Parsed("classify_angle", {"a": m.group(1)})

    # ---- number play
    m = re.search(r"(largest|greatest|biggest|smallest|least)\s+(\d)-digit number using (?:the )?digits?\s*"
                  r"((?:\d\s*(?:,|and)?\s*)+)", s)
    if m:
        digits = re.findall(r"\d", m.group(3))
        if len(digits) == int(m.group(2)):
            return Parsed("arrange_digits", {"digits": digits,
                                             "which": "smallest" if m.group(1) in ("smallest", "least") else "largest"})
    m = re.search(r"(largest|greatest|biggest|smallest|least)\s+(\d+)-digit (?:natural |whole )?number\b(?!\s*using)", s)
    if m and "using" not in s:
        return Parsed("ndigit_extreme", {"n": m.group(2),
                                         "which": "smallest" if m.group(1) in ("smallest", "least") else "largest"})
    m = re.search(r"how many (\d+)-digit (?:natural |whole )?numbers? (?:are there|exist)", s)
    if m:
        return Parsed("count_ndigit", {"n": m.group(1)})
    m = re.search(r"sum of (?:the |its )?digits of ([\d,]+)", s)
    if m:
        return Parsed("digit_sum", {"n": m.group(1).replace(",", "")})
    m = re.search(r"place value of (?:the digit )?(\d) in ([\d,]+)", s)
    if m and m.group(1) in m.group(2):
        return Parsed("place_value_digit", {"d": m.group(1), "n": m.group(2).replace(",", "")})
    m = re.search(r"round(?:ed)?(?: off)? ([\d,]+) (?:off )?to the nearest (ten|hundred|thousand|ten thousand|lakh)\b", s)
    if m:
        to = {"ten": 10, "hundred": 100, "thousand": 1000, "ten thousand": 10000, "lakh": 100000}[m.group(2)]
        return Parsed("round", {"n": int(m.group(1).replace(",", "")), "to": to})

    # ---- patterns
    m = re.search(r"(?:sum of|add|add up|total of) (?:the )?first (\d+) (odd|even|natural) numbers", s)
    if m:
        return Parsed("sum_first", {"n": m.group(1), "kind": m.group(2)})
    m = re.search(r"(\d+)(?:st|nd|rd|th) term of (?:the )?(?:sequence|pattern|series)?\s*:?\s*((?:-?\d+\s*,\s*){2,}-?\d+)", s) \
        or re.search(r"\b(" + "|".join(_ORD) + r") term of (?:the )?(?:sequence|pattern|series)?\s*:?\s*((?:-?\d+\s*,\s*){2,}-?\d+)", s)
    if m:
        n = _ORD.get(m.group(1)) or int(m.group(1))
        return Parsed("nth_term", {"seq": _nums(m.group(2)), "n": n})
    m = re.search(r"(-?\d+)\s*\+\s*(-?\d+)\s*\+\s*(?:-?\d+\s*\+\s*)*(?:\.\.\.|…)\s*\+\s*(-?\d+)", s)
    if m:
        return Parsed("series_sum", {"a": m.group(1), "b": m.group(2), "last": m.group(3)})

    # ---- comparing whole numbers / integers / decimals (fractions are handled in parse.py)
    m = re.search(r"which (?:number )?is (?:the )?(greater|greatest|larger|largest|bigger|biggest|more|smaller|smallest|less|lesser|least)\b"
                  r"[^0-9-]*((?:" + _NUM + r"\s*(?:,|or|and)\s*)+" + _NUM + r")", s)
    if m and not re.search(r"\d/\d", m.group(2)):
        which = "least" if m.group(1) in ("smaller", "smallest", "less", "lesser", "least") else "greatest"
        return Parsed("pick_extreme", {"vals": _nums(m.group(2).replace(",", " , ")), "which": which})

    # ---- data handling
    m = re.search(r"(\d+|" + "|".join(_WORDNUM) + r") groups? of (?:five|5)(?: tally)?(?: marks?)?(?:,| and) (\d+|"
                  + "|".join(_WORDNUM) + r") (?:more|extra|single)", s)
    if m:
        g = _WORDNUM.get(m.group(1)) or int(m.group(1))
        e = _WORDNUM.get(m.group(2)) or int(m.group(2))
        return Parsed("tally", {"groups": g, "extra": e})
    m = re.search(r"(?:one|1|each) (?:symbol|picture|icon|unit|image|figure)\s*(?:stands for|represents|=|shows|means)\s*(\d+)", s)
    if m:
        k = m.group(1)
        rest = s[m.end():]
        m2 = re.search(r"(\d+(?:\.\d+)?|" + "|".join(_WORDNUM) + r"|half a|half)\s*(?:symbols|pictures|icons|units|images|figures|symbol|units?)\b", rest)
        if m2:
            n = {"half": "1/2", "half a": "1/2"}.get(m2.group(1)) or _WORDNUM.get(m2.group(1)) or m2.group(1)
            return Parsed("scale_count", {"k": k, "n": n})
    if re.search(r"difference between the (?:highest|largest|greatest|maximum) and (?:the )?(?:lowest|smallest|least|minimum)", s):
        data = _list_after(s, r"(?:lowest|smallest|least|minimum)(?: values?| numbers?| marks?)?(?: of| in| among)?")
        if len(data) >= 2:
            return Parsed("range", {"data": data, "unit": unit})
    if re.search(r"\b(total|sum)\b", s) and not re.search(r"digit|first \d+|term", s):
        data = _list_after(s, r"\bare", r"\bwere", r"\bscored", r":")
        if len(data) >= 2:
            return Parsed("data_total", {"data": data, "unit": unit})

    # ---- prime time
    m = re.search(r"prime numbers? (?:between|from) (\d+) (?:and|to) (\d+)", s)
    if m:
        return Parsed("primes_between", {"a": m.group(1), "b": m.group(2)})
    if re.search(r"together (?:again|next)|next (?:ring|beep|flash|blink|meet|toll)\w* together|(?:ring|beep|flash|blink|toll)\w* together", s) \
            and re.search(r"every", s):
        n = re.findall(r"every (\d+)", s)
        if len(n) < 2:  # 'every 4, 6 and 9 seconds'
            ev = re.search(r"every ((?:\d+\s*(?:,|and)\s*)+\d+)", s)
            n = re.findall(r"\d+", ev.group(1)) if ev else n
        if len(n) >= 2:
            u = re.search(r"every \d+ (seconds|minutes|hours|days)", s)
            return Parsed("lcm_word", {"nums": n, "unit": u.group(1) if u else None})

    # ---- perimeter and area
    m = re.search(r"(?:rectang\w*|room|park|field|garden|plot|floor)\D{0,30}?(" + _NUM + r")\s*" + _UNIT +
                  r"\s*(?:long|in length|by|x|\*)\s*(?:and\s*)?(" + _NUM + r")\s*" + "(?:" + _UNIT + ")?" + r"\s*(?:wide|broad|in breadth|in width)?", s)
    if m and "tile" not in s:
        l, u, b = m.group(1), m.group(2), m.group(3)
        if "fenc" in s and re.search(r"(?:₹|rs\.?)\s*(" + _NUM + r")\s*(?:per|a|/)\s*(?:metre|meter|m)\b", s):
            rate = re.search(r"(?:₹|rs\.?)\s*(" + _NUM + r")\s*(?:per|a|/)\s*(?:metre|meter|m)\b", s).group(1)
            return Parsed("fencing_cost", {"l": l, "b": b, "rate": rate})
        if "perimeter" in s or "boundary" in s or "fence" in s or "around" in s:
            return Parsed("perimeter_rect", {"l": l, "b": b, "unit": u})
        if "area" in s:
            return Parsed("area_rect", {"l": l, "b": b, "unit": u})
    if "fenc" in s:
        l = re.search(r"length (?:is |of )?(" + _NUM + r")", s)
        b = re.search(r"(?:breadth|width) (?:is |of )?(" + _NUM + r")", s)
        r = re.search(r"(?:₹|rs\.?)\s*(" + _NUM + r")\s*(?:per|a|/)\s*(?:metre|meter|m)\b", s)
        if l and b and r:
            return Parsed("fencing_cost", {"l": l.group(1), "b": b.group(1), "rate": r.group(1)})
    m = re.search(r"(equilateral triangle|square|regular (" + "|".join(_POLY) + r"))\D{0,25}?(?:side|each side)\s*(?:of|is|=)?\s*(" + _NUM + r")", s)
    if m and "perimeter" in s and re.search(r"find|what|calculate", s.split("perimeter")[0] + " find"):
        if not re.search(r"perimeter (?:of [^.]*?)?(?:is|=) " + _NUM, s):
            sides = 4 if m.group(1) == "square" else 3 if "triangle" in m.group(1) else _POLY[m.group(2)]
            if sides != 4:
                return Parsed("perimeter_regular", {"sides": sides, "s": m.group(3), "unit": unit})
    m = re.search(r"perimeter of (?:a |the )?square (?:is|=) (" + _NUM + r")", s)
    if m and re.search(r"(?:find|what is) (?:its|the) (?:side|length)", s):
        return Parsed("square_side_from_perimeter", {"p": m.group(1), "unit": unit})
    m = re.search(r"area of (?:a |the )?square (?:is|=) (" + _NUM + r")", s)
    if m and re.search(r"(?:find|what is) (?:its|the) (?:side|length)", s):
        return Parsed("square_side_from_area", {"area": m.group(1), "unit": unit})
    m = re.search(r"rectang\w*.*?area (?:of |is |=)?\s*(" + _NUM + r")\s*(?:sq\.?\s*|square\s*)?" + "(?:" + _UNIT + ")?" + r".*?"
                  r"(?:length|breadth|width) (?:of |is |=)?\s*(" + _NUM + r")", s)
    if m and re.search(r"find (?:its|the) (?:breadth|width|length)|what is (?:its|the) (?:breadth|width|length)", s):
        return Parsed("rect_missing_side", {"area": m.group(1), "l": m.group(3), "unit": m.group(2) or unit})
    m = re.search(r"rectang\w*.*?perimeter (?:of |is |=)?\s*(" + _NUM + r")\s*" + "(?:" + _UNIT + ")?" + r".*?"
                  r"(?:length|breadth|width) (?:of |is |=)?\s*(" + _NUM + r")", s)
    if m and re.search(r"find (?:its|the) (?:breadth|width|length)|what is (?:its|the) (?:breadth|width|length)", s):
        return Parsed("rect_side_from_perimeter", {"p": m.group(1), "l": m.group(3), "unit": m.group(2) or unit})
    if "tile" in s:
        t = re.search(r"square tiles? of side (" + _NUM + r")\s*" + _UNIT, s)
        f = re.search(r"(" + _NUM + r")\s*" + _UNIT + r"\s*(?:long\s*and|by|x|\*)\s*(" + _NUM + r")\s*" + "(?:" + _UNIT + ")?" + r"", s[t.end():] if t else s)
        if t and f and t.group(2) == f.group(2):
            return Parsed("tiles", {"l": f.group(1), "b": f.group(3), "tl": t.group(1), "tb": t.group(1)})

    # ---- geometry facts (constructions chapter)
    m = re.search(r"how many right angles (?:does|do|are there in) (?:a |an )?(square|rectangle)", s)
    if m:
        return Parsed("const", {"value": "4"})
    if re.search(r"(?:measure of )?each angle of (?:a |an )?(square|rectangle)", s):
        return Parsed("const", {"value": "90°"})
    m = re.search(r"radius (?:of |is |=)?\s*(" + _NUM + r")", s)
    if m and "diameter" in s and re.search(r"(?:find|what is) (?:its|the) diameter", s):
        return Parsed("diameter", {"r": m.group(1), "want": "diameter", "unit": unit})
    m = re.search(r"diameter (?:of |is |=)?\s*(" + _NUM + r")", s)
    if m and "radius" in s and re.search(r"(?:find|what is) (?:its|the) radius", s):
        return Parsed("diameter", {"d": m.group(1), "want": "radius", "unit": unit})
    m = re.search(r"one diagonal of (?:a |the )?(rectangle|square) is (" + _NUM + r")", s)
    if m and "other diagonal" in s:
        return Parsed("const", {"value": f"{m.group(2)} {unit}" if unit else m.group(2)})

    # ---- fractions
    m = re.search(r"(?:reduce|simplify|write|express)\s+(\d+)/(\d+)\s+(?:to|in)\s+(?:its\s+)?(?:the\s+)?(?:lowest|simplest)", s)
    if m:
        return Parsed("simplify_fraction", {"num": int(m.group(1)), "den": int(m.group(2))})
    m = re.search(r"(\d+)/(\d+)\s+(?:in)?to (?:a )?mixed (?:fraction|number)|mixed (?:fraction|number) (?:form )?(?:of|for) (\d+)/(\d+)", s)
    if m:
        num, den = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        return Parsed("to_mixed", {"num": num, "den": den})
    m = re.search(r"(\d+)\s+(\d+)/(\d+)\s+(?:in)?(?:to|as) (?:an )?improper fraction", s)
    if m:
        return Parsed("to_improper", {"whole": m.group(1), "num": m.group(2), "den": m.group(3)})
    m = re.search(r"(?<![\d/])(\d+/\d+) of (?:₹|rs\.?\s*)?(" + _NUM + r")\s*" + "(?:" + _UNIT + ")?" + r"", s)
    if m and not re.search(r"\d/\d+ of \d+/", s):
        return Parsed("fraction_of", {"frac": m.group(1), "n": m.group(2), "unit": m.group(3)})
    if re.search(r"\d\s+\d+/\d+", s):  # mixed numbers: '2 1/2 + 1 3/4'
        body = re.sub(r"^.*?(?:evaluate|simplify|find|calculate|compute|add|subtract|work out)\s*:?\s*", "", s).rstrip("?. ")
        if re.fullmatch(r"[\d\s+\-*/()]+", body):
            expr = re.sub(r"(\d+)\s+(\d+)/(\d+)", r"(\1+\2/\3)", body)
            expr = re.sub(r"(?<![\d.(+])(\d+)/(\d+)(?![\d.])", r"(\1/\2)", expr)
            return Parsed("fraction_op", {"expr": expr})

    # ---- one-step word problems (exactly two whole numbers in the text, so the operation is unambiguous)
    ints = re.findall(r"(?<![\d.,/-])\d+(?![\d,/]|\.\d)", s)  # a full stop after a number ends the sentence
    if len(ints) == 2 and len(_nums(s)) == 2:
        a, b = ints
        take = r"\b(gave|gives|give|sold|sells|lost|loses|ate|eats|used|uses|spent|spends|broke|took away|gave away|donated|threw away)\b"
        add = r"\b(got|gets|bought|buys|received|receives|found|finds|collected|added|picked)\b"
        if re.search(take, s) and re.search(r"\b(left|now|remain\w*|still)\b", s) and re.search(r"\b(had|has|have|there (?:were|are)|bought|baked|picked)\b", s):
            if s.index(a) < s.index(b) and int(a) >= int(b):
                return Parsed("word_op", {"a": a, "b": b, "op": "-"})
        if re.search(add, s) and re.search(r"\b(now|in all|altogether|total|together)\b", s) and re.search(r"\b(had|has|have)\b", s) \
                and not re.search(take, s):
            return Parsed("word_op", {"a": a, "b": b, "op": "+"})
        if re.search(r"\beach\b", s) and re.search(r"\b(in all|altogether|in total|total|how many \w+ (?:are there|in all))\b", s) \
                and not re.search(r"equally|share|distribut|divid", s):
            return Parsed("word_op", {"a": a, "b": b, "op": "*"})
        if re.search(r"(shared|distributed|divided|split)\s+equally|equally (?:among|between)", s) and re.search(r"\beach\b", s):
            if s.index(a) < s.index(b) and int(b) and int(a) % int(b) == 0:
                return Parsed("word_op", {"a": a, "b": b, "op": "/"})

    # ---- integers in context
    m = re.search(r"(?:is|at|on|was)\s+(?:floor\s+|level\s+)?(" + _NUM + r")\s*(°\s*c|degrees?)?.*?\b"
                  r"(goes up|go up|rises|rose|climbs|increases|goes down|go down|falls|fell|drops|dropped|decreases|descends)"
                  r"\s*(?:by\s*)?(" + _NUM + r")", s)
    if m and re.search(r"floor|temperature|°|level|lift|elevator|diver|submarine|depth|above|below|sea|height", s):
        up = m.group(3) in ("goes up", "go up", "rises", "rose", "climbs", "increases")
        return Parsed("int_change", {"start": m.group(1), "change": m.group(4) if up else f"-{m.group(4)}".replace("--", ""),
                                     "unit": "°C" if m.group(2) or "°c" in s else None})
    return None


@solver("word_op")
def _word_op(p):
    a, b, op = int(p["a"]), int(p["b"]), p["op"]
    v = {"+": a + b, "-": a - b, "*": a * b, "/": Fraction(a, b)}[op]
    return _num(Fraction(v))
