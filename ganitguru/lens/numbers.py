"""Reading numbers the way Class 7 notebooks write them.

* Indian grouping 29,05,32,481 and international/American grouping 290,532,481
* scale words: thousand, lakh, crore (Indian) and million, billion, trillion (American)
* number names: "twenty-nine crore five lakh thirty-two thousand four hundred eighty-one"
* mixes: "640 crore", "1 lakh", "100 thousands", "6.4 billion"
"""
from __future__ import annotations

import re
from fractions import Fraction

SCALES = {
    "thousand": 10**3, "thousands": 10**3, "hazar": 10**3, "hazaar": 10**3,
    "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5, "lakh's": 10**5,
    "crore": 10**7, "crores": 10**7, "cr": 10**7,
    "arab": 10**9, "arabs": 10**9, "kharab": 10**11,
    "million": 10**6, "millions": 10**6,
    "billion": 10**9, "billions": 10**9,
    "trillion": 10**12, "trillions": 10**12,
}
UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
HUNDRED = {"hundred": 100, "hundreds": 100}
FILLER = {"and", "only", "rupees", "rs", "₹"}

_NUM = r"\d[\d,]*(?:\.\d+)?"


def grouping(numeral: str) -> str | None:
    """'indian', 'international', 'both' (fits both, e.g. 12,345), 'none' (no commas) or None (invalid commas)."""
    s = numeral.strip().lstrip("+-−")
    if "." in s:
        s = s.split(".", 1)[0]
    if "," not in s:
        return "none" if s.isdigit() else None
    parts = s.split(",")
    if not all(p.isdigit() for p in parts) or not 1 <= len(parts[0]) <= 3:
        return None
    intl = len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:])
    indian = len(parts[-1]) == 3 and len(parts[0]) <= 2 and all(len(p) == 2 for p in parts[1:-1])
    if intl and indian:
        return "both"
    return "international" if intl else "indian" if indian else None


def parse_numeral(s: str) -> Fraction | None:
    """'29,05,32,481' / '290,532,481' / '6.4' / '-142' -> exact value. None if commas are malformed."""
    t = s.strip().replace("−", "-").replace(" ", "")
    if not re.fullmatch(r"[+-]?\d[\d,]*(\.\d+)?", t):
        return None
    if "," in t and grouping(t) is None:
        return None
    return Fraction(t.replace(",", ""))


def _tokens(s: str) -> list[str]:
    s = s.lower().replace("−", "-")
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", s)      # twenty-nine
    s = re.sub(r"(\d)([a-z])", r"\1 \2", s)           # 640crore
    return re.findall(_NUM + r"|[a-z']+|-", s)


def parse_quantity(s: str) -> Fraction | None:
    """Value of a number written with digits and/or words. None unless the whole text is one quantity."""
    if s is None:
        return None
    text = s.strip().strip(".")
    if not text:
        return None
    direct = parse_numeral(text)
    if direct is not None:
        return direct
    toks = _tokens(text)
    if not toks:
        return None
    neg = False
    if toks[0] in ("-", "minus"):
        neg, toks = True, toks[1:]
    total, current, seen, last_scale = Fraction(0), Fraction(0), False, None
    for t in toks:
        if t in FILLER:
            continue
        if re.fullmatch(_NUM, t):
            v = parse_numeral(t)
            if v is None:
                return None
            if current and seen and last_scale is None:
                return None  # two bare numbers in a row: not one quantity
            current += v
            seen, last_scale = True, None
        elif t in UNITS or t in TENS:
            current += UNITS.get(t, TENS.get(t, 0))
            seen, last_scale = True, None
        elif t in HUNDRED:
            current = (current or 1) * 100
            seen = True
        elif t in SCALES:
            sc = SCALES[t]
            if current == 0 and total > 0:
                total *= sc          # "one thousand crore"
            else:
                total += (current or 1) * sc
            current, seen, last_scale = Fraction(0), True, sc
        else:
            return None
    if not seen:
        return None
    v = total + current
    return -v if neg else v


def round_to(n: Fraction | int, place: int) -> int:
    """Round half up to a multiple of `place` (school rule: 5 and above rounds up)."""
    n = Fraction(n)
    q, r = divmod(n, place)
    return int((q + (1 if r * 2 >= place else 0)) * place)


PLACES = {
    "ten": 10, "tens": 10, "hundred": 100, "hundreds": 100, "thousand": 1000, "thousands": 1000,
    "ten thousand": 10**4, "ten thousands": 10**4, "lakh": 10**5, "lakhs": 10**5, "ten lakh": 10**6,
    "ten lakhs": 10**6, "crore": 10**7, "crores": 10**7, "ten crore": 10**8, "hundred thousand": 10**5,
    "million": 10**6, "ten million": 10**7, "hundred million": 10**8, "billion": 10**9,
}
