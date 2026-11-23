"""Canonical number formatting shared by the verifier, the generators and the <calc> tool."""
from __future__ import annotations

from fractions import Fraction


def is_terminating(v: Fraction) -> bool:
    """True if v has a finite decimal expansion (denominator only has factors 2 and 5)."""
    d = v.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def fmt_frac(v: Fraction) -> str:
    """'5', '-3/4' (always lowest terms)."""
    v = Fraction(v)
    if v.denominator == 1:
        return str(v.numerator)
    return f"{v.numerator}/{v.denominator}"


def fmt_decimal(v: Fraction, max_places: int = 12) -> str:
    """Exact decimal for terminating values ('0.15', '-2.5', '7'); falls back to a fraction."""
    v = Fraction(v)
    if v.denominator == 1:
        return str(v.numerator)
    if not is_terminating(v):
        return fmt_frac(v)
    sign = "-" if v < 0 else ""
    v = abs(v)
    places = 0
    while (v * 10**places).denominator != 1:
        places += 1
        if places > max_places:
            return fmt_frac(v if not sign else -v)
    scaled = int(v * 10**places)
    s = str(scaled).rjust(places + 1, "0")
    return f"{sign}{s[:-places]}.{s[-places:]}"


def fmt_num(v: Fraction, prefer_decimal: bool = False) -> str:
    v = Fraction(v)
    if prefer_decimal and is_terminating(v):
        return fmt_decimal(v)
    return fmt_frac(v)


def fmt_mixed(v: Fraction) -> str:
    """Mixed-number form: '2 1/3' for 7/3."""
    v = Fraction(v)
    if v.denominator == 1 or abs(v) < 1:
        return fmt_frac(v)
    sign = "-" if v < 0 else ""
    a = abs(v)
    whole, rem = divmod(a.numerator, a.denominator)
    return f"{sign}{whole} {rem}/{a.denominator}"


def indian_commas(n: int) -> str:
    """1234567 -> '12,34,567'"""
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) <= 3:
        return sign + s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return sign + ",".join(groups + [tail])


def international_commas(n: int) -> str:
    """1234567 -> '1,234,567'"""
    return f"{n:,}"
