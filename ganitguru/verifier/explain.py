"""Worked steps written by the verifier, for when the model's own working is wrong.

worked_steps(qtype, params, answer, lang) -> list of short steps, or None when no template exists.
Every number in a step is computed here with exact arithmetic, and the last step always states the
verifier's answer, so the steps can never disagree with the answer the student is shown.
"""
from __future__ import annotations

import math
from fractions import Fraction

import sympy as sp

from .fmt import fmt_frac, fmt_mixed
from .safe_eval import safe_eval


def _F(x) -> Fraction:
    return x if isinstance(x, Fraction) else safe_eval(str(x))


def _n(v) -> str:
    v = Fraction(v)
    if v.denominator == 1:
        return str(v.numerator)
    if 10 ** 6 % v.denominator == 0 or all(p in (2, 5) for p in sp.factorint(v.denominator)):
        s = f"{float(v):.6f}".rstrip("0").rstrip(".")
        return s
    return fmt_frac(v)


def _u(unit) -> str:
    return f" {unit}" if unit else ""


def worked_steps(qtype: str, p: dict, answer: str, lang: str = "en") -> list[str] | None:
    hi = lang == "hi"

    def t(en: str, hn: str) -> str:
        return hn if hi else en

    final = t(f"Answer: {answer}", f"उत्तर: {answer}")
    f = _STEPS.get(qtype)
    if f is None:
        return None
    try:
        body = f(p, t)
    except Exception:  # noqa: BLE001 - a template that cannot run must not break the reply
        return None
    return body + [final] if body is not None else None


def _arith(p, t):
    return [t(f"Work it out in order (brackets, then × and ÷, then + and −): {p['expr']} = {_n(_F(p['expr']))}",
              f"क्रम से हल करें (पहले कोष्ठक, फिर × और ÷, फिर + और −): {p['expr']} = {_n(_F(p['expr']))}")]


def _fraction_op(p, t):
    import re
    expr = p["expr"]
    fr = [Fraction(int(a), int(b)) for a, b in re.findall(r"(\d+)\s*/\s*(\d+)", expr)]
    v = _F(expr)
    simple = re.fullmatch(r"\s*\(?\s*\d+\s*/\s*\d+\s*\)?\s*[+\-]\s*\(?\s*\d+\s*/\s*\d+\s*\)?\s*", expr)
    ops = re.findall(r"\d\s*\)?\s*([+\-])\s*\(?\s*\d", expr)
    if simple and len(fr) == 2 and len(ops) == 1:
        a, b = fr
        l = math.lcm(a.denominator, b.denominator)
        na, nb = a.numerator * (l // a.denominator), b.numerator * (l // b.denominator)
        top = na + nb if ops[0] == "+" else na - nb
        steps = [t(f"LCM of the denominators {a.denominator} and {b.denominator} = {l}",
                   f"हरों {a.denominator} और {b.denominator} का ल.स. = {l}"),
                 t(f"Make equivalent fractions: {fmt_frac(a)} = {na}/{l} and {fmt_frac(b)} = {nb}/{l}",
                   f"तुल्य भिन्न बनाएँ: {fmt_frac(a)} = {na}/{l} और {fmt_frac(b)} = {nb}/{l}"),
                 t(f"{'Add' if ops[0] == '+' else 'Subtract'} the numerators: {na} {ops[0]} {nb} = {top}, so we get {top}/{l}",
                   f"अंशों को {'जोड़ें' if ops[0] == '+' else 'घटाएँ'}: {na} {ops[0]} {nb} = {top}, तो {top}/{l}")]
        if math.gcd(abs(top), l) != 1:
            g = math.gcd(top, l)
            steps.append(t(f"Divide top and bottom by {g}: {top}/{l} = {fmt_frac(v)}",
                           f"अंश और हर को {g} से भाग दें: {top}/{l} = {fmt_frac(v)}"))
        return steps
    mixed = re.findall(r"\((\d+)\+(\d+)/(\d+)\)", expr.replace(" ", ""))
    ops2 = re.findall(r"\)\s*([+\-])\s*\(", expr)
    if len(mixed) == 2 and len(ops2) == 1:
        (w1, a1, b1), (w2, a2, b2) = [tuple(map(int, m)) for m in mixed]
        f1, f2 = Fraction(w1 * b1 + a1, b1), Fraction(w2 * b2 + a2, b2)
        l = math.lcm(b1, b2)
        n1, n2 = f1.numerator * (l // f1.denominator), f2.numerator * (l // f2.denominator)
        top = n1 + n2 if ops2[0] == "+" else n1 - n2
        out = [t(f"Change to improper fractions: {w1} {a1}/{b1} = {w1 * b1 + a1}/{b1}, {w2} {a2}/{b2} = {w2 * b2 + a2}/{b2}",
                 f"विषम भिन्न बनाएँ: {w1} {a1}/{b1} = {w1 * b1 + a1}/{b1}, {w2} {a2}/{b2} = {w2 * b2 + a2}/{b2}"),
               t(f"LCM of {b1} and {b2} = {l}: {n1}/{l} {ops2[0]} {n2}/{l} = {top}/{l}",
                 f"{b1} और {b2} का ल.स. = {l}: {n1}/{l} {ops2[0]} {n2}/{l} = {top}/{l}")]
        if math.gcd(abs(top), l) != 1:
            out.append(t(f"Simplify: {top}/{l} = {fmt_frac(v)}", f"सरल करें: {top}/{l} = {fmt_frac(v)}"))
        if abs(v) > 1 and v.denominator != 1:
            out.append(t(f"As a mixed number: {fmt_mixed(v)}", f"मिश्रित संख्या में: {fmt_mixed(v)}"))
        return out
    return [t(f"Change mixed numbers to improper fractions and work it out: {expr} = {fmt_frac(v)}",
              f"मिश्रित संख्याओं को विषम भिन्न बनाकर हल करें: {expr} = {fmt_frac(v)}")]


def _simplify_fraction(p, t):
    a, b = int(p["num"]), int(p["den"])
    g = math.gcd(a, b)
    return [t(f"HCF of {a} and {b} = {g}", f"{a} और {b} का म.स. = {g}"),
            t(f"Divide top and bottom by {g}: {a}/{b} = {a // g}/{b // g}", f"अंश और हर को {g} से भाग दें: {a}/{b} = {a // g}/{b // g}")]


def _compare_fractions(p, t):
    a, b = _F(p["a"]), _F(p["b"])
    l = math.lcm(a.denominator, b.denominator)
    na, nb = a * l, b * l
    return [t(f"Common denominator {l}: {p['a']} = {_n(na)}/{l}, {p['b']} = {_n(nb)}/{l}",
              f"समान हर {l}: {p['a']} = {_n(na)}/{l}, {p['b']} = {_n(nb)}/{l}"),
            t(f"Compare the numerators {_n(na)} and {_n(nb)}", f"अंशों {_n(na)} और {_n(nb)} की तुलना करें")]


def _factor_line(n: int) -> str:
    fs = sp.factorint(n)
    return " × ".join(str(q) for q in sorted(fs) for _ in range(fs[q])) or "1"


def _hcf(p, t):
    ns = [int(x) for x in p["nums"]]
    lines = [f"{n} = {_factor_line(n)}" for n in ns]
    g = math.gcd(*ns)
    return lines + [t(f"Take the prime factors common to all: HCF = {_factor_line(g) if g > 1 else 1} = {g}",
                      f"सभी में उभयनिष्ठ अभाज्य गुणनखंड लें: म.स. = {_factor_line(g) if g > 1 else 1} = {g}")]


def _lcm(p, t):
    ns = [int(x) for x in p["nums"]]
    lines = [f"{n} = {_factor_line(n)}" for n in ns]
    l = math.lcm(*ns)
    return lines + [t(f"Take each prime the greatest number of times it appears: LCM = {_factor_line(l)} = {l}",
                      f"हर अभाज्य संख्या को अधिकतम बार लें: ल.स. = {_factor_line(l)} = {l}")]


def _lcm_word(p, t):
    return [t(f"They happen together again after a common multiple of {', '.join(map(str, p['nums']))}; we need the smallest one (LCM).",
              f"वे फिर एक साथ {', '.join(map(str, p['nums']))} के सार्व गुणज पर होंगे; सबसे छोटा (ल.स.) चाहिए।")] + _lcm(p, t)


def _is_prime(p, t):
    n = int(p["n"])
    if sp.isprime(n):
        r = math.isqrt(n)
        return [t(f"Check division by primes up to √{n} ≈ {r}: none divides {n} exactly.",
                  f"√{n} ≈ {r} तक की अभाज्य संख्याओं से भाग दें: कोई भी {n} को पूरा नहीं बाँटती।"),
                t(f"So {n} has only two factors, 1 and {n}.", f"इसलिए {n} के केवल दो गुणनखंड हैं, 1 और {n}।")]
    d = min(sp.factorint(n)) if n > 1 else None
    if d is None:
        return [t(f"{n} is not prime: a prime has exactly two factors.", f"{n} अभाज्य नहीं है: अभाज्य के ठीक दो गुणनखंड होते हैं।")]
    return [t(f"{n} = {d} × {n // d}, so {n} has a factor other than 1 and itself.",
              f"{n} = {d} × {n // d}, तो {n} का 1 और स्वयं के अलावा भी गुणनखंड है।")]


def _prime_factorisation(p, t):
    n = int(p["n"])
    steps, m = [], n
    for q in sorted(sp.factorint(n)):
        while m % q == 0:
            steps.append(f"{m} ÷ {q} = {m // q}")
            m //= q
    return steps + [f"{n} = {_factor_line(n)}"]


def _divisible(p, t):
    n, d = int(p["n"]), int(p["d"])
    ds = sum(int(c) for c in str(n))
    rule = {3: t(f"Sum of digits = {ds}; {ds} {'is' if ds % 3 == 0 else 'is not'} divisible by 3.",
                 f"अंकों का योग = {ds}; {ds} 3 से {'विभाज्य है' if ds % 3 == 0 else 'विभाज्य नहीं है'}।"),
            9: t(f"Sum of digits = {ds}; {ds} {'is' if ds % 9 == 0 else 'is not'} divisible by 9.",
                 f"अंकों का योग = {ds}; {ds} 9 से {'विभाज्य है' if ds % 9 == 0 else 'विभाज्य नहीं है'}।"),
            4: t(f"Last two digits = {n % 100}; {n % 100} {'is' if n % 4 == 0 else 'is not'} divisible by 4.",
                 f"अंतिम दो अंक = {n % 100}; {n % 100} 4 से {'विभाज्य है' if n % 4 == 0 else 'विभाज्य नहीं है'}।"),
            2: t(f"The last digit is {n % 10}.", f"अंतिम अंक {n % 10} है।"),
            5: t(f"The last digit is {n % 10}.", f"अंतिम अंक {n % 10} है।"),
            10: t(f"The last digit is {n % 10}.", f"अंतिम अंक {n % 10} है।")}
    q, r = divmod(n, d)
    return [rule.get(d, t(f"{n} ÷ {d} = {q} remainder {r}", f"{n} ÷ {d} = {q} शेषफल {r}"))]


def _place_value_digit(p, t):
    s, d = str(int(p["n"])), str(p["d"])
    i = s.index(d)
    names = ["ones", "tens", "hundreds", "thousands", "ten thousands", "lakhs", "ten lakhs", "crores"]
    pos = len(s) - 1 - i
    return [t(f"In {s}, the digit {d} is in the {names[pos] if pos < len(names) else f'10^{pos}'} place.",
              f"{s} में अंक {d} 10^{pos} के स्थान पर है।"),
            f"{d} × {10 ** pos} = {int(d) * 10 ** pos}"]


def _round(p, t):
    n, to = int(p["n"]), int(p["to"])
    lo = n // to * to
    return [t(f"{n} lies between {lo} and {lo + to}; halfway is {lo + to // 2}.",
              f"{n}, {lo} और {lo + to} के बीच है; बीच का मान {lo + to // 2} है।"),
            t(f"{n} is {'at or above' if n - lo >= to / 2 else 'below'} halfway, so round {'up' if n - lo >= to / 2 else 'down'}.",
              f"{n} बीच के मान से {'बराबर या अधिक' if n - lo >= to / 2 else 'कम'} है।")]


def _sum_first(p, t):
    n, kind = int(p["n"]), p.get("kind", "odd")
    if kind == "odd":
        return [t(f"The sum of the first n odd numbers is n × n.", "पहली n विषम संख्याओं का योग n × n होता है।"), f"{n} × {n} = {n * n}"]
    if kind == "even":
        return [t("The sum of the first n even numbers is n × (n + 1).", "पहली n सम संख्याओं का योग n × (n + 1) होता है।"),
                f"{n} × {n + 1} = {n * (n + 1)}"]
    return [t("The sum 1 + 2 + … + n is n × (n + 1) ÷ 2.", "1 + 2 + … + n का योग n × (n + 1) ÷ 2 होता है।"),
            f"{n} × {n + 1} ÷ 2 = {n * (n + 1) // 2}"]


def _sum_odd(p, t):
    return _sum_first({"n": p["n"], "kind": "odd"}, t)


def _next_term(p, t):
    seq = [Fraction(x) for x in p["seq"]]
    d = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
    if len(set(d)) == 1:
        return [t(f"Each term is {_n(d[0])} more than the one before.", f"हर पद पिछले से {_n(d[0])} अधिक है।"),
                f"{_n(seq[-1])} + {_n(d[0])} = {_n(seq[-1] + d[0])}"]
    if all(x != 0 for x in seq):
        r = {seq[i + 1] / seq[i] for i in range(len(seq) - 1)}
        if len(r) == 1:
            k = r.pop()
            return [t(f"Each term is {_n(k)} times the one before.", f"हर पद पिछले का {_n(k)} गुना है।"),
                    f"{_n(seq[-1])} × {_n(k)} = {_n(seq[-1] * k)}"]
    d2 = [d[i + 1] - d[i] for i in range(len(d) - 1)]
    if d2 and len(set(d2)) == 1:
        nd = d[-1] + d2[0]
        return [t(f"Differences: {', '.join(_n(x) for x in d)}. They grow by {_n(d2[0])} each time.",
                  f"अंतर: {', '.join(_n(x) for x in d)}। हर बार {_n(d2[0])} बढ़ते हैं।"),
                t(f"Next difference = {_n(nd)}, so next term = {_n(seq[-1])} + {_n(nd)} = {_n(seq[-1] + nd)}",
                  f"अगला अंतर = {_n(nd)}, तो अगला पद = {_n(seq[-1])} + {_n(nd)} = {_n(seq[-1] + nd)}")]
    return None


def _nth_term(p, t):
    seq, n = [Fraction(x) for x in p["seq"]], int(p["n"])
    d = {seq[i + 1] - seq[i] for i in range(len(seq) - 1)}
    if len(d) == 1:
        k = d.pop()
        return [t(f"Each term is {_n(k)} more than the one before.", f"हर पद पिछले से {_n(k)} अधिक है।"),
                t(f"Term {n} = first term + ({n} − 1) × {_n(k)} = {_n(seq[0])} + {n - 1} × {_n(k)} = {_n(seq[0] + (n - 1) * k)}",
                  f"{n}वाँ पद = पहला पद + ({n} − 1) × {_n(k)} = {_n(seq[0])} + {n - 1} × {_n(k)} = {_n(seq[0] + (n - 1) * k)}")]
    r = seq[1] / seq[0]
    return [t(f"Each term is {_n(r)} times the one before.", f"हर पद पिछले का {_n(r)} गुना है।"),
            t(f"Term {n} = {_n(seq[0])} × {_n(r)}^{n - 1} = {_n(seq[0] * r ** (n - 1))}",
              f"{n}वाँ पद = {_n(seq[0])} × {_n(r)}^{n - 1} = {_n(seq[0] * r ** (n - 1))}")]


def _series_sum(p, t):
    a, b, last = int(p["a"]), int(p["b"]), int(p["last"])
    d = b - a
    n = (last - a) // d + 1
    return [t(f"There are {n} terms, going up by {d}.", f"कुल {n} पद हैं, हर बार {d} बढ़ते हैं।"),
            t(f"Pair the first and last: {a} + {last} = {a + last}. There are {n} ÷ 2 such pairs.",
              f"पहले और आखिरी को जोड़ें: {a} + {last} = {a + last}। ऐसे {n} ÷ 2 जोड़े हैं।"),
            f"{a + last} × {n} ÷ 2 = {_n(Fraction((a + last) * n, 2))}"]


def _per_rect(p, t):
    l, b = _F(p["l"]), _F(p["b"])
    return [t("Perimeter of a rectangle = 2 × (length + breadth)", "आयत का परिमाप = 2 × (लंबाई + चौड़ाई)"),
            f"= 2 × ({_n(l)} + {_n(b)}) = 2 × {_n(l + b)} = {_n(2 * (l + b))}{_u(p.get('unit'))}"]


def _area_rect(p, t):
    l, b = _F(p["l"]), _F(p["b"])
    u = p.get("unit")
    return [t("Area of a rectangle = length × breadth", "आयत का क्षेत्रफल = लंबाई × चौड़ाई"),
            f"= {_n(l)} × {_n(b)} = {_n(l * b)}{_u(u + '²' if u else None)}"]


def _per_sq(p, t):
    s = _F(p["s"])
    return [t("Perimeter of a square = 4 × side", "वर्ग का परिमाप = 4 × भुजा"), f"= 4 × {_n(s)} = {_n(4 * s)}{_u(p.get('unit'))}"]


def _area_sq(p, t):
    s = _F(p["s"])
    u = p.get("unit")
    return [t("Area of a square = side × side", "वर्ग का क्षेत्रफल = भुजा × भुजा"), f"= {_n(s)} × {_n(s)} = {_n(s * s)}{_u(u + '²' if u else None)}"]


def _per_regular(p, t):
    k, s = int(p["sides"]), _F(p["s"])
    return [t(f"All {k} sides are equal, so perimeter = {k} × side", f"सभी {k} भुजाएँ बराबर हैं, तो परिमाप = {k} × भुजा"),
            f"= {k} × {_n(s)} = {_n(k * s)}{_u(p.get('unit'))}"]


def _sq_side_p(p, t):
    P = _F(p["p"])
    return [t("Perimeter = 4 × side, so side = perimeter ÷ 4", "परिमाप = 4 × भुजा, तो भुजा = परिमाप ÷ 4"),
            f"= {_n(P)} ÷ 4 = {_n(P / 4)}{_u(p.get('unit'))}"]


def _sq_side_a(p, t):
    A = _F(p["area"])
    s = Fraction(str(sp.sqrt(sp.Rational(str(A)))))
    return [t("Area = side × side, so find the number that multiplied by itself gives the area.",
              "क्षेत्रफल = भुजा × भुजा, तो वह संख्या ढूँढें जिसे स्वयं से गुणा करने पर क्षेत्रफल मिले।"),
            f"{_n(s)} × {_n(s)} = {_n(A)}"]


def _rect_missing(p, t):
    A, l = _F(p["area"]), _F(p["l"])
    return [t("Area = length × breadth, so the other side = area ÷ known side", "क्षेत्रफल = लंबाई × चौड़ाई, तो दूसरी भुजा = क्षेत्रफल ÷ ज्ञात भुजा"),
            f"= {_n(A)} ÷ {_n(l)} = {_n(A / l)}{_u(p.get('unit'))}"]


def _rect_side_p(p, t):
    P, l = _F(p["p"]), _F(p["l"])
    return [t("Perimeter = 2 × (length + breadth), so length + breadth = perimeter ÷ 2", "परिमाप = 2 × (लंबाई + चौड़ाई), तो लंबाई + चौड़ाई = परिमाप ÷ 2"),
            f"{_n(P)} ÷ 2 = {_n(P / 2)}", f"{_n(P / 2)} − {_n(l)} = {_n(P / 2 - l)}{_u(p.get('unit'))}"]


def _fencing(p, t):
    l, b, r = _F(p["l"]), _F(p["b"]), _F(p["rate"])
    per = 2 * (l + b)
    return [t("Length of fence = perimeter = 2 × (length + breadth)", "बाड़ की लंबाई = परिमाप = 2 × (लंबाई + चौड़ाई)"),
            f"= 2 × ({_n(l)} + {_n(b)}) = {_n(per)} m",
            t(f"Cost = {_n(per)} × ₹{_n(r)} = ₹{_n(per * r)}", f"खर्च = {_n(per)} × ₹{_n(r)} = ₹{_n(per * r)}")]


def _tiles(p, t):
    l, b, tl, tb = _F(p["l"]), _F(p["b"]), _F(p["tl"]), _F(p["tb"])
    return [t(f"Area of the floor = {_n(l)} × {_n(b)} = {_n(l * b)}", f"फ़र्श का क्षेत्रफल = {_n(l)} × {_n(b)} = {_n(l * b)}"),
            t(f"Area of one tile = {_n(tl)} × {_n(tb)} = {_n(tl * tb)}", f"एक टाइल का क्षेत्रफल = {_n(tl)} × {_n(tb)} = {_n(tl * tb)}"),
            t(f"Number of tiles = {_n(l * b)} ÷ {_n(tl * tb)} = {_n(l * b / (tl * tb))}", f"टाइलों की संख्या = {_n(l * b)} ÷ {_n(tl * tb)} = {_n(l * b / (tl * tb))}")]


def _complement(p, t):
    a = _F(p["angle"])
    return [t("Complementary angles add up to 90°.", "पूरक कोणों का योग 90° होता है।"), f"90° − {_n(a)}° = {_n(90 - a)}°"]


def _supplement(p, t):
    a = _F(p["angle"])
    return [t("Supplementary angles (angles on a straight line) add up to 180°.", "संपूरक कोणों (सरल रेखा पर कोण) का योग 180° होता है।"),
            f"180° − {_n(a)}° = {_n(180 - a)}°"]


def _tri3(p, t):
    a, b = _F(p["a"]), _F(p["b"])
    return [t("The angles of a triangle add up to 180°.", "त्रिभुज के कोणों का योग 180° होता है।"),
            f"180° − ({_n(a)}° + {_n(b)}°) = 180° − {_n(a + b)}° = {_n(180 - a - b)}°"]


def _clock(p, t):
    h, m = int(p["h"]) % 12, int(p.get("m", 0))
    hour = Fraction(60 * h + m, 2)
    minute = 6 * m
    a = abs(hour - minute)
    steps = [t(f"Hour hand: 30° per hour (+ 0.5° per minute) → {_n(hour)}° from 12.", f"घंटे की सुई: हर घंटे 30° (+ हर मिनट 0.5°) → 12 से {_n(hour)}°"),
             t(f"Minute hand: 6° per minute → {minute}° from 12.", f"मिनट की सुई: हर मिनट 6° → 12 से {minute}°"),
             t(f"Difference = {_n(a)}°", f"अंतर = {_n(a)}°")]
    if a > 180:
        steps.append(t(f"Take the smaller angle: 360° − {_n(a)}° = {_n(360 - a)}°", f"छोटा कोण लें: 360° − {_n(a)}° = {_n(360 - a)}°"))
    return steps


def _hand_turn(p, t):
    if p["hand"] == "minute":
        m = _F(p["minutes"])
        return [t("The minute hand turns 360° in 60 minutes, so 6° each minute.", "मिनट की सुई 60 मिनट में 360° घूमती है, यानी हर मिनट 6°।"),
                f"{_n(m)} × 6° = {_n(6 * m)}°"]
    h = _F(p["hours"])
    return [t("The hour hand turns 360° in 12 hours, so 30° each hour.", "घंटे की सुई 12 घंटे में 360° घूमती है, यानी हर घंटे 30°।"),
            f"{_n(h)} × 30° = {_n(30 * h)}°"]


def _classify(p, t):
    return [t("Acute: less than 90°. Right: exactly 90°. Obtuse: between 90° and 180°. Straight: 180°. Reflex: between 180° and 360°.",
              "न्यून: 90° से कम। समकोण: ठीक 90°। अधिक कोण: 90° और 180° के बीच। ऋजु कोण: 180°। प्रतिवर्ती: 180° और 360° के बीच।"),
            t(f"Compare {p['a']}° with these.", f"{p['a']}° की इनसे तुलना करें।")]


def _arrange(p, t):
    big = p["which"] == "largest"
    return [t(f"For the {'largest' if big else 'smallest'} number, put the digits in {'decreasing' if big else 'increasing'} order"
              f"{'' if big else ' (a number cannot start with 0)'}.",
              f"{'सबसे बड़ी' if big else 'सबसे छोटी'} संख्या के लिए अंकों को {'घटते' if big else 'बढ़ते'} क्रम में रखें"
              f"{'' if big else ' (संख्या 0 से शुरू नहीं हो सकती)'}।")]


def _ndigit(p, t):
    n = int(p["n"])
    if p["which"] == "smallest":
        return [t(f"The smallest {n}-digit number is 1 followed by {n - 1} zeros.", f"सबसे छोटी {n}-अंकीय संख्या 1 के बाद {n - 1} शून्य है।")]
    return [t(f"The largest {n}-digit number has {n} nines.", f"सबसे बड़ी {n}-अंकीय संख्या में {n} नौ होते हैं।")]


def _count_nd(p, t):
    n = int(p["n"])
    lo, hi = 10 ** (n - 1), 10 ** n - 1
    return [t(f"{n}-digit numbers go from {lo} to {hi}.", f"{n}-अंकीय संख्याएँ {lo} से {hi} तक हैं।"),
            f"{hi} − {lo} + 1 = {hi - lo + 1}"]


def _digit_sum(p, t):
    s = str(abs(int(p["n"])))
    return [" + ".join(s) + f" = {sum(int(c) for c in s)}"]


def _pick(p, t):
    vals = sorted(_F(x) for x in p["vals"])
    return [t("Arrange in increasing order: " + " < ".join(_n(v) for v in vals),
              "बढ़ते क्रम में लिखें: " + " < ".join(_n(v) for v in vals))]


def _data_total(p, t):
    d = [_F(x) for x in p["data"]]
    return [" + ".join(_n(x) for x in d) + f" = {_n(sum(d))}"]


def _range(p, t):
    d = [_F(x) for x in p["data"]]
    return [t(f"Highest = {_n(max(d))}, lowest = {_n(min(d))}", f"सबसे बड़ा = {_n(max(d))}, सबसे छोटा = {_n(min(d))}"),
            f"{_n(max(d))} − {_n(min(d))} = {_n(max(d) - min(d))}"]


def _mean(p, t):
    d = [_F(x) for x in p["data"]]
    return [t(f"Sum = {' + '.join(_n(x) for x in d)} = {_n(sum(d))}", f"योग = {' + '.join(_n(x) for x in d)} = {_n(sum(d))}"),
            t(f"Mean = sum ÷ number of values = {_n(sum(d))} ÷ {len(d)} = {_n(sum(d) / len(d))}",
              f"माध्य = योग ÷ मानों की संख्या = {_n(sum(d))} ÷ {len(d)} = {_n(sum(d) / len(d))}")]


def _scale(p, t):
    k, n = _F(p["k"]), _F(p["n"])
    return [t(f"Each symbol (unit) stands for {_n(k)}.", f"हर चिह्न (इकाई) {_n(k)} दर्शाता है।"), f"{_n(n)} × {_n(k)} = {_n(n * k)}"]


def _tally(p, t):
    g, e = int(p["groups"]), int(p["extra"])
    return [t("Each tally group stands for 5.", "हर मिलान समूह 5 दर्शाता है।"), f"{g} × 5 + {e} = {5 * g + e}"]


def _primes_between(p, t):
    a, b = int(p["a"]), int(p["b"])
    return [t(f"Check each number from {a + 1} to {b - 1}; keep those with exactly two factors.",
              f"{a + 1} से {b - 1} तक हर संख्या जाँचें; केवल दो गुणनखंड वाली रखें।")]


def _fraction_of(p, t):
    fr, n = _F(p["frac"]), _F(p["n"])
    return [t(f"{fmt_frac(fr)} of {_n(n)} means {_n(n)} ÷ {fr.denominator} × {fr.numerator}",
              f"{_n(n)} का {fmt_frac(fr)} मतलब {_n(n)} ÷ {fr.denominator} × {fr.numerator}"),
            f"{_n(n)} ÷ {fr.denominator} = {_n(n / fr.denominator)}", f"{_n(n / fr.denominator)} × {fr.numerator} = {_n(n * fr)}{_u(p.get('unit'))}"]


def _to_mixed(p, t):
    a, b = int(p["num"]), int(p["den"])
    q, r = divmod(a, b)
    return [f"{a} ÷ {b} = {q} {t('remainder', 'शेषफल')} {r}",
            t(f"Whole part {q}, remainder {r} over {b}: {fmt_mixed(Fraction(a, b))}", f"पूर्ण भाग {q}, शेष {r}/{b}: {fmt_mixed(Fraction(a, b))}")]


def _to_improper(p, t):
    w, a, b = int(p["whole"]), int(p["num"]), int(p["den"])
    return [f"{w} × {b} + {a} = {w * b + a}", t(f"Keep the denominator {b}: {w * b + a}/{b}", f"हर {b} वही रखें: {w * b + a}/{b}")]


def _int_change(p, t):
    s, c = _F(p["start"]), _F(p["change"])
    sign = "+" if c >= 0 else "−"
    return [t(f"Start at {_n(s)}; {'going up adds' if c >= 0 else 'going down subtracts'} {_n(abs(c))}.",
              f"{_n(s)} से शुरू करें; {'ऊपर जाने पर जोड़ें' if c >= 0 else 'नीचे जाने पर घटाएँ'} {_n(abs(c))}।"),
            f"{_n(s)} {sign} {_n(abs(c))} = {_n(s + c)}"]


def _diameter(p, t):
    if p["want"] == "diameter":
        r = _F(p["r"])
        return [t("Diameter = 2 × radius", "व्यास = 2 × त्रिज्या"), f"2 × {_n(r)} = {_n(2 * r)}{_u(p.get('unit'))}"]
    d = _F(p["d"])
    return [t("Radius = diameter ÷ 2", "त्रिज्या = व्यास ÷ 2"), f"{_n(d)} ÷ 2 = {_n(d / 2)}{_u(p.get('unit'))}"]


def _symmetry(p, t):
    shape, what = p["shape"], p["what"]
    if what == "angle":
        return [t("Smallest angle of rotational symmetry = 360° ÷ order of rotational symmetry.",
                  "घूर्णन सममिति का सबसे छोटा कोण = 360° ÷ घूर्णन सममिति का क्रम।")]
    if shape.startswith("regular "):
        return [t("A regular polygon with n sides has n lines of symmetry and rotational symmetry of order n.",
                  "n भुजाओं वाले सम बहुभुज में n सममित रेखाएँ और n क्रम की घूर्णन सममिति होती है।")]
    return [t(f"Fold the {shape} along each possible line and count the folds where both halves match exactly.",
              f"आकृति को हर संभव रेखा पर मोड़ें और गिनें कि कहाँ दोनों आधे ठीक मिलते हैं।")] if what == "lines" else \
        [t(f"Turn the {shape} through one full turn and count how many times it looks exactly the same.",
           "आकृति को एक पूरा चक्कर घुमाएँ और गिनें कि कितनी बार वह बिल्कुल वैसी ही दिखती है।")]


def _divide_ratio(p, t):
    T, a, b = _F(p["total"]), _F(p["a"]), _F(p["b"])
    return [t(f"Total parts = {_n(a)} + {_n(b)} = {_n(a + b)}", f"कुल भाग = {_n(a)} + {_n(b)} = {_n(a + b)}"),
            t(f"One part = ₹{_n(T)} ÷ {_n(a + b)} = ₹{_n(T / (a + b))}", f"एक भाग = ₹{_n(T)} ÷ {_n(a + b)} = ₹{_n(T / (a + b))}"),
            f"{_n(a)} × ₹{_n(T / (a + b))} = ₹{_n(T * a / (a + b))}"]


def _const(p, t):
    return []


_STEPS = {
    "arith": _arith, "fraction_op": _fraction_op, "simplify_fraction": _simplify_fraction,
    "compare_fractions": _compare_fractions, "hcf": _hcf, "lcm": _lcm, "lcm_word": _lcm_word, "is_prime": _is_prime,
    "prime_factorisation": _prime_factorisation, "divisible": _divisible, "place_value_digit": _place_value_digit,
    "round": _round, "sum_first": _sum_first, "sum_odd": _sum_odd, "next_term": _next_term, "nth_term": _nth_term,
    "series_sum": _series_sum, "perimeter_rect": _per_rect, "area_rect": _area_rect, "perimeter_square": _per_sq,
    "area_square": _area_sq, "perimeter_regular": _per_regular, "square_side_from_perimeter": _sq_side_p,
    "square_side_from_area": _sq_side_a, "rect_missing_side": _rect_missing, "rect_side_from_perimeter": _rect_side_p,
    "fencing_cost": _fencing, "tiles": _tiles, "complement": _complement, "supplement": _supplement,
    "triangle_third_angle": _tri3, "clock_angle": _clock, "hand_turn": _hand_turn, "classify_angle": _classify,
    "arrange_digits": _arrange, "ndigit_extreme": _ndigit, "count_ndigit": _count_nd, "digit_sum": _digit_sum,
    "pick_extreme": _pick, "data_total": _data_total, "range": _range, "mean": _mean, "scale_count": _scale,
    "tally": _tally, "primes_between": _primes_between, "fraction_of": _fraction_of, "to_mixed": _to_mixed,
    "to_improper": _to_improper, "int_change": _int_change, "diameter": _diameter, "symmetry": _symmetry,
    "divide_in_ratio": _divide_ratio, "const": _const,
}


def _word_op(p, t):
    a, b, op = int(p["a"]), int(p["b"]), p["op"]
    why = {"+": t("More are added, so add.", "और जुड़ते हैं, इसलिए जोड़ें।"),
           "-": t("Some are taken away, so subtract.", "कुछ कम होते हैं, इसलिए घटाएँ।"),
           "*": t("Equal groups, so multiply.", "बराबर समूह हैं, इसलिए गुणा करें।"),
           "/": t("Shared equally, so divide.", "बराबर बाँटा गया है, इसलिए भाग दें।")}[op]
    sym = {"+": "+", "-": "−", "*": "×", "/": "÷"}[op]
    v = {"+": a + b, "-": a - b, "*": a * b, "/": Fraction(a, b)}[op]
    return [why, f"{a} {sym} {b} = {_n(v)}"]


_STEPS["word_op"] = _word_op
