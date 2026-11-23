"""Fractions (Class 6 ch7, Class 7 'Working with Fractions') and decimals."""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import C, D, F, ITEMS, NAMES, out, pick, template, tr


def _frac(rng, max_den=12, proper=True) -> Fraction:
    while True:
        d = rng.randint(2, max_den)
        n = rng.randint(1, d - 1 if proper else 3 * d)
        f = Fraction(n, d)
        if f.denominator > 1 and f.numerator > 0:
            return f


@template("simplify_fraction", "fractions", "c6p1ch07", "simplify_fraction", variants=3)
def simplify_fraction(rng, lang, v):
    base = _frac(rng, 15)
    k = rng.randint(2, 9)
    n, d = base.numerator * k, base.denominator * k
    q = pick(lang, v, [
        ("Reduce {n}/{d} to its lowest terms.", "{n}/{d} को सरलतम रूप में लिखिए।"),
        ("Write {n}/{d} in its simplest form.", "{n}/{d} को उसके सरलतम रूप में लिखिए।"),
        ("Simplify the fraction {n}/{d}.", "भिन्न {n}/{d} को सरल कीजिए।"),
    ], n=n, d=d)
    g = math.gcd(n, d)
    steps = [
        tr(lang, f"HCF of {n} and {d} = <calc>hcf({n},{d})</calc>{g}", f"{n} और {d} का म.स. = <calc>hcf({n},{d})</calc>{g}"),
        tr(lang, f"Divide the numerator and the denominator by {g}: {n} ÷ {g} = {C(f'{n}/{g}')}, "
                 f"{d} ÷ {g} = {C(f'{d}/{g}')}",
           f"अंश और हर को {g} से भाग दें: {n} ÷ {g} = {C(f'{n}/{g}')}, {d} ÷ {g} = {C(f'{d}/{g}')}"),
        tr(lang, f"So, {n}/{d} = {F(base)}", f"अतः {n}/{d} = {F(base)}"),
    ]
    return out(q, steps, F(base), {"num": n, "den": d})


@template("compare_fractions", "fractions", "c6p1ch07", "compare_fractions", variants=3, parseable=True)
def compare_fractions(rng, lang, v):
    a, b = _frac(rng), _frac(rng)
    while a == b or a.denominator == b.denominator:
        a, b = _frac(rng), _frac(rng)
    q = pick(lang, v, [
        ("Which is greater: {a} or {b}?", "कौन बड़ा है: {a} या {b}?"),
        ("Which fraction is larger, {a} or {b}?", "कौन-सी भिन्न बड़ी है, {a} या {b}?"),
        ("{name} ate {a} of a pizza and {name}'s brother ate {b} of the same pizza. Who ate more? Write the bigger fraction.",
         "{name} ने पिज़्ज़ा का {a} भाग और उसके भाई ने उसी पिज़्ज़ा का {b} भाग खाया। किसने अधिक खाया? बड़ी भिन्न लिखिए।"),
    ], a=F(a), b=F(b), name=rng.choice(NAMES))
    L = math.lcm(a.denominator, b.denominator)
    ka, kb = L // a.denominator, L // b.denominator
    na, nb = a.numerator * ka, b.numerator * kb
    big = a if a > b else b
    steps = [
        tr(lang, f"LCM of {a.denominator} and {b.denominator} = <calc>lcm({a.denominator},{b.denominator})</calc>{L}",
           f"{a.denominator} और {b.denominator} का ल.स. = <calc>lcm({a.denominator},{b.denominator})</calc>{L}"),
        f"{F(a)} = ({a.numerator} × {ka})/({a.denominator} × {ka}) = <calc>{a.numerator}*{ka}</calc>{na}/{L}",
        f"{F(b)} = ({b.numerator} × {kb})/({b.denominator} × {kb}) = <calc>{b.numerator}*{kb}</calc>{nb}/{L}",
        tr(lang, f"Same denominators, so compare numerators: {max(na, nb)} > {min(na, nb)}.",
           f"हर समान हैं, इसलिए अंशों की तुलना करें: {max(na, nb)} > {min(na, nb)}।"),
        tr(lang, f"So {F(big)} is greater.", f"अतः {F(big)} बड़ी है।"),
    ]
    return out(q, steps, F(big), {"a": F(a), "b": F(b), "which": "greater"})


def _addsub_steps(a: Fraction, b: Fraction, op: str, lang: str) -> list[str]:
    L = math.lcm(a.denominator, b.denominator)
    ka, kb = L // a.denominator, L // b.denominator
    na, nb = a.numerator * ka, b.numerator * kb
    res = a + b if op == "+" else a - b
    raw = na + nb if op == "+" else na - nb
    sym = "+" if op == "+" else "−"
    steps = [
        tr(lang, f"LCM of the denominators {a.denominator} and {b.denominator} = "
                 f"<calc>lcm({a.denominator},{b.denominator})</calc>{L}",
           f"हरों {a.denominator} और {b.denominator} का ल.स. = <calc>lcm({a.denominator},{b.denominator})</calc>{L}"),
        tr(lang, f"Make equivalent fractions: {F(a)} = <calc>{a.numerator}*{ka}</calc>{na}/{L} and "
                 f"{F(b)} = <calc>{b.numerator}*{kb}</calc>{nb}/{L}",
           f"तुल्य भिन्न बनाएँ: {F(a)} = <calc>{a.numerator}*{ka}</calc>{na}/{L} और "
           f"{F(b)} = <calc>{b.numerator}*{kb}</calc>{nb}/{L}"),
        tr(lang, f"{sym.replace('+', 'Add').replace('−', 'Subtract')} the numerators: {na} {sym} {nb} = "
                 f"<calc>{na}{op}{nb}</calc>{raw}, so we get {raw}/{L}",
           f"अंशों को {'जोड़ें' if op == '+' else 'घटाएँ'}: {na} {sym} {nb} = <calc>{na}{op}{nb}</calc>{raw}, "
           f"इसलिए {raw}/{L} मिलता है"),
    ]
    if Fraction(raw, L) != Fraction(raw, L).limit_denominator(L) or math.gcd(abs(raw), L) != 1:
        g = math.gcd(abs(raw), L)
        steps.append(tr(lang, f"Simplify by dividing by {g}: {raw}/{L} = {F(res)}",
                        f"{g} से भाग देकर सरल करें: {raw}/{L} = {F(res)}"))
    return steps


@template("fraction_addsub", "fractions", "c6p1ch07", "fraction_op", variants=3, parseable=True)
def fraction_addsub(rng, lang, v):
    a, b = _frac(rng), _frac(rng)
    while a.denominator == b.denominator:
        b = _frac(rng)
    op = rng.choice(["+", "-"])
    if op == "-" and a < b:
        a, b = b, a
    sym = "+" if op == "+" else "−"
    q = pick(lang, v, [
        ("Evaluate: {a} {s} {b}", "मान ज्ञात कीजिए: {a} {s} {b}"),
        ("Find {a} {s} {b}", "{a} {s} {b} ज्ञात कीजिए"),
        ("Simplify: {a} {s} {b}", "सरल कीजिए: {a} {s} {b}"),
    ], a=F(a), b=F(b), s=sym)
    res = a + b if op == "+" else a - b
    return out(q, _addsub_steps(a, b, op, lang), F(res), {"expr": f"{F(a)}{op}{F(b)}"})


@template("fraction_word", "fractions", "c6p1ch07", "fraction_op", variants=3)
def fraction_word(rng, lang, v):
    a, b = _frac(rng, 8), _frac(rng, 8)
    while a + b >= 1 or a.denominator == b.denominator:
        a, b = _frac(rng, 8), _frac(rng, 8)
    name = rng.choice(NAMES)
    q = pick(lang, v, [
        ("{name} painted {a} of a wall in the morning and {b} of it in the evening. What fraction of the wall did "
         "{name} paint in all?",
         "{name} ने सुबह दीवार का {a} भाग और शाम को {b} भाग रंगा। {name} ने कुल कितना भाग रंगा?"),
        ("A farmer in {city} used {a} of the field for wheat and {b} for mustard. What fraction of the field is used?",
         "{city} के एक किसान ने अपने खेत का {a} भाग गेहूँ के लिए और {b} भाग सरसों के लिए उपयोग किया। खेत का कितना भाग उपयोग हुआ?"),
        ("{name} read {a} of a storybook on Saturday and {b} on Sunday. What fraction of the book has been read?",
         "{name} ने शनिवार को कहानी की किताब का {a} भाग और रविवार को {b} भाग पढ़ा। किताब का कितना भाग पढ़ा गया?"),
    ], name=name, a=F(a), b=F(b), city=rng.choice(["Punjab", "Haryana", "Bihar", "Gujarat"]))
    steps = [tr(lang, f"Total = {F(a)} + {F(b)}", f"कुल = {F(a)} + {F(b)}")] + _addsub_steps(a, b, "+", lang)
    return out(q, steps, F(a + b), {"expr": f"{F(a)}+{F(b)}"})


@template("fraction_muldiv", "fractions", "c7p1ch08", "fraction_op", variants=3, parseable=True)
def fraction_muldiv(rng, lang, v):
    a, b = _frac(rng, 10, proper=rng.random() < 0.7), _frac(rng, 10)
    mul = rng.random() < 0.5
    sym = "×" if mul else "÷"
    q = pick(lang, v, [
        ("Evaluate: {a} {s} {b}", "मान ज्ञात कीजिए: {a} {s} {b}"),
        ("Find the value of {a} {s} {b}", "{a} {s} {b} का मान ज्ञात कीजिए"),
        ("Simplify: {a} {s} {b}", "सरल कीजिए: {a} {s} {b}"),
    ], a=F(a), b=F(b), s=sym)
    steps = []
    if mul:
        r = a * b
        steps.append(tr(lang, "Multiply numerators together and denominators together.",
                        "अंशों को आपस में और हरों को आपस में गुणा करें।"))
        num, den = a.numerator * b.numerator, a.denominator * b.denominator
    else:
        r = a / b
        steps.append(tr(lang, f"Dividing by {F(b)} is the same as multiplying by its reciprocal {b.denominator}/{b.numerator}.",
                        f"{F(b)} से भाग देना उसके व्युत्क्रम {b.denominator}/{b.numerator} से गुणा करने के समान है।"))
        num, den = a.numerator * b.denominator, a.denominator * b.numerator
        b = Fraction(b.denominator, b.numerator)
    steps.append(f"({a.numerator} × {b.numerator})/({a.denominator} × {b.denominator}) = "
                 f"<calc>{a.numerator}*{b.numerator}</calc>{num}/<calc>{a.denominator}*{b.denominator}</calc>{den}")
    if math.gcd(num, den) != 1:
        steps.append(tr(lang, f"Simplify: {num}/{den} = {F(r)}", f"सरल करें: {num}/{den} = {F(r)}"))
    expr = f"{F(a)}*{F(b)}" if mul else f"({F(a)})*({F(b)})"
    return out(q, steps, F(r), {"expr": expr})


@template("fraction_of_quantity", "fractions", "c7p1ch08", "arith", variants=3)
def fraction_of_quantity(rng, lang, v):
    f = _frac(rng, 10)
    total = f.denominator * rng.randint(2, 30)
    item_en, item_hi = rng.choice(ITEMS)
    name = rng.choice(NAMES)
    q = pick(lang, v, [
        ("{name} has {t} {ien}. {name} gives {f} of them to friends. How many {ien} are given away?",
         "{name} के पास {t} {ihi} हैं। वह उनमें से {f} भाग अपने दोस्तों को देती है। वह कितने {ihi} देती है?"),
        ("A box has {t} {ien}. {f} of them are sold. How many {ien} are sold?",
         "एक डिब्बे में {t} {ihi} हैं। उनमें से {f} भाग बिक गए। कितने {ihi} बिके?"),
        ("Find {f} of {t} {ien}.", "{t} {ihi} का {f} भाग ज्ञात कीजिए।"),
    ], name=name, t=total, f=F(f), ien=item_en, ihi=item_hi)
    each = total // f.denominator
    ans = each * f.numerator
    steps = [
        tr(lang, f"{F(f)} of {total} = {total} × {F(f)}", f"{total} का {F(f)} = {total} × {F(f)}"),
        tr(lang, f"First divide by {f.denominator}: {total} ÷ {f.denominator} = {C(f'{total}/{f.denominator}')}",
           f"पहले {f.denominator} से भाग दें: {total} ÷ {f.denominator} = {C(f'{total}/{f.denominator}')}"),
        tr(lang, f"Then multiply by {f.numerator}: {each} × {f.numerator} = {C(f'{each}*{f.numerator}')}",
           f"फिर {f.numerator} से गुणा करें: {each} × {f.numerator} = {C(f'{each}*{f.numerator}')}"),
    ]
    return out(q, steps, str(ans), {"expr": f"{total}*{F(f)}"})


@template("mixed_numbers", "fractions", "c7p1ch08", "fraction_op", variants=3)
def mixed_numbers(rng, lang, v):
    w1, w2 = rng.randint(1, 6), rng.randint(1, 6)
    a, b = w1 + _frac(rng, 9), w2 + _frac(rng, 9)
    while a.denominator == b.denominator:
        b = w2 + _frac(rng, 9)

    def mixed(x: Fraction) -> str:
        w = x.numerator // x.denominator
        return f"{w} {x.numerator - w * x.denominator}/{x.denominator}"
    q = pick(lang, v, [
        ("Add: {a} + {b}", "जोड़िए: {a} + {b}"),
        ("Find the sum of {a} and {b}.", "{a} और {b} का योग ज्ञात कीजिए।"),
        ("{name} walked {a} km on Monday and {b} km on Tuesday. How far did {name} walk in all?",
         "{name} सोमवार को {a} किमी और मंगलवार को {b} किमी चला। {name} कुल कितना चला?"),
    ], a=mixed(a), b=mixed(b), name=rng.choice(NAMES))
    steps = [tr(lang, f"Convert to improper fractions: {mixed(a)} = {F(a)}, {mixed(b)} = {F(b)}",
                f"विषम भिन्नों में बदलें: {mixed(a)} = {F(a)}, {mixed(b)} = {F(b)}")]
    steps += _addsub_steps(a, b, "+", lang)
    s = a + b
    steps.append(tr(lang, f"As a mixed number: {F(s)} = {mixed(s) if s.denominator > 1 else F(s)}",
                    f"मिश्रित संख्या के रूप में: {F(s)} = {mixed(s) if s.denominator > 1 else F(s)}"))
    ans = mixed(s) if s.denominator > 1 else F(s)
    if v == 2:
        ans += tr(lang, " km", " किमी")
    return out(q, steps, ans, {"expr": f"{F(a)}+{F(b)}"}, qtype="fraction_op" if v != 2 else "arith")


# ---------------------------------------------------------------- decimals
def _dec(rng, places=2, lo=1, hi=999) -> Fraction:
    return Fraction(rng.randint(lo, hi), 10**places)


@template("decimal_addsub", "decimals", "c7p1ch03", "arith", variants=3, parseable=True)
def decimal_addsub(rng, lang, v):
    a, b = _dec(rng, rng.randint(1, 2), 11, 9999), _dec(rng, rng.randint(1, 3), 11, 9999)
    op = rng.choice(["+", "-"])
    if op == "-" and a < b:
        a, b = b, a
    q = pick(lang, v, [
        ("Evaluate: {a} {s} {b}", "मान ज्ञात कीजिए: {a} {s} {b}"),
        ("Find {a} {s} {b}", "{a} {s} {b} ज्ञात कीजिए"),
        ("Calculate {a} {s} {b}", "{a} {s} {b} की गणना कीजिए"),
    ], a=D(a), b=D(b), s="+" if op == "+" else "−")
    p = max(len(D(a).split(".")[-1]) if "." in D(a) else 0, len(D(b).split(".")[-1]) if "." in D(b) else 0)
    steps = [
        tr(lang, f"Line up the decimal points. Write both with {p} decimal places.",
           f"दशमलव बिंदुओं को एक सीध में रखें। दोनों को {p} दशमलव स्थानों तक लिखें।"),
        f"{D(a)} {'+' if op == '+' else '−'} {D(b)} = {C(f'{D(a)}{op}{D(b)}')}",
    ]
    res = a + b if op == "+" else a - b
    return out(q, steps, D(res), {"expr": f"{D(a)}{op}{D(b)}"})


@template("decimal_mul", "decimals", "c7p2ch04", "arith", variants=3, parseable=True)
def decimal_mul(rng, lang, v):
    a, b = _dec(rng, rng.randint(1, 2), 2, 999), _dec(rng, 1, 2, 99)
    q = pick(lang, v, [
        ("Evaluate: {a} × {b}", "मान ज्ञात कीजिए: {a} × {b}"),
        ("Find the product {a} × {b}", "गुणनफल {a} × {b} ज्ञात कीजिए"),
        ("Multiply: {a} × {b}", "गुणा कीजिए: {a} × {b}"),
    ], a=D(a), b=D(b))
    pa = len(D(a).split(".")[1]) if "." in D(a) else 0
    pb = len(D(b).split(".")[1]) if "." in D(b) else 0
    ia, ib = int(D(a).replace(".", "")), int(D(b).replace(".", ""))
    steps = [
        tr(lang, f"Multiply without decimal points: {ia} × {ib} = {C(f'{ia}*{ib}')}",
           f"दशमलव के बिना गुणा करें: {ia} × {ib} = {C(f'{ia}*{ib}')}"),
        tr(lang, f"Total decimal places = {pa} + {pb} = {pa + pb}, so put the point {pa + pb} places from the right.",
           f"कुल दशमलव स्थान = {pa} + {pb} = {pa + pb}, इसलिए दाईं ओर से {pa + pb} स्थान पर बिंदु लगाएँ।"),
        f"{D(a)} × {D(b)} = {C(f'{D(a)}*{D(b)}')}",
    ]
    return out(q, steps, D(a * b), {"expr": f"{D(a)}*{D(b)}"})


@template("to_decimal", "decimals", "c7p1ch03", "to_decimal", variants=3, parseable=True)
def to_decimal(rng, lang, v):
    d = rng.choice([2, 4, 5, 8, 10, 16, 20, 25, 40, 50])
    n = rng.randint(1, 3 * d)
    while math.gcd(n, d) != 1:
        n = rng.randint(1, 3 * d)
    q = pick(lang, v, [
        ("Convert {n}/{d} to a decimal.", "{n}/{d} को दशमलव में बदलिए।"),
        ("Write the decimal form of {n}/{d}.", "{n}/{d} का दशमलव रूप लिखिए।"),
        ("Express {n}/{d} into decimal form.", "{n}/{d} को दशमलव रूप में व्यक्त कीजिए।"),
    ], n=n, d=d)
    k = 1
    while (d * k) not in (10, 100, 1000, 10000):
        k += 1
    steps = [
        tr(lang, f"Make the denominator a power of 10: multiply top and bottom by {k}.",
           f"हर को 10 की घात बनाएँ: ऊपर और नीचे दोनों को {k} से गुणा करें।"),
        f"{n}/{d} = ({n} × {k})/({d} × {k}) = <calc>{n}*{k}</calc>{n * k}/<calc>{d}*{k}</calc>{d * k}",
        tr(lang, f"{n * k}/{d * k} = {C(f'{n * k}/{d * k}.0')}", f"{n * k}/{d * k} = {C(f'{n * k}/{d * k}.0')}"),
    ]
    return out(q, steps, D(Fraction(n, d)), {"frac": f"{n}/{d}"})
