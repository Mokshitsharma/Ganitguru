"""Integers (The Other Side of Zero; Operations with Integers) and arithmetic expressions."""
from __future__ import annotations

from ..base import C, CITIES, out, pick, template, tr


def _p(n: int) -> str:
    """Bracket negatives: (-5)."""
    return f"({n})" if n < 0 else str(n)


@template("int_addsub", "integers", "c6p1ch10", "arith", variants=3, parseable=True)
def int_addsub(rng, lang, v):
    a, b = rng.randint(-60, 60), rng.randint(-60, 60)
    while b == 0:
        b = rng.randint(-60, 60)
    op = rng.choice(["+", "-"])
    expr = f"{_p(a)} {op} {_p(b)}"
    q = pick(lang, v, [
        ("Evaluate: {e}", "मान ज्ञात कीजिए: {e}"),
        ("Find the value of {e}", "{e} का मान ज्ञात कीजिए"),
        ("Simplify: {e}", "सरल कीजिए: {e}"),
    ], e=expr)
    steps = []
    if op == "-":
        steps.append(tr(lang, f"Subtracting {_p(b)} is the same as adding its opposite {_p(-b)}.",
                        f"{_p(b)} घटाना उसके विपरीत {_p(-b)} को जोड़ने के बराबर है।"))
        steps.append(f"{_p(a)} − {_p(b)} = {_p(a)} + {_p(-b)}")
        b2 = -b
    else:
        b2 = b
    if (a < 0) == (b2 < 0):
        steps.append(tr(lang, "Both numbers have the same sign: add their sizes and keep the sign.",
                        "दोनों संख्याओं का चिह्न समान है: उनके मान जोड़ें और चिह्न वही रखें।"))
    else:
        steps.append(tr(lang, "The signs are different: subtract the smaller size from the bigger and take the sign "
                        "of the number with the bigger size.",
                        "चिह्न अलग हैं: बड़े मान में से छोटा मान घटाएँ और बड़े मान वाली संख्या का चिह्न लें।"))
    steps.append(f"{_p(a)} + {_p(b2)} = {C(f'{_p(a)}+{_p(b2)}')}")
    return out(q, steps, str(a + b2), {"expr": f"{_p(a)}{op}{_p(b)}"})


@template("int_muldiv", "integers", "c7p2ch02", "arith", variants=3, parseable=True)
def int_muldiv(rng, lang, v):
    a, b = rng.randint(-25, 25), rng.randint(-15, 15)
    while a == 0 or b == 0:
        a, b = rng.randint(-25, 25), rng.randint(-15, 15)
    if rng.random() < 0.5:
        sym, expr, ans = "×", f"{_p(a)}*{_p(b)}", a * b
        shown = f"{_p(a)} × {_p(b)}"
    else:
        prod = a * b
        sym, expr, ans = "÷", f"{_p(prod)}/{_p(b)}", a
        shown = f"{_p(prod)} ÷ {_p(b)}"
    q = pick(lang, v, [
        ("Evaluate: {e}", "मान ज्ञात कीजिए: {e}"),
        ("Find the value of {e}", "{e} का मान ज्ञात कीजिए"),
        ("Compute {e}", "{e} की गणना कीजिए"),
    ], e=shown)
    neg = (ans < 0)
    steps = [
        tr(lang, f"Rule for {sym}: same signs give a positive answer; different signs give a negative answer.",
           f"{sym} का नियम: समान चिह्न से धनात्मक उत्तर; अलग चिह्न से ऋणात्मक उत्तर मिलता है।"),
        tr(lang, f"So the answer is {'negative' if neg else 'positive'}.", f"अतः उत्तर {'ऋणात्मक' if neg else 'धनात्मक'} है।"),
        f"{shown} = {C(expr)}",
    ]
    return out(q, steps, str(ans), {"expr": expr})


@template("int_temperature", "integers", "c6p1ch10", "arith", variants=3)
def int_temperature(rng, lang, v):
    t1 = rng.randint(-15, 20)
    ch = rng.randint(3, 25)
    up = rng.random() < 0.5
    city = rng.choice(["Leh", "Shimla", "Srinagar", "Manali", "Gulmarg"])
    t2 = t1 + ch if up else t1 - ch
    q = pick(lang, v, [
        ("The temperature in {c} was {t1}°C in the morning. By afternoon it {dir} by {ch}°C. What was the temperature "
         "in the afternoon?",
         "{c} में सुबह तापमान {t1}°C था। दोपहर तक यह {ch}°C {dirh}। दोपहर में तापमान कितना था?"),
        ("At midnight the temperature in {c} was {t1}°C. It {dir} by {ch}°C by sunrise. Find the temperature at sunrise.",
         "आधी रात को {c} का तापमान {t1}°C था। सूर्योदय तक यह {ch}°C {dirh}। सूर्योदय पर तापमान ज्ञात कीजिए।"),
        ("A thermometer in {c} shows {t1}°C. If the temperature {dir} by {ch}°C, what will it show?",
         "{c} में एक थर्मामीटर {t1}°C दिखाता है। यदि तापमान {ch}°C {dirh}, तो यह क्या दिखाएगा?"),
    ], c=city, t1=t1, ch=ch, dir="rose" if up else "fell",
        dirh="बढ़ गया" if up else "गिर गया")
    expr = f"{_p(t1)}+{ch}" if up else f"{_p(t1)}-{ch}"
    steps = [
        tr(lang, f"A {'rise' if up else 'fall'} means we {'add' if up else 'subtract'} {ch}.",
           f"{'बढ़ने' if up else 'गिरने'} का अर्थ है {ch} {'जोड़ना' if up else 'घटाना'}।"),
        tr(lang, f"New temperature = {_p(t1)} {'+' if up else '−'} {ch} = {C(expr)}°C",
           f"नया तापमान = {_p(t1)} {'+' if up else '−'} {ch} = {C(expr)}°C"),
    ]
    return out(q, steps, f"{t2}°C", {"expr": expr})


@template("int_bank", "integers", "c7p2ch02", "arith", variants=3)
def int_bank(rng, lang, v):
    """Lift floors / bank balance contexts with several signed moves."""
    moves = [rng.choice([-1, 1]) * rng.randint(1, 9) for _ in range(rng.randint(3, 4))]
    start = rng.randint(-3, 10)
    pos = ", ".join((tr(lang, "up ", "ऊपर ") if m > 0 else tr(lang, "down ", "नीचे ")) + str(abs(m)) for m in moves)
    q = pick(lang, v, [
        ("A lift starts at floor {s} (ground floor is 0, basements are negative). It moves {m} floors. "
         "On which floor does it stop?",
         "एक लिफ़्ट मंज़िल {s} से चलती है (भूतल 0 है, तहखाने ऋणात्मक हैं)। यह क्रमशः {m} मंज़िल चलती है। यह किस मंज़िल पर रुकती है?"),
        ("{city} metro station lift: start at level {s}, then {m}. What is the final level?",
         "{city} मेट्रो स्टेशन की लिफ़्ट: स्तर {s} से शुरू, फिर {m}। अंतिम स्तर क्या है?"),
        ("A token on a number line starts at {s} and moves {m} (up means right, down means left). Where does it end?",
         "संख्या रेखा पर एक गोटी {s} से शुरू होकर {m} चलती है (ऊपर = दाएँ, नीचे = बाएँ)। यह कहाँ रुकती है?"),
    ], s=start, m=pos, city=rng.choice(CITIES))
    expr = _p(start) + "".join(f"+{_p(m)}" for m in moves)
    shown = " + ".join([_p(start)] + [_p(m) for m in moves])
    steps = [
        tr(lang, "Up is positive, down is negative. Add all the moves to the start.",
           "ऊपर धनात्मक, नीचे ऋणात्मक है। सभी चालों को आरंभ में जोड़ें।"),
        f"{shown} = {C(expr)}",
    ]
    return out(q, steps, str(start + sum(moves)), {"expr": expr})


def _bodmas(rng):
    a, b, c, d = (rng.randint(2, 20) for _ in range(4))
    forms = [
        (f"{a} + {b} × {c}", f"{a}+{b}*{c}", [f"{b} × {c} = <calc>{b}*{c}</calc>"], lambda: a + b * c),
        (f"({a} + {b}) × {c}", f"({a}+{b})*{c}", [f"{a} + {b} = <calc>{a}+{b}</calc>"], None),
        (f"{a * c} ÷ {c} + {b} × {d}", f"{a * c}/{c}+{b}*{d}",
         [f"{a * c} ÷ {c} = <calc>{a * c}/{c}</calc>", f"{b} × {d} = <calc>{b}*{d}</calc>"], None),
        (f"{a} × ({b} + {c}) − {d}", f"{a}*({b}+{c})-{d}", [f"{b} + {c} = <calc>{b}+{c}</calc>"], None),
        (f"{a * 10} − {b} × {c} + {d}", f"{a * 10}-{b}*{c}+{d}", [f"{b} × {c} = <calc>{b}*{c}</calc>"], None),
    ]
    return rng.choice(forms)


@template("arith_expr", "arithmetic_expressions", "c7p1ch02", "arith", variants=3, parseable=True)
def arith_expr(rng, lang, v):
    shown, expr, partials, _ = _bodmas(rng)
    q = pick(lang, v, [
        ("Evaluate: {e}", "मान ज्ञात कीजिए: {e}"),
        ("Find the value of {e}", "{e} का मान ज्ञात कीजिए"),
        ("Simplify: {e}", "सरल कीजिए: {e}"),
    ], e=shown)
    from ganitguru.verifier.safe_eval import calc
    steps = [tr(lang, "Order: brackets first, then × and ÷ (left to right), then + and − (left to right).",
                "क्रम: पहले कोष्ठक, फिर × और ÷ (बाएँ से दाएँ), फिर + और − (बाएँ से दाएँ)।")]
    for pexp in partials:
        inner = pexp.split("<calc>")[1].split("</calc>")[0]
        steps.append(pexp + calc(inner))
    steps.append(tr(lang, f"{shown} = {C(expr)}", f"{shown} = {C(expr)}"))
    return out(q, steps, calc(expr), {"expr": expr})
