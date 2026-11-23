"""Place value, large numbers, rounding, patterns/sequences."""
from __future__ import annotations

from ganitguru.verifier.fmt import indian_commas, international_commas

from ..base import C, out, pick, template, tr

PLACE_EN = ["ones", "tens", "hundreds", "thousands", "ten thousands", "lakhs", "ten lakhs", "crores"]
PLACE_HI = ["इकाई", "दहाई", "सैकड़ा", "हज़ार", "दस हज़ार", "लाख", "दस लाख", "करोड़"]


@template("place_value", "place_value", "c6p1ch03", "place_value", variants=3)
def place_value(rng, lang, v):
    while True:
        n = rng.randint(10**4, 10**8 - 1)
        s = str(n)
        pos = rng.randrange(len(s))
        d = int(s[len(s) - 1 - pos])
        if d != 0 and s.count(str(d)) == 1:
            break
    q = pick(lang, v, [
        ("What is the place value of the digit {d} in {n}?", "{n} में अंक {d} का स्थानीय मान क्या है?"),
        ("Find the place value of {d} in the number {n}.", "संख्या {n} में {d} का स्थानीय मान ज्ञात कीजिए।"),
        ("In {n}, what is the value of the digit {d}?", "{n} में अंक {d} का मान कितना है?"),
    ], d=d, n=n)
    place = tr(lang, PLACE_EN[pos], PLACE_HI[pos])
    steps = [
        tr(lang, f"Write the places from the right: the digit {d} is in the {place} place.",
           f"दाईं ओर से स्थान लिखें: अंक {d} {place} के स्थान पर है।"),
        tr(lang, f"Place value = {d} × {10**pos} = {C(f'{d}*{10**pos}')}",
           f"स्थानीय मान = {d} × {10**pos} = {C(f'{d}*{10**pos}')}"),
    ]
    return out(q, steps, str(d * 10**pos), {"n": n, "pos": pos})


@template("indian_commas", "large_numbers", "c7p1ch01", "indian_commas", variants=3, parseable=True)
def indian(rng, lang, v):
    n = rng.randint(10**5, 10**10)
    q = pick(lang, v, [
        ("Write {n} with commas using the Indian system of numeration.",
         "भारतीय संख्यांकन पद्धति में अल्पविराम लगाकर {n} लिखिए।"),
        ("Place commas in {n} according to the Indian system.", "{n} में भारतीय पद्धति के अनुसार अल्पविराम लगाइए।"),
        ("Rewrite the number {n} with commas as per the Indian place value system.",
         "संख्या {n} को भारतीय स्थानीय मान पद्धति के अनुसार अल्पविराम लगाकर दोबारा लिखिए।"),
    ], n=n)
    ans = indian_commas(n)
    steps = [
        tr(lang, "Starting from the right, put a comma after the first 3 digits (ones, tens, hundreds).",
           "दाईं ओर से पहले 3 अंकों (इकाई, दहाई, सैकड़ा) के बाद अल्पविराम लगाएँ।"),
        tr(lang, "After that, put a comma after every 2 digits (thousands, lakhs, crores).",
           "इसके बाद हर 2 अंकों (हज़ार, लाख, करोड़) के बाद अल्पविराम लगाएँ।"),
        tr(lang, f"So, {n} is written as {ans}.", f"अतः {n} को {ans} लिखा जाता है।"),
    ]
    return out(q, steps, ans, {"n": n})


@template("intl_commas", "large_numbers", "c7p1ch01", "international_commas", variants=3)
def intl(rng, lang, v):
    n = rng.randint(10**5, 10**10)
    q = pick(lang, v, [
        ("Write {n} with commas using the International system.", "अंतर्राष्ट्रीय पद्धति में अल्पविराम लगाकर {n} लिखिए।"),
        ("Place commas in {n} as per the International place value system.",
         "{n} में अंतर्राष्ट्रीय स्थानीय मान पद्धति के अनुसार अल्पविराम लगाइए।"),
        ("How is {n} written with commas in the International system?",
         "अंतर्राष्ट्रीय पद्धति में {n} अल्पविराम के साथ कैसे लिखा जाता है?"),
    ], n=n)
    ans = international_commas(n)
    steps = [
        tr(lang, "Starting from the right, put a comma after every 3 digits (thousands, millions, billions).",
           "दाईं ओर से हर 3 अंकों (हज़ार, मिलियन, बिलियन) के बाद अल्पविराम लगाएँ।"),
        tr(lang, f"So, {n} is written as {ans}.", f"अतः {n} को {ans} लिखा जाता है।"),
    ]
    return out(q, steps, ans, {"n": n})


@template("rounding", "large_numbers", "c7p1ch01", "round", variants=3)
def rounding(rng, lang, v):
    to = rng.choice([10, 100, 1000, 10000, 100000])
    n = rng.randint(to, to * 1000)
    if n % to == to // 2:
        n += 1
    q = pick(lang, v, [
        ("Round off {n} to the nearest {to}.", "{n} को निकटतम {to} तक पूर्णांकित कीजिए।"),
        ("Estimate {n} by rounding it to the nearest {to}.", "{n} को निकटतम {to} तक पूर्णांकित करके अनुमान लगाइए।"),
        ("What is {n} when rounded to the nearest {to}?", "निकटतम {to} तक पूर्णांकित करने पर {n} क्या होगा?"),
    ], n=n, to=to)
    low = (n // to) * to
    high = low + to
    rem = n - low
    ans = high if rem >= to // 2 else low
    steps = [
        tr(lang, f"{n} lies between {low} and {high}.", f"{n}, {low} और {high} के बीच है।"),
        tr(lang, f"Remainder part = {n} − {low} = {C(f'{n}-{low}')}, half of {to} is {to // 2}.",
           f"शेष भाग = {n} − {low} = {C(f'{n}-{low}')}, {to} का आधा {to // 2} है।"),
        tr(lang, f"Since {rem} is {'at least' if rem >= to // 2 else 'less than'} {to // 2}, we round to {ans}.",
           f"क्योंकि {rem}, {to // 2} से {'छोटा नहीं' if rem >= to // 2 else 'छोटा'} है, हम {ans} तक पूर्णांकित करते हैं।"),
    ]
    return out(q, steps, str(ans), {"n": n, "to": to})


def _sequence(rng):
    kind = rng.choice(["ap", "squares", "cubes", "triangular", "gp", "odd", "ap_neg"])
    if kind == "ap":
        a, d = rng.randint(1, 50), rng.randint(2, 15)
        seq = [a + i * d for i in range(5)]
        rule = ("each term is {d} more than the previous one", "हर पद पिछले पद से {d} अधिक है", {"d": d})
    elif kind == "ap_neg":
        a, d = rng.randint(60, 200), rng.randint(2, 12)
        seq = [a - i * d for i in range(5)]
        rule = ("each term is {d} less than the previous one", "हर पद पिछले पद से {d} कम है", {"d": d})
    elif kind == "squares":
        s = rng.randint(1, 8)
        seq = [i * i for i in range(s, s + 5)]
        rule = ("these are square numbers", "ये वर्ग संख्याएँ हैं", {})
    elif kind == "cubes":
        s = rng.randint(1, 5)
        seq = [i**3 for i in range(s, s + 5)]
        rule = ("these are cube numbers", "ये घन संख्याएँ हैं", {})
    elif kind == "triangular":
        s = rng.randint(1, 6)
        seq = [i * (i + 1) // 2 for i in range(s, s + 5)]
        rule = ("these are triangular numbers; the differences increase by 1",
                "ये त्रिभुजाकार संख्याएँ हैं; अंतर 1-1 बढ़ता है", {})
    elif kind == "gp":
        a, r = rng.randint(1, 5), rng.choice([2, 3])
        seq = [a * r**i for i in range(5)]
        rule = ("each term is {r} times the previous one", "हर पद पिछले पद का {r} गुना है", {"r": r})
    else:
        s = rng.randint(0, 10)
        seq = [2 * (s + i) + 1 for i in range(5)]
        rule = ("these are odd numbers increasing by 2", "ये 2-2 बढ़ती विषम संख्याएँ हैं", {})
    return kind, seq, rule


@template("next_term", "sequences", "c6p1ch01", "next_term", variants=3, parseable=True)
def next_term(rng, lang, v):
    kind, seq, (ren, rhi, kw) = _sequence(rng)
    s = ", ".join(map(str, seq))
    q = pick(lang, v, [
        ("What is the next term in the pattern: {s}, ...?", "पैटर्न का अगला पद क्या है: {s}, ...?"),
        ("Find the next number in the sequence: {s}", "अनुक्रम की अगली संख्या ज्ञात कीजिए: {s}"),
        ("Look at the pattern {s}. What is the next term?", "पैटर्न {s} को देखिए। अगला पद क्या है?"),
    ], s=s)
    diffs = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
    last = seq[-1]
    if kind in ("ap", "ap_neg", "odd"):
        d = diffs[0]
        calc_step = C(f"{last}+{d}") if d > 0 else C(f"{last}-{-d}")
        nxt_txt = f"{last} {'+' if d > 0 else '−'} {abs(d)} = {calc_step}"
    elif kind == "gp":
        r = kw["r"]
        nxt_txt = f"{last} × {r} = {C(f'{last}*{r}')}"
    elif kind in ("squares", "cubes"):
        root = round(last ** (1 / (2 if kind == "squares" else 3)))
        p = 2 if kind == "squares" else 3
        nxt_txt = f"{root + 1}{'²' if p == 2 else '³'} = {C(f'{root + 1}**{p}')}"
    else:
        nxt_txt = f"{last} + {diffs[-1] + 1} = {C(f'{last}+{diffs[-1] + 1}')}"
    steps = [
        tr(lang, f"Differences between terms: {', '.join(map(str, diffs))}.",
           f"पदों के बीच अंतर: {', '.join(map(str, diffs))}।"),
        tr(lang, f"Rule: {ren.format(**kw)}.", f"नियम: {rhi.format(**kw)}।"),
        tr(lang, f"Next term = {nxt_txt}", f"अगला पद = {nxt_txt}"),
    ]
    nxt = int(steps[-1].rsplit("</calc>", 1)[1])
    return out(q, steps, str(nxt), {"seq": seq})


@template("sum_odd", "sequences", "c6p1ch01", "sum_odd", variants=3)
def sum_odd(rng, lang, v):
    n = rng.randint(3, 150)
    odds = [2 * i + 1 for i in range(n)]
    q = pick(lang, v, [
        ("Find the sum of the first {n} odd numbers.", "पहली {n} विषम संख्याओं का योग ज्ञात कीजिए।"),
        ("What is 1 + 3 + 5 + ... up to the first {n} odd numbers?", "पहली {n} विषम संख्याओं तक 1 + 3 + 5 + ... कितना है?"),
        ("{name} adds the first {n} odd numbers. What total does {name} get?",
         "{name} पहली {n} विषम संख्याओं को जोड़ती है। उसे कुल कितना मिलता है?"),
    ], n=n, name=rng.choice(["Meera", "Diya", "Priya", "Kavya"]))
    steps = [
        tr(lang, f"The first {n} odd numbers are 1, 3, 5, ..., {odds[-1]}.",
           f"पहली {n} विषम संख्याएँ 1, 3, 5, ..., {odds[-1]} हैं।"),
        tr(lang, "Pattern: the sum of the first n odd numbers is n × n (a square number).",
           "पैटर्न: पहली n विषम संख्याओं का योग n × n (एक वर्ग संख्या) होता है।"),
        tr(lang, f"Sum = {n} × {n} = {C(f'{n}*{n}')}", f"योग = {n} × {n} = {C(f'{n}*{n}')}"),
    ]
    return out(q, steps, str(n * n), {"n": n})


_COLS_EN = ["ones", "tens", "hundreds", "thousands", "ten thousands", "lakhs"]
_COLS_HI = ["इकाई", "दहाई", "सैकड़ा", "हज़ार", "दस हज़ार", "लाख"]


def column_add_steps(a: int, b: int, lang: str, drop_carry: bool = False) -> tuple[list[str], int, int | None]:
    """Column addition steps. With drop_carry=True the carries are forgotten (a typical student slip).
    Returns (steps, result, index of first step where a carry was dropped or None)."""
    da, db = str(a)[::-1], str(b)[::-1]
    carry, digits, steps, first_bad = 0, [], [], None
    for i in range(max(len(da), len(db))):
        x = int(da[i]) if i < len(da) else 0
        y = int(db[i]) if i < len(db) else 0
        c_in = 0 if drop_carry else carry
        tot = x + y + c_in
        expr = f"{x}+{y}+{c_in}" if c_in else f"{x}+{y}"
        place = tr(lang, _COLS_EN[i], _COLS_HI[i])
        if drop_carry and carry and first_bad is None:
            first_bad = len(steps)
        digits.append(tot % 10)
        new_carry = tot // 10
        if drop_carry:
            carry = new_carry  # remembered by us, never added by the student
        else:
            carry = new_carry
        if new_carry and not drop_carry:
            steps.append(tr(lang, f"{place.capitalize()}: {C(expr)}, write {tot % 10}, carry {new_carry}",
                            f"{place}: {C(expr)}, {tot % 10} लिखें, हासिल {new_carry}"))
        elif drop_carry:
            steps.append(tr(lang, f"{place.capitalize()}: {x} + {y} = {tot}, write {tot % 10}",
                            f"{place}: {x} + {y} = {tot}, {tot % 10} लिखें"))
        else:
            steps.append(tr(lang, f"{place.capitalize()}: {C(expr)}, write {tot % 10}",
                            f"{place}: {C(expr)}, {tot % 10} लिखें"))
    if carry and not drop_carry:
        digits.append(carry)
        steps.append(tr(lang, f"Write the final carry {carry} in front.", f"अंतिम हासिल {carry} आगे लिखें।"))
    result = int("".join(map(str, reversed(digits))))
    return steps, result, first_bad


@template("column_add", "number_play", "c6p1ch03", "arith", variants=3, parseable=True)
def column_add(rng, lang, v):
    while True:
        a, b = rng.randint(100, 99999), rng.randint(100, 9999)
        if column_add_steps(a, b, "en", drop_carry=True)[2] is not None:
            break  # ensure at least one carry, so the carry slip is possible
    q = pick(lang, v, [
        ("Add: {a} + {b}", "जोड़िए: {a} + {b}"),
        ("Find the sum: {a} + {b}", "योग ज्ञात कीजिए: {a} + {b}"),
        ("Evaluate: {a} + {b}", "मान ज्ञात कीजिए: {a} + {b}"),
    ], a=a, b=b)
    steps, res, _ = column_add_steps(a, b, lang)
    steps.insert(0, tr(lang, "Write the numbers one below the other, lining up the ones digits.",
                       "संख्याओं को एक के नीचे एक लिखें, इकाई के अंक एक सीध में रखें।"))
    return out(q, steps, str(res), {"expr": f"{a}+{b}"})
