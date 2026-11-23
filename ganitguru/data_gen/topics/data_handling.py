"""Data handling: mean / median / mode / range from lists and frequency tables (cricket, marks, rainfall)."""
from __future__ import annotations

from fractions import Fraction

from ..base import C, D, NAMES, out, pick, template, tr


def _nice_data(rng, n: int, lo: int, hi: int) -> list[int]:
    """Data whose mean is a terminating decimal (n has only factors 2, 5 or data adjusted)."""
    while True:
        d = [rng.randint(lo, hi) for _ in range(n)]
        m = Fraction(sum(d), n)
        if (m * 100).denominator == 1:
            return d


@template("mean_list", "data_handling", "c6p1ch04", "mean", variants=3, parseable=True)
def mean_list(rng, lang, v):
    n = rng.choice([4, 5, 5, 6, 8, 10])
    data = _nice_data(rng, n, 5, 99)
    s = ", ".join(map(str, data))
    q = pick(lang, v, [
        ("Find the mean of {s}.", "{s} का माध्य ज्ञात कीजिए।"),
        ("Find the average of {s}.", "{s} का औसत ज्ञात कीजिए।"),
        ("The marks of {n} students are {s}. Find the mean of {s}.", "{n} छात्रों के अंक {s} हैं। माध्य ज्ञात कीजिए।"),
    ], s=s, n=n)
    total = sum(data)
    steps = [
        tr(lang, f"Sum = {' + '.join(map(str, data))} = {C('+'.join(map(str, data)))}",
           f"योग = {' + '.join(map(str, data))} = {C('+'.join(map(str, data)))}"),
        tr(lang, f"Number of values = {n}", f"मानों की संख्या = {n}"),
        tr(lang, f"Mean = {total} ÷ {n} = {C(f'{total}/{n}.0')}", f"माध्य = {total} ÷ {n} = {C(f'{total}/{n}.0')}"),
    ]
    return out(q, steps, D(Fraction(total, n)), {"data": data})


@template("cricket_average", "data_handling", "c6p1ch04", "mean", variants=3)
def cricket_average(rng, lang, v):
    n = rng.choice([4, 5, 6, 8])
    runs = _nice_data(rng, n, 0, 120)
    name = rng.choice(NAMES)
    s = ", ".join(map(str, runs))
    q = pick(lang, v, [
        ("In {n} matches, {name} scored {s} runs. What is the average score per match?",
         "{n} मैचों में {name} ने {s} रन बनाए। प्रति मैच औसत स्कोर क्या है?"),
        ("{name}'s scores in the school cricket league were {s}. Find the mean score.",
         "स्कूल क्रिकेट लीग में {name} के स्कोर {s} थे। माध्य स्कोर ज्ञात कीजिए।"),
        ("The runs made by a batter in {n} innings are {s}. Find the batting average.",
         "एक बल्लेबाज़ द्वारा {n} पारियों में बनाए गए रन {s} हैं। बल्लेबाज़ी औसत ज्ञात कीजिए।"),
    ], n=n, name=name, s=s)
    total = sum(runs)
    steps = [
        tr(lang, f"Total runs = {C('+'.join(map(str, runs)))}", f"कुल रन = {C('+'.join(map(str, runs)))}"),
        tr(lang, f"Average = total runs ÷ number of matches = {total} ÷ {n} = {C(f'{total}/{n}.0')}",
           f"औसत = कुल रन ÷ मैचों की संख्या = {total} ÷ {n} = {C(f'{total}/{n}.0')}"),
    ]
    return out(q, steps, D(Fraction(total, n)), {"data": runs})


@template("median_list", "data_handling", "c7p2ch05", "median", variants=3, parseable=True)
def median_list(rng, lang, v):
    n = rng.randint(5, 10)
    data = [rng.randint(1, 60) for _ in range(n)]
    s = ", ".join(map(str, data))
    q = pick(lang, v, [
        ("Find the median of {s}.", "{s} का माध्यक ज्ञात कीजिए।"),
        ("What is the median of the data: {s}?", "आँकड़ों {s} का माध्यक क्या है?"),
        ("The heights (in cm) of plants grown by students are {s}. Find the median of {s}.",
         "छात्रों द्वारा उगाए गए पौधों की ऊँचाइयाँ (सेमी में) {s} हैं। माध्यक ज्ञात कीजिए।"),
    ], s=s)
    srt = sorted(data)
    steps = [tr(lang, f"Arrange in ascending order: {', '.join(map(str, srt))}",
                f"आरोही क्रम में लिखें: {', '.join(map(str, srt))}")]
    if n % 2:
        m = srt[n // 2]
        steps.append(tr(lang, f"n = {n} is odd, so the median is the ((n + 1) ÷ 2) = {n // 2 + 1}th value = {m}",
                        f"n = {n} विषम है, अतः माध्यक ((n + 1) ÷ 2) = {n // 2 + 1}वाँ मान = {m} है"))
        ans = Fraction(m)
    else:
        a, b = srt[n // 2 - 1], srt[n // 2]
        steps.append(tr(lang, f"n = {n} is even, so the median is the mean of the {n // 2}th and {n // 2 + 1}th values: {a} and {b}",
                        f"n = {n} सम है, अतः माध्यक {n // 2}वें और {n // 2 + 1}वें मानों {a} और {b} का माध्य है"))
        steps.append(f"({a} + {b}) ÷ 2 = {C(f'({a}+{b})/2.0')}")
        ans = Fraction(a + b, 2)
    return out(q, steps, D(ans), {"data": data})


@template("mode_table", "data_handling", "c7p2ch05", "mode", variants=3)
def mode_table(rng, lang, v):
    vals = sorted(rng.sample(range(1, 11), rng.randint(4, 6)))
    freqs = [rng.randint(1, 9) for _ in vals]
    top = max(freqs)
    if freqs.count(top) > 1:
        freqs[freqs.index(top)] += 1
    table = list(zip(vals, freqs))
    rows = "; ".join(f"{x} → {f}" for x, f in table)
    q = pick(lang, v, [
        ("The table shows shoe sizes and the number of students (size → students): {r}. Find the mode.",
         "तालिका जूतों के माप और छात्रों की संख्या दिखाती है (माप → छात्र): {r}। बहुलक ज्ञात कीजिए।"),
        ("A survey of family sizes gave (members → families): {r}. What is the mode?",
         "परिवार के आकार के सर्वेक्षण से मिला (सदस्य → परिवार): {r}। बहुलक क्या है?"),
        ("Marks out of 10 in a quiz (marks → students): {r}. Find the modal mark.",
         "एक प्रश्नोत्तरी में 10 में से अंक (अंक → छात्र): {r}। बहुलक अंक ज्ञात कीजिए।"),
    ], r=rows)
    mx = max(freqs)
    mode = vals[freqs.index(mx)]
    steps = [
        tr(lang, "The mode is the value with the highest frequency.", "बहुलक वह मान है जिसकी बारंबारता सबसे अधिक हो।"),
        tr(lang, f"Highest frequency = {mx}, for the value {mode}.", f"सबसे अधिक बारंबारता = {mx}, मान {mode} के लिए।"),
    ]
    return out(q, steps, str(mode), {"table": table})


@template("mean_table", "data_handling", "c7p2ch05", "mean", variants=3)
def mean_table(rng, lang, v):
    while True:
        vals = sorted(rng.sample(range(0, 11), rng.randint(3, 5)))
        freqs = [rng.randint(1, 8) for _ in vals]
        n = sum(freqs)
        tot = sum(x * f for x, f in zip(vals, freqs))
        if (Fraction(tot, n) * 100).denominator == 1:
            break
    table = list(zip(vals, freqs))
    rows = "; ".join(f"{x} → {f}" for x, f in table)
    q = pick(lang, v, [
        ("Goals scored in matches (goals → matches): {r}. Find the mean number of goals per match.",
         "मैचों में किए गए गोल (गोल → मैच): {r}। प्रति मैच गोलों का माध्य ज्ञात कीजिए।"),
        ("Number of books read by students last month (books → students): {r}. Find the mean.",
         "पिछले महीने छात्रों द्वारा पढ़ी गई किताबें (किताबें → छात्र): {r}। माध्य ज्ञात कीजिए।"),
        ("Rainy days per week in {name}'s town over some weeks (days → weeks): {r}. What is the mean?",
         "{name} के शहर में कुछ सप्ताहों में प्रति सप्ताह बारिश के दिन (दिन → सप्ताह): {r}। माध्य क्या है?"),
    ], r=rows, name=rng.choice(NAMES))
    fx = " + ".join(f"{x}×{f}" for x, f in table)
    steps = [
        tr(lang, "Mean = (sum of value × frequency) ÷ (total frequency)", "माध्य = (मान × बारंबारता का योग) ÷ (कुल बारंबारता)"),
        tr(lang, f"Σ fx = {fx} = {C('+'.join(f'{x}*{f}' for x, f in table))}",
           f"Σ fx = {fx} = {C('+'.join(f'{x}*{f}' for x, f in table))}"),
        tr(lang, f"Σ f = {C('+'.join(str(f) for f in freqs))}", f"Σ f = {C('+'.join(str(f) for f in freqs))}"),
        tr(lang, f"Mean = {tot} ÷ {n} = {C(f'{tot}/{n}.0')}", f"माध्य = {tot} ÷ {n} = {C(f'{tot}/{n}.0')}"),
    ]
    return out(q, steps, D(Fraction(tot, n)), {"table": table})


@template("range_list", "data_handling", "c6p1ch04", "range", variants=3, parseable=True)
def range_list(rng, lang, v):
    data = [rng.randint(10, 45) for _ in range(rng.randint(5, 8))]
    s = ", ".join(map(str, data))
    q = pick(lang, v, [
        ("Find the range of {s}.", "{s} का परिसर ज्ञात कीजिए।"),
        ("What is the range of the data: {s}?", "आँकड़ों {s} का परिसर क्या है?"),
        ("Maximum temperatures (°C) in {city} for a week: {s}. Find the range of {s}.",
         "{city} में एक सप्ताह के अधिकतम तापमान (°C): {s}। परिसर ज्ञात कीजिए।"),
    ], s=s, city=rng.choice(["Nagpur", "Jaipur", "Delhi", "Chennai"]))
    hi, lo = max(data), min(data)
    steps = [
        tr(lang, f"Highest value = {hi}, lowest value = {lo}", f"सबसे बड़ा मान = {hi}, सबसे छोटा मान = {lo}"),
        tr(lang, f"Range = {hi} − {lo} = {C(f'{hi}-{lo}')}", f"परिसर = {hi} − {lo} = {C(f'{hi}-{lo}')}"),
    ]
    return out(q, steps, str(hi - lo), {"data": data})

