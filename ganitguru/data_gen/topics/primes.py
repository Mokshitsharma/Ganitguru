"""Prime Time: primes, divisibility, prime factorisation, HCF, LCM (+ word problems)."""
from __future__ import annotations

import math

import sympy as sp

from ..base import C, NAMES, out, pick, template, tr


def _factor_str(n: int) -> str:
    f = sp.factorint(n)
    return " × ".join(str(p) for p in sorted(f) for _ in range(f[p]))


def _division_steps(n: int, lang: str) -> list[str]:
    steps, m = [], n
    for p in sorted(sp.factorint(n)):
        while m % p == 0:
            nm = m // p
            steps.append(tr(lang, f"{m} ÷ {p} = {C(f'{m}/{p}')}", f"{m} ÷ {p} = {C(f'{m}/{p}')}"))
            m = nm
    return steps


def _composite(rng, lo=12, hi=400) -> int:
    while True:
        n = rng.randint(lo, hi)
        if not sp.isprime(n) and len(sp.factorint(n)) >= 2:
            return n


@template("prime_factorisation", "primes", "c6p1ch05", "prime_factorisation", variants=3, parseable=True)
def prime_factorisation(rng, lang, v):
    n = _composite(rng, 12, 1000)
    q = pick(lang, v, [
        ("Find the prime factorisation of {n}.", "{n} का अभाज्य गुणनखंड ज्ञात कीजिए।"),
        ("Write {n} as a product of its prime factors (prime factorisation).",
         "{n} को अभाज्य गुणनखंडों के गुणनफल के रूप में लिखिए।"),
        ("Express {n} as a product of primes using prime factorisation.",
         "अभाज्य गुणनखंड विधि से {n} को अभाज्य संख्याओं के गुणनफल के रूप में व्यक्त कीजिए।"),
    ], n=n)
    ans = _factor_str(n)
    steps = [tr(lang, "Divide repeatedly by the smallest prime that divides the number.",
                "संख्या को बार-बार सबसे छोटी अभाज्य संख्या से भाग दें जो उसे विभाजित करती है।")]
    steps += _division_steps(n, lang)
    steps.append(tr(lang, f"So, {n} = {ans}", f"अतः {n} = {ans}"))
    return out(q, steps, ans, {"n": n})


@template("is_prime", "primes", "c6p1ch05", "is_prime", variants=3, parseable=True)
def is_prime(rng, lang, v):
    n = rng.choice([sp.randprime(10, 400), _composite(rng, 10, 400), rng.randint(2, 30) * 2 + 1])
    q = pick(lang, v, [
        ("Is {n} a prime number?", "क्या {n} एक अभाज्य संख्या है?"),
        ("Is {n} prime? Give a reason.", "क्या {n} अभाज्य है? कारण दीजिए।"),
        ("{name} says {n} is prime. Is {n} a prime number?", "{name} कहता है कि {n} अभाज्य है। क्या {n} अभाज्य संख्या है?"),
    ], n=n, name=rng.choice(NAMES))
    r = math.isqrt(n)
    primes = list(sp.primerange(2, r + 1))
    div = next((p for p in primes if n % p == 0), None)
    steps = [tr(lang, f"Check division by primes up to √{n}, i.e. primes ≤ {r}: {', '.join(map(str, primes))}.",
                f"√{n} तक, अर्थात् {r} तक की अभाज्य संख्याओं से भाग जाँचें: {', '.join(map(str, primes))}।")]
    if div:
        steps.append(tr(lang, f"{n} ÷ {div} = {C(f'{n}/{div}')}, so {div} is a factor of {n}.",
                        f"{n} ÷ {div} = {C(f'{n}/{div}')}, अतः {div}, {n} का गुणनखंड है।"))
        steps.append(tr(lang, f"{n} has a factor other than 1 and itself, so it is not prime.",
                        f"{n} का 1 और स्वयं के अलावा भी गुणनखंड है, अतः यह अभाज्य नहीं है।"))
        ans = tr(lang, "No", "नहीं")
    else:
        steps.append(tr(lang, f"None of these primes divides {n}.", f"इनमें से कोई अभाज्य संख्या {n} को विभाजित नहीं करती।"))
        steps.append(tr(lang, f"So {n} has only two factors, 1 and {n}. It is prime.",
                        f"अतः {n} के केवल दो गुणनखंड हैं, 1 और {n}। यह अभाज्य है।"))
        ans = tr(lang, "Yes", "हाँ")
    return out(q, steps, ans, {"n": n})


_RULES = {
    3: ("the sum of its digits is divisible by 3", "उसके अंकों का योग 3 से विभाज्य हो"),
    9: ("the sum of its digits is divisible by 9", "उसके अंकों का योग 9 से विभाज्य हो"),
    4: ("the number formed by its last two digits is divisible by 4", "अंतिम दो अंकों से बनी संख्या 4 से विभाज्य हो"),
    8: ("the number formed by its last three digits is divisible by 8", "अंतिम तीन अंकों से बनी संख्या 8 से विभाज्य हो"),
    11: ("the difference of the sums of alternate digits is divisible by 11",
         "एकांतर अंकों के योगों का अंतर 11 से विभाज्य हो"),
    5: ("its last digit is 0 or 5", "उसका अंतिम अंक 0 या 5 हो"),
}


@template("divisibility", "divisibility", "c6p1ch05", "divisible", variants=3, parseable=True)
def divisibility(rng, lang, v):
    d = rng.choice(list(_RULES))
    n = rng.randint(1000, 999999)
    if rng.random() < 0.5:
        n -= n % d
    q = pick(lang, v, [
        ("Is {n} divisible by {d}?", "क्या {n}, {d} से विभाज्य है?"),
        ("Using the divisibility rule, check: is {n} divisible by {d}?",
         "विभाज्यता नियम का उपयोग करके जाँचिए: क्या {n}, {d} से विभाज्य है?"),
        ("Without dividing, decide: is {n} divisible by {d}?", "भाग किए बिना बताइए: क्या {n}, {d} से विभाज्य है?"),
    ], n=n, d=d)
    s = str(n)
    en, hi = _RULES[d]
    steps = [tr(lang, f"A number is divisible by {d} if {en}.", f"कोई संख्या {d} से विभाज्य होती है यदि {hi}।")]
    if d in (3, 9):
        expr = "+".join(s)
        val = sum(map(int, s))
        steps.append(tr(lang, f"Sum of digits = {' + '.join(s)} = {C(expr)}", f"अंकों का योग = {' + '.join(s)} = {C(expr)}"))
        key = val
    elif d in (4, 8):
        k = 2 if d == 4 else 3
        key = int(s[-k:])
        steps.append(tr(lang, f"Last {k} digits form {key}.", f"अंतिम {k} अंकों से {key} बनता है।"))
    elif d == 11:
        odd, even = s[::-1][0::2], s[::-1][1::2]
        e1, e2 = "+".join(odd), "+".join(even) or "0"
        a, b = sum(map(int, odd)), sum(map(int, even))
        steps.append(tr(lang, f"Sum of digits at odd places (from right) = {C(e1)}; at even places = {C(e2)}.",
                        f"विषम स्थानों (दाईं ओर से) के अंकों का योग = {C(e1)}; सम स्थानों का = {C(e2)}।"))
        steps.append(tr(lang, f"Difference = {a} − {b} = {C(f'{a}-{b}')}", f"अंतर = {a} − {b} = {C(f'{a}-{b}')}"))
        key = a - b
    else:
        key = int(s[-1])
        steps.append(tr(lang, f"The last digit is {key}.", f"अंतिम अंक {key} है।"))
    yes = n % d == 0
    if d != 5:
        steps.append(tr(lang, f"{key} {'is' if yes else 'is not'} divisible by {d}.",
                        f"{key}, {d} से {'विभाज्य है' if yes else 'विभाज्य नहीं है'}।"))
    ans = tr(lang, "Yes" if yes else "No", "हाँ" if yes else "नहीं")
    return out(q, steps, ans, {"n": n, "d": d})


def _pair_or_triple(rng):
    k = rng.choice([2, 2, 3])
    base = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15])
    return [base * rng.randint(2, 18) for _ in range(k)]


def _common_factor_steps(nums: list[int], lang: str, lcm: bool) -> list[str]:
    steps = []
    for n in nums:
        steps.append(tr(lang, f"{n} = {_factor_str(n)}", f"{n} = {_factor_str(n)}"))
    facs = [sp.factorint(n) for n in nums]
    primes = sorted(set().union(*facs))
    parts = []
    for p in primes:
        e = max(f.get(p, 0) for f in facs) if lcm else min(f.get(p, 0) for f in facs)
        parts += [str(p)] * e
    if lcm:
        steps.append(tr(lang, "LCM = product of each prime factor taken the greatest number of times it occurs.",
                        "ल.स. = हर अभाज्य गुणनखंड को उसकी अधिकतम बार आने की संख्या तक लेकर गुणनफल।"))
    else:
        steps.append(tr(lang, "HCF = product of the common prime factors (smallest power of each).",
                        "म.स. = उभयनिष्ठ अभाज्य गुणनखंडों का गुणनफल (प्रत्येक की न्यूनतम घात)।"))
    expr = "*".join(parts) if parts else "1"
    label = "LCM" if lcm else "HCF"
    hlabel = "ल.स." if lcm else "म.स."
    shown = " × ".join(parts) if parts else "1"
    steps.append(tr(lang, f"{label} = {shown} = {C(expr)}", f"{hlabel} = {shown} = {C(expr)}"))
    return steps


@template("hcf", "hcf", "c6p1ch05", "hcf", variants=3, parseable=True)
def hcf(rng, lang, v):
    nums = _pair_or_triple(rng)
    lst = ", ".join(map(str, nums[:-1])) + tr(lang, f" and {nums[-1]}", f" और {nums[-1]}")
    q = pick(lang, v, [
        ("Find the HCF of {l}.", "{l} का म.स. (HCF) ज्ञात कीजिए।"),
        ("Using prime factorisation, find the HCF of {l}.", "अभाज्य गुणनखंड विधि से {l} का म.स. (HCF) ज्ञात कीजिए।"),
        ("What is the highest common factor of {l}?", "{l} का महत्तम समापवर्तक (HCF) क्या है?"),
    ], l=lst)
    return out(q, _common_factor_steps(nums, lang, lcm=False), str(math.gcd(*nums)), {"nums": nums})


@template("lcm", "lcm", "c6p1ch05", "lcm", variants=3, parseable=True)
def lcm(rng, lang, v):
    nums = _pair_or_triple(rng)
    lst = ", ".join(map(str, nums[:-1])) + tr(lang, f" and {nums[-1]}", f" और {nums[-1]}")
    q = pick(lang, v, [
        ("Find the LCM of {l}.", "{l} का ल.स. (LCM) ज्ञात कीजिए।"),
        ("Using prime factorisation, find the LCM of {l}.", "अभाज्य गुणनखंड विधि से {l} का ल.स. (LCM) ज्ञात कीजिए।"),
        ("What is the lowest common multiple of {l}?", "{l} का लघुत्तम समापवर्त्य (LCM) क्या है?"),
    ], l=lst)
    return out(q, _common_factor_steps(nums, lang, lcm=True), str(math.lcm(*nums)), {"nums": nums})


@template("hcf_lcm_word", "hcf", "c7p2ch03", "hcf", variants=3)
def hcf_lcm_word(rng, lang, v):
    """Word problems: biggest equal pieces (HCF) / bells or buses meeting again (LCM)."""
    if rng.random() < 0.5:
        g = rng.choice([4, 5, 6, 8, 9, 10, 12, 15, 20, 25])
        a, b = g * rng.randint(2, 12), g * rng.randint(2, 12)
        while math.gcd(a, b) != g or a == b:
            a, b = g * rng.randint(2, 12), g * rng.randint(2, 12)
        q = pick(lang, v, [
            ("Two ribbons are {a} cm and {b} cm long. They are cut into pieces of equal length with nothing left over. "
             "What is the greatest possible length of each piece?",
             "दो रिबन {a} सेमी और {b} सेमी लंबे हैं। इन्हें बिना कुछ बचे बराबर लंबाई के टुकड़ों में काटा जाता है। "
             "प्रत्येक टुकड़े की अधिकतम लंबाई क्या हो सकती है?"),
            ("A shopkeeper has {a} red and {b} blue bangles. She packs them into boxes, each box having the same number "
             "of bangles of one colour. What is the largest number of bangles in each box?",
             "एक दुकानदार के पास {a} लाल और {b} नीली चूड़ियाँ हैं। वह उन्हें डिब्बों में रखती है, हर डिब्बे में एक ही रंग की "
             "बराबर चूड़ियाँ हों। हर डिब्बे में अधिकतम कितनी चूड़ियाँ हो सकती हैं?"),
            ("Two water tanks hold {a} litres and {b} litres. What is the largest bucket size (in litres) that can empty "
             "both tanks an exact number of times?",
             "दो टंकियों में {a} लीटर और {b} लीटर पानी है। सबसे बड़ी बाल्टी (लीटर में) कौन-सी है जो दोनों टंकियों को पूरी-पूरी "
             "बार में खाली कर सके?"),
        ], a=a, b=b)
        unit = ["cm", None, "litres"][v % 3]
        steps = [tr(lang, "We need the greatest number that divides both exactly, i.e. the HCF.",
                    "हमें वह सबसे बड़ी संख्या चाहिए जो दोनों को पूरा-पूरा विभाजित करे, अर्थात् म.स.।")]
        steps += _common_factor_steps([a, b], lang, lcm=False)
        ans = f"{g} {unit}" if unit else str(g)
        return out(q, steps, ans, {"nums": [a, b]}, qtype="hcf")
    a, b = rng.sample([4, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 30], 2)
    q = pick(lang, v, [
        ("Two bells ring every {a} minutes and {b} minutes. If they ring together at 8 a.m., after how many minutes "
         "will they next ring together?",
         "दो घंटियाँ हर {a} मिनट और {b} मिनट पर बजती हैं। यदि वे सुबह 8 बजे एक साथ बजती हैं, तो कितने मिनट बाद फिर एक साथ बजेंगी?"),
        ("Buses to {city} leave every {a} minutes and buses to the airport every {b} minutes. Both leave together now. "
         "After how many minutes will they leave together again?",
         "{city} की बसें हर {a} मिनट और हवाई अड्डे की बसें हर {b} मिनट पर निकलती हैं। दोनों अभी एक साथ निकलीं। "
         "कितने मिनट बाद वे फिर एक साथ निकलेंगी?"),
        ("{name} jogs a lap in {a} minutes and {name}'s friend in {b} minutes. They start together. After how many minutes "
         "will they be at the start together again?",
         "{name} एक चक्कर {a} मिनट में और उसकी सहेली {b} मिनट में लगाती है। वे एक साथ शुरू करती हैं। कितने मिनट बाद "
         "वे फिर एक साथ शुरुआत के स्थान पर होंगी?"),
    ], a=a, b=b, city=rng.choice(["Pune", "Jaipur", "Agra", "Mysuru"]), name=rng.choice(NAMES))
    steps = [tr(lang, "They meet again after a time that is a multiple of both numbers. We need the LCM.",
                "वे उस समय फिर मिलेंगे जो दोनों संख्याओं का गुणज हो। हमें ल.स. चाहिए।")]
    steps += _common_factor_steps([a, b], lang, lcm=True)
    return out(q, steps, tr(lang, f"{math.lcm(a, b)} minutes", f"{math.lcm(a, b)} मिनट"), {"nums": [a, b]}, qtype="lcm")
