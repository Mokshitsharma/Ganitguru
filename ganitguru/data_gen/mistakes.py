"""Student-attempt samples with realistic mistakes + the teacher's critique.

Each mistake model takes a correct sample from a source family and rewrites it as a
student's attempt that goes wrong at a known step. Correct attempts (with praise) are also
produced so the model learns to say "this is right" as well as "this is wrong".
Every attempt is checked by the verifier: wrong attempts must really be wrong.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import sympy as sp

from ganitguru.verifier import compare, strip_calc
from ganitguru.verifier.fmt import fmt_decimal, fmt_frac

from .base import TEMPLATES, Template, tr
from .topics.numbers import column_add_steps

OPEN_EN = ["Good effort!", "Nice try!", "You are very close!", "Well tried!", "Good attempt, keep going!"]
OPEN_HI = ["अच्छी कोशिश!", "बढ़िया प्रयास!", "तुम बहुत करीब हो!", "शाबाश, तुमने मेहनत की!", "अच्छा प्रयास, ऐसे ही लगे रहो!"]
PRAISE_EN = ["Excellent work! Every step is correct.", "Very good! Your method and answer are both right.",
             "Well done! You have solved it step by step correctly.", "Superb! Neat method and the right answer."]
PRAISE_HI = ["बहुत बढ़िया! हर चरण सही है।", "बहुत अच्छे! तुम्हारी विधि और उत्तर दोनों सही हैं।",
             "शाबाश! तुमने चरण-दर-चरण सही हल किया है।", "उत्तम! साफ़ विधि और सही उत्तर।"]
KEEP_EN = ["Keep writing every step clearly like this.", "Always check your answer once at the end, as you did.",
           "Keep practising similar sums to become even faster."]
KEEP_HI = ["हर चरण इसी तरह साफ़-साफ़ लिखते रहो।", "अंत में एक बार उत्तर जाँचने की आदत बनाए रखो।",
           "ऐसे ही सवालों का अभ्यास करते रहो ताकि और तेज़ हो जाओ।"]


@dataclass
class Attempt:
    steps: list[str]
    answer: str
    first_wrong: int  # 1-based
    what_en: str  # what went wrong (shown after "In step k, ")
    what_hi: str
    fix_en: str  # the correct rule
    fix_hi: str
    hint_en: str
    hint_hi: str


MistakeFn = Callable[[dict, random.Random, str], "Attempt | None"]


@dataclass(frozen=True)
class MistakeModel:
    name: str
    source: str  # source family
    fn: MistakeFn


MISTAKES: dict[str, MistakeModel] = {}


def mistake(name: str, source: str):
    def deco(fn: MistakeFn) -> MistakeFn:
        MISTAKES[name] = MistakeModel(name, source, fn)
        return fn
    return deco


def _ff(s: str) -> Fraction:
    return Fraction(s)


# ------------------------------------------------------------------ fractions
def _two_fracs(expr: str):
    m = re.fullmatch(r"(\d+)/(\d+)([+\-])(\d+)/(\d+)", expr)
    if not m:
        return None
    a, b, op, c, d = m.groups()
    return int(a), int(b), op, int(c), int(d)


@mistake("add_denominators", "fraction_addsub")
def add_denominators(s, rng, lang):
    t = _two_fracs(s["params"]["expr"])
    if not t or t[2] != "+":
        return None
    a, b, _, c, d = t
    wrong = Fraction(a + c, b + d)
    steps = [f"{a}/{b} + {c}/{d} = ({a} + {c})/({b} + {d})", f"= {a + c}/{b + d}"]
    if math.gcd(a + c, b + d) != 1:
        steps.append(f"= {fmt_frac(wrong)}")
    return Attempt(steps, fmt_frac(wrong), 1,
                   "you added the denominators too. We never add denominators",
                   "तुमने हरों को भी जोड़ दिया। हरों को कभी नहीं जोड़ते",
                   f"First make the denominators equal using the LCM of {b} and {d}, then add only the numerators",
                   f"पहले {b} और {d} के ल.स. से हर बराबर करो, फिर केवल अंश जोड़ो",
                   "Before adding fractions, always check: are the denominators the same?",
                   "भिन्न जोड़ने से पहले हमेशा देखो: क्या हर समान हैं?")


@mistake("lcm_no_scale", "fraction_addsub")
def lcm_no_scale(s, rng, lang):
    t = _two_fracs(s["params"]["expr"])
    if not t:
        return None
    a, b, op, c, d = t
    L = math.lcm(b, d)
    if L in (b, d) and (L // b == 1 and L // d == 1):
        return None
    raw = a + c if op == "+" else a - c
    wrong = Fraction(raw, L)
    sym = "+" if op == "+" else "−"
    steps = [tr(lang, f"LCM of {b} and {d} = {L}", f"{b} और {d} का ल.स. = {L}"),
             f"{a}/{b} {sym} {c}/{d} = ({a} {sym} {c})/{L}", f"= {raw}/{L}"]
    if raw > 0 and math.gcd(raw, L) != 1:
        steps.append(f"= {fmt_frac(wrong)}")
    return Attempt(steps, fmt_frac(wrong), 2,
                   f"you changed the denominators to {L} but did not multiply the numerators",
                   f"तुमने हर {L} कर दिए पर अंशों को गुणा नहीं किया",
                   f"Multiply each numerator by the same number as its denominator: {a}/{b} = {a * (L // b)}/{L} and "
                   f"{c}/{d} = {c * (L // d)}/{L}",
                   f"हर अंश को उसी संख्या से गुणा करो जिससे उसका हर गुणा हुआ: {a}/{b} = {a * (L // b)}/{L} और "
                   f"{c}/{d} = {c * (L // d)}/{L}",
                   "Whatever you do to the denominator, do the same to the numerator.",
                   "हर के साथ जो करो, वही अंश के साथ भी करो।")


# ------------------------------------------------------------------ integers
@mistake("double_negative", "int_addsub")
def double_negative(s, rng, lang):
    m = re.fullmatch(r"\(?(-?\d+)\)?-\((-\d+)\)", s["params"]["expr"])
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    pa = f"({a})" if a < 0 else str(a)
    wrong = a + b
    steps = [f"{pa} − ({b}) = {pa} − {-b}", f"= {wrong}"]
    return Attempt(steps, str(wrong), 1,
                   f"subtracting {b} was written as subtracting {-b}",
                   f"{b} घटाने को {-b} घटाना लिख दिया",
                   f"Subtracting a negative number means adding: {pa} − ({b}) = {pa} + {-b}",
                   f"ऋणात्मक संख्या घटाने का अर्थ है जोड़ना: {pa} − ({b}) = {pa} + {-b}",
                   "Remember: minus of a minus becomes plus.", "याद रखो: ऋण का ऋण धन हो जाता है।")


@mistake("sign_rule", "int_muldiv")
def sign_rule(s, rng, lang):
    truth = int(s["final_answer"])
    if truth == 0:
        return None
    e = s["params"]["expr"]
    shown = e.replace("*", " × ").replace("/", " ÷ ")
    steps = [tr(lang, f"{shown}: the answer is {'positive' if truth < 0 else 'negative'}",
                f"{shown}: उत्तर {'धनात्मक' if truth < 0 else 'ऋणात्मक'} है"), f"= {-truth}"]
    return Attempt(steps, str(-truth), 1,
                   "the sign of the answer is wrong", "उत्तर का चिह्न गलत है",
                   "Same signs give a positive answer; different signs give a negative answer",
                   "समान चिह्न से धनात्मक और अलग चिह्न से ऋणात्मक उत्तर मिलता है",
                   "Decide the sign first, then multiply or divide the numbers.",
                   "पहले चिह्न तय करो, फिर संख्याओं को गुणा या भाग करो।")


@mistake("carry_dropped", "column_add")
def carry_dropped(s, rng, lang):
    a, b = map(int, s["params"]["expr"].split("+"))
    steps, res, first_bad = column_add_steps(a, b, lang, drop_carry=True)
    if first_bad is None:
        return None
    steps.insert(0, tr(lang, "Write the numbers one below the other.", "संख्याओं को एक के नीचे एक लिखें।"))
    return Attempt(steps, str(res), first_bad + 2,
                   "you forgot to add the carry from the previous column",
                   "तुम पिछले स्तंभ का हासिल जोड़ना भूल गए",
                   "When a column adds up to 10 or more, write the ones digit and carry the tens digit to the next column",
                   "जब किसी स्तंभ का योग 10 या अधिक हो, इकाई का अंक लिखो और दहाई का अंक अगले स्तंभ में हासिल के रूप में ले जाओ",
                   "Write the small carry digit on top of the next column so you don't forget it.",
                   "हासिल का छोटा अंक अगले स्तंभ के ऊपर लिख लो ताकि भूलो नहीं।")


# ------------------------------------------------------------------ algebra
@mistake("transpose_sign", "linear_eq")
def transpose_sign(s, rng, lang):
    eq, var = s["params"]["equation"], s["params"]["var"]
    from ganitguru.verifier.safe_eval import to_sympy
    lhs, rhs = eq.split("=")
    L, R = to_sympy(lhs), to_sympy(rhs)
    x = sp.Symbol(var)
    if not R.is_number:
        return None
    a, b = L.coeff(x, 1), L.subs(x, 0)
    if b == 0:
        return None
    wrong_rhs = R + b
    wrong = Fraction(str(wrong_rhs / a))
    # the slip: the term crosses '=' but keeps its sign, i.e. b is added to the right side
    steps = [f"{a}{var} = {R} + {b}" if b > 0 else f"{a}{var} = {R} + ({b})", f"{a}{var} = {wrong_rhs}",
             f"{var} = {wrong_rhs} ÷ {a} = {fmt_frac(wrong)}"]
    return Attempt(steps, f"{var} = {fmt_frac(wrong)}", 1,
                   f"when {b} moved to the other side its sign did not change",
                   f"जब {b} दूसरी ओर गया तो उसका चिह्न नहीं बदला",
                   f"A term changes its sign when it crosses the = sign: {a}{var} = {R} − ({b})",
                   f"= चिह्न पार करने पर पद का चिह्न बदल जाता है: {a}{var} = {R} − ({b})",
                   "After solving, put your answer back in the equation to check it.",
                   "हल करने के बाद अपना उत्तर समीकरण में रखकर जाँच करो।")


@mistake("distribute_first_only", "distributive")
def distribute_first_only(s, rng, lang):
    m = re.fullmatch(r"(-?\d+)\((\d*)([a-z]) ([+−]) (\d+)\)", s["params"]["expr"])
    if not m:
        return None
    k, p, x, sg, c = int(m.group(1)), int(m.group(2) or 1), m.group(3), m.group(4), int(m.group(5))
    c = c if sg == "+" else -c
    wrong = f"{k * p}{x} {'+' if c > 0 else '−'} {abs(c)}"
    steps = [f"{k}({p}{x} {sg} {abs(c)}) = {k * p}{x} {'+' if c > 0 else '−'} {abs(c)}"]
    return Attempt(steps, wrong, 1,
                   f"you multiplied {k} only with the first term, not with {c}",
                   f"तुमने {k} को केवल पहले पद से गुणा किया, {c} से नहीं",
                   f"Multiply {k} with every term inside the bracket: {k} × {p}{x} and {k} × ({c})",
                   f"कोष्ठक के अंदर हर पद को {k} से गुणा करो: {k} × {p}{x} और {k} × ({c})",
                   "Draw small arrows from the outside number to every term inside the bracket.",
                   "बाहर की संख्या से कोष्ठक के हर पद तक छोटे तीर बनाओ।")


@mistake("multiply_exponents", "evaluate_power")
def multiply_exponents(s, rng, lang):
    m = re.fullmatch(r"(\(?-?\d+\)?)\*\*(\d+)\*\1\*\*(\d+)", s["params"]["expr"])
    if not m:
        return None
    base, p, q = m.group(1), int(m.group(2)), int(m.group(3))
    if p * q == p + q:
        return None
    bv = int(base.strip("()"))
    wrong = bv ** (p * q)
    if abs(wrong) > 10**12:
        return None
    steps = [f"{base}^{p} × {base}^{q} = {base}^({p} × {q}) = {base}^{p * q}", f"= {wrong}"]
    return Attempt(steps, str(wrong), 1,
                   "you multiplied the exponents", "तुमने घातांकों को गुणा कर दिया",
                   f"When multiplying powers with the same base, add the exponents: {base}^{p} × {base}^{q} = {base}^{p + q}",
                   f"समान आधार वाली घातों को गुणा करते समय घातांक जोड़ते हैं: {base}^{p} × {base}^{q} = {base}^{p + q}",
                   "Multiply powers → add exponents; power of a power → multiply exponents.",
                   "घातों का गुणा → घातांक जोड़ो; घात की घात → घातांक गुणा करो।")


@mistake("square_as_double", "square_cube")
def square_as_double(s, rng, lang):
    n, e = s["params"]["base"], s["params"]["exp"]
    wrong = n * e
    steps = [f"{n}{'²' if e == 2 else '³'} = {n} × {e}", f"= {wrong}"]
    return Attempt(steps, str(wrong), 1,
                   f"you multiplied {n} by {e} instead of multiplying {n} by itself",
                   f"तुमने {n} को स्वयं से गुणा करने की जगह {e} से गुणा कर दिया",
                   f"{n}{'²' if e == 2 else '³'} means {' × '.join([str(n)] * e)}",
                   f"{n}{'²' if e == 2 else '³'} का अर्थ है {' × '.join([str(n)] * e)}",
                   "The small number on top tells how many times to write the base and multiply.",
                   "ऊपर की छोटी संख्या बताती है कि आधार को कितनी बार लिखकर गुणा करना है।")


# ------------------------------------------------------------------ number theory
@mistake("hcf_as_lcm", "hcf")
def hcf_as_lcm(s, rng, lang):
    nums = s["params"]["nums"]
    if len(set(nums)) < 2:
        return None
    wrong = math.lcm(*nums)
    steps = [strip_calc(x) for x in s["steps"][:-2]]
    steps.append(tr(lang, "HCF = product of every prime factor with its highest power",
                    "म.स. = हर अभाज्य गुणनखंड की अधिकतम घात का गुणनफल"))
    steps.append(f"= {wrong}")
    return Attempt(steps, str(wrong), len(steps) - 1,
                   "you took the highest powers, which gives the LCM, not the HCF",
                   "तुमने अधिकतम घातें लीं, जिससे ल.स. मिलता है, म.स. नहीं",
                   "For HCF take only the COMMON prime factors, each with its smallest power",
                   "म.स. के लिए केवल उभयनिष्ठ अभाज्य गुणनखंड लो, हर एक की न्यूनतम घात के साथ",
                   "HCF is never bigger than the smallest number. Use this to check your answer.",
                   "म.स. कभी भी सबसे छोटी संख्या से बड़ा नहीं होता। इससे अपना उत्तर जाँचो।")


# ------------------------------------------------------------------ percent, mensuration, geometry, data
@mistake("percent_divided", "percent_of")
def percent_divided(s, rng, lang):
    p, n = s["params"]["pct"], s["params"]["n"]
    wrong = Fraction(n, p)
    steps = [f"{p}% of {n} = {n} ÷ {p}", f"= {fmt_decimal(wrong)}"]
    return Attempt(steps, fmt_decimal(wrong), 1,
                   f"you divided {n} by {p}", f"तुमने {n} को {p} से भाग दे दिया",
                   f"{p}% means {p}/100, so {p}% of {n} = {p}/100 × {n}",
                   f"{p}% का अर्थ है {p}/100, इसलिए {n} का {p}% = {p}/100 × {n}",
                   "Read 'percent' as 'out of 100' and write it as a fraction first.",
                   "'प्रतिशत' को 'सौ में से' पढ़ो और पहले भिन्न के रूप में लिखो।")


@mistake("area_as_perimeter", "rect_area")
def area_as_perimeter(s, rng, lang):
    l, b, u = s["params"]["l"], s["params"]["b"], s["params"]["unit"]
    wrong = 2 * (l + b)
    if wrong == l * b:
        return None
    steps = [tr(lang, f"Area = 2 × ({l} + {b})", f"क्षेत्रफल = 2 × ({l} + {b})"), f"= 2 × {l + b}", f"= {wrong} {u}²"]
    return Attempt(steps, f"{wrong} {u}²", 1,
                   "you used the perimeter formula", "तुमने परिमाप का सूत्र लगा दिया",
                   "Area of a rectangle = length × breadth; perimeter = 2 × (length + breadth)",
                   "आयत का क्षेत्रफल = लंबाई × चौड़ाई; परिमाप = 2 × (लंबाई + चौड़ाई)",
                   "Area covers the surface (square units); perimeter goes around the boundary.",
                   "क्षेत्रफल सतह को ढकता है (वर्ग इकाई); परिमाप सीमा के चारों ओर होता है।")


@mistake("pythagoras_added", "pythagoras")
def pythagoras_added(s, rng, lang):
    p = s["params"]
    if "b" not in p:
        return None
    a, b, u = p["a"], p["b"], p["unit"]
    steps = [tr(lang, f"Hypotenuse = {a} + {b}", f"कर्ण = {a} + {b}"), f"= {a + b} {u}"]
    return Attempt(steps, f"{a + b} {u}", 1,
                   "you added the two sides directly", "तुमने दोनों भुजाओं को सीधे जोड़ दिया",
                   f"Use hypotenuse² = {a}² + {b}², then take the square root",
                   f"कर्ण² = {a}² + {b}² लगाओ, फिर वर्गमूल लो",
                   "The hypotenuse is always shorter than the sum of the other two sides.",
                   "कर्ण हमेशा अन्य दो भुजाओं के योग से छोटा होता है।")


@mistake("mean_wrong_count", "mean_list")
def mean_wrong_count(s, rng, lang):
    data = s["params"]["data"]
    n, tot = len(data), sum(data)
    wrong = Fraction(tot, n - 1)
    steps = [tr(lang, f"Sum = {tot}", f"योग = {tot}"), tr(lang, f"Mean = {tot} ÷ {n - 1}", f"माध्य = {tot} ÷ {n - 1}"),
             f"= {fmt_decimal(wrong)}"]
    return Attempt(steps, fmt_decimal(wrong), 2,
                   f"you divided by {n - 1}, but there are {n} values",
                   f"तुमने {n - 1} से भाग दिया, जबकि मान {n} हैं",
                   f"Mean = sum ÷ number of values = {tot} ÷ {n}", f"माध्य = योग ÷ मानों की संख्या = {tot} ÷ {n}",
                   "Count the values twice before dividing.", "भाग देने से पहले मानों को दो बार गिनो।")


@mistake("decimal_places", "decimal_mul")
def decimal_places(s, rng, lang):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\*(\d+(?:\.\d+)?)", s["params"]["expr"])
    if not m:
        return None
    x, y = m.groups()
    px = len(x.split(".")[1]) if "." in x else 0
    py = len(y.split(".")[1]) if "." in y else 0
    if px == 0 or py == 0:
        return None
    ix, iy = int(x.replace(".", "")), int(y.replace(".", ""))
    wrong = Fraction(ix * iy, 10 ** max(px, py))
    steps = [f"{ix} × {iy} = {ix * iy}", tr(lang, f"Decimal places = {max(px, py)}", f"दशमलव स्थान = {max(px, py)}"),
             f"{x} × {y} = {fmt_decimal(wrong)}"]
    return Attempt(steps, fmt_decimal(wrong), 2,
                   f"you counted only {max(px, py)} decimal places", f"तुमने केवल {max(px, py)} दशमलव स्थान गिने",
                   f"Add the decimal places of both numbers: {px} + {py} = {px + py}",
                   f"दोनों संख्याओं के दशमलव स्थान जोड़ो: {px} + {py} = {px + py}",
                   "Estimate first (round both numbers) to see if your answer is sensible.",
                   "पहले अनुमान लगाओ (दोनों संख्याओं को पूर्णांकित करके) कि उत्तर ठीक लगता है या नहीं।")


@mistake("comp_supp_mixup", "comp_supp")
def comp_supp_mixup(s, rng, lang):
    x = s["params"]["angle"]
    comp = s["qtype"] == "complement"
    used = 180 if comp else 90
    if not comp and x >= 90:
        return None
    wrong = used - x
    steps = [f"{used}° − {x}°", f"= {wrong}°"]
    return Attempt(steps, f"{wrong}°", 1,
                   f"you subtracted from {used}°", f"तुमने {used}° में से घटाया",
                   "Complementary angles add up to 90°; supplementary angles add up to 180°",
                   "पूरक कोणों का योग 90° और संपूरक कोणों का योग 180° होता है",
                   "Memory trick: C comes before S, and 90 comes before 180.",
                   "याद रखने की तरकीब: पूरक (90°) छोटा, संपूरक (180°) बड़ा।")


@mistake("triangle_360", "triangle_angle")
def triangle_360(s, rng, lang):
    a, b = s["params"]["a"], s["params"]["b"]
    steps = [f"360° − ({a}° + {b}°)", f"= 360° − {a + b}°", f"= {360 - a - b}°"]
    return Attempt(steps, f"{360 - a - b}°", 1,
                   "you used 360°, which is the angle sum of a quadrilateral",
                   "तुमने 360° लिया, जो चतुर्भुज के कोणों का योग है",
                   "The angles of a triangle add up to 180°", "त्रिभुज के कोणों का योग 180° होता है",
                   "Triangle → 180°, quadrilateral → 360°.", "त्रिभुज → 180°, चतुर्भुज → 360°।")


# ------------------------------------------------------------------ build attempt samples
def _marks(n_solution_steps: int, fws: int | None, n_student: int) -> tuple[int, int]:
    total = min(max(n_solution_steps, 2), 5)
    if fws is None:
        return total, total
    return round(total * (fws - 1) / max(n_student, 1)), total


def make_attempt(src: dict, model: MistakeModel | None, rng: random.Random) -> dict | None:
    """Turn a correct source sample into an attempt sample (model=None -> a correct attempt)."""
    lang = src["lang"]
    if model is None:
        steps = [strip_calc(x) for x in src["steps"]]
        got, total = _marks(len(src["steps"]), None, len(steps))
        fb = tr(lang, rng.choice(PRAISE_EN), rng.choice(PRAISE_HI)) + " " + tr(
            lang, f"The answer {src['final_answer']} is right.", f"उत्तर {src['final_answer']} सही है।")
        att = dict(student_steps=steps, student_answer=src["final_answer"], student_correct=True,
                   first_wrong_step=None, marks=f"{got}/{total}", critique=fb,
                   hint=tr(lang, rng.choice(KEEP_EN), rng.choice(KEEP_HI)), mistake=None)
    else:
        a = model.fn(src, rng, lang)
        if a is None:
            return None
        if compare(a.answer, src["final_answer"], "auto").equal:
            return None  # the slip happened to give the right answer: not a useful negative example
        got, total = _marks(len(src["steps"]), a.first_wrong, len(a.steps))
        fb = " ".join([
            tr(lang, rng.choice(OPEN_EN), rng.choice(OPEN_HI)),
            tr(lang, f"In step {a.first_wrong}, {a.what_en}.", f"चरण {a.first_wrong} में {a.what_hi}।"),
            tr(lang, f"{a.fix_en}.", f"{a.fix_hi}।"),
            tr(lang, f"The correct answer is {src['final_answer']}.", f"सही उत्तर {src['final_answer']} है।"),
        ])
        att = dict(student_steps=a.steps, student_answer=a.answer, student_correct=False,
                   first_wrong_step=a.first_wrong, marks=f"{got}/{total}", critique=fb,
                   hint=tr(lang, a.hint_en, a.hint_hi), mistake=model.name)
    out = dict(src)
    out.update(att)
    out["kind"] = "attempt"
    out["template_id"] = f"attempt.{model.name if model else 'correct'}.{src['template_id']}"
    return out


def families_with_mistakes() -> dict[str, list[MistakeModel]]:
    out: dict[str, list[MistakeModel]] = {}
    for m in MISTAKES.values():
        out.setdefault(m.source, []).append(m)
    return out


def source_templates(model: MistakeModel) -> list[Template]:
    return [t for t in TEMPLATES.values() if t.family == model.source]
