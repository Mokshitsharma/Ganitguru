"""Ratio/proportion, unitary method, percentages, profit/loss, discount, simple interest."""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import C, CITIES, D, ITEMS, NAMES, money, out, pick, template, tr


@template("simplify_ratio", "ratio_proportion", "c8p1ch07", "simplify_ratio", variants=3, parseable=True)
def simplify_ratio(rng, lang, v):
    a0, b0 = rng.randint(1, 15), rng.randint(1, 15)
    while math.gcd(a0, b0) != 1 or a0 == b0:
        a0, b0 = rng.randint(1, 15), rng.randint(1, 15)
    k = rng.randint(2, 12)
    a, b = a0 * k, b0 * k
    q = pick(lang, v, [
        ("Write the ratio {a}:{b} in its simplest form.", "अनुपात {a}:{b} को सरलतम रूप में लिखिए।"),
        ("Simplify the ratio {a} : {b}.", "अनुपात {a} : {b} को सरल कीजिए।"),
        ("A class has {a} girls and {b} boys. Find the ratio {a}:{b} of girls to boys in simplest form.",
         "एक कक्षा में {a} लड़कियाँ और {b} लड़के हैं। लड़कियों और लड़कों का अनुपात {a}:{b} सरलतम रूप में ज्ञात कीजिए।"),
    ], a=a, b=b)
    steps = [
        tr(lang, f"HCF of {a} and {b} = <calc>hcf({a},{b})</calc>{k}", f"{a} और {b} का म.स. = <calc>hcf({a},{b})</calc>{k}"),
        tr(lang, f"Divide both terms by {k}: {a} ÷ {k} = {C(f'{a}/{k}')}, {b} ÷ {k} = {C(f'{b}/{k}')}",
           f"दोनों पदों को {k} से भाग दें: {a} ÷ {k} = {C(f'{a}/{k}')}, {b} ÷ {k} = {C(f'{b}/{k}')}"),
        tr(lang, f"Simplest form = {a0}:{b0}", f"सरलतम रूप = {a0}:{b0}"),
    ]
    return out(q, steps, f"{a0}:{b0}", {"a": a, "b": b})


@template("divide_in_ratio", "ratio_proportion", "c8p1ch07", "divide_in_ratio", variants=3)
def divide_in_ratio(rng, lang, v):
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    while math.gcd(a, b) != 1:
        a, b = rng.randint(1, 9), rng.randint(1, 9)
    total = (a + b) * rng.randint(5, 200)
    n1, n2 = rng.sample(NAMES, 2)
    q = pick(lang, v, [
        ("Divide ₹{t} between {n1} and {n2} in the ratio {a}:{b}. How much does {n1} get?",
         "₹{t} को {n1} और {n2} में {a}:{b} के अनुपात में बाँटिए। {n1} को कितना मिलता है?"),
        ("{n1} and {n2} share ₹{t} in the ratio {a}:{b}. Find {n1}'s share.",
         "{n1} और {n2} ₹{t} को {a}:{b} के अनुपात में बाँटते हैं। {n1} का हिस्सा ज्ञात कीजिए।"),
        ("Prize money of ₹{t} from a {city} quiz is split between {n1} and {n2} in the ratio {a}:{b}. What is {n1}'s part?",
         "{city} की एक प्रश्नोत्तरी की ₹{t} पुरस्कार राशि {n1} और {n2} में {a}:{b} के अनुपात में बँटती है। {n1} का भाग क्या है?"),
    ], t=total, n1=n1, n2=n2, a=a, b=b, city=rng.choice(CITIES))
    steps = [
        tr(lang, f"Total parts = {a} + {b} = {C(f'{a}+{b}')}", f"कुल भाग = {a} + {b} = {C(f'{a}+{b}')}"),
        tr(lang, f"Value of one part = ₹{total} ÷ {a + b} = ₹{C(f'{total}/{a + b}')}",
           f"एक भाग का मान = ₹{total} ÷ {a + b} = ₹{C(f'{total}/{a + b}')}"),
        tr(lang, f"{n1}'s share = {a} × ₹{total // (a + b)} = ₹{C(f'{a}*{total // (a + b)}')}",
           f"{n1} का हिस्सा = {a} × ₹{total // (a + b)} = ₹{C(f'{a}*{total // (a + b)}')}"),
    ]
    return out(q, steps, money(total * a // (a + b)), {"total": total, "a": a, "b": b, "unit": "₹"})


@template("unitary", "unitary_method", "c8p1ch07", "unitary", variants=3)
def unitary(rng, lang, v):
    ie, ih = rng.choice(ITEMS)
    q1 = rng.randint(2, 15)
    price = rng.randint(3, 120)
    q2 = rng.randint(2, 40)
    while q2 == q1:
        q2 = rng.randint(2, 40)
    c1 = q1 * price
    q = pick(lang, v, [
        ("If {q1} {ie} cost ₹{c1}, what is the cost of {q2} {ie}?", "यदि {q1} {ih} का मूल्य ₹{c1} है, तो {q2} {ih} का मूल्य क्या है?"),
        ("{name} paid ₹{c1} for {q1} {ie} at a shop in {city}. How much will {q2} {ie} cost?",
         "{name} ने {city} की एक दुकान पर {q1} {ih} के लिए ₹{c1} दिए। {q2} {ih} का मूल्य कितना होगा?"),
        ("The cost of {q1} {ie} is ₹{c1}. Using the unitary method, find the cost of {q2} {ie}.",
         "{q1} {ih} का मूल्य ₹{c1} है। ऐकिक विधि से {q2} {ih} का मूल्य ज्ञात कीजिए।"),
    ], q1=q1, q2=q2, c1=c1, ie=ie, ih=ih, name=rng.choice(NAMES), city=rng.choice(CITIES))
    steps = [
        tr(lang, f"Cost of 1 = ₹{c1} ÷ {q1} = ₹{C(f'{c1}/{q1}')}", f"1 का मूल्य = ₹{c1} ÷ {q1} = ₹{C(f'{c1}/{q1}')}"),
        tr(lang, f"Cost of {q2} = {q2} × ₹{price} = ₹{C(f'{q2}*{price}')}", f"{q2} का मूल्य = {q2} × ₹{price} = ₹{C(f'{q2}*{price}')}"),
    ]
    return out(q, steps, money(q2 * price), {"q1": q1, "c1": c1, "q2": q2, "unit": "₹"})


@template("unitary_distance", "unitary_method", "c8p2ch03", "unitary", variants=3)
def unitary_distance(rng, lang, v):
    l1 = rng.randint(2, 12)
    per = rng.choice([12, 14, 15, 16, 18, 20, 22, 25])
    l2 = rng.randint(3, 50)
    d1 = l1 * per
    q = pick(lang, v, [
        ("A car travels {d1} km on {l1} litres of petrol. How far will it travel on {l2} litres?",
         "एक कार {l1} लीटर पेट्रोल में {d1} किमी चलती है। {l2} लीटर में यह कितनी दूर चलेगी?"),
        ("A scooter in {city} covers {d1} km using {l1} litres of petrol. How many km will it cover with {l2} litres?",
         "{city} में एक स्कूटर {l1} लीटर पेट्रोल से {d1} किमी चलता है। {l2} लीटर से यह कितने किमी चलेगा?"),
        ("With {l1} litres of diesel a tractor runs {d1} km. Find the distance it can run on {l2} litres of diesel.",
         "{l1} लीटर डीज़ल में एक ट्रैक्टर {d1} किमी चलता है। {l2} लीटर डीज़ल में यह कितनी दूरी तय कर सकता है?"),
    ], d1=d1, l1=l1, l2=l2, city=rng.choice(CITIES))
    steps = [
        tr(lang, f"Distance on 1 litre = {d1} ÷ {l1} = {C(f'{d1}/{l1}')} km", f"1 लीटर में दूरी = {d1} ÷ {l1} = {C(f'{d1}/{l1}')} किमी"),
        tr(lang, f"Distance on {l2} litres = {l2} × {per} = {C(f'{l2}*{per}')} km",
           f"{l2} लीटर में दूरी = {l2} × {per} = {C(f'{l2}*{per}')} किमी"),
    ]
    return out(q, steps, f"{l2 * per} km", {"q1": l1, "c1": d1, "q2": l2, "unit": "km"})


@template("inverse_proportion", "ratio_proportion", "c8p2ch03", "inverse_unitary", variants=3)
def inverse_proportion(rng, lang, v):
    total = rng.choice([24, 36, 48, 60, 72, 90, 120, 144, 180])
    divs = [d for d in range(2, 31) if total % d == 0]
    w1, w2 = rng.sample(divs, 2)
    d1 = total // w1
    q = pick(lang, v, [
        ("{w1} workers can build a wall in {d1} days. How many days will {w2} workers take to build the same wall?",
         "{w1} मज़दूर एक दीवार {d1} दिनों में बना सकते हैं। {w2} मज़दूर वही दीवार कितने दिनों में बनाएँगे?"),
        ("{w1} farmers harvest a field in {d1} days. In how many days will {w2} farmers harvest it?",
         "{w1} किसान एक खेत की कटाई {d1} दिनों में करते हैं। {w2} किसान इसे कितने दिनों में काटेंगे?"),
        ("Food in a hostel lasts {d1} days for {w1} students. How long will the same food last for {w2} students?",
         "एक छात्रावास में भोजन {w1} छात्रों के लिए {d1} दिन चलता है। वही भोजन {w2} छात्रों के लिए कितने दिन चलेगा?"),
    ], w1=w1, d1=d1, w2=w2)
    steps = [
        tr(lang, "More people means fewer days: this is inverse proportion, so people × days stays the same.",
           "अधिक लोग मतलब कम दिन: यह व्युत्क्रम समानुपात है, इसलिए लोग × दिन समान रहता है।"),
        tr(lang, f"Total work = {w1} × {d1} = {C(f'{w1}*{d1}')}", f"कुल कार्य = {w1} × {d1} = {C(f'{w1}*{d1}')}"),
        tr(lang, f"Days for {w2} = {total} ÷ {w2} = {C(f'{total}/{w2}')} days", f"{w2} के लिए दिन = {total} ÷ {w2} = {C(f'{total}/{w2}')} दिन"),
    ]
    return out(q, steps, tr(lang, f"{total // w2} days", f"{total // w2} दिन"), {"w1": w1, "d1": d1, "w2": w2})


# ---------------------------------------------------------------- percentages (Fractions in Disguise)
@template("percent_of", "percentages", "c8p2ch01", "percent_of", variants=3, parseable=True)
def percent_of(rng, lang, v):
    pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 80, 90, 120, 150])
    n = rng.randint(1, 60) * 20
    q = pick(lang, v, [
        ("What is {p}% of {n}?", "{n} का {p}% क्या है?"),
        ("Find {p}% of {n}.", "{n} का {p}% ज्ञात कीजिए।"),
        ("Calculate {p}% of {n}.", "{n} का {p}% परिकलित कीजिए।"),
    ], p=pct, n=n)
    res = Fraction(pct * n, 100)
    steps = [
        tr(lang, f"{pct}% means {pct}/100.", f"{pct}% का अर्थ है {pct}/100।"),
        f"{pct}/100 × {n} = <calc>{pct}*{n}</calc>{pct * n}/100 = {C(f'{pct * n}/100.0')}",
    ]
    return out(q, steps, D(res), {"pct": pct, "n": n})


@template("percent_change", "percentages", "c8p2ch01", "percent_change", variants=3)
def percent_change(rng, lang, v):
    old = rng.choice([20, 25, 40, 50, 80, 100, 120, 125, 200, 250, 400, 500])
    pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
    inc = rng.random() < 0.5
    new = old + old * pct // 100 if inc else old - old * pct // 100
    if (old * pct) % 100:
        new = old + 10 if inc else old - 10
    ch = abs(new - old)
    q = pick(lang, v, [
        ("The price of a kg of tomatoes changed from ₹{o} to ₹{n}. Find the percentage {w}.",
         "एक किलो टमाटर का दाम ₹{o} से ₹{n} हो गया। प्रतिशत {wh} ज्ञात कीजिए।"),
        ("The number of students in a school changed from {o} to {n}. What is the percentage {w}?",
         "एक स्कूल में छात्रों की संख्या {o} से {n} हो गई। प्रतिशत {wh} क्या है?"),
        ("A village in {city} district had {o} trees. Now it has {n}. Find the percent {w} in the number of trees.",
         "{city} ज़िले के एक गाँव में {o} पेड़ थे। अब {n} हैं। पेड़ों की संख्या में प्रतिशत {wh} ज्ञात कीजिए।"),
    ], o=old, n=new, w="increase" if inc else "decrease", wh="वृद्धि" if inc else "कमी", city=rng.choice(CITIES))
    res = Fraction(ch * 100, old)
    steps = [
        tr(lang, f"{'Increase' if inc else 'Decrease'} = {max(old, new)} − {min(old, new)} = {C(f'{max(old, new)}-{min(old, new)}')}",
           f"{'वृद्धि' if inc else 'कमी'} = {max(old, new)} − {min(old, new)} = {C(f'{max(old, new)}-{min(old, new)}')}"),
        tr(lang, f"Percentage = ({ch} ÷ {old}) × 100 = {C(f'{ch}*100/{old}.0')}%",
           f"प्रतिशत = ({ch} ÷ {old}) × 100 = {C(f'{ch}*100/{old}.0')}%"),
    ]
    # The question names the direction, so the answer is the size of the change.
    return out(q, steps, f"{D(res)}%", {"old": old, "new": new}, qtype="percent_change_abs")


@template("profit_loss", "profit_loss", "c8p2ch01", "profit_loss_percent", variants=3)
def profit_loss(rng, lang, v):
    cp = rng.choice([50, 80, 100, 120, 150, 200, 240, 250, 300, 400, 500, 600, 750, 800, 1000, 1200])
    pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 40])
    while (cp * pct) % 100:
        pct = rng.choice([10, 20, 25, 50])
    profit = rng.random() < 0.6
    sp = cp + cp * pct // 100 if profit else cp - cp * pct // 100
    ie, ih = rng.choice([("a cycle", "एक साइकिल"), ("a cricket bat", "एक क्रिकेट बल्ला"), ("a school bag", "एक स्कूल बैग"),
                         ("a saree", "एक साड़ी"), ("a fan", "एक पंखा"), ("a pressure cooker", "एक प्रेशर कुकर")])
    w, wh = ("profit", "लाभ") if profit else ("loss", "हानि")
    q = pick(lang, v, [
        ("A shopkeeper buys {ie} for ₹{cp} and sells it for ₹{sp}. Find the {w} percent.",
         "एक दुकानदार {ih} ₹{cp} में खरीदकर ₹{sp} में बेचता है। {wh} प्रतिशत ज्ञात कीजिए।"),
        ("{name} bought {ie} for ₹{cp} and sold it for ₹{sp}. What is the {w} percentage?",
         "{name} ने {ih} ₹{cp} में खरीदी और ₹{sp} में बेची। {wh} प्रतिशत क्या है?"),
        ("Cost price of {ie} = ₹{cp}, selling price = ₹{sp}. Find the {w} %.",
         "{ih} का क्रय मूल्य = ₹{cp}, विक्रय मूल्य = ₹{sp}। {wh} % ज्ञात कीजिए।"),
    ], ie=ie, ih=ih, cp=cp, sp=sp, w=w, wh=wh, name=rng.choice(NAMES))
    amt = abs(sp - cp)
    steps = [
        tr(lang, f"{w.capitalize()} = {max(cp, sp)} − {min(cp, sp)} = ₹{C(f'{max(cp, sp)}-{min(cp, sp)}')}",
           f"{wh} = {max(cp, sp)} − {min(cp, sp)} = ₹{C(f'{max(cp, sp)}-{min(cp, sp)}')}"),
        tr(lang, f"{w.capitalize()} % = ({amt} ÷ {cp}) × 100 = {C(f'{amt}*100/{cp}.0')}%",
           f"{wh} % = ({amt} ÷ {cp}) × 100 = {C(f'{amt}*100/{cp}.0')}%"),
    ]
    return out(q, steps, f"{D(Fraction(amt * 100, cp))}%", {"cp": cp, "sp": sp})


@template("discount", "percentages", "c8p2ch01", "discount_price", variants=3)
def discount(rng, lang, v):
    mp = rng.randint(4, 120) * 50
    pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
    q = pick(lang, v, [
        ("A dress is marked at ₹{mp}. The shop gives a {p}% discount. Find the selling price.",
         "एक पोशाक पर ₹{mp} अंकित है। दुकान {p}% छूट देती है। विक्रय मूल्य ज्ञात कीजिए।"),
        ("During Diwali sale, a TV marked ₹{mp} is sold at {p}% off. What is the sale price?",
         "दिवाली सेल में ₹{mp} अंकित मूल्य वाला टीवी {p}% छूट पर बिकता है। बिक्री मूल्य क्या है?"),
        ("Marked price of a pair of shoes is ₹{mp} and the discount is {p}%. How much does {name} pay?",
         "जूतों की एक जोड़ी का अंकित मूल्य ₹{mp} है और छूट {p}% है। {name} कितना भुगतान करता है?"),
    ], mp=mp, p=pct, name=rng.choice(NAMES))
    dsc = Fraction(mp * pct, 100)
    steps = [
        tr(lang, f"Discount = {pct}% of ₹{mp} = {pct}/100 × {mp} = ₹{C(f'{pct}*{mp}/100.0')}",
           f"छूट = ₹{mp} का {pct}% = {pct}/100 × {mp} = ₹{C(f'{pct}*{mp}/100.0')}"),
        tr(lang, f"Selling price = ₹{mp} − ₹{D(dsc)} = ₹{C(f'{mp}-{D(dsc)}')}",
           f"विक्रय मूल्य = ₹{mp} − ₹{D(dsc)} = ₹{C(f'{mp}-{D(dsc)}')}"),
    ]
    return out(q, steps, money(mp - dsc), {"mp": mp, "pct": pct})


@template("simple_interest", "simple_interest", "c8p2ch01", "simple_interest", variants=3, parseable=True)
def simple_interest(rng, lang, v):
    p = rng.randint(5, 200) * 100
    r = rng.choice([4, 5, 6, 7, 8, 9, 10, 12, 15])
    t = rng.randint(1, 6)
    q = pick(lang, v, [
        ("Find the simple interest on ₹{p} at {r}% per annum for {t} years.",
         "₹{p} पर {r}% वार्षिक दर से {t} वर्ष का साधारण ब्याज ज्ञात कीजिए।"),
        ("What is the simple interest on ₹{p} for {t} years at {r}% per year?",
         "₹{p} पर {t} वर्ष के लिए {r}% प्रति वर्ष की दर से साधारण ब्याज क्या है?"),
        ("{name} deposits ₹{p} in a bank at {r}% per annum simple interest. How much simple interest will {name} earn in {t} years?",
         "{name} एक बैंक में ₹{p} {r}% वार्षिक साधारण ब्याज पर जमा करती है। {t} वर्ष में उसे कितना साधारण ब्याज मिलेगा?"),
    ], p=p, r=r, t=t, name=rng.choice(NAMES))
    steps = [
        tr(lang, "Simple Interest = (P × R × T) ÷ 100", "साधारण ब्याज = (मूलधन × दर × समय) ÷ 100"),
        f"= ({p} × {r} × {t}) ÷ 100 = <calc>{p}*{r}*{t}</calc>{p * r * t} ÷ 100",
        f"= ₹{C(f'{p * r * t}/100')}",
    ]
    return out(q, steps, money(Fraction(p * r * t, 100)), {"p": p, "r": r, "t": t})
