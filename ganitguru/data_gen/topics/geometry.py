"""Perimeter/area, angles, triangles, quadrilaterals, Baudhayana-Pythagoras."""
from __future__ import annotations

import math

from ..base import C, CITIES, NAMES, money, out, pick, template, tr

UNITS = [("cm", "सेमी"), ("m", "मी")]


def _u(rng):
    return rng.choice(UNITS)


# ---------------------------------------------------------------- perimeter & area (Class 6)
@template("rect_perimeter", "perimeter", "c6p1ch06", "perimeter_rect", variants=3, parseable=True)
def rect_perimeter(rng, lang, v):
    l, b = rng.randint(3, 60), rng.randint(2, 40)
    if l < b:
        l, b = b, l
    ue, uh = _u(rng)
    q = pick(lang, v, [
        ("Find the perimeter of a rectangle with length {l} {ue} and breadth {b} {ue}.",
         "एक आयत का परिमाप ज्ञात कीजिए जिसकी लंबाई {l} {uh} और चौड़ाई {b} {uh} है।"),
        ("A rectangle has length {l} {ue} and breadth {b} {ue}. What is its perimeter?",
         "एक आयत की लंबाई {l} {uh} और चौड़ाई {b} {uh} है। इसका परिमाप क्या है?"),
        ("What is the perimeter of a rectangular garden whose length is {l} {ue} and breadth is {b} {ue}?",
         "एक आयताकार बगीचे का परिमाप क्या है जिसकी लंबाई {l} {uh} और चौड़ाई {b} {uh} है?"),
    ], l=l, b=b, ue=ue, uh=uh)
    u = tr(lang, ue, uh)
    steps = [
        tr(lang, "Perimeter of a rectangle = 2 × (length + breadth)", "आयत का परिमाप = 2 × (लंबाई + चौड़ाई)"),
        f"= 2 × ({l} + {b}) = 2 × <calc>{l}+{b}</calc>{l + b}",
        f"= {C(f'2*{l + b}')} {u}",
    ]
    return out(q, steps, f"{2 * (l + b)} {ue}", {"l": l, "b": b, "unit": ue})


@template("rect_area", "area", "c6p1ch06", "area_rect", variants=3, parseable=True)
def rect_area(rng, lang, v):
    l, b = rng.randint(3, 60), rng.randint(2, 40)
    if l < b:
        l, b = b, l
    ue, uh = _u(rng)
    q = pick(lang, v, [
        ("Find the area of a rectangle with length {l} {ue} and breadth {b} {ue}.",
         "एक आयत का क्षेत्रफल ज्ञात कीजिए जिसकी लंबाई {l} {uh} और चौड़ाई {b} {uh} है।"),
        ("A rectangle has length {l} {ue} and breadth {b} {ue}. What is its area?",
         "एक आयत की लंबाई {l} {uh} और चौड़ाई {b} {uh} है। इसका क्षेत्रफल क्या है?"),
        ("What is the area of a rectangular floor whose length is {l} {ue} and breadth is {b} {ue}?",
         "एक आयताकार फ़र्श का क्षेत्रफल क्या है जिसकी लंबाई {l} {uh} और चौड़ाई {b} {uh} है?"),
    ], l=l, b=b, ue=ue, uh=uh)
    steps = [
        tr(lang, "Area of a rectangle = length × breadth", "आयत का क्षेत्रफल = लंबाई × चौड़ाई"),
        f"= {l} × {b} = {C(f'{l}*{b}')} {ue}²",
    ]
    return out(q, steps, f"{l * b} {ue}²", {"l": l, "b": b, "unit": ue})


@template("square_pa", "area", "c6p1ch06", "area_square", variants=3, parseable=True)
def square_pa(rng, lang, v):
    s = rng.randint(2, 50)
    ue, uh = _u(rng)
    per = rng.random() < 0.5
    what_en, what_hi = ("perimeter", "परिमाप") if per else ("area", "क्षेत्रफल")
    q = pick(lang, v, [
        ("Find the {w} of a square with side {s} {ue}.", "{s} {uh} भुजा वाले वर्ग का {wh} ज्ञात कीजिए।"),
        ("A square has side {s} {ue}. What is its {w}?", "एक वर्ग की भुजा {s} {uh} है। इसका {wh} क्या है?"),
        ("What is the {w} of a square tile of side {s} {ue}?", "{s} {uh} भुजा वाली वर्गाकार टाइल का {wh} क्या है?"),
    ], w=what_en, wh=what_hi, s=s, ue=ue, uh=uh)
    if per:
        steps = [tr(lang, "Perimeter of a square = 4 × side", "वर्ग का परिमाप = 4 × भुजा"), f"= 4 × {s} = {C(f'4*{s}')} {ue}"]
        return out(q, steps, f"{4 * s} {ue}", {"s": s, "unit": ue}, qtype="perimeter_square")
    steps = [tr(lang, "Area of a square = side × side", "वर्ग का क्षेत्रफल = भुजा × भुजा"), f"= {s} × {s} = {C(f'{s}*{s}')} {ue}²"]
    return out(q, steps, f"{s * s} {ue}²", {"s": s, "unit": ue})


@template("fencing_cost", "perimeter", "c6p1ch06", "fencing_cost", variants=3)
def fencing_cost(rng, lang, v):
    l, b, rate = rng.randint(10, 80), rng.randint(5, 50), rng.choice([5, 8, 10, 12, 15, 20, 25, 30, 40, 50])
    q = pick(lang, v, [
        ("A rectangular park is {l} m long and {b} m wide. Find the cost of fencing it at ₹{r} per metre.",
         "एक आयताकार पार्क {l} मी लंबा और {b} मी चौड़ा है। ₹{r} प्रति मीटर की दर से इसकी बाड़ लगाने का खर्च ज्ञात कीजिए।"),
        ("{name}'s farm in {city} is a rectangle of length {l} m and breadth {b} m. Wire costs ₹{r} per metre. How much "
         "will it cost to put one round of wire around the farm?",
         "{city} में {name} का खेत {l} मी लंबा और {b} मी चौड़ा आयत है। तार ₹{r} प्रति मीटर है। खेत के चारों ओर एक चक्कर तार "
         "लगाने में कितना खर्च होगा?"),
        ("The school playground is {l} m by {b} m. Painting a border line around it costs ₹{r} per metre. Find the total cost.",
         "स्कूल का मैदान {l} मी × {b} मी है। इसके चारों ओर सीमा रेखा रंगने का खर्च ₹{r} प्रति मीटर है। कुल खर्च ज्ञात कीजिए।"),
    ], l=l, b=b, r=rate, name=rng.choice(NAMES), city=rng.choice(CITIES))
    p = 2 * (l + b)
    steps = [
        tr(lang, f"Length of fence = perimeter = 2 × ({l} + {b}) = {C(f'2*({l}+{b})')} m",
           f"बाड़ की लंबाई = परिमाप = 2 × ({l} + {b}) = {C(f'2*({l}+{b})')} मी"),
        tr(lang, f"Cost = {p} × ₹{rate} = ₹{C(f'{p}*{rate}')}", f"खर्च = {p} × ₹{rate} = ₹{C(f'{p}*{rate}')}"),
    ]
    return out(q, steps, money(p * rate), {"l": l, "b": b, "rate": rate})


@template("rect_missing_side", "area", "c6p1ch06", "rect_missing_side", variants=3)
def rect_missing_side(rng, lang, v):
    l, b = rng.randint(3, 40), rng.randint(2, 30)
    ue, uh = _u(rng)
    q = pick(lang, v, [
        ("The area of a rectangle is {a} {ue}² and its length is {l} {ue}. Find its breadth.",
         "एक आयत का क्षेत्रफल {a} वर्ग {uh} है और इसकी लंबाई {l} {uh} है। इसकी चौड़ाई ज्ञात कीजिए।"),
        ("A rectangular sheet has area {a} {ue}². If its length is {l} {ue}, what is its breadth?",
         "एक आयताकार शीट का क्षेत्रफल {a} वर्ग {uh} है। यदि इसकी लंबाई {l} {uh} है, तो चौड़ाई क्या है?"),
        ("{name}'s rectangular rangoli covers {a} {ue}². One side is {l} {ue}. How long is the other side?",
         "{name} की आयताकार रंगोली {a} वर्ग {uh} में बनी है। एक भुजा {l} {uh} है। दूसरी भुजा कितनी लंबी है?"),
    ], a=l * b, l=l, ue=ue, uh=uh, name=rng.choice(NAMES))
    steps = [
        tr(lang, "Area = length × breadth, so breadth = area ÷ length", "क्षेत्रफल = लंबाई × चौड़ाई, इसलिए चौड़ाई = क्षेत्रफल ÷ लंबाई"),
        f"= {l * b} ÷ {l} = {C(f'{l * b}/{l}')} {tr(lang, ue, uh)}",
    ]
    return out(q, steps, f"{b} {ue}", {"area": l * b, "l": l, "unit": ue})


# ---------------------------------------------------------------- area (Class 8 Part 2 'Area')
@template("area_tri_par_trap", "area", "c8p2ch07", "area_triangle", variants=3)
def area_shapes(rng, lang, v):
    ue, uh = _u(rng)
    shape = rng.choice(["triangle", "parallelogram", "trapezium"])
    if shape == "triangle":
        b, h = rng.randint(3, 40), rng.randint(2, 30)
        if (b * h) % 2:
            b += 1
        q = pick(lang, v, [
            ("Find the area of a triangle with base {b} {ue} and height {h} {ue}.",
             "आधार {b} {uh} और ऊँचाई {h} {uh} वाले त्रिभुज का क्षेत्रफल ज्ञात कीजिए।"),
            ("A triangle has base {b} {ue} and height {h} {ue}. What is its area?",
             "एक त्रिभुज का आधार {b} {uh} और ऊँचाई {h} {uh} है। इसका क्षेत्रफल क्या है?"),
            ("A triangular flag has a base of {b} {ue} and a height of {h} {ue}. How much cloth is in it?",
             "एक त्रिभुजाकार झंडे का आधार {b} {uh} और ऊँचाई {h} {uh} है। इसमें कितना कपड़ा है?"),
        ], b=b, h=h, ue=ue, uh=uh)
        steps = [tr(lang, "Area of a triangle = ½ × base × height", "त्रिभुज का क्षेत्रफल = ½ × आधार × ऊँचाई"),
                 f"= ½ × {b} × {h} = {C(f'{b}*{h}/2')} {ue}²"]
        return out(q, steps, f"{b * h // 2} {ue}²", {"b": b, "h": h, "unit": ue}, qtype="area_triangle")
    if shape == "parallelogram":
        b, h = rng.randint(3, 40), rng.randint(2, 30)
        q = pick(lang, v, [
            ("Find the area of a parallelogram with base {b} {ue} and height {h} {ue}.",
             "आधार {b} {uh} और ऊँचाई {h} {uh} वाले समांतर चतुर्भुज का क्षेत्रफल ज्ञात कीजिए।"),
            ("A parallelogram has base {b} {ue} and height {h} {ue}. What is its area?",
             "एक समांतर चतुर्भुज का आधार {b} {uh} और ऊँचाई {h} {uh} है। इसका क्षेत्रफल क्या है?"),
            ("A parallelogram-shaped plot has base {b} {ue} and perpendicular height {h} {ue}. Find its area.",
             "समांतर चतुर्भुज आकार के एक भूखंड का आधार {b} {uh} और लंबवत ऊँचाई {h} {uh} है। इसका क्षेत्रफल ज्ञात कीजिए।"),
        ], b=b, h=h, ue=ue, uh=uh)
        steps = [tr(lang, "Area of a parallelogram = base × height", "समांतर चतुर्भुज का क्षेत्रफल = आधार × ऊँचाई"),
                 f"= {b} × {h} = {C(f'{b}*{h}')} {ue}²"]
        return out(q, steps, f"{b * h} {ue}²", {"b": b, "h": h, "unit": ue}, qtype="area_parallelogram")
    a, b, h = rng.randint(3, 30), rng.randint(3, 30), rng.randint(2, 20)
    if ((a + b) * h) % 2:
        h += 1
    q = pick(lang, v, [
        ("The parallel sides of a trapezium are {a} {ue} and {b} {ue}, and the distance between them is {h} {ue}. "
         "Find its area.",
         "एक समलंब की समांतर भुजाएँ {a} {uh} और {b} {uh} हैं, और उनके बीच की दूरी {h} {uh} है। इसका क्षेत्रफल ज्ञात कीजिए।"),
        ("Find the area of a trapezium with parallel sides {a} {ue} and {b} {ue} and height {h} {ue}.",
         "समांतर भुजाओं {a} {uh} और {b} {uh} तथा ऊँचाई {h} {uh} वाले समलंब का क्षेत्रफल ज्ञात कीजिए।"),
        ("A field is shaped like a trapezium. Its parallel sides measure {a} {ue} and {b} {ue}; the height is {h} {ue}. "
         "What is the area of the field?",
         "एक खेत समलंब के आकार का है। इसकी समांतर भुजाएँ {a} {uh} और {b} {uh} हैं; ऊँचाई {h} {uh} है। खेत का क्षेत्रफल क्या है?"),
    ], a=a, b=b, h=h, ue=ue, uh=uh)
    steps = [tr(lang, "Area of a trapezium = ½ × (sum of parallel sides) × height",
                "समलंब का क्षेत्रफल = ½ × (समांतर भुजाओं का योग) × ऊँचाई"),
             f"= ½ × ({a} + {b}) × {h} = ½ × <calc>{a}+{b}</calc>{a + b} × {h}",
             f"= {C(f'{a + b}*{h}/2')} {ue}²"]
    return out(q, steps, f"{(a + b) * h // 2} {ue}²", {"a": a, "b": b, "h": h, "unit": ue}, qtype="area_trapezium")


# ---------------------------------------------------------------- angles
@template("comp_supp", "angles", "c6p1ch02", "complement", variants=3, parseable=True)
def comp_supp(rng, lang, v):
    comp = rng.random() < 0.5
    x = rng.randint(1, 89) if comp else rng.randint(1, 179)
    tot = 90 if comp else 180
    w, wh = ("complement", "पूरक कोण") if comp else ("supplement", "संपूरक कोण")
    q = pick(lang, v, [
        ("Find the {w} of {x}°.", "{x}° का {wh} ज्ञात कीजिए।"),
        ("What is the {w} of an angle of {x}°?", "{x}° के कोण का {wh} क्या है?"),
        ("An angle measures {x}°. Find the measure of its {w}.", "एक कोण {x}° का है। इसके {wh} की माप ज्ञात कीजिए।"),
    ], w=w, wh=wh, x=x)
    steps = [
        tr(lang, f"Two angles are {'complementary' if comp else 'supplementary'} if they add up to {tot}°.",
           f"दो कोण {'पूरक' if comp else 'संपूरक'} होते हैं यदि उनका योग {tot}° हो।"),
        tr(lang, f"{w.capitalize()} = {tot}° − {x}° = {C(f'{tot}-{x}')}°", f"{wh} = {tot}° − {x}° = {C(f'{tot}-{x}')}°"),
    ]
    return out(q, steps, f"{tot - x}°", {"angle": x}, qtype="complement" if comp else "supplement")


@template("lines_angles", "parallel_lines", "c7p1ch05", "supplement", variants=3)
def lines_angles(rng, lang, v):
    x = rng.randint(20, 160)
    kind = rng.choice(["linear", "vertical", "corresponding", "cointerior"])
    if kind == "linear":
        q = pick(lang, v, [
            ("Two angles form a linear pair. One of them is {x}°. Find the other.",
             "दो कोण एक रैखिक युग्म बनाते हैं। उनमें से एक {x}° है। दूसरा ज्ञात कीजिए।"),
            ("A ray stands on a line making an angle of {x}° on one side. What is the angle on the other side?",
             "एक किरण एक रेखा पर खड़ी है और एक ओर {x}° का कोण बनाती है। दूसरी ओर का कोण क्या है?"),
            ("Angles p and q are a linear pair and p = {x}°. Find q.", "कोण p और q एक रैखिक युग्म हैं और p = {x}° है। q ज्ञात कीजिए।"),
        ], x=x)
        steps = [tr(lang, "Angles in a linear pair add up to 180°.", "रैखिक युग्म के कोणों का योग 180° होता है।"),
                 tr(lang, f"Other angle = 180° − {x}° = {C(f'180-{x}')}°", f"दूसरा कोण = 180° − {x}° = {C(f'180-{x}')}°")]
        return out(q, steps, f"{180 - x}°", {"angle": x}, qtype="supplement")
    if kind == "vertical":
        q = pick(lang, v, [
            ("Two lines intersect. One angle formed is {x}°. Find the angle vertically opposite to it.",
             "दो रेखाएँ प्रतिच्छेद करती हैं। बना एक कोण {x}° है। इसका शीर्षाभिमुख कोण ज्ञात कीजिए।"),
            ("Two straight roads cross each other. One angle is {x}°. What is the vertically opposite angle?",
             "दो सीधी सड़कें एक-दूसरे को काटती हैं। एक कोण {x}° है। शीर्षाभिमुख कोण क्या है?"),
            ("At the crossing of two lines, ∠1 = {x}°. Find ∠3, which is vertically opposite to ∠1.",
             "दो रेखाओं के प्रतिच्छेद पर ∠1 = {x}° है। ∠3 ज्ञात कीजिए, जो ∠1 का शीर्षाभिमुख है।"),
        ], x=x)
        steps = [tr(lang, "Vertically opposite angles are equal.", "शीर्षाभिमुख कोण बराबर होते हैं।"),
                 tr(lang, f"So the angle = {x}°", f"अतः कोण = {x}°")]
        return out(q, steps, f"{x}°", {"angle": x}, qtype="vertically_opposite")
    if kind == "corresponding":
        q = pick(lang, v, [
            ("Two parallel lines are cut by a transversal. One angle is {x}°. Find its corresponding angle.",
             "दो समांतर रेखाओं को एक तिर्यक रेखा काटती है। एक कोण {x}° है। इसका संगत कोण ज्ञात कीजिए।"),
            ("The rails of a track are parallel and a straight path crosses them making {x}° with one rail. What is the "
             "corresponding angle at the other rail?",
             "पटरी की रेलें समांतर हैं और एक सीधा रास्ता उन्हें एक रेल के साथ {x}° बनाते हुए काटता है। दूसरी रेल पर संगत कोण क्या है?"),
            ("l ∥ m and t is a transversal. If one angle at l is {x}°, find the corresponding angle at m.",
             "l ∥ m और t एक तिर्यक रेखा है। यदि l पर एक कोण {x}° है, तो m पर संगत कोण ज्ञात कीजिए।"),
        ], x=x)
        steps = [tr(lang, "When a transversal cuts parallel lines, corresponding angles are equal.",
                    "जब तिर्यक रेखा समांतर रेखाओं को काटती है, तो संगत कोण बराबर होते हैं।"),
                 tr(lang, f"So the corresponding angle = {x}°", f"अतः संगत कोण = {x}°")]
        return out(q, steps, f"{x}°", {"angle": x}, qtype="vertically_opposite")
    q = pick(lang, v, [
        ("Two parallel lines are cut by a transversal. One interior angle is {x}°. Find the interior angle on the "
         "same side of the transversal.",
         "दो समांतर रेखाओं को एक तिर्यक रेखा काटती है। एक अंतःकोण {x}° है। तिर्यक रेखा के उसी ओर का अंतःकोण ज्ञात कीजिए।"),
        ("l ∥ m. A transversal makes an interior angle of {x}° with l. Find the co-interior angle at m.",
         "l ∥ m. एक तिर्यक रेखा l के साथ {x}° का अंतःकोण बनाती है। m पर सह-अंतःकोण ज्ञात कीजिए।"),
        ("On a ladder, the rungs are parallel. A side rail makes {x}° with one rung on the inside. What is the "
         "inside angle it makes with the next rung on the same side?",
         "सीढ़ी के डंडे समांतर हैं। एक किनारे की छड़ एक डंडे के साथ अंदर की ओर {x}° बनाती है। उसी ओर अगले डंडे के साथ "
         "अंदर का कोण क्या है?"),
    ], x=x)
    steps = [tr(lang, "Interior angles on the same side of a transversal add up to 180°.",
                "तिर्यक रेखा के एक ही ओर के अंतःकोणों का योग 180° होता है।"),
             tr(lang, f"Required angle = 180° − {x}° = {C(f'180-{x}')}°", f"अभीष्ट कोण = 180° − {x}° = {C(f'180-{x}')}°")]
    return out(q, steps, f"{180 - x}°", {"angle": x}, qtype="supplement")


@template("triangle_angle", "triangles", "c7p1ch07", "triangle_third_angle", variants=3, parseable=True)
def triangle_angle(rng, lang, v):
    a = rng.randint(20, 120)
    b = rng.randint(10, 170 - a)
    q = pick(lang, v, [
        ("Two angles of a triangle are {a}° and {b}°. Find the third angle.",
         "एक त्रिभुज के दो कोण {a}° और {b}° हैं। तीसरा कोण ज्ञात कीजिए।"),
        ("In triangle ABC, ∠A = {a}° and ∠B = {b}°. Find ∠C. (Hint: two angles of a triangle are {a}° and {b}°.)",
         "त्रिभुज ABC में ∠A = {a}° और ∠B = {b}° है। ∠C ज्ञात कीजिए।"),
        ("A triangular sign board has two angles of {a}° and {b}°. What is its third angle?",
         "एक त्रिभुजाकार सूचना पट्ट के दो कोण {a}° और {b}° हैं। इसका तीसरा कोण क्या है?"),
    ], a=a, b=b)
    steps = [
        tr(lang, "The angles of a triangle add up to 180°.", "त्रिभुज के कोणों का योग 180° होता है।"),
        tr(lang, f"Sum of the two angles = {a}° + {b}° = {C(f'{a}+{b}')}°", f"दो कोणों का योग = {a}° + {b}° = {C(f'{a}+{b}')}°"),
        tr(lang, f"Third angle = 180° − {a + b}° = {C(f'180-{a + b}')}°", f"तीसरा कोण = 180° − {a + b}° = {C(f'180-{a + b}')}°"),
    ]
    return out(q, steps, f"{180 - a - b}°", {"a": a, "b": b})


@template("quad_angle", "quadrilaterals", "c8p1ch04", "quadrilateral_fourth_angle", variants=3)
def quad_angle(rng, lang, v):
    while True:
        angs = [rng.randint(50, 140) for _ in range(3)]
        if 20 <= 360 - sum(angs) <= 170:
            break
    a, b, c = angs
    q = pick(lang, v, [
        ("Three angles of a quadrilateral are {a}°, {b}° and {c}°. Find the fourth angle.",
         "एक चतुर्भुज के तीन कोण {a}°, {b}° और {c}° हैं। चौथा कोण ज्ञात कीजिए।"),
        ("In quadrilateral PQRS, ∠P = {a}°, ∠Q = {b}° and ∠R = {c}°. Find ∠S.",
         "चतुर्भुज PQRS में ∠P = {a}°, ∠Q = {b}° और ∠R = {c}° है। ∠S ज्ञात कीजिए।"),
        ("A kite-shaped frame has angles {a}°, {b}°, {c}° and one unknown angle. Find the unknown angle.",
         "पतंग के आकार के एक ढाँचे के कोण {a}°, {b}°, {c}° और एक अज्ञात कोण हैं। अज्ञात कोण ज्ञात कीजिए।"),
    ], a=a, b=b, c=c)
    steps = [
        tr(lang, "The angles of a quadrilateral add up to 360°.", "चतुर्भुज के कोणों का योग 360° होता है।"),
        tr(lang, f"Sum of the known angles = {a}° + {b}° + {c}° = {C(f'{a}+{b}+{c}')}°",
           f"ज्ञात कोणों का योग = {a}° + {b}° + {c}° = {C(f'{a}+{b}+{c}')}°"),
        tr(lang, f"Fourth angle = 360° − {a + b + c}° = {C(f'360-{a + b + c}')}°",
           f"चौथा कोण = 360° − {a + b + c}° = {C(f'360-{a + b + c}')}°"),
    ]
    return out(q, steps, f"{360 - a - b - c}°", {"angles": angs})


# ---------------------------------------------------------------- Baudhayana-Pythagoras
# all primitive Pythagorean triples with hypotenuse <= 100 (Euclid's formula)
TRIPLES = sorted({tuple(sorted((m * m - n * n, 2 * m * n))) + (m * m + n * n,)
                  for m in range(2, 11) for n in range(1, m)
                  if (m - n) % 2 == 1 and math.gcd(m, n) == 1 and m * m + n * n <= 100})


@template("pythagoras", "pythagoras", "c8p2ch02", "hypotenuse", variants=3, parseable=True)
def pythagoras(rng, lang, v):
    a0, b0, c0 = rng.choice(TRIPLES)
    k = rng.randint(1, max(1, 150 // c0))
    a, b, c = a0 * k, b0 * k, c0 * k
    ue, uh = _u(rng)
    if rng.random() < 0.6:
        q = pick(lang, v, [
            ("Find the hypotenuse of a right-angled triangle whose legs are {a} {ue} and {b} {ue}.",
             "एक समकोण त्रिभुज का कर्ण ज्ञात कीजिए जिसकी दो भुजाएँ {a} {uh} और {b} {uh} हैं।"),
            ("In a right triangle the two shorter sides are {a} {ue} and {b} {ue}. Find the hypotenuse.",
             "एक समकोण त्रिभुज की दो छोटी भुजाएँ {a} {uh} और {b} {uh} हैं। कर्ण ज्ञात कीजिए।"),
            ("A ladder's foot is {a} {ue} from a wall and it reaches {b} {ue} up the wall. How long is the ladder? "
             "(Find the hypotenuse.)",
             "एक सीढ़ी का निचला सिरा दीवार से {a} {uh} दूर है और यह दीवार पर {b} {uh} ऊँचाई तक पहुँचती है। सीढ़ी कितनी लंबी है?"),
        ], a=a, b=b, ue=ue, uh=uh)
        steps = [
            tr(lang, "By the Baudhayana-Pythagoras theorem: hypotenuse² = leg₁² + leg₂²",
               "बौधायन-पाइथागोरस प्रमेय से: कर्ण² = भुजा₁² + भुजा₂²"),
            f"= {a}² + {b}² = <calc>{a}**2</calc>{a * a} + <calc>{b}**2</calc>{b * b} = <calc>{a * a}+{b * b}</calc>{c * c}",
            tr(lang, f"Hypotenuse = √{c * c} = {C(f'sqrt({c * c})')} {ue}", f"कर्ण = √{c * c} = {C(f'sqrt({c * c})')} {uh}"),
        ]
        return out(q, steps, f"{c} {ue}", {"a": a, "b": b, "unit": ue})
    q = pick(lang, v, [
        ("The hypotenuse of a right triangle is {c} {ue} and one side is {a} {ue}. Find the other side.",
         "एक समकोण त्रिभुज का कर्ण {c} {uh} और एक भुजा {a} {uh} है। दूसरी भुजा ज्ञात कीजिए।"),
        ("In a right-angled triangle, the hypotenuse is {c} {ue} and one leg is {a} {ue}. What is the other leg?",
         "एक समकोण त्रिभुज में कर्ण {c} {uh} और एक भुजा {a} {uh} है। दूसरी भुजा क्या है?"),
        ("A {c} {ue} long ladder leans on a wall. Its foot is {a} {ue} from the wall. How high up the wall does it reach?",
         "{c} {uh} लंबी सीढ़ी एक दीवार से टिकी है। इसका निचला सिरा दीवार से {a} {uh} दूर है। यह दीवार पर कितनी ऊँचाई तक पहुँचती है?"),
    ], a=a, c=c, ue=ue, uh=uh)
    steps = [
        tr(lang, "By the Baudhayana-Pythagoras theorem: other side² = hypotenuse² − known side²",
           "बौधायन-पाइथागोरस प्रमेय से: दूसरी भुजा² = कर्ण² − ज्ञात भुजा²"),
        f"= {c}² − {a}² = <calc>{c}**2</calc>{c * c} − <calc>{a}**2</calc>{a * a} = <calc>{c * c}-{a * a}</calc>{b * b}",
        tr(lang, f"Other side = √{b * b} = {C(f'sqrt({b * b})')} {ue}", f"दूसरी भुजा = √{b * b} = {C(f'sqrt({b * b})')} {uh}"),
    ]
    return out(q, steps, f"{b} {ue}", {"c": c, "a": a, "unit": ue}, qtype="leg")


@template("is_right_triangle", "pythagoras", "c8p2ch02", "is_right_triangle", variants=3)
def is_right_triangle(rng, lang, v):
    t = rng.choice(TRIPLES)
    k = rng.randint(1, max(1, 120 // t[2]))
    a, b, c = t[0] * k, t[1] * k, t[2] * k
    if rng.random() < 0.5:
        c += rng.choice([-2, -1, 1, 2])
    q = pick(lang, v, [
        ("Can {a} cm, {b} cm and {c} cm be the sides of a right-angled triangle?",
         "क्या {a} सेमी, {b} सेमी और {c} सेमी किसी समकोण त्रिभुज की भुजाएँ हो सकती हैं?"),
        ("Do the lengths {a}, {b} and {c} form a right-angled triangle?",
         "क्या लंबाइयाँ {a}, {b} और {c} एक समकोण त्रिभुज बनाती हैं?"),
        ("A carpenter cuts sticks of {a} cm, {b} cm and {c} cm. Will they make a right-angled triangle?",
         "एक बढ़ई {a} सेमी, {b} सेमी और {c} सेमी की छड़ें काटता है। क्या इनसे समकोण त्रिभुज बनेगा?"),
    ], a=a, b=b, c=c)
    yes = a * a + b * b == c * c
    steps = [
        tr(lang, "Check whether (longest side)² = sum of squares of the other two sides.",
           "जाँचें कि क्या (सबसे लंबी भुजा)² = अन्य दो भुजाओं के वर्गों का योग है।"),
        f"{a}² + {b}² = <calc>{a}**2+{b}**2</calc>{a * a + b * b}",
        f"{c}² = <calc>{c}**2</calc>{c * c}",
        tr(lang, f"{a * a + b * b} {'=' if yes else '≠'} {c * c}, so {'it is' if yes else 'it is not'} a right-angled triangle.",
           f"{a * a + b * b} {'=' if yes else '≠'} {c * c}, अतः यह समकोण त्रिभुज {'है' if yes else 'नहीं है'}।"),
    ]
    return out(q, steps, tr(lang, "Yes" if yes else "No", "हाँ" if yes else "नहीं"), {"a": a, "b": b, "c": c})

