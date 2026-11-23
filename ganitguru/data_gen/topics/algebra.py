"""Squares/cubes/roots, exponents, algebraic expressions, distributive property, linear equations."""
from __future__ import annotations

import sympy as sp

from ganitguru.verifier.safe_eval import to_sympy

from ..base import C, NAMES, out, pick, template, tr


# roots whose prime factors are small enough for a by-hand factor tree
_SQRT_ROOTS = [x for x in range(6, 1000) if max(sp.factorint(x)) <= 23]
_CBRT_ROOTS = [x for x in range(2, 200) if max(sp.factorint(x)) <= 13]


def _pf_steps(n: int, lang: str) -> list[str]:
    f = sp.factorint(n)
    shown = " × ".join(str(p) for p in sorted(f) for _ in range(f[p]))
    return [tr(lang, f"Prime factorisation: {n} = {shown}", f"अभाज्य गुणनखंड: {n} = {shown}")]


# ---------------------------------------------------------------- squares, cubes, roots
@template("square_cube", "squares", "c8p1ch01", "power", variants=3, parseable=True)
def square_cube(rng, lang, v):
    sq = rng.random() < 0.6
    n = rng.randint(11, 999) if sq else rng.randint(4, 99)
    e = 2 if sq else 3
    w, wh = ("square", "वर्ग") if sq else ("cube", "घन")
    q = pick(lang, v, [
        ("Find the {w} of {n}.", "{n} का {wh} ज्ञात कीजिए।"),
        ("What is the {w} of {n}?", "{n} का {wh} क्या है?"),
        ("Calculate the {w} of {n}.", "{n} का {wh} परिकलित कीजिए।"),
    ], w=w, wh=wh, n=n)
    if sq:
        steps = [tr(lang, f"{n}² = {n} × {n}", f"{n}² = {n} × {n}"), f"= {C(f'{n}*{n}')}"]
    else:
        steps = [tr(lang, f"{n}³ = {n} × {n} × {n}", f"{n}³ = {n} × {n} × {n}"),
                 f"{n} × {n} = {C(f'{n}*{n}')}", f"{n * n} × {n} = {C(f'{n * n}*{n}')}"]
    return out(q, steps, str(n**e), {"base": n, "exp": e})


@template("square_root", "roots", "c8p1ch01", "sqrt", variants=3, parseable=True)
def square_root(rng, lang, v):
    r = rng.choice(_SQRT_ROOTS)
    n = r * r
    q = pick(lang, v, [
        ("Find the square root of {n} by prime factorisation.", "अभाज्य गुणनखंड विधि से {n} का वर्गमूल ज्ञात कीजिए।"),
        ("What is the square root of {n}?", "{n} का वर्गमूल क्या है?"),
        ("Find the square root of {n}.", "{n} का वर्गमूल ज्ञात कीजिए।"),
    ], n=n)
    f = sp.factorint(n)
    pairs = [str(p) for p in sorted(f) for _ in range(f[p] // 2)]
    steps = _pf_steps(n, lang) + [
        tr(lang, "Make pairs of equal prime factors and take one from each pair.",
           "समान अभाज्य गुणनखंडों के जोड़े बनाएँ और हर जोड़े से एक लें।"),
        f"√{n} = {' × '.join(pairs)} = {C('*'.join(pairs))}",
    ]
    return out(q, steps, str(r), {"n": n})


@template("cube_root", "roots", "c8p1ch01", "cbrt", variants=3, parseable=True)
def cube_root(rng, lang, v):
    r = rng.choice(_CBRT_ROOTS)
    n = r**3
    q = pick(lang, v, [
        ("Find the cube root of {n} by prime factorisation.", "अभाज्य गुणनखंड विधि से {n} का घनमूल ज्ञात कीजिए।"),
        ("What is the cube root of {n}?", "{n} का घनमूल क्या है?"),
        ("Find the cube root of {n}.", "{n} का घनमूल ज्ञात कीजिए।"),
    ], n=n)
    f = sp.factorint(n)
    triples = [str(p) for p in sorted(f) for _ in range(f[p] // 3)]
    steps = _pf_steps(n, lang) + [
        tr(lang, "Make groups of three equal prime factors and take one from each group.",
           "तीन-तीन समान अभाज्य गुणनखंडों के समूह बनाएँ और हर समूह से एक लें।"),
        f"∛{n} = {' × '.join(triples)} = {C('*'.join(triples))}",
    ]
    return out(q, steps, str(r), {"n": n})


# ---------------------------------------------------------------- exponents (Power Play)
@template("evaluate_power", "exponents", "c8p1ch02", "arith", variants=3, parseable=True)
def evaluate_power(rng, lang, v):
    a = rng.choice([2, 3, 4, 5, 10, -2, -3])
    m, n = rng.randint(1, 6), rng.randint(1, 6)
    form = rng.choice(["mul", "div", "pow"])
    ab = f"({a})" if a < 0 else str(a)
    if form == "mul":
        shown, expr, e = f"{ab}^{m} × {ab}^{n}", f"{ab}**{m}*{ab}**{n}", m + n
        law = tr(lang, "aᵐ × aⁿ = aᵐ⁺ⁿ", "aᵐ × aⁿ = aᵐ⁺ⁿ")
        es = f"{m} + {n} = <calc>{m}+{n}</calc>{e}"
    elif form == "div":
        m, n = max(m, n) + 1, min(m, n)
        shown, expr, e = f"{ab}^{m} ÷ {ab}^{n}", f"{ab}**{m}/{ab}**{n}", m - n
        law = tr(lang, "aᵐ ÷ aⁿ = aᵐ⁻ⁿ", "aᵐ ÷ aⁿ = aᵐ⁻ⁿ")
        es = f"{m} − {n} = <calc>{m}-{n}</calc>{e}"
    else:
        m, n = rng.randint(1, 3), rng.randint(2, 3)
        shown, expr, e = f"({ab}^{m})^{n}", f"({ab}**{m})**{n}", m * n
        law = tr(lang, "(aᵐ)ⁿ = aᵐⁿ", "(aᵐ)ⁿ = aᵐⁿ")
        es = f"{m} × {n} = <calc>{m}*{n}</calc>{e}"
    q = pick(lang, v, [
        ("Simplify and find the value: {s}", "सरल करके मान ज्ञात कीजिए: {s}"),
        ("Using the laws of exponents, evaluate {s}", "घातांक के नियमों का उपयोग करके {s} का मान ज्ञात कीजिए"),
        ("Find the value of {s}", "{s} का मान ज्ञात कीजिए"),
    ], s=shown)
    steps = [
        tr(lang, f"Law: {law}", f"नियम: {law}"),
        tr(lang, f"Exponent = {es}", f"घातांक = {es}"),
        f"{ab}^{e} = {C(f'{ab}**{e}')}",
    ]
    return out(q, steps, str(a**e), {"expr": expr})


@template("standard_form", "exponents", "c8p1ch02", "arith", variants=3)
def standard_form(rng, lang, v):
    mant = rng.randint(11, 99)
    e = rng.randint(3, 9)
    n = mant * 10 ** (e - 1)
    m_txt = f"{mant // 10}.{mant % 10}" if mant % 10 else f"{mant // 10}"
    q = pick(lang, v, [
        ("Write {m} × 10^{e} in usual (expanded) form.", "{m} × 10^{e} को सामान्य रूप में लिखिए।"),
        ("A distance is {m} × 10^{e} metres. Write it as an ordinary number of metres.",
         "एक दूरी {m} × 10^{e} मीटर है। इसे साधारण संख्या में मीटर में लिखिए।"),
        ("Express {m} × 10^{e} as a whole number.", "{m} × 10^{e} को पूर्ण संख्या के रूप में व्यक्त कीजिए।"),
    ], m=m_txt, e=e)
    steps = [
        tr(lang, f"10^{e} = {C(f'10**{e}')}", f"10^{e} = {C(f'10**{e}')}"),
        f"{m_txt} × {10**e} = {C(f'{m_txt}*{10**e}')}",
    ]
    ans = str(n)
    if v == 1:
        ans += " m"
    return out(q, steps, ans, {"expr": f"{m_txt}*10**{e}"})


# ---------------------------------------------------------------- algebraic expressions (Class 7)
@template("evaluate_expr", "algebraic_expressions", "c7p1ch04", "evaluate_expr", variants=3, parseable=True)
def evaluate_expr(rng, lang, v):
    var = rng.choice("xyabmn")
    a, b = rng.randint(2, 12), rng.randint(-20, 20)
    val = rng.randint(-6, 10)
    sq = rng.random() < 0.3
    c = rng.randint(1, 5)
    expr = f"{c}{var}² + {a}{var}" if sq else f"{a}{var}"
    expr += f" + {b}" if b >= 0 else f" − {-b}"
    q = pick(lang, v, [
        ("Find the value of {e} when {x} = {val}.", "जब {x} = {val} हो, तब {e} का मान ज्ञात कीजिए।"),
        ("Evaluate {e} when {x} = {val}.", "{x} = {val} होने पर {e} का मान निकालिए।"),
        ("Find the value of {e} for {x} = {val}.", "{x} = {val} के लिए {e} का मान ज्ञात कीजिए।"),
    ], e=expr, x=var, val=val)
    pv = f"({val})" if val < 0 else str(val)
    py = f"{c}*{pv}**2+{a}*{pv}" if sq else f"{a}*{pv}"
    py += f"+{b}" if b >= 0 else f"-{-b}"
    tail = f" + {b}" if b >= 0 else f" − {-b}"
    shown = (f"{c} × {pv}² + {a} × {pv}" if sq else f"{a} × {pv}") + tail
    steps = [
        tr(lang, f"Put {var} = {val} in the expression.", f"व्यंजक में {var} = {val} रखें।"),
        f"= {shown}",
        f"= {C(py)}",
    ]
    return out(q, steps, C(py).split("</calc>")[1], {"expr": expr, "values": {var: val}})


@template("like_terms", "algebraic_expressions", "c7p1ch04", "expand", variants=3, parseable=True)
def like_terms(rng, lang, v):
    x, y = rng.sample("xyabpq", 2)
    a, b, c, d = (rng.choice([i for i in range(-9, 10) if i not in (0, 1, -1)]) for _ in range(4))

    def t(k, s):
        return (f"+ {k}{s}" if k > 0 else f"− {-k}{s}")
    expr = f"{a}{x} {t(b, y)} {t(c, x)} {t(d, y)}"
    q = pick(lang, v, [
        ("Simplify: {e}", "सरल कीजिए: {e}"),
        ("Simplify by combining like terms: {e}", "समान पदों को मिलाकर सरल कीजिए: {e}"),
        ("Simplify the expression {e}", "व्यंजक {e} को सरल कीजिए"),
    ], e=expr)
    cx, cy = a + c, b + d
    steps = [
        tr(lang, f"Group like terms: ({a}{x} {t(c, x)}) + ({b}{y} {t(d, y)})".replace("( + ", "("),
           f"समान पदों को साथ रखें: ({a}{x} {t(c, x)}) + ({b}{y} {t(d, y)})"),
        tr(lang, f"{x}-terms: {a} + ({c}) = {C(f'{a}+({c})')}; {y}-terms: {b} + ({d}) = {C(f'{b}+({d})')}",
           f"{x} वाले पद: {a} + ({c}) = {C(f'{a}+({c})')}; {y} वाले पद: {b} + ({d}) = {C(f'{b}+({d})')}"),
    ]
    ans = str(sp.expand(to_sympy(f"{cx}*{x}+{cy}*{y}"))).replace("*", "")
    steps.append(tr(lang, f"Answer: {ans}", f"उत्तर: {ans}"))
    return out(q, steps, ans, {"expr": expr})


# ---------------------------------------------------------------- distributive property (Class 8)
def _lin(k: int, var: str, c: int) -> str:
    left = f"{'' if k == 1 else '-' if k == -1 else k}{var}"
    return left + (f" + {c}" if c > 0 else f" − {-c}" if c < 0 else "")


@template("distributive", "distributive", "c8p1ch06", "expand", variants=3, parseable=True)
def distributive(rng, lang, v):
    x = rng.choice("xyab")
    form = rng.choice(["mono", "binom", "binom"])
    if form == "mono":
        k = rng.choice([i for i in range(-9, 10) if i not in (0, 1)])
        p, c = rng.randint(1, 9), rng.choice([i for i in range(-12, 13) if i != 0])
        expr = f"{k}({_lin(p, x, c)})"
        steps = [
            tr(lang, f"Multiply {k} with each term inside the bracket.", f"कोष्ठक के अंदर हर पद को {k} से गुणा करें।"),
            f"{k} × {p}{x} = <calc>{k}*{p}</calc>{k * p}{x}",
            f"{k} × ({c}) = {C(f'{k}*({c})')}",
        ]
    else:
        a, b = rng.choice([i for i in range(-9, 10) if i != 0]), rng.choice([i for i in range(-9, 10) if i != 0])
        expr = f"({_lin(1, x, a)})({_lin(1, x, b)})"
        steps = [
            tr(lang, f"Multiply each term of the first bracket with each term of the second: "
                     f"{x}·{x} + {x}·({b}) + ({a})·{x} + ({a})({b})",
               f"पहले कोष्ठक के हर पद को दूसरे के हर पद से गुणा करें: {x}·{x} + {x}·({b}) + ({a})·{x} + ({a})({b})"),
            tr(lang, f"Middle terms: ({b}) + ({a}) = {C(f'{b}+({a})')}, so {a + b}{x}",
               f"मध्य पद: ({b}) + ({a}) = {C(f'{b}+({a})')}, अतः {a + b}{x}"),
            tr(lang, f"Constant term: ({a}) × ({b}) = {C(f'({a})*({b})')}", f"अचर पद: ({a}) × ({b}) = {C(f'({a})*({b})')}"),
        ]
    q = pick(lang, v, [
        ("Expand: {e}", "विस्तार कीजिए: {e}"),
        ("Expand using the distributive property: {e}", "बंटन गुणधर्म से विस्तार कीजिए: {e}"),
        ("Multiply and simplify: {e}", "गुणा करके सरल कीजिए: {e}"),
    ], e=expr)
    ans = str(sp.expand(to_sympy(expr))).replace("**", "^").replace("*", "")
    steps.append(tr(lang, f"So, {expr} = {ans}", f"अतः {expr} = {ans}"))
    return out(q, steps, ans, {"expr": expr})


@template("identity_numeric", "distributive", "c8p1ch06", "arith", variants=3)
def identity_numeric(rng, lang, v):
    base = rng.choice(list(range(10, 210, 10)) + [250, 300, 400, 500, 1000])
    d = rng.randint(1, 9)
    kind = rng.choice(["sq_plus", "sq_minus", "diff"])
    if kind == "sq_plus":
        n = base + d
        shown, expr = f"{n}²", f"{n}**2"
        steps = [tr(lang, f"Use (a + b)² = a² + 2ab + b² with a = {base}, b = {d}.",
                    f"(a + b)² = a² + 2ab + b² का उपयोग करें, a = {base}, b = {d}।"),
                 f"= <calc>{base}**2</calc>{base**2} + <calc>2*{base}*{d}</calc>{2 * base * d} + <calc>{d}**2</calc>{d * d}",
                 f"= {C(f'{base**2}+{2 * base * d}+{d * d}')}"]
    elif kind == "sq_minus":
        n = base - d
        shown, expr = f"{n}²", f"{n}**2"
        steps = [tr(lang, f"Use (a − b)² = a² − 2ab + b² with a = {base}, b = {d}.",
                    f"(a − b)² = a² − 2ab + b² का उपयोग करें, a = {base}, b = {d}।"),
                 f"= <calc>{base}**2</calc>{base**2} − <calc>2*{base}*{d}</calc>{2 * base * d} + <calc>{d}**2</calc>{d * d}",
                 f"= {C(f'{base**2}-{2 * base * d}+{d * d}')}"]
    else:
        shown, expr = f"{base + d} × {base - d}", f"{base + d}*{base - d}"
        steps = [tr(lang, f"Use (a + b)(a − b) = a² − b² with a = {base}, b = {d}.",
                    f"(a + b)(a − b) = a² − b² का उपयोग करें, a = {base}, b = {d}।"),
                 f"= <calc>{base}**2</calc>{base**2} − <calc>{d}**2</calc>{d * d}",
                 f"= {C(f'{base**2}-{d * d}')}"]
    q = pick(lang, v, [
        ("Using a suitable identity, find {s}.", "उपयुक्त सर्वसमिका का उपयोग करके {s} ज्ञात कीजिए।"),
        ("Evaluate {s} using an algebraic identity.", "बीजीय सर्वसमिका से {s} का मान निकालिए।"),
        ("Find {s} without direct multiplication.", "सीधे गुणा किए बिना {s} ज्ञात कीजिए।"),
    ], s=shown)
    from ganitguru.verifier.safe_eval import calc
    return out(q, steps, calc(expr), {"expr": expr})


# ---------------------------------------------------------------- linear equations (Finding the Unknown)
@template("linear_eq", "linear_equations", "c7p2ch07", "solve_linear", variants=3, parseable=True)
def linear_eq(rng, lang, v):
    x = rng.choice("xyamnp")
    sol = rng.randint(-12, 15)
    a = rng.choice([i for i in range(-9, 10) if i not in (0,)])
    b = rng.randint(-30, 30)
    two_sided = rng.random() < 0.4
    if two_sided:
        c = rng.choice([i for i in range(-9, 10) if i not in (0, a)])
        d = a * sol + b - c * sol
        eq = f"{_lin(a, x, b)} = {_lin(c, x, d)}"
    else:
        c = 0
        d = a * sol + b
        eq = f"{_lin(a, x, b)} = {d}"
    q = pick(lang, v, [
        ("Solve: {e}", "हल कीजिए: {e}"),
        ("Solve the equation {e}", "समीकरण {e} को हल कीजिए"),
        ("Find {x} if {e}", "{x} ज्ञात कीजिए यदि {e}"),
    ], e=eq, x=x)
    steps = []
    k = a - c
    if two_sided:
        steps.append(tr(lang, f"Move the {x}-terms to the left: ({a}){x} − ({c}){x} = <calc>{a}-({c})</calc>{k}{x}",
                        f"{x} वाले पदों को बाईं ओर ले जाएँ: ({a}){x} − ({c}){x} = <calc>{a}-({c})</calc>{k}{x}"))
    rhs = d - b
    if b != 0:
        steps.append(tr(lang, f"Move {b} to the right side (change its sign): {d} − ({b}) = {C(f'{d}-({b})')}",
                        f"{b} को दाईं ओर ले जाएँ (चिह्न बदलें): {d} − ({b}) = {C(f'{d}-({b})')}"))
    steps.append(f"{k}{x} = {rhs}")
    steps.append(tr(lang, f"Divide both sides by {k}: {x} = {rhs} ÷ ({k}) = {C(f'{rhs}/({k})')}",
                    f"दोनों ओर {k} से भाग दें: {x} = {rhs} ÷ ({k}) = {C(f'{rhs}/({k})')}"))
    lhs_chk = f"{a}*({sol})+({b})"
    steps.append(tr(lang, f"Check: LHS = {C(lhs_chk)}" + ("" if two_sided else f" = RHS ✓"),
                    f"जाँच: बायाँ पक्ष = {C(lhs_chk)}" + ("" if two_sided else " = दायाँ पक्ष ✓")))
    return out(q, steps, f"{x} = {sol}", {"equation": eq, "var": x})


@template("linear_word", "linear_equations", "c7p2ch07", "solve_linear", variants=3)
def linear_word(rng, lang, v):
    sol = rng.randint(3, 60)
    a = rng.randint(2, 6)
    b = rng.randint(1, 40)
    total = a * sol + b
    name = rng.choice(NAMES)
    q = pick(lang, v, [
        ("{name} thinks of a number, multiplies it by {a} and adds {b}. The result is {t}. What is the number?",
         "{name} एक संख्या सोचता है, उसे {a} से गुणा करके {b} जोड़ता है। परिणाम {t} है। संख्या क्या है?"),
        ("{a} identical boxes of sweets and a {b} kg bag together weigh {t} kg. How heavy is each box?",
         "मिठाई के {a} एक जैसे डिब्बे और {b} किग्रा का एक थैला मिलाकर {t} किग्रा के हैं। हर डिब्बा कितना भारी है?"),
        ("In a cricket match, {name} scored {b} runs more than {a} times the runs scored by a friend. {name} scored {t} runs. "
         "How many runs did the friend score?",
         "एक क्रिकेट मैच में {name} ने अपने दोस्त के रनों के {a} गुना से {b} रन अधिक बनाए। {name} ने {t} रन बनाए। "
         "दोस्त ने कितने रन बनाए?"),
    ], name=name, a=a, b=b, t=total)
    steps = [
        tr(lang, "Let the unknown be x.", "मान लीजिए अज्ञात x है।"),
        tr(lang, f"Equation: {a}x + {b} = {total}", f"समीकरण: {a}x + {b} = {total}"),
        f"{a}x = {total} − {b} = {C(f'{total}-{b}')}",
        f"x = {total - b} ÷ {a} = {C(f'{total - b}/{a}')}",
    ]
    unit = ["", " kg", tr(lang, " runs", " रन")][v % 3]
    return out(q, steps, f"{sol}{unit}", {"equation": f"{a}x + {b} = {total}", "var": "x"})


@template("cube_volume", "cubes", "c8p1ch01", "arith", variants=3)
def cube_volume(rng, lang, v):
    s = rng.randint(2, 99)
    ue, uh = rng.choice([("cm", "सेमी"), ("m", "मी")])
    q = pick(lang, v, [
        ("A cube has edge {s} {ue}. Find its volume.", "एक घन का किनारा {s} {uh} है। इसका आयतन ज्ञात कीजिए।"),
        ("Find the volume of a cubical box of side {s} {ue}.", "{s} {uh} भुजा वाले घनाकार डिब्बे का आयतन ज्ञात कीजिए।"),
        ("{name} builds a cube of side {s} {ue} using unit cubes of side 1 {ue}. What is the volume of the cube?",
         "{name} 1 {uh} भुजा वाले इकाई घनों से {s} {uh} भुजा का घन बनाता है। घन का आयतन क्या है?"),
    ], s=s, ue=ue, uh=uh, name=rng.choice(NAMES))
    steps = [
        tr(lang, "Volume of a cube = side × side × side = side³", "घन का आयतन = भुजा × भुजा × भुजा = भुजा³"),
        f"= {s} × {s} × {s} = {C(f'{s}**3')} {ue}³",
    ]
    return out(q, steps, f"{s**3} {ue}³", {"expr": f"{s}**3", "unit": f"{ue}³"})
