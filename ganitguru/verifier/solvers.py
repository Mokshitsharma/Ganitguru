"""Ground-truth solvers. solve(qtype, params) -> Answer.

Solvers compute from structured params only, independently of how a generator wrote its
steps, so they serve as an independent check on every generated sample.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import sympy as sp

from .fmt import fmt_decimal, fmt_frac, indian_commas, international_commas, is_terminating
from .safe_eval import CalcError, safe_eval, to_sympy


@dataclass(frozen=True)
class Answer:
    text: str
    kind: str  # see compare.compare()


SOLVERS: dict[str, Callable[[dict], Answer]] = {}


def solver(name: str):
    def deco(fn):
        SOLVERS[name] = fn
        return fn
    return deco


def solve(qtype: str, params: dict) -> Answer:
    if qtype not in SOLVERS:
        raise KeyError(f"no solver for qtype {qtype!r}")
    return SOLVERS[qtype](params)


def _F(x) -> Fraction:
    return x if isinstance(x, Fraction) else safe_eval(str(x))


def _num(v: Fraction, unit: str | None = None, decimal: bool = True) -> Answer:
    txt = fmt_decimal(v) if decimal and is_terminating(v) else fmt_frac(v)
    if unit == "₹":
        return Answer(f"₹{txt}", "number")
    if unit and unit.startswith("°"):  # 55°, -6°C: no space before the degree sign
        return Answer(f"{txt}{unit}", "number")
    return Answer(f"{txt} {unit}" if unit else txt, "number")


def _sq(unit: str | None) -> str | None:
    return f"{unit}²" if unit else None


# ------------------------------------------------------------------ arithmetic
@solver("arith")
def _arith(p):  # params: expr, optional unit, decimal(bool)
    return _num(safe_eval(p["expr"]), p.get("unit"), p.get("decimal", True))


@solver("fraction_op")
def _fraction_op(p):  # expr of fractions -> lowest terms (mixed allowed by compare)
    v = safe_eval(p["expr"])
    return Answer(fmt_frac(v), "fraction_simplest")


@solver("simplify_fraction")
def _simplify_fraction(p):
    return Answer(fmt_frac(Fraction(p["num"], p["den"])), "fraction_simplest")


@solver("compare_fractions")
def _compare_fractions(p):  # returns the greater (or smaller) one as written
    a, b = _F(p["a"]), _F(p["b"])
    want_greater = p.get("which", "greater") == "greater"
    pick = p["a"] if (a > b) == want_greater else p["b"]
    return Answer(str(pick), "number")


@solver("to_decimal")
def _to_decimal(p):
    return Answer(fmt_decimal(_F(p["frac"])), "number")


@solver("power")
def _power(p):
    return Answer(fmt_frac(Fraction(_F(p["base"]) ** int(p["exp"]))), "number")


@solver("sqrt")
def _sqrt(p):
    return Answer(fmt_decimal(safe_eval(f"sqrt({p['n']})")), "number")


@solver("cbrt")
def _cbrt(p):
    return Answer(fmt_decimal(safe_eval(f"cbrt({p['n']})")), "number")


# ------------------------------------------------------------------ number theory
@solver("hcf")
def _hcf(p):
    return Answer(str(math.gcd(*p["nums"])), "number")


@solver("lcm")
def _lcm(p):
    return Answer(str(math.lcm(*p["nums"])), "number")


@solver("is_prime")
def _is_prime(p):
    return Answer("Yes" if sp.isprime(p["n"]) else "No", "bool")


@solver("prime_factorisation")
def _pf(p):
    f = sp.factorint(p["n"])
    return Answer(" × ".join(str(q) for q in sorted(f) for _ in range(f[q])), "factorisation")


@solver("divisible")
def _divisible(p):
    return Answer("Yes" if p["n"] % p["d"] == 0 else "No", "bool")


@solver("place_value")
def _place_value(p):  # value of digit at position (0 = ones) of n
    n, pos = p["n"], p["pos"]
    d = (n // 10**pos) % 10
    return Answer(str(d * 10**pos), "number")


@solver("indian_commas")
def _ic(p):
    return Answer(indian_commas(p["n"]), "text")


@solver("international_commas")
def _intc(p):
    return Answer(international_commas(p["n"]), "text")


@solver("round")
def _round(p):  # round half up to nearest `to`
    n, to = p["n"], p["to"]
    return Answer(str(((n + to // 2) // to) * to), "number")


@solver("sum_odd")
def _sum_odd(p):  # brute-force sum (independent of the n² pattern the steps teach)
    return Answer(str(sum(range(1, 2 * int(p["n"]), 2))), "number")


@solver("next_term")
def _next_term(p):
    seq = [Fraction(x) for x in p["seq"]]
    if len(seq) >= 3 and all(x != 0 for x in seq):
        r = {seq[i + 1] / seq[i] for i in range(len(seq) - 1)}
        if len(r) == 1 and r != {1}:
            return Answer(fmt_frac(seq[-1] * r.pop()), "number")
    rows = [seq]
    while len(set(rows[-1])) > 1:
        if len(rows[-1]) < 2:
            raise CalcError("sequence too short to extrapolate")
        rows.append([rows[-1][i + 1] - rows[-1][i] for i in range(len(rows[-1]) - 1)])
    nxt = rows[-1][-1]
    for row in reversed(rows[:-1]):
        nxt = row[-1] + nxt
    return Answer(fmt_frac(nxt), "number")


# ------------------------------------------------------------------ integers / percent / money
@solver("percent_of")
def _percent_of(p):
    return _num(_F(p["pct"]) * _F(p["n"]) / 100, p.get("unit"))


@solver("percent_change")
def _percent_change(p):  # signed: positive = increase
    old, new = _F(p["old"]), _F(p["new"])
    return _num((new - old) * 100 / old, "%")


@solver("percent_change_abs")
def _percent_change_abs(p):  # size of the change; the question states increase/decrease
    old, new = _F(p["old"]), _F(p["new"])
    return _num(abs(new - old) * 100 / old, "%")


@solver("profit_loss")
def _profit_loss(p):  # amount of profit (positive) or loss (negative) -> magnitude in ₹
    return _num(abs(_F(p["sp"]) - _F(p["cp"])), "₹")


@solver("profit_loss_percent")
def _profit_loss_pct(p):
    cp, spv = _F(p["cp"]), _F(p["sp"])
    return _num(abs(spv - cp) * 100 / cp, "%")


@solver("discount_price")
def _discount_price(p):
    return _num(_F(p["mp"]) * (100 - _F(p["pct"])) / 100, "₹")


@solver("simple_interest")
def _si(p):
    return _num(_F(p["p"]) * _F(p["r"]) * _F(p["t"]) / 100, "₹")


@solver("unitary")
def _unitary(p):  # q1 items cost c1 -> cost of q2 items (direct proportion)
    return _num(_F(p["c1"]) / _F(p["q1"]) * _F(p["q2"]), p.get("unit"))


@solver("inverse_unitary")
def _inverse_unitary(p):  # w1 workers take d1 days -> w2 workers take ? days
    return _num(_F(p["w1"]) * _F(p["d1"]) / _F(p["w2"]), p.get("unit"))


@solver("simplify_ratio")
def _simplify_ratio(p):
    a, b = _F(p["a"]), _F(p["b"])
    k = a / b
    return Answer(f"{k.numerator}:{k.denominator}", "ratio")


@solver("divide_in_ratio")
def _divide_in_ratio(p):  # share of the first part
    total, a, b = _F(p["total"]), _F(p["a"]), _F(p["b"])
    return _num(total * a / (a + b), p.get("unit"))


# ------------------------------------------------------------------ geometry / mensuration
@solver("perimeter_rect")
def _per_rect(p):
    return _num(2 * (_F(p["l"]) + _F(p["b"])), p.get("unit"))


@solver("area_rect")
def _area_rect(p):
    return _num(_F(p["l"]) * _F(p["b"]), _sq(p.get("unit")))


@solver("perimeter_square")
def _per_sq(p):
    return _num(4 * _F(p["s"]), p.get("unit"))


@solver("area_square")
def _area_sq(p):
    return _num(_F(p["s"]) ** 2, _sq(p.get("unit")))


@solver("area_triangle")
def _area_tri(p):
    return _num(_F(p["b"]) * _F(p["h"]) / 2, _sq(p.get("unit")))


@solver("area_parallelogram")
def _area_par(p):
    return _num(_F(p["b"]) * _F(p["h"]), _sq(p.get("unit")))


@solver("area_trapezium")
def _area_trap(p):
    return _num((_F(p["a"]) + _F(p["b"])) * _F(p["h"]) / 2, _sq(p.get("unit")))


@solver("rect_missing_side")
def _rect_missing(p):  # area and one side known
    return _num(_F(p["area"]) / _F(p["l"]), p.get("unit"))


@solver("fencing_cost")
def _fencing(p):
    return _num(2 * (_F(p["l"]) + _F(p["b"])) * _F(p["rate"]), "₹")


@solver("hypotenuse")
def _hyp(p):
    return _num(safe_eval(f"sqrt({_F(p['a'])}**2 + {_F(p['b'])}**2)"), p.get("unit"))


@solver("leg")
def _leg(p):
    return _num(safe_eval(f"sqrt({_F(p['c'])}**2 - {_F(p['a'])}**2)"), p.get("unit"))


@solver("is_right_triangle")
def _is_right(p):
    a, b, c = sorted(_F(x) for x in (p["a"], p["b"], p["c"]))
    return Answer("Yes" if a * a + b * b == c * c else "No", "bool")


@solver("complement")
def _comp(p):
    return _num(90 - _F(p["angle"]), "°")


@solver("supplement")
def _supp(p):
    return _num(180 - _F(p["angle"]), "°")


@solver("triangle_third_angle")
def _third(p):
    return _num(180 - _F(p["a"]) - _F(p["b"]), "°")


@solver("quadrilateral_fourth_angle")
def _fourth(p):
    return _num(360 - sum(_F(x) for x in p["angles"]), "°")


@solver("vertically_opposite")
def _vert(p):
    return _num(_F(p["angle"]), "°")


@solver("polygon_interior_sum")
def _poly_sum(p):
    return _num(Fraction(180 * (p["n"] - 2)), "°")


# ------------------------------------------------------------------ algebra
@solver("solve_linear")
def _solve_linear(p):  # params: equation 'a x + b = c x + d', var
    lhs, rhs = p["equation"].split("=")
    x = sp.Symbol(p.get("var", "x"))
    sols = sp.solve(sp.Eq(to_sympy(lhs), to_sympy(rhs)), x)
    if len(sols) != 1:
        raise CalcError("equation does not have exactly one solution")
    v = Fraction(str(sols[0]))
    return Answer(f"{p.get('var', 'x')} = {fmt_frac(v)}", "solution")


@solver("expand")
def _expand(p):
    e = sp.expand(to_sympy(p["expr"]))
    return Answer(_pretty(e), "expr")


@solver("evaluate_expr")
def _eval_expr(p):
    e = to_sympy(p["expr"])
    subs = {sp.Symbol(k): sp.Rational(str(v)) for k, v in p["values"].items()}
    v = Fraction(str(sp.nsimplify(e.subs(subs))))
    return Answer(fmt_frac(v), "number")


def _pretty(e) -> str:
    s = sp.sstr(e, order="lex").replace("**", "^")
    return s.replace("*", "")


# ------------------------------------------------------------------ data handling
def _data(p) -> list[Fraction]:
    if "table" in p:  # {value: frequency}
        return [Fraction(str(v)) for v, f in p["table"] for _ in range(f)]
    return [Fraction(str(x)) for x in p["data"]]


@solver("mean")
def _mean(p):
    d = _data(p)
    return _num(sum(d) / len(d), p.get("unit"))


@solver("median")
def _median(p):
    return _num(Fraction(statistics.median(_data(p))), p.get("unit"))


@solver("mode")
def _mode(p):
    c = Counter(_data(p)).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        raise CalcError("no unique mode")
    return _num(c[0][0], p.get("unit"))


@solver("range")
def _range(p):
    d = _data(p)
    return _num(max(d) - min(d), p.get("unit"))
