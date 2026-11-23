"""Safe expression evaluation. Never calls eval().

Two back-ends walk a whitelisted Python AST:
  * calc()/safe_eval(): exact rational arithmetic with fractions.Fraction (the <calc> tool).
  * to_sympy(): builds a SymPy expression with single-letter symbols (algebra checks).
"""
from __future__ import annotations

import ast
import math
import re
from fractions import Fraction

import sympy as sp

from .fmt import fmt_decimal, fmt_frac, is_terminating


class CalcError(ValueError):
    pass


MAX_EXPONENT = 64
MAX_DIGITS = 300
MAX_LEN = 400

_SUPERSCRIPTS = {"²": "**2", "³": "**3", "⁴": "**4", "⁵": "**5", "¹": "**1", "⁰": "**0"}
_FUNCS = ("sqrt", "cbrt", "gcd", "hcf", "lcm", "abs")


def normalize(expr: str) -> str:
    """Map school notation onto Python operator syntax."""
    s = expr.strip()
    for a, b in (("×", "*"), ("·", "*"), ("÷", "/"), ("−", "-"), ("–", "-"), ("—", "-"),
                 ("^", "**"), ("√", "sqrt"), ("∛", "cbrt"), ("[", "("), ("]", ")"),
                 ("{", "("), ("}", ")")):
        s = s.replace(a, b)
    for a, b in _SUPERSCRIPTS.items():
        s = s.replace(a, b)
    # 'sqrt 49' / 'sqrt49' -> 'sqrt(49)'
    s = re.sub(r"\b(sqrt|cbrt)\s*(\d+(?:\.\d+)?)", r"\1(\2)", s)
    return s


def insert_implicit_mult(s: str) -> str:
    """'2x(x+1)' -> '2*x*(x+1)'; 'xy' -> 'x*y'. Function names are protected."""
    protected = {}
    for i, f in enumerate(_FUNCS):
        tok = chr(0xE000 + i)  # private-use char: not a letter, not a digit
        protected[tok] = f
        s = re.sub(rf"\b{f}\b", tok, s)
    fn = "-"
    s = re.sub(rf"(\d)\s*(?=[A-Za-z({fn}])", r"\1*", s)
    s = re.sub(rf"\)\s*(?=[A-Za-z0-9({fn}])", ")*", s)
    s = re.sub(r"([A-Za-z])\s*(?=\()", r"\1*", s)
    while re.search(r"([A-Za-z])(?=[A-Za-z])", s):
        s = re.sub(r"([A-Za-z])(?=[A-Za-z])", r"\1*", s)
    s = re.sub(r"([A-Za-z])(?=\d)", r"\1*", s)  # 'x2' -> x*2
    s = re.sub(rf"([A-Za-z])\s*(?=[{fn}])", r"\1*", s)
    for tok, f in protected.items():
        s = s.replace(tok, f)
    return s


def _parse(expr: str) -> ast.expr:
    if len(expr) > MAX_LEN:
        raise CalcError("expression too long")
    try:
        return ast.parse(expr, mode="eval").body
    except SyntaxError as e:
        raise CalcError(f"cannot parse: {expr!r}") from e


def _check_size(v: Fraction) -> Fraction:
    if len(str(abs(v.numerator))) > MAX_DIGITS or len(str(v.denominator)) > MAX_DIGITS:
        raise CalcError("number too large")
    return v


def _exact_root(v: Fraction, k: int) -> Fraction:
    if v < 0:
        if k % 2 == 0:
            raise CalcError("root of negative number")
        return -_exact_root(-v, k)

    def iroot(n: int) -> int:
        r = round(n ** (1.0 / k)) if n < 2**60 else int(sp.integer_nthroot(n, k)[0])
        for c in (r - 1, r, r + 1):
            if c >= 0 and c**k == n:
                return c
        raise CalcError("root is not exact")

    return Fraction(iroot(v.numerator), iroot(v.denominator))


# ---------------------------------------------------------------- Fraction back-end
def _ev(node: ast.expr) -> Fraction:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("only numbers allowed")
        return Fraction(repr(node.value)) if isinstance(node.value, float) else Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ev(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _ev(node.left), _ev(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return _check_size(a + b)
        if isinstance(op, ast.Sub):
            return _check_size(a - b)
        if isinstance(op, ast.Mult):
            return _check_size(a * b)
        if isinstance(op, ast.Div):
            if b == 0:
                raise CalcError("division by zero")
            return _check_size(a / b)
        if isinstance(op, ast.Mod):
            if b == 0 or a.denominator != 1 or b.denominator != 1:
                raise CalcError("bad modulo")
            return Fraction(a.numerator % b.numerator)
        if isinstance(op, ast.Pow):
            if b.denominator != 1:
                raise CalcError("only integer exponents")
            e = b.numerator
            if abs(e) > MAX_EXPONENT:
                raise CalcError("exponent too large")
            if a == 0 and e < 0:
                raise CalcError("division by zero")
            return _check_size(a**e)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        args = [_ev(x) for x in node.args]
        if name == "sqrt" and len(args) == 1:
            return _exact_root(args[0], 2)
        if name == "cbrt" and len(args) == 1:
            return _exact_root(args[0], 3)
        if name == "abs" and len(args) == 1:
            return abs(args[0])
        if name in ("gcd", "hcf", "lcm") and len(args) >= 2:
            if any(x.denominator != 1 for x in args):
                raise CalcError(f"{name} needs whole numbers")
            ints = [abs(x.numerator) for x in args]
            r = ints[0]
            for x in ints[1:]:
                r = math.gcd(r, x) if name != "lcm" else r * x // math.gcd(r, x)
            return Fraction(r)
    raise CalcError(f"unsupported syntax: {ast.dump(node)[:60]}")


def safe_eval(expr: str) -> Fraction:
    """Exact value of a numeric expression ('3/4 + 5/6', '2^10', '√144', 'lcm(4,6)')."""
    return _ev(_parse(normalize(expr)))


def calc(expr: str) -> str:
    """The <calc> tool: canonical result text. Decimal output when the input used decimals."""
    v = safe_eval(expr)
    uses_decimal = bool(re.search(r"\d\.\d", expr))
    if uses_decimal and is_terminating(v):
        return fmt_decimal(v)
    return fmt_frac(v)


# ---------------------------------------------------------------- SymPy back-end
_SYM_CACHE: dict[str, sp.Symbol] = {}


def _sym(name: str) -> sp.Symbol:
    if name not in _SYM_CACHE:
        _SYM_CACHE[name] = sp.Symbol(name)
    return _SYM_CACHE[name]


def _sv(node: ast.expr):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("only numbers allowed")
        return sp.Rational(repr(node.value)) if isinstance(node.value, float) else sp.Integer(node.value)
    if isinstance(node, ast.Name):
        if len(node.id) != 1:
            raise CalcError(f"unknown name {node.id!r}")
        return _sym(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _sv(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _sv(node.left), _sv(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            if b == 0:
                raise CalcError("division by zero")
            return a / b
        if isinstance(op, ast.Pow):
            if not (b.is_Integer and abs(int(b)) <= MAX_EXPONENT):
                raise CalcError("only small integer exponents")
            return a**b
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id == "sqrt" and len(node.args) == 1:
            return sp.sqrt(_sv(node.args[0]))
        if node.func.id == "cbrt" and len(node.args) == 1:
            return sp.cbrt(_sv(node.args[0]))
    raise CalcError("unsupported syntax in expression")


def to_sympy(expr: str):
    """Safe parse of a school algebra expression ('2x + 3', '3(x-2)²', 'x/2 - 1/3')."""
    s = insert_implicit_mult(normalize(expr))
    return _sv(_parse(s))
