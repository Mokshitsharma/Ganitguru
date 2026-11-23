"""Verifier tests: equivalence, safe evaluation, solvers and question parsing across chapters."""
import pytest

from ganitguru.verifier import CalcError, calc, compare, ground_truth, parse_question, safe_eval, solve
from ganitguru.verifier.check import check_calc_spans, strip_calc
from ganitguru.verifier.fmt import fmt_decimal, fmt_mixed, indian_commas, international_commas

# ----------------------------------------------------------------- equivalence (student vs truth)
EQUAL = [
    ("3/6", "1/2", "auto"), ("0.5", "1/2", "auto"), ("1/2", "0.50", "number"), ("1 1/2", "3/2", "number"),
    ("-3/4", "-0.75", "number"), ("12,34,567", "1234567", "number"), ("2x+3", "3+2x", "expr"),
    ("2(x+3)", "2x+6", "expr"), ("x^2 + 5x + 6", "(x+2)(x+3)", "expr"), ("x² − 1", "(x-1)(x+1)", "expr"),
    ("3xy", "3yx", "expr"), ("x/2 + x/2", "x", "expr"), ("Rs. 450", "₹450", "number"), ("450 rupees", "₹ 450", "number"),
    ("1 m", "100 cm", "number"), ("2.5 km", "2500 m", "number"), ("1 kg", "1000 g", "number"),
    ("48 cm²", "48 cm^2", "number"), ("48 sq cm", "48 cm²", "number"), ("1 m²", "10000 cm²", "number"),
    ("35°", "35 degrees", "number"), ("25%", "25 percent", "number"), ("x = 5", "x = 5", "solution"),
    ("5", "x = 5", "solution"), ("x=-3/2", "x = -1.5", "solution"), ("2:3", "2:3", "ratio"), ("4:6", "2:3", "ratio"),
    ("2 × 2 × 3", "2 × 2 × 3", "factorisation"), ("2² × 3", "2 × 2 × 3", "factorisation"), ("3 x 2 x 2", "2 × 2 × 3", "factorisation"),
    ("Yes", "Yes", "bool"), ("हाँ", "Yes", "bool"), ("no", "No", "bool"), ("Ans: 42", "42", "number"),
    ("x+2=5", "2+x=5", "equation"), ("2x = 10", "x = 5", "equation"), ("12 minutes", "12", "number"),
    ("√49", "7", "number"), ("2^10", "1024", "number"),
]
NOT_EQUAL = [
    ("2/5", "5/6", "auto"), ("0.33", "1/3", "number"), ("2x+3", "2x-3", "expr"), ("x^2+6", "(x+2)(x+3)", "expr"),
    ("1 m", "10 cm", "number"), ("48 cm", "48 cm²", "number"), ("x = 4", "x = 5", "solution"), ("3:2", "2:3", "ratio"),
    ("2 × 3", "2 × 2 × 3", "factorisation"), ("No", "Yes", "bool"), ("", "5", "number"), ("abc!!", "5", "number"),
]


@pytest.mark.parametrize("a,b,kind", EQUAL)
def test_equivalent_forms(a, b, kind):
    assert compare(a, b, kind).equal, compare(a, b, kind)


@pytest.mark.parametrize("a,b,kind", NOT_EQUAL)
def test_non_equivalent_forms(a, b, kind):
    assert not compare(a, b, kind).equal


def test_form_flags():
    assert not compare("6/4", "3/2", "fraction_simplest").exact_form
    assert compare("3/2", "3/2", "fraction_simplest").exact_form
    assert not compare("4:6", "2:3", "ratio").exact_form
    r = compare("48", "48 cm²", "number")
    assert r.equal and not r.unit_ok


# ----------------------------------------------------------------- safe evaluation / calc tool
@pytest.mark.parametrize("expr,want", [
    ("3/4 + 5/6", "19/12"), ("0.5*0.3", "0.15"), ("lcm(4,6)", "12"), ("hcf(84, 126)", "42"), ("√144", "12"),
    ("cbrt(3375)", "15"), ("2^10", "1024"), ("(-3)*(-4)", "12"), ("-7 + 3", "-4"), ("12 ÷ 4 × 3", "9"),
    ("2.5 + 1.25", "3.75"), ("10 − 2 × 3", "4"), ("2**-2", "1/4"), ("123456789*987654321", "121932631112635269"),
])
def test_calc(expr, want):
    assert calc(expr) == want


@pytest.mark.parametrize("bad", [
    "__import__('os')", "open('x')", "x + 1", "2**1000", "1/0", "sqrt(2)", "[1,2]", "a.b", "lambda: 1", "9" * 500,
])
def test_safe_eval_rejects(bad):
    with pytest.raises(CalcError):
        safe_eval(bad)


def test_calc_spans():
    assert check_calc_spans("12 × 7 = <calc>12*7</calc>84") == []
    assert check_calc_spans("<calc>2*4</calc>9/12")  # wrong value
    assert check_calc_spans("<calc>1+1</calc>23")  # '2' then digit: not a clean result
    assert check_calc_spans("<calc>3*3</calc>9/12") == []
    assert strip_calc("a = <calc>2+2</calc>4") == "a = 4"


def test_formatting():
    assert indian_commas(1234567) == "12,34,567"
    assert indian_commas(100) == "100"
    assert international_commas(1234567) == "1,234,567"
    assert fmt_decimal(__import__("fractions").Fraction(3, 8)) == "0.375"
    assert fmt_mixed(__import__("fractions").Fraction(7, 3)) == "2 1/3"


# ----------------------------------------------------------------- parse + solve, one block per chapter area
PARSE_CASES = [
    # Class 6
    ("What is the next term in the pattern: 2, 5, 8, 11, 14, ...?", "17"),  # Patterns
    ("Find the next number in the sequence: 1, 4, 9, 16, 25", "36"),
    ("Find the complement of 35°.", "55°"),  # Lines and Angles
    ("What is the supplement of an angle of 110°?", "70°"),
    ("Is 91 a prime number?", "No"),  # Prime Time
    ("Is 97 a prime number?", "Yes"),
    ("Find the HCF of 84 and 126.", "42"),
    ("Find the LCM of 12, 18 and 30.", "180"),
    ("Find the prime factorisation of 360.", "2 × 2 × 2 × 3 × 3 × 5"),
    ("Is 123456 divisible by 3?", "Yes"),
    ("Find the area of a rectangle with length 12 cm and breadth 5 cm.", "60 cm²"),  # Perimeter and Area
    ("Find the perimeter of a rectangle with length 12 m and breadth 5 m.", "34 m"),
    ("Find the area of a square with side 9 cm.", "81 cm²"),
    ("Which is greater: 3/4 or 5/7?", "3/4"),  # Fractions
    ("Evaluate: 3/4 + 5/6", "19/12"),
    ("Evaluate: (-8) - (-15)", "7"),  # Other Side of Zero
    ("Find the mean of 4, 8, 6, 10, 12", "8"),  # Data handling
    ("Find the median of 7, 3, 9, 1, 5, 11", "6"),
    # Class 7
    ("Write 1234567 with commas using the Indian system of numeration.", "12,34,567"),
    ("Evaluate: 18 + 6 × 4", "42"),  # Arithmetic Expressions
    ("Evaluate: 12.5 + 3.75", "16.25"),  # Peek beyond the point
    ("Convert 7/8 to a decimal.", "0.875"),
    ("Find the value of 3x + 2 when x = 4", "14"),  # Letter-numbers
    ("Simplify: 3x + 4y − 2x − 5y", "x - y"),
    ("Two angles of a triangle are 50° and 60°. Find the third angle.", "70°"),
    ("Evaluate: 2/3 ÷ 4/9", "3/2"),  # Working with fractions
    ("Evaluate: (-6) × 7", "-42"),  # Operations with integers
    ("Solve: 2x + 3 = 11", "x = 4"),  # Finding the unknown
    ("Solve the equation 5y − 7 = 3y + 9", "y = 8"),
    # Class 8
    ("Find the square root of 1764", "42"),  # Square and cube
    ("Find the cube root of 2744", "14"),
    ("Find the square of 37.", "1369"),
    ("Find the value of 2^3 × 2^4", "128"),  # Power play
    ("Expand: (x + 3)(x − 5)", "x^2 - 2x - 15"),  # Distribute
    ("Expand: -4(2a − 3)", "-8a + 12"),
    ("Write the ratio 36:48 in its simplest form.", "3:4"),  # Proportional reasoning
    ("What is 15% of 640?", "96"),  # Fractions in disguise
    ("Find the simple interest on ₹5000 at 8% per annum for 3 years.", "₹1200"),
    ("Find the hypotenuse of a right-angled triangle whose legs are 9 cm and 12 cm.", "15 cm"),  # Baudhayana-Pythagoras
    ("The hypotenuse of a right triangle is 13 cm and one side is 5 cm. Find the other side.", "12 cm"),
    ("Find the area of a triangle with base 10 cm and height 7 cm.", "35 cm²"),  # Area
]


@pytest.mark.parametrize("question,want", PARSE_CASES)
def test_parse_and_solve(question, want):
    gt = ground_truth(question)
    assert gt is not None, f"not parsed: {question}"
    assert compare(want, gt.text, gt.kind).equal, (want, gt)


def test_unparseable_returns_none():
    assert parse_question("Draw a line segment of 5 cm using a ruler.") is None
    assert ground_truth("What is the colour of the sky?") is None


def test_solver_no_unique_mode():
    with pytest.raises(CalcError):
        solve("mode", {"data": [1, 1, 2, 2]})


def test_verifier_count():
    assert len(EQUAL) + len(NOT_EQUAL) + len(PARSE_CASES) >= 50
