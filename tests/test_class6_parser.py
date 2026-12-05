"""Class 6 DEV set: the verifier must parse and solve these (expected answers worked out by hand).

These questions are the dev set (data/dev_class6.jsonl): the checker was tuned on them. The frozen test set
(data/test_frozen.jsonl) must never be used in unit tests or for tuning.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_class6 import check  # noqa: E402

from ganitguru.verifier.parse import ground_truth  # noqa: E402

DEV = [json.loads(x) for x in (ROOT / "data" / "dev_class6.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
AUTO = [(r["ch"], r["q"], r["a"], r["kind"]) for r in DEV if r["set"] == "dev-a" and r["kind"] != "manual"]

EXTRA = [  # dev-b style wording (also in data/dev_class6.jsonl) plus regressions
    ("What comes next: 5, 10, 15, 20, ...?", "25", "auto"),
    ("Add the first 15 odd numbers.", "225", "auto"),
    ("Find the 6th term of 2, 6, 18, 54, ...", "486", "auto"),
    ("What is the angle between the hands of a clock at 4:00?", "120", "auto"),
    ("How many degrees does the hour hand turn in 3 hours?", "90", "auto"),
    ("Make the smallest 4-digit number using the digits 0, 7, 2, 5.", "2057", "auto"),
    ("Round off 7,349 to the nearest ten.", "7350", "auto"),
    ("Find the place value of 5 in 3,52,816.", "50000", "auto"),
    ("Which is the smallest: 302, 230, 320, 203?", "203", "auto"),
    ("Runs scored by a batter in 4 matches were 45, 30, 62 and 13. Find the total runs.", "150", "auto"),
    ("Each picture represents 5 children. How many children do 9 pictures represent?", "45", "auto"),
    ("Is 7,128 divisible by 9?", "yes", "bool"),
    ("Three lights blink every 4, 6 and 9 seconds. They blink together now. "
     "After how many seconds will they blink together again?", "36", "auto"),
    ("A square park has side 25 m. Find its perimeter.", "100 m", "auto"),
    ("The area of a square is 64 sq cm. Find its side.", "8 cm", "auto"),
    ("Find the perimeter of a regular pentagon of side 6 cm.", "30 cm", "auto"),
    ("A rectangular field is 40 m by 25 m. Find the area.", "1000 m²", "auto"),
    ("Evaluate 1 1/3 + 2 1/6", "7/2", "auto"),
    ("Write 3 1/4 as an improper fraction.", "13/4", "auto"),
    ("A diver is at -12 m and rises by 5 m. Where is she now?", "-7", "auto"),
    ("The temperature was -4°C and it rose by 10°C. What is it now?", "6", "auto"),
    ("Which is greater: -15 or -9?", "-9", "auto"),
    ("How many lines of symmetry does a regular pentagon have?", "5", "auto"),
    ("What is the angle of rotational symmetry of an equilateral triangle?", "120", "auto"),
    ("A circle has diameter 14 cm. Find its radius.", "7 cm", "auto"),
    # regressions: these used to return a wrong "verified" answer
    ("54 और 60 का लघुत्तम समापवर्त्य (LCM) क्या है?", "540", "auto"),
    ("28, 4 और 8 का महत्तम समापवर्तक (HCF) क्या है?", "4", "auto"),
    ("Prize money of ₹585 from a Patna quiz is split between Fatima and Nisha in the ratio 7:6. "
     "What is Fatima's part?", "₹315", "auto"),
    ("Prize money of ₹585 is split between Fatima and Nisha in the ratio 7:6. What is Nisha's part?", "₹270", "auto"),
]


@pytest.mark.parametrize("ch,q,want,kind", AUTO, ids=[f"{a[0]}:{i}" for i, a in enumerate(AUTO)])
def test_class6_questions(ch, q, want, kind):
    gt = ground_truth(q)
    assert gt is not None, f"not parsed: {q}"
    assert check(gt.text, want, kind), f"{q}: got {gt.text}, want {want}"


@pytest.mark.parametrize("q,want,kind", EXTRA)
def test_class6_other_wording(q, want, kind):
    gt = ground_truth(q)
    assert gt is not None, f"not parsed: {q}"
    assert check(gt.text, want, kind), f"{q}: got {gt.text}, want {want}"


@pytest.mark.parametrize("q", [
    "Explain how to draw a square of side 5 cm with a ruler and compass.",
    "The money is split between Asha and Ravi in the ratio 2:3.",  # no total: must not answer '2:3'
])
def test_unanswerable_is_not_guessed(q):
    assert ground_truth(q) is None


@pytest.mark.parametrize("q,want", [
    ("Riya had 45 marbles and gave 18 to her friend. How many marbles does she have now?", "27"),
    ("A shop had 120 pens. It sold 75. How many pens are left?", "45"),
    ("Aman has 36 stickers. He got 25 more from his sister. How many stickers does he have now?", "61"),
    ("There are 8 boxes and each box has 12 apples. How many apples are there in all?", "96"),
    ("48 sweets are shared equally among 6 children. How many sweets does each child get?", "8"),
])
def test_one_step_word_problems(q, want):
    gt = ground_truth(q)
    assert gt is not None and check(gt.text, want, "auto"), (q, gt)


def test_impossible_word_problem_not_guessed():
    assert ground_truth("Riya had 18 marbles and gave 45 to her friend. How many are left?") is None
