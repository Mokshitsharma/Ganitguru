"""Deterministic step checking (verifier.check_steps) and how finalize uses it."""
import pytest

from ganitguru.finalize import finalize
from ganitguru.schema import Evaluation, Extracted, Meta, Solution, TeacherResult
from ganitguru.verifier import check_steps

# (question, student steps, expected first wrong step or None)
CASES = [
    # ---- fractions
    ("Evaluate: 3/4 + 5/6", ["3/4 + 5/6 = 8/10", "= 4/5"], 1),  # adds denominators
    ("Evaluate: 3/4 + 5/6", ["3/4 + 5/6 = 9/12 + 10/12", "= 19/12", "= 1 7/12"], None),
    ("Evaluate: 3/4 + 5/6", ["3/4 + 5/6 = 9/12 + 10/12", "= 19/24"], 2),  # adds denominators in step 2
    ("Evaluate: 2/3 × 3/4", ["2/3 × 3/4 = 6/12", "= 1/2"], None),
    ("Evaluate: 2/3 ÷ 4/9", ["2/3 ÷ 4/9 = 2/3 × 4/9", "= 8/27"], 1),  # forgot to flip
    ("Evaluate: 2/3 ÷ 4/9", ["2/3 ÷ 4/9 = 2/3 × 9/4", "= 18/12", "= 3/2"], None),
    ("Add: 1 1/2 + 2 1/4", ["1 1/2 + 2 1/4 = 3/2 + 9/4", "= 6/4 + 9/4", "= 3 2/6"], 3),
    ("Evaluate: 5/6 - 1/4", ["5/6 - 1/4 = 10/12 - 3/12", "= 7/12"], None),
    # ---- integers / order of operations
    ("Evaluate: (-8) - (-15)", ["(-8) - (-15) = -8 + 15", "= 7"], None),
    ("Evaluate: (-8) - (-15)", ["(-8) - (-15) = -8 - 15", "= -23"], 1),  # minus of a minus
    ("Evaluate: (-6) × 7", ["(-6) × 7 = 42"], 1),  # sign rule
    ("Evaluate: 18 + 6 × 4", ["18 + 6 × 4 = 18 + 24", "= 42"], None),
    ("Evaluate: 18 + 6 × 4", ["18 + 6 × 4 = 24 × 4", "= 96"], 1),  # left to right instead of × first
    ("Evaluate: 18 + 6 × 4", ["18 + 6 × 4 = 18 + 24", "= 32"], 2),  # addition slip
    ("Evaluate: 25 - 4 × 3 + 2", ["25 - 12 + 2", "= 13 + 2", "= 16"], 3),  # error in step 3
    ("Evaluate: 4587 + 2765", ["4587 + 2765 = 7352"], None),
    ("Evaluate: 4587 + 2765", ["4587 + 2765 = 7252"], 1),  # dropped a carry
    # ---- algebra
    ("Solve: 2x + 3 = 11", ["2x = 8", "x = 4"], None),
    ("Solve: 2x + 3 = 11", ["2x = 11 + 3", "2x = 14", "x = 7"], 1),  # transposed without changing sign
    ("Solve: 2x + 3 = 11", ["2x = 8", "x = 6"], 2),  # division slip
    ("Solve: 5y - 7 = 3y + 9", ["5y - 3y = 9 + 7", "2y = 16", "y = 8"], None),
    ("Solve: 5y - 7 = 3y + 9", ["5y - 3y = 9 + 7", "2y = 16", "y = 18"], 3),
    ("Solve: 3x + 7 = 25", ["3x = 25 - 7 = 18", "x = 6"], None),
    ("Expand: 3(x + 2)", ["3(x + 2) = 3x + 6"], None),
    ("Expand: 3(x + 2)", ["3(x + 2) = 3x + 2"], 1),  # multiplied only the first term
    ("Expand: (x + 3)(x - 5)", ["(x + 3)(x - 5) = x² - 5x + 3x - 15", "= x² - 2x - 15"], None),
    ("Expand: (x + 3)(x - 5)", ["(x + 3)(x - 5) = x² - 5x + 3x - 15", "= x² + 2x - 15"], 2),
    ("Simplify: 3x + 4y − 2x − 5y", ["= x - y"], None),
    ("Simplify: 3x + 4y − 2x − 5y", ["= 5x - y"], 1),
    # ---- percentages / money
    ("What is 15% of 640?", ["15% of 640 = 15/100 × 640", "= 9600/100", "= 96"], None),
    ("What is 15% of 640?", ["15% of 640 = 640 ÷ 15", "= 128/3"], 1),
    ("What is 25% of 480?", ["25/100 × 480 = 12000/100", "= 1200"], 2),
    ("Find the simple interest on ₹5000 at 8% per annum for 3 years.",
     ["SI = (5000 × 8 × 3)/100", "= 120000/100", "= ₹1200"], None),
    ("Find the simple interest on ₹5000 at 8% per annum for 3 years.",
     ["SI = (5000 × 8 × 3)/100", "= 120000/100", "= ₹12000"], 3),
    # ---- units
    ("Convert 2.5 km to m", ["2.5 km = 2.5 × 1000 m", "= 2500 m"], None),
    ("Convert 2.5 km to m", ["2.5 km = 2.5 × 100 m", "= 250 m"], 1),
    ("Convert 2.5 km to m", ["2.5 km = 2500"], None),  # number written in the target unit
    ("Convert 3 m into cm", ["3 m = 3 × 100 cm", "= 30 cm"], 2),
    ("Express 4500 g in kg", ["4500 g = 4500 ÷ 1000 kg", "= 4.5 kg"], None),
    ("Express 4500 g in kg", ["4500 g = 4500 ÷ 1000 kg", "= 45 kg"], 2),
    ("Find the area of a rectangle with length 16 m and breadth 2 m.", ["Area = 16 × 2", "= 32 m²"], None),
    ("Find the area of a rectangle with length 16 m and breadth 2 m.", ["Area = 2 × (16 + 2)", "= 36 m²"], 1),
    ("Find the complement of 27°.", ["90° − 27° = 63°"], None),
    ("Find the complement of 27°.", ["180° − 27° = 153°"], 1),
    # ---- working that is about a different quantity (factorisations): checked for consistency
    ("Find the HCF of 84 and 126.", ["84 = 2 × 2 × 3 × 7", "126 = 2 × 3 × 3 × 7", "HCF = 2 × 3 × 7 = 42"], None),
    ("Find the HCF of 84 and 126.", ["84 = 2 × 2 × 3 × 5", "126 = 2 × 3 × 3 × 7"], 1),
]


@pytest.mark.parametrize("question,steps,want", CASES, ids=[f"{q[:28]}|{len(s)}|{w}" for q, s, w in CASES])
def test_first_wrong_step(question, steps, want):
    r = check_steps(question, steps)
    assert r.first_wrong == want, [(s.status, s.reason) for s in r.steps]
    assert r.first_unparseable is None


def test_case_count():
    assert len(CASES) >= 30


def test_the_headline_case():
    r = check_steps("Evaluate: 3/4 + 5/6", ["3/4 + 5/6 = 8/10"])
    assert r.first_wrong == 1 and r.statuses == ["wrong"]


def test_statuses_include_unparseable():
    r = check_steps("Evaluate: 3/4 + 5/6", ["LCM of 4 and 6 is 12", "3/4 + 5/6 = 9/12 + 10/12", "= 19/12"])
    assert r.statuses == ["unparseable", "correct", "correct"]
    assert r.first_wrong is None and r.first_unparseable == 1


def test_formula_letters_in_number_sum_are_unparseable_not_wrong():
    r = check_steps("Find the area of a rectangle with length 16 m and breadth 2 m.", ["Area = l × b", "= 16 × 2 = 32"])
    assert r.statuses[0] == "unparseable" and r.first_wrong is None


def test_x_as_multiplication_sign_in_numeric_sums():
    assert check_steps("Evaluate: 12 × 7", ["12 x 7 = 84"]).first_wrong is None
    assert check_steps("Evaluate: 12 × 7", ["12 x 7 = 74"]).first_wrong == 1


# ------------------------------------------------------------------ finalize: who decides what
def _res(q, steps, answer, model_correct=False, model_fws=None, feedback="model text", lang="en"):
    return TeacherResult(
        extracted=Extracted(question=q, student_steps=steps, student_answer=answer),
        solution=Solution(final_answer=""),
        evaluation=Evaluation(student_correct=model_correct, first_wrong_step=model_fws, marks="1/3",
                              teacher_feedback=feedback, hint_for_next_time="model hint"),
        meta=Meta(engine="test", lang=lang))


def test_checker_overrides_model_step_and_model_explains_it():
    calls = []

    def explain(k):
        calls.append(k)
        return f"explanation for step {k}", "hint"
    r = finalize(_res("Evaluate: 3/4 + 5/6", ["3/4 + 5/6 = 8/10", "= 4/5"], "4/5", model_fws=2), explain=explain)
    ev = r.evaluation
    assert ev.first_wrong_step == 1 and ev.model_judged is False and ev.step_status == ["wrong", "correct"]
    assert calls == [1] and ev.teacher_feedback.startswith("explanation for step 1")
    assert ev.marks == "0/3" and not r.meta.model_confident


def test_model_words_kept_when_it_agrees():
    r = finalize(_res("Evaluate: 3/4 + 5/6", ["3/4 + 5/6 = 8/10"], "8/10", model_fws=1), explain=lambda k: 1 / 0)
    assert r.evaluation.teacher_feedback.startswith("model text") and r.evaluation.first_wrong_step == 1


def test_unparseable_before_mistake_falls_back_to_model():
    steps = ["LCM of 4 and 6 is 12", "3/4 = 9/12 and 5/6 = 10/12", "9/12 + 10/12 = 19/24"]
    r = finalize(_res("Evaluate: 3/4 + 5/6", steps, "19/24", model_fws=3))
    ev = r.evaluation
    assert ev.model_judged is True and ev.first_wrong_step == 3 and ev.student_correct is False
    assert ev.step_status[0] == "unparseable"


def test_template_when_no_explainer():
    r = finalize(_res("Solve: 2x + 3 = 11", ["2x = 14", "x = 7"], "7", model_fws=2, lang="hi"))
    assert r.evaluation.first_wrong_step == 1 and "चरण 1" in r.evaluation.teacher_feedback


def test_correct_work_gets_full_marks():
    r = finalize(_res("Solve: 2x + 3 = 11", ["2x = 8", "x = 4"], "4", model_correct=False, model_fws=2))
    ev = r.evaluation
    assert ev.student_correct is True and ev.first_wrong_step is None and ev.marks == "3/3"
    assert ev.model_judged is False


def test_question_without_working_is_untouched():
    r = finalize(_res("Find the HCF of 12 and 18.", [], "", model_correct=None))
    assert r.evaluation.step_status == [] and r.evaluation.model_judged is None


def test_model_explanation_cannot_contradict_verified_facts():
    from ganitguru.finalize import safe_explanation
    # wrong step number -> rejected
    assert safe_explanation("In step 1, you added the denominators.", 2, "19/12", "en") is None
    # wrong answer sentence -> replaced by the verified one
    s = safe_explanation("In step 2, you divided wrongly. The correct answer is 29/12.", 2, "19/12", "en")
    assert "29/12" not in s and s.endswith("The correct answer is 19/12.")
    assert safe_explanation("चरण 3 में गलती है। सही उत्तर 5 है।", 3, "7", "hi").endswith("सही उत्तर 7 है।")


def test_rejected_explanation_falls_back_to_template():
    r = finalize(_res("Solve: 2x + 3 = 11", ["2x = 8", "x = 6"], "6", model_fws=None),
                 explain=lambda k: ("In step 1, the sign is wrong. The correct answer is 1/1.", "hint"))
    ev = r.evaluation
    assert ev.first_wrong_step == 2 and "step 2" in ev.teacher_feedback and "1/1" not in ev.teacher_feedback
    assert any("rejected" in n for n in r.meta.notes)
