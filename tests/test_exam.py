"""Exam-copy evaluation: scheme loading, step marks, segmentation, grading and exports."""
import io
import json
from pathlib import Path

import pytest

from ganitguru.exam.grade import class_report, copy_from_text, grade_copy, marks_csv, marks_xlsx, review_examples
from ganitguru.exam.marker import chain_statuses, mark_answer
from ganitguru.exam.models import MarkingScheme, SchemeQuestion, SchemeStep, StudentAnswer
from ganitguru.exam.scheme import check_scheme, load_scheme, scheme_from_csv
from ganitguru.exam.segment import segment_copy

DEMO = Path(__file__).resolve().parents[1] / "data" / "exam_demo"

Q1 = SchemeQuestion(qno="1", question="Evaluate: 3/4 + 5/6", max_marks=3, answer="19/12",
                    steps=[SchemeStep(expect="9/12 + 10/12", marks=1), SchemeStep(expect="19/12", marks=1, kind="A")])
Q2 = SchemeQuestion(qno="2", question="Solve: 2x + 3 = 11", max_marks=3, answer="x = 4",
                    steps=[SchemeStep(expect="2x = 11 - 3", marks=1), SchemeStep(expect="2x = 8", marks=1, kind="A")])
Q3 = SchemeQuestion(qno="3", question="Find the area of a rectangle of length 12 cm and breadth 5 cm", max_marks=2,
                    answer="60 sq cm", steps=[SchemeStep(formula="l x b", marks=1, kind="B")])
Q4 = SchemeQuestion(qno="4", question="A pen costs Rs 12. Find the cost of 7 pens.", max_marks=2, answer="84",
                    steps=[SchemeStep(expect="12 x 7", marks=1)])
Q5 = SchemeQuestion(qno="5", question="Simple interest on Rs 5000 at 8% per annum for 3 years", max_marks=4,
                    answer="1200", steps=[SchemeStep(formula="P x R x T / 100", marks=1, kind="B"),
                                          SchemeStep(expect="5000 x 8 x 3 / 100", marks=1),
                                          SchemeStep(expect="120000/100", marks=1)])


def mark(q, steps, answer=""):
    return mark_answer(q, StudentAnswer(qno=q.qno, steps=steps, answer=answer))


# ------------------------------------------------------------------ scheme
def test_marks_must_add_up():
    with pytest.raises(ValueError):
        SchemeQuestion(qno="1", question="x", max_marks=2, answer_marks=2, steps=[SchemeStep(expect="1", marks=1)])
    with pytest.raises(ValueError):
        SchemeQuestion(qno="1", question="x", max_marks=1, steps=[SchemeStep(expect="1", marks=2)])
    assert Q1.answer_marks == 1


def test_duplicate_qnos_rejected():
    with pytest.raises(ValueError):
        MarkingScheme(exam_id="e", title="t", questions=[Q1, Q1.model_copy(update={"qno": "Q1"})])


def test_check_scheme_fills_and_flags():
    s = MarkingScheme(exam_id="e", title="t", questions=[
        SchemeQuestion(qno="1", question="Find the HCF of 18 and 24", max_marks=2),
        SchemeQuestion(qno="2", question="Evaluate: 3/4 + 5/6", max_marks=2, answer="4/5"),
        SchemeQuestion(qno="3", question="Draw a line segment of 5 cm", max_marks=2)])
    rep = check_scheme(s)
    assert rep.filled == ["1"] and s.questions[0].answer == "6"
    assert rep.conflicts == [{"qno": "2", "scheme_answer": "4/5", "verifier_answer": "19/12"}]
    assert rep.missing_answer == ["3"] and not rep.ok


def test_scheme_from_csv():
    s = scheme_from_csv('qno,question,max_marks,answer,steps\n'
                        '1,"Evaluate: 3/4 + 5/6",3,19/12,"9/12 + 10/12 | 1 | M; 19/12 | 1 | A"\n'
                        '3,"Area of rectangle 12 cm by 5 cm",2,60 sq cm,"formula: l x b | 1 | B"\n')
    assert [q.qno for q in s.questions] == ["1", "3"]
    assert s.questions[0].steps[1].kind == "A" and s.questions[1].steps[0].formula == "l x b"
    assert s.max_total == 5


def test_demo_scheme_loads_and_verifies():
    s = load_scheme(DEMO / "scheme.json")
    rep = check_scheme(s)
    assert rep.ok and not rep.conflicts


# ------------------------------------------------------------------ marking rules
def test_full_marks_for_matching_working():
    r = mark(Q1, ["3/4 + 5/6 = 9/12 + 10/12", "= 19/12"])
    assert r.awarded == 3 and not r.needs_review and [s.how for s in r.step_awards] == ["matched", "matched"]


def test_value_points_in_any_order():
    assert mark(Q1, ["3/4+5/6 = 10/12 + 9/12", "=19/12"]).awarded == 3


def test_wrong_method_gets_nothing_not_even_follow_through():
    r = mark(Q1, ["3/4 + 5/6 = 8/10", "= 4/5"])
    assert r.awarded == 0 and r.first_wrong_step == 1 and r.answer_correct is False


def test_answer_without_working():
    r = mark(Q1, [], "19/12")
    assert r.awarded == 1 and r.needs_review and "correct answer without working" in r.review_reasons


def test_answer_only_allowed_when_scheme_says_so():
    q = SchemeQuestion(qno="5", question="Find the HCF of 18 and 24", max_marks=2, answer="6", require_working=False)
    assert mark(q, [], "6").awarded == 2


def test_equation_partial_marks():
    assert mark(Q2, ["2x = 11 - 3", "2x = 8", "x = 4"]).awarded == 3
    r = mark(Q2, ["2x = 11 - 3", "2x = 9", "x = 9/2"])
    assert r.awarded == 1 and r.first_wrong_step == 2
    assert mark(Q2, ["2x = 11 + 3", "2x = 14", "x = 7"]).awarded == 0


def test_accuracy_point_needs_simplified_value():
    r = mark(Q2, ["2x = 11 - 3", "x = 9"])  # never shows 2x = 8
    assert [s.awarded for s in r.step_awards] == [1, 0]


def test_alternative_method_full_marks():
    r = mark(Q2, ["x = (11 - 3)/2", "x = 4"])
    assert r.awarded == 3 and "alternative_method" in [s.how for s in r.step_awards]


def test_formula_b_mark_and_wrong_working():
    assert mark(Q3, ["Area = l x b", "= 12 x 5", "= 60 sq cm"]).awarded == 2
    r = mark(Q3, ["Area = l x b", "= 12 + 5", "= 17"])
    assert r.awarded == 1 and r.step_status[0] == "formula" and r.first_wrong_step == 2


def test_numeric_fallback_for_unparsed_questions():
    assert chain_statuses(["Cost = 12 x 7", "= 84"]) == ["correct", "correct"]
    assert chain_statuses(["Cost = 12 x 7", "= 74"]) == ["correct", "wrong"]
    r = mark(Q4, ["Cost = 12 x 7", "= 74"])
    assert r.awarded == 1 and r.first_wrong_step == 2 and "does not equal" in r.feedback
    assert mark(Q4, ["Cost = 7 x 12", "= Rs 84"]).awarded == 2


def test_late_slip_keeps_method_marks():
    r = mark(Q5, ["SI = P x R x T / 100", "= 5000 x 8 x 3 / 100", "= 120000/100", "= 1300"])
    assert r.awarded == 3 and r.first_wrong_step == 4 and r.answer_awarded == 0


def test_follow_through_after_early_slip():
    q = SchemeQuestion(qno="6", question="Simple interest on Rs 5000 at 8% per annum for 3 years", max_marks=4,
                       answer="1200", steps=[SchemeStep(expect="5000 x 8 x 3", marks=1, kind="A"),
                                             SchemeStep(expect="120000 / 100", marks=1, kind="M")])
    r = mark(q, ["5000 x 8 x 3 = 130000", "130000 / 100 = 1300"])
    assert r.step_awards[0].how == "wrong" and r.step_awards[1].how == "follow_through"
    assert r.awarded == 1 and "follow-through" in " ".join(r.review_reasons)


def test_blank_and_illegible():
    assert mark(Q1, []).attempted is False
    r = mark_answer(Q4, StudentAnswer(qno="4", steps=["12 x 7 = 8[?]"], ocr_confidence=0.5))
    assert r.needs_review and any("hard to read" in x for x in r.review_reasons)


def test_judge_only_on_review_and_never_applied():
    calls = []

    def judge(q, a, award):
        calls.append(q.qno)
        return {"marks": 3, "reason": "looks right"}

    r = mark_answer(Q1, StudentAnswer(qno="1", answer="19/12"), judge)
    assert calls == ["1"] and r.judge_suggestion["marks"] == 3 and r.awarded == 1
    mark_answer(Q1, StudentAnswer(qno="1", steps=["3/4 + 5/6 = 9/12 + 10/12", "= 19/12"]), judge)
    assert calls == ["1"]

    def broken(q, a, award):
        raise RuntimeError("provider down")

    r = mark_answer(Q1, StudentAnswer(qno="1", answer="19/12"), broken)
    assert "error" in r.judge_suggestion


# ------------------------------------------------------------------ segmentation
COPY = """Name: Riya  Roll 12
Q1. 3/4 + 5/6 = 9/12 + 10/12
= 19/12
Q.2
2x = 11 - 3
2x = 8
Ans: x = 4
3)
Area = l x b
12 x 5 = 60
4 (a) 12 x 7 = 84
(b) 5 + [?] = 9
"""


def test_segment_numbers_parts_and_answers():
    ans = {a.qno: a for a in segment_copy(COPY)}
    assert set(ans) == {"?", "1", "2", "3", "4a", "4b"}
    assert ans["1"].steps == ["3/4 + 5/6 = 9/12 + 10/12", "= 19/12"]
    assert ans["2"].answer == "x = 4" and ans["2"].steps == ["2x = 11 - 3", "2x = 8"]
    assert ans["3"].steps == ["Area = l x b", "12 x 5 = 60"]  # '12 x 5' is working, not question 12
    assert ans["4b"].ocr_confidence < 0.8


def test_segment_respects_expected_numbers():
    ans = [a.qno for a in segment_copy("1. 2 + 2 = 4\n7. this is not a question number\n", ["1", "2"])]
    assert ans == ["1"]


def test_copy_from_text_reads_header():
    s = load_scheme(DEMO / "scheme.json")
    c = copy_from_text(COPY, "c1", "s1", s)
    assert c.student_name == "Riya" and c.roll_no == "12"


# ------------------------------------------------------------------ grading and exports
@pytest.fixture
def demo():
    s = load_scheme(DEMO / "scheme.json")
    check_scheme(s)
    copies = {f.stem: copy_from_text(f.read_text(encoding="utf-8"), f.stem, f.stem, s)
              for f in sorted((DEMO / "copies").glob("*.txt"))}
    return s, copies, [grade_copy(s, c) for c in copies.values()]


def test_demo_totals(demo):
    _, _, res = demo
    assert {r.student_id: r.total for r in res} == {"S01": 12, "S02": 2, "S03": 7}
    assert [r.student_id for r in res if r.needs_review] == ["S03"]


def test_report_and_exports(demo):
    s, copies, res = demo
    rep = class_report(s, res)
    assert rep["copies"] == 3 and rep["highest"] == 12 and rep["lowest"] == 2
    assert {q["qno"]: q["full_marks"] for q in rep["questions"]}["1"] == 1
    csv_text = marks_csv(s, res)
    assert csv_text.splitlines()[0].startswith("roll_no,student_id,student_name,Q1 (3)")
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(marks_xlsx(s, res)))
    assert wb.sheetnames == ["Marks", "Question analysis", "Feedback"] and wb["Marks"].max_row == 4


def test_teacher_override_counts_and_exports(demo):
    s, copies, res = demo
    r = next(r for r in res if r.student_id == "S03")
    a = r.awards[0]
    a.teacher_override, a.teacher_note = 3, "working was on the rough page"
    assert r.total == 9
    ex = review_examples(s, copies, res)
    assert len(ex) == 1 and ex[0]["teacher_marks"] == 3 and ex[0]["auto_marks"] == 1
    json.dumps(ex)
