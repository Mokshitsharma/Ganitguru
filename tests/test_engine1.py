"""Engine 1 glue: OCR lines -> work, verifier finalize, and an end-to-end run when checkpoints exist."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from ganitguru.engine1.teacher import ScratchTeacher, find_llm_ckpt, ocr_to_work  # noqa: E402
from ganitguru.finalize import finalize  # noqa: E402
from ganitguru.schema import Evaluation, Extracted, ImageCheck, Meta, Solution, TeacherResult  # noqa: E402


@pytest.mark.parametrize("lines,q,steps,ans", [
    (["3/4+5/6=8/10"], "Evaluate: 3/4+5/6", ["3/4+5/6=8/10"], "8/10"),
    (["3/4+5/6", "=9/12+10/12", "=19/12"], "Evaluate: 3/4+5/6", ["=9/12+10/12", "=19/12"], "19/12"),
    (["2x+3=11", "2x=8", "x=4"], "Solve: 2x+3=11", ["2x=8", "x=4"], "4"),
    (["12×7"], "Evaluate: 12×7", [], ""),
    ([], "", [], ""),
])
def test_ocr_to_work(lines, q, steps, ans):
    assert ocr_to_work(lines) == (q, steps, ans)


def _res(q, model_ans, student_ans="", correct=None, steps=()):
    return TeacherResult(image_check=ImageCheck(valid=True, is_maths_work=True),
                         extracted=Extracted(question=q, student_steps=list(steps), student_answer=student_ans),
                         solution=Solution(final_answer=model_ans), evaluation=Evaluation(student_correct=correct,
                                                                                          marks="1/3"),
                         meta=Meta(engine="scratch"))


def test_finalize_keeps_right_answer():
    r = finalize(_res("Find the HCF of 12 and 18.", "6"))
    assert r.meta.model_confident and r.meta.answer_verified_by == "sympy" and r.solution.final_answer == "6"
    assert r.solution.chapter == "Prime Time" and r.solution.class_ == 6


def test_finalize_overrides_wrong_answer():
    r = finalize(_res("Evaluate: 3/4+5/6", "8/10"))
    assert not r.meta.model_confident and r.solution.final_answer == "19/12" and r.meta.model_answer == "8/10"


def test_finalize_remarks_student():
    r = finalize(_res("Solve: 2x+3=11", "x = 4", student_ans="4", correct=False, steps=["2x=8", "x=4"]))
    assert r.evaluation.student_correct is True and r.evaluation.marks == "3/3" and not r.meta.model_confident
    r = finalize(_res("Solve: 2x+3=11", "x = 4", student_ans="7", correct=None, steps=["2x=14", "x=7"]))
    # deterministic: 2x = 14 already has the wrong solution, so step 1 (not the last step) is first wrong
    assert r.evaluation.student_correct is False and r.evaluation.first_wrong_step == 1
    assert r.evaluation.step_status == ["wrong", "correct"] and r.evaluation.model_judged is False


def test_finalize_unparsed_question_is_flagged():
    r = finalize(_res("A poem about the moon", "42"))
    assert r.meta.answer_verified_by == "none" and any("not recognised" in n for n in r.meta.notes)


@pytest.mark.skipif(find_llm_ckpt() is None, reason="needs a trained LLM checkpoint")
def test_end_to_end_text_mode(monkeypatch):
    monkeypatch.setenv("ENABLE_VISION", "false")
    t = ScratchTeacher(device="cpu")
    r = t.evaluate(text="Find the HCF of 84 and 126.")
    assert r.solution.final_answer == "42"  # verifier guarantees this even if the model is wrong
    assert r.image_check is None and r.handwriting is None and r.evaluation.student_correct is None
    r = t.evaluate(text="Evaluate: 3/4 + 5/6", student_steps=["3/4 + 5/6 = 8/10", "= 4/5"])
    assert r.extracted.student_answer == "4/5" and r.evaluation.student_correct is False
    assert r.evaluation.first_wrong_step is not None
    TeacherResult.model_validate(r.to_json())
    with pytest.raises(ValueError, match="disabled"):
        t.evaluate(image=b"fake")


@pytest.mark.vision
@pytest.mark.skipif(find_llm_ckpt() is None or not Path("checkpoints/ocr/best.pt").exists(),
                    reason="needs trained LLM + OCR checkpoints")
def test_end_to_end_image():
    from _synth_pages import page
    t = ScratchTeacher(device="cpu")
    r2 = t.evaluate(image=page())
    TeacherResult.model_validate(r2.to_json())
    assert r2.handwriting is not None


@pytest.mark.parametrize("steps,answer,want", [
    (None, None, (None, None)),
    (["", "  "], "", (None, None)),
    (["2x = 8", "x = 4"], None, (["2x = 8", "x = 4"], "4")),
    (None, "19/12", (["19/12"], "19/12")),
    ([" 3/4+5/6=8/10 "], "4/5", (["3/4+5/6=8/10"], "4/5")),
])
def test_clean_student_work(steps, answer, want):
    from ganitguru.engine1.teacher import clean_student_work
    assert clean_student_work(steps, answer) == want


def test_flipped_verdict_rewrites_feedback_and_marks():
    """Live-run bug: model praised a wrong answer; verifier flips it -> words and marks must follow."""
    r = _res("Evaluate: 3/4+5/6", "19/12", student_ans="4/5", correct=True, steps=["3/4+5/6=8/10", "=4/5"])
    r.evaluation.teacher_feedback, r.evaluation.marks = "Very good! Your answer is right.", "3/3"
    r = finalize(r)
    ev = r.evaluation
    assert ev.student_correct is False and ev.first_wrong_step == 1  # 3/4+5/6=8/10 is already wrong
    assert "step 1" in ev.teacher_feedback and "19/12" in ev.teacher_feedback
    assert ev.marks == "0/3"
    r = _res("Evaluate: 3/4+5/6", "19/12", student_ans="4/5", correct=True, steps=["x", "y"])
    r.meta.lang = "hi"
    assert "सही उत्तर 19/12" in finalize(r).evaluation.teacher_feedback


def test_wrong_model_steps_hidden():
    r = _res("Find the HCF of 84 and 126.", "8")
    r.solution.steps = ["84 = 2 × 2 × 3 × 7", "HCF = 8"]
    r = finalize(r)
    # the model's wrong working is replaced by the verifier's worked steps (verifier/explain.py)
    assert r.solution.final_answer == "42"
    assert "HCF = 8" not in r.solution.steps
    assert r.solution.steps[-1] == "Answer: 42" and any("84 = 2 × 2 × 3 × 7" in s for s in r.solution.steps)
    assert "steps written by the verifier" in r.meta.notes


def test_wrong_model_steps_hidden_without_template():
    r = _res("Find the hypotenuse of a right-angled triangle whose legs are 3 cm and 4 cm.", "7 cm")
    r.solution.steps = ["3 + 4 = 7"]
    r = finalize(r)
    assert r.solution.final_answer == "5 cm" and len(r.solution.steps) == 1 and "checked answer" in r.solution.steps[0]


def test_drawing_question_not_guessed():
    r = _res("Explain how to draw a square of side 5 cm with a ruler and compass.", "0 cm")
    r.solution.steps = ["By the Baudhayana-Pythagoras theorem: other side² = 5² − 5²"]
    r = finalize(r)
    assert r.solution.final_answer == "" and "drawing" in r.solution.steps[0]


def test_drawing_question_has_no_feedback_quoting_an_answer():
    r = _res("Explain how to draw a square of side 5 cm with a ruler and compass.", "0 cm")
    r.evaluation.teacher_feedback = "Let's solve it step by step. The answer is 0 cm."
    r = finalize(r)
    assert r.evaluation.teacher_feedback == ""
