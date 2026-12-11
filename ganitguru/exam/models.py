"""Data model for exam-copy evaluation: marking scheme, a student's copy, and the marks awarded.

A marking scheme follows the CBSE pattern. Each question has value points (steps), each worth some marks:
  M  method mark: the right method was used. It can be earned by follow-through after an earlier error.
  A  accuracy mark: the value at that point is right. Never earned by follow-through.
  B  independent mark: a fact or formula stated on its own (e.g. "Area = l × b").
The final answer has its own marks (answer_marks). Step marks plus answer marks must equal max_marks.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

StepKind = Literal["M", "A", "B"]


class SchemeStep(BaseModel):
    desc: str = ""                      # what the examiner looks for, shown to the teacher
    expect: Optional[str] = None        # a value/expression/equation a student line must contain, e.g. "9/12 + 10/12"
    formula: Optional[str] = None       # for B marks: a formula line, compared as text, e.g. "l x b"
    marks: float = Field(gt=0)
    kind: StepKind = "M"


class SchemeQuestion(BaseModel):
    qno: str                            # "1", "4", "7b"
    question: str
    max_marks: float = Field(gt=0)
    answer: str = ""                    # filled from the verifier when empty and the question is parseable
    answer_kind: str = "auto"           # passed to verifier.compare
    answer_marks: Optional[float] = None  # default: max_marks minus the step marks
    steps: list[SchemeStep] = Field(default_factory=list)
    require_working: bool = True        # a correct answer with no working earns only answer_marks
    alternatives: list[str] = Field(default_factory=list)  # other accepted final answers
    topic: str = ""
    chapter: str = ""

    @model_validator(mode="after")
    def _marks_add_up(self):
        step_total = sum(s.marks for s in self.steps)
        if self.answer_marks is None:
            self.answer_marks = round(self.max_marks - step_total, 4)
        if self.answer_marks < 0:
            raise ValueError(f"Q{self.qno}: step marks ({step_total}) exceed max_marks ({self.max_marks})")
        if abs(step_total + self.answer_marks - self.max_marks) > 1e-6:
            raise ValueError(f"Q{self.qno}: step marks {step_total} + answer marks {self.answer_marks} "
                             f"!= max_marks {self.max_marks}")
        return self


class MarkingScheme(BaseModel):
    exam_id: str
    title: str
    class_: int = Field(default=6, alias="class")
    subject: str = "Mathematics"
    questions: list[SchemeQuestion]

    model_config = {"populate_by_name": True}

    @property
    def max_total(self) -> float:
        return sum(q.max_marks for q in self.questions)

    def get(self, qno: str) -> Optional[SchemeQuestion]:
        key = norm_qno(qno)
        return next((q for q in self.questions if norm_qno(q.qno) == key), None)

    @model_validator(mode="after")
    def _unique_qnos(self):
        seen = [norm_qno(q.qno) for q in self.questions]
        dup = {q for q in seen if seen.count(q) > 1}
        if dup:
            raise ValueError(f"duplicate question numbers: {sorted(dup)}")
        return self


def norm_qno(q: str) -> str:
    """'Q 3 (b)' / '3b' / '3.b' -> '3b'."""
    s = str(q).strip().lower()
    for ch in "q. ()-_:":
        s = s.replace(ch, "")
    return s


class StudentAnswer(BaseModel):
    qno: str
    steps: list[str] = Field(default_factory=list)
    answer: str = ""
    ocr_confidence: float = 1.0         # 1.0 for typed work; from the transcriber for photos
    raw_text: str = ""


class StudentCopy(BaseModel):
    copy_id: str
    student_id: str
    student_name: str = ""
    roll_no: str = ""
    answers: list[StudentAnswer] = Field(default_factory=list)
    pages: int = 0
    notes: list[str] = Field(default_factory=list)

    def get(self, qno: str) -> Optional[StudentAnswer]:
        key = norm_qno(qno)
        return next((a for a in self.answers if norm_qno(a.qno) == key), None)


class StepAward(BaseModel):
    desc: str
    kind: StepKind
    marks: float
    awarded: float
    how: str                            # matched | follow_through | alternative_method | not_shown | wrong


class QuestionAward(BaseModel):
    qno: str
    max_marks: float
    awarded: float
    attempted: bool
    answer_correct: Optional[bool]
    first_wrong_step: Optional[int] = None
    step_status: list[str] = Field(default_factory=list)
    step_awards: list[StepAward] = Field(default_factory=list)
    answer_awarded: float = 0
    confidence: float = 1.0
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    feedback: str = ""
    judge_suggestion: Optional[dict] = None  # optional LLM second opinion, never applied automatically
    teacher_override: Optional[float] = None
    teacher_note: str = ""

    @property
    def final(self) -> float:
        return self.awarded if self.teacher_override is None else self.teacher_override


class CopyResult(BaseModel):
    exam_id: str
    copy_id: str
    student_id: str
    student_name: str = ""
    roll_no: str = ""
    awards: list[QuestionAward]
    max_total: float

    @property
    def total(self) -> float:
        return round(sum(a.final for a in self.awards), 2)

    @property
    def needs_review(self) -> bool:
        return any(a.needs_review and a.teacher_override is None for a in self.awards)
