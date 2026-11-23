"""The one output schema both engines return (validated with Pydantic)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ImageCheck(BaseModel):
    valid: bool
    is_maths_work: bool
    issues: list[str] = Field(default_factory=list)


class Handwriting(BaseModel):
    score_10: float = Field(ge=0, le=10)
    legibility: float = Field(ge=0, le=10)
    size_consistency: float = Field(ge=0, le=10)
    alignment: float = Field(ge=0, le=10)
    spacing: float = Field(ge=0, le=10)
    neatness: float = Field(ge=0, le=10)
    feedback: str


class Extracted(BaseModel):
    question: str
    student_steps: list[str] = Field(default_factory=list)
    student_answer: str = ""


class Solution(BaseModel):
    chapter: str = ""
    class_: int = Field(default=0, alias="class")
    steps: list[str] = Field(default_factory=list)
    final_answer: str = ""

    model_config = ConfigDict(populate_by_name=True)


class Evaluation(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    student_correct: Optional[bool] = None  # None when only a question was given (nothing to mark)
    first_wrong_step: Optional[int] = None
    marks: str = ""
    teacher_feedback: str = ""
    hint_for_next_time: str = ""
    step_status: list[str] = Field(default_factory=list)  # per student step: correct | wrong | unparseable
    model_judged: Optional[bool] = None  # True when an unreadable step meant the model chose first_wrong_step

    @field_validator("first_wrong_step", mode="before")
    @classmethod
    def _int_or_none(cls, v):
        if v in ("", "null", None):
            return None
        return int(v)


class Meta(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    engine: str
    lang: str = "en"
    model_confident: bool = True       # False when the model's answer disagreed with the verifier
    answer_verified_by: str = "none"   # "sympy" | "llm_checker" | "none"
    verifier_answer: Optional[str] = None
    model_answer: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    latency_s: Optional[float] = None
    notes: list[str] = Field(default_factory=list)


class TeacherResult(BaseModel):
    image_check: Optional[ImageCheck] = None  # None in text-only mode (ENABLE_VISION=false) / typed input
    handwriting: Optional[Handwriting] = None  # None for typed questions
    extracted: Extracted
    solution: Solution
    evaluation: Evaluation
    meta: Meta

    def to_json(self) -> dict:
        return self.model_dump(by_alias=True)
