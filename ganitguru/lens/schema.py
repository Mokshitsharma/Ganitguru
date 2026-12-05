"""Strict JSON schema for one notebook page, as returned by the vision LLM.

Rule: never guess. Unreadable text is the string "unclear". Every field must be traceable to the page.
Two fields go beyond the brief's list because indicators need them in structured form:
  * hindi_gloss: yes/no/unclear (the brief's language_notes stays free text)
  * confidence: the extractor's own high/medium/low, used to route items to human review
"""
from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ItemType = Literal["definition", "computation", "word_problem", "comparison", "pattern", "puzzle", "table", "note",
                   "unclear"]
TeacherMark = Literal["tick", "cross", "correction", "none", "unclear"]
YesNo = Literal["yes", "no", "unclear"]
Confidence = Literal["high", "medium", "low"]
UNCLEAR = "unclear"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Strikethroughs(_Strict):
    count: int = Field(ge=0)
    crossed_out: list[str] = Field(default_factory=list, description="what was crossed out, as written")


class AlternativeMethod(_Strict):
    present: YesNo
    text: Optional[str] = None


class Item(_Strict):
    item_id: str = Field(min_length=1, description='as written, e.g. "2(b)"; "unclear" if not readable')
    item_type: ItemType
    question_text: Optional[str] = None
    student_steps: list[str] = Field(default_factory=list)
    final_answer: Optional[str] = None
    num_steps_shown: int = Field(ge=0)
    strikethroughs: Strikethroughs
    alternative_method: AlternativeMethod
    left_blank_or_question_mark: YesNo
    teacher_mark: TeacherMark
    teacher_correction_text: Optional[str] = None
    language_notes: Optional[str] = None
    hindi_gloss: YesNo = "no"
    spelling_errors: list[str] = Field(default_factory=list)
    legibility: Union[int, Literal["unclear"]]
    confidence: Confidence

    @field_validator("legibility")
    @classmethod
    def _leg(cls, v):
        if isinstance(v, int) and not 1 <= v <= 5:
            raise ValueError("legibility must be 1-5 or \"unclear\"")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        if self.num_steps_shown != len(self.student_steps):
            raise ValueError(f"item {self.item_id}: num_steps_shown={self.num_steps_shown} but student_steps has "
                             f"{len(self.student_steps)} entries; they must match")
        if self.strikethroughs.count < len(self.strikethroughs.crossed_out):
            raise ValueError(f"item {self.item_id}: strikethroughs.count is smaller than crossed_out list")
        return self


class PageExtraction(_Strict):
    page_no: Optional[str] = Field(None, description='printed/written notebook page number, "unclear" if unreadable')
    date: Optional[str] = None
    heading: Optional[str] = Field(None, description="chapter/topic heading as written")
    items: list[Item] = Field(default_factory=list)


def validate_page(data: dict) -> PageExtraction:
    return PageExtraction.model_validate(data)


def json_schema_text() -> str:
    import json
    return json.dumps(PageExtraction.model_json_schema(), ensure_ascii=False)
