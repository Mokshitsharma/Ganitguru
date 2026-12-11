"""Load a marking scheme (JSON, YAML or CSV) and check it with the exact verifier.

CSV columns: qno, question, max_marks, answer (optional), steps (optional), answer_marks (optional), topic
  steps: value points separated by ';', each 'expect | marks | kind' (kind M, A or B; default M).
         For a B mark on a formula, write 'formula: l x b | 1 | B'.
  Example row:  3,"Evaluate: 3/4 + 5/6",3,19/12,"9/12 + 10/12 | 1 | M; 19/12 | 1 | A"
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..verifier import compare, ground_truth
from .models import MarkingScheme, SchemeQuestion, SchemeStep


@dataclass
class SchemeCheck:
    ok: bool
    filled: list[str] = field(default_factory=list)     # qnos whose answer the verifier filled in
    verified: list[str] = field(default_factory=list)   # qnos whose answer the verifier agrees with
    unverified: list[str] = field(default_factory=list)  # the verifier cannot read the question
    conflicts: list[dict] = field(default_factory=list)  # scheme answer disagrees with the verifier
    missing_answer: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def load_scheme(path_or_text: str | Path, fmt: str | None = None) -> MarkingScheme:
    p = Path(path_or_text) if not isinstance(path_or_text, str) or "\n" not in path_or_text else None
    if p is not None and p.exists():
        text, fmt = p.read_text(encoding="utf-8-sig"), fmt or p.suffix.lstrip(".").lower()
    else:
        text = str(path_or_text)
    fmt = (fmt or "json").lower()
    if fmt == "csv":
        return scheme_from_csv(text)
    data = yaml.safe_load(text) if fmt in ("yaml", "yml") else json.loads(text)
    return MarkingScheme.model_validate(data)


def scheme_from_csv(text: str, exam_id: str = "exam", title: str = "Exam", class_: int = 6) -> MarkingScheme:
    rows = list(csv.DictReader(io.StringIO(text)))
    qs = []
    for r in rows:
        r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
        steps = []
        for part in filter(None, (s.strip() for s in r.get("steps", "").split(";"))):
            bits = [b.strip() for b in part.split("|")]
            expect, marks, kind = bits[0], float(bits[1]) if len(bits) > 1 and bits[1] else 1.0, \
                (bits[2].upper() if len(bits) > 2 and bits[2] else "M")
            if expect.lower().startswith("formula:"):
                steps.append(SchemeStep(formula=expect.split(":", 1)[1].strip(), marks=marks, kind=kind,
                                        desc=expect))
            else:
                steps.append(SchemeStep(expect=expect, marks=marks, kind=kind, desc=expect))
        qs.append(SchemeQuestion(qno=r["qno"], question=r["question"], max_marks=float(r["max_marks"]),
                                 answer=r.get("answer", ""), steps=steps, topic=r.get("topic", ""),
                                 answer_marks=float(r["answer_marks"]) if r.get("answer_marks") else None))
    exam_id = rows[0].get("exam_id", exam_id) if rows and rows[0].get("exam_id") else exam_id
    return MarkingScheme(exam_id=exam_id, title=title, questions=qs, **{"class": class_})


def check_scheme(scheme: MarkingScheme, fill: bool = True) -> SchemeCheck:
    """Compare every answer with the verifier. Fills empty answers in place when fill=True."""
    rep = SchemeCheck(ok=True)
    for q in scheme.questions:
        truth = ground_truth(q.question)
        if truth is None:
            rep.unverified.append(q.qno)
            if not q.answer:
                rep.missing_answer.append(q.qno)
            continue
        if not q.answer:
            if fill:
                q.answer, q.answer_kind = truth.text, truth.kind
                rep.filled.append(q.qno)
            else:
                rep.missing_answer.append(q.qno)
            continue
        if compare(q.answer, truth.text, truth.kind).equal or compare(q.answer, truth.text, "auto").equal:
            rep.verified.append(q.qno)
        else:
            rep.conflicts.append({"qno": q.qno, "scheme_answer": q.answer, "verifier_answer": truth.text})
    rep.ok = not rep.conflicts and not rep.missing_answer
    return rep
