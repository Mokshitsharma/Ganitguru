"""Grade whole copies, build the class report, and export marks sheets.

    python -m ganitguru.exam.grade --scheme data/exam_demo/scheme.json --copies data/exam_demo/copies \
        --out results/exam_demo
Each file in --copies is one student's copy as text (<student_id>.txt) or JSON (StudentCopy).
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from statistics import mean, median
from typing import Callable, Optional

from .marker import mark_answer
from .models import CopyResult, MarkingScheme, StudentCopy, norm_qno
from .segment import segment_copy


def copy_from_text(text: str, copy_id: str, student_id: str, scheme: MarkingScheme, student_name: str = "",
                   roll_no: str = "", pages: int = 0) -> StudentCopy:
    answers = segment_copy(text, [q.qno for q in scheme.questions])
    notes = []
    stray = [a for a in answers if a.qno == "?"]
    head = " ".join(stray[0].steps) if stray else ""
    m = re.search(r"(?i)\bname\s*[:\-]?\s*([A-Za-z][A-Za-z .]*?)\s*(?=\broll\b|$|,)", head)
    if m and not student_name:
        student_name = m.group(1).strip()
    m = re.search(r"(?i)\broll\s*(?:no\.?)?\s*[:\-]?\s*(\w+)", head)
    if m and not roll_no:
        roll_no = m.group(1)
    if stray and any(s.strip() for s in stray[0].steps):
        notes.append("text before the first question number: " + " / ".join(stray[0].steps)[:200])
    return StudentCopy(copy_id=copy_id, student_id=student_id, student_name=student_name, roll_no=roll_no,
                       answers=[a for a in answers if a.qno != "?"], pages=pages, notes=notes)


def grade_copy(scheme: MarkingScheme, copy: StudentCopy, judge: Optional[Callable] = None) -> CopyResult:
    awards = [mark_answer(q, copy.get(q.qno), judge) for q in scheme.questions]
    extra = [a.qno for a in copy.answers if scheme.get(a.qno) is None]
    if extra:
        copy.notes.append(f"answers to questions not in the scheme: {extra}")
    return CopyResult(exam_id=scheme.exam_id, copy_id=copy.copy_id, student_id=copy.student_id,
                      student_name=copy.student_name, roll_no=copy.roll_no, awards=awards,
                      max_total=scheme.max_total)


def class_report(scheme: MarkingScheme, results: list[CopyResult]) -> dict:
    """Question-wise analysis: average, full-marks share, attempt rate, and the commonest first-wrong step."""
    totals = [r.total for r in results]
    qrep = []
    for q in scheme.questions:
        aws = [next(a for a in r.awards if norm_qno(a.qno) == norm_qno(q.qno)) for r in results]
        got = [a.final for a in aws]
        attempted = [a for a in aws if a.attempted]
        fws = [a.first_wrong_step for a in attempted if a.first_wrong_step]
        qrep.append({
            "qno": q.qno, "topic": q.topic or q.chapter, "max": q.max_marks,
            "average": round(mean(got), 2) if got else 0,
            "average_pct": round(100 * mean(got) / q.max_marks, 1) if got else 0,
            "full_marks": sum(1 for g in got if g >= q.max_marks),
            "zero": sum(1 for g in got if g == 0),
            "attempted": len(attempted),
            "needs_review": sum(1 for a in aws if a.needs_review and a.teacher_override is None),
            "commonest_first_wrong_step": max(set(fws), key=fws.count) if fws else None,
        })
    weakest = sorted(qrep, key=lambda x: x["average_pct"])[:3]
    return {
        "exam_id": scheme.exam_id, "title": scheme.title, "copies": len(results), "max_total": scheme.max_total,
        "average": round(mean(totals), 2) if totals else 0,
        "median": round(median(totals), 2) if totals else 0,
        "highest": max(totals) if totals else 0, "lowest": min(totals) if totals else 0,
        "copies_needing_review": sum(1 for r in results if r.needs_review),
        "questions": qrep,
        "weakest_questions": [w["qno"] for w in weakest],
    }


def marks_rows(scheme: MarkingScheme, results: list[CopyResult]) -> tuple[list[str], list[list]]:
    head = ["roll_no", "student_id", "student_name"] + [f"Q{q.qno} ({q.max_marks:g})" for q in scheme.questions] + \
           [f"total ({scheme.max_total:g})", "needs_review"]
    rows = []
    for r in sorted(results, key=lambda r: (r.roll_no or "", r.student_id)):
        by = {norm_qno(a.qno): a for a in r.awards}
        rows.append([r.roll_no, r.student_id, r.student_name] +
                    [by[norm_qno(q.qno)].final for q in scheme.questions] + [r.total, "yes" if r.needs_review else ""])
    return head, rows


def marks_csv(scheme: MarkingScheme, results: list[CopyResult]) -> str:
    head, rows = marks_rows(scheme, results)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


def marks_xlsx(scheme: MarkingScheme, results: list[CopyResult]) -> bytes:
    """Sheet 1 marks, sheet 2 question analysis, sheet 3 feedback per answer."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "Marks"
    head, rows = marks_rows(scheme, results)
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True)
    amber = PatternFill("solid", fgColor="FFF2CC")
    for row in rows:
        ws.append(row)
        if row[-1]:
            for c in ws[ws.max_row]:
                c.fill = amber
    rep = class_report(scheme, results)
    ws2 = wb.create_sheet("Question analysis")
    cols = ["qno", "topic", "max", "average", "average_pct", "full_marks", "zero", "attempted", "needs_review",
            "commonest_first_wrong_step"]
    ws2.append(cols)
    for c in ws2[1]:
        c.font = Font(bold=True)
    for q in rep["questions"]:
        ws2.append([q[k] for k in cols])
    ws3 = wb.create_sheet("Feedback")
    ws3.append(["roll_no", "student_id", "qno", "marks", "max", "first_wrong_step", "feedback", "review_reasons"])
    for c in ws3[1]:
        c.font = Font(bold=True)
    for r in results:
        for a in r.awards:
            ws3.append([r.roll_no, r.student_id, a.qno, a.final, a.max_marks, a.first_wrong_step, a.feedback,
                        "; ".join(a.review_reasons)])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def review_examples(scheme: MarkingScheme, copies: dict[str, StudentCopy], results: list[CopyResult]) -> list[dict]:
    """Teacher-corrected answers as labelled examples (JSONL rows) for later training and evaluation."""
    out = []
    for r in results:
        c = copies.get(r.copy_id)
        for a in r.awards:
            if a.teacher_override is None or c is None:
                continue
            q, sa = scheme.get(a.qno), c.get(a.qno)
            out.append({"exam_id": scheme.exam_id, "qno": a.qno, "question": q.question if q else "",
                        "scheme": q.model_dump() if q else None, "student_steps": sa.steps if sa else [],
                        "student_answer": sa.answer if sa else "", "auto_marks": a.awarded,
                        "teacher_marks": a.teacher_override, "teacher_note": a.teacher_note,
                        "review_reasons": a.review_reasons})
    return out


def main():
    import argparse

    from .scheme import check_scheme, load_scheme
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--copies", required=True, help="folder of <student_id>.txt or .json copies")
    ap.add_argument("--out", default="results/exam")
    a = ap.parse_args()
    scheme = load_scheme(Path(a.scheme))
    print("scheme check:", json.dumps(check_scheme(scheme).as_dict()))
    results = []
    for f in sorted(Path(a.copies).iterdir()):
        if f.suffix == ".json":
            c = StudentCopy.model_validate_json(f.read_text(encoding="utf-8"))
        elif f.suffix == ".txt":
            c = copy_from_text(f.read_text(encoding="utf-8"), f.stem, f.stem, scheme)
        else:
            continue
        results.append(grade_copy(scheme, c))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "marks.csv").write_text(marks_csv(scheme, results), encoding="utf-8")
    (out / "marks.xlsx").write_bytes(marks_xlsx(scheme, results))
    rep = class_report(scheme, results)
    (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "results.json").write_text(json.dumps([r.model_dump() for r in results], indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(marks_csv(scheme, results))
    print(json.dumps({k: rep[k] for k in ("average", "median", "copies_needing_review", "weakest_questions")}))


if __name__ == "__main__":
    main()
