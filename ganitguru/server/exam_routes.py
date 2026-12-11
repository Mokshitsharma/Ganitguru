"""Teacher mode: exam-copy evaluation API (mounted by server/app.py).

GET  /exam                                         teacher page (static/exam.html)
GET  /exam-demo/{file}                             demo scheme and typed copies (data/exam_demo)
GET  /api/exams                                    list exams
POST /api/exams                                    create/replace an exam: JSON scheme body, or a file (json/yaml/csv)
GET  /api/exams/{exam_id}                          scheme + verifier check of the scheme
POST /api/exams/{exam_id}/copies/text              typed copies: {"copies": [{"student_id", "text", ...}]}
POST /api/exams/{exam_id}/copies/upload            scanned copies: PDF or images, one student per file
                                                   ('S07.pdf', or 'S07_p1.jpg' + 'S07_p2.jpg'); needs ENABLE_VISION
GET  /api/exams/{exam_id}/results                  every copy's marks
GET  /api/exams/{exam_id}/copies/{copy_id}         one copy: transcript, answers, marks
GET  /api/exams/{exam_id}/review                   answers waiting for the teacher
POST /api/exams/{exam_id}/copies/{copy_id}/override  {"qno", "marks", "note"}; marks=null clears it
POST /api/exams/{exam_id}/copies/{copy_id}/judge     {"qno"}: ask the LLM for a second opinion
POST /api/exams/{exam_id}/regrade                  re-mark every stored copy (keeps teacher overrides)
GET  /api/exams/{exam_id}/report                   class report (question-wise analysis)
GET  /api/exams/{exam_id}/marks.csv | marks.xlsx   marks sheet
GET  /api/exams/{exam_id}/labelled.jsonl           teacher-corrected answers, for training and evaluation
POST /api/students/{student_id}/plan?llm=false     tutor agent: weak topics + verified practice sets
GET  /api/students/{student_id}/plan               latest plan and practice history
GET  /api/practice/{set_id}                        practice questions (no answers)
POST /api/practice/{set_id}/answers                {"answers": {"1": "..."}}: marked by the verifier
GET  /api/traces/summary                           LLM/agent calls: count, errors, latency, tokens, cost
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import ValidationError

from ..config import vision_enabled
from ..exam.grade import class_report, copy_from_text, grade_copy, marks_csv, marks_xlsx, review_examples
from ..exam.models import CopyResult, MarkingScheme, norm_qno
from ..exam.scheme import check_scheme, load_scheme
from ..exam.store import DEFAULT_DB, ExamStore

STATIC = Path(__file__).parent / "static"
MAX_FILE = 25 * 1024 * 1024
router = APIRouter()
_state: dict = {}


def store() -> ExamStore:
    path = os.environ.get("GANITGURU_EXAM_DB") or DEFAULT_DB
    if _state.get("path") != str(path):
        _state["store"], _state["path"] = ExamStore(path), str(path)
    return _state["store"]


def _judge():
    if "judge" not in _state:
        from ..exam.judge import LLMJudge
        _state["judge"] = LLMJudge()
    return _state["judge"]


def _transcriber():
    if "transcriber" not in _state:
        from ..exam.transcribe import LLMTranscriber
        _state["transcriber"] = LLMTranscriber()
    return _state["transcriber"]


def _exam(exam_id: str) -> MarkingScheme:
    s = store().get_exam(exam_id)
    if s is None:
        raise HTTPException(404, f"no exam {exam_id!r}")
    return s


def _safe_id(v: str) -> str:
    v = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(v)).strip("-.")[:64]
    if not v:
        raise HTTPException(400, "empty id")
    return v


@router.get("/exam")
def exam_page():
    return FileResponse(STATIC / "exam.html")


DEMO = Path(__file__).resolve().parents[2] / "data" / "exam_demo"


@router.get("/exam-demo/{name:path}")
def demo_file(name: str):
    """The demo marking scheme and typed copies (data/exam_demo) for the 'Load demo exam' button."""
    p = (DEMO / name).resolve()
    if DEMO.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(p)


@router.get("/api/exams")
def list_exams():
    return store().list_exams()


@router.post("/api/exams")
async def create_exam(request: Request):
    ctype = request.headers.get("content-type", "")
    try:
        if ctype.startswith("multipart/"):
            form = await request.form()
            f = form.get("file")
            if f is None:
                raise HTTPException(400, "send the scheme as 'file' (json, yaml or csv)")
            text = (await f.read()).decode("utf-8-sig")
            fmt = Path(f.filename or "s.json").suffix.lstrip(".").lower() or "json"
            if fmt == "csv":
                from ..exam.scheme import scheme_from_csv
                scheme = scheme_from_csv(text, exam_id=_safe_id(form.get("exam_id") or "exam"),
                                         title=str(form.get("title") or "Exam"), class_=int(form.get("class") or 6))
            else:
                scheme = load_scheme(text + ("\n" if "\n" not in text else ""), fmt)
        else:
            scheme = MarkingScheme.model_validate(await request.json())
    except (ValidationError, ValueError, json.JSONDecodeError) as e:
        raise HTTPException(422, f"invalid marking scheme: {e}") from e
    scheme.exam_id = _safe_id(scheme.exam_id)
    rep = check_scheme(scheme, fill=True)
    store().save_exam(scheme)
    return {"exam_id": scheme.exam_id, "max_total": scheme.max_total, "check": rep.as_dict()}


@router.get("/api/exams/{exam_id}")
def get_exam(exam_id: str):
    s = _exam(exam_id)
    return {"scheme": json.loads(s.model_dump_json(by_alias=True)), "max_total": s.max_total,
            "check": check_scheme(s.model_copy(deep=True), fill=False).as_dict()}


def _grade_and_save(scheme: MarkingScheme, copy, source: str, transcript: str, judge: bool) -> CopyResult:
    st = store()
    old = st.get_result(scheme.exam_id, copy.copy_id)
    res = grade_copy(scheme, copy, _judge() if judge else None)
    if old:  # keep the teacher's decisions when a copy is uploaded again or re-marked
        prev = {norm_qno(a.qno): a for a in old.awards}
        for a in res.awards:
            p = prev.get(norm_qno(a.qno))
            if p and p.teacher_override is not None:
                a.teacher_override, a.teacher_note = p.teacher_override, p.teacher_note
    st.save_copy(scheme.exam_id, copy, source, transcript)
    st.save_result(res)
    return res


def _summary(r: CopyResult) -> dict:
    return {"copy_id": r.copy_id, "student_id": r.student_id, "student_name": r.student_name, "roll_no": r.roll_no,
            "total": r.total, "max_total": r.max_total, "needs_review": r.needs_review,
            "marks": {a.qno: a.final for a in r.awards}}


@router.post("/api/exams/{exam_id}/copies/text")
async def add_typed_copies(exam_id: str, request: Request, judge: bool = False):
    scheme = _exam(exam_id)
    body = await request.json()
    items = body.get("copies") if isinstance(body, dict) else body
    if not isinstance(items, list) or not items:
        raise HTTPException(400, 'send {"copies": [{"student_id": "S01", "text": "Q1. ..."}]}')
    out = []
    for it in items:
        if not isinstance(it, dict):
            raise HTTPException(400, "each copy must be an object with student_id and text")
        sid = _safe_id(it.get("student_id") or it.get("copy_id") or "")
        text = it.get("text")
        if not isinstance(text, str):
            raise HTTPException(400, f"copy {sid}: text must be a string")
        if not text.strip():
            raise HTTPException(400, f"copy {sid}: empty text")
        c = copy_from_text(text, _safe_id(it.get("copy_id") or sid), sid, scheme,
                           student_name=str(it.get("student_name") or ""), roll_no=str(it.get("roll_no") or ""))
        out.append(_summary(_grade_and_save(scheme, c, "typed", text, judge)))
    return {"graded": len(out), "results": out}


@router.post("/api/exams/{exam_id}/copies/upload")
async def upload_copies(exam_id: str, request: Request, judge: bool = False):
    scheme = _exam(exam_id)
    if not vision_enabled():
        raise HTTPException(400, "Scanned copies need ENABLE_VISION=true and a vision model (see README). "
                                 "Typed copies work without it: POST /api/exams/{id}/copies/text.")
    from ..exam.transcribe import split_upload
    form = await request.form()
    files: list[UploadFile] = [f for k, f in form.multi_items() if k in ("files", "file") and hasattr(f, "read")]
    if not files:
        raise HTTPException(400, "send one or more files as 'files'")
    groups: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    for f in files:
        data = await f.read()
        if len(data) > MAX_FILE:
            raise HTTPException(413, f"{f.filename}: over {MAX_FILE // 2**20} MB")
        stem = Path(f.filename or "copy").stem
        groups[_safe_id(re.split(r"_p(?:age)?\d+$", stem, flags=re.I)[0])].append((f.filename or stem, data))
    out = []
    for sid, parts in groups.items():
        pages: list[bytes] = []
        for name, data in sorted(parts):
            pages += split_upload(name, data)
        texts = _transcriber().transcribe(pages)
        transcript = "\n".join(t.text for t in texts if t.ok)
        c = copy_from_text(transcript, sid, sid, scheme,
                           student_name=next((t.student_name for t in texts if t.student_name), ""),
                           roll_no=next((t.roll_no for t in texts if t.roll_no), ""), pages=len(pages))
        bad = [f"page {t.page}: {', '.join(t.issues) or 'unreadable'}" for t in texts if not t.ok]
        c.notes += bad
        res = _grade_and_save(scheme, c, "upload", transcript, judge)
        out.append(_summary(res) | {"pages": len(pages), "page_problems": bad})
    return {"graded": len(out), "results": out}


@router.get("/api/exams/{exam_id}/results")
def results(exam_id: str):
    _exam(exam_id)
    return [_summary(r) for r in store().results(exam_id)]


@router.get("/api/exams/{exam_id}/copies/{copy_id}")
def get_copy(exam_id: str, copy_id: str):
    c = store().get_copy(exam_id, copy_id)
    r = store().get_result(exam_id, copy_id)
    if c is None or r is None:
        raise HTTPException(404, "no such copy")
    return {"copy": json.loads(c["copy"].model_dump_json()), "source": c["source"], "transcript": c["transcript"],
            "result": json.loads(r.model_dump_json()) | {"total": r.total, "needs_review": r.needs_review}}


@router.get("/api/exams/{exam_id}/review")
def review_queue(exam_id: str):
    _exam(exam_id)
    copies = store().copies(exam_id)
    out = []
    for r in store().results(exam_id):
        c = copies.get(r.copy_id)
        for a in r.awards:
            if a.needs_review and a.teacher_override is None:
                sa = c.get(a.qno) if c else None
                out.append({"copy_id": r.copy_id, "student_id": r.student_id, "student_name": r.student_name,
                            "qno": a.qno, "awarded": a.awarded, "max_marks": a.max_marks,
                            "confidence": a.confidence, "reasons": a.review_reasons,
                            "steps": sa.steps if sa else [], "answer": sa.answer if sa else "",
                            "step_status": a.step_status, "judge_suggestion": a.judge_suggestion})
    return sorted(out, key=lambda x: x["confidence"])


def _award(exam_id: str, copy_id: str, qno: str):
    r = store().get_result(exam_id, copy_id)
    if r is None:
        raise HTTPException(404, "no such copy")
    a = next((a for a in r.awards if norm_qno(a.qno) == norm_qno(qno)), None)
    if a is None:
        raise HTTPException(404, f"no question {qno!r} in this exam")
    return r, a


@router.post("/api/exams/{exam_id}/copies/{copy_id}/override")
async def override(exam_id: str, copy_id: str, request: Request):
    body = await request.json()
    r, a = _award(exam_id, copy_id, str(body.get("qno", "")))
    marks: Optional[float] = body.get("marks")
    if marks is not None:
        marks = float(marks)
        if not 0 <= marks <= a.max_marks or (marks * 2) % 1:
            raise HTTPException(422, f"marks must be between 0 and {a.max_marks:g}, in half marks")
    a.teacher_override, a.teacher_note = marks, str(body.get("note", ""))[:500]
    store().save_result(r)
    return _summary(r)


@router.post("/api/exams/{exam_id}/copies/{copy_id}/judge")
async def judge_one(exam_id: str, copy_id: str, request: Request):
    body = await request.json()
    scheme = _exam(exam_id)
    r, a = _award(exam_id, copy_id, str(body.get("qno", "")))
    c = store().get_copy(exam_id, copy_id)["copy"]
    from ..engine2.providers import AllProvidersFailed
    try:
        a.judge_suggestion = _judge()(scheme.get(a.qno), c.get(a.qno) or _blank(a.qno), a)
    except AllProvidersFailed as e:
        raise HTTPException(503, f"no LLM available: {str(e)[:300]}") from e
    store().save_result(r)
    return a.judge_suggestion


def _blank(qno: str):
    from ..exam.models import StudentAnswer
    return StudentAnswer(qno=qno)


@router.post("/api/exams/{exam_id}/regrade")
def regrade(exam_id: str):
    scheme = _exam(exam_id)
    st = store()
    out = []
    for cid, c in st.copies(exam_id).items():
        prev = st.get_copy(exam_id, cid)
        out.append(_summary(_grade_and_save(scheme, c, prev["source"], prev["transcript"], False)))
    return {"graded": len(out), "results": out}


@router.get("/api/exams/{exam_id}/report")
def report(exam_id: str):
    return class_report(_exam(exam_id), store().results(exam_id))


@router.get("/api/exams/{exam_id}/marks.csv")
def marks_sheet_csv(exam_id: str):
    s = _exam(exam_id)
    return PlainTextResponse(marks_csv(s, store().results(exam_id)), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{exam_id}-marks.csv"'})


@router.get("/api/exams/{exam_id}/marks.xlsx")
def marks_sheet_xlsx(exam_id: str):
    s = _exam(exam_id)
    return Response(marks_xlsx(s, store().results(exam_id)),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{exam_id}-marks.xlsx"'})


@router.get("/api/exams/{exam_id}/labelled.jsonl")
def labelled(exam_id: str):
    s = _exam(exam_id)
    rows = review_examples(s, store().copies(exam_id), store().results(exam_id))
    return PlainTextResponse("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
                             media_type="application/x-ndjson")


# ---------------------------------------------------------------- tutor agent and practice
@router.post("/api/students/{student_id}/plan")
def make_plan(student_id: str, llm: bool = False):
    """Weak topics and verified practice from the student's marked copies. llm=true runs the tool-calling
    agent (falls back to the rules planner if the LLM fails); the default uses the rules planner only."""
    from ..tutor.agent import TutorAgent
    pool = None
    if llm:
        pool = _state.get("pool")
        if pool is None:
            from ..engine2.providers import ProviderPool
            pool = _state["pool"] = ProviderPool()
    try:
        plan, sets = TutorAgent(store(), pool, use_llm=llm).plan(_safe_id(student_id))
    except LookupError as e:
        raise HTTPException(404, str(e)) from e
    store().save_plan(plan, sets)
    return json.loads(plan.model_dump_json()) | {"practice": {k: _public_set(v) for k, v in sets.items()}}


@router.get("/api/students/{student_id}/plan")
def latest_plan(student_id: str):
    p = store().latest_plan(student_id)
    if p is None:
        raise HTTPException(404, "no plan yet")
    return p | {"practice_history": store().practice_history(student_id)}


def _public_set(ps) -> dict:
    """A practice set as the student sees it: questions only, no answers."""
    return {"set_id": ps.set_id, "topic": ps.topic, "level": ps.level,
            "questions": [{"item": i, "question": it.question} for i, it in enumerate(ps.items, 1)]}


@router.get("/api/practice/{set_id}")
def get_practice(set_id: str):
    ps, res = store().get_practice(set_id)
    if ps is None:
        raise HTTPException(404, "no such practice set")
    return _public_set(ps) | {"result": res}


@router.post("/api/practice/{set_id}/answers")
async def answer_practice(set_id: str, request: Request):
    from ..tutor.agent import check_practice
    ps, _ = store().get_practice(set_id)
    if ps is None:
        raise HTTPException(404, "no such practice set")
    body = await request.json()
    answers = body.get("answers") if isinstance(body, dict) else None
    if not isinstance(answers, dict):
        raise HTTPException(400, 'send {"answers": {"1": "19/12", "2": "..."}}')
    res = check_practice(ps, {str(k): str(v) for k, v in answers.items()})
    store().save_practice_result(set_id, res)
    return res


@router.get("/api/traces/summary")
def traces_summary():
    from ..obs.trace import summary
    return summary()

