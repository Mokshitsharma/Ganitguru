"""SQLite store for exams: the scheme, each copy (its transcribed text and answers) and each result.

Objects are stored as JSON next to a few indexed columns; the Pydantic models stay the source of truth.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .models import CopyResult, MarkingScheme, StudentCopy

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "exams.db"
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS exams (
    exam_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    title TEXT NOT NULL,
    scheme_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS copies (
    exam_id TEXT NOT NULL,
    copy_id TEXT NOT NULL,
    student_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,              -- typed | upload
    transcript TEXT NOT NULL DEFAULT '',
    copy_json TEXT NOT NULL,
    PRIMARY KEY (exam_id, copy_id)
);
CREATE TABLE IF NOT EXISTS results (
    exam_id TEXT NOT NULL,
    copy_id TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    total REAL NOT NULL,
    needs_review INTEGER NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (exam_id, copy_id)
);
CREATE TABLE IF NOT EXISTS practice_sets (
    set_id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    set_json TEXT NOT NULL,
    result_json TEXT
);
CREATE TABLE IF NOT EXISTS plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    plan_json TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ExamStore:
    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    # ---------------------------------------------------------------- exams
    def save_exam(self, scheme: MarkingScheme) -> None:
        with _lock, self._conn() as c:
            c.execute("INSERT INTO exams (exam_id, created_at, title, scheme_json) VALUES (?,?,?,?) "
                      "ON CONFLICT(exam_id) DO UPDATE SET title=excluded.title, scheme_json=excluded.scheme_json",
                      (scheme.exam_id, _now(), scheme.title, scheme.model_dump_json(by_alias=True)))

    def get_exam(self, exam_id: str) -> Optional[MarkingScheme]:
        with self._conn() as c:
            r = c.execute("SELECT scheme_json FROM exams WHERE exam_id = ?", (exam_id,)).fetchone()
        return MarkingScheme.model_validate_json(r["scheme_json"]) if r else None

    def list_exams(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT e.exam_id, e.title, e.created_at, COUNT(DISTINCT cp.copy_id) AS copies, "
                "COUNT(DISTINCT CASE WHEN r.needs_review = 1 THEN r.copy_id END) AS needs_review "
                "FROM exams e LEFT JOIN copies cp ON cp.exam_id = e.exam_id "
                "LEFT JOIN results r ON r.exam_id = e.exam_id "
                "GROUP BY e.exam_id ORDER BY e.created_at DESC").fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- copies
    def save_copy(self, exam_id: str, copy: StudentCopy, source: str = "typed", transcript: str = "") -> None:
        with _lock, self._conn() as c:
            c.execute("INSERT INTO copies (exam_id, copy_id, student_id, created_at, source, transcript, copy_json) "
                      "VALUES (?,?,?,?,?,?,?) ON CONFLICT(exam_id, copy_id) DO UPDATE SET "
                      "student_id=excluded.student_id, source=excluded.source, transcript=excluded.transcript, "
                      "copy_json=excluded.copy_json",
                      (exam_id, copy.copy_id, copy.student_id, _now(), source, transcript, copy.model_dump_json()))

    def get_copy(self, exam_id: str, copy_id: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM copies WHERE exam_id = ? AND copy_id = ?", (exam_id, copy_id)).fetchone()
        if not r:
            return None
        return {"copy": StudentCopy.model_validate_json(r["copy_json"]), "source": r["source"],
                "transcript": r["transcript"]}

    def copies(self, exam_id: str) -> dict[str, StudentCopy]:
        with self._conn() as c:
            rows = c.execute("SELECT copy_json FROM copies WHERE exam_id = ? ORDER BY copy_id", (exam_id,)).fetchall()
        out = [StudentCopy.model_validate_json(r["copy_json"]) for r in rows]
        return {x.copy_id: x for x in out}

    # ---------------------------------------------------------------- results
    def save_result(self, r: CopyResult) -> None:
        with _lock, self._conn() as c:
            c.execute("INSERT INTO results (exam_id, copy_id, updated_at, total, needs_review, result_json) "
                      "VALUES (?,?,?,?,?,?) ON CONFLICT(exam_id, copy_id) DO UPDATE SET updated_at=excluded.updated_at, "
                      "total=excluded.total, needs_review=excluded.needs_review, result_json=excluded.result_json",
                      (r.exam_id, r.copy_id, _now(), r.total, int(r.needs_review), r.model_dump_json()))

    def get_result(self, exam_id: str, copy_id: str) -> Optional[CopyResult]:
        with self._conn() as c:
            r = c.execute("SELECT result_json FROM results WHERE exam_id = ? AND copy_id = ?",
                          (exam_id, copy_id)).fetchone()
        return CopyResult.model_validate_json(r["result_json"]) if r else None

    def results(self, exam_id: str) -> list[CopyResult]:
        with self._conn() as c:
            rows = c.execute("SELECT result_json FROM results WHERE exam_id = ? ORDER BY copy_id", (exam_id,)).fetchall()
        return [CopyResult.model_validate_json(r["result_json"]) for r in rows]

    def history(self, student_id: str) -> list[CopyResult]:
        """Every graded copy of one student, oldest first (used by the tutor agent)."""
        with self._conn() as c:
            rows = c.execute("SELECT r.result_json FROM results r JOIN copies cp ON cp.exam_id = r.exam_id AND "
                             "cp.copy_id = r.copy_id WHERE cp.student_id = ? ORDER BY cp.created_at, r.exam_id",
                             (student_id,)).fetchall()
        return [CopyResult.model_validate_json(r["result_json"]) for r in rows]

    def dump(self, exam_id: str) -> dict:
        return {"exam": json.loads(self.get_exam(exam_id).model_dump_json(by_alias=True)),
                "results": [json.loads(r.model_dump_json()) for r in self.results(exam_id)]}

    # ---------------------------------------------------------------- tutor: plans and practice sets
    def save_plan(self, plan, sets: dict) -> None:
        with _lock, self._conn() as c:
            c.execute("INSERT INTO plans (student_id, created_at, plan_json) VALUES (?,?,?)",
                      (plan.student_id, _now(), plan.model_dump_json()))
            for ps in sets.values():
                c.execute("INSERT OR REPLACE INTO practice_sets (set_id, student_id, created_at, set_json) VALUES (?,?,?,?)",
                          (ps.set_id, ps.student_id, _now(), ps.model_dump_json()))

    def latest_plan(self, student_id: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute("SELECT plan_json, created_at FROM plans WHERE student_id = ? ORDER BY id DESC LIMIT 1",
                          (student_id,)).fetchone()
        return json.loads(r["plan_json"]) | {"created_at": r["created_at"]} if r else None

    def get_practice(self, set_id: str):
        from ..tutor.agent import PracticeSet
        with self._conn() as c:
            r = c.execute("SELECT set_json, result_json FROM practice_sets WHERE set_id = ?", (set_id,)).fetchone()
        if not r:
            return None, None
        return PracticeSet.model_validate_json(r["set_json"]), json.loads(r["result_json"]) if r["result_json"] else None

    def save_practice_result(self, set_id: str, result: dict) -> None:
        with _lock, self._conn() as c:
            c.execute("UPDATE practice_sets SET result_json = ? WHERE set_id = ?", (json.dumps(result), set_id))

    def practice_history(self, student_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT set_id, created_at, set_json, result_json FROM practice_sets WHERE student_id = ? "
                             "ORDER BY created_at", (student_id,)).fetchall()
        out = []
        for r in rows:
            s = json.loads(r["set_json"])
            res = json.loads(r["result_json"]) if r["result_json"] else None
            out.append({"set_id": r["set_id"], "created_at": r["created_at"], "topic": s["topic"], "level": s["level"],
                        "score": res["score"] if res else None})
        return out
