"""SQLite store of every evaluation, so a student's handwriting score can be tracked over time."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "ganitguru.db"
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    student_id TEXT,
    engine TEXT NOT NULL,
    lang TEXT NOT NULL,
    question TEXT,
    final_answer TEXT,
    student_correct INTEGER,
    handwriting_score REAL,
    model_confident INTEGER,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_student ON evaluations(student_id, created_at);
"""


class DB:
    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def save(self, result: dict, student_id: str | None) -> int:
        hw = result.get("handwriting") or {}
        ev = result.get("evaluation") or {}
        meta = result.get("meta") or {}
        sc = ev.get("student_correct")
        with _lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO evaluations (created_at, student_id, engine, lang, question, final_answer, "
                "student_correct, handwriting_score, model_confident, result_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), student_id or None, meta.get("engine", "?"),
                 meta.get("lang", "en"), (result.get("extracted") or {}).get("question"),
                 (result.get("solution") or {}).get("final_answer"), None if sc is None else int(sc),
                 hw.get("score_10") if hw else None, int(bool(meta.get("model_confident", True))),
                 json.dumps(result, ensure_ascii=False)))
            return int(cur.lastrowid)

    def history(self, student_id: str, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, created_at, engine, question, final_answer, student_correct, handwriting_score "
                "FROM evaluations WHERE student_id = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                (student_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def handwriting_trend(self, student_id: str) -> dict:
        h = [r for r in reversed(self.history(student_id, 500)) if r["handwriting_score"] is not None]
        if not h:
            return {"student_id": student_id, "count": 0, "scores": []}
        scores = [r["handwriting_score"] for r in h]
        k = max(1, len(scores) // 3)
        return {"student_id": student_id, "count": len(scores), "latest": scores[-1],
                "average": round(sum(scores) / len(scores), 2),
                "change_first_to_last_third": round(sum(scores[-k:]) / k - sum(scores[:k]) / k, 2),
                "scores": [{"at": r["created_at"], "score": r["handwriting_score"]} for r in h]}
