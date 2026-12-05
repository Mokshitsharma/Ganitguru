"""SQLite store of every evaluation, so a student's handwriting score can be tracked over time."""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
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
CREATE TABLE IF NOT EXISTS accounts (
    student_id TEXT PRIMARY KEY,
    pin_salt TEXT NOT NULL,
    pin_hash TEXT NOT NULL,
    failed INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    student_id TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
"""

STUDENT_ID_RE = re.compile(r"[A-Za-z0-9_-]{2,32}")
PIN_RE = re.compile(r"\d{4,6}")
PBKDF2_ROUNDS = 200_000
MAX_FAILED = 5
LOCK_MINUTES = 15
SESSION_DAYS = 30


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _pin_hash(pin: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS).hex()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class AuthError(Exception):
    """code: bad_input | exists | wrong | locked"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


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

    # ------------------------------------------------------------------ accounts (student ID + parent PIN)
    def create_account(self, student_id: str, pin: str) -> None:
        if not STUDENT_ID_RE.fullmatch(student_id or ""):
            raise AuthError("bad_input", "Student ID must be 2-32 letters, digits, - or _.")
        if not PIN_RE.fullmatch(pin or ""):
            raise AuthError("bad_input", "PIN must be 4 to 6 digits.")
        salt = secrets.token_hex(16)
        with _lock, self._conn() as c:
            try:
                c.execute("INSERT INTO accounts (student_id, pin_salt, pin_hash, created_at) VALUES (?,?,?,?)",
                          (student_id, salt, _pin_hash(pin, salt), _now().isoformat(timespec="seconds")))
            except sqlite3.IntegrityError:
                raise AuthError("exists", "This student ID is already taken.") from None

    def check_pin(self, student_id: str, pin: str) -> None:
        """Raise AuthError unless the PIN is right. Locks the account for LOCK_MINUTES after MAX_FAILED misses."""
        with _lock, self._conn() as c:
            row = c.execute("SELECT * FROM accounts WHERE student_id = ?", (student_id,)).fetchone()
            if row is None:
                raise AuthError("wrong", "Wrong student ID or PIN.")
            if row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > _now():
                raise AuthError("locked", f"Too many wrong PINs. Try again after {LOCK_MINUTES} minutes.")
            if hmac.compare_digest(_pin_hash(pin or "", row["pin_salt"]), row["pin_hash"]):
                c.execute("UPDATE accounts SET failed = 0, locked_until = NULL WHERE student_id = ?", (student_id,))
                return
            failed = row["failed"] + 1
            locked = (_now() + timedelta(minutes=LOCK_MINUTES)).isoformat(timespec="seconds") if failed >= MAX_FAILED else None
            c.execute("UPDATE accounts SET failed = ?, locked_until = ? WHERE student_id = ?",
                      (0 if locked else failed, locked, student_id))
        raise AuthError("locked" if locked else "wrong",
                        f"Too many wrong PINs. Try again after {LOCK_MINUTES} minutes." if locked else "Wrong student ID or PIN.")

    def new_session(self, student_id: str) -> str:
        token = secrets.token_urlsafe(32)
        with _lock, self._conn() as c:
            c.execute("DELETE FROM sessions WHERE expires_at < ?", (_now().isoformat(timespec="seconds"),))
            c.execute("INSERT INTO sessions (token_hash, student_id, expires_at) VALUES (?,?,?)",
                      (_token_hash(token), student_id, (_now() + timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")))
        return token

    def session_student(self, token: str | None) -> str | None:
        if not token:
            return None
        with self._conn() as c:
            row = c.execute("SELECT student_id, expires_at FROM sessions WHERE token_hash = ?", (_token_hash(token),)).fetchone()
        if row is None or datetime.fromisoformat(row["expires_at"]) < _now():
            return None
        return row["student_id"]

    def end_session(self, token: str | None) -> None:
        if token:
            with _lock, self._conn() as c:
                c.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
