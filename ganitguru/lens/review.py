"""Step 4: human review.

review/items_to_check.csv lists every item where
  * the extractor's confidence is low,
  * the checker's verdict disagrees with the teacher's red mark (tick vs false, cross/correction vs true),
  * any field is "unclear",
plus every page the extractor could not read ("needs_manual"/"failed").

Decisions are stored in review/corrections.json (uid -> {status, fields, note}) and applied by verify.py, so
re-running steps 3-5 picks them up. Two ways to record them:
  python -m ganitguru.lens review accept 5_01-s02L#03 [--note "..."]
  python -m ganitguru.lens review fix 5_01-s02L#03 final_answer=84 teacher_mark=tick
  python -m ganitguru.lens review drop 5_01-s02L#03 --note "not an item: page heading"
or edit the CSV (review_status = accept|fix|drop, fix_* columns) and run
  python -m ganitguru.lens review import
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from . import REVIEW
from .verify import CORRECTIONS, POST_FIELDS, PRE_FIELDS, load_corrections

CSV_PATH = REVIEW / "items_to_check.csv"
FIX_COLS = ["fix_final_answer", "fix_teacher_mark", "fix_item_type", "fix_model_correct", "fix_error_type",
            "fix_student_steps", "fix_question_text", "fix_other"]
COLUMNS = ["row_id", "student", "page_ref", "image", "item_id", "item_type", "flag_reasons", "confidence",
           "teacher_mark", "model_correct", "expected", "final_answer", "question_text", "student_steps",
           "check_detail", "error_type", "error_reason", "def_term", "def_score", "def_reason", "strike_count",
           "crossed_out", "legibility", "teacher_correction_text", "review_status", *FIX_COLS, "reviewer_note"]
ALLOWED = PRE_FIELDS | POST_FIELDS


def _unclear_fields(it: dict) -> list[str]:
    out = []
    for f in ("item_id", "item_type", "teacher_mark", "legibility", "left_blank_or_question_mark", "hindi_gloss",
              "alternative_method", "final_answer", "question_text"):
        if str(it.get(f) or "").strip().lower() == "unclear":
            out.append(f)
    if any("unclear" in str(s).lower() for s in it.get("student_steps") or []):
        out.append("student_steps")
    if any("unclear" in str(s).lower() for s in it.get("crossed_out") or []):
        out.append("crossed_out")
    return out


def flag_reasons(it: dict, low=("low",)) -> list[str]:
    reasons = []
    if it.get("confidence") in low:
        reasons.append("low extraction confidence")
    tm, mc = it.get("teacher_mark"), it.get("model_correct")
    if tm == "tick" and mc == "false":
        reasons.append("checker says wrong, teacher ticked")
    if tm in ("cross", "correction") and mc == "true":
        reasons.append(f"checker says right, teacher {tm}")
    u = _unclear_fields(it)
    if u:
        reasons.append("unclear: " + ", ".join(u))
    return reasons


def build_rows(items: list[dict], page_rows: list[dict], cfg: dict | None = None) -> list[dict]:
    low = tuple((cfg or {}).get("review", {}).get("low_confidence", ["low"]))
    corr = load_corrections()
    rows = []
    for p in page_rows:
        if p["status"] in ("needs_manual", "failed"):
            c = corr.get(p["key"], {})
            rows.append({"row_id": p["key"], "student": p["student"], "page_ref": p["page_ref"], "image": p["image"],
                         "item_id": "(whole page)", "flag_reasons": f"page not extracted ({p['status']}): "
                         f"{(p['errors'] or '')[:300]}; write data/gradepulse/manual/{p['key']}.json",
                         "review_status": c.get("status", ""), "reviewer_note": c.get("note", "")})
    for it in items:
        reasons = flag_reasons(it, low)
        if not reasons:
            continue
        c = corr.get(it["uid"], {})
        fields = c.get("fields") or {}
        row = {k: it.get(k) for k in COLUMNS if k in it}
        row.update({"row_id": it["uid"], "flag_reasons": "; ".join(reasons),
                    "student_steps": " | ".join(it.get("student_steps") or []),
                    "crossed_out": " | ".join(it.get("crossed_out") or []),
                    "review_status": c.get("status", ""), "reviewer_note": c.get("note", "")})
        for col in FIX_COLS[:-1]:
            row[col] = fields.get(col.removeprefix("fix_"), "")
        other = {k: v for k, v in fields.items() if f"fix_{k}" not in FIX_COLS}
        row["fix_other"] = "; ".join(f"{k}={v}" for k, v in other.items())
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path = CSV_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel shows Hindi correctly
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    return path


# ------------------------------------------------------------------ recording decisions
def _save(corr: dict) -> None:
    CORRECTIONS.parent.mkdir(parents=True, exist_ok=True)
    CORRECTIONS.write_text(json.dumps(corr, ensure_ascii=False, indent=1), encoding="utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_assignments(pairs: list[str]) -> dict:
    fields = {}
    for p in pairs:
        if "=" not in p:
            raise ValueError(f"expected field=value, got {p!r}")
        k, v = p.split("=", 1)
        k = k.strip()
        if k not in ALLOWED:
            raise ValueError(f"unknown field {k!r}; allowed: {', '.join(sorted(ALLOWED))}")
        fields[k] = v.strip()
    return fields


def record(row_id: str, status: str, fields: dict | None = None, note: str = "") -> dict:
    if status not in ("accept", "fix", "drop"):
        raise ValueError("status must be accept, fix or drop")
    corr = load_corrections()
    entry = corr.get(row_id, {})
    entry["status"] = status
    if fields:
        entry["fields"] = {**(entry.get("fields") or {}), **fields}
    if note:
        entry["note"] = note
    entry["at"] = _now()
    corr[row_id] = entry
    _save(corr)
    return entry


def import_csv(path: Path = CSV_PATH) -> int:
    """Read decisions typed into the CSV (review_status + fix_* columns) into corrections.json."""
    n = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            status = (row.get("review_status") or "").strip().lower()
            if not status:
                continue
            fields = {col.removeprefix("fix_"): row[col].strip() for col in FIX_COLS[:-1] if (row.get(col) or "").strip()}
            if (row.get("fix_other") or "").strip():
                fields.update(parse_assignments([p for p in row["fix_other"].split(";") if p.strip()]))
            if status == "fix" and not fields:
                raise ValueError(f"{row['row_id']}: review_status=fix but no fix_* column is filled")
            record(row["row_id"], status, fields, (row.get("reviewer_note") or "").strip())
            n += 1
    return n


def pending(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not r.get("review_status")]
