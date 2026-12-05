"""Step 3: flatten extracted pages into items, apply reviewer corrections, verify deterministically.

Each item gets a stable uid "<page key>#<position>" (e.g. "5_01-s02L#03") and a page reference used as evidence:
"p.<printed page number>" when it was read, else "scan <n><side>".

Reviewer corrections (review/corrections.json, written by the review CLI) are applied in two places:
  * before checking: fields the extractor read (final_answer, student_steps, teacher_mark, item_type, ...)
  * after checking:  verdicts (model_correct, error_type, def_score) the reviewer overrides by hand
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import REVIEW
from .checker import check_item
from .definitions import score_definition

CORRECTIONS = REVIEW / "corrections.json"
PRE_FIELDS = {"item_id", "item_type", "question_text", "student_steps", "final_answer", "teacher_mark",
              "teacher_correction_text", "strike_count", "alternative_method", "left_blank_or_question_mark",
              "legibility", "hindi_gloss", "page_no", "date"}
POST_FIELDS = {"model_correct", "error_type", "def_score", "expected"}
SIDE_ORDER = {"F": 0, "L": 1, "R": 2}
_WORD = re.compile(r"[A-Za-z]{2,}|[ऀ-ॿ]{2,}")


def load_corrections(path: Path = CORRECTIONS) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def page_ref(page_no, scan, side) -> str:
    if page_no and re.fullmatch(r"\d{1,3}", str(page_no).strip()):
        return f"p.{str(page_no).strip()}"
    return f"scan {scan}{side}"


def _coerce(field: str, value):
    """CSV/CLI text -> the type the item uses."""
    if value is None:
        return None
    v = str(value).strip()
    if field == "student_steps":
        return [s.strip() for s in v.split("|") if s.strip()] if v else []
    if field in ("strike_count",):
        return int(float(v)) if v else 0
    if field == "legibility":
        return int(float(v)) if re.fullmatch(r"[1-5](\.0)?", v) else "unclear"
    if field == "def_score":
        return int(float(v)) if v != "" else None
    if field in ("question_text", "final_answer", "teacher_correction_text", "date", "expected") and v == "":
        return None
    return v


def flatten(pages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Extraction records -> (items, page rows). Pages are ordered by student, scan, side."""
    items, page_rows = [], []
    pages = sorted(pages, key=lambda r: (r["student"], r["scan"], SIDE_ORDER.get(r["side"], 9)))
    section, parent = {}, {}
    for r in pages:
        d = r.get("data") or {}
        sid = r["student"]
        if d.get("heading") and d["heading"] != "unclear":
            section[sid] = re.sub(r"\s+", " ", d["heading"]).strip()
        pref = page_ref(d.get("page_no"), r["scan"], r["side"])
        page_rows.append({"student": sid, "key": r["key"], "scan": r["scan"], "side": r["side"], "image": r["image"],
                          "status": r["status"], "provider": r.get("provider"), "model": r.get("model"),
                          "page_no": d.get("page_no"), "page_ref": pref, "date": d.get("date"),
                          "heading": d.get("heading"), "section": section.get(sid),
                          "n_items": len(d.get("items") or []), "errors": " || ".join(r.get("errors") or [])})
        for i, it in enumerate(d.get("items") or [], 1):
            iid = str(it["item_id"]).strip()
            if re.fullmatch(r"\(?[a-z]{1,4}\)?\.?|\(?[ivx]{1,4}\)\.?", iid, flags=re.I):
                ctx = parent.get(sid)          # (a), (b), (iv): inherits the numbered question above it
            else:
                ctx = None
                if re.match(r"\(?(?:q\.?\s*)?\d", iid, flags=re.I):
                    parent[sid] = it.get("question_text") or None
            items.append({
                "uid": f"{r['key']}#{i:02d}", "student": sid, "key": r["key"], "scan": r["scan"], "side": r["side"],
                "image": r["image"], "page_no": d.get("page_no"), "page_ref": pref, "date": d.get("date"),
                "heading": d.get("heading"), "section": section.get(sid), "position": i, "context": ctx,
                "item_id": it["item_id"], "item_type": it["item_type"], "question_text": it.get("question_text"),
                "student_steps": list(it.get("student_steps") or []), "final_answer": it.get("final_answer"),
                "num_steps_shown": it.get("num_steps_shown", 0),
                "strike_count": it["strikethroughs"]["count"],
                "crossed_out": list(it["strikethroughs"].get("crossed_out") or []),
                "alternative_method": it["alternative_method"]["present"],
                "alternative_text": it["alternative_method"].get("text"),
                "left_blank_or_question_mark": it["left_blank_or_question_mark"],
                "teacher_mark": it["teacher_mark"], "teacher_correction_text": it.get("teacher_correction_text"),
                "language_notes": it.get("language_notes"), "hindi_gloss": it.get("hindi_gloss", "no"),
                "spelling_errors": list(it.get("spelling_errors") or []), "legibility": it["legibility"],
                "confidence": it["confidence"], "extracted_by": f"{r.get('provider')}/{r.get('model')}",
            })
    return items, page_rows


def word_count(item: dict) -> int:
    text = " ".join([item.get("question_text") or "", *item.get("student_steps", []), item.get("final_answer") or ""])
    return len(_WORD.findall(text))


def verify_items(items: list[dict], corrections: dict | None = None) -> list[dict]:
    corrections = corrections if corrections is not None else load_corrections()
    out = []
    for it in items:
        it = dict(it)
        c = corrections.get(it["uid"], {})
        it["review_status"] = c.get("status", "")
        it["reviewer_note"] = c.get("note", "")
        if c.get("status") == "drop":
            continue
        for f, v in (c.get("fields") or {}).items():
            if f in PRE_FIELDS:
                it[f] = _coerce(f, v)
        it["num_steps_shown"] = len(it["student_steps"])
        it["page_ref"] = page_ref(it["page_no"], it["scan"], it["side"])
        it["words"] = word_count(it)
        it["attempted"] = it["item_type"] != "note" and it["left_blank_or_question_mark"] != "yes" and bool(
            it["student_steps"] or (it["final_answer"] and it["final_answer"] != "unclear"))
        r = check_item(it)
        it.update({"model_correct": r.model_correct, "expected": r.expected, "check_kind": r.kind,
                   "check_detail": r.detail, "first_wrong_step": r.first_wrong_step, "error_type": r.error_type,
                   "error_reason": r.error_reason, "notation_flag": r.notation_flag,
                   "def_term": None, "def_score": None, "def_reason": None})
        if it["item_type"] == "definition":
            text = "\n".join([it.get("question_text") or "", *it["student_steps"], it.get("final_answer") or ""]).strip()
            ds = score_definition(text)
            it.update({"def_term": ds["term"], "def_score": ds["score"], "def_reason": ds["reason"],
                       "def_reference": ds["reference"]})
        for f, v in (c.get("fields") or {}).items():
            if f in POST_FIELDS:
                it[f] = _coerce(f, v)
                if f == "model_correct" and it[f] != "false":
                    it["error_type"] = (c.get("fields") or {}).get("error_type") or None
                it.setdefault("overridden", []).append(f)
        out.append(it)
    return out
