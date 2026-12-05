"""Step 7: validation.

(a) Checker vs teacher: on items with both a checker verdict (true/false) and a teacher mark
    (tick = right; cross or correction = wrong): % agreement, Cohen's kappa and the 2x2 confusion table.
(b) Extraction reliability: a second, independent extraction of N random pages, compared field by field.
"""
from __future__ import annotations

import random
import re

TEACHER = {"tick": "right", "cross": "wrong", "correction": "wrong"}
MODEL = {"true": "right", "false": "wrong"}


def cohen_kappa(pairs: list[tuple[str, str]]) -> dict:
    """pairs of (rater A, rater B) labels. Returns n, observed agreement po, chance agreement pe, kappa."""
    n = len(pairs)
    if not n:
        return {"n": 0, "po": None, "pe": None, "kappa": None}
    labels = sorted({x for p in pairs for x in p})
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == l for a, _ in pairs) / n) * (sum(b == l for _, b in pairs) / n) for l in labels)
    kappa = None if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "po": po, "pe": pe, "kappa": kappa}


def teacher_agreement(items: list[dict]) -> dict:
    both = [i for i in items if i["teacher_mark"] in TEACHER and i["model_correct"] in MODEL]
    pairs = [(MODEL[i["model_correct"]], TEACHER[i["teacher_mark"]]) for i in both]
    k = cohen_kappa(pairs)
    conf = {(m, t): 0 for m in ("right", "wrong") for t in ("right", "wrong")}
    for p in pairs:
        conf[p] += 1
    disagree = [i for i in both if MODEL[i["model_correct"]] != TEACHER[i["teacher_mark"]]]
    per_student = {}
    for s in sorted({i["student"] for i in both}):
        ps = [(MODEL[i["model_correct"]], TEACHER[i["teacher_mark"]]) for i in both if i["student"] == s]
        per_student[s] = cohen_kappa(ps)
    marked = [i for i in items if i["teacher_mark"] in TEACHER]
    return {**k, "confusion": conf, "disagreements": disagree, "per_student": per_student,
            "n_teacher_marked": len(marked), "n_teacher_marked_not_checkable":
            sum(i["model_correct"] not in MODEL for i in marked), "items": both}


# ------------------------------------------------------------------ extraction reliability
def pick_pages(page_keys: list[str], n: int, seed: int) -> list[str]:
    keys = sorted(page_keys)
    return sorted(random.Random(seed).sample(keys, min(n, len(keys))))


def _n(s) -> str:
    return re.sub(r"[\s,.:;()\-–−]+", "", str(s or "")).lower()


def _id(s) -> str:
    return re.sub(r"[^0-9a-z]", "", str(s or "").lower())


ITEM_FIELDS = {
    "item_type": lambda it: it["item_type"],
    "final_answer": lambda it: _n(it.get("final_answer")),
    "num_steps_shown": lambda it: it["num_steps_shown"],
    "strike_count": lambda it: it["strikethroughs"]["count"],
    "alternative_method": lambda it: it["alternative_method"]["present"],
    "left_blank_or_question_mark": lambda it: it["left_blank_or_question_mark"],
    "teacher_mark": lambda it: it["teacher_mark"],
    "hindi_gloss": lambda it: it.get("hindi_gloss"),
    "legibility": lambda it: it["legibility"],
}


def compare_pages(p1: dict, p2: dict) -> dict:
    """Field-level agreement between two extractions of one page. Items are matched on normalised item_id."""
    out = {"page_no": _n(p1.get("page_no")) == _n(p2.get("page_no")),
           "date": _n(p1.get("date")) == _n(p2.get("date")),
           "heading": _n(p1.get("heading")) == _n(p2.get("heading")),
           "n_items": len(p1["items"]) == len(p2["items"])}
    a = {}
    for it in p1["items"]:
        a.setdefault(_id(it["item_id"]), it)
    b = {}
    for it in p2["items"]:
        b.setdefault(_id(it["item_id"]), it)
    matched = [k for k in a if k in b]
    union = set(a) | set(b)
    fields = {f: [g(a[k]) == g(b[k]) for k in matched] for f, g in ITEM_FIELDS.items()}
    fields["legibility_within_1"] = [
        (isinstance(a[k]["legibility"], int) and isinstance(b[k]["legibility"], int)
         and abs(a[k]["legibility"] - b[k]["legibility"]) <= 1) or a[k]["legibility"] == b[k]["legibility"]
        for k in matched]
    return {"page": out, "items_matched": len(matched), "items_union": len(union), "fields": fields}


def reliability(pass1: dict[str, dict], pass2: dict[str, dict]) -> dict:
    """pass1/pass2: page key -> extraction record. Returns per-field agreement and per-page details."""
    keys = sorted(k for k in pass2 if pass2[k].get("data") and pass1.get(k, {}).get("data"))
    agg: dict[str, list[bool]] = {}
    pages = []
    matched = union = 0
    for k in keys:
        c = compare_pages(pass1[k]["data"], pass2[k]["data"])
        for f, v in c["page"].items():
            agg.setdefault(f"page.{f}", []).append(v)
        for f, vs in c["fields"].items():
            agg.setdefault(f"item.{f}", []).extend(vs)
        matched += c["items_matched"]
        union += c["items_union"]
        pages.append({"key": k, "model_pass1": pass1[k].get("model"), "model_pass2": pass2[k].get("model"),
                      "items_pass1": len(pass1[k]["data"]["items"]), "items_pass2": len(pass2[k]["data"]["items"]),
                      "items_matched": c["items_matched"], **{f"page.{f}": v for f, v in c["page"].items()}})
    fields = [{"field": f, "agree": sum(v), "n": len(v), "agreement": (sum(v) / len(v)) if v else None}
              for f, v in agg.items()]
    fields.insert(0, {"field": "item matching (same item_id in both passes)", "agree": matched, "n": union,
                      "agreement": matched / union if union else None})
    failed = sorted(k for k in pass2 if not pass2[k].get("data"))
    return {"pages": pages, "fields": fields, "n_pages": len(keys), "failed_pages": failed}
