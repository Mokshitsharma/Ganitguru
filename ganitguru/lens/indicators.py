"""Step 5: per-student indicators. Every value carries its formula, numerator/denominator and evidence
(item references "p.3 #7" and the pages they are on). No value is produced without the items behind it.

Item sets used:
  exercise items = every item except item_type "note" (notes are copied board work, not attempts)
  attempted      = exercise item, not left blank/"?", with working or an answer
  checkable      = model_correct is "true" or "false"
"""
from __future__ import annotations

import re
from collections import Counter

from .checker import ERROR_TYPES

ID_OK = re.compile(r"^\(?(?:q\.?\s*)?(\d{1,3})\s*[.)]?\s*(?:\(?[a-z]{1,4}\)?|\(?[ivx]{1,4}\)?)?\.?$", re.I)
SUB_ONLY = re.compile(r"^\(?([a-z]|[ivx]{1,4})\)?\.?$", re.I)


def ref(it: dict) -> str:
    return f"{it['page_ref']} #{it['item_id']}"


def _pages(items: list[dict]) -> list[str]:
    seen = []
    for it in items:
        if it["page_ref"] not in seen:
            seen.append(it["page_ref"])
    return seen


def _ind(student, key, name, value, num, den, formula, evid, unit="ratio", score=None, note="", indep=None):
    return {"student": student, "key": key, "indicator": name, "value": value, "unit": unit, "numerator": num,
            "denominator": den, "formula": formula, "score_0_100": score, "chapter_independent": indep,
            "evidence_items": [ref(i) for i in evid], "evidence_uids": [i["uid"] for i in evid],
            "evidence_pages": _pages(evid), "note": note}


def _ratio(a, b):
    return (a / b) if b else None


def numbering_consistency(page_items: list[dict]) -> tuple[bool | None, str]:
    """A page is consistent when every numbered item ID is well-formed and top-level numbers never go down."""
    ids = [it["item_id"] for it in page_items if it["item_type"] != "note" and not str(it["item_id"]).startswith("note")]
    if not ids:
        return None, "no numbered items"
    nums, bad = [], []
    for i in ids:
        s = str(i).strip()
        m = ID_OK.match(s)
        if m:
            nums.append(int(m.group(1)))
        elif not SUB_ONLY.match(s):
            bad.append(s)
    if bad:
        return False, f"malformed IDs: {', '.join(bad)}"
    if any(b < a for a, b in zip(nums, nums[1:])):
        return False, f"numbers go down: {nums}"
    return True, "ok"


def student_indicators(student: str, items: list[dict], pages: list[dict], cfg: dict) -> list[dict]:
    indep = set(cfg["indicators"]["chapter_independent"])
    target = cfg["indicators"]["process_target_steps"]
    S = student
    ex = [i for i in items if i["item_type"] != "note"]
    att = [i for i in ex if i["attempted"]]
    chk = [i for i in att if i["model_correct"] in ("true", "false")]
    right = [i for i in chk if i["model_correct"] == "true"]
    out = []

    a = _ratio(len(right), len(chk))
    out.append(_ind(S, "accuracy", "Accuracy", a, len(right), len(chk),
                    "correct / attempted (checkable exercise items only)", chk,
                    score=None if a is None else 100 * a, indep="accuracy" in indep))

    c = _ratio(len(att), len(ex))
    out.append(_ind(S, "completion", "Completion", c, len(att), len(ex), "attempted / exercise items present", ex,
                    score=None if c is None else 100 * c, indep="completion" in indep))

    comp = [i for i in att if i["item_type"] == "computation"]
    steps = sum(i["num_steps_shown"] for i in comp)
    p = _ratio(steps, len(comp))
    out.append(_ind(S, "process", "Process transparency", p, steps, len(comp),
                    "mean steps shown per attempted computation item", comp, unit="steps/item",
                    score=None if p is None else 100 * min(p / target, 1.0),
                    note=f"score = min(mean / {target}, 1) x 100", indep="process" in indep))

    st = [i for i in att if (i["strike_count"] or 0) > 0 and i["model_correct"] in ("true", "false")]
    st_ok = [i for i in st if i["model_correct"] == "true"]
    st_all = [i for i in items if (i["strike_count"] or 0) > 0]
    s = _ratio(len(st_ok), len(st))
    out.append(_ind(S, "self_correction", "Self-correction rate", s, len(st_ok), len(st),
                    "checkable items with strikethroughs that end correct / checkable items with strikethroughs", st,
                    score=None if s is None else 100 * s,
                    note=f"{len(st_all)} items in all have strikethroughs; only checkable ones count",
                    indep="self_correction" in indep))

    alt = [i for i in att if i["alternative_method"] == "yes"]
    f = _ratio(len(alt), len(att))
    out.append(_ind(S, "flexibility", "Strategic flexibility", f, len(alt), len(att),
                    "attempted items showing an alternative / 'other way' method / attempted items", alt or att,
                    score=None if f is None else 100 * f, indep="flexibility" in indep,
                    note="evidence lists the items with an alternative method" if alt else "no alternative methods; evidence = items checked"))

    defs = [i for i in items if i["item_type"] == "definition" and i.get("def_score") is not None]
    total = sum(i["def_score"] for i in defs)
    ca = _ratio(total, len(defs))
    out.append(_ind(S, "conceptual", "Conceptual accuracy", ca, total, len(defs),
                    "mean definition rubric score (0-2) over definitions of reference terms", defs, unit="0-2",
                    score=None if ca is None else 50 * ca, indep="conceptual" in indep))

    wrong = [i for i in chk if i["model_correct"] == "false"]
    cnt = Counter(i["error_type"] for i in wrong)
    for et in ERROR_TYPES:
        ev = [i for i in wrong if i["error_type"] == et]
        out.append(_ind(S, f"error_{et}", f"Error profile: {et}", _ratio(cnt.get(et, 0), len(wrong)), cnt.get(et, 0),
                        len(wrong), f"wrong items of type {et} / wrong items", ev, indep=False))

    legs = [i for i in items if isinstance(i["legibility"], int)]
    leg = _ratio(sum(i["legibility"] for i in legs), len(legs))
    out.append(_ind(S, "legibility", "Presentation: mean legibility", leg, sum(i["legibility"] for i in legs),
                    len(legs), "mean item legibility (1-5)", legs, unit="1-5", indep=True))
    headed = [p for p in pages if p.get("heading") and p["heading"] != "unclear"]
    dated = [p for p in headed if p.get("date") and p["date"] != "unclear"]
    dh = _ratio(len(dated), len(headed))
    pi = {p["key"]: [i for i in items if i["key"] == p["key"]] for p in pages}
    out.append(_ind(S, "dated_headings", "Presentation: dated headings", dh, len(dated), len(headed),
                    "pages with a heading that also carry a date / pages with a heading",
                    [i for p in headed for i in pi[p["key"]][:1]], indep=True,
                    note="pages: " + ", ".join(p["page_ref"] for p in headed)))
    cons = [(p, *numbering_consistency(pi[p["key"]])) for p in pages]
    cons = [(p, ok, why) for p, ok, why in cons if ok is not None]
    good = [p for p, ok, _ in cons if ok]
    nc = _ratio(len(good), len(cons))
    out.append(_ind(S, "numbering", "Presentation: numbering consistency", nc, len(good), len(cons),
                    "pages whose item numbers are well-formed and in order / pages with numbered items",
                    [i for p, _, _ in cons for i in pi[p["key"]] if i["item_type"] != "note"][:60], indep=True,
                    note="; ".join(f"{p['page_ref']}: {why}" for p, ok, why in cons if not ok) or "all consistent"))
    parts = [x for x in ((leg - 1) / 4 if leg is not None else None, dh, nc) if x is not None]
    pres = sum(parts) / len(parts) if parts else None
    out.append(_ind(S, "presentation", "Presentation (combined)", pres, None, len(parts),
                    "mean of [(legibility - 1)/4, dated headings, numbering consistency]", legs,
                    score=None if pres is None else 100 * pres, indep="presentation" in indep))

    hin = [i for i in items if i["hindi_gloss"] == "yes"]
    known = [i for i in items if i["hindi_gloss"] in ("yes", "no")]
    out.append(_ind(S, "hindi_gloss", "Language: Hindi gloss rate", _ratio(len(hin), len(known)), len(hin), len(known),
                    "items with Hindi (Devanagari) gloss / items", hin, indep="language" in indep))
    words = sum(i["words"] for i in items)
    sp = sum(len(i["spelling_errors"]) for i in items)
    out.append(_ind(S, "spelling", "Language: spelling errors per 100 words", _ratio(100 * sp, words), sp, words,
                    "100 x spelling errors / words written (question + steps + answer)",
                    [i for i in items if i["spelling_errors"]], unit="per 100 words", indep="language" in indep,
                    note="errors: " + ", ".join(w for i in items for w in i["spelling_errors"])[:400]))
    return out


def all_indicators(items: list[dict], page_rows: list[dict], cfg: dict) -> list[dict]:
    out = []
    for s in sorted({i["student"] for i in items} | {p["student"] for p in page_rows}):
        out += student_indicators(s, [i for i in items if i["student"] == s],
                                  [p for p in page_rows if p["student"] == s and p["status"] in ("ok", "manual")], cfg)
    return out


def accuracy_by_type(items: list[dict]) -> list[dict]:
    rows = []
    for s in sorted({i["student"] for i in items}):
        for t in sorted({i["item_type"] for i in items}):
            chk = [i for i in items if i["student"] == s and i["item_type"] == t and i["attempted"]
                   and i["model_correct"] in ("true", "false")]
            if chk:
                ok = sum(i["model_correct"] == "true" for i in chk)
                rows.append({"student": s, "item_type": t, "correct": ok, "checkable": len(chk), "accuracy": ok / len(chk),
                             "evidence_items": [ref(i) for i in chk]})
    return rows
