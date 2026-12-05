"""Definition rubric: score a student's definition 0/1/2 against data/gradepulse/definitions_ncert.yaml."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from . import DATA

DEFS_YAML = DATA / "definitions_ncert.yaml"


@lru_cache(maxsize=4)
def load_definitions(path: Path = DEFS_YAML) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _hit(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, flags=re.I) for p in patterns)


def detect_term(head_text: str, defs: dict | None = None) -> str | None:
    """Which reference term this definition is about. Searches the first line (where the term is named)."""
    defs = defs or load_definitions()
    first = head_text.splitlines()[0] if head_text else ""
    # the term being defined is named first ("Integers: All whole numbers ..."): take the earliest match;
    # on a tie prefer the longer name (irrational over rational, co-prime over prime)
    best = None
    for term, d in defs.items():
        for pat in d["match"]:
            m = re.search(pat, first, flags=re.I)
            if m:
                cand = (m.start(), -len(term), term)
                best = cand if best is None or cand < best else best
    if best:
        return best[2]
    return None


def score_definition(text: str, term: str | None = None, defs: dict | None = None) -> dict:
    """{'term', 'score' 0/1/2 or None, 'matched', 'missing', 'wrong', 'reason', 'reference'}"""
    defs = defs or load_definitions()
    term = term or detect_term(text, defs)
    if term is None:
        return {"term": None, "score": None, "matched": [], "missing": [], "wrong": [],
                "reason": "term not in the reference file", "reference": None}
    d = defs[term]
    body = re.sub(r"\s+", " ", text)
    matched = [f for f, pats in d["features"].items() if _hit(pats, body)]
    missing = [f for f in d["features"] if f not in matched]
    wrong = [p for p in d.get("wrong") or [] if re.search(p, body, flags=re.I)]
    n, k = len(d["features"]), len(matched)
    if k == n and not wrong:
        score = 2
    elif (k == n and wrong) or (k * 2 >= n and not wrong):
        score = 1
    else:
        score = 0
    reason = f"{k}/{n} key ideas present" + (f"; missing: {', '.join(missing)}" if missing else "") + \
             (f"; wrong statement matches /{wrong[0]}/" if wrong else "")
    return {"term": term, "score": score, "matched": matched, "missing": missing, "wrong": wrong,
            "reason": reason, "reference": d["reference"]}
