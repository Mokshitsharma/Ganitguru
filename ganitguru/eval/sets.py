"""The question sets every model is compared on, in one row format, and one scorer.

Row: {"id", "set", "question", "answer", "kind", "class", "chapter"}
Sets
  frozen    data/test_frozen.jsonl   225 real Class 6 NCERT Ganita Prakash exercise items, answers by hand
  ncert     data/ncert_eval.jsonl    41 real Class 6-8 NCERT items, answers checked by the verifier
  synthetic held-out templates from the generators (phrasings never used in training), k per chapter
  exam      data/eval_sets/real_c78.jsonl when it exists: Class 7-8 items added by hand (see brain/GPU_PC_HANDOFF.md)
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from ..verifier import compare

ROOT = Path(__file__).resolve().parents[2]
_KIND = {"num": "auto", "number": "auto", "solution": "solution", "fraction_simplest": "auto", "bool": "bool"}


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_frozen(path: Path = ROOT / "data" / "test_frozen.jsonl") -> list[dict]:
    return [{"id": r["id"], "set": "frozen", "question": r["q"], "answer": r["a"], "kind": r["kind"], "class": 6,
             "chapter": r["ch"]} for r in _jsonl(path)]


def load_ncert(path: Path = ROOT / "data" / "ncert_eval.jsonl") -> list[dict]:
    return [{"id": f"N{i:03d}", "set": "ncert", "question": r["question"], "answer": r["verifier_answer"],
             "kind": r.get("answer_kind", "auto"), "class": r["class"], "chapter": r.get("qtype", "")}
            for i, r in enumerate(_jsonl(path), 1)]


def load_extra(path: Path = ROOT / "data" / "eval_sets" / "real_c78.jsonl") -> list[dict]:
    return [dict(r, set="real_c78") for r in _jsonl(path)]


def load_synthetic(per_chapter: int = 20, seed: int = 0) -> list[dict]:
    """Held-out (test-split) templates only, generated fresh: no corpus needed."""
    import ganitguru.data_gen.topics  # noqa: F401
    from ganitguru.data_gen.base import TEMPLATES
    rng = random.Random(seed)
    by = defaultdict(list)
    for t in TEMPLATES.values():
        if t.split == "test":
            by[t.chapter].append(t)
    rows = []
    for ch in sorted(by):
        for i in range(per_chapter):
            t = by[ch][i % len(by[ch])]
            s = t.generate(rng, "hi" if (t.hindi and rng.random() < 0.25) else "en")
            rows.append({"id": f"Y{len(rows) + 1:04d}", "set": "synthetic", "question": s["question"],
                         "answer": s["final_answer"], "kind": "auto", "class": s["class"], "chapter": s["chapter"],
                         "lang": s["lang"]})
    return rows


def load_all(per_chapter: int = 20, seed: int = 0, sets: tuple[str, ...] = ("frozen", "ncert", "synthetic", "real_c78")):
    out = []
    if "frozen" in sets:
        out += load_frozen()
    if "ncert" in sets:
        out += load_ncert()
    if "real_c78" in sets:
        out += load_extra()
    if "synthetic" in sets:
        out += load_synthetic(per_chapter, seed)
    return out


def _nums(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", (s or "").replace(",", " "))]


def score(got: str, want: str, kind: str) -> bool:
    """Is the model's final answer right? Equivalent forms count (3/6 = 0.5, 2x+3 = 3+2x, Rs/₹, units)."""
    got = (got or "").strip()
    if not got:
        return False
    if kind in ("set", "group", "factorisation"):
        return sorted(_nums(got)) == sorted(_nums(want))
    if kind == "seq":
        return _nums(got) == _nums(want)
    if kind in ("symbol", "text"):
        return want.lower().strip() in got.lower()
    try:
        if compare(got, want, _KIND.get(kind, kind)).equal:
            return True
    except Exception:  # noqa: BLE001
        pass
    g, w = _nums(got), _nums(want)
    return len(w) == 1 and len(g) >= 1 and abs(g[-1] - w[0]) < 1e-9
