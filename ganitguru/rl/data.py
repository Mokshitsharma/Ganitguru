"""Prompt sets for GRPO: fresh questions from train-split templates, weighted toward weak chapters.

    python -m ganitguru.rl.data --n 8000 --weights results/model_eval/qwen_ft.json --out data/grpo/prompts.jsonl

--weights takes a model_eval report. A chapter's sampling weight is (1 - accuracy) + 0.1, so chapters the
fine-tuned model gets wrong (Patterns, Quadrilaterals, Finding Common Ground in the scratch model) are seen
more. Rows carry the columns grpo_reward needs.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..finetune.format import to_messages


def chapter_weights(report_path: Path | None) -> dict[str, float]:
    if not report_path:
        return {}
    rep = json.loads(Path(report_path).read_text(encoding="utf-8"))
    acc = defaultdict(lambda: [0, 0])
    for r in rep.get("per_chapter", []):
        if r["set"] == "synthetic":
            acc[r["chapter"]][0] += r["correct"]
            acc[r["chapter"]][1] += r["n"]
    return {ch: round(1 - c / n + 0.1, 3) for ch, (c, n) in acc.items() if n}


def build(n: int, weights: dict[str, float], mark_frac: float = 0.25, hi_frac: float = 0.15, seed: int = 5) -> list[dict]:
    import ganitguru.data_gen.topics  # noqa: F401
    from ganitguru.curriculum.syllabus import BY_KEY
    from ganitguru.data_gen.base import TEMPLATES
    from ganitguru.data_gen.mistakes import families_with_mistakes, make_attempt

    rng = random.Random(seed)
    train = [t for t in TEMPLATES.values() if t.split == "train"]
    fams = families_with_mistakes()
    w = [weights.get(BY_KEY[t.chapter].title, 1.0) for t in train]
    rows, tries = [], 0
    while len(rows) < n and tries < 5 * n:
        tries += 1
        mark = rng.random() < mark_frac
        pool, pw = ([t for t in train if t.family in fams], None) if mark else (train, w)
        t = rng.choices(pool, weights=pw)[0] if pw else rng.choice(pool)
        lang = "hi" if t.hindi and rng.random() < hi_frac else "en"
        try:
            s = t.generate(rng, lang)
        except Exception:  # noqa: BLE001
            continue
        if mark:
            m = rng.choice(fams[t.family]) if rng.random() < 0.7 else None
            s = make_attempt(s, m, rng)
            if s is None:
                continue
        msgs = to_messages(s)
        rows.append({"prompt": msgs[:-1], "task": "mark" if mark else "solve", "question": s["question"],
                     "answer": s["final_answer"], "kind": "auto",
                     "verdict": ("correct" if s.get("student_correct") else "wrong") if mark else "",
                     "first_wrong_step": s.get("first_wrong_step") if mark else None, "chapter": s["chapter"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--weights", type=Path, default=None, help="a model_eval report to weight weak chapters")
    ap.add_argument("--mark-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/grpo/prompts.jsonl"))
    a = ap.parse_args()
    rows = build(a.n, chapter_weights(a.weights), a.mark_frac, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "tasks": Counter(r["task"] for r in rows),
                      "top_chapters": Counter(r["chapter"] for r in rows).most_common(5)}))


if __name__ == "__main__":
    main()
