"""Build the SFT dataset (chat messages JSONL) for LoRA fine-tuning.

    python -m ganitguru.finetune.prepare --generate 60000 --out data/sft          # fresh, from train templates
    python -m ganitguru.finetune.prepare --corpus data/corpus --n 60000 --out data/sft   # from a built corpus

Only train-split templates are used, so the held-out templates in ganitguru.eval.sets stay unseen.
Every sample is verified by construction (the generators check their own answers).
Writes train.jsonl and val.jsonl ({"messages": [...], "meta": {...}}) plus stats.json.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .format import to_messages


def generate_rows(n: int, attempt_frac: float = 0.3, hi_frac: float = 0.2, seed: int = 1) -> list[dict]:
    import ganitguru.data_gen.topics  # noqa: F401
    from ganitguru.data_gen.base import TEMPLATES
    from ganitguru.data_gen.mistakes import families_with_mistakes, make_attempt

    rng = random.Random(seed)
    train = [t for t in TEMPLATES.values() if t.split == "train"]
    fams = families_with_mistakes()
    with_m = [t for t in train if t.family in fams]
    rows, fails = [], 0
    while len(rows) < n and fails < n:
        attempt = rng.random() < attempt_frac
        t = rng.choice(with_m if attempt else train)
        lang = "hi" if t.hindi and rng.random() < hi_frac else "en"
        try:
            s = t.generate(rng, lang)
        except Exception:  # noqa: BLE001 - a generator may reject a random draw
            fails += 1
            continue
        if attempt:
            model = rng.choice(fams[t.family]) if rng.random() < 0.7 else None
            a = make_attempt(s, model, rng)
            if a is None:
                fails += 1
                continue
            s = a
        rows.append(s)
    return rows


def corpus_rows(corpus: Path, n: int, seed: int = 1) -> list[dict]:
    files = sorted((corpus / "train").glob("*.jsonl"))
    rng = random.Random(seed)
    rng.shuffle(files)
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh]
        if len(rows) >= n * 2:
            break
    rng.shuffle(rows)
    return rows[:n]


def write(rows: list[dict], out: Path, val_frac: float = 0.02, seed: int = 1) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stats: Counter = Counter()
    with open(out / "train.jsonl", "w", encoding="utf-8", newline="\n") as tr, \
            open(out / "val.jsonl", "w", encoding="utf-8", newline="\n") as va:
        for r in rows:
            rec = {"messages": to_messages(r), "meta": {"template_id": r.get("template_id"), "kind": r.get("kind"),
                                                        "lang": r.get("lang"), "class": r.get("class"),
                                                        "chapter": r.get("chapter")}}
            split = "val" if rng.random() < val_frac else "train"
            (va if split == "val" else tr).write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats[split] += 1
            stats[f"kind:{r.get('kind')}"] += 1
            stats[f"lang:{r.get('lang')}"] += 1
    (out / "stats.json").write_text(json.dumps(dict(stats), indent=2), encoding="utf-8")
    return dict(stats)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--generate", type=int, help="number of fresh samples from train templates")
    g.add_argument("--corpus", type=Path, help="a corpus built by data_gen.build_corpus")
    ap.add_argument("--n", type=int, default=60000, help="rows to take from --corpus")
    ap.add_argument("--attempt-frac", type=float, default=0.3)
    ap.add_argument("--hi-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("data/sft"))
    a = ap.parse_args()
    rows = generate_rows(a.generate, a.attempt_frac, a.hi_frac, a.seed) if a.generate else corpus_rows(a.corpus, a.n, a.seed)
    print(json.dumps(write(rows, a.out, seed=a.seed)))


if __name__ == "__main__":
    main()
