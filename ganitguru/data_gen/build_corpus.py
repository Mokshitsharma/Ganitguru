"""Build the synthetic corpus: sharded JSONL, verified, split by template.

    python -m ganitguru.data_gen.build_corpus --n 2000000 --out data/corpus --workers 8

Splits
  * test : the last phrasing variant of every family (unseen templates), incl. attempts built on them
  * val  : ~1% of samples drawn from train templates (in-distribution)
  * train: everything else
Every sample passes verifier.check_sample before it is written; failures are counted and dropped.
Windows-safe: spawn-based multiprocessing under a __main__ guard, pathlib paths, UTF-8 files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import sys
import time
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")


def sample_key(s: dict) -> bytes:
    sep = chr(31)  # unit separator, cannot occur in question text
    key = s["question"] + sep + s.get("student_answer", "") + sep + s["lang"]
    return hashlib.blake2b(key.encode(), digest_size=12).digest()


def _load_seen(path: str | None) -> set[bytes]:
    if not path:
        return set()
    data = Path(path).read_bytes()
    return {data[i:i + 12] for i in range(0, len(data), 12)}


def dedupe_round(files: list[Path], seen: set[bytes]) -> Counter:
    """Drop rows already in `seen` (from earlier rounds or other workers); rewrite files in place."""
    kept = Counter()
    for f in sorted(files):
        rows = []
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                s = json.loads(line)
                k = sample_key(s)
                if k in seen:
                    kept["dropped_cross_worker_duplicate"] += 1
                    continue
                seen.add(k)
                rows.append(line)
                kept[f"split:{s['split']}"] += 1
                kept[f"kind:{s['kind']}"] += 1
                kept[f"lang:{s['lang']}"] += 1
                kept[f"class:{s['class']}"] += 1
                kept[f"family:{s['family']}"] += 1
        if rows:
            with open(f, "w", encoding="utf-8", newline="\n") as fh:
                fh.writelines(rows)
        else:
            f.unlink()
    return kept


def _worker(args: tuple) -> dict:
    wid, n, seed, out_dir, shard_size, hindi_frac, attempt_frac, test_frac, rnd, seen_path = args
    import ganitguru.data_gen.topics  # noqa: F401  (registers templates in this process)
    from ganitguru.data_gen.base import TEMPLATES
    from ganitguru.data_gen.mistakes import families_with_mistakes, make_attempt
    from ganitguru.verifier import check_sample

    rng = random.Random((seed * 1000 + rnd) * 1000 + wid)
    by_split = {"train": [t for t in TEMPLATES.values() if t.split == "train"],
                "test": [t for t in TEMPLATES.values() if t.split == "test"]}
    mistakes = families_with_mistakes()
    writers: dict[str, object] = {}
    counts: dict[str, int] = Counter()
    shard_idx: dict[str, int] = Counter()
    stats = Counter()
    seen: set[bytes] = _load_seen(seen_path)
    out_dir = Path(out_dir)

    def write(split: str, sample: dict) -> None:
        if split not in writers or counts[split] % shard_size == 0 and counts[split] > 0:
            if split in writers:
                writers[split].close()
            path = out_dir / split / f"shard_r{rnd}_w{wid:02d}_{shard_idx[split]:04d}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            writers[split] = open(path, "w", encoding="utf-8", newline="\n")
            shard_idx[split] += 1
        writers[split].write(json.dumps(sample, ensure_ascii=False) + "\n")
        counts[split] += 1

    produced = 0
    while produced < n:
        split = "test" if rng.random() < test_frac else "train"
        t = rng.choice(by_split[split])
        lang = "hi" if (t.hindi and rng.random() < hindi_frac) else "en"
        try:
            s = t.generate(rng, lang)
        except Exception as e:  # noqa: BLE001 - generator bug: count and skip
            stats[f"gen_error:{t.family}:{type(e).__name__}"] += 1
            continue
        if rng.random() < attempt_frac:
            models = mistakes.get(t.family, [])
            model = rng.choice(models) if models and rng.random() < 0.7 else None
            a = make_attempt(s, model, rng)
            if a is not None:
                s = a
        key = sample_key(s)
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        rep = check_sample(s, cross_parse=False)
        if not rep.ok:
            stats[f"verify_fail:{s['template_id'].split('.')[0]}"] += 1
            continue
        out_split = split
        if split == "train" and rng.random() < 0.01:
            out_split = "val"
        s["split"] = out_split
        s["id"] = f"r{rnd}w{wid}-{produced}"
        write(out_split, s)
        stats[f"kind:{s['kind']}"] += 1
        stats[f"lang:{s['lang']}"] += 1
        stats[f"class:{s['class']}"] += 1
        produced += 1
    for w in writers.values():
        w.close()
    stats.update({f"split:{k}": v for k, v in counts.items()})
    return dict(stats)


def _trim(out: Path, n: int, kept: Counter) -> None:
    """Top-up rounds overshoot a little; drop surplus train rows from the newest shards."""
    surplus = sum(v for k, v in kept.items() if k.startswith("split:")) - n
    for f in sorted((out / "train").glob("*.jsonl"), reverse=True):
        if surplus <= 0:
            break
        lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
        cut = min(surplus, len(lines))
        for line in lines[len(lines) - cut:]:
            s = json.loads(line)
            for k in (f"split:{s['split']}", f"kind:{s['kind']}", f"lang:{s['lang']}", f"class:{s['class']}",
                      f"family:{s['family']}"):
                kept[k] -= 1
        f.write_text("".join(lines[: len(lines) - cut]), encoding="utf-8", newline="\n")
        surplus -= cut


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2_000_000, help="total samples")
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--shard-size", type=int, default=50_000)
    ap.add_argument("--hindi", type=float, default=0.2, help="fraction of Hindi samples")
    ap.add_argument("--attempts", type=float, default=0.3, help="fraction turned into student attempts")
    ap.add_argument("--test-frac", type=float, default=0.03, help="fraction drawn from held-out test templates")
    a = ap.parse_args(argv)

    if a.out.exists() and any(a.out.rglob("*.jsonl")):
        sys.exit(f"{a.out} already has shards; delete it or choose another --out")
    a.out.mkdir(parents=True, exist_ok=True)
    ap_rounds = 6
    t0 = time.time()
    total: Counter = Counter()
    seen: set[bytes] = set()
    kept: Counter = Counter()
    seen_file = a.out / "_seen.bin"
    for rnd in range(ap_rounds):
        need = a.n - sum(v for k, v in kept.items() if k.startswith("split:"))
        if need <= 0:
            break
        ask = int(need * (1.15 if rnd else 1.0)) + a.workers
        per = [ask // a.workers + (1 if i < ask % a.workers else 0) for i in range(a.workers)]
        seen_file.write_bytes(b"".join(seen))
        jobs = [(i, per[i], a.seed, str(a.out), a.shard_size, a.hindi, a.attempts, a.test_frac, rnd,
                 str(seen_file) if seen else None) for i in range(a.workers)]
        before = set(a.out.rglob("*.jsonl"))
        if a.workers == 1:
            total.update(_worker(jobs[0]))
        else:
            with mp.get_context("spawn").Pool(a.workers) as pool:
                for st in pool.imap_unordered(_worker, jobs):
                    total.update(st)
        new_files = [f for f in a.out.rglob("*.jsonl") if f not in before]
        got = dedupe_round(new_files, seen)
        kept.update(got)
        print(f"round {rnd}: asked {ask}, kept {sum(v for k, v in got.items() if k.startswith('split:'))} unique "
              f"(total {len(seen)})", flush=True)
        if sum(v for k, v in got.items() if k.startswith("split:")) < 0.01 * ask:
            print("generators are saturated; stopping early", flush=True)
            break
    seen_file.unlink(missing_ok=True)
    _trim(a.out, a.n, kept)
    dt = time.time() - t0
    summary = {"n": a.n, "seconds": round(dt, 1), "args": {
        k: str(v) for k, v in vars(a).items()}, "unique_rows": sum(v for k, v in kept.items() if k.startswith("split:")),
               "kept": dict(sorted(kept.items())), "worker_stats": dict(sorted(total.items()))}
    (a.out / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
