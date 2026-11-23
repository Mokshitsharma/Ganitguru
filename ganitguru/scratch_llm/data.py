"""Pretokenise corpus shards into flat uint16 token streams + uint8 loss masks, then serve packed
512-token windows.

    python -m ganitguru.scratch_llm.data --corpus data/corpus --tok checkpoints/tokenizer.json \
        --out data/tokens --stage pretrain        # solve samples, loss on everything except calc results
    python -m ganitguru.scratch_llm.data ... --stage sft   # solve + attempts, loss only on the answer side

Packing: samples are concatenated (each starts with <bos>, ends with <eos>) and cut into fixed
windows, so no padding is wasted. Train-split rebalancing: families with few unique samples are
repeated (up to --max-repeat) so small Class 8 families are not drowned out.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .format import segments
from .tokenizer import GGTokenizer


def _rows(files: list[Path]):
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)


def family_repeats(corpus: Path, max_repeat: int) -> dict[str, float]:
    st = json.loads((corpus / "stats.json").read_text(encoding="utf-8"))
    fam = {k[7:]: v for k, v in st["kept"].items() if k.startswith("family:")}
    if not fam:
        return {}
    median = float(np.median(list(fam.values())))
    return {f: min(float(max_repeat), max(1.0, median / c)) for f, c in fam.items()}


def pretokenize(corpus: Path, tok: GGTokenizer, out: Path, stage: str, split: str, limit: int | None,
                max_repeat: int, chunk: int = 4096, seed: int = 0) -> dict:
    files = sorted((corpus / split).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no shards in {corpus / split}")
    sft = stage == "sft"
    reps = family_repeats(corpus, max_repeat) if split == "train" else {}
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    tok_path, mask_path = out / f"{stage}_{split}.tokens.bin", out / f"{stage}_{split}.mask.bin"
    n_rows = n_tok = n_target = 0
    stats = Counter()
    with open(tok_path, "wb") as ft, open(mask_path, "wb") as fm:
        batch: list[list[tuple[str, int]]] = []

        def flush():
            nonlocal n_tok, n_target
            flat = [s for segs in batch for s in segs]
            ids_all = tok.encode_batch([t for t, _ in flat])
            ids, mask = [], []
            for enc, (_, flag) in zip(ids_all, flat):
                ids += enc
                mask += [flag] * len(enc)
            a = np.asarray(ids, dtype=np.uint16)
            ft.write(a.tobytes())
            fm.write(np.asarray(mask, dtype=np.uint8).tobytes())
            n_tok += len(ids)
            n_target += int(sum(mask))
            batch.clear()

        for s in _rows(files):
            if stage == "pretrain" and s["kind"] != "solve":
                continue
            r = reps.get(s["family"], 1.0)
            k = int(r) + (1 if rng.random() < r - int(r) else 0)
            for _ in range(k):
                batch.append(segments(s, sft))
                stats[f"family:{s['family']}"] += 1
            n_rows += 1
            if len(batch) >= chunk:
                flush()
            if limit and n_rows >= limit:
                break
        if batch:
            flush()
    meta = {"stage": stage, "split": split, "rows": n_rows, "sequences_written": sum(stats.values()),
            "tokens": n_tok, "target_tokens": n_target, "vocab_size": tok.vocab_size}
    (out / f"{stage}_{split}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class PackedData:
    """Random 512-token windows from a uint16 stream (memory-mapped, works on Windows)."""

    def __init__(self, tokens_dir: Path, stage: str, split: str, seq_len: int):
        self.tok = np.memmap(tokens_dir / f"{stage}_{split}.tokens.bin", dtype=np.uint16, mode="r")
        self.mask = np.memmap(tokens_dir / f"{stage}_{split}.mask.bin", dtype=np.uint8, mode="r")
        self.seq_len = seq_len
        if len(self.tok) <= seq_len + 1:
            raise ValueError(f"{stage}_{split}: only {len(self.tok)} tokens")

    def __len__(self) -> int:
        return len(self.tok)

    def batch(self, bsz: int, rng: np.random.Generator):
        import torch
        ix = rng.integers(0, len(self.tok) - self.seq_len - 1, size=bsz)
        x = np.stack([self.tok[i:i + self.seq_len] for i in ix]).astype(np.int64)
        y = np.stack([self.tok[i + 1:i + 1 + self.seq_len] for i in ix]).astype(np.int64)
        m = np.stack([self.mask[i + 1:i + 1 + self.seq_len] for i in ix])
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)

    def sequential(self, bsz: int, max_batches: int):
        """Deterministic non-overlapping windows for validation loss."""
        import torch
        step = self.seq_len
        starts = list(range(0, len(self.tok) - step - 1, step))[: bsz * max_batches]
        for i in range(0, len(starts), bsz):
            ix = starts[i:i + bsz]
            x = np.stack([self.tok[j:j + step] for j in ix]).astype(np.int64)
            y = np.stack([self.tok[j + 1:j + 1 + step] for j in ix]).astype(np.int64)
            m = np.stack([self.mask[j + 1:j + 1 + step] for j in ix])
            yield torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--tok", type=Path, default=Path("checkpoints/tokenizer.json"))
    ap.add_argument("--out", type=Path, default=Path("data/tokens"))
    ap.add_argument("--stage", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="max source rows per split (smoke tests)")
    ap.add_argument("--max-repeat", type=int, default=4)
    a = ap.parse_args(argv)
    tok = GGTokenizer(a.tok)
    for split in a.splits:
        meta = pretokenize(a.corpus, tok, a.out, a.stage, split, a.limit, a.max_repeat)
        print(json.dumps(meta))


if __name__ == "__main__":
    main()
