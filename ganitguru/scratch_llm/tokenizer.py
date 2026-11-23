"""BPE tokenizer trained from scratch on the generated corpus (no pretrained vocabulary).

    python -m ganitguru.scratch_llm.tokenizer --corpus data/corpus --out checkpoints/tokenizer.json

* byte-level BPE (handles English, Devanagari and maths symbols without <unk>)
* every digit is pre-split into its own piece, so no token ever spans two digits
  (place value stays visible to the model: '345' is always '3','4','5')
* special tokens from scratch_llm.format.SPECIAL are atomic
Uses the HuggingFace `tokenizers` library only as a fast BPE trainer; nothing pretrained is loaded.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from .format import SPECIAL, plain_text


def build_empty() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def iter_corpus(corpus: Path, n: int, seed: int = 0) -> Iterator[str]:
    """Sample about n training rows spread over all train shards."""
    shards = sorted((corpus / "train").glob("*.jsonl"))
    if not shards:
        raise FileNotFoundError(f"no shards in {corpus / 'train'}; run build_corpus first")
    rng = random.Random(seed)
    per = max(1, n // len(shards))
    for sh in shards:
        with open(sh, encoding="utf-8") as fh:
            lines = fh.readlines()
        for line in rng.sample(lines, min(per, len(lines))):
            yield plain_text(json.loads(line), sft=True)


def train(corpus: Path, out: Path, vocab_size: int = 8000, n_samples: int = 300_000) -> Tokenizer:
    tok = build_empty()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(iter_corpus(corpus, n_samples), trainer=trainer)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    return tok


class GGTokenizer:
    """Thin wrapper used by training and inference."""

    def __init__(self, path: str | Path):
        self.tok = Tokenizer.from_file(str(path))
        self.vocab_size = self.tok.get_vocab_size()
        self.special = {s: self.tok.token_to_id(s) for s in SPECIAL}
        self.pad_id, self.bos_id, self.eos_id = self.special["<pad>"], self.special["<bos>"], self.special["<eos>"]
        self.calc_open, self.calc_close = self.special["<calc>"], self.special["</calc>"]

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def encode_segments(self, segs: list[tuple[str, int]]) -> tuple[list[int], list[int]]:
        ids, mask = [], []
        for enc, (_, flag) in zip(self.encode_batch([t for t, _ in segs]), segs):
            ids += enc
            mask += [flag] * len(enc)
        return ids, mask

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special)

    def id_to_token(self, i: int) -> str:
        return self.tok.id_to_token(i)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/tokenizer.json"))
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--samples", type=int, default=300_000)
    a = ap.parse_args(argv)
    import time
    t0 = time.time()
    train(a.corpus, a.out, a.vocab, a.samples)
    g = GGTokenizer(a.out)
    demo = "<bos><en><q>Find 25% of 480.<steps><step>25/100 × 480 = <calc>25*480/100.0</calc>120<ans>120<eos>"
    ids = g.encode(demo)
    print(f"trained vocab={g.vocab_size} in {time.time() - t0:.1f}s -> {a.out}")
    print(f"demo: {len(demo)} chars -> {len(ids)} tokens")
    print(" | ".join(g.decode([i]) for i in ids))


if __name__ == "__main__":
    main()
