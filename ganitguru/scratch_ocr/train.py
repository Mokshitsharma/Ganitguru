"""Train the CRNN on synthetic notebook lines (rendered on the fly) and report character error rate.

    python -m ganitguru.scratch_ocr.train --steps 15000 --out checkpoints/ocr

Train glyphs come from EMNIST train (writers A), validation/test lines from EMNIST test (other
writers), so CER is measured on handwriting the model never saw. NOTE: this is CER on synthetic
lines; real notebook photos will be harder (see README limitations).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .glyphs import GlyphBank
from .model import CRNN, greedy_decode
from .render import VOCAB, encode_label, render_line

MAX_W = 512


def to_tensor(img: np.ndarray) -> torch.Tensor:
    img = img[:, :MAX_W]
    return torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)[None]


def collate(batch):
    imgs, labels = zip(*batch)
    W = max(i.shape[-1] for i in imgs)
    W = (W + 3) // 4 * 4
    x = torch.stack([torch.nn.functional.pad(i, (0, W - i.shape[-1]), value=float(i[0, :, -2:].mean())) for i in imgs])
    widths = torch.tensor([i.shape[-1] for i in imgs])
    tgt = [torch.tensor(encode_label(l)) for l in labels]
    return x, widths, torch.cat(tgt), torch.tensor([len(t) for t in tgt]), list(labels)


class LineStream(IterableDataset):
    def __init__(self, split: str, seed: int):
        self.split, self.seed = split, seed

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        bank = GlyphBank(split=self.split)
        rng = random.Random(self.seed * 100 + wid + int(time.time()))
        while True:
            img, lab = render_line(bank, rng)
            if lab and img.shape[1] // 4 >= 2 * len(lab):
                yield to_tensor(img), lab


def fixed_set(split: str, n: int, seed: int) -> list:
    bank = GlyphBank(split=split)
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        img, lab = render_line(bank, rng)
        if lab and img.shape[1] // 4 >= 2 * len(lab):
            out.append((to_tensor(img), lab))
    return out


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, data, device, bsz=128) -> dict:
    model.eval()
    errs = chars = exact = 0
    for i in range(0, len(data), bsz):
        x, widths, _, _, labels = collate(data[i:i + bsz])
        preds = greedy_decode(model(x.to(device)), VOCAB)
        for (p, _), l in zip(preds, labels):
            errs += edit_distance(p, l)
            chars += len(l)
            exact += p == l
    model.train()
    return {"cer": round(errs / max(1, chars), 4), "line_acc": round(exact / len(data), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("checkpoints/ocr"))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", type=Path, default=None, help="start from these weights (fine-tuning)")
    a = ap.parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    a.out.mkdir(parents=True, exist_ok=True)
    model = CRNN(len(VOCAB)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    step, best = 0, float("inf")
    if a.resume and (a.out / "last.pt").exists():
        ck = torch.load(a.out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optim"]); sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best_cer"]
    if a.init and not a.resume:
        model.load_state_dict(torch.load(a.init, map_location=device, weights_only=False)["model"])
        print(f"initialised from {a.init}")
    print(f"CRNN params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M device={device}")
    val = fixed_set("test", a.n_val, seed=123)
    dl = DataLoader(LineStream("train", 0), batch_size=a.batch, collate_fn=collate, num_workers=a.workers,
                    persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    log = open(a.out / "log.jsonl", "a", encoding="utf-8")
    t0 = time.time()
    model.train()
    for x, widths, tgt, tlen, _ in dl:
        if step >= a.steps:
            break
        x = x.to(device, non_blocking=True)
        logp = model(x).log_softmax(-1).transpose(0, 1)  # (T, B, C)
        in_len = torch.clamp(widths // 4, max=logp.shape[0])
        loss = ctc(logp.float(), tgt, in_len, tlen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        step += 1
        if step % 200 == 0:
            rec = {"step": step, "loss": round(float(loss), 4), "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(time.time() - t0)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, val, device)
            rec = {"step": step, **ev}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            ck = {"model": model.state_dict(), "optim": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                  "best_cer": min(best, ev["cer"]), "vocab": VOCAB}
            torch.save(ck, a.out / "last.pt")
            if ev["cer"] < best:
                best = ev["cer"]
                torch.save({"model": model.state_dict(), "vocab": VOCAB, "step": step, "val": ev}, a.out / "best.pt")
    test = fixed_set("test", 3000, seed=999)
    best_ck = torch.load(a.out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model"])
    ev = evaluate(model, test, device)
    res = {"final_test_synthetic": ev, "best_val": best_ck["val"], "best_step": best_ck["step"],
           "minutes": round((time.time() - t0) / 60, 1)}
    (a.out / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
