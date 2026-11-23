"""Train the from-scratch GPT.

Stage 1 (pretrain): solution corpus, loss on every token except injected calc results.
    python -m ganitguru.scratch_llm.train --config tiny --stage pretrain --out checkpoints/tiny_pre
Stage 2 (SFT): teacher format (solve + judge student attempt + feedback), loss on the answer side.
    python -m ganitguru.scratch_llm.train --config tiny --stage sft --init checkpoints/tiny_pre/last.pt \
        --out checkpoints/tiny_sft

Cosine LR with linear warmup, AdamW, bf16/fp16 autocast on CUDA (fp32 on CPU), gradient
accumulation, optional gradient checkpointing, checkpoint every --save-every steps,
--resume continues from <out>/last.pt. --wandb turns on Weights & Biases logging (off by default).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import PackedData
from .model import GPT, GPTConfig, make_config
from .tokenizer import GGTokenizer


def lr_at(step: int, a) -> float:
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def amp_ctx(device: str, dtype: str):
    if device != "cuda" or dtype == "fp32":
        return contextlib.nullcontext(), None
    if dtype == "auto":
        dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda") if dt == torch.float16 else None
    return torch.autocast("cuda", dtype=dt), scaler


@torch.no_grad()
def evaluate(model: GPT, data: PackedData, a, device: str, ctx) -> float:
    model.eval()
    tot, n = 0.0, 0
    for x, y, m in data.sequential(a.batch, a.eval_batches):
        x, y, m = x.to(device), y.to(device), m.to(device)
        with ctx:
            _, loss = model(x, y, m)
        tot += float(loss)
        n += 1
    model.train()
    return tot / max(1, n)


def save(path: Path, model, opt, step, a, best, scaler=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step,
                "model_cfg": model.config_dict(), "tokenizer_path": str(Path(a.tok).resolve()),
                "args": {k: str(v) for k, v in vars(a).items()}, "best_val": best,
                "scaler": scaler.state_dict() if scaler else None}, tmp)
    tmp.replace(path)  # atomic on Windows and Linux


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="tiny", choices=["tiny", "base"])
    ap.add_argument("--stage", default="pretrain", choices=["pretrain", "sft"])
    ap.add_argument("--tokens", type=Path, default=Path("data/tokens"))
    ap.add_argument("--tok", type=Path, default=Path("checkpoints/tokenizer.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, default=None, help="weights to start from (e.g. pretrain ckpt for SFT)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--time-budget-h", type=float, default=0.0,
                    help="if > 0: measure speed over the first 30 steps, then cap --steps to fit this many hours "
                         "(the cosine schedule is fitted to the new step count)")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = pick_device(a.device)
    tok = GGTokenizer(a.tok)
    train = PackedData(a.tokens, a.stage, "train", a.seq_len)
    val = PackedData(a.tokens, a.stage, "val", a.seq_len)

    over = {"max_seq_len": a.seq_len}
    if a.grad_ckpt is not None:
        over["grad_checkpoint"] = a.grad_ckpt
    cfg = make_config(a.config, tok.vocab_size, **over)
    model = GPT(cfg).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda"))
    ctx, scaler = amp_ctx(device, a.dtype)
    step, best = 0, float("inf")
    last = a.out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        if scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck.get("best_val", best)
        print(f"resumed from {last} at step {step}")
    elif a.init:
        ck = torch.load(a.init, map_location=device, weights_only=False)
        if GPTConfig(**ck["model_cfg"]).d_model != cfg.d_model:
            raise SystemExit("--init checkpoint has a different model size")
        model.load_state_dict(ck["model"])
        print(f"initialised weights from {a.init}")

    run = None
    if a.wandb:
        import wandb
        run = wandb.init(project="ganitguru", name=a.out.name, config=vars(a) | {"params": model.num_params()})

    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "log.jsonl", "a", encoding="utf-8")
    tokens_per_step = a.batch * a.accum * a.seq_len
    print(f"model={a.config} params={model.num_params() / 1e6:.2f}M device={device} stage={a.stage} "
          f"train_tokens={len(train) / 1e6:.1f}M tokens/step={tokens_per_step}")
    rng = np.random.default_rng(a.seed + step)
    model.train()
    t0, tlast = time.time(), time.time()
    start_step, t_budget = step, time.time()
    result = {}
    while step < a.steps:
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for _ in range(a.accum):
            x, y, m = (t.to(device, non_blocking=True) for t in train.batch(a.batch, rng))
            with ctx:
                _, loss = model(x, y, m)
            loss = loss / a.accum
            (scaler.scale(loss) if scaler else loss).backward()
            loss_acc += float(loss)
        if scaler:
            scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip))
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if a.time_budget_h > 0 and step == start_step + 30:
            sec = (time.time() - t_budget) / 29
            fit = start_step + int((a.time_budget_h * 3600 - (time.time() - t0)) / (sec * 1.06))  # 6% for evals
            if fit < a.steps:
                print(json.dumps({"time_budget": f"{sec:.2f}s/step -> steps {a.steps} -> {fit}"}), flush=True)
                a.steps = max(fit, step + 1)
                log.write(json.dumps({"steps_capped_to": a.steps}) + "\n")
        if a.time_budget_h > 0 and step == start_step + 1:
            t_budget = time.time()
        if step % 20 == 0 or step == 1:
            dt = time.time() - tlast
            tlast = time.time()
            rec = {"step": step, "loss": round(loss_acc, 4), "lr": lr, "grad_norm": round(gn, 3),
                   "tok_per_s": round(tokens_per_step * (20 if step > 1 else 1) / max(dt, 1e-9))}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            if run:
                run.log(rec, step=step)
        if step % a.eval_every == 0 or step == a.steps:
            vl = evaluate(model, val, a, device, ctx)
            rec = {"step": step, "val_loss": round(vl, 4), "elapsed_s": round(time.time() - t0, 1)}
            if device == "cuda":
                rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            if run:
                run.log(rec, step=step)
            if vl < best:
                best = vl
                save(a.out / "best.pt", model, opt, step, a, best, scaler)
            result = rec
        if step % a.save_every == 0 or step == a.steps:
            save(last, model, opt, step, a, best, scaler)
    log.close()
    if run:
        run.finish()
    return result


if __name__ == "__main__":
    main()
