"""Sampling with the <calc> tool.

When the model emits </calc>, generation pauses, the expression between <calc> and </calc> is
evaluated by verifier.safe_eval.calc (exact, no eval()), and the result tokens are injected into
the sequence (and KV cache) before generation continues. If the expression is invalid, the text
'ERR' is injected, so a bad tool call shows up in the output instead of being hidden.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from ganitguru.verifier.safe_eval import CalcError, calc

from .format import parse_output, prompt_text
from .model import GPT, GPTConfig
from .tokenizer import GGTokenizer


@dataclass
class GenResult:
    text: str  # continuation after the prompt (with special tokens)
    parsed: dict
    calc_calls: list[tuple[str, str]] = field(default_factory=list)
    n_tokens: int = 0


def load_model(ckpt: str | Path, device: str = "cpu") -> tuple[GPT, GGTokenizer]:
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["model_cfg"])
    cfg.grad_checkpoint = False
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = GGTokenizer(_find_tokenizer(ck["tokenizer_path"], Path(ckpt)))
    if tok.vocab_size != cfg.vocab_size:
        raise ValueError(f"tokenizer vocab {tok.vocab_size} != model vocab {cfg.vocab_size}")
    return model, tok


def _find_tokenizer(saved: str, ckpt: Path) -> Path:
    """The saved absolute path may come from another machine (e.g. Colab): fall back to nearby copies."""
    root = Path(__file__).resolve().parents[2]
    for p in (Path(saved), ckpt.parent / "tokenizer.json", ckpt.parent.parent / "tokenizer.json",
              root / "checkpoints" / "tokenizer.json"):
        if p.exists():
            return p
    raise FileNotFoundError(f"tokenizer not found (saved path {saved})")


@torch.no_grad()
def generate(model: GPT, tok: GGTokenizer, prompt: str, max_new: int = 400, temperature: float = 0.0,
             top_k: int = 0, use_calc: bool = True, device: str = "cpu", seed: int = 0) -> GenResult:
    ids = tok.encode(prompt)
    max_len = model.rope_cos.shape[0]
    caches = [{} for _ in model.blocks]
    x = torch.tensor([ids], device=device)
    logits, _ = model(x, kv_caches=caches, pos=0)
    pos = len(ids)
    out_ids: list[int] = []
    calc_calls: list[tuple[str, str]] = []
    in_calc_from: int | None = None
    gen = torch.Generator(device=device).manual_seed(seed)
    while len(out_ids) < max_new and pos < max_len - 1:
        lg = logits[0, -1].float()
        if temperature <= 0:
            nxt = int(lg.argmax())
        else:
            lg = lg / temperature
            if top_k:
                v, _ = torch.topk(lg, top_k)
                lg[lg < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(lg, -1), 1, generator=gen))
        out_ids.append(nxt)
        feed = [nxt]
        if nxt == tok.eos_id:
            break
        if nxt == tok.calc_open:
            in_calc_from = len(out_ids)
        elif nxt == tok.calc_close and in_calc_from is not None and use_calc:
            expr = tok.decode(out_ids[in_calc_from:-1])
            try:
                res = calc(expr)
            except (CalcError, ZeroDivisionError, ValueError, SyntaxError):
                res = "ERR"
            calc_calls.append((expr, res))
            inj = tok.encode(res)
            out_ids += inj
            feed += inj
            in_calc_from = None
        logits, _ = model(torch.tensor([feed], device=device), kv_caches=caches, pos=pos)
        pos += len(feed)
    text = tok.decode(out_ids)
    return GenResult(text=text, parsed=parse_output(text), calc_calls=calc_calls, n_tokens=len(out_ids))


def solve(model: GPT, tok: GGTokenizer, question: str, lang: str = "en", student_steps=None,
          student_answer=None, device: str = "cpu", **kw) -> GenResult:
    return generate(model, tok, prompt_text(question, lang, student_steps, student_answer), device=device, **kw)
