"""Compare models on the same question sets: scratch GPT vs fine-tuned vs API vs local server.

    # a model behind any OpenAI-compatible server (llama.cpp llama-server, vLLM, Ollama)
    python -m ganitguru.eval.model_eval --solver openai --base-url http://127.0.0.1:8080/v1 --model qwen-ft-q4 --name qwen_ft_gguf
    # Hugging Face base model, with or without a LoRA adapter (GPU PC)
    python -m ganitguru.eval.model_eval --solver hf --model Qwen/Qwen2.5-Math-1.5B-Instruct --adapter checkpoints/lora_qwen_math_1p5b/final --name qwen_ft
    # the API teacher's text model (Groq -> Gemini -> OpenRouter)
    python -m ganitguru.eval.model_eval --solver api --name api --limit 100
    # the from-scratch GPT
    python -m ganitguru.eval.model_eval --solver scratch --model checkpoints/base_sft/best.pt --name scratch
    # side by side
    python -m ganitguru.eval.model_eval --compare results/model_eval/scratch.json results/model_eval/qwen_ft.json

Reports the model's own final answer (no verifier correction): accuracy per set and per chapter, share of
well-formed replies, latency p50/p95, output tokens per second, and estimated cost per 1,000 questions.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..finetune.format import SYSTEM, SYSTEM_HI, parse_completion, user_text
from .sets import load_all, score


@dataclass
class Reply:
    text: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    final_answer: str | None = None  # set by solvers that parse their own output (scratch)
    extra: dict = field(default_factory=dict)


class Solver(Protocol):
    name: str

    def solve(self, question: str, lang: str = "en") -> Reply: ...


def _messages(question: str, lang: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_HI if lang == "hi" else SYSTEM},
            {"role": "user", "content": user_text(question)}]


class OpenAICompatSolver:
    def __init__(self, base_url: str, model: str, api_key: str = "none", name: str = "openai", max_tokens: int = 700):
        from openai import OpenAI
        self.client, self.model, self.name, self.max_tokens = OpenAI(base_url=base_url, api_key=api_key), model, name, max_tokens

    def solve(self, question: str, lang: str = "en") -> Reply:
        t = time.perf_counter()
        r = self.client.chat.completions.create(model=self.model, messages=_messages(question, lang), temperature=0,
                                                max_tokens=self.max_tokens)
        u = getattr(r, "usage", None)
        return Reply(r.choices[0].message.content or "", time.perf_counter() - t,
                     getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)


class APISolver:
    def __init__(self, name: str = "api"):
        from ..engine2.providers import ProviderPool
        self.pool, self.name = ProviderPool(), name

    def solve(self, question: str, lang: str = "en") -> Reply:
        t = time.perf_counter()
        text, prov, model = self.pool.chat(_messages(question, lang), vision=False, json_mode=False, temperature=0,
                                           max_tokens=700)
        return Reply(text, time.perf_counter() - t, extra={"model": f"{prov.name}/{model}"})


class HFSolver:  # pragma: no cover - GPU PC
    def __init__(self, model: str, adapter: str | None = None, name: str = "hf", load_in_4bit: bool = True,
                 max_new_tokens: int = 600):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(adapter or model)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16) if load_in_4bit else None
        m = AutoModelForCausalLM.from_pretrained(model, quantization_config=q, torch_dtype=torch.float16, device_map="auto")
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter)
        self.model, self.name, self.max_new = m.eval(), name, max_new_tokens

    def solve(self, question: str, lang: str = "en") -> Reply:
        import torch
        ids = self.tok.apply_chat_template(_messages(question, lang), add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(self.model.device)
        t = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        new = out[0, ids.shape[1]:]
        return Reply(self.tok.decode(new, skip_special_tokens=True), time.perf_counter() - t, ids.shape[1], len(new))


class ScratchSolver:  # pragma: no cover - needs torch + checkpoint
    def __init__(self, ckpt: str, name: str = "scratch"):
        import torch
        from ..scratch_llm.generate import load_model
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.tok = load_model(ckpt, self.dev)
        self.name = name

    def solve(self, question: str, lang: str = "en") -> Reply:
        from ..scratch_llm.generate import solve
        t = time.perf_counter()
        r = solve(self.model, self.tok, question, lang, device=self.dev)
        steps = r.parsed.get("steps") or []
        final = r.parsed.get("final_answer") or ""
        text = "Solution:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) + f"\nFinal answer: {final}"
        return Reply(text, time.perf_counter() - t, completion_tokens=r.n_tokens, final_answer=final)


def _pctl(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def run(solver: Solver, rows: list[dict], price_in: float = 0.0, price_out: float = 0.0, log_every: int = 25) -> dict:
    per_set, per_ch = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    lat, tps, items = [], [], []
    formed = errors = tok_in = tok_out = 0
    for i, r in enumerate(rows, 1):
        try:
            rep = solver.solve(r["question"], r.get("lang", "en"))
        except Exception as e:  # noqa: BLE001 - count and keep going
            errors += 1
            items.append({"id": r["id"], "set": r["set"], "ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"})
            continue
        p = parse_completion(rep.text)
        got = rep.final_answer if rep.final_answer is not None else p["final_answer"]
        ok = score(got, r["answer"], r["kind"])
        formed += p["well_formed"] or rep.final_answer is not None
        per_set[r["set"]][0] += ok
        per_set[r["set"]][1] += 1
        per_ch[(r["set"], r["class"], r["chapter"])][0] += ok
        per_ch[(r["set"], r["class"], r["chapter"])][1] += 1
        lat.append(rep.latency_s)
        tok_in += rep.prompt_tokens
        tok_out += rep.completion_tokens
        if rep.completion_tokens and rep.latency_s > 0:
            tps.append(rep.completion_tokens / rep.latency_s)
        items.append({"id": r["id"], "set": r["set"], "ok": ok, "got": got, "want": r["answer"],
                      "latency_s": round(rep.latency_s, 3)})
        if log_every and i % log_every == 0:
            done = sum(v[1] for v in per_set.values())
            print(f"[{solver.name}] {i}/{len(rows)} acc so far {sum(v[0] for v in per_set.values()) / max(done, 1):.1%}",
                  flush=True)
    n = sum(v[1] for v in per_set.values())
    cost_per_1k = ((tok_in * price_in + tok_out * price_out) / 1e6) / max(n, 1) * 1000
    return {
        "solver": solver.name, "questions": len(rows), "answered": n, "errors": errors,
        "accuracy": {s: {"correct": c, "n": t, "acc": round(c / t, 4)} for s, (c, t) in sorted(per_set.items())},
        "overall": round(sum(v[0] for v in per_set.values()) / max(n, 1), 4),
        "well_formed": round(formed / max(n, 1), 4),
        "latency_p50_s": round(_pctl(lat, 0.5), 3), "latency_p95_s": round(_pctl(lat, 0.95), 3),
        "output_tokens_per_s": round(statistics.median(tps), 1) if tps else None,
        "cost_per_1k_questions_usd": round(cost_per_1k, 4),
        "per_chapter": [{"set": s, "class": c, "chapter": ch, "correct": v[0], "n": v[1]}
                        for (s, c, ch), v in sorted(per_ch.items())],
        "items": items,
    }


def compare_table(paths: list[Path]) -> str:
    reps = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    sets = sorted({s for r in reps for s in r["accuracy"]})
    head = ["model"] + sets + ["overall", "well-formed", "p50 s", "p95 s", "tok/s", "$/1k q"]
    rows = [[r["solver"]] + [f"{100 * r['accuracy'][s]['acc']:.1f}% ({r['accuracy'][s]['n']})" if s in r["accuracy"] else "-"
                             for s in sets] +
            [f"{100 * r['overall']:.1f}%", f"{100 * r['well_formed']:.0f}%", r["latency_p50_s"], r["latency_p95_s"],
             r["output_tokens_per_s"] or "-", r["cost_per_1k_questions_usd"]] for r in reps]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", choices=["openai", "api", "hf", "scratch"])
    ap.add_argument("--model", default="")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key", default="none")
    ap.add_argument("--name", default=None)
    ap.add_argument("--sets", default="frozen,ncert,synthetic,real_c78")
    ap.add_argument("--per-chapter", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (API quota)")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M prompt tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--out", default="results/model_eval")
    ap.add_argument("--compare", nargs="+", type=Path)
    a = ap.parse_args()
    if a.compare:
        print(compare_table(a.compare))
        return
    name = a.name or a.solver
    if a.solver == "openai":
        solver = OpenAICompatSolver(a.base_url, a.model, a.api_key, name)
    elif a.solver == "api":
        solver = APISolver(name)
    elif a.solver == "hf":
        solver = HFSolver(a.model, a.adapter, name, load_in_4bit=not a.no_4bit)
    elif a.solver == "scratch":
        solver = ScratchSolver(a.model, name)
    else:
        ap.error("--solver or --compare is required")
    rows = load_all(a.per_chapter, 0, tuple(a.sets.split(",")))
    if a.limit:
        rows = rows[: a.limit]
    rep = run(solver, rows, a.price_in, a.price_out)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("solver", "overall", "accuracy", "well_formed", "latency_p50_s",
                                          "latency_p95_s", "output_tokens_per_s")}, indent=2))


if __name__ == "__main__":
    main()
