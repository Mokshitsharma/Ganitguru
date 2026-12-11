"""Load test any OpenAI-compatible endpoint (llama.cpp llama-server, vLLM, Ollama) with real questions.

    python scripts/bench_serving.py --base-url http://127.0.0.1:8080/v1 --model qwen-q4 --concurrency 1 4 8 --n 40

Per concurrency level: requests/s, output tokens/s (total), latency p50/p95, time to first token p50
(streaming), errors. Writes results/serving/<model>.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ganitguru.eval.model_eval import _messages, _pctl  # noqa: E402
from ganitguru.eval.sets import load_all  # noqa: E402


def one(client, model: str, q: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    ttft, n = None, 0
    try:
        stream = client.chat.completions.create(model=model, messages=_messages(q, "en"), temperature=0,
                                                max_tokens=max_tokens, stream=True)
        for ch in stream:
            if ch.choices and ch.choices[0].delta.content:
                ttft = ttft or time.perf_counter() - t0
                n += 1  # one streamed chunk is about one token on llama.cpp and vLLM
        return {"ok": True, "latency": time.perf_counter() - t0, "ttft": ttft or 0, "tokens": n}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:100]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="none")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()
    from openai import OpenAI
    client = OpenAI(base_url=a.base_url, api_key=a.api_key)
    qs = [r["question"] for r in load_all(3, 0, ("frozen", "synthetic"))][: a.n]
    out = {"model": a.model, "base_url": a.base_url, "levels": []}
    for c in a.concurrency:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(c) as ex:
            res = list(ex.map(lambda q: one(client, a.model, q, a.max_tokens), qs))
        wall = time.perf_counter() - t0
        ok = [r for r in res if r["ok"]]
        lvl = {"concurrency": c, "requests": len(res), "errors": len(res) - len(ok),
               "requests_per_s": round(len(ok) / wall, 3), "output_tokens_per_s": round(sum(r["tokens"] for r in ok) / wall, 1),
               "latency_p50_s": round(_pctl([r["latency"] for r in ok], .5), 3),
               "latency_p95_s": round(_pctl([r["latency"] for r in ok], .95), 3),
               "ttft_p50_s": round(statistics.median([r["ttft"] for r in ok]), 3) if ok else None}
        out["levels"].append(lvl)
        print(json.dumps(lvl))
    p = Path("results/serving")
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{a.model.replace('/', '_')}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
