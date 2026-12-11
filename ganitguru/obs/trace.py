"""Lightweight tracing for LLM calls and agent steps: one JSON line per span.

Spans go to data/traces/<date>.jsonl (GANITGURU_TRACE_DIR overrides; GANITGURU_TRACE=off disables).
Each span: trace_id, span name, start time, latency, status, and attributes such as provider, model,
prompt/completion tokens and estimated cost. If LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set and
the langfuse package is installed, spans are also sent there (optional, free tier).

    with span("tutor.plan", student_id="S01") as s:
        ...
        s["tool_calls"] = 3
"""
from __future__ import annotations

import contextvars
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)
_lock = threading.Lock()
# USD per 1M tokens (input, output) for cost estimates; free tiers cost 0 but the number shows the paid-tier cost.
PRICES = {"llama-3.3-70b-versatile": (0.59, 0.79), "openai/gpt-oss-120b": (0.15, 0.75),
          "openai/gpt-oss-20b": (0.10, 0.50), "gemini-2.5-flash": (0.30, 2.50)}


def enabled() -> bool:
    return os.environ.get("GANITGURU_TRACE", "on").lower() not in ("0", "off", "false", "no")


def trace_dir() -> Path:
    return Path(os.environ.get("GANITGURU_TRACE_DIR") or ROOT / "data" / "traces")


def cost_usd(model: str | None, prompt_tokens: int, completion_tokens: int) -> float | None:
    if not model:
        return None
    key = next((k for k in PRICES if model.endswith(k) or k in model), None)
    if key is None:
        return None
    pi, po = PRICES[key]
    return round((prompt_tokens * pi + completion_tokens * po) / 1e6, 6)


def _write(rec: dict) -> None:
    if not enabled():
        return
    d = trace_dir()
    d.mkdir(parents=True, exist_ok=True)
    with _lock, open(d / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


@contextmanager
def span(name: str, **attrs):
    tid = _trace_id.get()
    token = None
    if tid is None:
        tid = uuid.uuid4().hex[:16]
        token = _trace_id.set(tid)
    rec: dict = dict(attrs)
    t0 = time.perf_counter()
    status = "ok"
    try:
        yield rec
    except Exception as e:
        status = f"error: {type(e).__name__}: {str(e)[:200]}"
        raise
    finally:
        _write({"trace_id": tid, "span": name, "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "latency_s": round(time.perf_counter() - t0, 4), "status": status, **rec})
        if token is not None:
            _trace_id.reset(token)


def summary(path: Path | None = None) -> dict:
    """Totals per span name: calls, errors, p50/p95 latency, tokens, cost. Used by GET /api/traces/summary."""
    files = [path] if path else sorted(trace_dir().glob("*.jsonl"))
    by: dict[str, dict] = {}
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            b = by.setdefault(r["span"], {"calls": 0, "errors": 0, "lat": [], "prompt_tokens": 0,
                                          "completion_tokens": 0, "cost_usd": 0.0})
            b["calls"] += 1
            b["errors"] += r["status"] != "ok"
            b["lat"].append(r["latency_s"])
            b["prompt_tokens"] += r.get("prompt_tokens") or 0
            b["completion_tokens"] += r.get("completion_tokens") or 0
            b["cost_usd"] += r.get("cost_usd") or 0
    out = {}
    for k, b in by.items():
        lat = sorted(b.pop("lat"))
        b["latency_p50_s"] = lat[len(lat) // 2] if lat else None
        b["latency_p95_s"] = lat[min(len(lat) - 1, int(0.95 * (len(lat) - 1) + 0.5))] if lat else None
        b["cost_usd"] = round(b["cost_usd"], 6)
        out[k] = b
    return out
