"""One chat interface over several OpenAI-compatible providers (Groq first, then Gemini, OpenRouter).

* Keys come from .env (GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY).
* Model ids are NOT hard-coded: at startup each provider's /models list is fetched and the
  first entry of configs/models.yaml's preference list that matches (exact or glob) is used.
* Errors: retry with backoff, then fall back to the next provider.
* Rate limits (429): move on to the next provider at once. Only the last provider waits and retries,
  honouring the Retry-After header (capped by retry.max_wait_s). The 2026-11-23 Class 6 run lost 7/66
  answers to Groq 429s because no other provider had a key; status() now warns when only one is usable.

    python -m ganitguru.engine2.providers --list    # show live models and what would be picked
"""
from __future__ import annotations

import fnmatch
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from ..config import vision_enabled
from ..obs.trace import cost_usd, span

log = logging.getLogger("ganitguru.providers")
ROOT = Path(__file__).resolve().parents[2]
MODELS_YAML = ROOT / "configs" / "models.yaml"


class AllProvidersFailed(RuntimeError):
    pass


@dataclass
class Provider:
    name: str
    base_url: str
    env_key: str
    json_mode: bool
    max_image_bytes: int
    max_image_side: int
    vision_prefs: list[str]
    text_prefs: list[str]
    client: Any = None
    live_models: list[str] = field(default_factory=list)
    image_models: set[str] | None = None  # from metadata when the provider reports modalities
    vision_model: str | None = None
    text_model: str | None = None
    error: str | None = None


def pick_model(prefs: list[str], live: list[str], allowed: set[str] | None = None) -> str | None:
    pool = [m for m in live if allowed is None or m in allowed]
    for pat in prefs:
        if pat in pool:
            return pat
        hits = sorted(m for m in pool if fnmatch.fnmatchcase(m, pat))
        if hits:
            return hits[0]
    return None


def load_env(path: Path | None = None) -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(path or ROOT / ".env", override=False)
    except ImportError:  # pragma: no cover
        pass


class ProviderPool:
    def __init__(self, cfg_path: Path = MODELS_YAML, client_factory: Callable[..., Any] | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        load_env()
        self.cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        self.retry = self.cfg.get("retry", {})
        self.sleep = sleep
        self.client_factory = client_factory or self._openai_client
        self.providers: list[Provider] = []
        for p in self.cfg["providers"]:
            self.providers.append(Provider(p["name"], p["base_url"], p["env_key"], p.get("json_mode", False),
                                           p.get("max_image_bytes", 3_500_000), p.get("max_image_side", 1600),
                                           p.get("vision", []), p.get("text", [])))
        self._discovered = False

    def _openai_client(self, base_url: str, api_key: str):
        from openai import OpenAI
        return OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=self.retry.get("timeout_s", 60))

    # ------------------------------------------------------------------ discovery
    def discover(self, force: bool = False) -> list[Provider]:
        if self._discovered and not force:
            return self.providers
        for p in self.providers:
            key = os.environ.get(p.env_key, "").strip()
            if not key:
                p.error = f"{p.env_key} not set"
                continue
            try:
                p.client = self.client_factory(base_url=p.base_url, api_key=key)
                models = p.client.models.list()
                data = list(getattr(models, "data", models))
                p.live_models = [getattr(m, "id", None) or m["id"] for m in data]
                p.text_model = pick_model(p.text_prefs, p.live_models)
                if vision_enabled():
                    p.image_models = _image_capable(data)
                    p.vision_model = pick_model(p.vision_prefs, p.live_models, p.image_models)
                    p.error = None if (p.vision_model or p.text_model) else "no preferred model is live"
                else:  # text-only mode: a vision model is not needed
                    p.vision_model = None
                    p.error = None if p.text_model else "no preferred text model is live"
            except Exception as e:  # noqa: BLE001 - discovery failure disables this provider only
                p.error = f"discovery failed: {type(e).__name__}: {str(e)[:160]}"
            log.info("provider %s vision=%s text=%s error=%s", p.name, p.vision_model, p.text_model, p.error)
        self._discovered = True
        return self.providers

    def status(self) -> list[dict]:
        return [{"name": p.name, "vision_model": p.vision_model, "text_model": p.text_model, "error": p.error}
                for p in self.discover()]

    def warnings(self) -> list[str]:
        usable = [p for p in self.discover() if p.client and p.text_model]
        if len(usable) < 2:
            return [f"only {len(usable)} provider(s) usable: a rate limit on it fails the request. "
                    "Add GEMINI_API_KEY or OPENROUTER_API_KEY to .env for a fallback."]
        return []

    def available(self, vision: bool) -> list[Provider]:
        return [p for p in self.discover() if p.client and (p.vision_model if vision else p.text_model)]

    # ------------------------------------------------------------------ calls
    def chat(self, messages: list[dict], vision: bool, json_mode: bool = True, temperature: float = 0.2,
             max_tokens: int = 2000) -> tuple[str, Provider, str]:
        provs = self.available(vision)
        if not provs:
            raise AllProvidersFailed("no provider available: " + "; ".join(f"{p.name}: {p.error}" for p in self.providers))
        errors = []
        backoff = self.retry.get("backoff_s", [1, 3, 8])
        max_wait = float(self.retry.get("max_wait_s", 20))
        for idx, p in enumerate(provs):
            last = idx == len(provs) - 1
            model = p.vision_model if vision else p.text_model
            use_json = json_mode and p.json_mode
            for attempt in range(self.retry.get("attempts_per_provider", 3)):
                try:
                    kw: dict = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
                    if use_json:
                        kw["response_format"] = {"type": "json_object"}
                    with span("llm.chat", provider=p.name, model=model, vision=vision, attempt=attempt + 1) as sp:
                        r = p.client.chat.completions.create(**kw)
                        u = getattr(r, "usage", None)
                        pt, ct = getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0
                        sp.update(prompt_tokens=pt, completion_tokens=ct, cost_usd=cost_usd(model, pt, ct))
                    text = r.choices[0].message.content or ""
                    if not text.strip():
                        raise ValueError("empty response")
                    return text, p, model
                except Exception as e:  # noqa: BLE001
                    kind = _classify(e)
                    errors.append(f"{p.name}/{model} try {attempt + 1}: {kind}: {str(e)[:120]}")
                    log.warning(errors[-1])
                    if kind == "json_failed" and use_json:
                        # Groq rejects replies that fail its JSON check (400 json_validate_failed). Retry at once
                        # without JSON mode: the caller extracts the JSON object from plain text.
                        use_json = False
                        continue
                    if kind in ("fatal", "json_failed"):  # bad key / bad request: no point retrying this provider
                        break
                    if kind == "rate_limit" and not last:  # another provider is free: don't wait on this one
                        break
                    if attempt + 1 < self.retry.get("attempts_per_provider", 3):
                        wait = backoff[min(attempt, len(backoff) - 1)]
                        if kind == "rate_limit":
                            wait = min(max(wait, _retry_after(e) or 0), max_wait)
                        self.sleep(wait)
        raise AllProvidersFailed(" | ".join(errors))


def _image_capable(data: list) -> set[str] | None:
    """OpenRouter-style metadata: architecture.input_modalities. None if the provider doesn't say."""
    out, seen = set(), False
    for m in data:
        arch = getattr(m, "architecture", None) or (m.get("architecture") if isinstance(m, dict) else None)
        if isinstance(arch, dict) and "input_modalities" in arch:
            seen = True
            if "image" in arch["input_modalities"]:
                out.add(getattr(m, "id", None) or m["id"])
    return out if seen else None


def _retry_after(e: Exception) -> float | None:
    """Seconds from a Retry-After header on the error's HTTP response, if the provider sent one."""
    resp = getattr(e, "response", None)
    headers = getattr(resp, "headers", None) or {}
    try:
        v = headers.get("retry-after") or headers.get("Retry-After")
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _classify(e: Exception) -> str:
    name = type(e).__name__
    status = getattr(e, "status_code", None)
    if name in ("RateLimitError",) or status == 429:
        return "rate_limit"
    if name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError") or status in (401, 403, 404):
        return "fatal"
    if name == "BadRequestError" or status == 400:
        msg = str(e)
        if "json_validate_failed" in msg or "Failed to generate JSON" in msg:
            return "json_failed"
        return "fatal"
    return "transient"  # timeouts, connection errors, 5xx, empty replies


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print live models per provider")
    a = ap.parse_args()
    pool = ProviderPool()
    for p in pool.discover():
        print(json.dumps({"provider": p.name, "vision_model": p.vision_model, "text_model": p.text_model,
                          "error": p.error}))
        if a.list and p.live_models:
            print("   live:", ", ".join(sorted(p.live_models)[:80]))
