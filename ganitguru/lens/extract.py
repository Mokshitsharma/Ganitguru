"""Step 2: one notebook page image -> strict JSON (schema.PageExtraction) via the GanitGuru provider chain.

* Provider order comes from configs/lens.yaml (Gemini first, Groq vision fallback); the vision model per provider is
  chosen from lens.yaml's own list, so the GanitGuru app's configs/models.yaml is not touched.
* Every response is cached on disk under data/gradepulse/cache/, keyed by the image's SHA-256, prompt version, pass
  and attempt. A re-run reads the cache and makes no API call.
* The reply is validated with Pydantic. On failure the model is asked once more with the validation error. A second
  failure marks the page "needs_manual" (a hand-written JSON can be put in data/gradepulse/manual/<key>.json).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from . import DATA, ROOT, load_config
from .schema import PageExtraction

log = logging.getLogger("ganitguru.lens.extract")
CACHE = DATA / "cache"
EXTRACTED = {"p1": DATA / "extracted", "p2": DATA / "extracted_pass2"}
MANUAL = DATA / "manual"

PROMPT = """You are transcribing ONE page of a Class 7 student's maths notebook (NCERT Ganita Prakash, India) for a
research study. Transcribe exactly what is on the page. NEVER guess, correct, or complete the student's work.
Anything you cannot read is the string "unclear". Every value must be visible on this page.

Return ONE JSON object, no prose, with exactly these keys:
{
 "page_no": printed/written page number in the "Page No." box, as a string, or "unclear", or null if there is none,
 "date": date as written (e.g. "06-04-26"), or null if none,
 "heading": chapter/topic heading as written, or null,
 "items": [ one object per numbered question, definition, exercise part, table or note block, top to bottom:
  {
   "item_id": number/label as written, e.g. "7", "2(b)", "Q3"; for unnumbered notes use "note-1", "note-2", ...,
   "item_type": one of "definition","computation","word_problem","comparison","pattern","puzzle","table","note","unclear",
   "question_text": the question if the student copied it, else null,
   "student_steps": [each line of working exactly as written, in order; do not merge or fix lines],
   "final_answer": the answer as written (keep commas, symbols like < > =, words), or null if none,
   "num_steps_shown": the number of entries in student_steps,
   "strikethroughs": {"count": number of crossed-out pieces in this item, "crossed_out": [what was crossed out, as written, or "unclear"]},
   "alternative_method": {"present": "yes" if the student shows a second/"other way" method, else "no", "text": that method or null},
   "left_blank_or_question_mark": "yes" if the item is left blank or has only a "?", else "no",
   "teacher_mark": RED-pen mark on this item: "tick","cross","correction" (teacher wrote a fix),"none","unclear",
   "teacher_correction_text": what the teacher wrote, or null,
   "language_notes": e.g. "Hindi gloss (पूर्ण संख्या) next to term", or null,
   "hindi_gloss": "yes" if any Hindi/Devanagari text is in this item, else "no",
   "spelling_errors": [English words the student misspelt, exactly as written; [] if none],
   "legibility": 1 (unreadable) to 5 (very clear) for this item's handwriting, or "unclear",
   "confidence": "high","medium" or "low" = how sure you are of this item's transcription
  }
 ]
}
Rules:
- Item types: definition = defines a term; computation = numeric working; word_problem = story sum; comparison = uses
  < > = or "greater/smaller"; pattern = number patterns/sequences; puzzle; table = a filled table/chart; note = copied
  notes or examples that are not an exercise.
- Teacher marks are in red pen; the student writes in blue/black. A red tick is "tick". A red line through work with
  red writing is "correction". A signature/date in red is not a mark on an item.
- Use digits exactly as written (Indian commas like 29,05,32,481 stay as they are).
- num_steps_shown MUST equal the length of student_steps.
"""


def image_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cache_key(img_sha: str, prompt_version: str, pass_tag: str, attempt: int) -> str:
    return f"{img_sha[:24]}-{prompt_version}-{pass_tag}-a{attempt}"


def parse_reply(text: str) -> dict:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        raise ValueError("no JSON object in the reply")
    return json.loads(t[i:j + 1])


def validate(text: str) -> PageExtraction:
    return PageExtraction.model_validate(parse_reply(text))


class Extractor:
    def __init__(self, cfg: dict | None = None, pass_tag: str = "p1", pool=None, sleep=time.sleep):
        self.cfg = cfg or load_config()
        self.ec = self.cfg["extraction"]
        self.pass_tag = pass_tag
        self._pool = pool
        self.sleep = sleep
        self._last_call = 0.0
        CACHE.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ providers
    @property
    def pool(self):
        if self._pool is None:
            from ..engine2.providers import ProviderPool, pick_model
            pool = ProviderPool()
            pool.discover()
            order = self.ec["provider_order" if self.pass_tag == "p1" else "pass2_provider_order"]
            prefs = self.ec.get("vision_models", {})
            keep = []
            for name in order:
                for p in pool.providers:
                    if p.name == name:
                        if p.client and name in prefs:
                            p.vision_model = pick_model(prefs[name], p.live_models, p.image_models)
                        keep.append(p)
            pool.providers = keep
            self._pool = pool
        return self._pool

    def _call(self, messages: list[dict]) -> tuple[str, str, str]:
        wait = self.ec.get("min_interval_s", 0) - (time.monotonic() - self._last_call)
        if wait > 0:
            self.sleep(wait)
        text, prov, model = self.pool.chat(messages, vision=True, json_mode=True,
                                           temperature=self.ec.get("temperature", 0.1),
                                           max_tokens=self.ec.get("max_tokens", 8000))
        self._last_call = time.monotonic()
        return text, prov.name, model

    def _cached_call(self, key: str, messages: list[dict]) -> dict:
        f = CACHE / f"{key}.json"
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
            rec["from_cache"] = True
            return rec
        text, prov, model = self._call(messages)
        rec = {"key": key, "provider": prov, "model": model, "response": text,
               "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        rec["from_cache"] = False
        return rec

    # ------------------------------------------------------------ one page
    def extract_page(self, entry: dict) -> dict:
        import cv2

        from ..engine2.teacher import encode_image
        path = ROOT / entry["path"]
        manual = MANUAL / f"{entry['key']}.json"
        base = {"key": entry["key"], "student": entry["student"], "scan": entry["scan"], "side": entry["side"],
                "image": entry["path"], "pass": self.pass_tag}
        if self.pass_tag == "p1" and manual.exists():
            data = PageExtraction.model_validate(json.loads(manual.read_text(encoding="utf-8")))
            return {**base, "status": "manual", "provider": "human", "model": "manual entry",
                    "data": data.model_dump(), "errors": []}
        sha = image_hash(path)
        img_url = encode_image(cv2.imread(str(path)), 2000, 3_500_000)
        messages = [{"role": "user", "content": [{"type": "text", "text": PROMPT},
                                                 {"type": "image_url", "image_url": {"url": img_url}}]}]
        errors, recs = [], []
        for attempt in (1, 2):
            rec = self._cached_call(cache_key(sha, self.ec["prompt_version"], self.pass_tag, attempt), messages)
            recs.append(rec)
            try:
                data = validate(rec["response"])
                return {**base, "status": "ok", "attempts": attempt, "provider": rec["provider"],
                        "model": rec["model"], "from_cache": rec["from_cache"], "image_sha256": sha,
                        "data": data.model_dump(), "errors": errors}
            except (ValidationError, ValueError) as e:
                msg = str(e)[:1500]
                errors.append(f"attempt {attempt}: {msg}")
                messages = messages + [
                    {"role": "assistant", "content": rec["response"][:12000]},
                    {"role": "user", "content": "Your JSON failed validation:\n" + msg +
                     "\nReturn the corrected, complete JSON object only. Same rules: never guess; unreadable = \"unclear\"."}]
        return {**base, "status": "needs_manual", "attempts": 2, "provider": recs[-1]["provider"],
                "model": recs[-1]["model"], "image_sha256": sha, "data": None, "errors": errors}


def extract_all(entries: list[dict], pass_tag: str = "p1", cfg: dict | None = None, extractor: Extractor | None = None,
                progress=print) -> list[dict]:
    ex = extractor or Extractor(cfg, pass_tag)
    out_dir = EXTRACTED[pass_tag]
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for n, e in enumerate(entries, 1):
        try:
            r = ex.extract_page(e)
        except Exception as err:  # noqa: BLE001 - providers down: record and continue, re-run later
            r = {"key": e["key"], "student": e["student"], "scan": e["scan"], "side": e["side"], "image": e["path"],
                 "pass": pass_tag, "status": "failed", "data": None, "errors": [f"{type(err).__name__}: {str(err)[:400]}"]}
        (out_dir / f"{e['key']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        progress(f"[{n}/{len(entries)}] {e['key']}: {r['status']} {r.get('provider', '')}/{r.get('model', '')}"
                 f"{' (cache)' if r.get('from_cache') else ''} items={len((r.get('data') or {}).get('items', []))}")
        results.append(r)
    return results


def load_extracted(pass_tag: str = "p1") -> list[dict]:
    d = EXTRACTED[pass_tag]
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(d.glob("*.json"))] if d.exists() else []
