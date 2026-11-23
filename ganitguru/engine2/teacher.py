"""Engine 2: API-based teacher.

image -> local OpenCV quality check + handwriting rater
      -> vision LLM (Groq first; fallbacks) with the teacher prompt, JSON forced/validated (one re-ask)
      -> blend handwriting (local vs LLM, configurable weight)
      -> verifier (sympy/Fraction) as source of truth; text-only LLM checker when the verifier
         cannot parse the question type.
"""
from __future__ import annotations

import base64
import json
import re
import time
from typing import Optional

import cv2
import numpy as np
from pydantic import BaseModel, ValidationError

from ..config import vision_enabled
from ..finalize import finalize
from ..schema import Evaluation, Extracted, Handwriting, ImageCheck, Meta, Solution, TeacherResult
from ..vision.handwriting import SUBSCORES, rate
from ..vision.quality import check_quality, load_image
from . import prompts
from .providers import AllProvidersFailed, ProviderPool


class LLMOutput(BaseModel):
    image_check: Optional[ImageCheck] = None
    handwriting: Optional[Handwriting] = None
    extracted: Extracted
    solution: Solution
    evaluation: Evaluation


def encode_image(img_bgr: np.ndarray, max_side: int, max_bytes: int) -> str:
    """JPEG data URL under the provider's limits (base64 adds 4/3)."""
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img_bgr = cv2.resize(img_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    for q in (90, 80, 70, 60, 50, 40):
        ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok and len(buf) * 4 / 3 <= max_bytes:
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
        if q == 40:
            img_bgr = cv2.resize(img_bgr, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 40])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def extract_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        raise ValueError("no JSON object found")
    return json.loads(t[i:j + 1])


class APITeacher:
    def __init__(self, pool: ProviderPool | None = None, local_hw_weight: float | None = None):
        self.pool = pool or ProviderPool()
        w = self.pool.cfg.get("blend", {}).get("local_handwriting_weight", 0.6)
        self.w_local = w if local_hw_weight is None else local_hw_weight

    # ------------------------------------------------------------------ LLM calls
    def _ask(self, messages: list[dict], vision: bool) -> tuple[LLMOutput, str, str]:
        text, prov, model = self.pool.chat(messages, vision=vision, json_mode=True)
        try:
            return LLMOutput.model_validate(extract_json(text)), prov.name, model
        except (ValueError, ValidationError) as e:
            err = str(e)[:500]
        msgs = messages + [{"role": "assistant", "content": text[:4000]},
                           {"role": "user", "content": prompts.REASK.format(error=err)}]
        text, prov, model = self.pool.chat(msgs, vision=vision, json_mode=True)
        return LLMOutput.model_validate(extract_json(text)), prov.name, model  # raises if still invalid

    def checker(self, question: str) -> Optional[str]:
        text, _, _ = self.pool.chat([{"role": "system", "content": prompts.CHECKER_SYSTEM},
                                     {"role": "user", "content": question}], vision=False, json_mode=True,
                                    temperature=0.0, max_tokens=400)
        return str(extract_json(text).get("final_answer", "")).strip() or None

    # ------------------------------------------------------------------ public
    def evaluate(self, image: bytes | np.ndarray | None = None, text: str | None = None, lang: str = "en",
                 student_steps: Optional[list[str]] = None, student_answer: Optional[str] = None) -> TeacherResult:
        """Text mode (default, ENABLE_VISION=false) uses only a text model, no vision model is needed.
        `student_steps` / `student_answer` are the student's typed working (optional)."""
        t0 = time.time()
        if image is not None and not vision_enabled():
            raise ValueError("image input is disabled (ENABLE_VISION=false); send the question as text")
        sys_msg = {"role": "system", "content": prompts.SYSTEM.format(language=prompts.language_name(lang))}
        meta = Meta(engine="api", lang=lang)
        local_hw = None
        if image is not None:
            img = load_image(image)
            q = check_quality(img)
            if not q.valid:
                return _retake(q.as_schema(), lang, meta, t0)
            local_hw = rate(q.ink, lang)
            prov0 = self.pool.available(vision=True)
            if not prov0:
                raise ValueError("The online teacher cannot read photos right now (no vision model is available for "
                                 "your API keys). Use the offline teacher for photos, or type the question.")
            limits = (prov0[0].max_image_side, prov0[0].max_image_bytes) if prov0 else (1600, 3_500_000)
            url = encode_image(img, *limits)
            user = [{"type": "text", "text": "Here is the student's work. Follow the instructions."},
                    {"type": "image_url", "image_url": {"url": url}}]
            out, pname, model = self._ask([sys_msg, {"role": "user", "content": user}], vision=True)
            if out.image_check is None:
                out.image_check = ImageCheck(**q.as_schema())
            out.image_check.issues = sorted(set(out.image_check.issues) | set(q.issues))
        else:
            if not text or not text.strip():
                raise ValueError("give a typed question")
            from ..engine1.teacher import clean_student_work
            steps_in, answer_in = clean_student_work(student_steps, student_answer)
            if steps_in is None:
                content = prompts.TEXT_ONLY_NOTE + "\n\nQuestion: " + text.strip()
            else:
                numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(steps_in, 1))
                content = (f"{prompts.TEXT_WITH_WORK_NOTE}\n\nQuestion: {text.strip()}\n"
                           f"Student's working:\n{numbered}\nStudent's final answer: {answer_in}")
            out, pname, model = self._ask([sys_msg, {"role": "user", "content": content}], vision=False)
            out.handwriting = None
            out.image_check = None  # no photo
            # what the student typed is the record, not the model's re-copy of it
            out.extracted.question = text.strip()
            out.extracted.student_steps, out.extracted.student_answer = steps_in or [], answer_in or ""
            if steps_in is None:
                out.evaluation.student_correct = None
        meta.provider, meta.model = pname, model
        hw = self._blend(local_hw, out.handwriting) if image is not None else None
        res = TeacherResult(image_check=out.image_check, handwriting=hw, extracted=out.extracted,
                            solution=out.solution, evaluation=out.evaluation, meta=meta)
        explain = None
        if res.extracted.student_steps:
            explain = self._explainer(res.extracted.question, res.extracted.student_steps, lang)
        res = finalize(res, checker=self._safe_checker, explain=explain)
        res.meta.latency_s = round(time.time() - t0, 2)
        return res

    def _explainer(self, question: str, steps: list[str], lang: str):
        """explain(k): one short text-model call that explains the verified first wrong step k."""
        def explain(k: int):
            from ..verifier import ground_truth
            gt = ground_truth(question)
            msg = prompts.EXPLAIN_STEP.format(language=prompts.language_name(lang), question=question, k=k,
                                              steps=chr(10).join(f"{i}. {s}" for i, s in enumerate(steps, 1)),
                                              truth=gt.text if gt else "unknown")
            text, _, _ = self.pool.chat([{"role": "user", "content": msg}], vision=False, json_mode=True,
                                        temperature=0.3, max_tokens=500)
            d = extract_json(text)
            return str(d.get("teacher_feedback", "")).strip(), str(d.get("hint_for_next_time", "")).strip()
        return explain

    def _safe_checker(self, q: str) -> Optional[str]:
        try:
            return self.checker(q)
        except (AllProvidersFailed, ValueError, json.JSONDecodeError):
            return None

    def _blend(self, local, llm: Optional[Handwriting]) -> Handwriting:
        if local is None or not local.reliable:
            if llm is not None:
                return llm
            return Handwriting(score_10=0, legibility=0, size_consistency=0, alignment=0, spacing=0, neatness=0,
                               feedback=local.feedback if local else "")
        if llm is None:
            return Handwriting(**local.as_schema())
        w = self.w_local
        vals = {k: round(w * local.sub[k] + (1 - w) * getattr(llm, k), 1) for k in SUBSCORES}
        score = round(w * local.score_10 + (1 - w) * llm.score_10, 1)
        # local feedback is measured and specific; keep the LLM's if it adds a different point
        fb = local.feedback if not llm.feedback else f"{local.feedback} {llm.feedback}".strip()
        return Handwriting(score_10=score, feedback=fb[:600], **vals)


def _retake(qc: dict, lang: str, meta: Meta, t0: float) -> TeacherResult:
    msg = {"en": "I can't read this photo properly ({}). Please take it again in good light, holding the phone "
                 "straight above the page.",
           "hi": "मैं यह फ़ोटो ठीक से नहीं पढ़ पा रहा ({})। कृपया अच्छी रोशनी में, फ़ोन को पेज के ठीक ऊपर सीधा रखकर "
                 "दोबारा फ़ोटो लो।"}[lang if lang == "hi" else "en"].format(", ".join(qc["issues"]))
    meta.notes.append("image rejected by local quality check; no API call made")
    meta.latency_s = round(time.time() - t0, 2)
    return TeacherResult(image_check=ImageCheck(**qc), handwriting=None, extracted=Extracted(question=""),
                         solution=Solution(), evaluation=Evaluation(teacher_feedback=msg), meta=meta)
