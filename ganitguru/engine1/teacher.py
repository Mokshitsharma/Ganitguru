"""Engine 1: fully from-scratch pipeline (no pretrained weights anywhere).

photo -> quality check (OpenCV) -> handwriting rater -> line OCR (CRNN) -> question / steps / answer
      -> scratch GPT (solve + judge the student's steps, with the <calc> tool) -> verifier.
If the model's final answer disagrees with the verifier, the verifier's answer is used and
meta.model_confident = False, so a student never receives a wrong answer from a parsable question.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

import torch

from ..config import vision_enabled
from ..finalize import finalize
from ..schema import Evaluation, Extracted, Handwriting, ImageCheck, Meta, Solution, TeacherResult
from ..vision.handwriting import rate
from ..vision.quality import check_quality, load_config, load_image, maths_symbol_ratio

ROOT = Path(__file__).resolve().parents[2]
LLM_CANDIDATES = ["checkpoints/base_sft/best.pt", "checkpoints/base_pre/best.pt", "checkpoints/tiny_sft/best.pt",
                  "checkpoints/tiny_pre/best.pt"]
OCR_CKPT = ROOT / "checkpoints" / "ocr" / "best.pt"


def find_llm_ckpt() -> Optional[Path]:
    for c in LLM_CANDIDATES:
        p = ROOT / c
        if p.exists():
            return p
    return None


def ocr_to_work(lines: list[str]) -> tuple[str, list[str], str]:
    """Turn OCR lines into (question, student_steps, student_answer).

    Layout assumed (typical notebook): first line holds the question (an expression, maybe followed by
    '= ...' as the first step) and later lines continue with '= ...' or new equations; the last value
    after '=' is the student's answer."""
    lines = [ln.strip() for ln in lines if ln.strip()]
    if not lines:
        return "", [], ""
    first = lines[0]
    has_var = bool(re.search(r"[a-z]", first))
    steps: list[str] = []
    if has_var and first.count("=") == 1:  # an equation to solve: '2x+3=11'
        question = f"Solve: {first}"
        steps = lines[1:]
    else:
        lhs, sep, rest = first.partition("=")
        question = ("Simplify: " if has_var else "Evaluate: ") + lhs
        if sep and rest:
            steps.append(first)
        steps += lines[1:]
    answer = ""
    if steps:
        last = steps[-1]
        answer = last.rsplit("=", 1)[-1].strip() if "=" in last else last
    return question, steps, answer


class ScratchTeacher:
    def __init__(self, llm_ckpt: str | Path | None = None, ocr_ckpt: str | Path | None = None, device: str | None = None):
        import os
        self.device = device or os.environ.get("GANITGURU_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.llm_path = Path(llm_ckpt) if llm_ckpt else find_llm_ckpt()
        self.ocr_path = Path(ocr_ckpt) if ocr_ckpt else OCR_CKPT
        self._llm = self._tok = self._ocr = None

    def status(self) -> dict:
        return {"llm_checkpoint": str(self.llm_path) if self.llm_path else None,
                "ocr_checkpoint": str(self.ocr_path) if self.ocr_path.exists() and vision_enabled() else None,
                "device": self.device, "vision_enabled": vision_enabled()}

    def _load(self):
        if self._llm is None:
            if not self.llm_path or not self.llm_path.exists():
                raise RuntimeError("no scratch LLM checkpoint found; train one first (see README)")
            from ..scratch_llm.generate import load_model
            self._llm, self._tok = load_model(self.llm_path, self.device)
        if self._ocr is None and vision_enabled() and self.ocr_path.exists():
            from ..scratch_ocr.infer import OCRModel
            self._ocr = OCRModel(self.ocr_path, self.device)

    def _explainer(self, g, question, lang, steps_in, answer_in):
        """explain(k): let the scratch model write the critique for a step the step checker chose, by
        forcing its output to start with '<critique><wrong><wrong_step>k<marks>'."""
        def explain(k: int):
            from ..scratch_llm.format import prompt_text
            from ..scratch_llm.generate import generate
            solution = g.text.split("<critique>")[0].split("<eos>")[0]
            prefix = (prompt_text(question, lang, steps_in, answer_in) + solution +
                      f"<critique><wrong><wrong_step>{k}<marks>")
            out = generate(self._llm, self._tok, prefix, max_new=200, device=self.device).text.split("<eos>")[0]
            body, _, hint = out.partition("<hint>")
            feedback = re.sub(r"^\s*\d+\s*/\s*\d+\s*", "", body).strip()
            return (feedback, hint.strip()) if feedback else None
        return explain

    def _resample_if_wrong(self, g, question, lang, steps_in, answer_in, n: int = 3):
        """Self-consistency against the verifier: if the greedy answer is wrong on a parsable question,
        sample up to n more solutions and keep the first whose answer the verifier accepts."""
        from ..scratch_llm.generate import solve
        from ..verifier import compare, ground_truth
        truth = ground_truth(question)
        if truth is None or compare(g.parsed["final_answer"] or "", truth.text, truth.kind).equal:
            return g, 0
        for k in range(1, n + 1):
            g2 = solve(self._llm, self._tok, question, lang, steps_in, answer_in, device=self.device, max_new=500,
                       temperature=0.8, top_k=20, seed=k)
            if compare(g2.parsed["final_answer"] or "", truth.text, truth.kind).equal:
                return g2, k
        return g, n

    def evaluate(self, image=None, text: str | None = None, lang: str = "en",
                 student_steps: Optional[list[str]] = None, student_answer: Optional[str] = None) -> TeacherResult:
        """Text mode: `text` is the question; `student_steps`/`student_answer` (optional) are the student's
        typed working, which the model then marks. Image mode needs ENABLE_VISION=true."""
        t0 = time.time()
        if image is not None and not vision_enabled():
            raise ValueError("image input is disabled (ENABLE_VISION=false); send the question as text")
        self._load()
        meta = Meta(engine="scratch", lang=lang, model=self.llm_path.name if self.llm_path else None,
                    provider="local")
        hw: Optional[Handwriting] = None
        steps_in: Optional[list[str]] = None
        answer_in: Optional[str] = None
        if image is not None:
            img = load_image(image)
            q = check_quality(img)
            if not q.valid:
                from ..engine2.teacher import _retake
                meta.engine = "scratch"
                return _retake(q.as_schema(), lang, meta, t0)
            if self._ocr is None:
                raise RuntimeError("no OCR checkpoint found; run scratch_ocr.train first")
            ocr_lines = self._ocr.read_page(q.gray, q.ink)
            texts = [ln.text for ln in ocr_lines]
            meta.notes.append("OCR: " + " | ".join(texts)[:300])
            ratio = maths_symbol_ratio("".join(texts))
            is_maths = ratio >= load_config()["maths_min_symbol_ratio"] and len("".join(texts)) >= 3
            issues = list(q.issues) + ([] if is_maths else ["not maths"])
            image_check = ImageCheck(valid=is_maths, is_maths_work=is_maths, issues=issues)
            r = rate(q.ink, lang)
            hw = Handwriting(**r.as_schema())
            question, steps_in, answer_in = ocr_to_work(texts)
            if not is_maths or not question:
                return TeacherResult(image_check=image_check, handwriting=hw, extracted=Extracted(question=question),
                                     solution=Solution(), evaluation=Evaluation(
                                         teacher_feedback="I could not find maths work in this photo."), meta=meta)
        else:
            if not text or not text.strip():
                raise ValueError("give a typed question")
            question = text.strip()
            image_check = None  # no photo: nothing to check
            steps_in, answer_in = clean_student_work(student_steps, student_answer)
        from ..scratch_llm.generate import solve
        g = solve(self._llm, self._tok, question, lang, steps_in, answer_in, device=self.device, max_new=500)
        g, tries = self._resample_if_wrong(g, question, lang, steps_in, answer_in)
        if tries:
            meta.notes.append(f"resampled {tries}x to find a solution matching the verifier")
        p = g.parsed
        ev = Evaluation()
        if steps_in is not None:
            ev.student_correct = None if p["verdict"] is None else p["verdict"] == "correct"
            ev.first_wrong_step = p["first_wrong_step"]
            ev.marks = p["marks"] or ""
            ev.teacher_feedback = p["feedback"] or ""
            ev.hint_for_next_time = p["hint"] or ""
        meta.notes.append(f"calc tool calls: {len(g.calc_calls)}")
        res = TeacherResult(image_check=image_check, handwriting=hw,
                            extracted=Extracted(question=question, student_steps=steps_in or [],
                                                student_answer=answer_in or ""),
                            solution=Solution(steps=p["steps"], final_answer=p["final_answer"] or ""),
                            evaluation=ev, meta=meta)
        res = finalize(res, explain=self._explainer(g, question, lang, steps_in, answer_in) if steps_in else None)
        if steps_in is None:
            ev.teacher_feedback = _explain(res.solution.final_answer, lang)
        if steps_in is not None and not ev.teacher_feedback:
            ev.teacher_feedback = _fallback_feedback(res, lang)
        res.meta.latency_s = round(time.time() - t0, 2)
        return res


def clean_student_work(steps: Optional[list[str]], answer: Optional[str]) -> tuple[Optional[list[str]], Optional[str]]:
    """Typed working -> (steps, answer). None/None when the student only asked a question.
    If only steps are given, the answer is taken from the last '=' of the last step."""
    steps = [s.strip() for s in (steps or []) if s and s.strip()]
    answer = (answer or "").strip()
    if not steps and not answer:
        return None, None
    if not answer and steps:
        answer = steps[-1].rsplit("=", 1)[-1].strip()
    if not steps:
        steps = [answer]
    return steps, answer


def _explain(ans: Optional[str], lang: str) -> str:
    if lang == "hi":
        return "आओ इसे चरण-दर-चरण हल करें। उत्तर: " + (ans or "")
    return "Let's solve it step by step. The answer is " + (ans or "") + "."


def _fallback_feedback(res: TeacherResult, lang: str) -> str:
    ev, ans = res.evaluation, res.solution.final_answer
    if ev.student_correct:
        return "बहुत बढ़िया! तुम्हारा उत्तर सही है।" if lang == "hi" else "Very good! Your answer is correct."
    k = ev.first_wrong_step
    if lang == "hi":
        return f"अच्छी कोशिश! चरण {k} को फिर से देखो। सही उत्तर {ans} है।"
    return f"Good try! Look again at step {k}. The correct answer is {ans}."
