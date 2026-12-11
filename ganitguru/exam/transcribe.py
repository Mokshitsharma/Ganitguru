"""Scanned answer copy -> page images -> text, one page at a time.

Two transcribers share one interface (`transcribe(pages) -> list[PageText]`):
  LLMTranscriber      vision LLM through engine 2's provider pool (Groq, then Gemini, OpenRouter).
                      Needs ENABLE_VISION=true so a vision model is picked at startup.
  ScratchTranscriber  engine 1's from-scratch OCR (CRNN). Needs torch and checkpoints/ocr/best.pt, which
                      are trained on the GPU PC (see brain/GPU_PC_HANDOFF.md).
Pages are quality-checked first (blur, light, page found); a bad page is reported, not guessed at.
PDFs are rendered with pypdfium2 (no GPU, no system packages).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Protocol

from ..engine2.teacher import encode_image, extract_json
from ..vision.quality import check_quality, load_image

TRANSCRIBE_PROMPT = """You are reading one page of a school student's handwritten maths answer copy.
Copy exactly what is written; do not solve or correct anything.
Rules:
- One output line per written line, top to bottom. Keep question numbers exactly as written (Q1, 2., 3(b) ...).
- Write maths in plain text: 3/4, 2x + 3 = 11, 12 x 5, sqrt(49), 5^2, Rs 120, 60 sq cm.
- If a symbol or word cannot be read, write [?] in its place. Never guess.
- Ignore crossed-out work, margins and printed headers, but keep the student's name and roll number if written.
Reply with JSON only: {"lines": ["...", "..."], "student_name": "", "roll_no": "", "legible": true}"""


@dataclass
class PageText:
    page: int
    text: str
    ok: bool = True
    issues: list[str] = field(default_factory=list)
    student_name: str = ""
    roll_no: str = ""
    engine: str = ""


class Transcriber(Protocol):
    def transcribe(self, pages: list[bytes]) -> list[PageText]: ...


def pdf_to_images(data: bytes, dpi: int = 200, max_pages: int = 40) -> list[bytes]:
    """Each PDF page as PNG bytes."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(io.BytesIO(data))
    out = []
    for i in range(min(len(pdf), max_pages)):
        img = pdf[i].render(scale=dpi / 72).to_pil()
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        out.append(buf.getvalue())
    return out


def split_upload(filename: str, data: bytes) -> list[bytes]:
    """A PDF becomes its pages; an image stays one page."""
    if filename.lower().endswith(".pdf") or data[:4] == b"%PDF":
        return pdf_to_images(data)
    return [data]


class LLMTranscriber:
    def __init__(self, pool=None):
        if pool is None:
            from ..engine2.providers import ProviderPool
            pool = ProviderPool()
        self.pool = pool

    def transcribe(self, pages: list[bytes]) -> list[PageText]:
        out = []
        for i, data in enumerate(pages, 1):
            q = check_quality(data)
            if not q.valid:
                out.append(PageText(i, "", ok=False, issues=q.issues, engine="llm"))
                continue
            provs = self.pool.available(vision=True)
            if not provs:
                out.append(PageText(i, "", ok=False, engine="llm",
                                    issues=["no vision model available: set ENABLE_VISION=true and an API key"]))
                continue
            p0 = provs[0]
            url = encode_image(load_image(data), p0.max_image_side, p0.max_image_bytes)
            msgs = [{"role": "user", "content": [{"type": "text", "text": TRANSCRIBE_PROMPT},
                                                 {"type": "image_url", "image_url": {"url": url}}]}]
            text, prov, model = self.pool.chat(msgs, vision=True, json_mode=True, temperature=0, max_tokens=3000)
            try:
                d = extract_json(text)
                lines = [str(x) for x in d.get("lines", [])]
                pt = PageText(i, "\n".join(lines), ok=bool(d.get("legible", True)) or bool(lines),
                              student_name=str(d.get("student_name") or ""), roll_no=str(d.get("roll_no") or ""),
                              engine=f"llm:{prov.name}/{model}")
            except (ValueError, TypeError):
                pt = PageText(i, text.strip(), ok=True, issues=["reply was not JSON; used as plain text"],
                              engine=f"llm:{prov.name}/{model}")
            pt.issues += [x for x in q.issues if x not in pt.issues]
            out.append(pt)
        return out


class ScratchTranscriber:
    """Engine 1 OCR. Lines below min_conf get a '[?]' marker so the copy goes to review."""

    def __init__(self, ckpt=None, min_conf: float = 0.6):
        from ..scratch_ocr.infer import DEFAULT_CKPT, OCRModel  # needs torch
        self.model = OCRModel(ckpt or DEFAULT_CKPT)
        self.min_conf = min_conf

    def transcribe(self, pages: list[bytes]) -> list[PageText]:
        out = []
        for i, data in enumerate(pages, 1):
            q = check_quality(data)
            if not q.valid:
                out.append(PageText(i, "", ok=False, issues=q.issues, engine="scratch"))
                continue
            lines = [(ln.text if ln.confidence >= self.min_conf else ln.text + " [?]")
                     for ln in self.model.read_page(q.gray, q.ink)]
            out.append(PageText(i, "\n".join(lines), issues=q.issues, engine="scratch"))
        return out
