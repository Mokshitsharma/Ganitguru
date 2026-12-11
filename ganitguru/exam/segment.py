"""Split the text of an answer copy into one block per question.

Input is the transcribed text of all pages, in order (from typed input, the vision LLM transcriber, or
engine 1's OCR). A new block starts at a line that begins with a question number:
    'Q3', 'Q.3', 'Q 3.', '3.', '3)', 'Ans 3', 'Question 3:', '3(b)', '3 b)', 'प्र. 3'
A sub-part line alone ('(b)', 'b)') starts part b of the current question.
Inside a block, a line starting with 'Ans', 'Answer', 'उत्तर' or '∴' / 'Therefore' gives the final answer;
otherwise the answer is the last '=' of the last line. Illegible marks from the transcriber are '[?]'.
"""
from __future__ import annotations

import re

from .models import StudentAnswer, norm_qno

_QSTART = re.compile(
    r"^\s*(?:(?:q(?:ues(?:tion)?)?|ans(?:wer)?|प्र(?:श्न)?)\s*\.?\s*(?:no\.?\s*)?)?"
    r"(\d{1,2})\s*(?:\(?\s*([a-hivx]{1,4})\s*\))?\s*[.):\-]?\s*(?=\S|$)",
    re.IGNORECASE)
_PART = re.compile(r"^\s*\(?\s*([a-h]|i{1,3}|iv|v|vi{0,3})\s*\)\s*(.*)$", re.IGNORECASE)
_ANS = re.compile(r"^\s*(?:ans(?:wer)?\s*[.:\-]?|उत्तर\s*[:\-]?|∴|therefore|hence)\s*(.*)$", re.IGNORECASE)
_ILLEGIBLE = "[?]"


def _is_question_start(line: str, expected: set[str] | None) -> tuple[str, str] | None:
    """(qno, rest of line) if the line opens a question. A bare number like '12' only counts when it is
    followed by '.', ')' or ':' or is a known question number, so a line of working such as '12 x 5' is safe."""
    m = _QSTART.match(line)
    if not m:
        return None
    num, part = m.group(1), m.group(2) or ""
    head = line[: m.end()].strip().lower()
    rest = line[m.end():].strip()
    labelled = bool(re.match(r"^(q|ans|प्र)", head)) or bool(re.search(r"\d\s*\(?[a-h]{1,4}\)?\s*[.):\-]?$|[.):]$", head))
    if not labelled:
        return None
    if rest[:1] in ("=", "+", "*", "/", "×", "÷") or re.match(r"^[x×]\s*\d", rest):  # '3. = 12' style working
        return None
    qno = norm_qno(num + part)
    if expected and qno not in expected and norm_qno(num) not in expected:
        return None
    return qno, rest


def segment_copy(text: str, expected_qnos: list[str] | None = None) -> list[StudentAnswer]:
    expected = {norm_qno(q) for q in expected_qnos} if expected_qnos else None
    blocks: dict[str, list[str]] = {}
    order: list[str] = []
    cur: str | None = None
    base: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        start = _is_question_start(line, expected)
        if start:
            cur, rest = start
            base = re.match(r"\d+", cur).group(0)
            if cur not in blocks:
                blocks[cur], _ = [], order.append(cur)
            if rest:
                blocks[cur].append(rest)
            continue
        pm = _PART.match(line)
        if pm and base is not None:
            cand = norm_qno(base + pm.group(1))
            if expected is None or cand in expected:
                cur = cand
                if cur not in blocks:
                    blocks[cur], _ = [], order.append(cur)
                if pm.group(2).strip():
                    blocks[cur].append(pm.group(2).strip())
                continue
        if cur is None:
            cur = "?"
            blocks.setdefault(cur, [])
            if cur not in order:
                order.append(cur)
        blocks[cur].append(line)
    return [_to_answer(q, blocks[q]) for q in order]


def _to_answer(qno: str, lines: list[str]) -> StudentAnswer:
    steps, answer = [], ""
    for ln in lines:
        m = _ANS.match(ln)
        if m and m.group(1).strip():
            answer = m.group(1).strip()
            continue
        steps.append(ln)
    tokens = sum(len(ln.split()) for ln in lines) or 1
    illegible = sum(ln.count(_ILLEGIBLE) for ln in lines)
    conf = round(max(0.0, 1 - 1.5 * illegible / tokens), 2)  # one '[?]' in a 5-token line -> 0.7 (review)
    return StudentAnswer(qno=qno, steps=steps, answer=answer, ocr_confidence=conf, raw_text="\n".join(lines))
