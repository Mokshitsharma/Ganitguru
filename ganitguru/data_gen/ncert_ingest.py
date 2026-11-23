"""Extract exercise questions and worked examples from NCERT PDFs you downloaded yourself.

    python -m ganitguru.data_gen.ncert_ingest --pdfs data/ncert_pdfs --out data/ncert_eval.jsonl

Nothing is downloaded or scraped. Put the chapter PDFs in data/ncert_pdfs/ and name them so the
class can be inferred, e.g. 'class6_ch05_prime_time.pdf' or NCERT's own codes ('fegp105.pdf'
= Class 6 Ganita Prakash ch 5; 'gegp1xx' = Class 7 Part 1, 'gegp2xx' = Class 7 Part 2,
'hegp1xx' / 'hegp2xx' = Class 8).

Output: one JSONL row per question, kept as a HELD-OUT "real NCERT" evaluation set:
  {source, page, class, part, chapter_no, kind: exercise|example, number, question,
   answer (if a worked example states one), verifier_qtype, verifier_answer}
`verifier_answer` is filled only when verifier.parse understands the question, so eval.py can
score those rows exactly; the rest need manual answers or engine-2's checker.
PDF text extraction is imperfect (fractions, superscripts and figures get mangled), so treat this
set as noisy and review a sample by hand.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

NCERT_CODE = re.compile(r"^(?P<cls>[fgh])egp(?P<part>[12])?(?P<ch>\d{2})", re.IGNORECASE)
CLASS_FROM_LETTER = {"f": 6, "g": 7, "h": 8}

EXERCISE_HDR = re.compile(r"(?:Figure it Out|Exercise\s*\d+(?:\.\d+)?|Try These|Let us Practise)", re.IGNORECASE)
EXAMPLE_HDR = re.compile(r"^\s*Example\s*(\d+)\s*[:.]?\s*(.*)$", re.IGNORECASE)
NUMBERED = re.compile(r"^\s*(\d{1,2})\s*[.)]\s+(.+)$")
LETTERED = re.compile(r"^\s*\(([a-z]|i{1,3}|iv|v|vi{0,3})\)\s+(.+)$")
SOLUTION = re.compile(r"^\s*(?:Solution|Answer)\s*[:.]?\s*(.*)$", re.IGNORECASE)


def infer_meta(path: Path) -> dict:
    stem = path.stem
    m = NCERT_CODE.match(stem)
    if m:
        cls = CLASS_FROM_LETTER[m.group("cls").lower()]
        return {"class": cls, "part": int(m.group("part") or 1), "chapter_no": int(m.group("ch"))}
    c = re.search(r"class[_\- ]?([678])", stem, re.IGNORECASE)
    ch = re.search(r"ch(?:apter)?[_\- ]?(\d{1,2})", stem, re.IGNORECASE)
    if c and ch:
        p = re.search(r"p(?:art)?[_\- ]?([12])(?!\d)", stem, re.IGNORECASE)
        return {"class": int(c.group(1)), "part": int(p.group(1)) if p else 1, "chapter_no": int(ch.group(1))}
    return {"class": None, "part": None, "chapter_no": None}


def clean_line(s: str) -> str:
    s = s.replace("−", "−").replace("×", "×").replace("÷", "÷").replace("ﬁ", "fi")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def extract_pages(pdf: Path) -> list[str]:
    from pypdf import PdfReader  # local import so the rest of the package works without pypdf

    reader = PdfReader(str(pdf))
    return [(p.extract_text() or "") for p in reader.pages]


def parse_pages(pages: list[str]) -> list[dict]:
    """State machine over lines: inside an exercise block, numbered lines start questions;
    'Example n' starts a worked example whose 'Solution' text is kept as the reference answer."""
    rows: list[dict] = []
    mode = None
    cur: dict | None = None

    def flush():
        nonlocal cur
        if cur and len(cur["question"]) >= 8:
            cur["question"] = re.sub(r"\s+", " ", cur["question"]).strip()
            if cur.get("answer"):
                cur["answer"] = re.sub(r"\s+", " ", cur["answer"]).strip()[:400]
            rows.append(cur)
        cur = None

    for page_no, text in enumerate(pages, 1):
        for raw in text.splitlines():
            line = clean_line(raw)
            if not line:
                continue
            if EXERCISE_HDR.search(line):
                flush()
                mode = "exercise"
                continue
            m = EXAMPLE_HDR.match(line)
            if m:
                flush()
                mode = "example"
                cur = {"page": page_no, "kind": "example", "number": m.group(1), "question": m.group(2), "answer": ""}
                continue
            if mode == "example" and cur is not None:
                s = SOLUTION.match(line)
                if s:
                    cur["in_solution"] = True
                    cur["answer"] += s.group(1) + " "
                elif cur.get("in_solution"):
                    cur["answer"] += line + " "
                else:
                    cur["question"] += " " + line
                continue
            if mode == "exercise":
                m = NUMBERED.match(line) or LETTERED.match(line)
                if m:
                    flush()
                    cur = {"page": page_no, "kind": "exercise", "number": m.group(1), "question": m.group(2)}
                elif cur is not None and len(line) < 200:
                    cur["question"] += " " + line
    flush()
    for r in rows:
        r.pop("in_solution", None)
    return rows


ARTIFACT = re.compile(r"\.indd|Reprint|Chapter \d+_|\d{2}-\d{2}-\d{4}", re.IGNORECASE)
MULTI = re.compile(r"(?:^|\s)(?:[a-h]|i{1,3}|iv|v)[.)]\s|following|each of|these numbers|true or false|\?.*\?|•",
                   re.IGNORECASE)
OPEN_ENDED = re.compile(r"(?:why|explain|draw|construct|observe|how many ways|is it possible|can you|guess|"
                        r"what do you notice|find (?:out )?(?:all|some|other)|think|discuss)", re.IGNORECASE)


def scorable(q: str) -> bool:
    """Only single-task, cleanly extracted questions are auto-scored; the rest stay unlabelled
    rather than receive a doubtful label."""
    asks = q.rstrip().endswith("?") or re.match(
        r"\s*(?:find|calculate|evaluate|simplify|write|express|convert|solve|compute|what|which|is|how much|how many)",
        q, re.IGNORECASE)
    return (bool(asks) and len(q) <= 160 and not ARTIFACT.search(q) and not MULTI.search(q) and not OPEN_ENDED.search(q)
            and not re.search(r"\d+ \d+", q))  # '2 6' = a fraction bar lost in PDF text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdfs", type=Path, default=Path("data/ncert_pdfs"))
    ap.add_argument("--out", type=Path, default=Path("data/ncert_eval.jsonl"))
    a = ap.parse_args(argv)

    from ganitguru.verifier import ground_truth, parse_question

    pdfs = sorted(a.pdfs.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {a.pdfs.resolve()}. Download the NCERT chapter PDFs yourself and place them there.")
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = parsed = 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        for pdf in pdfs:
            meta = infer_meta(pdf)
            try:
                pages = extract_pages(pdf)
            except Exception as e:  # noqa: BLE001 - a broken PDF should not stop the batch
                print(f"skip {pdf.name}: {e}")
                continue
            rows = parse_pages(pages)
            for r in rows:
                ok = scorable(r["question"])
                p = parse_question(r["question"]) if ok else None
                gt = ground_truth(r["question"]) if p else None
                r["scorable"] = ok
                r.update(meta, source=pdf.name, verifier_qtype=p.qtype if p else None,
                         verifier_answer=gt.text if gt else None, answer_kind=gt.kind if gt else None)
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
                parsed += gt is not None
            print(f"{pdf.name}: {len(rows)} questions (class {meta['class']}, ch {meta['chapter_no']})")
    print(f"wrote {n} rows to {a.out}; verifier can auto-score {parsed} of them")


if __name__ == "__main__":
    main()
