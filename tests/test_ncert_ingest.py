"""ncert_ingest parsing logic (PDF text extraction itself needs real PDFs, so it is not tested here)."""
from pathlib import Path

from ganitguru.data_gen.ncert_ingest import infer_meta, parse_pages

PAGE = """Prime Time
Example 3: Find the HCF of 12 and 18.
Solution: 12 = 2 × 2 × 3 and 18 = 2 × 3 × 3, so HCF = 6.
Figure it Out
1. Find the LCM of 4 and 6.
2. Is 91 a prime number? Give
reasons for your answer.
(a) Find the HCF of 20 and 30.
"""


def test_parse_pages():
    rows = parse_pages([PAGE])
    kinds = [r["kind"] for r in rows]
    assert kinds == ["example", "exercise", "exercise", "exercise"]
    assert rows[0]["answer"].endswith("HCF = 6.")
    assert rows[2]["question"] == "Is 91 a prime number? Give reasons for your answer."


def test_infer_meta():
    assert infer_meta(Path("fegp105.pdf")) == {"class": 6, "part": 1, "chapter_no": 5}
    assert infer_meta(Path("gegp203.pdf")) == {"class": 7, "part": 2, "chapter_no": 3}
    assert infer_meta(Path("class8_part2_ch02.pdf")) == {"class": 8, "part": 2, "chapter_no": 2}
