"""NCERT Ganita Prakash syllabus (Classes 6-8) as data.

Each chapter maps to topic tags. The data generators register templates against a chapter
key, and the verifier/evaluation report accuracy per chapter.

Source status (checked 2026-11-22 via web search, NOT against the official PDFs):
  * Class 6: from the user's spec (10 chapters).
  * Class 7 Part 1 (8) + Part 2 (7): titles agree across Extramarks, Teachoo and The Study Path.
    Part 2 numbering 1-7 matches the NCERT CIET audio-book index.
  * Class 8 Part 1 (7): from the user's spec.
  * Class 8 Part 2: ch 1-3 per user spec + Teachoo; ch 5-7 from a single source (Extramarks);
    ch 4 UNCONFIRMED. These carry confirmed=False.
TODO: verify all titles against the table of contents in data/ncert_pdfs/ once downloaded.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chapter:
    cls: int
    part: int  # 1 or 2 (Class 6 has a single book -> 1)
    number: int
    title: str
    tags: tuple[str, ...]
    confirmed: bool = True
    note: str = ""

    @property
    def key(self) -> str:
        return f"c{self.cls}p{self.part}ch{self.number:02d}"


BOOK = "Ganita Prakash"

_RAW: list[tuple] = [
    # ---------------- Class 6 (single book)
    (6, 1, 1, "Patterns in Mathematics", ("sequences",)),
    (6, 1, 2, "Lines and Angles", ("angles",)),
    (6, 1, 3, "Number Play", ("number_play", "place_value")),
    (6, 1, 4, "Data Handling and Presentation", ("data_handling",)),
    (6, 1, 5, "Prime Time", ("primes", "divisibility", "hcf", "lcm")),
    (6, 1, 6, "Perimeter and Area", ("perimeter", "area")),
    (6, 1, 7, "Fractions", ("fractions",)),
    (6, 1, 8, "Playing with Constructions", ("constructions",)),
    (6, 1, 9, "Symmetry", ("symmetry",)),
    (6, 1, 10, "The Other Side of Zero", ("integers",)),
    # ---------------- Class 7 Part 1
    (7, 1, 1, "Large Numbers Around Us", ("large_numbers", "place_value")),
    (7, 1, 2, "Arithmetic Expressions", ("arithmetic_expressions",)),
    (7, 1, 3, "A Peek Beyond the Point", ("decimals",)),
    (7, 1, 4, "Expressions using Letter-Numbers", ("algebraic_expressions",)),
    (7, 1, 5, "Parallel and Intersecting Lines", ("parallel_lines", "angles")),
    (7, 1, 6, "Number Play", ("number_play", "divisibility")),
    (7, 1, 7, "A Tale of Three Intersecting Lines", ("triangles",)),
    (7, 1, 8, "Working with Fractions", ("fractions",)),
    # ---------------- Class 7 Part 2
    (7, 2, 1, "Geometric Twins", ("congruence",)),
    (7, 2, 2, "Operations with Integers", ("integers",)),
    (7, 2, 3, "Finding Common Ground", ("hcf", "lcm"), True, "tags inferred from title; check PDF"),
    (7, 2, 4, "Another Peek Beyond the Point", ("decimals",)),
    (7, 2, 5, "Connecting the Dots", ("data_handling",), True, "tags inferred from title; check PDF"),
    (7, 2, 6, "Constructions and Tilings", ("constructions",)),
    (7, 2, 7, "Finding the Unknown", ("linear_equations",)),
    # ---------------- Class 8 Part 1
    (8, 1, 1, "A Square and a Cube", ("squares", "cubes", "roots")),
    (8, 1, 2, "Power Play", ("exponents",)),
    (8, 1, 3, "A Story of Numbers", ("place_value",)),
    (8, 1, 4, "Quadrilaterals", ("quadrilaterals", "angles")),
    (8, 1, 5, "Number Play", ("number_play", "divisibility")),
    (8, 1, 6, "We Distribute Yet Things Multiply", ("distributive", "algebraic_expressions")),
    (8, 1, 7, "Proportional Reasoning-1", ("ratio_proportion", "unitary_method")),
    # ---------------- Class 8 Part 2
    (8, 2, 1, "Fractions in Disguise", ("percentages", "profit_loss", "simple_interest")),
    (8, 2, 2, "The Baudhayana-Pythagoras Theorem", ("pythagoras",)),
    (8, 2, 3, "Proportional Reasoning-2", ("ratio_proportion", "unitary_method")),
    (8, 2, 4, "TODO: unconfirmed title (3D geometry per one source)", ("geometry_3d",), False,
     "TODO: confirm from NCERT PDF"),
    (8, 2, 5, "Tales by Dots and Lines", ("data_handling",), False, "single source"),
    (8, 2, 6, "Algebra Play", ("algebraic_expressions", "linear_equations"), False, "single source"),
    (8, 2, 7, "Area", ("area",), False, "single source"),
]

CHAPTERS: list[Chapter] = [Chapter(*row) for row in _RAW]
BY_KEY: dict[str, Chapter] = {c.key: c for c in CHAPTERS}

# Tags with no auto-generated question types (drawing / proof based). Listed so coverage
# reports show them as intentionally skipped rather than missing.
NON_GENERATIVE_TAGS = {"constructions", "symmetry", "congruence", "geometry_3d"}


def chapter(cls: int, part: int, number: int) -> Chapter:
    return BY_KEY[f"c{cls}p{part}ch{number:02d}"]


def chapters_for_tag(tag: str) -> list[Chapter]:
    return [c for c in CHAPTERS if tag in c.tags]


def all_tags() -> set[str]:
    return {t for c in CHAPTERS for t in c.tags}


def as_dict() -> dict:
    """JSON-friendly form for GET /syllabus."""
    out: dict = {"book": BOOK, "classes": {}}
    for c in CHAPTERS:
        out["classes"].setdefault(str(c.cls), []).append({
            "key": c.key, "part": c.part, "number": c.number, "title": c.title,
            "tags": list(c.tags), "confirmed": c.confirmed, "note": c.note,
        })
    return out
