"""GanitGuru Lens: measurable learning indicators from scanned student maths notebooks.

Pipeline (python -m ganitguru.lens --help):
  1 pages      PDF -> 200 dpi PNG, two-page spreads split into left/right notebook pages
  2 extract    vision LLM -> strict JSON per notebook page (Pydantic), cached on disk by image hash
  3 verify     deterministic re-computation (Fraction/SymPy), definition rubric, error types
  4 review     review/items_to_check.csv + accept/fix CLI; corrections feed back into 3-5
  5 indicators per-student indicators, each with formula and item/page evidence
  6 scores     weighted 0-100 composite + weight sensitivity
  7 validate   model vs teacher marks (agreement, Cohen's kappa), extraction re-run agreement
  8 export     xlsx, charts, report draft
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "lens.yaml"
DATA = ROOT / "data" / "gradepulse"
REVIEW = ROOT / "review"
OUTPUTS = ROOT / "outputs"


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
