"""End-to-end photo-pipeline eval for engine 1 on synthetic notebook pages.

Pages are rendered with handwriting from EMNIST *test* writers (never seen by the OCR), containing a
question line and the student's working, either right or with a typical slip. Measures:
  * ocr_line_exact : share of written lines OCR read exactly
  * question_ok    : the extracted question is verifier-solvable and has the right answer
  * verdict_ok     : the final right/wrong verdict shown to the student is correct
  * wrong_step_ok  : first wrong step matches (wrong pages only)
This is synthetic: real notebook photos (lighting, paper, layout) will be harder.

    python scripts/eval_pages.py --n 200 [--device cuda]
"""
import argparse
import json
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ganitguru.engine1.teacher import ScratchTeacher  # noqa: E402
from ganitguru.scratch_ocr.glyphs import GlyphBank  # noqa: E402
from ganitguru.scratch_ocr.render import render_page  # noqa: E402
from ganitguru.verifier import compare, ground_truth  # noqa: E402


def F(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def make_case(rng: random.Random) -> dict:
    kind = rng.choice(["frac", "eq", "int", "add"])
    wrong = rng.random() < 0.5
    if kind == "frac":
        b, d = rng.choice([(2, 3), (3, 4), (4, 6), (2, 5), (3, 5), (4, 5), (5, 6), (3, 8)])
        a, c = rng.randint(1, b - 1), rng.randint(1, d - 1)
        L = b * d // __import__("math").gcd(b, d)
        if wrong:  # adds denominators
            lines, fws = [f"{a}/{b}+{c}/{d}", f"={a + c}/{b + d}"], 1
        else:
            r = Fraction(a, b) + Fraction(c, d)
            lines, fws = [f"{a}/{b}+{c}/{d}", f"={a * (L // b)}/{L}+{c * (L // d)}/{L}", f"={F(r)}"], None
    elif kind == "eq":
        x, a, b = rng.randint(1, 15), rng.randint(2, 9), rng.randint(1, 30)
        c = a * x + b
        if wrong:  # moves b without changing its sign
            lines, fws = [f"{a}x+{b}={c}", f"{a}x={c + b}", f"x={F(Fraction(c + b, a))}"], 1
        else:
            lines, fws = [f"{a}x+{b}={c}", f"{a}x={c - b}", f"x={x}"], None
    elif kind == "int":
        p, q = rng.randint(2, 40), rng.randint(2, 40)
        if wrong:
            lines, fws = [f"{p}-(-{q})", f"={p}-{q}", f"={p - q}"], 1
        else:
            lines, fws = [f"{p}-(-{q})", f"={p}+{q}", f"={p + q}"], None
    else:
        p, q = rng.randint(100, 999), rng.randint(100, 999)
        ans = p + q if not wrong else p + q - 10  # dropped a carry
        if wrong and (p % 10 + q % 10) < 10:
            ans = p + q - 100
        lines, fws = [f"{p}+{q}={ans}"], (1 if wrong else None)
    return {"kind": kind, "lines": lines, "wrong": wrong, "fws": fws}


def main():
    from ganitguru.config import vision_enabled
    if not vision_enabled():
        print("eval_pages: skipped (ENABLE_VISION=false, text-only scope)")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--save-examples", type=int, default=3)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    bank = GlyphBank(split="test")
    t = ScratchTeacher(llm_ckpt=a.ckpt, device=a.device)
    tot = {"pages": 0, "lines": 0, "ocr_line_exact": 0, "question_ok": 0, "verdict_ok": 0, "wrong_pages": 0,
           "wrong_step_ok": 0, "rejected_photo": 0}
    per_kind: dict = {}
    t0 = time.time()
    out_dir = Path("results/pages")
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        c = make_case(rng)
        img = render_page(bank, rng, c["lines"])
        r = t.evaluate(image=img)
        tot["pages"] += 1
        k = per_kind.setdefault(c["kind"], {"n": 0, "verdict_ok": 0})
        k["n"] += 1
        if not r.image_check.valid:
            tot["rejected_photo"] += 1
            continue
        ocr = next((n[5:].split(" | ") for n in r.meta.notes if n.startswith("OCR: ")), [])
        tot["lines"] += len(c["lines"])
        tot["ocr_line_exact"] += sum(1 for want, got in zip(c["lines"], ocr) if want == got)
        gt = ground_truth(c["lines"][0] if c["kind"] != "eq" else f"Solve: {c['lines'][0]}")
        q_gt = ground_truth(r.extracted.question) if r.extracted.question else None
        tot["question_ok"] += bool(gt and q_gt and compare(q_gt.text, gt.text, gt.kind).equal)
        verdict_ok = r.evaluation.student_correct is (not c["wrong"])
        tot["verdict_ok"] += verdict_ok
        k["verdict_ok"] += verdict_ok
        if c["wrong"]:
            tot["wrong_pages"] += 1
            tot["wrong_step_ok"] += r.evaluation.first_wrong_step == c["fws"]
        if i < a.save_examples:
            import cv2
            cv2.imwrite(str(out_dir / f"page_{i}.png"), img)
            (out_dir / f"page_{i}.json").write_text(json.dumps({"written": c, "result": r.to_json()}, indent=1,
                                                                ensure_ascii=False), encoding="utf-8")
    n = tot["pages"]
    res = {"checkpoint": str(t.llm_path), "n_pages": n, "minutes": round((time.time() - t0) / 60, 1),
           "photo_rejected": tot["rejected_photo"],
           "ocr_line_exact": round(tot["ocr_line_exact"] / max(1, tot["lines"]), 3),
           "question_ok": round(tot["question_ok"] / n, 3), "verdict_ok": round(tot["verdict_ok"] / n, 3),
           "wrong_step_ok": round(tot["wrong_step_ok"] / max(1, tot["wrong_pages"]), 3),
           "verdict_ok_per_kind": {k: round(v["verdict_ok"] / v["n"], 3) for k, v in per_kind.items()}}
    print(json.dumps(res, indent=1))
    Path("results/eval_pages.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
