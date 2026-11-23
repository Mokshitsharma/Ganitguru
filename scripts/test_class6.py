"""Class 6 acceptance test: hand-written questions for every Ganita Prakash Class 6 chapter.

Expected answers are worked out by hand (independent of the verifier), so this checks both the
verifier's question parser and the full engine.

    python scripts/test_class6.py --mode parse          # CPU only: can the verifier parse + solve each question?
    python scripts/test_class6.py --mode http           # full pipeline via a running server (default :8000)
    python scripts/test_class6.py --mode http --engine api --url http://localhost:8000

Answer kinds: "auto" (numeric/fraction/expression with units), "bool" (yes/no), "text", "factorisation",
"set" (list of numbers, any order). "manual" rows have no single checkable answer: printed for a human to read.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ganitguru.verifier.compare import compare  # noqa: E402
from ganitguru.verifier.parse import ground_truth  # noqa: E402

# (chapter, question, expected answer, kind)
QUESTIONS: list[tuple[str, str, str, str]] = [
    # 1 Patterns in Mathematics
    ("1 Patterns", "What is the next number in the sequence 2, 4, 6, 8, ...?", "10", "auto"),
    ("1 Patterns", "Find the next term: 1, 4, 9, 16, 25, ?", "36", "auto"),
    ("1 Patterns", "What is the sum of the first 10 odd numbers?", "100", "auto"),
    ("1 Patterns", "Find the next number: 1, 3, 6, 10, 15, ?", "21", "auto"),
    ("1 Patterns", "What is the 10th term of the sequence 3, 7, 11, 15, ...?", "39", "auto"),
    ("1 Patterns", "Find the next number: 1, 2, 4, 8, 16, ?", "32", "auto"),
    ("1 Patterns", "Find the sum 1 + 2 + 3 + ... + 20.", "210", "auto"),
    # 2 Lines and Angles
    ("2 Angles", "What is the measure of a right angle in degrees?", "90", "auto"),
    ("2 Angles", "How many degrees are there in a straight angle?", "180", "auto"),
    ("2 Angles", "Two angles together make a right angle. One angle is 35°. Find the other angle.", "55", "auto"),
    ("2 Angles", "Two angles together make a straight angle. One angle is 110°. Find the other angle.", "70", "auto"),
    ("2 Angles", "What is the angle between the hands of a clock at 3 o'clock?", "90", "auto"),
    ("2 Angles", "Through how many degrees does the minute hand of a clock turn in 20 minutes?", "120", "auto"),
    ("2 Angles", "Is an angle of 120° acute, right or obtuse?", "obtuse", "text"),
    # 3 Number Play
    ("3 Number Play", "Write the largest 5-digit number using the digits 3, 8, 1, 5, 9 once each.", "98531", "auto"),
    ("3 Number Play", "What is the smallest 4-digit number?", "1000", "auto"),
    ("3 Number Play", "What is the sum of the digits of 4567?", "22", "auto"),
    ("3 Number Play", "What is the place value of 7 in 47325?", "7000", "auto"),
    ("3 Number Play", "Round 4682 to the nearest hundred.", "4700", "auto"),
    ("3 Number Play", "How many 3-digit numbers are there?", "900", "auto"),
    ("3 Number Play", "Which is greater: 45678 or 45768?", "45768", "auto"),
    # 4 Data Handling and Presentation
    ("4 Data", "The marks of 5 students are 6, 8, 5, 9 and 7. What is the total of their marks?", "35", "auto"),
    ("4 Data", "A tally shows 4 groups of five marks and 3 more marks. What number does it show?", "23", "auto"),
    ("4 Data", "In a pictograph one symbol stands for 10 books. How many books do 7 symbols show?", "70", "auto"),
    ("4 Data", "In a bar graph the scale is 1 unit = 5 students. A bar is 6 units tall. How many students does it show?", "30", "auto"),
    ("4 Data", "What is the difference between the highest and the lowest of 12, 8, 15 and 5?", "10", "auto"),
    # 5 Prime Time
    ("5 Prime Time", "Is 91 a prime number?", "no", "bool"),
    ("5 Prime Time", "Find the HCF of 24 and 36.", "12", "auto"),
    ("5 Prime Time", "Find the LCM of 12 and 18.", "36", "auto"),
    ("5 Prime Time", "Write the prime factorisation of 84.", "2 × 2 × 3 × 7", "factorisation"),
    ("5 Prime Time", "Is 2346 divisible by 3?", "yes", "bool"),
    ("5 Prime Time", "Is 1236 divisible by 4?", "yes", "bool"),
    ("5 Prime Time", "List the prime numbers between 20 and 40.", "23, 29, 31, 37", "set"),
    ("5 Prime Time", "Two bells ring every 6 minutes and every 8 minutes. They ring together now. "
                     "After how many minutes will they next ring together?", "24", "auto"),
    # 6 Perimeter and Area
    ("6 Perimeter/Area", "Find the perimeter of a rectangle 12 cm long and 8 cm wide.", "40 cm", "auto"),
    ("6 Perimeter/Area", "Find the area of a square of side 9 m.", "81 sq m", "auto"),
    ("6 Perimeter/Area", "The perimeter of a square is 48 cm. Find its side.", "12 cm", "auto"),
    ("6 Perimeter/Area", "Find the perimeter of an equilateral triangle of side 7 cm.", "21 cm", "auto"),
    ("6 Perimeter/Area", "What would be the cost of fencing a rectangular park whose length is 150 m and breadth "
                         "is 120 m, if the fence costs ₹40 per metre?", "₹21600", "auto"),
    ("6 Perimeter/Area", "A rectangle has area 96 sq cm and length 12 cm. Find its breadth.", "8 cm", "auto"),
    ("6 Perimeter/Area", "How many square tiles of side 2 m are needed to cover a floor 10 m long and 8 m wide?", "20", "auto"),
    # 7 Fractions
    ("7 Fractions", "Evaluate: 3/4 + 5/6", "19/12", "auto"),
    ("7 Fractions", "Reduce 18/24 to its lowest terms.", "3/4", "auto"),
    ("7 Fractions", "Evaluate: 7/8 - 1/4", "5/8", "auto"),
    ("7 Fractions", "Which is greater, 3/5 or 4/7?", "3/5", "auto"),
    ("7 Fractions", "Convert 17/5 into a mixed fraction.", "3 2/5", "auto"),
    ("7 Fractions", "Find 2/3 of 27.", "18", "auto"),
    ("7 Fractions", "Evaluate: 2 1/2 + 1 3/4", "17/4", "auto"),
    # 8 Playing with Constructions
    ("8 Constructions", "How many right angles does a rectangle have?", "4", "auto"),
    ("8 Constructions", "What is the measure of each angle of a rectangle?", "90", "auto"),
    ("8 Constructions", "One diagonal of a rectangle is 10 cm. How long is the other diagonal?", "10 cm", "auto"),
    ("8 Constructions", "A circle has radius 4 cm. What is its diameter?", "8 cm", "auto"),
    ("8 Constructions", "Explain how to draw a square of side 5 cm with a ruler and compass.", "", "manual"),
    # 9 Symmetry
    ("9 Symmetry", "How many lines of symmetry does a square have?", "4", "auto"),
    ("9 Symmetry", "How many lines of symmetry does an equilateral triangle have?", "3", "auto"),
    ("9 Symmetry", "How many lines of symmetry does a rectangle have?", "2", "auto"),
    ("9 Symmetry", "How many lines of symmetry does a circle have?", "infinitely many", "text"),
    ("9 Symmetry", "What is the order of rotational symmetry of a square?", "4", "auto"),
    ("9 Symmetry", "What is the smallest angle of rotational symmetry of a regular hexagon?", "60", "auto"),
    # 10 The Other Side of Zero
    ("10 Integers", "Evaluate: -7 + 12", "5", "auto"),
    ("10 Integers", "Evaluate: -5 - 8", "-13", "auto"),
    ("10 Integers", "Evaluate: 6 - (-4)", "10", "auto"),
    ("10 Integers", "A lift is at floor -2 and goes up 5 floors. Which floor is it on now?", "3", "auto"),
    ("10 Integers", "The temperature is 3°C and it falls by 9°C. What is the new temperature?", "-6", "auto"),
    ("10 Integers", "Which is smaller: -8 or -3?", "-8", "auto"),
    ("10 Integers", "Evaluate: -15 + (-10) + 20", "-5", "auto"),
]

# Student working to mark: (question, steps, answer, expected student_correct, expected first_wrong_step 1-based or None)
MARKING: list[tuple[str, list[str], str, bool, int | None]] = [
    ("Evaluate: 3/4 + 5/6", ["3/4 + 5/6 = 9/12 + 10/12", "= 19/24"], "19/24", False, 2),
    ("Evaluate: 3/4 + 5/6", ["3/4 + 5/6 = 9/12 + 10/12", "= 19/12"], "19/12", True, None),
    ("Evaluate: -5 - 8", ["-5 - 8 = -5 + (-8)", "= 3"], "3", False, 2),
    ("Evaluate: -7 + 12", ["-7 + 12 = 12 - 7", "= 4"], "4", False, 2),
    ("Find the perimeter of a rectangle 12 cm long and 8 cm wide.", ["P = 12 + 8", "= 20 cm"], "20 cm", False, 1),
    ("Find the HCF of 24 and 36.", ["24 = 2 × 2 × 2 × 3", "36 = 2 × 2 × 3 × 3", "HCF = 2 × 2 × 3 = 12"], "12", True, None),
    ("Evaluate: 7/8 - 1/4", ["7/8 - 1/4 = 7/8 - 2/8", "= 5/8"], "5/8", True, None),
    ("Find 2/3 of 27.", ["27 ÷ 3 = 9", "9 × 2 = 18"], "18", True, None),
]


def _nums(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s or "")]


def check(got: str, want: str, kind: str) -> bool:
    if kind == "manual":
        return True
    got = got or ""
    if kind == "text":
        g = got.lower()
        if want == "infinitely many":
            return "infinit" in g or "∞" in g or "unlimited" in g
        return want.lower() in g
    if kind == "set":
        return sorted(_nums(got)) == sorted(_nums(want))
    try:
        if compare(got, want, kind).equal:
            return True
    except Exception:  # noqa: BLE001
        pass
    if kind == "auto":  # fall back: single number answers like "x = 55°" vs "55"
        g, w = _nums(got), _nums(want)
        return len(w) == 1 and len(g) >= 1 and abs(g[-1] - w[0]) < 1e-9
    return False


def run_parse() -> dict:
    rows = []
    for ch, q, want, kind in QUESTIONS:
        gt = ground_truth(q)
        rows.append({"chapter": ch, "q": q, "want": want, "parsed": gt is not None,
                     "verifier": gt.text if gt else None, "ok": bool(gt) and check(gt.text, want, kind)})
    return {"rows": rows}


def run_http(url: str, engine: str, lang: str) -> dict:
    import requests  # noqa: PLC0415

    rows, marks = [], []
    for ch, q, want, kind in QUESTIONS:
        t = time.time()
        r = requests.post(f"{url}/evaluate", data={"question": q, "engine": engine, "lang": lang}, timeout=300)
        dt = round(time.time() - t, 1)
        if r.status_code != 200:
            rows.append({"chapter": ch, "q": q, "want": want, "ok": False, "error": f"HTTP {r.status_code}: {r.text[:200]}"})
            continue
        j = r.json()
        got, m = j["solution"]["final_answer"], j["meta"]
        rows.append({"chapter": ch, "q": q, "want": want, "got": got, "kind": kind, "ok": check(got, want, kind),
                     "verified_by": m.get("answer_verified_by"), "model_answer": m.get("model_answer"),
                     "model_confident": m.get("model_confident"), "steps": j["solution"]["steps"], "s": dt})
    for q, steps, ans, want_ok, want_step in MARKING:
        r = requests.post(f"{url}/evaluate", data={"question": q, "student_steps": "\n".join(steps),
                                                   "student_answer": ans, "engine": engine, "lang": lang}, timeout=300)
        if r.status_code != 200:
            marks.append({"q": q, "ok": False, "error": f"HTTP {r.status_code}: {r.text[:200]}"})
            continue
        ev = r.json()["evaluation"]
        ok = ev["student_correct"] == want_ok and (want_ok or ev["first_wrong_step"] == want_step)
        marks.append({"q": q, "steps": steps, "want": [want_ok, want_step],
                      "got": [ev["student_correct"], ev["first_wrong_step"]], "ok": ok,
                      "feedback": ev["teacher_feedback"]})
    return {"rows": rows, "marking": marks}


def report(res: dict) -> str:
    out, by = [], {}
    for r in res["rows"]:
        by.setdefault(r["chapter"], []).append(r)
    out.append(f"{'chapter':<18} pass")
    for ch, rs in by.items():
        out.append(f"{ch:<18} {sum(r['ok'] for r in rs)}/{len(rs)}")
    n = len(res["rows"])
    out.append(f"{'ALL':<18} {sum(r['ok'] for r in res['rows'])}/{n}")
    if "marking" in res:
        mk = res["marking"]
        out.append(f"{'marking':<18} {sum(m['ok'] for m in mk)}/{len(mk)}")
    out.append("\nFAILURES")
    for r in res["rows"]:
        if not r["ok"]:
            out.append(f"- [{r['chapter']}] {r['q']}\n    want {r['want']!r}  got "
                       f"{r.get('got', r.get('verifier'))!r}  {r.get('error', '')}")
    for m in res.get("marking", []):
        if not m["ok"]:
            out.append(f"- [marking] {m['q']} {m.get('steps')}\n    want {m.get('want')}  got {m.get('got')} {m.get('error', '')}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["parse", "http"], default="parse")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--engine", default="scratch")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res = run_parse() if a.mode == "parse" else run_http(a.url, a.engine, a.lang)
    txt = report(res)
    print(txt)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        a.out.with_suffix(".txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
