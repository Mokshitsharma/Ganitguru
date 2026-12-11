"""Exam-copy evaluation sets and agreement metrics.

Two kinds of set share one format (a folder):
    scheme.json            the marking scheme
    copies/<student>.txt   each copy as text (what a transcriber would produce)
    labels.csv             student_id, qno, marks, first_wrong_step   (the reference marks)

* Synthetic (build_synthetic): exams made from the verified question generators; copies are correct
  solutions or the mistake models' attempts. Reference marks come from the generator, not the marker:
  a correct attempt gets full marks; an attempt that goes wrong at step k keeps the value points before k.
  It is a regression gate for CI, not a claim of real-world accuracy.
* Human (data/exam_eval/<name>/): real copies marked by a teacher. This is the number to report.
"""
from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from ..exam.grade import copy_from_text, grade_copy
from ..exam.models import MarkingScheme, SchemeQuestion, SchemeStep, norm_qno
from ..exam.scheme import load_scheme
from ..verifier import strip_calc

_OPS = re.compile(r"[+\-*/×÷−]")


def _point(step: str) -> SchemeStep | None:
    s = strip_calc(step).strip()
    side = s.rsplit("=", 1)[-1].strip() if "=" in s else s
    if not side or re.search(r"[A-Za-z]{3,}", side):
        return None
    kind = "M" if _OPS.search(side.lstrip("-−")) else "A"
    return SchemeStep(desc=s[:60], expect=side, marks=1, kind=kind)


def build_synthetic(out_dir: Path, n_exams: int = 6, questions_per_exam: int = 5, students: int = 8,
                    seed: int = 7, mistake_rate: float = 0.5) -> dict:
    """Write n_exams synthetic sets under out_dir/<exam_id>/. Returns counts."""
    import ganitguru.data_gen.topics  # noqa: F401 - registers templates
    from ganitguru.data_gen.mistakes import families_with_mistakes, make_attempt
    from ganitguru.verifier import check_steps

    rng = random.Random(seed)
    fams = families_with_mistakes()
    from ganitguru.data_gen.base import TEMPLATES
    pool = [t for t in TEMPLATES.values() if t.family in fams and t.parseable and t.split == "test"]
    counts = {"exams": 0, "copies": 0, "answers": 0}
    for e in range(n_exams):
        exam_id = f"synth-{seed}-{e}"
        qs, sources = [], []
        tries = 0
        while len(qs) < questions_per_exam and tries < 200:
            tries += 1
            t = rng.choice(pool)
            src = t.generate(rng, "en")
            steps = [strip_calc(x) for x in src["steps"]]
            if any(st != "correct" for st in check_steps(src["question"], steps).statuses):
                continue  # only questions whose model solution the checker reads fully
            points = [p for p in (_point(x) for x in src["steps"][:-1]) if p][:3]
            q = SchemeQuestion(qno=str(len(qs) + 1), question=src["question"], max_marks=len(points) + 1,
                               answer=src["final_answer"], steps=points, topic=src["chapter"])
            qs.append(q)
            sources.append((t, src))
        scheme = MarkingScheme(exam_id=exam_id, title=f"Synthetic exam {e}", questions=qs,
                               **{"class": sources[0][1]["class"]})
        d = out_dir / exam_id
        (d / "copies").mkdir(parents=True, exist_ok=True)
        (d / "scheme.json").write_text(scheme.model_dump_json(by_alias=True, indent=2), encoding="utf-8")
        rows = []
        for s in range(students):
            sid = f"S{s + 1:02d}"
            lines = [f"Name: Student {s + 1}  Roll {s + 1}"]
            for q, (t, src) in zip(qs, sources):
                models = fams[t.family]
                att = None
                if rng.random() < mistake_rate:
                    for m in rng.sample(models, len(models)):
                        att = make_attempt(src, m, rng)
                        if att:
                            break
                if att is None:
                    att = make_attempt(src, None, rng)
                steps = [strip_calc(x) for x in att["student_steps"]]
                lines.append(f"Q{q.qno}. " + (steps[0] if steps else ""))
                lines += steps[1:]
                fws = att["first_wrong_step"]
                if fws is None:
                    marks = q.max_marks
                else:  # value points the student reached before the slip; no answer mark
                    reached = 0
                    for p in q.steps:
                        if any(_shows(line, p.expect) for line in steps[: fws - 1]):
                            reached += p.marks
                    marks = reached
                rows.append({"student_id": sid, "qno": q.qno, "marks": marks,
                             "first_wrong_step": fws if fws is not None else ""})
                counts["answers"] += 1
            (d / "copies" / f"{sid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            counts["copies"] += 1
        with (d / "labels.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["student_id", "qno", "marks", "first_wrong_step"])
            w.writeheader()
            w.writerows(rows)
        counts["exams"] += 1
    return counts


def _shows(line: str, expect: str) -> bool:
    """Does the line contain the value point as written? Whole numbers only: '6' is not inside '363'."""
    norm = lambda s: re.sub(r"\s+", "", s.replace("×", "*").replace("−", "-"))  # noqa: E731
    return re.search(r"(?<![\d.])" + re.escape(norm(expect)) + r"(?![\d.])", norm(line)) is not None


@dataclass
class Agreement:
    answers: int
    exact: float
    within_half: float
    within_one: float
    mae: float
    copy_total_mae: float
    review_rate: float
    exact_when_confident: float
    first_wrong_step_acc: float
    by_exam: dict

    def as_dict(self) -> dict:
        return self.__dict__.copy()

    def table(self) -> str:
        rows = [("answers", self.answers), ("exact mark agreement", f"{self.exact:.1%}"),
                ("within 0.5 mark", f"{self.within_half:.1%}"), ("within 1 mark", f"{self.within_one:.1%}"),
                ("mean abs error per answer", f"{self.mae:.3f}"), ("mean abs error per copy total", f"{self.copy_total_mae:.3f}"),
                ("sent to review", f"{self.review_rate:.1%}"), ("exact when not sent to review", f"{self.exact_when_confident:.1%}"),
                ("first wrong step found", f"{self.first_wrong_step_acc:.1%}")]
        w = max(len(r[0]) for r in rows)
        return "\n".join(f"{k.ljust(w)} | {v}" for k, v in rows)


def evaluate_folder(root: Path) -> Agreement:
    """Grade every set under root (a folder with scheme.json, or a folder of such folders)."""
    sets = [root] if (root / "scheme.json").exists() else sorted(p for p in root.iterdir() if (p / "scheme.json").exists())
    n = exact = half = one = review = conf_n = conf_exact = fws_n = fws_ok = 0
    abs_err = 0.0
    tot_err, tot_n = 0.0, 0
    by_exam = {}
    for d in sets:
        scheme = load_scheme(d / "scheme.json")
        labels: dict[tuple[str, str], dict] = {}
        with (d / "labels.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                labels[(r["student_id"], norm_qno(r["qno"]))] = r
        e_n = e_exact = 0
        for cf in sorted((d / "copies").glob("*.txt")):
            sid = cf.stem
            res = grade_copy(scheme, copy_from_text(cf.read_text(encoding="utf-8"), sid, sid, scheme))
            tot_auto = tot_ref = 0.0
            for a in res.awards:
                lab = labels.get((sid, norm_qno(a.qno)))
                if lab is None:
                    continue
                ref = float(lab["marks"])
                err = abs(a.awarded - ref)
                n += 1
                e_n += 1
                abs_err += err
                exact += err < 1e-6
                e_exact += err < 1e-6
                half += err <= 0.5
                one += err <= 1
                review += a.needs_review
                if not a.needs_review:
                    conf_n += 1
                    conf_exact += err < 1e-6
                if lab.get("first_wrong_step"):
                    fws_n += 1
                    fws_ok += a.first_wrong_step == int(lab["first_wrong_step"])
                tot_auto += a.awarded
                tot_ref += ref
            tot_err += abs(tot_auto - tot_ref)
            tot_n += 1
        by_exam[scheme.exam_id] = {"answers": e_n, "exact": round(e_exact / e_n, 4) if e_n else None}
    pct = lambda a, b: a / b if b else 0.0  # noqa: E731
    return Agreement(answers=n, exact=pct(exact, n), within_half=pct(half, n), within_one=pct(one, n),
                     mae=pct(abs_err, n), copy_total_mae=pct(tot_err, tot_n), review_rate=pct(review, n),
                     exact_when_confident=pct(conf_exact, conf_n), first_wrong_step_acc=pct(fws_ok, fws_n),
                     by_exam=by_exam)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Exam-copy marking agreement")
    ap.add_argument("--set", default="data/exam_eval", help="a set folder, or a folder of sets")
    ap.add_argument("--build-synthetic", metavar="DIR", help="write synthetic sets to DIR first, then evaluate DIR")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/exam_eval")
    ap.add_argument("--gate-exact", type=float, default=None, help="exit 1 if exact agreement is below this")
    a = ap.parse_args()
    root = Path(a.set)
    if a.build_synthetic:
        root = Path(a.build_synthetic)
        print(json.dumps(build_synthetic(root, seed=a.seed)))
    ag = evaluate_folder(root)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(ag.as_dict(), indent=2), encoding="utf-8")
    out.with_suffix(".txt").write_text(f"set: {root}\n" + ag.table() + "\n", encoding="utf-8")
    print(ag.table())
    if a.gate_exact is not None and ag.exact < a.gate_exact:
        print(f"GATE FAILED: exact agreement {ag.exact:.1%} < {a.gate_exact:.1%}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
