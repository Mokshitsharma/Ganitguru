"""Synthetic exam-copy sets: build, grade, and agreement metrics."""
import csv

from ganitguru.eval.exam_set import _shows, build_synthetic, evaluate_folder


def test_shows_whole_numbers_only():
    assert _shows("Sum = 363", "363") and not _shows("Sum = 363", "6") and _shows("= 12 × 7", "12 × 7")


def test_build_and_evaluate(tmp_path):
    counts = build_synthetic(tmp_path, n_exams=2, questions_per_exam=3, students=4, seed=3)
    assert counts == {"exams": 2, "copies": 8, "answers": 24}
    d = next(tmp_path.iterdir())
    rows = list(csv.DictReader((d / "labels.csv").open(encoding="utf-8")))
    assert len(rows) == 12 and {r["student_id"] for r in rows} == {"S01", "S02", "S03", "S04"}
    ag = evaluate_folder(tmp_path)
    assert ag.answers == 24 and ag.exact >= 0.9 and ag.within_one == 1.0
    assert "exact mark agreement" in ag.table()


def test_wrong_labels_lower_agreement(tmp_path):
    build_synthetic(tmp_path, n_exams=1, questions_per_exam=2, students=3, seed=5)
    d = next(tmp_path.iterdir())
    p = d / "labels.csv"
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    for r in rows:
        r["marks"] = "0"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert evaluate_folder(tmp_path).exact < 0.5
