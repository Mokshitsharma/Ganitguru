"""Smoke check of a checkpoint: greedy generation with the <calc> tool on held-out test questions,
answers scored by the verifier. Not the full eval (that is scratch_llm/eval.py, Phase 6).

    python scripts/smoke_generate.py checkpoints/tiny_pre/best.pt --n 100 --show 3 [--attempts]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ganitguru.scratch_llm.generate import load_model, solve  # noqa: E402
from ganitguru.verifier import compare, solve as truth_solve  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--corpus", default="data/corpus")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--show", type=int, default=3)
ap.add_argument("--attempts", action="store_true", help="evaluate student-attempt judging instead of solving")
ap.add_argument("--device", default="cpu")
a = ap.parse_args()

rows = [json.loads(line) for f in sorted(Path(a.corpus, "test").glob("*.jsonl"))[:3] for line in open(f, encoding="utf-8")]
kind = "attempt" if a.attempts else "solve"
rows = [r for r in rows if r["kind"] == kind]
random.Random(0).shuffle(rows)
rows = rows[: a.n]
model, tok = load_model(a.ckpt, a.device)
ok = verdict_ok = step_ok = calc_err = calls = 0
t0 = time.time()
for i, r in enumerate(rows):
    if kind == "attempt":
        g = solve(model, tok, r["question"], r["lang"], r["student_steps"], r["student_answer"], device=a.device)
    else:
        g = solve(model, tok, r["question"], r["lang"], device=a.device)
    t = truth_solve(r["qtype"], r["params"])
    pred = g.parsed["final_answer"] or ""
    good = compare(pred, t.text, t.kind).equal
    ok += good
    calls += len(g.calc_calls)
    calc_err += sum(res == "ERR" for _, res in g.calc_calls)
    if kind == "attempt":
        want = "correct" if r["student_correct"] else "wrong"
        verdict_ok += g.parsed["verdict"] == want
        step_ok += (g.parsed["first_wrong_step"] == r["first_wrong_step"])
    if i < a.show:
        print(f"--- [{r['lang']}] {r['template_id']}\nQ: {r['question']}")
        if kind == "attempt":
            print(f"student: {r['student_steps']} -> {r['student_answer']}")
        print("model steps:", g.parsed["steps"])
        print(f"model answer: {pred!r} | truth: {t.text!r} | {'OK' if good else 'WRONG'}")
        if kind == "attempt":
            print(f"verdict: {g.parsed['verdict']} (want {want}), wrong step {g.parsed['first_wrong_step']} "
                  f"(want {r['first_wrong_step']}), marks {g.parsed['marks']}\nfeedback: {g.parsed['feedback']}")
        print("calc calls:", g.calc_calls[:6])
n = len(rows)
res = {"checkpoint": a.ckpt, "kind": kind, "n": n, "answer_acc": round(ok / n, 3), "calc_calls": calls,
       "calc_errors": calc_err, "sec_per_q": round((time.time() - t0) / n, 2)}
if kind == "attempt":
    res.update(verdict_acc=round(verdict_ok / n, 3), first_wrong_step_acc=round(step_ok / n, 3))
print(json.dumps(res))
