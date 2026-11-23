"""First-wrong-step accuracy on held-out student attempts: model alone vs model + deterministic step checker.

    python scripts/eval_steps.py --ckpt checkpoints/base_sft/best.pt --n-wrong 300 --n-correct 150 --device cuda

* model only      : the scratch model's <wrong_step> prediction.
* with verifier   : verifier.check_steps decides when it can (a proven wrong step with every earlier step
                    readable); otherwise the model's prediction is used (counted as 'model_judged').
* verifier alone  : over ALL held-out attempts (no model needed): how often it can decide, how often
                    it is right when it does, and how often it falsely flags a correct attempt.
Labels are the mistake generator's first-wrong-step labels (see data_gen/mistakes.py).
"""
import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ganitguru.verifier import check_steps  # noqa: E402


def load_attempts(corpus: Path) -> list[dict]:
    rows = []
    for f in sorted((corpus / "test").glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            rows += [r for r in map(json.loads, fh) if r["kind"] == "attempt"]
    return rows


def combine(sc, model_fws):
    """Same rule as finalize.mark_student: proven wrong step wins, else the model's judgement."""
    fw, fu = sc.first_wrong, sc.first_unparseable
    if fw is not None and (fu is None or fw < fu):
        return fw, False
    if fu is not None:
        return model_fws, True
    return None, False  # every step checked and correct


def pct(a, n):
    return f"{100 * a / n:.1f}%" if n else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="scratch LLM checkpoint; omit for verifier-only stats")
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--n-wrong", type=int, default=300)
    ap.add_argument("--n-correct", type=int, default=150)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    rows = load_attempts(a.corpus)
    wrong_all = [r for r in rows if not r["student_correct"]]
    right_all = [r for r in rows if r["student_correct"]]

    # ---------------- verifier alone, on every held-out attempt
    decided = dec_ok = 0
    by_mistake = defaultdict(lambda: Counter())
    for r in wrong_all:
        sc = check_steps(r["question"], r["student_steps"])
        fw, fu = sc.first_wrong, sc.first_unparseable
        c = by_mistake[r.get("mistake") or "?"]
        c["n"] += 1
        if fw is not None and (fu is None or fw < fu):
            decided += 1
            c["decided"] += 1
            ok = fw == r["first_wrong_step"]
            dec_ok += ok
            c["decided_ok"] += ok
    false_flag = fully_checked_right = 0
    for r in right_all:
        sc = check_steps(r["question"], r["student_steps"])
        false_flag += sc.first_wrong is not None
        fully_checked_right += sc.first_unparseable is None
    verifier_alone = {
        "wrong_attempts": len(wrong_all), "decided": decided, "decided_correct": dec_ok,
        "correct_attempts": len(right_all), "false_wrong_flags": false_flag,
        "correct_attempts_fully_checked": fully_checked_right,
        "per_mistake": {k: dict(v) for k, v in sorted(by_mistake.items())},
    }
    print("Verifier alone (all held-out attempts, no model):")
    print(f"  wrong attempts: {len(wrong_all)}; verifier decided {decided} ({pct(decided, len(wrong_all))}), "
          f"right on {dec_ok} of those ({pct(dec_ok, decided)})")
    print(f"  correct attempts: {len(right_all)}; falsely flagged a step as wrong: {false_flag} "
          f"({pct(false_flag, len(right_all))}); fully checked: {fully_checked_right}")
    print("  per mistake type (decided / n, accuracy when decided):")
    for k, v in sorted(by_mistake.items()):
        print(f"    {k:24s} {v['decided']:5d}/{v['n']:<5d} {pct(v['decided_ok'], v['decided'])}")
    res = {"verifier_alone": verifier_alone}

    # ---------------- side by side with the model
    if a.ckpt:
        from ganitguru.scratch_llm.generate import load_model, solve
        model, tok = load_model(a.ckpt, a.device)
        rng = random.Random(a.seed)
        sample = rng.sample(wrong_all, min(a.n_wrong, len(wrong_all))) + rng.sample(right_all, min(a.n_correct, len(right_all)))
        t0 = time.time()
        stats = Counter()
        per = defaultdict(lambda: Counter())
        for r in sample:
            g = solve(model, tok, r["question"], r["lang"], r["student_steps"], r["student_answer"], device=a.device,
                      max_new=600)
            m_fws = g.parsed["first_wrong_step"] if g.parsed["verdict"] == "wrong" else None
            sc = check_steps(r["question"], r["student_steps"])
            v_fws, judged = combine(sc, m_fws)
            want = r["first_wrong_step"]
            key = "wrong" if not r["student_correct"] else "correct"
            stats[f"{key}_n"] += 1
            stats[f"{key}_model_ok"] += m_fws == want
            stats[f"{key}_verifier_ok"] += v_fws == want
            stats[f"{key}_model_judged"] += judged
            c = per[r.get("mistake") or "correct"]
            c["n"] += 1
            c["model_ok"] += m_fws == want
            c["verifier_ok"] += v_fws == want
        side = {k: v for k, v in stats.items()}
        side["minutes"] = round((time.time() - t0) / 60, 1)
        side["checkpoint"] = a.ckpt
        side["per_type"] = {k: dict(v) for k, v in sorted(per.items())}
        res["side_by_side"] = side
        w, c = stats["wrong_n"], stats["correct_n"]
        print(f"\nSide by side on {w} wrong + {c} correct held-out attempts ({a.ckpt}, {side['minutes']} min):")
        print(f"  {'':34s} {'model only':>12s} {'with verifier':>14s}")
        print(f"  {'first wrong step, wrong attempts':34s} {pct(stats['wrong_model_ok'], w):>12s} "
              f"{pct(stats['wrong_verifier_ok'], w):>14s}")
        print(f"  {'no wrong step, correct attempts':34s} {pct(stats['correct_model_ok'], c):>12s} "
              f"{pct(stats['correct_verifier_ok'], c):>14s}")
        print(f"  {'all attempts':34s} {pct(stats['wrong_model_ok'] + stats['correct_model_ok'], w + c):>12s} "
              f"{pct(stats['wrong_verifier_ok'] + stats['correct_verifier_ok'], w + c):>14s}")
        print(f"  fell back to the model (unreadable step first): {stats['wrong_model_judged'] + stats['correct_model_judged']}"
              f" of {w + c}")
        print("  per type: n | model only | with verifier")
        for k, v in sorted(per.items()):
            print(f"    {k:24s} {v['n']:4d}  {pct(v['model_ok'], v['n']):>7s}  {pct(v['verifier_ok'], v['n']):>7s}")
    a.out.mkdir(parents=True, exist_ok=True)
    name = "eval_steps" + (f"_{Path(a.ckpt).parent.name}" if a.ckpt else "_verifier_only")
    (a.out / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
