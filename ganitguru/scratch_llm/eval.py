"""Evaluate a scratch-LLM checkpoint. Reports only what it measures.

    python -m ganitguru.scratch_llm.eval --ckpt checkpoints/base_sft/best.pt --per-chapter 40 --attempts 400

Sets
  1. synthetic test : held-out templates (unseen phrasings), up to --per-chapter questions per chapter
  2. real NCERT     : data/ncert_eval.jsonl rows the verifier can score (only if the file exists)
  3. mistakes       : held-out student attempts: verdict (correct/wrong) and first-wrong-step accuracy

"model acc" = the model's own final answer is right (verifier compares, equivalent forms accepted).
The deployed engine replaces wrong answers on verifier-parsable questions, so "engine acc" for those
is 100% by construction; we report the model's raw accuracy, which is what training improves.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from ganitguru.verifier import compare, solve as truth_solve

from .generate import load_model, solve


def load_rows(corpus: Path, split: str) -> list[dict]:
    rows = []
    for f in sorted((corpus / split).glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh]
    return rows


def sample_per_chapter(rows: list[dict], k: int, seed: int) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[(r["class"], r["chapter"])].append(r)
    rng = random.Random(seed)
    out = []
    for key in sorted(by):
        out += rng.sample(by[key], min(k, len(by[key])))
    return out


def table(rows: list[tuple], header: tuple) -> str:
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = " | ".join("{:<%d}" % n for n in w)
    lines = [fmt.format(*header), "-+-".join("-" * n for n in w)] + [fmt.format(*r) for r in rows]
    return "\n".join(lines)


def pct(a: int, n: int) -> str:
    return f"{100 * a / n:.1f}%" if n else "-"


def run(a) -> dict:
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(a.ckpt, device)
    t0 = time.time()
    out: dict = {"checkpoint": str(a.ckpt), "device": device}

    # 1) synthetic solve accuracy per class / chapter
    test = [r for r in load_rows(a.corpus, "test") if r["kind"] == "solve"]
    qs = sample_per_chapter(test, a.per_chapter, a.seed)
    per_ch, per_cls, per_lang = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    calc_calls = calc_err = 0
    for r in qs:
        g = solve(model, tok, r["question"], r["lang"], device=device, max_new=a.max_new)
        t = truth_solve(r["qtype"], r["params"])
        ok = compare(g.parsed["final_answer"] or "", t.text, t.kind).equal
        for d, k in ((per_ch, (r["class"], r["chapter"])), (per_cls, r["class"]), (per_lang, r["lang"])):
            d[k][0] += ok
            d[k][1] += 1
        calc_calls += len(g.calc_calls)
        calc_err += sum(res == "ERR" for _, res in g.calc_calls)
    out["synthetic"] = {
        "n": len(qs), "acc": round(sum(v[0] for v in per_cls.values()) / max(1, len(qs)), 4),
        "per_class": {str(k): {"correct": v[0], "n": v[1]} for k, v in sorted(per_cls.items())},
        "per_lang": {k: {"correct": v[0], "n": v[1]} for k, v in per_lang.items()},
        "per_chapter": {f"{k[0]}|{k[1]}": {"correct": v[0], "n": v[1]} for k, v in sorted(per_ch.items())},
        "calc_calls": calc_calls, "calc_errors": calc_err}

    # 2) real NCERT held-out set
    nc = Path(a.ncert)
    if nc.exists():
        rows = [json.loads(line) for line in open(nc, encoding="utf-8")]
        rows = [r for r in rows if r.get("verifier_answer")]
        good = 0
        for r in rows:
            g = solve(model, tok, r["question"], "en", device=device, max_new=a.max_new)
            good += compare(g.parsed["final_answer"] or "", r["verifier_answer"], r.get("answer_kind") or "auto").equal
        out["ncert"] = {"n": len(rows), "correct": good}
    else:
        out["ncert"] = None

    # 3) mistake detection on held-out attempts
    att = [r for r in load_rows(a.corpus, "test") if r["kind"] == "attempt"]
    random.Random(a.seed).shuffle(att)
    att = att[: a.attempts]
    v_ok = s_ok = ans_ok = n_wrong = 0
    conf = defaultdict(int)
    for r in att:
        g = solve(model, tok, r["question"], r["lang"], r["student_steps"], r["student_answer"], device=device,
                  max_new=a.max_new + 200)
        p = g.parsed
        want = "correct" if r["student_correct"] else "wrong"
        v_ok += p["verdict"] == want
        conf[(want, p["verdict"] or "none")] += 1
        t = truth_solve(r["qtype"], r["params"])
        ans_ok += compare(p["final_answer"] or "", t.text, t.kind).equal
        if not r["student_correct"]:
            n_wrong += 1
            s_ok += p["first_wrong_step"] == r["first_wrong_step"]
    out["mistakes"] = {"n": len(att), "verdict_correct": v_ok, "wrong_attempts": n_wrong,
                       "first_wrong_step_correct": s_ok, "own_answer_correct": ans_ok,
                       "confusion": {f"{k[0]}->{k[1]}": v for k, v in sorted(conf.items())}}
    out["minutes"] = round((time.time() - t0) / 60, 1)
    return out


def report(res: dict) -> str:
    s = res["synthetic"]
    lines = [f"checkpoint: {res['checkpoint']}  ({res['minutes']} min on {res['device']})", "",
             "Synthetic held-out test (unseen templates): model's own final answer", ""]
    rows = [(f"Class {k}", v["n"], v["correct"], pct(v["correct"], v["n"])) for k, v in s["per_class"].items()]
    rows.append(("All", s["n"], sum(v["correct"] for v in s["per_class"].values()), pct(round(s["acc"] * s["n"]), s["n"])))
    lines.append(table(rows, ("set", "n", "correct", "acc")))
    lines += ["", "Per language:", table([(k, v["n"], pct(v["correct"], v["n"])) for k, v in s["per_lang"].items()],
                                          ("lang", "n", "acc"))]
    lines += ["", "Per chapter:"]
    rows = [(k.split("|")[0], k.split("|")[1], v["n"], pct(v["correct"], v["n"])) for k, v in s["per_chapter"].items()]
    lines.append(table(rows, ("class", "chapter", "n", "acc")))
    lines.append(f"\ncalc tool calls: {s['calc_calls']}, invalid: {s['calc_errors']}")
    nc = res["ncert"]
    lines.append("\nReal NCERT held-out: " + ("not run (data/ncert_eval.jsonl missing)" if nc is None else
                                             f"{nc['correct']}/{nc['n']} = {pct(nc['correct'], nc['n'])}"))
    m = res["mistakes"]
    lines += ["", "Mistake detection (held-out student attempts):",
              table([("verdict (right/wrong)", m["n"], pct(m["verdict_correct"], m["n"])),
                     ("first wrong step (wrong attempts)", m["wrong_attempts"],
                      pct(m["first_wrong_step_correct"], m["wrong_attempts"])),
                     ("own solution answer", m["n"], pct(m["own_answer_correct"], m["n"]))], ("task", "n", "acc")),
              "confusion (truth->predicted): " + json.dumps(m["confusion"])]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--ncert", default="data/ncert_eval.jsonl")
    ap.add_argument("--per-chapter", type=int, default=40)
    ap.add_argument("--attempts", type=int, default=400)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="write JSON + text report here (dir)")
    a = ap.parse_args(argv)
    res = run(a)
    txt = report(res)
    print(txt)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        stem = a.ckpt.parent.name
        (a.out / f"eval_{stem}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        (a.out / f"eval_{stem}.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
