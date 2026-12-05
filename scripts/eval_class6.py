"""Class 6 evaluation through the running server.

Two question sets:
  dev     data/dev_class6.jsonl  - 66 + 46 questions and 8 marking cases. The checker WAS tuned on these, so they
                                   measure regressions, not real-world accuracy. Tune only on this set.
  frozen  data/test_frozen.jsonl - 225 NCERT Ganita Prakash Class 6 exercise items, original wording, answers worked
                                   out by hand. Never tune on it. Run it at most once per release (each run is logged
                                   in results/frozen_runs.log). Only totals are printed, not per-question failures.

    python scripts/eval_class6.py --set dev [--engine scratch|api] [--out results/dev_class6]
    python scripts/eval_class6.py --set frozen --release v0.1 --engine scratch --out results/frozen_v0.1_scratch

Metrics (per engine):
  recognised     share of questions the exact checker recognised (answer_verified_by == "sympy")
  shown_correct  share where the final answer shown to the student is right
  not_checked    share shown with the orange "not checked" warning (answer_verified_by == "none")
  model_alone    share where the model's own answer (before any checker correction) is right
  errors         HTTP/provider failures (counted as wrong in the other metrics)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ganitguru.verifier.compare import compare  # noqa: E402

FROZEN = ROOT / "data" / "test_frozen.jsonl"
DEV = ROOT / "data" / "dev_class6.jsonl"
FROZEN_SHA256 = "e80fbbb8293bc3feffadcfacf15006e8ea58bc5a2fcc1ebb4b001874d1098dca"

_NUM = r"-?\d+(?:\s+\d+/\d+)?(?:/\d+)?(?:\.\d+)?"


def _norm(s: str) -> str:
    return (s or "").replace("−", "-").replace("–", "-").replace("—", "-").replace(",", " , ")


def _vals(s: str) -> list[Fraction]:
    out = []
    for tok in re.findall(r"-?\s?\d+\s+\d+/\d+|-?\d+/\d+|-?\d+(?:\.\d+)?", _norm(s).replace("- ", "-")):
        tok = tok.replace(" ", " ").strip()
        m = re.fullmatch(r"(-?)(\d+)\s+(\d+)/(\d+)", tok)
        if m:
            v = int(m.group(2)) + Fraction(int(m.group(3)), int(m.group(4)))
            out.append(-v if m.group(1) else v)
        else:
            out.append(Fraction(tok))
    return out


def _bool(s: str):
    t = (s or "").strip().lower()
    if re.match(r"^(yes|true|हाँ|हां)\b", t) or t.startswith("yes"):
        return True
    if re.match(r"^(no|false|not|नहीं)\b", t):
        return False
    return None


def check(got: str, want: str, kind: str) -> bool:
    got = got or ""
    if not got.strip():
        return False
    if kind == "bool":
        b = _bool(got)
        return b is not None and b == (want.lower() == "yes")
    if kind == "text":
        g = got.lower()
        return ("infinit" in g or "∞" in g) if want == "infinitely many" else want.lower() in g
    if kind == "group":
        return re.search(r"group\s*" + want.split()[-1] + r"\b", got.lower()) is not None
    if kind == "symbol":
        other = ">" if want == "<" else "<"
        return want in got and other not in got
    if kind == "set":
        return sorted(_vals(got)) == sorted(_vals(want))
    if kind == "seq":
        return _vals(got) == _vals(want)
    if kind == "factorisation":
        try:
            return compare(got, want, "factorisation").equal
        except Exception:  # noqa: BLE001
            return False
    # num: equivalent value, units/₹ tolerated; fall back to the last number in the reply
    try:
        if compare(got, want, "auto").equal:
            return True
    except Exception:  # noqa: BLE001
        pass
    w, g = _vals(want), _vals(got)
    return len(w) == 1 and len(g) >= 1 and g[-1] == w[0]


def load(which: str) -> list[dict]:
    path = FROZEN if which == "frozen" else DEV
    if which == "frozen":
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h != FROZEN_SHA256:
            sys.exit(f"frozen set changed on disk (sha256 {h}); refusing to run")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(rows: list[dict], url: str, engine: str, lang: str, retries: int = 0) -> list[dict]:
    import requests  # noqa: PLC0415

    out = []
    for r in rows:
        data = {"question": r["q"], "engine": engine, "lang": lang}
        if "steps" in r:
            data.update(student_steps="\n".join(r["steps"]), student_answer=r["student_answer"])
        t0 = time.time()
        for attempt in range(retries + 1):
            try:
                resp = requests.post(f"{url}/evaluate", data=data, timeout=300)
                j = resp.json()
                err = None if resp.status_code == 200 and "error" not in j else f"HTTP {resp.status_code}: {str(j)[:160]}"
            except Exception as e:  # noqa: BLE001
                j, err = {}, f"{type(e).__name__}: {e}"[:160]
            if not err:
                break
        rec = {"id": r["id"], "s": round(time.time() - t0, 1), "error": err}
        if not err:
            m, so, ev = j["meta"], j["solution"], j["evaluation"]
            rec.update(got=so["final_answer"], verified_by=m.get("answer_verified_by"), model_answer=m.get("model_answer"),
                       steps=so.get("steps", []), student_correct=ev.get("student_correct"),
                       first_wrong_step=ev.get("first_wrong_step"))
        out.append(rec)
    return out


def score(rows: list[dict], res: list[dict]) -> dict:
    q = [(r, x) for r, x in zip(rows, res) if "steps" not in r]
    mk = [(r, x) for r, x in zip(rows, res) if "steps" in r]
    n = len(q)
    s = defaultdict(int)
    by_ch = defaultdict(lambda: [0, 0])
    for r, x in q:
        if x["error"]:
            s["errors"] += 1
            continue
        ok = check(x["got"], r["a"], r["kind"])
        s["shown_correct"] += ok
        s["recognised"] += x["verified_by"] == "sympy"
        s["not_checked"] += x["verified_by"] == "none"
        s["model_alone"] += check(x.get("model_answer") or "", r["a"], r["kind"])
        s["shown_with_steps"] += bool(x["steps"])
        ch = r.get("ch") or r.get("set", "")
        by_ch[ch][0] += ok
        by_ch[ch][1] += 1
    out = {"n": n, **{k: s[k] for k in ("recognised", "shown_correct", "not_checked", "model_alone", "shown_with_steps", "errors")},
           "by_chapter": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_ch.items())},
           "avg_s": round(sum(x["s"] for _, x in q) / max(1, n), 1)}
    if mk:
        out["marking"] = f"{sum(1 for r, x in mk if not x['error'] and x['student_correct'] == r['student_correct'] and (r['student_correct'] or x['first_wrong_step'] == r['first_wrong_step']))}/{len(mk)}"
    return out


def report(name: str, sc: dict) -> str:
    n = sc["n"]
    pct = lambda k: f"{sc[k]}/{n} ({100 * sc[k] / n:.1f}%)" if n else "-"  # noqa: E731
    lines = [f"== {name}", f"recognised by checker : {pct('recognised')}", f"correct as shown      : {pct('shown_correct')}",
             f"'not checked' warning : {pct('not_checked')}", f"model alone correct   : {pct('model_alone')}",
             f"shown with steps      : {pct('shown_with_steps')}", f"errors (HTTP/provider): {pct('errors')}",
             f"avg time per question : {sc['avg_s']} s"]
    if "marking" in sc:
        lines.append(f"marking cases         : {sc['marking']}")
    lines.append("by chapter (correct as shown): " + ", ".join(f"{k}: {v}" for k, v in sc["by_chapter"].items()))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["dev", "frozen"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--engine", default="scratch", choices=["scratch", "api"])
    ap.add_argument("--lang", default="en")
    ap.add_argument("--release", default=None, help="required for --set frozen: the release this run is for")
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.set == "frozen" and not a.release:
        sys.exit("--set frozen needs --release NAME (the frozen set is run at most once per release)")
    rows = load(a.set)
    res = run(rows, a.url, a.engine, a.lang, a.retries)
    sc = score(rows, res)
    name = f"{a.set} set · engine {a.engine}" + (f" · release {a.release}" if a.release else "")
    txt = report(name, sc)
    print(txt)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.with_suffix(".json").write_text(json.dumps({"summary": sc, "results": res}, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
        a.out.with_suffix(".txt").write_text(txt + "\n", encoding="utf-8")
    if a.set == "frozen":
        with open(ROOT / "results" / "frozen_runs.log", "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')} release={a.release} engine={a.engine} "
                    f"{json.dumps({k: v for k, v in sc.items() if k != 'by_chapter'})}\n")


if __name__ == "__main__":
    main()
