"""Generate N samples per template (en + hi) and report verifier errors/warnings."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as: python scripts/selfcheck.py [N]

import ganitguru.data_gen.topics  # noqa: F401
from ganitguru.data_gen.base import TEMPLATES
from ganitguru.verifier import check_sample

n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
bad, warn, ex = Counter(), Counter(), {}
rng = random.Random(0)
for tid, t in TEMPLATES.items():
    for lang in ("en", "hi"):
        for _ in range(n):
            s = t.generate(rng, lang)
            r = check_sample(s)
            if not r.ok:
                bad[tid] += 1
                ex.setdefault(tid, (s["question"], s["final_answer"], r.errors[:2]))
            if r.warnings:
                warn[tid] += 1
                ex.setdefault("W " + tid, (s["question"], r.warnings))
print(len(TEMPLATES), "templates,", len({t.family for t in TEMPLATES.values()}), "families")
print("errors:", sum(bad.values()), dict(bad))
print("warnings:", dict(warn))
for k, v in list(ex.items())[:30]:
    print(k, v)

# ---- student attempts
from ganitguru.data_gen.mistakes import MISTAKES, make_attempt, source_templates  # noqa: E402

mbad, made, ex2 = Counter(), Counter(), {}
for name, m in MISTAKES.items():
    for t in source_templates(m):
        for lang in ("en", "hi"):
            for _ in range(n):
                a = make_attempt(t.generate(rng, lang), m, rng)
                if a is None:
                    continue
                made[name] += 1
                r = check_sample(a)
                if not r.ok:
                    mbad[name] += 1
                    ex2.setdefault(name, (a["question"], a["student_answer"], r.errors[:2]))
print("mistake models:", len(MISTAKES), "attempts made:", dict(made))
print("attempt errors:", sum(mbad.values()), dict(mbad))
for k, v in ex2.items():
    print(k, v)
