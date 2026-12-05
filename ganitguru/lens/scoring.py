"""Step 6: weighted 0-100 composite and a weight-sensitivity check.

composite = sum(w_k * score_k) / sum(w_k) over the indicators that have a value (a missing indicator's weight is
dropped and the rest renormalised; this is reported per student).
Sensitivity scenarios: base weights; equal weights; each weight +delta and -delta (floor 0), renormalised to 100.
A "flip" is any scenario whose ranking differs from the base ranking.
"""
from __future__ import annotations

COMPONENTS = ["accuracy", "conceptual", "process", "flexibility", "self_correction", "completion", "presentation"]


def scores_by_student(indicators: list[dict]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict] = {}
    for r in indicators:
        if r["key"] in COMPONENTS:
            out.setdefault(r["student"], {})[r["key"]] = r["score_0_100"]
    return out


def composite(scores: dict[str, float | None], weights: dict[str, float]) -> tuple[float | None, list[str]]:
    used = [k for k in COMPONENTS if scores.get(k) is not None and weights.get(k, 0) > 0]
    missing = [k for k in COMPONENTS if scores.get(k) is None]
    wsum = sum(weights[k] for k in used)
    if not wsum:
        return None, missing
    return sum(weights[k] * scores[k] for k in used) / wsum, missing


def normalise(w: dict[str, float]) -> dict[str, float]:
    t = sum(w.values())
    return {k: 100 * v / t for k, v in w.items()} if t else w


def scenarios(base: dict[str, float], delta: float) -> list[tuple[str, dict[str, float]]]:
    out = [("base", dict(base)), ("equal weights", {k: 100 / len(COMPONENTS) for k in COMPONENTS})]
    for k in COMPONENTS:
        for sign in (+1, -1):
            w = dict(base)
            w[k] = max(0.0, w[k] + sign * delta)
            out.append((f"{k} {'+' if sign > 0 else '-'}{delta:g}", normalise(w)))
    return out


def ranking(comp: dict[str, float | None]) -> list[str]:
    return [s for s, _ in sorted(((s, v) for s, v in comp.items() if v is not None), key=lambda x: -x[1])]


def sensitivity(indicators: list[dict], cfg: dict) -> dict:
    base = {k: float(cfg["weights"][k]) for k in COMPONENTS}
    sc = scores_by_student(indicators)
    rows, base_rank = [], None
    for name, w in scenarios(base, float(cfg["sensitivity"]["delta"])):
        comp = {s: composite(v, w)[0] for s, v in sc.items()}
        rk = ranking(comp)
        base_rank = base_rank or rk
        vals = sorted((v for v in comp.values() if v is not None), reverse=True)
        rows.append({"scenario": name, **{f"w_{k}": round(w[k], 2) for k in COMPONENTS},
                     **{f"composite_{s}": (None if v is None else round(v, 2)) for s, v in comp.items()},
                     "ranking": " > ".join(rk), "margin": round(vals[0] - vals[1], 2) if len(vals) > 1 else None,
                     "flips": rk != base_rank})
    per_student = []
    for s, v in sc.items():
        c, missing = composite(v, base)
        per_student.append({"student": s, **{k: (None if v.get(k) is None else round(v[k], 2)) for k in COMPONENTS},
                            "composite": None if c is None else round(c, 2),
                            "missing_indicators": ", ".join(missing) or "none"})
    return {"per_student": per_student, "scenarios": rows,
            "any_flip": any(r["flips"] for r in rows), "base_ranking": " > ".join(base_rank or [])}
