"""Fit handwriting weights to a teacher's own scores.

    python -m ganitguru.vision.calibrate --csv data/handwriting_scores.csv [--images-dir data/hw_sheets]

CSV columns: image,score   (score 0-10, one row per sheet; image is a path, relative paths are
resolved against --images-dir or the CSV's folder). About 100 sheets is a sensible minimum.

Fits non-negative weights for the five sub-scores plus a bias by least squares, reports 5-fold
cross-validated MAE and Pearson r next to the current (hand-set) weights, and writes
configs/handwriting_weights.yaml only if the fitted weights do better (use --force to always write).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path

import numpy as np
import yaml

from .handwriting import SUBSCORES, WEIGHTS_FILE, extract_features, load_weights, subscores
from .quality import check_quality


def nnls(A: np.ndarray, b: np.ndarray, iters: int = 5000) -> np.ndarray:
    """Non-negative least squares by projected gradient (small problems; avoids a scipy dependency).
    The last column of A is the bias and is left unconstrained."""
    x = np.zeros(A.shape[1])
    L = np.linalg.norm(A, 2) ** 2 + 1e-9
    for _ in range(iters):
        x -= (A.T @ (A @ x - b)) / L
        x[:-1] = np.maximum(x[:-1], 0)
    return x


def load_rows(csv_path: Path, images_dir: Path | None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    base = images_dir or csv_path.parent
    ranges = load_weights()["ranges"]
    X, y, names = [], [], []
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            p = Path(row["image"])
            p = p if p.is_absolute() else base / p
            try:
                q = check_quality(p)
                f, _ = extract_features(q.ink)
                if not f:
                    print(f"skip {p.name}: no handwriting found")
                    continue
                s = subscores(f, ranges)
            except Exception as e:  # noqa: BLE001
                print(f"skip {p}: {e}")
                continue
            X.append([s[k] for k in SUBSCORES])
            y.append(float(row["score"]))
            names.append(p.name)
    return np.array(X), np.array(y), names


def cv_eval(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0) -> dict:
    idx = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(idx, k)
    pred = np.zeros_like(y)
    for f in folds:
        tr = np.setdiff1d(idx, f)
        A = np.hstack([X[tr], np.ones((len(tr), 1))])
        w = nnls(A, y[tr])
        pred[f] = np.clip(np.hstack([X[f], np.ones((len(f), 1))]) @ w, 0, 10)
    return {"mae": float(np.abs(pred - y).mean()), "r": float(np.corrcoef(pred, y)[0, 1]) if len(y) > 2 else 0.0}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=WEIGHTS_FILE)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    X, y, names = load_rows(a.csv, a.images_dir)
    if len(y) < 10:
        raise SystemExit(f"only {len(y)} usable sheets; need at least 10 (100 recommended)")
    cur = load_weights()
    w0 = np.array([cur["weights"][k] for k in SUBSCORES])
    base_pred = np.clip(X @ w0 + cur.get("bias", 0.0), 0, 10)
    base = {"mae": float(np.abs(base_pred - y).mean()), "r": float(np.corrcoef(base_pred, y)[0, 1])}
    cvr = cv_eval(X, y, k=min(5, len(y)))
    w = nnls(np.hstack([X, np.ones((len(y), 1))]), y)
    print(f"sheets: {len(y)}")
    print(f"current weights : MAE {base['mae']:.2f}  r {base['r']:.2f}")
    print(f"fitted (5-fold) : MAE {cvr['mae']:.2f}  r {cvr['r']:.2f}")
    print("fitted weights  :", {k: round(float(v), 3) for k, v in zip(SUBSCORES, w[:-1])}, "bias", round(float(w[-1]), 3))
    if cvr["mae"] >= base["mae"] and not a.force:
        print("fitted weights are not better under cross-validation; config left unchanged (use --force)")
        return
    cur["weights"] = {k: round(float(v), 4) for k, v in zip(SUBSCORES, w[:-1])}
    cur["bias"] = round(float(w[-1]), 4)
    cur["fitted_on"] = {"sheets": len(y), "cv_mae": round(cvr["mae"], 3), "cv_r": round(cvr["r"], 3),
                        "date": dt.date.today().isoformat(), "csv": str(a.csv)}
    a.out.write_text(yaml.safe_dump(cur, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
