"""Explainable handwriting rater (no learned black box).

Pipeline: ink mask (vision.quality) -> lines/words/characters (vision.segment) -> measurable
features -> five 0-10 sub-scores -> weighted overall score -> kind feedback from the weakest
sub-scores.

Feature                                   used for
character-height variation per line       size_consistency
baseline residual + slope per line        alignment
slant spread of characters                legibility, neatness
inter-word gap consistency, crowding      spacing
stroke-width variation (distance tf.)     neatness
scratch-out / overwriting blob density    neatness
left-margin consistency                   alignment
touching/merged letters, blob fill        legibility
Weights and feature ranges live in configs/handwriting_weights.yaml; vision/calibrate.py fits
the weights to teacher scores.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from .segment import Line, segment

WEIGHTS_FILE = Path(__file__).resolve().parents[2] / "configs" / "handwriting_weights.yaml"
SUBSCORES = ("legibility", "size_consistency", "alignment", "spacing", "neatness")


def load_weights(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or WEIGHTS_FILE).read_text(encoding="utf-8"))


@dataclass
class HandwritingResult:
    score_10: float
    sub: dict[str, float]
    features: dict[str, float]
    feedback: str
    n_lines: int
    n_chars: int
    reliable: bool = True
    notes: list[str] = field(default_factory=list)

    def as_schema(self) -> dict:
        return {"score_10": self.score_10, **{k: self.sub[k] for k in SUBSCORES}, "feedback": self.feedback}


def _cv(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    return float(a.std() / a.mean()) if len(a) > 1 and a.mean() > 0 else 0.0


def _map(x: float, r: dict) -> float:
    g, b = r["good"], r["bad"]
    t = (b - x) / (b - g) if b != g else 1.0
    return float(np.clip(t, 0, 1) * 10)


def _slant(ink: np.ndarray, c) -> float | None:
    patch = ink[c.y:c.y + c.h, c.x:c.x + c.w]
    if c.h < 8 or c.area < 20:
        return None
    m = cv2.moments(patch, binaryImage=True)
    if m["mu02"] <= 1e-6:
        return None
    return float(np.degrees(np.arctan2(m["mu11"], m["mu02"])))  # 0 = upright, + = leaning right


def extract_features(ink: np.ndarray, lines: list[Line] | None = None) -> tuple[dict, list[Line]]:
    lines = lines if lines is not None else segment(ink)
    f: dict[str, float] = {}
    if not lines:
        return f, lines
    H, W = ink.shape
    hcv, bres, bslope, slants, gaps_cv, crowd, merged, fill_ext = [], [], [], [], [], [], [], []
    for ln in lines:
        cs = [c for c in ln.chars if c.h >= 0.25 * ln.height]  # ignore dots, '-' and '=' strokes
        if len(cs) < 3:
            continue
        hs = np.array([c.h for c in cs], float)
        med_h = float(np.median(hs))
        hcv.append(_cv(hs))
        xs = np.array([c.x + c.w / 2 for c in cs])
        bs = np.array([c.bottom for c in cs], float)
        A = np.vstack([xs, np.ones_like(xs)]).T
        (k, b0), *_ = np.linalg.lstsq(A, bs, rcond=None)
        res = bs - (k * xs + b0)
        bres.append(float(res.std() / max(med_h, 1)))
        bslope.append(abs(float(k)))
        for c in cs:
            s = _slant(ink, c)
            if s is not None:
                slants.append(s)
        if len(ln.words) >= 3:
            g = np.diff([w[0] for w in ln.words])
            gaps_cv.append(_cv(g))
        between = [cs[i + 1].x - (cs[i].x + cs[i].w) for i in range(len(cs) - 1)]
        crowd.append(float(np.mean([gp < 0.05 * med_h for gp in between])) if between else 0.0)
        merged.append(float(np.mean([c.w > 1.8 * med_h for c in cs])))
        fills = [c.area / max(1, c.w * c.h) for c in cs]
        fill_ext.append(float(np.mean([(fl > 0.75 or fl < 0.06) for fl in fills])))
    if not hcv:
        return f, lines
    f["height_cv"] = float(np.median(hcv))
    f["baseline_resid"] = float(np.median(bres))
    f["baseline_slope"] = float(np.median(bslope))
    f["slant_std_deg"] = float(np.std(slants)) if len(slants) > 2 else 0.0
    f["word_gap_cv"] = float(np.median(gaps_cv)) if gaps_cv else 0.3
    f["crowding"] = float(np.mean(crowd))
    f["merged_ratio"] = float(np.mean(merged))
    f["fill_extreme"] = float(np.mean(fill_ext))
    # stroke width from the distance transform sampled on ink pixels
    dist = cv2.distanceTransform((ink > 0).astype(np.uint8), cv2.DIST_L2, 3)
    sk = dist[(dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6)]
    f["stroke_cv"] = _cv(sk) if len(sk) > 20 else 0.3
    # scratch-outs: big, dense blobs much heavier than a normal character
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    med_line = float(np.median([ln.height for ln in lines]))
    total = float((ink > 0).sum()) or 1.0
    # scratch-outs: criss-crossed strokes enclose many small holes; digits have at most 2 (as in 8)
    cnts, hier = cv2.findContours((ink > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes: dict[int, int] = {}
    if hier is not None:
        for i, hrow in enumerate(hier[0]):
            parent = hrow[3]
            if parent >= 0 and cv2.contourArea(cnts[i]) >= 3:
                holes[parent] = holes.get(parent, 0) + 1
    dense = 0
    for idx, nh in holes.items():
        x, y, w, h = cv2.boundingRect(cnts[idx])
        if nh >= 4 and h >= 0.5 * med_line:
            dense += int(lab[y:y + h, x:x + w].astype(bool).sum())
    f["scratch_ratio"] = float(dense / total)
    starts = np.array([ln.x0 for ln in lines], float)
    f["margin_std"] = float(starts.std() / W) if len(starts) > 1 else 0.0
    return f, lines


def subscores(f: dict, ranges: dict) -> dict[str, float]:
    s = {k: _map(f[k], ranges[k]) for k in ranges if k in f}
    sub = {
        "size_consistency": s["height_cv"],
        "alignment": 0.5 * s["baseline_resid"] + 0.3 * s["baseline_slope"] + 0.2 * s["margin_std"],
        "spacing": 0.6 * s["word_gap_cv"] + 0.4 * s["crowding"],
        "neatness": 0.35 * s["stroke_cv"] + 0.4 * s["scratch_ratio"] + 0.25 * s["slant_std_deg"],
        "legibility": 0.4 * s["merged_ratio"] + 0.3 * s["fill_extreme"] + 0.3 * s["slant_std_deg"],
    }
    return {k: round(float(v), 1) for k, v in sub.items()}


FEEDBACK = {
    "en": {
        "size_consistency": "Try to keep all your numbers the same height, like they are sitting between two lines.",
        "alignment": "Write on the line: keep the bottoms of your numbers on the ruled line so each row stays straight.",
        "spacing": "Leave a little gap between numbers and a bigger gap between steps, so nothing gets squeezed.",
        "neatness": "Instead of scribbling over a mistake, draw one neat line through it and write again beside it.",
        "legibility": "Form each digit clearly, so a 1 never looks like a 7 and a 4 never looks like a 9.",
        "praise": {"size_consistency": "Your numbers are a nice even size.",
                   "alignment": "Your rows are lovely and straight.",
                   "spacing": "Your spacing between steps is very good.",
                   "neatness": "Your page looks clean and neat.",
                   "legibility": "Your digits are clear and easy to read."},
        "overall_good": "Beautiful handwriting, keep it up!",
    },
    "hi": {
        "size_consistency": "अपने सभी अंकों की ऊँचाई एक जैसी रखने की कोशिश करो, मानो वे दो रेखाओं के बीच बैठे हों।",
        "alignment": "लाइन पर लिखो: अंकों का निचला हिस्सा रेखा पर रखो ताकि हर पंक्ति सीधी रहे।",
        "spacing": "अंकों के बीच थोड़ी जगह और चरणों के बीच ज़्यादा जगह छोड़ो, ताकि कुछ भी दबा हुआ न लगे।",
        "neatness": "गलती पर काट-पीट करने के बजाय उस पर एक साफ़ रेखा खींचो और बगल में फिर से लिखो।",
        "legibility": "हर अंक साफ़ बनाओ, ताकि 1 कभी 7 जैसा और 4 कभी 9 जैसा न दिखे।",
        "praise": {"size_consistency": "तुम्हारे अंकों का आकार एक जैसा है।",
                   "alignment": "तुम्हारी पंक्तियाँ बहुत सीधी हैं।",
                   "spacing": "चरणों के बीच तुम्हारी जगह बहुत अच्छी है।",
                   "neatness": "तुम्हारा पेज साफ़-सुथरा है।",
                   "legibility": "तुम्हारे अंक साफ़ और पढ़ने में आसान हैं।"},
        "overall_good": "बहुत सुंदर लिखावट, ऐसे ही लिखते रहो!",
    },
}


def make_feedback(sub: dict[str, float], lang: str = "en") -> str:
    fb = FEEDBACK.get(lang, FEEDBACK["en"])
    order = sorted(sub, key=sub.get)
    best = order[-1]
    weak = [k for k in order if sub[k] < 7.0][:2]
    parts = [fb["praise"][best]]
    if weak:
        parts += [fb[k] for k in weak]
    else:
        parts.append(fb["overall_good"])
    return " ".join(parts)


def rate(ink: np.ndarray, lang: str = "en", weights: dict | None = None) -> HandwritingResult:
    w = weights or load_weights()
    f, lines = extract_features(ink)
    n_chars = sum(len(ln.chars) for ln in lines)
    if not f:
        return HandwritingResult(0.0, {k: 0.0 for k in SUBSCORES}, f,
                                 "I could not find enough writing to rate. Please send a clearer photo of the page."
                                 if lang != "hi" else "रेटिंग के लिए पर्याप्त लिखावट नहीं मिली। कृपया पेज की साफ़ फ़ोटो भेजो।",
                                 len(lines), n_chars, reliable=False, notes=["too little text"])
    sub = subscores(f, w["ranges"])
    total = w.get("bias", 0.0) + sum(w["weights"][k] * sub[k] for k in SUBSCORES)
    total = float(np.clip(total, 0, 10))
    notes = [] if n_chars >= 20 else ["few characters: score is less reliable"]
    return HandwritingResult(round(total, 1), sub, {k: round(v, 4) for k, v in f.items()}, make_feedback(sub, lang),
                             len(lines), n_chars, reliable=n_chars >= 20, notes=notes)


def rate_image(src, lang: str = "en") -> HandwritingResult:
    from .quality import check_quality
    q = check_quality(src)
    return rate(q.ink, lang)
