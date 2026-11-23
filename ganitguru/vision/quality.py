"""Image verification for photos of notebook pages (OpenCV, no learned weights).

check_quality(image) -> QualityReport with:
  blur (variance of Laplacian), brightness/contrast, resolution, page detection + perspective
  crop, skew estimate (projection-profile search) + deskew, ink mask (adaptive threshold with
  ruled-line removal), ink ratio, cropped-edge check and an "is this handwritten maths?" heuristic.
All thresholds come from configs/vision.yaml (or a dict passed in).
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULT_CFG = Path(__file__).resolve().parents[2] / "configs" / "vision.yaml"


def load_config(path: str | Path | None = None, **overrides) -> dict:
    p = Path(path) if path else DEFAULT_CFG
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    cfg.update(overrides)
    return cfg


@dataclass
class QualityReport:
    valid: bool
    is_maths_work: bool | None
    issues: list[str]
    metrics: dict = field(default_factory=dict)
    gray: np.ndarray | None = None  # deskewed, page-cropped working image (uint8)
    ink: np.ndarray | None = None  # binary ink mask aligned with `gray` (uint8 0/255)

    def as_schema(self) -> dict:
        # None = "looks like writing, not yet confirmed by OCR": report it as plausible maths
        return {"valid": self.valid, "is_maths_work": self.is_maths_work is not False, "issues": self.issues}


# ---------------------------------------------------------------------------------- loading
def load_image(src) -> np.ndarray:
    """BGR uint8 from a path, raw bytes, a PIL image or an array. Applies EXIF rotation (phones)."""
    if isinstance(src, np.ndarray):
        return src if src.ndim == 3 else cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    from PIL import Image, ImageOps

    if isinstance(src, (bytes, bytearray)):
        im = Image.open(io.BytesIO(src))
    elif isinstance(src, (str, Path)):
        im = Image.open(src)
    else:
        im = src
    im = ImageOps.exif_transpose(im).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def resize_long(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    if abs(s - 1) < 1e-3:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


# ---------------------------------------------------------------------------------- measures
def blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def find_page(gray: np.ndarray, min_area: float) -> np.ndarray | None:
    """Corners of the largest 4-sided contour (the notebook page), or None."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
    best = None
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area * H * W:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            best = approx.reshape(4, 2).astype(np.float32)
            break
    return best


def warp_page(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    s, d = quad.sum(1), np.diff(quad, axis=1).ravel()
    tl, br, tr, bl = quad[np.argmin(s)], quad[np.argmax(s)], quad[np.argmin(d)], quad[np.argmax(d)]
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def ink_mask(gray: np.ndarray, remove_rules: bool = True) -> np.ndarray:
    """Binary ink (255) using background normalisation + adaptive threshold."""
    h = gray.shape[0]
    k = max(7, (max(gray.shape) // 60) | 1)  # wider than a pen stroke, so strokes are not absorbed
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((k, k), np.uint8)), 2 * k + 1)
    norm = cv2.divide(gray, bg, scale=255)
    block = max(15, (h // 25) | 1)
    ink = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 15)
    # fill the inside of thick strokes (adaptive thresholds alone can leave them hollow)
    _, solid = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if (solid > 0).mean() < 0.25:  # only trust Otsu when it found a sensible amount of ink
        ink = cv2.bitwise_or(ink, cv2.bitwise_and(solid, cv2.dilate(ink, np.ones((5, 5), np.uint8))))
    if remove_rules:
        w = gray.shape[1]
        horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 6), 1)))
        # margin lines, board frames, page edges: long vertical strokes are never handwriting
        vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 4))))
        ink = cv2.subtract(ink, cv2.bitwise_or(horiz, vert))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # salt noise
    return drop_border_clutter(ink)


def drop_border_clutter(ink: np.ndarray) -> np.ndarray:
    """Remove big blobs touching the image border (desk, frame, shadow, next page) - not writing."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    H, W = ink.shape
    m = max(2, int(0.01 * min(H, W)))
    out = ink.copy()
    for i in range(1, n):
        x, y, w, h, a = st[i]
        touches = x <= m or y <= m or x + w >= W - m or y + h >= H - m
        if touches and (h > 0.2 * H or w > 0.2 * W or a > 0.01 * H * W):
            out[lab == i] = 0
    return out


def estimate_skew(ink: np.ndarray, search: float = 20, step: float = 0.5) -> float:
    """Angle (degrees, positive = text rises to the right... in image coords) that maximises the
    variance of the horizontal projection profile, i.e. makes text lines horizontal."""
    small = resize_long(ink, 600)
    ys, xs = np.nonzero(small)
    if len(xs) < 50:
        return 0.0
    pts = np.stack([xs - small.shape[1] / 2, ys - small.shape[0] / 2], 1).astype(np.float32)
    best, best_a = -1.0, 0.0
    for a in np.arange(-search, search + 1e-9, step):
        t = np.deg2rad(a)
        y = pts[:, 0] * np.sin(t) + pts[:, 1] * np.cos(t)
        hist = np.bincount((y - y.min()).astype(np.int32))
        v = float(np.var(hist))
        if v > best:
            best, best_a = v, a
    return float(best_a)


def rotate(img: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=border)


def char_components(ink: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """(x, y, w, h, area) of connected components of plausible character size."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    H = ink.shape[0]
    out = []
    for x, y, w, h, area in stats[1:]:
        if area < 12 or h > H * 0.25 or w > ink.shape[1] * 0.5:
            continue
        out.append((int(x), int(y), int(w), int(h), int(area)))
    return out


MATHS_CHARS = set("0123456789+-−×÷=()/.x²³√%:<>")


def maths_symbol_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c in MATHS_CHARS for c in chars) / len(chars)


# ---------------------------------------------------------------------------------- main entry
def check_quality(src, cfg: dict | None = None, ocr_text: str | None = None) -> QualityReport:
    cfg = cfg or load_config()
    img = load_image(src)
    H0, W0 = img.shape[:2]
    gray0 = cv2.cvtColor(resize_long(img, cfg["work_size"]), cv2.COLOR_BGR2GRAY)
    issues: list[str] = []
    m: dict = {"width": W0, "height": H0}

    if min(H0, W0) < cfg["min_side_px"]:
        issues.append("low resolution")
    m["blur_var"] = round(blur_score(gray0), 1)
    if m["blur_var"] < cfg["blur_laplacian_var"]:
        issues.append("blurry")
    m["brightness"] = round(float(gray0.mean()), 1)
    if m["brightness"] < cfg["dark_mean"]:
        issues.append("too dark")

    quad = find_page(gray0, cfg["page_min_area"])
    m["page_found"] = quad is not None
    gray = warp_page(gray0, quad) if quad is not None else gray0
    ink = ink_mask(gray, cfg.get("remove_ruled_lines", True))
    skew = estimate_skew(ink, cfg["skew_search_deg"])
    m["skew_deg"] = round(skew, 1)
    if abs(skew) > cfg["max_skew_deg"]:
        issues.append("tilted")
    if abs(skew) >= 0.5:
        gray = rotate(gray, skew)
        ink = ink_mask(gray, cfg.get("remove_ruled_lines", True))

    # contrast = how much darker the ink is than the paper (robust on mostly-empty pages)
    on = ink > 0
    if on.sum() >= 50:
        m["contrast"] = round(float(np.median(gray[~on]) - np.median(gray[on])), 1)
    else:
        lo, hi = np.percentile(gray, [1, 99])
        m["contrast"] = round(float(hi - lo), 1)
    if m["contrast"] < cfg["min_contrast_range"]:
        issues.append("low contrast")
    if m["brightness"] > cfg["bright_mean"] and m["contrast"] < cfg["min_contrast_range"] * 1.5:
        issues.append("overexposed")

    ratio = float(on.mean())
    m["ink_ratio"] = round(ratio, 4)
    if ratio < cfg["ink_min_ratio"]:
        issues.append("blank page")
    elif ratio > cfg["ink_max_ratio"] and "too dark" not in issues:
        issues.append("too dark")

    b = max(3, int(0.02 * min(ink.shape)))
    border = np.concatenate([ink[:b].ravel(), ink[-b:].ravel(), ink[:, :b].ravel(), ink[:, -b:].ravel()])
    m["border_ink"] = round(float((border > 0).mean()), 4)
    if quad is None and m["border_ink"] > cfg["border_ink_ratio"]:
        issues.append("cropped")

    comps = char_components(ink)
    m["n_components"] = len(comps)
    if ocr_text is not None:
        m["maths_symbol_ratio"] = round(maths_symbol_ratio(ocr_text), 3)
        is_maths = m["maths_symbol_ratio"] >= cfg["maths_min_symbol_ratio"] and len(comps) >= 3
    else:
        is_maths = None if len(comps) >= cfg["maths_min_components"] else False
    if is_maths is False and "blank page" not in issues:
        issues.append("not maths")

    hard = {"blurry", "too dark", "blank page", "low resolution", "not maths"}
    valid = not (hard & set(issues))
    return QualityReport(valid=valid, is_maths_work=is_maths, issues=issues, metrics=m, gray=gray, ink=ink)


def numeric_density(text: str) -> float:
    """Share of tokens that look numeric (used by engine pipelines as a second maths signal)."""
    toks = re.findall(r"\S+", text)
    return sum(bool(re.search(r"\d", t)) for t in toks) / len(toks) if toks else 0.0
