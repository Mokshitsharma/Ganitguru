"""Page -> lines -> words -> characters, from a binary ink mask (projection profiles + connected
components). Used by the handwriting rater and by OCR line segmentation."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Char:
    x: int
    y: int
    w: int
    h: int
    area: int

    @property
    def bottom(self) -> int:
        return self.y + self.h


@dataclass
class Line:
    y0: int
    y1: int
    x0: int
    x1: int
    chars: list[Char] = field(default_factory=list)
    words: list[tuple[int, int]] = field(default_factory=list)  # (x_start, x_end)

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end indices of True runs in a 1-D boolean array."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def find_lines(ink: np.ndarray, min_gap_frac: float = 0.25) -> list[tuple[int, int]]:
    """Text line bands from the horizontal projection profile."""
    prof = (ink > 0).sum(1).astype(np.float32)
    if prof.max() == 0:
        return []
    k = max(3, ink.shape[0] // 200)
    prof = np.convolve(prof, np.ones(k) / k, mode="same")
    on = prof > max(1.0, 0.04 * prof.max())
    bands = _runs(on)
    if not bands:
        return []
    heights = np.array([b - a for a, b in bands])
    med = float(np.median(heights)) if len(heights) else 0
    merged: list[list[int]] = []
    for a, b in bands:  # merge bands split by small gaps (e.g. superscripts, '=' strokes)
        if merged and a - merged[-1][1] < min_gap_frac * med:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= max(4, 0.3 * med)]


def components(ink: np.ndarray) -> list[Char]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    return [Char(int(x), int(y), int(w), int(h), int(a)) for x, y, w, h, a in stats[1:] if a >= 8]


def segment(ink: np.ndarray) -> list[Line]:
    lines: list[Line] = []
    for y0, y1 in find_lines(ink):
        band = ink[y0:y1]
        cols = (band > 0).any(0)
        xs = np.where(cols)[0]
        if len(xs) == 0:
            continue
        ln = Line(y0, y1, int(xs[0]), int(xs[-1]) + 1)
        ln.chars = [Char(c.x, c.y + y0, c.w, c.h, c.area) for c in components(band)
                    if c.h >= 0.15 * (y1 - y0) or c.area >= 20]
        ln.chars.sort(key=lambda c: c.x)
        # words: gaps in the column profile wider than a fraction of the line height
        gaps = _runs(~cols[ln.x0:ln.x1])
        thr = max(3, 0.45 * ln.height)
        start = ln.x0
        for a, b in gaps:
            if b - a >= thr:
                ln.words.append((start, ln.x0 + a))
                start = ln.x0 + b
        ln.words.append((start, ln.x1))
        if ln.chars:
            lines.append(ln)
    return lines


def line_crops(gray: np.ndarray, ink: np.ndarray, pad: int = 4) -> list[tuple[np.ndarray, Line]]:
    """Grey crops of each text line (for OCR)."""
    out = []
    for ln in segment(ink):
        for a, b in column_spans(ln):
            y0, y1 = max(0, ln.y0 - pad), min(gray.shape[0], ln.y1 + pad)
            x0, x1 = max(0, a - pad), min(gray.shape[1], b + pad)
            out.append((gray[y0:y1, x0:x1], Line(ln.y0, ln.y1, a, b, [c for c in ln.chars if a <= c.x < b])))
    return out


def column_spans(ln: Line, gap_factor: float = 2.5) -> list[tuple[int, int]]:
    """Split a text line at gaps much wider than the line height (separate columns or sums)."""
    if not ln.words:
        return [(ln.x0, ln.x1)]
    spans = [list(ln.words[0])]
    for a, b in ln.words[1:]:
        if a - spans[-1][1] > gap_factor * ln.height:
            spans.append([a, b])
        else:
            spans[-1][1] = b
    return [(a, b) for a, b in spans]
