"""Glyph sources for the synthetic handwritten-maths line renderer.

* digits 0-9: EMNIST 'digits' (falls back to MNIST) - real handwriting from many writers
* letter x : EMNIST 'letters' class 24 (falls back to two crossing strokes)
* operators + - × ÷ = ( ) / . ² ³ √ : drawn as pen strokes with random jitter, so every sample
  looks hand-made (no fonts, no pretrained models)
Train and test glyph pools come from the datasets' own train/test splits (different writers).
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np

CHARS = list("0123456789+-×÷=()/.x²³√")
OPERATORS = set("+-×÷=()/.√")


class GlyphBank:
    def __init__(self, root: str | Path = "data/emnist", split: str = "train", max_per_class: int = 4000):
        self.digits: dict[str, list[np.ndarray]] = {str(d): [] for d in range(10)}
        self.xs: list[np.ndarray] = []
        cache = Path(root) / f"glyphs_{split}_{max_per_class}.npz"
        if cache.exists():
            z = np.load(cache)
            self.digits = {str(d): list(z[f"d{d}"]) for d in range(10)}
            self.xs = list(z["x"]) if len(z["x"]) else []
            self.source = str(z["source"])
            return
        self.source = self._load(Path(root), split == "train", max_per_class)
        np.savez_compressed(cache, source=self.source, x=np.array(self.xs if self.xs else np.zeros((0, 28, 28), np.uint8)),
                            **{f"d{d}": np.array(self.digits[str(d)]) for d in range(10)})

    def _load(self, root: Path, train: bool, cap: int) -> str:
        import torchvision
        src = "EMNIST"
        try:
            ds = torchvision.datasets.EMNIST(str(root), split="digits", train=train, download=False)
            transpose = True
        except Exception:  # noqa: BLE001 - EMNIST missing: use MNIST
            ds = torchvision.datasets.MNIST(str(root), train=train, download=False)
            transpose, src = False, "MNIST"
        data, targets = ds.data.numpy(), ds.targets.numpy()
        for d in range(10):
            idx = np.where(targets == d)[0][:cap]
            imgs = data[idx]
            self.digits[str(d)] = [im.T if transpose else im for im in imgs]
        try:
            lt = torchvision.datasets.EMNIST(str(root), split="letters", train=train, download=False)
            idx = np.where(lt.targets.numpy() == 24)[0][:cap]  # 1-based: a=1 ... x=24
            self.xs = [im.T for im in lt.data.numpy()[idx]]
        except Exception:  # noqa: BLE001
            self.xs = []
        return src

    # ------------------------------------------------------------------ glyph rendering
    def glyph(self, ch: str, rng: random.Random, size: int) -> np.ndarray:
        """Ink image (uint8, 255 = ink) of one character, roughly `size` px tall."""
        if ch.isdigit():
            g = _crop(rng.choice(self.digits[ch]))
            return _scale_h(g, size)
        if ch == "x":
            if self.xs and rng.random() < 0.8:
                return _scale_h(_crop(rng.choice(self.xs)), int(size * 0.65))
            return stroke_glyph("×", rng, int(size * 0.65))
        return stroke_glyph(ch, rng, size)


def _crop(im: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(im > 40)
    if len(xs) == 0:
        return im
    return im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _scale_h(im: np.ndarray, h: int) -> np.ndarray:
    h = max(4, h)
    w = max(2, round(im.shape[1] * h / max(1, im.shape[0])))
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)


def _pts(rng: random.Random, pts, size: int, jit: float = 0.06):
    return [(x * size + rng.gauss(0, jit * size), y * size + rng.gauss(0, jit * size)) for x, y in pts]


def _draw(strokes: list[list[tuple[float, float]]], w: float, h: float, thick: int) -> np.ndarray:
    pad = thick + 2
    canvas = np.zeros((int(h) + 2 * pad, int(w) + 2 * pad), np.uint8)
    for s in strokes:
        arr = np.array([[x + pad, y + pad] for x, y in s], np.int32)
        if len(arr) == 1:
            cv2.circle(canvas, tuple(arr[0]), max(1, thick), 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [arr], False, 255, thick, cv2.LINE_AA)
    return _crop(canvas) if canvas.any() else canvas


def stroke_glyph(ch: str, rng: random.Random, size: int) -> np.ndarray:
    """Hand-drawn style operator built from jittered strokes. Box is size x size."""
    s = size
    t = max(1, round(s / rng.uniform(9, 14)))
    if ch == "+":
        st = [_pts(rng, [(0.15, 0.5), (0.85, 0.5)], s), _pts(rng, [(0.5, 0.15), (0.5, 0.85)], s)]
    elif ch == "-":
        st = [_pts(rng, [(0.1, 0.5), (0.9, 0.5)], s)]
    elif ch == "×":
        st = [_pts(rng, [(0.2, 0.2), (0.8, 0.8)], s), _pts(rng, [(0.8, 0.2), (0.2, 0.8)], s)]
    elif ch == "÷":
        st = [_pts(rng, [(0.1, 0.5), (0.9, 0.5)], s), _pts(rng, [(0.5, 0.22)], s, 0.03), _pts(rng, [(0.5, 0.78)], s, 0.03)]
    elif ch == "=":
        st = [_pts(rng, [(0.1, 0.38), (0.9, 0.38)], s), _pts(rng, [(0.1, 0.62), (0.9, 0.62)], s)]
    elif ch in "()":
        a0, a1 = (100, 260) if ch == "(" else (-80, 80)
        cx = 0.75 if ch == "(" else 0.25
        st = [_pts(rng, [(cx + 0.45 * math.cos(math.radians(a)), 0.5 + 0.55 * math.sin(math.radians(a)))
                         for a in np.linspace(a0, a1, 9)], s, 0.02)]
        st[0] = [(x * 0.6, y) for x, y in st[0]]
    elif ch == "/":
        st = [_pts(rng, [(0.75, 0.0), (0.25, 1.0)], s)]
    elif ch == ".":
        st = [_pts(rng, [(0.5, 0.9)], s, 0.02)]
        t = max(2, t)
    elif ch == "√":
        st = [_pts(rng, [(0.0, 0.6), (0.15, 0.55), (0.35, 1.0), (0.6, 0.0), (1.0, 0.0)], s, 0.03)]
    else:
        raise ValueError(f"no stroke glyph for {ch!r}")
    g = _draw(st, s, s, t)
    if ch == ".":  # keep the dot low: pad above so it sits on the baseline
        g = np.vstack([np.zeros((int(s * 0.8), g.shape[1]), np.uint8), g])
    if ch in "-=+×÷":  # operators float at mid height: pad top and bottom
        padv = max(0, (int(s * 0.8) - g.shape[0]) // 2)
        g = np.pad(g, ((padv, padv), (0, 0)))
    return g
