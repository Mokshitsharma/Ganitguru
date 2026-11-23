"""Synthetic notebook-line renderer for OCR training.

Composes handwritten glyphs into a line image that mimics a phone photo of a notebook:
random size/baseline jitter, slant (shear), stroke thickness, spacing, superscripts, stacked
fractions (label 'n/d'), square roots, ruled lines, paper texture, ink colour, shadow gradient,
blur and JPEG artefacts. Returns (grey uint8 image of height H, label string).
"""
from __future__ import annotations

import random

import cv2
import numpy as np

from .glyphs import CHARS, GlyphBank

H = 32  # model input height


def random_expression(rng: random.Random) -> str:
    n = lambda lo=1, hi=99: str(rng.randint(lo, hi))  # noqa: E731
    small = lambda: str(rng.randint(1, 12))  # noqa: E731
    forms = [
        lambda: f"{n()}+{n()}={n(1, 199)}",
        lambda: f"{n(10, 9999)}-{n(1, 999)}={n(1, 9999)}",
        lambda: f"{n()}×{n(2, 12)}={n(1, 999)}",
        lambda: f"{n(10, 999)}÷{n(2, 12)}={n()}",
        lambda: f"{small()}/{small()}+{small()}/{small()}={n()}/{n()}",
        lambda: f"{n(1, 9)}x+{n()}={n()}",
        lambda: f"{n(1, 9)}x={n()}",
        lambda: f"x={n(-0, 99)}",
        lambda: f"({n()}+{n()})×{n(2, 9)}",
        lambda: f"√{n(1, 999)}={n()}",
        lambda: f"{n(1, 30)}²={n(1, 999)}",
        lambda: f"{n(1, 12)}³={n(1, 1999)}",
        lambda: f"{n(0, 9)}.{n(1, 99)}×{n(0, 9)}.{n(1, 9)}={n(0, 99)}.{n(1, 999)}",
        lambda: f"{n(1, 9999)}",
        lambda: f"{n()}-({n()}-{n()})",
        lambda: f"={n(1, 999)}/{n(1, 999)}",
    ]
    steps = [  # continuation lines as students write them under the question
        lambda: f"={n()}{rng.choice('+-×÷')}{n()}",
        lambda: f"={n(1, 9999)}",
        lambda: f"=-{n(1, 999)}",
        lambda: f"={small()}/{small()}{rng.choice('+-')}{small()}/{small()}",
        lambda: f"={n(1, 99)}/{n(1, 99)}",
        lambda: f"={n()}-(-{n()})",
        lambda: f"x={n(1, 99)}",
        lambda: f"x=-{n(1, 99)}",
        lambda: f"x={n(1, 99)}/{n(1, 9)}",
        lambda: f"{n(1, 9)}x={n(1, 199)}",
        lambda: f"{n(1, 99)}-(-{n(1, 99)})",
        lambda: f"{n()}-{n()}",
    ]
    return rng.choice(steps if rng.random() < 0.4 else forms)()


def _tokens(text: str) -> list[str]:
    """Split into render units; 'a/b' between digit groups may become a stacked fraction unit."""
    return list(text)


def render_line(bank: GlyphBank, rng: random.Random, text: str | None = None,
                stacked_frac_p: float = 0.35) -> tuple[np.ndarray, str]:
    """Training line: ink -> photo look -> resized to height H."""
    ink, label = render_ink(bank, rng, text, stacked_frac_p)
    img = _photo(ink, rng)
    h, w = img.shape
    img = cv2.resize(img, (max(8, round(w * H / h)), H), interpolation=cv2.INTER_AREA)
    return img, label


def render_ink(bank: GlyphBank, rng: random.Random, text: str | None = None,
               stacked_frac_p: float = 0.35) -> tuple[np.ndarray, str]:
    """Ink mask (uint8, 255 = ink) of one handwritten line at ~30-40 px digit height, and its label."""
    text = text or random_expression(rng)
    size = rng.randint(26, 40)  # digit height on a 64 px tall working canvas
    slant = rng.uniform(-0.25, 0.25)
    thick_k = rng.choice([0, 0, 1, 2])
    pieces: list[tuple[np.ndarray, int]] = []  # (ink image, y offset of top from baseline-top)
    label = []
    i = 0
    import re
    while i < len(text):
        m = re.match(r"(\d{1,3})/(\d{1,3})", text[i:])
        if m and rng.random() < stacked_frac_p and (i == 0 or not text[i - 1].isdigit()):
            num, den = m.group(1), m.group(2)
            fs = int(size * 0.7)
            top = _hcat([bank.glyph(c, rng, fs) for c in num], rng, fs)
            bot = _hcat([bank.glyph(c, rng, fs) for c in den], rng, fs)
            w = max(top.shape[1], bot.shape[1]) + rng.randint(2, 8)
            bar = np.zeros((max(2, fs // 8), w), np.uint8)
            bar[:, :] = 255
            g = np.vstack([_center(top, w), np.zeros((3, w), np.uint8), bar, np.zeros((3, w), np.uint8), _center(bot, w)])
            pieces.append((g, -int(g.shape[0] * 0.35)))
            label.append(f"{num}/{den}")
            i += len(m.group(0))
            continue
        ch = text[i]
        if ch in "²³":
            g = bank.glyph("2" if ch == "²" else "3", rng, int(size * 0.55))
            pieces.append((g, -int(size * 0.35)))
        elif ch == "√":
            g = bank.glyph("√", rng, int(size * 1.1))
            pieces.append((g, -int(size * 0.1)))
        elif ch in "-=+×÷":
            g = bank.glyph(ch, rng, int(size * 0.7))
            pieces.append((g, int(size * 0.5) - g.shape[0] // 2))
        elif ch == ".":
            g = bank.glyph(".", rng, int(size * 0.5))
            pieces.append((g, size - g.shape[0]))
        elif ch in "()":
            g = bank.glyph(ch, rng, int(size * 1.2))
            pieces.append((g, -int(size * 0.1)))
        elif ch == "x":
            g = bank.glyph("x", rng, size)
            pieces.append((g, size - g.shape[0]))
        else:
            g = bank.glyph(ch, rng, int(size * rng.uniform(0.88, 1.12)))
            pieces.append((g, size - g.shape[0] + rng.randint(-2, 2)))
        label.append(ch)
        i += 1
    canvas_h = 64 + size
    total_w = sum(p.shape[1] for p, _ in pieces) + len(pieces) * 14 + 40
    canvas = np.zeros((canvas_h + 40, total_w), np.uint8)
    x = rng.randint(4, 20)
    base_top = 20 + (canvas_h - size) // 2
    drift = rng.uniform(-0.04, 0.04)
    for g, dy in pieces:
        if thick_k:
            g = cv2.dilate(g, np.ones((thick_k + 1, thick_k + 1), np.uint8))
        y = int(base_top + dy + drift * x + rng.randint(-2, 2))
        y = max(0, min(canvas.shape[0] - g.shape[0], y))
        h, w = g.shape
        if x + w >= canvas.shape[1]:
            break
        canvas[y:y + h, x:x + w] = np.maximum(canvas[y:y + h, x:x + w], g)
        x += w + rng.randint(1, 12)
    canvas = canvas[:, : x + rng.randint(4, 20)]
    # slant (shear)
    hh, ww = canvas.shape
    M = np.float32([[1, slant, -slant * hh / 2], [0, 1, 0]])
    canvas = cv2.warpAffine(canvas, M, (ww, hh))
    ys = np.nonzero(canvas.any(1))[0]
    if len(ys):
        canvas = canvas[max(0, ys[0] - rng.randint(2, 8)): ys[-1] + rng.randint(2, 8)]
    return canvas, "".join(label)


def render_page(bank: GlyphBank, rng: random.Random, texts: list[str], scale: float = 1.6,
                size: tuple[int, int] = (900, 1200)) -> np.ndarray:
    """A whole notebook page (grey uint8) with the given handwritten lines, for end-to-end tests/demos."""
    Hh, Ww = size
    paper = np.full((Hh, Ww), 228, np.float32)
    for y in range(80, Hh, 70):
        paper[y:y + 2] -= 30  # ruled lines
    ink_all = np.zeros((Hh, Ww), np.float32)
    y = 110
    for t in texts:
        ink, _ = render_ink(bank, rng, t, stacked_frac_p=0)
        ink = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        h, w = ink.shape
        w = min(w, Ww - 100)
        ink_all[y:y + h, 70:70 + w] = np.maximum(ink_all[y:y + h, 70:70 + w], ink[:, :w] / 255.0)
        y += h + 40
        if y > Hh - 80:
            break
    img = paper * (1 - ink_all) + 35 * ink_all
    img += np.random.default_rng(0).normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _hcat(gs: list[np.ndarray], rng: random.Random, h: int) -> np.ndarray:
    gs = [cv2.resize(g, (max(2, g.shape[1]), h)) if g.shape[0] != h else g for g in gs]
    out = [gs[0]]
    for g in gs[1:]:
        out += [np.zeros((h, rng.randint(1, 5)), np.uint8), g]
    return np.hstack(out)


def _center(g: np.ndarray, w: int) -> np.ndarray:
    pad = w - g.shape[1]
    return np.pad(g, ((0, 0), (pad // 2, pad - pad // 2)))


def _photo(ink: np.ndarray, rng: random.Random) -> np.ndarray:
    """Ink mask -> grey photo of paper with ink."""
    h, w = ink.shape
    paper = rng.uniform(170, 250)
    img = np.full((h, w), paper, np.float32)
    img += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(1, 7), (h, w))
    if rng.random() < 0.5:  # ruled line
        y = int(h * rng.uniform(0.6, 0.95))
        img[y:y + 1] -= rng.uniform(20, 60)
    if rng.random() < 0.6:  # shadow gradient
        gx = np.linspace(rng.uniform(-40, 0), rng.uniform(-40, 0), w)[None, :]
        img += gx
    ink_level = rng.uniform(10, paper - 70)
    a = cv2.GaussianBlur(ink.astype(np.float32) / 255, (3, 3), 0) * rng.uniform(0.75, 1.0)
    img = img * (1 - a) + ink_level * a
    if rng.random() < 0.4:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 90)])
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return img


VOCAB = ["<blank>"] + CHARS
CHAR2ID = {c: i for i, c in enumerate(VOCAB)}


def encode_label(s: str) -> list[int]:
    return [CHAR2ID[c] for c in s]
