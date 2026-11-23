"""Synthetic notebook pages for vision tests."""
import random

import cv2
import numpy as np

LINES = ["3/4 + 5/6 = 9/12 + 10/12", "= 19/12", "2x + 3 = 11", "2x = 8", "x = 4", "12 x 7 = 84"]


def page(messy: bool = False, seed: int = 0, w: int = 1400, h: int = 1000, skew: float = 0.0) -> np.ndarray:
    rng = random.Random(seed)
    img = np.full((h, w), 235, np.uint8)
    for y in range(80, h, 60):  # ruled lines
        cv2.line(img, (0, y), (w, y), 200, 1)
    y = 120
    for text in LINES:
        x = 60 + (rng.randint(-40, 60) if messy else 0)
        for ch in text:
            scale = rng.uniform(0.9, 2.0) if messy else 1.3
            dy = rng.randint(-14, 14) if messy else 0
            th = rng.choice([1, 2, 4]) if messy else 2
            cv2.putText(img, ch, (x, y + dy), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, scale, 20, th, cv2.LINE_AA)
            x += int((22 if ch != " " else 18) * scale) + (rng.randint(-6, 14) if messy else 2)
        if messy and rng.random() < 0.5:  # scratch-out
            cx = rng.randint(200, 900)
            for _ in range(25):
                cv2.line(img, (cx + rng.randint(0, 60), y - rng.randint(0, 35)), (cx + rng.randint(0, 60), y), 25, 3)
        y += 120
    if skew:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=235)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
