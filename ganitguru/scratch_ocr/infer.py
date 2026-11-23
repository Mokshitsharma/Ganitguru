"""Read a notebook page: line segmentation (vision.segment) + CRNN per line.

    python -m ganitguru.scratch_ocr.infer path/to/photo.jpg
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import CRNN, greedy_decode
from .render import H

DEFAULT_CKPT = Path(__file__).resolve().parents[2] / "checkpoints" / "ocr" / "best.pt"


@dataclass
class OCRLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the working image


class OCRModel:
    def __init__(self, ckpt: str | Path = DEFAULT_CKPT, device: str = "cpu"):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.vocab = ck["vocab"]
        self.model = CRNN(len(self.vocab))
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def read_lines(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        ts = []
        for g in crops:
            h, w = g.shape
            g = cv2.resize(g, (max(8, round(w * H / max(h, 1))), H), interpolation=cv2.INTER_AREA)[:, :1024]
            ts.append(torch.from_numpy(g.astype(np.float32) / 127.5 - 1.0)[None])
        W = (max(t.shape[-1] for t in ts) + 3) // 4 * 4
        x = torch.stack([torch.nn.functional.pad(t, (0, W - t.shape[-1]), value=float(t[0, :, -2:].mean())) for t in ts])
        return greedy_decode(self.model(x.to(self.device)), self.vocab)

    def read_page(self, gray: np.ndarray, ink: np.ndarray) -> list[OCRLine]:
        from ganitguru.vision.segment import line_crops
        crops = line_crops(gray, ink)
        res = self.read_lines([c for c, _ in crops])
        return [OCRLine(t, c, (ln.x0, ln.y0, ln.x1, ln.y1)) for (t, c), (_, ln) in zip(res, crops)]


def main():
    from ganitguru.vision.quality import check_quality
    q = check_quality(sys.argv[1])
    print("quality:", q.as_schema(), q.metrics)
    for ln in OCRModel().read_page(q.gray, q.ink):
        print(f"{ln.confidence:.2f}  {ln.text}")


if __name__ == "__main__":
    main()
