"""CRNN for handwritten maths lines: CNN feature extractor -> BiLSTM -> per-column classes, CTC.
Trained from scratch (random init). Input: (B, 1, 32, W) grey in [-1, 1]; output T = W/4 steps."""
from __future__ import annotations

import torch
import torch.nn as nn


def _cbr(i, o, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, p, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            _cbr(1, 64), nn.MaxPool2d(2, 2),                 # 16 x W/2
            _cbr(64, 128), nn.MaxPool2d(2, 2),               # 8 x W/4
            _cbr(128, 256), _cbr(256, 256), nn.MaxPool2d((2, 1), (2, 1)),  # 4 x W/4
            _cbr(256, 384), _cbr(384, 384), nn.MaxPool2d((2, 1), (2, 1)),  # 2 x W/4
            _cbr(384, 384, k=(2, 3), p=(0, 1)),              # 1 x W/4
            nn.Dropout2d(0.1),
        )
        self.rnn = nn.LSTM(384, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).squeeze(2).transpose(1, 2)  # (B, T, C)
        y, _ = self.rnn(f)
        return self.fc(y)  # (B, T, n_classes) logits

    @staticmethod
    def out_len(w: int) -> int:
        return w // 4


def greedy_decode(logits: torch.Tensor, vocab: list[str]) -> list[tuple[str, float]]:
    """Best-path CTC decoding with a mean max-probability confidence per line."""
    probs = logits.softmax(-1)
    conf, ids = probs.max(-1)
    out = []
    for row, cf in zip(ids.tolist(), conf):
        s, prev = [], 0
        for t in row:
            if t != prev and t != 0:
                s.append(vocab[t])
            prev = t
        out.append(("".join(s), float(cf.mean())))
    return out
