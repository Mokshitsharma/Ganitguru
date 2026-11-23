"""Score OCR checkpoints on one shared synthetic test set (EMNIST test writers, current renderer).

    python scripts/ocr_compare.py checkpoints/ocr_v1/best.pt checkpoints/ocr_v2/best.pt
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ganitguru.scratch_ocr.model import CRNN  # noqa: E402
from ganitguru.scratch_ocr.render import VOCAB  # noqa: E402
from ganitguru.scratch_ocr.train import evaluate, fixed_set  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
test = fixed_set("test", 3000, seed=2024)
out = {}
for p in sys.argv[1:]:
    m = CRNN(len(VOCAB)).to(dev)
    m.load_state_dict(torch.load(p, map_location=dev, weights_only=False)["model"])
    out[p] = evaluate(m, test, dev)
print(json.dumps(out))
