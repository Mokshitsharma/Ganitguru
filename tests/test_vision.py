"""Image quality checks, handwriting rater, calibration, and OCR building blocks."""
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from _synth_pages import page  # noqa: E402

from ganitguru.vision.handwriting import SUBSCORES, make_feedback, rate  # noqa: E402

pytestmark = pytest.mark.vision  # whole module: parked while ENABLE_VISION=false
from ganitguru.vision.quality import check_quality, load_config  # noqa: E402
from ganitguru.vision.segment import segment  # noqa: E402


def test_clean_page_is_valid():
    q = check_quality(page())
    assert q.valid and q.issues == [], (q.issues, q.metrics)
    assert set(q.as_schema()) == {"valid", "is_maths_work", "issues"}


@pytest.mark.parametrize("name,img,issue", [
    ("blur", cv2.GaussianBlur(page(), (31, 31), 0), "blurry"),
    ("dark", (page() * 0.2).astype(np.uint8), "too dark"),
    ("blank", np.full((900, 1200, 3), 235, np.uint8), "blank page"),
    ("small", cv2.resize(page(), (300, 214)), "low resolution"),
])
def test_bad_images_flagged(name, img, issue):
    q = check_quality(img)
    assert issue in q.issues and not q.valid, (name, q.issues)


@pytest.mark.parametrize("angle", [-8, -3, 4, 9])
def test_skew_detected_and_corrected(angle):
    q = check_quality(page(skew=angle))
    assert abs(q.metrics["skew_deg"] - angle) <= 1.0, q.metrics["skew_deg"]
    assert len(segment(q.ink)) == 6  # deskewed page splits into the 6 written lines


def test_thresholds_are_configurable():
    q = check_quality(page(), cfg=load_config(blur_laplacian_var=10_000))
    assert "blurry" in q.issues


def test_maths_heuristic_uses_ocr_text():
    assert check_quality(page(), ocr_text="3/4 + 5/6 = 19/12").is_maths_work is True
    assert check_quality(page(), ocr_text="Dear diary, today we went").is_maths_work is False


def test_neat_beats_messy():
    neat = [rate(check_quality(page(False, s)).ink).score_10 for s in range(3)]
    messy = [rate(check_quality(page(True, s)).ink).score_10 for s in range(3)]
    assert min(neat) > max(messy), (neat, messy)


def test_handwriting_schema_and_feedback():
    r = rate(check_quality(page(True, 2)).ink)
    d = r.as_schema()
    assert set(d) == {"score_10", "feedback", *SUBSCORES}
    assert all(0 <= d[k] <= 10 for k in SUBSCORES)
    assert len(r.feedback) > 20
    weakest = min(r.sub, key=r.sub.get)
    from ganitguru.vision.handwriting import FEEDBACK
    assert FEEDBACK["en"][weakest] in r.feedback
    assert "लिख" in make_feedback(r.sub, "hi") or "अंक" in make_feedback(r.sub, "hi")


def test_blank_handwriting_is_unreliable():
    r = rate(np.zeros((500, 500), np.uint8))
    assert not r.reliable and r.score_10 == 0


def test_calibration_runs(tmp_path):
    from ganitguru.vision import calibrate
    rows = []
    for i in range(12):
        messy = i % 2 == 1
        p = tmp_path / f"s{i}.png"
        cv2.imwrite(str(p), page(messy, i))
        rows.append({"image": p.name, "score": 4 if messy else 9})
    with open(tmp_path / "scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "score"])
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "w.yaml"
    calibrate.main(["--csv", str(tmp_path / "scores.csv"), "--out", str(out), "--force"])
    import yaml
    cfg = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert cfg["fitted_on"]["sheets"] == 12
    assert all(v >= 0 for v in cfg["weights"].values())


# ------------------------------------------------------------------ OCR pieces
def test_ocr_model_shapes_and_decode():
    from ganitguru.scratch_ocr.model import CRNN, greedy_decode
    from ganitguru.scratch_ocr.render import VOCAB
    m = CRNN(len(VOCAB)).eval()
    out = m(torch.zeros(2, 1, 32, 128))
    assert out.shape == (2, 32, len(VOCAB))
    logits = torch.full((1, 6, len(VOCAB)), -10.0)
    for t, c in enumerate([1, 1, 0, 1, 2, 0]):  # '0','0',blank,'0','1',blank -> "001"
        logits[0, t, c] = 10
    assert greedy_decode(logits, VOCAB)[0][0] == "001"


def test_edit_distance():
    from ganitguru.scratch_ocr.train import edit_distance
    assert edit_distance("3/4+5", "3/4+5") == 0
    assert edit_distance("3/4+5", "3/4-5") == 1
    assert edit_distance("", "12") == 2


def test_renderer_labels_in_vocab():
    from ganitguru.scratch_ocr.glyphs import GlyphBank
    from ganitguru.scratch_ocr.render import CHAR2ID, H, render_line
    bank = GlyphBank(split="test")
    rng = random.Random(0)
    for _ in range(30):
        img, lab = render_line(bank, rng)
        assert img.shape[0] == H and img.dtype == np.uint8
        assert lab and all(c in CHAR2ID for c in lab), lab
