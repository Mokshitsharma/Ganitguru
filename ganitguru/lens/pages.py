"""Step 1: PDF scans -> one PNG per notebook page.

Each PDF page holds one photo of the notebook on a white A4 sheet. The photo's area is rendered at the
configured dpi (200 by default). From `spread_from_pdf_page` on, a photo shows two notebook pages; it is split at the
binding (the darkest column band near the middle) into a left (L) and right (R) page. Page 1, and any portrait
photo (e.g. 5_01 scan 12), is a single page (F).

Page keys look like "5_01-s02L": student 5_01, scan (PDF page) 2, left half. The printed notebook page number is
read during extraction and becomes the page ID used as evidence; the key stays as the link to the image.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import DATA, load_config

PAGES_DIR = DATA / "pages"
MANIFEST = PAGES_DIR / "manifest.json"


def find_gutter(gray: np.ndarray, band: tuple[float, float] = (0.40, 0.60)) -> int:
    """x of the binding: the darkest smoothed column inside the central band; the middle if there is no clear one."""
    h, w = gray.shape
    lo, hi = int(w * band[0]), int(w * band[1])
    core = gray[int(h * 0.1):int(h * 0.9), lo:hi].astype(np.float32)
    col = core.mean(axis=0)
    k = max(3, w // 200)
    smooth = np.convolve(col, np.ones(k) / k, mode="same")
    x = int(np.argmin(smooth[k:-k]) + k)
    if smooth.mean() - smooth[x] < 8:  # no visible shadow: fall back to the centre
        return w // 2
    return lo + x


def _photo_clip(page):
    import pymupdf
    rects = []
    for img in page.get_images(full=True):
        rects.extend(page.get_image_rects(img[0]))
    if not rects:
        return page.rect
    r = pymupdf.Rect(rects[0])
    for x in rects[1:]:
        r |= x
    return r & page.rect


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_all(cfg: dict | None = None, out_dir: Path = PAGES_DIR) -> list[dict]:
    import cv2
    import pymupdf
    cfg = cfg or load_config()
    pc = cfg["pages"]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for pdf_name, sid in cfg["students"].items():
        doc = pymupdf.open(DATA / pdf_name)
        for i, page in enumerate(doc, 1):
            pix = page.get_pixmap(dpi=pc["dpi"], clip=_photo_clip(page))
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
            scan_path = out_dir / f"{sid}-s{i:02d}-scan.png"
            cv2.imwrite(str(scan_path), bgr)
            landscape = bgr.shape[1] > bgr.shape[0] * 1.1   # a single portrait page is never split
            if i >= pc["spread_from_pdf_page"] and landscape:
                x = find_gutter(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), tuple(pc["gutter_search"]))
                halves = [("L", bgr[:, :x]), ("R", bgr[:, x:])]
            else:
                x, halves = None, [("F", bgr)]
            for side, part in halves:
                key = f"{sid}-s{i:02d}{side}"
                p = out_dir / f"{key}.png"
                cv2.imwrite(str(p), part)
                manifest.append({"key": key, "student": sid, "pdf": pdf_name, "scan": i, "side": side,
                                 "gutter_x": x, "width": part.shape[1], "height": part.shape[0],
                                 "path": str(p.relative_to(DATA.parents[1])).replace("\\", "/"), "sha256": sha256(p)})
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8") if out_dir == PAGES_DIR else None
    return manifest


def load_manifest() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))
