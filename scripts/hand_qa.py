#!/usr/bin/env python3
"""hand_qa.py — advisory check that a stage-1 image separates the fingers.

Single-view generators cannot invent digits that touch in the source image.
This measures the two lateral hand blobs in a plain-background, arms-out
still: it counts separated occupied runs across the distal part of each hand.
It is deliberately conservative — busy backgrounds or non-horizontal arms
return UNCERTAIN/SKIP rather than a verdict.

Usage:
  python3 scripts/hand_qa.py IMAGE [--strict]
Exit: 0 = advisory only (or separated), 1 = --strict and a high-confidence
fused hand was found. Metrics print to STDERR as HANDQA lines.
"""
import argparse
import sys

import numpy as np
from PIL import Image

AP = argparse.ArgumentParser()
AP.add_argument("image")
AP.add_argument("--strict", action="store_true")
A = AP.parse_args()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


try:
    im = Image.open(A.image).convert("RGB")
except Exception as e:
    log("HANDQA cannot read image: %s" % e)
    sys.exit(2)

a = np.asarray(im, dtype=np.float64)
H, W = a.shape[:2]
border = np.concatenate([
    a[:40].reshape(-1, 3), a[-40:].reshape(-1, 3),
    a[:, :40].reshape(-1, 3), a[:, -40:].reshape(-1, 3),
])
bg = np.median(border, axis=0)
dist_bg = np.linalg.norm(a - bg, axis=2)
plain = float((dist_bg < 20.0).mean()) > 0.55
mask = dist_bg > 45.0
log("HANDQA size=%dx%d plain_bg=%s bg=%s bg_fraction=%.3f" %
    (W, H, plain, bg.astype(int).tolist(), (dist_bg < 20.0).mean()))

if not plain:
    log("HANDQA VERDICT=UNCERTAIN (busy background; hand mask not separable)")
    sys.exit(0)

band_y = np.arange(H)
band = (band_y > 0.22 * H) & (band_y < 0.68 * H)
cols = np.where(mask[band].any(axis=0))[0]
if len(cols) < 2:
    log("HANDQA VERDICT=UNCERTAIN (no figure in arm band)")
    sys.exit(0)
left_x, right_x = int(cols.min()), int(cols.max())
if left_x > 0.05 * W or right_x < 0.95 * W:
    log("HANDQA VERDICT=UNCERTAIN (arms not near frame edges: %d..%d of %d; "
        "expected a T-pose with fingers visible)" % (left_x, right_x, W))
    sys.exit(0)

verdicts = []
for side, x0, x1 in (("left", left_x, left_x + int(0.16 * W)),
                     ("right", right_x - int(0.16 * W), right_x)):
    x0, x1 = max(0, x0), min(W, x1)
    crop = mask[np.ix_(np.where(band)[0], np.arange(x0, x1))]
    occ = crop.any(axis=1)
    rows = np.where(occ)[0]
    if len(rows) < 8:
        log("HANDQA %s VERDICT=UNCERTAIN (no hand blob)" % side)
        verdicts.append("UNCERTAIN")
        continue
    lo, hi = int(rows.min()), int(rows.max())
    cut = max(lo, hi - int(0.35 * (hi - lo)))
    prof = crop[cut:hi + 1].any(axis=1)
    runs = []
    start = None
    for i, v in enumerate(prof):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(prof) - 1))
    runs = [r for r in runs if r[1] - r[0] >= 2]
    gaps = [runs[i + 1][0] - runs[i][1] - 1 for i in range(len(runs) - 1)]
    separated = len(runs) >= 2 and gaps and min(gaps) >= 3
    verdict = "SEPARATED" if separated else "FUSED"
    log("HANDQA %s runs=%d gaps=%s min_gap=%s VERDICT=%s" %
        (side, len(runs), gaps, min(gaps) if gaps else None, verdict))
    verdicts.append(verdict)

if "FUSED" in verdicts and A.strict:
    log("HANDQA FAIL: fingers fused in the source image; regenerate with "
        "splayed fingers / palms toward camera before image->3D")
    sys.exit(1)
log("HANDQA VERDICT=" + ("FUSED" if "FUSED" in verdicts else
                         ("SEPARATED" if "SEPARATED" in verdicts else "UNCERTAIN")))
sys.exit(0)
