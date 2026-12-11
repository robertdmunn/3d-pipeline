#!/usr/bin/env python3
"""image_qa.py — stage-0 guard: is the SOURCE IMAGE sharp enough to condition
the image->3D stage on?

Every stage-1 defect class measured on mage/man traces to a property of the
generated still (docs/rigging-automation-recommendations.md, "Image-generation
guidance"): soft focus smears the thin features (eye band, mouth line, pupils)
that the texture projection must survive — the same mechanism behind face_qa's
mouth/eyes failures, but detectable BEFORE the image->3D GPU run is spent.
This guard is the cheapest possible gate: it runs on the still, in milliseconds,
with no renderer.

Gates (each measured, thresholds calibrated 2026-11-25 on this repo's known-
good stage-1 sources — assets/man.png 257, man3.png 268 (1088², cel style),
tests/fixtures/man_smiling.jpg 118, hand_crop.jpg 202, pose_test.jpg 3102 —
against Gaussian-blurred variants of the same content, where sigma=2 already
collapses the metric to 3-15 and sigma>=4 to <=3.6):

  sharpness    Laplacian variance of the grayscale at canonical scale
               (longest side <=1024). Floor 25.0: ~5x below the weakest
               known-good source, ~2x above the sigma=2 blur level.
  resolution   min side >= 512 px (Trellis-2 conditioning scale).
  figure       edge-density row profile: the figure must span >=55% of the
               frame height (full body; intact sources measure 96-98%) and
               stay >=0.5% clear of the top/bottom edges (a feet-cropped
               image measures 0.2% margin). Skipped (not failed) when the
               profile saturates — busy photographic backgrounds cannot
               separate the figure; generated stage-1 stills (plain
               background per stage-1 rule 2) separate cleanly.
  exposure     mean luma 40..220 and luma std >=15 (known-good 74-186 /
               48-68): catches washed-out or black generations.

Usage:  python3 scripts/image_qa.py IMAGE.png
Exit:   0 = usable, 1 = regenerate the source image, 2 = cannot analyze.
Metrics print to STDERR as IMGQA lines (trace_gen parses them).
"""
import argparse
import sys

import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

AP = argparse.ArgumentParser()
AP.add_argument('image')
ARGS = AP.parse_args()

SHARPNESS_FLOOR = 25.0
MIN_SIDE = 512
FIG_H_MIN = 0.55
EDGE_MARGIN = 0.005
LUMA_LO, LUMA_HI = 40.0, 220.0
LUMA_STD_MIN = 15.0

FAILS = []


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fail(name, msg):
    FAILS.append('%s: %s' % (name, msg))


try:
    im = Image.open(ARGS.image).convert('RGB')
except Exception as e:
    log('IMGQA cannot read image: %s' % e)
    sys.exit(2)

W, H = im.size
if min(W, H) < MIN_SIDE:
    fail('resolution', '%dx%d below the %dpx conditioning floor' % (W, H, MIN_SIDE))
log('IMGQA resolution %dx%d (floor %d)' % (W, H, MIN_SIDE))

# canonical scale: longest side down to 1024 (never upscale — small images
# are already caught by the resolution gate)
g = im.convert('L')
s = 1024 / max(g.size)
if s < 1:
    g = g.resize((round(g.size[0] * s), round(g.size[1] * s)),
                 Image.Resampling.LANCZOS)
a = np.asarray(g, np.float64)
Ha, Wa = a.shape

# ---- sharpness: Laplacian variance (no-reference blur metric) -------------
k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float64)
lap = (sliding_window_view(a, (3, 3)) * k).sum(axis=(-1, -2))
lv = float(lap.var())
log('IMGQA sharpness lap_var=%.1f floor=%.1f (calibrated on man/man3/man_smiling)' % (lv, SHARPNESS_FLOOR))
if lv < SHARPNESS_FLOOR:
    fail('sharpness', 'lap_var %.1f < %.1f — soft focus smears the eye band / '
         'mouth line / pupils before the 3D projection can keep them '
         '(regenerate the still, stage-1 rules 3/3b/3c)' % (lv, SHARPNESS_FLOOR))

# ---- figure span via edge-density profile (plain-background stills) -------
prof_rows = (np.abs(lap) > 30).sum(1)
rows = np.nonzero(prof_rows >= 6)[0]
if len(rows) == 0:
    log('IMGQA figure: no edge structure at all — near-flat image')
elif ((rows.max() - rows.min()) >= 0.99 * Ha
      and (rows.min() == 0 or rows.max() >= Ha - 1)):
    # edge density covers the whole frame: a busy/photographic background
    # (or an edge-to-edge over-zoom, itself a stage-1 rule-2 violation).
    # Indistinguishable here — skip the figure gates rather than mislabel.
    log('IMGQA figure: not separable (edge profile covers the whole frame — '
        'busy background?) — figure gates skipped (stage-1 rule 2 wants a '
        'plain background)')
else:
    top = rows.min() / Ha
    bot = (Ha - 1 - rows.max()) / Ha
    fig_h = (rows.max() - rows.min()) / Ha
    log('IMGQA figure fig_h=%.0f%% top_margin=%.1f%% bot_margin=%.1f%% '
        '(intact sources: 96-98%% span, 1-3%% margins)' % (fig_h * 100, top * 100, bot * 100))
    if fig_h < FIG_H_MIN:
        fail('figure', 'figure spans only %.0f%% of the frame height — '
             'not a full-body conditioning image (stage-1 rule 2)' % (fig_h * 100))
    if min(top, bot) < EDGE_MARGIN:
        fail('figure', 'figure touches the frame edge (top %.1f%% / bottom %.1f%% '
             'margin) — a cut-off limb reconstructs as fused mush '
             '(stage-1 rule 6)' % (top * 100, bot * 100))

# ---- exposure --------------------------------------------------------------
luma = float(a.mean())
lstd = float(a.std())
log('IMGQA exposure luma=%.1f std=%.1f (gate %.0f..%.0f, std>=%.0f)'
    % (luma, lstd, LUMA_LO, LUMA_HI, LUMA_STD_MIN))
if not (LUMA_LO <= luma <= LUMA_HI):
    fail('exposure', 'mean luma %.1f outside %.0f..%.0f — washed-out or black '
         'generation' % (luma, LUMA_LO, LUMA_HI))
if lstd < LUMA_STD_MIN:
    fail('exposure', 'luma std %.1f < %.0f — near-flat image, no legible '
         'features' % (lstd, LUMA_STD_MIN))

if FAILS:
    for s in FAILS:
        log('IMGQA FAIL ' + s)
    log('IMAGE QA FAIL: regenerate the source image per '
        'docs/rigging-automation-recommendations.md stage-1 rules before '
        'spending the image->3D run')
    sys.exit(1)
log('IMAGE QA PASS')
