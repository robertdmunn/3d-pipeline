#!/usr/bin/env python3
"""face_qa.py — sculpture/stage-1 intake QA: is the FACE TEXTURE actually painted?

Every face feature downstream (blink morphs, visemes, gaze) needs the source
image->3D pass to have projected legible features onto the face. Measured
failure (man.vrm, 2026-09-28): the Trellis/Pixel3d projection painted brows
and sclera but dropped the thin mouth line and the pupil detail — every
viseme morph we generate moves verts through a region the texture leaves
blank skin, so the puppet "speaks with no mouth" no matter how good the rig
is. This is a stage-1 defect; the cheapest fix is at IMAGE GENERATION time,
and the earliest automatic detection is here, before rigging wastes a
GPU run on an unriggable face.

Method (render-pixel tier only — the standing lesson that UV-atlas sampling
and rest-pose vision reads are unreliable): render a face closeup through the
app's real renderer, localize the eye rows by sclera (pale) pixels, then
compare the mouth band's texture variance to the cheek/forehead control
bands. A painted mouth (lips or mouth line) raises the mouth-band color
variance well above bare-skin bands.

Usage:  python3 scripts/face_qa.py MODEL.vrm [--vtuber target/debug/vtuber]
Exit:   0 = face legible, 2 = render empty/failed (renderer or aim defect —
        NOT a texture verdict), 3 = mouth missing (pipeline continues, warns),
        4 = eyes missing (stage-1 retry recommended).

Measured limitations (2026-11-25, seed-corpus capture):
  - The band verdicts assume the FACE dominates the frame. Renders where
    dark armor/hair fills the lower frame (cyborg closeup: dark_frac 0.8-1.0
    below row ~456) or where the mouth falls outside the crop (fem/masc_vroid
    closeup ends below the nose) yield unreliable mouth verdicts.
  - Raw-sculpture VRMs (man/man2/man3) render ZERO opaque pixels through
    `vtuber head --closeup` (head-aim failure) — exit 2, chased separately.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

AP = argparse.ArgumentParser()
AP.add_argument('model')
AP.add_argument('--vtuber', default=os.environ.get('VTUBER', os.path.expanduser('~/git/vtuber-rigging/target/debug/vtuber')))
AP.add_argument('--zoom', type=float, default=0.9)
ARGS = AP.parse_args()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


tmp = tempfile.mkdtemp(prefix='face_qa_')
out = os.path.join(tmp, 'face.png')
r = subprocess.run([ARGS.vtuber, 'head', ARGS.model, '--closeup',
                    '--closeup-zoom', str(ARGS.zoom), '--out', out],
                   capture_output=True, text=True)
if r.returncode != 0 or not os.path.exists(out):
    log('render failed:\n' + r.stderr[-500:])
    sys.exit(2)
im = np.asarray(Image.open(out).convert('RGBA')).astype(np.int16)
alpha = im[:, :, 3] > 200
rgb = im[:, :, :3]
r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
lum = rgb.sum(2) / 3.0

# ---- empty-render guard -----------------------------------------------------
# The vtuber closeup can produce a frame with no figure at all (raw-sculpture
# VRMs whose head aim fails render zero opaque pixels — measured 2026-11-25 on
# man/man2/man3). That is a RENDER failure, not a face-texture verdict.
if int(alpha.sum()) < 50000:
    log('RENDER EMPTY/NEAR-EMPTY — the vtuber closeup produced no figure; '
        'this is a renderer/aim failure, not a face-texture verdict')
    sys.exit(2)

# ---- eyeish: relative to the frame's own statistics -------------------------
# The old absolute test (pale lum>110 / saturated / dark<60) breaks on bright
# renders: the renderer's warm-white BACKGROUND (250,235,222) is pale and
# low-saturation, so it matched "eyeish" and flooded every band (measured on
# fem_vroid: eyeish frac 0.96, all bands rejected -> spurious exit 4). Eyes
# are instead the DARK-AGAINST-TYPICAL or SATURATED structures of the frame:
# markedly darker than the opaque 25th-percentile luminance, or high-sat.
lum_op = lum[alpha]
dark_cut = float(np.percentile(lum_op, 25)) - 20
sat = rgb.max(2) - rgb.min(2)
eyeish = alpha & ((lum < dark_cut) | (sat > 90))
H_img, W_img = eyeish.shape
band_h = max(24, W_img // 32)
best = None
for lo in range(0, H_img - band_h, band_h // 2):
    band = eyeish[lo:lo + band_h, :]
    total = int(alpha[lo:lo + band_h, :].sum())
    if total < 500:
        continue
    n = int(band.sum())
    frac = n / total
    if not (0.04 < frac < 0.40):
        continue
    cols = np.nonzero(band.any(0))[0]
    if len(cols) < 20:
        continue
    cx = float(cols.mean())
    xl = cols[cols < cx - W_img * 0.02]
    xr = cols[cols > cx + W_img * 0.02]
    if len(xl) < 8 or len(xr) < 8:
        continue
    # symmetry: the two clusters' column spans should mirror around cx
    spread = min(cx - xl.max(), xr.min() - cx)
    size_bal = min(len(xl), len(xr)) / max(len(xl), len(xr))
    score = size_bal * (1.0 if 0 < spread < W_img * 0.15 else 0.3)
    if best is None or score > best[0]:
        best = (score, (lo, lo + band_h))
eyes_ok = best is not None and best[0] > 0.5
eye_band = best[1] if best is not None and eyes_ok else None

# ---- mouth: band BELOW the eyes, variance vs control skin bands ------------
def band_stats(lo, hi):
    m = alpha[lo:hi, :]
    if m.sum() < 200:
        return None
    cols = rgb[lo:hi, :][m]
    sat = cols.max(1) - cols.min(1)
    dark = (cols.sum(1) / 3.0 < 90)
    return dict(std=float(cols.std()), sat=float(sat.mean()),
                dark=float(dark.mean()), n=int(m.sum()))


verdict_exit = 0
msg = f"{ARGS.model}: eyes {'FOUND' if eyes_ok else 'MISSING'}"
if eye_band:
    log(msg + f" (rows {eye_band[0]}..{eye_band[1]})")
    lo, hi = eye_band
    mouth_lo = min(im.shape[0] - 2, hi + int(0.045 * im.shape[0]))
    mouth_hi = min(im.shape[0] - 2, hi + int(0.160 * im.shape[0]))
    # controls: same-width bands above the brows (forehead) — bare skin
    fb_lo = max(2, lo - int(0.12 * im.shape[0]))
    fb_hi = max(fb_lo + 4, lo - int(0.05 * im.shape[0]))
    mb = band_stats(mouth_lo, mouth_hi)
    fb = band_stats(fb_lo, fb_hi)
    log(f"  mouth band rows {mouth_lo}..{mouth_hi}: {mb}")
    log(f"  forehead control             : {fb}")
    painted = None
    if mb and fb:
        # a painted mouth adds either dark linework (dark fraction) or
        # lip-pigment saturation clearly above the skin control
        painted = (mb['dark'] > fb['dark'] + 0.10 or
                   mb['sat'] > fb['sat'] * 1.45 + 8)
        log(f"  mouth texture: {'PAINTED' if painted else 'BLANK SKIN'}")
    if not eyes_ok:
        verdict_exit = 4
    elif painted is False:
        verdict_exit = 3
else:
    log("")
    verdict_exit = 4

if verdict_exit == 0:
    log('FACE QA PASS')
elif verdict_exit == 3:
    log('FACE QA WARN: no mouth painted in the sculpture texture — viseme '
        'morphs will be invisible. Fix at stage 1: strengthen the mouth in '
        'the source image (see docs/rigging-automation-recommendations.md, '
        '"Image-generation guidance" rule 3b).')
else:
    log('FACE QA FAIL: eyes not legible in the render — regenerate the '
        'sculpture from a clearer source image.')
sys.exit(verdict_exit)
