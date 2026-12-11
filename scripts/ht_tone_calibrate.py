#!/usr/bin/env python3
"""ht_tone_calibrate.py — render-based skin-tone match for a head-template graft.

The graft's Face_SKIN baseColorFactor comes from UV-texel sampling of the
target's texture, but the target's RENDERED skin is ground truth (man3: the
sampled texel color was light peach while the rendered body is RGB
(111,80,62) — the graft rendered (241,164,121), a 2x too-bright sticker = the
"Halloween mask" look). Rendered color is linear in the factor, so iterating
    factor *= rendered(target face) / rendered(graft face)
converges in 1-2 steps. Both models are rendered through the SAME fixed
camera (app/examples/fourview front view — model-independent, unlike the
--closeup eye-bone aim, which is unreliable on drifted rigs), comparing the
median RGB of a centered face patch.

Usage:
  /usr/bin/python3 scripts/ht_tone_calibrate.py GRAFT.vrm --target TARGET.vrm
Exit 0 on success (file rewritten in place), 2 on render failure, 3 if the
patch measurement fails.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

AP = argparse.ArgumentParser()
AP.add_argument('graft')
AP.add_argument('--target', required=True, help='the ungrafted refined model')
AP.add_argument('--patch', type=int, default=200, help='center patch size, px')
AP.add_argument('--iters', type=int, default=2)
AP.add_argument('--tol', type=float, default=0.06,
                help='accept when max channel ratio error < this')
ARGS = AP.parse_args()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def render_face(model, outdir):
    os.makedirs(outdir, exist_ok=True)
    r = subprocess.run(['cargo', 'run', '--release', '-q', '-p', 'vtuber-rigging',
                        '--example', 'fourview', model, outdir],
                       capture_output=True, text=True,
                       cwd=os.environ.get('VTUBER_REPO', os.path.expanduser('~/git/vtuber-rigging')))
    png = os.path.join(outdir, 'front_-z.png')
    if r.returncode != 0 or not os.path.exists(png):
        log('fourview render failed for %s:\n%s' % (model, r.stderr[-400:]))
        sys.exit(2)
    return png


def face_median(png):
    im = np.asarray(Image.open(png).convert('RGBA'), np.float64)
    h, w, _ = im.shape
    c = ARGS.patch // 2
    patch = im[h // 2 - c:h // 2 + c, w // 2 - c:w // 2 + c]
    px = patch[:, :, :3][patch[:, :, 3] > 200]
    if len(px) < 100:
        log('patch has only %d opaque px' % len(px))
        sys.exit(3)
    return np.median(px, axis=0)


def load_glb(path):
    raw = open(path, 'rb').read()
    ln, _ = struct.unpack('<I4s', raw[12:20])
    J = json.loads(raw[20:20 + ln])
    bin_off = 20 + ln
    cl, ct = struct.unpack('<I4s', raw[bin_off:bin_off + 8])
    assert ct == b'BIN\x00'
    return J, raw[bin_off + 8:bin_off + 8 + cl]


def write_glb(path, J, BIN):
    json_bytes = json.dumps(J, separators=(',', ':')).encode()
    json_bytes += b' ' * ((4 - len(json_bytes) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(BIN)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(json_bytes), b'JSON'))
        f.write(json_bytes)
        f.write(struct.pack('<I4s', len(BIN), b'BIN\x00'))
        f.write(BIN)


skin_mat_idx = None
for i, m in enumerate(load_glb(ARGS.graft)[0]['materials']):
    nm = m.get('name', '')
    if 'Face' in nm and 'SKIN' in nm:
        skin_mat_idx = i   # the graft copy (later) wins if the target has one
if skin_mat_idx is None:
    log('no Face SKIN material found — nothing to calibrate')
    sys.exit(3)

tmp = tempfile.mkdtemp(prefix='ht_tone_')
t_png = render_face(ARGS.target, os.path.join(tmp, 'target'))
t_med = face_median(t_png)
log('rendered target face median: %s' % t_med.round(1))

for it in range(1, ARGS.iters + 1):
    g_png = render_face(ARGS.graft, os.path.join(tmp, 'graft%d' % it))
    g_med = face_median(g_png)
    ratio = t_med / np.maximum(g_med, 1e-6)
    err = float(np.abs(ratio - 1.0).max())
    log('iter %d: graft median %s, ratio %s (err %.3f)'
        % (it, g_med.round(1), ratio.round(3), err))
    if err < ARGS.tol:
        break

    J, BIN = load_glb(ARGS.graft)
    pbr = J['materials'][skin_mat_idx].setdefault('pbrMetallicRoughness', {})
    old = pbr.get('baseColorFactor', [1.0, 1.0, 1.0, 1.0])
    new = [float(np.clip(old[k] * ratio[k], 0.0, 4.0)) for k in range(3)] + [old[3]]
    pbr['baseColorFactor'] = new
    log('  Face_SKIN factor -> %s' % [round(x, 3) for x in new])
    write_glb(ARGS.graft, J, BIN)

log('calibrated %s' % ARGS.graft)
