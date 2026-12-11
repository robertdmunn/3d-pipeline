#!/usr/bin/env python3
"""ht_gate.py — QA gates for a head-template graft (pipeline stage 3c).

Gates (each measured, each with a named defect class behind it):

  GEOMETRY (direct GLB probe, no render — deterministic):
    eye-visibility   the iris prim must be the frontmost layer over its own
                     disc (the coplanar-sclera defect: blank/rolled eyes)
    mouth-closed     the skin/lip prim must be frontmost over the mouth
                     (the interior-through-lips defect: gasping mouth)

  RENDER (pixel tier, through the real renderer):
    one-face         exactly one symmetric pair of sclera blobs in the rest
                     closeup (duplicate features = misattached graft)
    expression-diff  blink/joy/a must move pixels (dead morphs = binds lost
                     in the rebuild) and blink must localize to the eye band
    tone-match       graft face median vs the target's rendered face median
                     (the sticker defect: UV-texel tint vs rendered truth)

Usage:
  /usr/bin/python3 scripts/ht_gate.py GRAFT.vrm --target TARGET.vrm
Exit 0 = all gates pass; 1 = any gate fails (messages name each failure).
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
AP.add_argument('--target', default=None,
                help='ungrafted model for the tone gate (recommended)')
AP.add_argument('--vtuber', default=os.environ.get('VTUBER', os.path.expanduser('~/git/vtuber-rigging/target/debug/vtuber')))
AP.add_argument('--min-blink', type=int, default=300)
AP.add_argument('--min-joy', type=int, default=2000)
AP.add_argument('--min-a', type=int, default=800)
ARGS = AP.parse_args()

FAILS = []
LOGS = []


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fail(name, msg):
    FAILS.append('%s: %s' % (name, msg))


# ------------------------------------------------------------- geometry ----
def load_glb(path):
    raw = open(path, 'rb').read()
    ln, _ = struct.unpack('<I4s', raw[12:20])
    J = json.loads(raw[20:20 + ln])
    bin_off = 20 + ln
    cl, ct = struct.unpack('<I4s', raw[bin_off:bin_off + 8])
    assert ct == b'BIN\x00'
    return J, raw[bin_off + 8:bin_off + 8 + cl]


MAG = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
DT = {5126: np.dtype('<f4'), 5125: np.dtype('<u4'),
      5123: np.dtype('<u2'), 5121: np.dtype('<u1')}


def acc(J, BIN, a):
    bv = J['bufferViews'][a['bufferView']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    dt, n = DT[a['componentType']], MAG[a['type']]
    return np.frombuffer(BIN[off:off + a['count'] * dt.itemsize * n], dt).reshape(a['count'], n)


def bary(P, tri2d):
    v0 = tri2d[1] - tri2d[0]; v1 = tri2d[2] - tri2d[0]; v2 = P - tri2d[0]
    d00 = v0 @ v0; d01 = v0 @ v1; d11 = v1 @ v1
    d20 = v2 @ v0; d21 = v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-20:
        return None
    u = (d11 * d20 - d01 * d21) / den
    v = (d00 * d21 - d01 * d20) / den
    return u, v, 1 - u - v


def frontmost_grid(J, BIN, mesh, prims_by_role, center, radius, nx=7, ny=5):
    """Which role's tris are nearest-camera over a grid around `center`?"""
    tris_by_role = {}
    base_pa = J['meshes'][mesh]['primitives'][0]['attributes']['POSITION']
    for role, pi in prims_by_role.items():
        idx = acc(J, BIN, J['accessors'][pi['indices']]).reshape(-1)
        pa = pi['attributes']['POSITION']
        ppos = acc(J, BIN, J['accessors'][pa if pa != base_pa else base_pa]).astype(np.float64)
        tris_by_role[role] = ppos[idx].reshape(-1, 3, 3)
    wins = {r: 0 for r in tris_by_role}
    n = 0
    for dx in np.linspace(-radius, radius, nx):
        for dy in np.linspace(-radius * 0.8, radius * 0.8, ny):
            P = np.array([center[0] + dx, center[1] + dy])
            best_z, best_r = 1e9, None
            for role, tris in tris_by_role.items():
                for tri in tris:
                    if tri[:, 0].min() > P[0] or tri[:, 0].max() < P[0]:
                        continue
                    if tri[:, 1].min() > P[1] or tri[:, 1].max() < P[1]:
                        continue
                    bc = bary(P, tri[:, :2])
                    if bc is None or min(bc) < -1e-9:
                        continue
                    z = float((tri[:, 2] * np.array(bc)).sum())
                    if z < best_z:   # camera looks +Z: smaller z is nearer
                        best_z, best_r = z, role
            if best_r is not None:
                wins[best_r] += 1
                n += 1
    return wins, n


def geometry_gates():
    J, BIN = load_glb(ARGS.graft)
    # graft mesh = the one whose prims carry morph targets AND >1 prim
    gmi = None
    for mi, m in enumerate(J['meshes']):
        if len(m['primitives']) >= 7 and m['primitives'][0].get('targets'):
            gmi = mi
    if gmi is None:
        fail('geometry', 'no graft mesh (>=7 prims with targets) found')
        return
    prims = J['meshes'][gmi]['primitives']
    roles = {}
    for pi, p in enumerate(prims):
        nm = J['materials'][p['material']].get('name', '')
        if 'EyeIris' in nm:
            roles['iris'] = pi
        elif 'FaceMouth' in nm:
            roles['mouth'] = pi
        elif '_SKIN' in nm:
            roles['skin'] = pi
        elif 'EyeWhite' in nm:
            roles['white'] = pi
    if not {'iris', 'mouth', 'skin'} <= set(roles):
        fail('geometry', 'graft prims missing iris/mouth/skin: %s' % roles)
        return

    pos = acc(J, BIN, J['accessors'][prims[0]['attributes']['POSITION']]).astype(np.float64)
    # eye gate: iris disc
    iidx = acc(J, BIN, J['accessors'][prims[roles['iris']]['indices']]).reshape(-1)
    iv = pos[np.unique(iidx)]
    total_ok = 0
    for sx in (-1, 1):
        e = iv[iv[:, 0] * sx > 0]
        if not len(e):
            continue
        c = e.mean(0)
        wins, n = frontmost_grid(J, BIN, gmi, {r: prims[i] for r, i in roles.items()}, c, 0.009)
        iris_frac = wins.get('iris', 0) / max(n, 1)
        LOGS.append('eye %s: iris frontmost %d/%d (%.0f%%)'
                    % ('L' if sx < 0 else 'R', wins.get('iris', 0), n, iris_frac * 100))
        if iris_frac < 0.75:
            fail('eye-visibility', 'iris frontmost only %.0f%% over its own disc '
                 '(sclera/eyelid covering it — coplanar-sclera defect)' % (iris_frac * 100))
        else:
            total_ok += 1
    if total_ok < 2:
        fail('eye-visibility', 'could not probe both eye discs')

    # mouth gate: skin/lips frontmost over the mouth interior
    mi = acc(J, BIN, J['accessors'][prims[roles['mouth']]['indices']]).reshape(-1)
    mc = pos[np.unique(mi)].mean(0)
    wins, n = frontmost_grid(J, BIN, gmi, {r: prims[i] for r, i in roles.items()}, mc[:2], 0.012)
    skin_frac = wins.get('skin', 0) / max(n, 1)
    LOGS.append('mouth: lips frontmost %d/%d (%.0f%%)'
                % (wins.get('skin', 0), n, skin_frac * 100))
    if skin_frac < 0.85:
        fail('mouth-closed', 'lips frontmost only %.0f%% over the mouth — the '
             'teeth/tongue interior renders through (open-mouth defect)' % (skin_frac * 100))


# -------------------------------------------------------------- renders ----
def render(expr, out):
    cmd = [ARGS.vtuber, 'head', ARGS.graft, '--closeup', '--closeup-zoom', '0.75',
           '--out', out]
    if expr:
        cmd += ['--expr', expr]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        log('render failed (expr=%s):\n%s' % (expr, r.stderr[-300:]))
        return None
    return out


def render_gates():
    tmp = tempfile.mkdtemp(prefix='ht_gate_')
    imgs = {}
    for tag in (None, 'blink', 'joy', 'a'):
        out = os.path.join(tmp, '%s.png' % (tag or 'rest'))
        if render(tag, out) is None:
            fail('render', 'could not render %s' % (tag or 'rest'))
            return
        imgs[tag or 'rest'] = np.asarray(Image.open(out).convert('RGB'), np.int16)
    rest = imgs['rest']
    H, W = rest.shape[:2]

    # one-face: sclera blobs
    r, g, b = rest[:, :, 0], rest[:, :, 1], rest[:, :, 2]
    sclera = (r > 200) & (g > 200) & (b > 200)
    from scipy import ndimage
    lab, nlab = ndimage.label(sclera)
    sizes = np.bincount(lab.ravel())[1:] if nlab else np.array([])
    big = (np.nonzero(sizes > 0.0005 * H * W)[0] + 1) if nlab else []
    LOGS.append('sclera blobs: %d (sizes %s)' % (len(big), sizes[big - 1].tolist() if len(big) else []))
    if len(big) < 2:
        fail('one-face', 'fewer than 2 sclera blobs — eyes not legible')
    elif len(big) > 4:
        fail('one-face', '%d sclera blobs — duplicate/misattached face features' % len(big))
    else:
        # the two largest must be a left/right symmetric pair
        order = np.argsort(-sizes[big - 1])[:2]
        cents = ndimage.center_of_mass(sclera, lab, big[order])
        (y0, x0), (y1, x1) = cents
        if abs(x0 - x1) < 0.15 * W and abs(y0 - y1) > 0.10 * H:
            fail('one-face', 'the two largest sclera blobs stack vertically '
                 '(not a left/right eye pair)')
        elif abs((x0 + x1) / 2 - W / 2) > 0.2 * W:
            fail('one-face', 'eye pair center off-frame middle (%.2f vs %.2f)'
                 % ((x0 + x1) / 2, W / 2))

    # expression diffs
    def diff(tag):
        d = (np.abs(rest - imgs[tag]).sum(2) > 30)
        return d

    for tag, mn in (('blink', ARGS.min_blink), ('joy', ARGS.min_joy), ('a', ARGS.min_a)):
        d = diff(tag)
        n = int(d.sum())
        LOGS.append('expr %s: %d px diff' % (tag, n))
        if n < mn:
            fail('expression-diff', '%s moves only %d px (min %d) — morph binds '
                 'lost or dead' % (tag, n, mn))
    # blink localization: must not reach the mouth band
    d = diff('blink')
    if d.any():
        rows = np.nonzero(d.any(1))[0]
        LOGS.append('blink rows %d..%d of %d' % (rows.min(), rows.max(), H))
        if rows.max() > 0.88 * H:
            fail('blink-localization', 'blink diff reaches the mouth band '
                 '(rows to %d of %d)' % (rows.max(), H))

    # tone match vs target (fourview camera: model-independent, unlike the
    # --closeup eye-bone aim which lands on hair on drifted rigs)
    if ARGS.target:
        from PIL import Image as _Image
        tmp2 = tempfile.mkdtemp(prefix='ht_gate_tone_')
        meds = {}
        for tag, model in (('graft', ARGS.graft), ('target', ARGS.target)):
            od = os.path.join(tmp2, tag)
            r = subprocess.run(['cargo', 'run', '--release', '-q', '-p',
                                'vtuber-rigging', '--example', 'fourview',
                                model, od], capture_output=True, text=True)
            png = os.path.join(od, 'front_-z.png')
            if r.returncode != 0 or not os.path.exists(png):
                log('tone render failed for %s:\n%s' % (model, r.stderr[-300:]))
                continue
            im = np.asarray(_Image.open(png).convert('RGB'), np.float64)
            h, w, _ = im.shape
            c = 100
            px = im[h // 2 - c:h // 2 + c, w // 2 - c:w // 2 + c].reshape(-1, 3)
            meds[tag] = np.median(px, 0)
        if 'graft' in meds and 'target' in meds:
            off = float(np.abs(meds['graft'] / np.maximum(meds['target'], 1) - 1).max())
            LOGS.append('tone: graft %s vs target %s (max off %.0f%%)'
                        % (meds['graft'].round(0).tolist(),
                           meds['target'].round(0).tolist(), off * 100))
            if off > 0.12:
                fail('tone-match', 'graft face %.0f%% off the target skin tone '
                     '(sticker look) — run scripts/ht_tone_calibrate.py' % (off * 100))


geometry_gates()
render_gates()
for s in LOGS:
    log('GATE ' + s)
if FAILS:
    for s in FAILS:
        log('GATE FAIL ' + s)
    sys.exit(1)
log('HT-GATE PASS')
