#!/usr/bin/env python3
"""unirig_conform_mixamo.py — conform a boneless sculpture's UniRig prediction
to the 3d-pipeline Mixamo 63-bone hierarchy (Hips..HeadTop_End + 20 finger
chains per hand) and write a skinned GLB.

Companion to scripts/auto_rig.py --rig-method unirig. This is the boneless
path for sculptures that carry no source skeleton (pixal3d raw meshes), which
scripts that expect a source skin (e.g. the vtuber unirig_conform.py,
VRM0-targeted) cannot run on.

Pipeline:
  1. import the source GLB (transforms applied, bpy z-up frame)
  2. fit frames (vertex-cloud NN fits, no source skeleton required):
       orig -> extract (axis permutation + signs, uniform scale, normals
              disambiguate the x-flip on near-symmetric meshes)
       extract -> pred   (predictor centers/normalizes the extract mesh)
       pred -> skin      (anisotropic bbox scale+translation, no mirror)
  3. structural skeleton derivation on the prediction topology (spine chain,
     arm attach fork, finger fans, leg chains — z-up frame)
  4. map prediction joints to the orig frame; label sides by orig-frame
     subtree mean x (+x = anatomical left, image-right convention)
  5. name mapping to Mixamo (spine chain folded onto Hips/Spine/Spine1/
     Spine2/Neck/Head; finger fans -> Hand{Thumb,Index,Middle,Ring,Pinky}
     1..4 with extrapolated tip phalanges; legs -> UpLeg/Leg/Foot/ToeBase)
  6. measured-anatomy snaps in the orig frame (crotch-gap hips, foot
     clusters, ankle-crotch knee, neck half-width line, crown) — no-ops
     when the prediction already agrees
  7. learned skin weights transferred by 1-NN from the 32768 skin-stage
     points onto the source mesh; folded onto Mixamo columns; leg chains
     spliced with measured Gaussian tubes; degenerate 3-node arm chains get
     the elbow chord-split + rebuilt elbow; top-4 renormalized
  8. T-pose normalisation (limbs aimed horizontal, deformation baked,
     re-bound) unless --skip-tpose; straighten_limbs unless --skip-straighten
  9. GLB export (y-up, skins, bones)

Usage (Blender headless):
  blender -b --python scripts/unirig_conform_mixamo.py -- \
      --src assets/rigged/<name>-cleaned.glb --example <name> \
      --unirig ~/git/third-party/UniRig \
      --out assets/imported/<name>-unirig.glb [--skip-tpose] [--skip-straighten]

Prints an @@JSON@@ line with the run summary for the auto_rig report.
"""
import argparse
import importlib.util
import itertools
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ── args ────────────────────────────────────────────────────────────────────
def arg(name, default=None):
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    for i, tok in enumerate(argv):
        if tok == f"--{name}":
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                return argv[i + 1]
            return "1"
        if tok.startswith(f"--{name}="):
            return tok.split("=", 1)[1]
    return default

def flag(name):
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    return f"--{name}" in argv


_src_arg = arg("src")
if not _src_arg:
    raise SystemExit("missing --src")
SRC = os.path.abspath(os.path.expanduser(_src_arg))
EXAMPLE = arg("example") or os.path.splitext(os.path.basename(SRC))[0]
UNIRIG = os.path.abspath(os.path.expanduser(arg("unirig", "~/git/third-party/UniRig")))
PRED_DIR = os.path.abspath(os.path.expanduser(
    arg("pred-dir", os.path.join(UNIRIG, "tmp", "predictions", EXAMPLE))))
RAW_NPZ = os.path.abspath(os.path.expanduser(
    arg("raw", os.path.join(UNIRIG, "tmp", "examples", EXAMPLE, "raw_data.npz"))))
OUT = os.path.abspath(os.path.expanduser(arg("out", "conform-out.glb")))
SKIP_TPOSE = flag("skip-tpose")
SKIP_STRAIGHTEN = flag("skip-straighten")
SKIP_SNAPS = flag("skip-snaps")

if not SRC or not os.path.exists(SRC):
    raise SystemExit(f"missing --src {SRC}")
for p in (PRED_DIR, RAW_NPZ):
    if not os.path.exists(p):
        raise SystemExit(f"missing UniRig predictions: {p} "
                         f"(run extract + remote infer first)")

# build-canonical helpers (tpose_normalise, straighten_limbs, bind)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "build_canonical", os.path.join(ROOT, "scripts", "build-canonical.py"))
if spec is None or spec.loader is None:
    raise SystemExit("cannot load build-canonical.py")
BC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BC)

# ── load source mesh ────────────────────────────────────────────────────────
before = set(bpy.context.scene.objects)
bpy.ops.import_scene.gltf(filepath=SRC)
new = [o for o in bpy.context.scene.objects if o not in before]
meshes = [o for o in new if o.type == "MESH"]
if not meshes:
    raise SystemExit("no mesh in source GLB")
src_meshes = sorted(meshes, key=lambda o: len(o.data.vertices), reverse=True)
main = src_meshes[0]
# apply object transforms so all math is world-frame metres
for o in new:
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

npos = len(main.data.vertices)
pos = np.empty((npos, 3), dtype=np.float64)
main.data.vertices.foreach_get("co", pos.ravel())
nrm = np.empty((npos, 3), dtype=np.float64)
main.data.vertices.foreach_get("normal", nrm.ravel())
H = float(pos[:, 2].max() - pos[:, 2].min())          # bpy z-up: height = z
zlo = float(pos[:, 2].min())
log(f"source: {os.path.basename(SRC)} verts {npos} meshes {len(src_meshes)} height {H:.3f}")

# ── load UniRig outputs ─────────────────────────────────────────────────────
raw = np.load(RAW_NPZ, allow_pickle=True)
VE = raw["vertices"].astype(np.float64)
NE = raw["vertex_normals"].astype(np.float64)
skel = np.load(os.path.join(PRED_DIR, "predict_skeleton.npz"), allow_pickle=True)
skin = np.load(os.path.join(PRED_DIR, "predict_skin.npz"), allow_pickle=True)
JP = skel["joints"].astype(np.float64)          # pred frame (z-up)
PAR = [None if p is None else int(p) for p in skel["parents"]]
VP = skel["vertices"].astype(np.float64)        # predictor mesh (z-up)
NP_ = len(JP)
WS = skin["skin"].astype(np.float64)            # 32768 x N bones
VS = skin["vertices"].astype(np.float64)        # skin-stage points
JS = skin["joints"].astype(np.float64)          # skin-frame joints
log(f"unirig: {NP_} bones, extract {VE.shape[0]} verts, skin pts {VS.shape[0]}")

from scipy.spatial import cKDTree  # noqa: E402

# ── frame fit: orig -> extract (boneless: vertex clouds, no joint pairs) ───
print("[conform] fitting orig->extract frame", file=sys.stderr)
samp = np.random.RandomState(0).choice(npos, min(1500, npos), replace=False)
best = None
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        M = np.zeros((3, 3))
        for k in range(3):
            M[k, perm[k]] = signs[k]
        A = pos @ M.T
        As = A.max(0) - A.min(0)
        Vs = VE.max(0) - VE.min(0)
        ratios = [Vs[k] / As[k] for k in range(3) if As[k] > 1e-9]
        s = float(np.median(ratios)) if ratios else 0.0
        if s <= 0.05:
            continue
        t = VE.mean(0) - s * A.mean(0)
        score = float(np.median(
            cKDTree(VE).query(s * A[samp] + t, k=1)[0]))
        if best is None or score < best[0]:
            best = (score, M.copy(), s, t)
assert best is not None, "no valid orig->extract fit"
j_res, M_oe, s_oe, t_oe = best
log(f"orig->extract: median residual {j_res:.4f} (scale {s_oe:.5f})")
# x-flip ambiguity check: a near-symmetric mesh cannot decide the sign;
# disambiguate with vertex normals on the largest front patch
flip_fix = None
for flip in (False, True):
    Mx = M_oe.copy()
    if flip:
        Mx[0, :] *= -1
    for axis_val, sgn in (("front+", 1), ("front-", -1)):
        nrm_axis = nrm[:, 1] * sgn                 # canonical facing = -Y (bpy)
        i = np.where(nrm_axis > 0.75)[0]
        if len(i) < 50:
            continue
        sel = np.random.RandomState(0).choice(i, min(400, len(i)), replace=False)
        Qf = pos[sel] @ (Mx * s_oe).T + t_oe
        d_f, nn_f = cKDTree(VE).query(Qf, k=1)
        dots = np.einsum("ij,ij->i", nrm[sel] @ (Mx * s_oe).T, NE[nn_f])
        score = float(np.median(dots))
        log(f"  normals check flip={flip} {axis_val}: median dot {score:+.3f}")
        if flip_fix is None or abs(score) > flip_fix[0]:
            flip_fix = (abs(score), flip, score)
if flip_fix and flip_fix[1] and flip_fix[2] < 0:
    M_oe = M_oe.copy()
    M_oe[0, :] *= -1
    A = pos @ M_oe.T
    ratios = [(VE.max(0) - VE.min(0))[k] / (A.max(0) - A.min(0))[k]
              for k in range(3) if (A.max(0) - A.min(0))[k] > 1e-9]
    s_oe = float(np.median(ratios))
    t_oe = VE.mean(0) - s_oe * A.mean(0)
    j_res = float(np.median(cKDTree(VE).query(
        s_oe * pos[samp] @ M_oe.T + t_oe, k=1)[0]))
    log(f"orig->extract AFTER flip fix: residual {j_res:.4f} (scale {s_oe:.5f})")
M_oe_s = M_oe * s_oe
INV_OE = np.linalg.inv(M_oe_s)


def to_extract(P):
    P = np.asarray(P, dtype=np.float64)
    return P @ M_oe_s.T + t_oe


def from_extract(P):
    return (np.asarray(P, dtype=np.float64) - t_oe) @ INV_OE.T


d_v, _ = cKDTree(VE).query(to_extract(pos[samp]), k=1)
log(f"orig->extract VERTEX check: median NN {np.median(d_v):.4f} "
    f"p99 {np.percentile(d_v, 99):.4f}")
assert np.median(d_v) < 0.02, "orig->extract vertex mapping failed"

# ── frame fit: extract -> pred ──────────────────────────────────────────────
print("[conform] fitting extract->pred frame", file=sys.stderr)
if VP.shape == VE.shape:
    d = VP - VE
    spread = d.std(0).max()
    if spread < 0.05:
        s_ep, t_ep = 1.0, d.mean(0)
        d_chk, _ = cKDTree(VP).query(VE + t_ep, k=1)
        log(f"extract->pred: translation {np.round(t_ep, 4)} (shape match, "
            f"spread {spread:.2e}, NN med {np.median(d_chk):.5f})")
        assert np.median(d_chk) < 0.01, "extract->pred mean translation failed"
    else:
        VP_spans = VP.max(0) - VP.min(0)
        VE_spans = VE.max(0) - VE.min(0)
        s_ep = float(np.median(VP_spans[VP_spans > 0] / VE_spans[VE_spans > 0]))
        t_ep = VP.mean(0) - s_ep * VE.mean(0)
        d_chk, _ = cKDTree(VP).query(VE * s_ep + t_ep, k=1)
        log(f"extract->pred: scale {s_ep:.4f} translation {np.round(t_ep, 4)} "
            f"(NN med {np.median(d_chk):.5f})")
        assert np.median(d_chk) < 0.05, "extract->pred scale fit failed"
else:
    VP_spans = VP.max(0) - VP.min(0)
    VE_spans = VE.max(0) - VE.min(0)
    s_ep = float(np.median(VP_spans[VP_spans > 0] / VE_spans[VE_spans > 0]))
    t_ep = VP.mean(0) - s_ep * VE.mean(0)
    d_chk, _ = cKDTree(VP).query(VE * s_ep + t_ep, k=1)
    log(f"extract->pred: scale {s_ep:.4f} translation {np.round(t_ep, 4)} "
        f"(NN med {np.median(d_chk):.5f})")
    assert np.median(d_chk) < 0.05, "extract->pred scale fit failed"


def to_pred(P):
    return to_extract(P) * s_ep + t_ep


def from_pred(P):
    return from_extract((np.asarray(P, dtype=np.float64) - t_ep) / s_ep)


d_vp, _ = cKDTree(VP).query(to_pred(pos[samp]), k=1)
log(f"extract->pred VERTEX check: median NN {np.median(d_vp):.5f} "
    f"p99 {np.percentile(d_vp, 99):.5f}")

# ── frame fit: pred -> skin (anisotropic bbox scale+translation, no mirror) ──
s_ps = (JS.max(0) - JS.min(0)) / np.maximum(JP.max(0) - JP.min(0), 1e-9)
t_ps = JS.mean(0) - JP.mean(0) * s_ps
res = np.linalg.norm(JP * s_ps + t_ps - JS, axis=1)
s_flip = s_ps * np.array([-1, 1, 1])
t_flip = JS.mean(0) - (JP * np.array([-1, 1, 1])).mean(0) * s_flip
res_flip = np.linalg.norm(JP * s_flip + t_flip - JS, axis=1)
log(f"pred->skin: scale {np.round(s_ps, 4)} residual med {np.median(res):.4f} "
    f"(mirror {np.median(res_flip):.4f})")
assert np.median(res) <= np.median(res_flip), "pred->skin mirror fits better"


def to_skin(P):
    return to_pred(P) * s_ps + t_ps


def from_skin(P):
    return from_pred((np.asarray(P, dtype=np.float64) - t_ps) / s_ps)


# joint positions in the ORIGINAL frame (bpy z-up)
JA = np.stack([from_pred(JP[i]) for i in range(NP_)])
VS_orig = np.stack([from_skin(VS[i]) for i in range(len(VS))])

# ── structural skeleton derivation (pred frame, z-up) ───────────────────────
print("[conform] deriving skeleton topology", file=sys.stderr)
KIDS = {i: [] for i in range(NP_)}
for i, p in enumerate(PAR):
    if p is not None and p >= 0:
        KIDS[int(p)].append(i)
roots_ = [i for i in range(NP_) if PAR[i] is None]
assert len(roots_) == 1, f"expected 1 skeleton root, got {roots_}"

_SUB = {}


def subtree(i):
    if i not in _SUB:
        acc, stack = set(), [i]
        while stack:
            n = stack.pop()
            acc.add(n)
            stack.extend(KIDS[n])
        _SUB[i] = acc
    return _SUB[i]


def xw(i):
    xs = [JP[d][0] for d in subtree(i)]
    return max(xs) - min(xs)


def xc(i):
    xs = [JP[d][0] for d in subtree(i)]
    return 0.5 * (max(xs) + min(xs))


def zmax(i):
    return max(JP[d][2] for d in subtree(i))


def zmin(i):
    return min(JP[d][2] for d in subtree(i))


WIDE, NARROW, DOWN, UP = 0.10, 0.06, 0.05, 0.03
spine_chain = [roots_[0]]
while True:
    cur = spine_chain[-1]
    cands = [c for c in KIDS[cur]
             if zmax(c) > JP[cur][2] + UP and abs(xc(c)) < NARROW]
    if not cands:
        break
    spine_chain.append(max(cands, key=zmax))
assert len(spine_chain) >= 4, f"spine chain too short: {spine_chain}"
chain_set = set(spine_chain)

# arm attach: descend through the unique both-signs child
fork = roots_[0]
while True:
    both = [c for c in KIDS[fork]
            if min(JP[d][0] for d in subtree(c)) < -0.03
            and max(JP[d][0] for d in subtree(c)) > 0.03]
    if len(both) != 1:
        break
    fork = both[0]
arm_attach = fork
starts = [c for c in KIDS[fork]
          if xw(c) >= WIDE
          and (min(JP[d][0] for d in subtree(c)) > -0.03
               or max(JP[d][0] for d in subtree(c)) < 0.03)]
assert len(starts) == 2, f"expected 2 arm chains off fork {fork}, got {starts}"


def arm_parts(root):
    path = [root]
    while KIDS[path[-1]] and len(KIDS[path[-1]]) < 2:
        path.append(max(KIDS[path[-1]], key=lambda c: abs(JP[c][0])))
    while len(path) > 1 and abs(JP[path[0]][0]) < 0.02:
        path = path[1:]
    wrist_i = next((k for k, n in enumerate(path) if len(KIDS[n]) >= 2),
                   len(path) - 1)
    hand = path[wrist_i]
    fans = []
    for c in KIDS[hand]:
        g, cur2 = [c], c
        while len(KIDS[cur2]) == 1:
            cur2 = KIDS[cur2][0]
            g.append(cur2)
        fans.append(g)
    return dict(shoulder=path[0], upper=path[min(1, wrist_i)],
                lower=path[min(2, wrist_i)], hand=hand,
                path=path, fans=fans)


def finger_order(fans, hand_i):
    if not fans:
        return []
    cents = [np.mean([JP[b] for b in g], axis=0) for g in fans]
    tips = [JP[g[-1]] for g in fans]
    if len(fans) >= 5:
        thumb = int(np.argmin([c[1] for c in cents]))   # most forward (z-up)
        rest = sorted((k for k in range(len(fans)) if k != thumb),
                      key=lambda k: cents[k][1])
        return [fans[thumb]] + [fans[k] for k in rest]
    d = [np.linalg.norm(t - JP[hand_i]) for t in tips]
    order = sorted(range(len(fans)), key=lambda k: -d[k])
    slot_by_count = {
        4: [None, 2, 0, 1, 3],   # thumb, index, middle, ring, little
        3: [None, None, 0, 1, 2],
        2: [None, None, None, 0, 1],
        1: [None, None, None, None, 0],
    }
    slots = slot_by_count.get(len(fans))
    if slots is None:
        return []
    return [None if s is None else fans[order[s]] for s in slots]


A, B = starts
RA0, LA0 = arm_parts(A), arm_parts(B)
# Side labels in the ORIG frame: the chain whose subtree mean x is higher
# is anatomical Left (legacy convention, render-validated on mage/man).
# --swap-sides flips the assignment if a source faces the other way.
ax = float(np.mean([JA[n][0] for n in subtree(A)]))
bx = float(np.mean([JA[n][0] for n in subtree(B)]))
SWAP = flag("swap-sides")
left_is_a = (ax >= bx) != bool(SWAP)
LA_, RA = (RA0, LA0) if left_is_a else (LA0, RA0)
log(f"arm sides: A subtree-x {ax:+.3f} B {bx:+.3f} swap={bool(SWAP)} -> "
    f"left = {'A' if left_is_a else 'B'}")
sgn_left, sgn_right = (-1, 1) if SWAP else (1, -1)
for tag, side in (("left", LA_), ("right", RA)):
    side["name"] = tag
    fo = finger_order(side["fans"], side["hand"]) if side["fans"] else []
    for nm, g in zip(("thumb", "index", "middle", "ring", "little"), fo):
        side[nm] = list(g) if g is not None else []

# legs: descending chains off spine nodes that reach the body floor
_leg_lo = float(JP[:, 2].min()) + 0.12 * (JP[:, 2].max() - JP[:, 2].min())
for _relaxed in (False, True):
    leg_roots = []
    for cn in spine_chain:
        for c in KIDS[cn]:
            if c in chain_set:
                continue
            if not _relaxed and xw(c) >= WIDE:
                continue
            if _relaxed:
                if zmin(c) > _leg_lo or xw(c) > 0.25:
                    continue
            elif zmin(c) >= JP[cn][2] - DOWN:
                continue
            leg_roots.append(c)
    if len(leg_roots) == 2:
        break
assert len(leg_roots) == 2, f"expected 2 leg roots, got {leg_roots}"


def leg_chain(root):
    path = [root]
    while KIDS[path[-1]]:
        path.append(KIDS[path[-1]][0])
    return path


_leg_means = [(float(np.mean([JA[d][0] for d in subtree(c)])), c) for c in leg_roots]
_leg_means.sort(key=lambda t: t[0])
LEG_Rt = leg_chain(_leg_means[0][1])   # lower x = right
LEG_Lt = leg_chain(_leg_means[1][1])   # higher x = left
if SWAP:
    LEG_Rt, LEG_Lt = LEG_Lt, LEG_Rt
LEG_Rt = (LEG_Rt + [None] * 4)[:4]
LEG_Lt = (LEG_Lt + [None] * 4)[:4]
log(f"prediction topology: {NP_} bones, spine chain {spine_chain}, "
    f"finger fans R {len(RA['fans'])}/L {len(LA_['fans'])}, legs R {LEG_Rt} L {LEG_Lt}")

# ── measured-anatomy snaps (orig frame, z is height) ───────────────────────
Joints = {}
snaps = []


def snap_to(name, new_pos, max_shift, why):
    old = Joints[name]
    new_pos = np.asarray(new_pos, dtype=np.float64)
    if np.linalg.norm(new_pos - old) <= max_shift:
        return
    snaps.append((name, old.copy(), new_pos.copy(), why))
    Joints[name] = new_pos
    log(f"  snap {name}: {np.round(old, 3)} -> {np.round(new_pos, 3)} ({why})")


# spine chain -> Mixamo torso names (fold extras)
sc = spine_chain
att = arm_attach
while att is not None and att not in chain_set:
    att = PAR[att]
ai = sc.index(att) if att is not None else min(3, len(sc) - 2)
head_n = sc[-1]
while len(KIDS[head_n]) == 1 and xw(KIDS[head_n][0]) < WIDE:
    head_n = KIDS[head_n][0]

Joints["Hips"] = JA[sc[0]].copy()
Joints["Spine"] = JA[sc[1]].copy()
Joints["Spine1"] = JA[sc[min(2, len(sc) - 1)]].copy()
Joints["Spine2"] = JA[sc[ai]].copy()
neck_i = sc[ai + 1] if ai + 1 < len(sc) else head_n
Joints["Neck"] = JA[neck_i].copy()
Joints["Head"] = JA[head_n].copy()
# HeadTop_End past the crown
Joints["HeadTop_End"] = Joints["Head"] + (Joints["Head"] - Joints["Neck"]) * 0.35

for tag, side in (("left", LA_), ("right", RA)):
    cap = "Left" if tag == "left" else "Right"
    Joints[f"{cap}Shoulder"] = JA[side["shoulder"]].copy()
    Joints[f"{cap}Arm"] = JA[side["upper"]].copy()
    # degenerate chain (lower == hand): rebuild elbow at 0.54 of the chord
    if side["lower"] == side["hand"] and len(side["path"]) < 3 and side["lower"] is not None:
        chord = JA[side["hand"]] - JA[side["upper"]]
        if np.linalg.norm(chord) > 0.15:
            elbow = JA[side["upper"]] + chord * 0.54
            elbow = elbow + np.array([0.0, 0.010, 0.015])  # slight forward/out
            side["lower"] = None  # rebuilt, not a prediction node
            Joints[f"{cap}ForeArm"] = elbow
            log(f"  {tag} arm: rebuilt elbow on shoulder-wrist chord")
    else:
        Joints[f"{cap}ForeArm"] = JA[side["lower"]].copy() if side["lower"] is not None else JA[side["hand"]].copy()
    Joints[f"{cap}Hand"] = JA[side["hand"]].copy()
    for fg in ("Thumb", "Index", "Middle", "Ring", "Little"):
        chain = side.get(fg.lower()) or []
        names_fg = {"Thumb": "Thumb", "Index": "Index", "Middle": "Middle",
                    "Ring": "Ring", "Little": "Pinky"}[fg]
        for i in range(4):
            nm = f"{cap}Hand{names_fg}{i + 1}"
            if i < len(chain):
                Joints[nm] = JA[chain[i]].copy()
            else:
                # extrapolate tip phalanges beyond the prediction
                a = Joints.get(f"{cap}Hand{names_fg}{i}")
                b = Joints.get(f"{cap}Hand{names_fg}{i - 1}") if i >= 2 else None
                step = (a - b) if (a is not None and b is not None) else np.array([0.0, -0.02, 0.0])
                Joints[nm] = a + step if a is not None else Joints[f"{cap}Hand"] + np.array([0.0, -0.02, 0.0])
# legs
leg_roots_app = LEG_Rt + LEG_Lt
LEG_POS = {"Left": LEG_Lt, "Right": LEG_Rt}
for cap, chain in LEG_POS.items():
    Joints[f"{cap}UpLeg"] = JA[chain[0]].copy() if chain[0] is not None else \
        np.array([0.1 if cap == "Right" else -0.1, 0.0, 0.95])
    Joints[f"{cap}Leg"] = JA[chain[1]].copy() if chain[1] is not None else \
        Joints[f"{cap}UpLeg"] + np.array([0.0, 0.0, -0.45])
    Joints[f"{cap}Foot"] = JA[chain[2]].copy() if chain[2] is not None else \
        Joints[f"{cap}Leg"] + np.array([0.0, 0.0, -0.40])
    Joints[f"{cap}ToeBase"] = JA[chain[3]].copy() if chain[3] is not None else \
        Joints[f"{cap}Foot"] + np.array([0.0, -0.08, -0.02])
# leg x from measured mid-leg columns (prediction drifts under cover)
for cap, sgn in (("Right", sgn_right), ("Left", sgn_left)):
    col = (pos[:, 2] > 0.15 * H + zlo) & (pos[:, 2] < 0.42 * H + zlo) & \
           (np.sign(pos[:, 0]) == sgn) & (np.abs(pos[:, 0]) > 0.02) & \
           (np.abs(pos[:, 1]) < 0.10)
    if col.sum() > 100:
        cx = float(np.median(pos[col, 0]))
        Joints[f"{cap}UpLeg"][0] = cx
        fc = (pos[:, 2] < zlo + 0.09) & (np.sign(pos[:, 0]) == sgn) & (np.abs(pos[:, 0]) > 0.03)
        fcx = float(np.median(pos[fc, 0])) if fc.sum() > 20 else cx * 1.4
        Joints[f"{cap}Leg"][0] = 0.5 * (cx + fcx)
        Joints[f"{cap}Foot"][0] = fcx * 0.7

if not SKIP_SNAPS:
    # hips: crotch gap (center column empty above the leg roots)
    cen = (np.abs(pos[:, 0]) < 0.04) & (np.abs(pos[:, 1]) < 0.06)
    lower_cen = cen & (pos[:, 2] < zlo + 0.45 * H)
    if lower_cen.sum() > 50:
        ys_sup = pos[lower_cen, 2]
        y_hi = float(ys_sup.max())
        empty = cen & (pos[:, 2] > y_hi + 0.01) & (pos[:, 2] < zlo + 0.45 * H)
        if empty.sum() < 0.1 * max(1, lower_cen.sum()):
            snap_to("Hips", np.array([Joints["Hips"][0], Joints["Hips"][1],
                                      y_hi + 0.03]), 0.30, "measured crotch")
            if Joints["Spine"][2] < Joints["Hips"][2]:
                snap_to("Spine", np.array([Joints["Spine"][0], Joints["Spine"][1],
                                           Joints["Hips"][2] + 0.09]), 0.40,
                        "spine below snapped hips")
            for cap in ("Left", "Right"):
                ul = Joints[f"{cap}UpLeg"]
                if ul[2] < Joints["Hips"][2] - 0.05:
                    snap_to(f"{cap}UpLeg", np.array([ul[0], ul[1], Joints["Hips"][2] - 0.03]),
                            0.40, "thigh pivot at hip socket")
    # neck: z with min half-width in the 0.72-0.92 H band
    best_hw = (None, 1e9)
    for zf in np.arange(zlo + 0.72 * H, zlo + 0.92 * H, 0.02):
        m2 = (pos[:, 2] > zf) & (pos[:, 2] < zf + 0.04) & (np.abs(pos[:, 1]) < 0.10)
        if m2.sum() < 20:
            continue
        xs2 = pos[m2, 0]
        hw2 = 0.5 * (xs2.max() - xs2.min())
        if hw2 < best_hw[1]:
            best_hw = (zf, hw2)
    if best_hw[0] is not None:
        neck_z = float(best_hw[0] + 0.02)
        snap_to("Neck", np.array([Joints["Neck"][0], Joints["Neck"][1], neck_z]),
                0.30, "measured neck")
        hi_band = pos[pos[:, 2] > zlo + 0.85 * H]
        crown_z = min(zlo + 0.985 * H, neck_z + 0.55 * (zlo + H - neck_z))
        snap_to("Head", np.array([float(np.median(hi_band[:, 0])),
                                  float(np.median(hi_band[:, 1])), crown_z]),
                0.45, "measured crown")
        Joints["HeadTop_End"] = Joints["Head"] + (Joints["Head"] - Joints["Neck"]) * 0.35
    # feet: cluster snap
    lo_z = float(pos[:, 2].min())
    for cap, sgn in (("Right", sgn_right), ("Left", sgn_left)):
        fc = (pos[:, 2] < lo_z + 0.09) & (np.sign(pos[:, 0]) == sgn) & (np.abs(pos[:, 0]) > 0.03)
        if fc.sum() < 20:
            continue
        fcx = float(np.median(pos[fc, 0]))
        fcy = float(np.median(pos[fc, 1]))
        ankle_z = float(np.percentile(pos[fc, 2], 75))
        Joints[f"{cap}Foot"] = np.array([fcx * 0.7, fcy, max(ankle_z, lo_z + 0.05)])
        d_h = Joints[f"{cap}Foot"] - Joints[f"{cap}Leg"]
        d_h[2] = 0.0
        if np.linalg.norm(d_h) > 1e-4:
            d_h = d_h / np.linalg.norm(d_h)
        Joints[f"{cap}ToeBase"] = Joints[f"{cap}Foot"] + d_h * 0.10
        knee_z = 0.5 * (ankle_z + Joints["Hips"][2])
        band = (pos[:, 2] > knee_z - 0.06) & (pos[:, 2] < knee_z + 0.06) & \
               (np.sign(pos[:, 0]) == sgn) & (np.abs(pos[:, 0]) > 0.02)
        if band.sum() > 20:
            xm = float(np.median(pos[band, 0]))
            Joints[f"{cap}Leg"] = np.array([np.sign(xm or sgn) * max(abs(xm), 0.05),
                                            float(np.median(pos[band, 1])), knee_z])
# arms: shoulder cap snap (arm-column root nearest the neck)
neck_ref = 0.5 * (Joints["Neck"] + Joints["Head"])
for tag, cap, sgn in (("left", "Left", sgn_left), ("right", "Right", sgn_right)):
    ua = Joints[f"{cap}Arm"]
    armreg = (pos[:, 0] * sgn > 0.14) & (pos[:, 2] < zlo + 0.90 * H) & \
             (pos[:, 2] > zlo + 0.55 * H)
    if armreg.sum() < 200:
        continue
    d2 = ((pos - neck_ref) ** 2).sum(1)
    d2[~armreg] = np.inf
    root = int(np.argmin(d2))
    near = armreg & (((pos - pos[root]) ** 2).sum(1) < 0.08 ** 2)
    capx = float(np.median(pos[near, 0]))
    cap_z = float(np.mean(pos[near, 2]))
    if cap_z - ua[2] > 0.12 and (H - (cap_z - zlo)) > 0.10:
        old = ua.copy()
        Joints[f"{cap}Arm"] = np.array([capx, float(np.median(pos[near, 1])), cap_z])
        log(f"  snap {cap}Arm: {np.round(old, 3)} -> {np.round(Joints[f'{cap}Arm'], 3)} "
            "(measured shoulder cap)")

# ── weights: transfer learned skin via 1-NN, fold onto Mixamo columns ───────
print("[conform] transferring learned weights", file=sys.stderr)
tree_s = cKDTree(VS_orig)
d_s, nn_s = tree_s.query(pos, k=1)
log(f"  NN distance med {np.median(d_s):.4f} m, p99 {np.percentile(d_s, 99):.4f}")
Wv = WS[nn_s].copy()                     # (N, Npred) in prediction bone order

# Mixamo column assignment: fold predicted bones onto their Mixamo name
COL_OF = {}
WEIGHT_SRC = {}   # col -> list of prediction bone indices
def add_col(name, idxs):
    WEIGHT_SRC.setdefault(name, []).extend(idxs)

u2v = {}
sc = spine_chain
u2v[sc[0]] = "Hips"
u2v[sc[1]] = "Spine"
u2v[sc[min(2, len(sc) - 1)]] = "Spine1"
u2v[sc[ai]] = "Spine2"
above = sc[ai + 1:]
for bi in above:
    u2v[bi] = "Neck" if bi == neck_i else ("Head" if bi == head_n else "Spine2")
u2v[head_n] = "Head"
for cap, side in (("Left", LA_), ("Right", RA)):
    up = "Left" if cap == "Left" else "Right"
    u2v[side["shoulder"]] = f"{cap}Shoulder"
    u2v[side["upper"]] = f"{cap}Arm"
    if side["lower"] is not None:
        u2v[side["lower"]] = f"{cap}ForeArm"
    u2v[side["hand"]] = f"{cap}Hand"
    for fg in ("thumb", "index", "middle", "ring", "little"):
        names_fg = {"thumb": "Thumb", "index": "Index", "middle": "Middle",
                    "ring": "Ring", "little": "Pinky"}[fg]
        chain = side.get(fg) or []
        for i, bi in enumerate(chain[:3]):
            u2v[bi] = f"{cap}Hand{names_fg}{i + 1}"
        # 4th phalanx: share distal mass
        if len(chain) >= 3:
            pass  # handled below via column copy
for bi, nm in zip(LEG_Lt, ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase")):
    if bi is not None:
        u2v[bi] = nm
for bi, nm in zip(LEG_Rt, ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase")):
    if bi is not None:
        u2v[bi] = nm
# stray prediction bones fold into their nearest mapped ancestor
for i in range(NP_):
    if i not in u2v:
        p = PAR[i]
        while p is not None and int(p) not in u2v:
            p = PAR[int(p)]
        u2v[i] = u2v[int(p)] if p is not None else "Spine2"
assert len(u2v) == NP_

MIXAMO_BONES = [
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "HeadTop_End",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
]
for cap in ("Left", "Right"):
    for fg in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        for i in range(1, 5):
            MIXAMO_BONES.append(f"{cap}Hand{fg}{i}")

col_of = {nm: k for k, nm in enumerate(MIXAMO_BONES)}
Wf = np.zeros((npos, len(MIXAMO_BONES)))
for bi in range(NP_):
    Wf[:, col_of[u2v[bi]]] += Wv[:, bi]
# finger tip columns share the distal phalanx mass
for cap in ("Left", "Right"):
    for fg in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        c3 = col_of[f"{cap}Hand{fg}3"]
        c4 = col_of[f"{cap}Hand{fg}4"]
        Wf[:, c4] = Wf[:, c3]

# leg Gaussian tube splice (prediction drifts under clothing)
def seg_dist(P, a0, b0):
    ab = b0 - a0
    L2 = ab @ ab
    t = np.clip(((P - a0) @ ab) / max(L2, 1e-12), 0, 1)
    return np.linalg.norm(P - (a0 + t[:, None] * ab), axis=1)


for cap in ("Left", "Right"):
    UJ = Joints[f"{cap}UpLeg"]
    LJ = Joints[f"{cap}Leg"]
    FJ = Joints[f"{cap}Foot"]
    TJ = Joints[f"{cap}ToeBase"]
    for nm, a0, b0 in ((f"{cap}UpLeg", UJ, LJ),
                       (f"{cap}Leg", LJ, FJ),
                       (f"{cap}Foot", FJ, TJ),
                       (f"{cap}ToeBase", TJ, TJ + np.array([0, 0, -0.08]))):
        d = seg_dist(pos, a0, b0)
        rad = max(float(np.linalg.norm(b0 - a0)) * 0.75, 0.07)
        Wf[:, col_of[nm]] = np.exp(-(d / rad) ** 2 * 1.8)

# degenerate 3-node arm chain: chord-split UpperArm mass at the rebuilt elbow
for cap in ("Left", "Right"):
    A0 = Joints[f"{cap}Arm"]
    B0 = Joints[f"{cap}Hand"]
    E0 = Joints[f"{cap}ForeArm"]
    chord = B0 - A0
    L2 = float(chord @ chord)
    if L2 < 0.02:
        continue
    side = LA_ if cap == "Left" else RA
    if side["lower"] is not None:
        continue                      # real predicted elbow: learned weights fine
    t = np.clip(((pos - A0) @ chord) / L2, 0, 1)
    te = float(np.clip(((E0 - A0) @ chord) / L2, 0.2, 0.8))
    s = np.clip((t - te + 0.10) / 0.20, 0, 1)
    s = s * s * (3 - 2 * s)
    cu, cl_ = col_of[f"{cap}Arm"], col_of[f"{cap}ForeArm"]
    moved = Wf[:, cu] * s
    Wf[:, cu] -= moved
    Wf[:, cl_] += moved
    log(f"  {cap} arm: chord-split {int((moved > 0.05).sum())} verts of Arm into ForeArm")

Wf /= np.maximum(Wf.sum(1, keepdims=True), 1e-9)
rowsum = Wf.sum(1)
log(f"  rows: [{rowsum.min():.4f},{rowsum.max():.4f}] dominant>0.9: "
    f"{(Wf.max(1) > 0.9).mean():.2f}")
zero_bones = [nm for nm in MIXAMO_BONES if Wf[:, col_of[nm]].sum() < 10]
if zero_bones:
    log(f"  WARNING near-zero-weight bones: {zero_bones}")

top4 = np.argsort(-Wf, axis=1)[:, :4]
w4 = np.take_along_axis(Wf, top4, 1)
w4 = w4 / np.maximum(w4.sum(1, keepdims=True), 1e-9)
log(f"  mean active bones/vertex {(w4 > 0.02).sum(1).mean():.2f}")

# ── create armature with Mixamo names ───────────────────────────────────────
print("[conform] creating Mixamo armature", file=sys.stderr)
BONE_TREE = [
    ("Hips", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"),
    ("Spine2", "Neck"), ("Neck", "Head"), ("Head", "HeadTop_End"),
    ("Spine2", "LeftShoulder"), ("LeftShoulder", "LeftArm"),
    ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"),
    ("Spine2", "RightShoulder"), ("RightShoulder", "RightArm"),
    ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"),
    ("Hips", "LeftUpLeg"), ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"),
    ("LeftFoot", "LeftToeBase"),
    ("Hips", "RightUpLeg"), ("RightUpLeg", "RightLeg"),
    ("RightLeg", "RightFoot"), ("RightFoot", "RightToeBase"),
]
LEAF_EXT = {
    "HeadTop_End": Vector((0, 0, 0.06)),
    "LeftToeBase": Vector((0, 0, 0.08)),
    "RightToeBase": Vector((0, 0, 0.08)),
}
PARENT_OF = {child: parent for parent, child in BONE_TREE}
TAIL_CHILD = {}
for _p, _c in BONE_TREE:
    TAIL_CHILD.setdefault(_p, _c)
for cap in ("Left", "Right"):
    for fg in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        PARENT_OF[f"{cap}Hand{fg}1"] = f"{cap}Hand"
        for i in range(1, 5):
            TAIL_CHILD[f"{cap}Hand{fg}{i}"] = f"{cap}Hand{fg}{i + 1}" if i < 4 else None
# finger chains: Hand -> Digit1 -> Digit2 -> Digit3 -> Digit4
arm_data = bpy.data.armatures.new("AvatarRig")
arm = bpy.data.objects.new("AvatarRig", arm_data)
bpy.context.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = {}


def create(name):
    if name in eb:
        return eb[name]
    parent = PARENT_OF.get(name)
    if parent:
        create(parent)
    head = Vector(Joints[name])
    child = None
    for p, c in BONE_TREE:
        if p == name:
            child = c
            break
    if name[-2].isdigit() and name[-1] in "1234" and "Hand" in name:
        fg, i = name[name.index("Hand") + 4:][:-1], int(name[-1])
        child = f"{name[:name.index('Hand') + 4]}{fg}{i + 1}" if i < 4 else None
    if child is not None and child in Joints:
        tail = Vector(Joints[child])
    elif name.endswith("Hand"):
        d = head - Vector(Joints[f"{'Left' if name.startswith('Left') else 'Right'}ForeArm"])
        tail = head + (d.normalized() * 0.12 if d.length > 1e-4 else Vector((0, 0, 0.05)))
    else:
        tail = head + LEAF_EXT.get(name, Vector((0, 0, 0.05)))
    b = arm_data.edit_bones.new(name)
    b.head = head
    b.tail = tail if (tail - head).length > 1e-4 else head + Vector((0, 0, 0.03))
    b.roll = math.pi if name == "Head" else 0.0
    if parent:
        b.parent = eb[parent]
        b.use_connect = False
    eb[name] = b
    return b


for name in MIXAMO_BONES:
    create(name)
bpy.ops.object.mode_set(mode="OBJECT")
log(f"created {len(eb)} bones")

# vertex groups from top-4 weights
print("[conform] binding mesh to armature", file=sys.stderr)
for ob in src_meshes:
    for name in MIXAMO_BONES:
        if ob.vertex_groups.get(name) is None:
            ob.vertex_groups.new(name=name)
    for vi, v in enumerate(ob.data.vertices):
        for k in range(4):
            col = top4[vi, k]
            wt = Wf[vi, col]
            if wt > 0.0:
                ob.vertex_groups[MIXAMO_BONES[col]].add([vi], float(wt), "REPLACE")
mod = ob.modifiers.new("Armature", "ARMATURE")
mod.object = arm
ob.parent = arm
for ob in src_meshes:
    m = ob.modifiers.get("Armature")
    if m is None:
        m = ob.modifiers.new("Armature", "ARMATURE")
    m.object = arm
    ob.parent = arm

# non-main meshes: drop helper/collider meshes (validator geometry check needs
# only skinned characters; other meshes if any keep their own groups = 0)
# ── T-pose normalisation (limbs aimed horizontal) ───────────────────────────
if not SKIP_TPOSE:
    applied = BC.tpose_normalise(main, arm)
    log(f"tpose applied: {{ {'; '.join(f'{k}:{v}' for k, v in applied.items())} }}")
    straighten = {} if SKIP_STRAIGHTEN else BC.straighten_limbs(main, arm)
    if straighten:
        log(f"straighten: {{ {'; '.join(f'{k}:{v}' for k, v in straighten.items())} }}")

# ── export GLB ──────────────────────────────────────────────────────────────
print("[conform] exporting GLB", file=sys.stderr)
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
main.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(
    filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
    export_apply=False, export_animations=False, export_skins=True,
    export_morph=False, export_materials="EXPORT",
    export_image_format="AUTO",
)
print("@@JSON@@ " + json.dumps({
    "src": os.path.basename(SRC), "bones": len(eb),
    "coverage": float((Wf.sum(1) > 0).mean()),
    "weightSumMin": float(rowsum.min()),
    "snaps": [s[0] for s in snaps], "output": OUT,
}), file=sys.stderr)
log(f"OK -> {OUT}")
