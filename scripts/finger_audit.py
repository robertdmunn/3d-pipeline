# finger_audit — mesh-side hand separability audit for rigged GLBs.
# Usage: blender -b --python scripts/finger_audit.py -- --glb <file.glb> [--strict] [--out <json>]
#
# Runs AFTER the rig exists (needs the armature's wrist/forearm axes; it does
# not trust the rig's bone fit, it measures the mesh geometry distal to the
# wrist). Counts separated digit blobs in the palm plane of each hand and the
# minimum inter-digit gap, then verdicts RESOLVABLE / PARTIAL / PADDLE.
#
# Exit: 0 unless --strict and a side verdicts PADDLE (exit 1).
# Prints a @@JSON@@ line for trace_gen / scripted callers.
import json
import math
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    if name in argv:
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) else True
    return default


def log(*a):
    print(*a, file=sys.stderr, flush=True)


GLB = arg("--glb")
STRICT = bool(arg("--strict", False))
OUT = arg("--out")

if not GLB:
    print(__doc__)
    sys.exit(2)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.expanduser(GLB))

arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
if arm is None:
    log("error: no armature found — finger_audit runs on rigged GLBs "
        "(run after build-canonical, before clip bake)")
    sys.exit(3)
ob = max((o for o in bpy.data.objects if o.type == "MESH"),
         key=lambda o: len(o.data.vertices), default=None)
if ob is None:
    log("error: no mesh found")
    sys.exit(3)

coords = np.array([tuple(v.co) for v in ob.data.vertices], dtype=np.float64)
mw = np.asarray(ob.matrix_world, dtype=np.float64)
coords = coords @ mw[:3, :3].T + mw[:3, 3]

zmin, zmax = coords[:, 2].min(), coords[:, 2].max()
h = float(zmax - zmin)
if h < 0.5:
    log("error: implausible height %.3f — refusing to audit scale-broken input"
        % h)
    sys.exit(3)
su = float(np.clip(h / 1.8, 0.5, 2.5))
log("finger_audit: height=%.3f su=%.3f verts=%d" % (h, su, len(coords)))

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="OBJECT")

def bone_head_world(obj, name):
    b = obj.data.bones.get(name)
    if b is None:
        return None
    mw = np.asarray(obj.matrix_world, dtype=np.float64)
    p = np.asarray(b.head_local, dtype=np.float64)
    p = np.array([p[0], p[1], p[2], 1.0])
    return (mw @ p)[:3]


DIGIT_ORDER = ("Index", "Middle", "Ring", "Pinky", "Thumb")


def analyze_side(side):
    fore = bone_head_world(arm, side + "ForeArm")
    wrist = bone_head_world(arm, side + "Hand")
    if fore is None or wrist is None:
        return {"side": side, "verdict": "SKIP", "reason": "missing arm bones"}
    d = wrist - fore
    dl = np.linalg.norm(d)
    if dl < 1e-6:
        return {"side": side, "verdict": "SKIP", "reason": "degenerate arm axis"}
    d /= dl
    rel = coords - wrist
    along = rel @ d
    rad = np.linalg.norm(rel - d * along[:, None], axis=1)
    sel = (along > 0.002 * su) & (along < 0.16 * su) & (rad < 0.19 * su)
    P = coords[sel]

    mw = np.asarray(arm.matrix_world, dtype=np.float64)

    def bone_pts(name):
        b = arm.data.bones.get(name)
        if b is None:
            return None, None
        p = np.array([b.head_local[0], b.head_local[1], b.head_local[2], 1.0])
        t = np.array([b.tail_local[0], b.tail_local[1], b.tail_local[2], 1.0])
        return (mw @ p)[:3], (mw @ t)[:3]

    segs = {}
    ok = True
    for digit in DIGIT_ORDER:
        h1, _ = bone_pts(side + "Hand" + digit + "1")
        _, t4 = bone_pts(side + "Hand" + digit + "4")
        if h1 is not None and t4 is not None:
            segs[digit] = (h1, t4)
            continue
        # legacy 3-phalanx chains (LeftIndex1..3, anymate canonical rigs)
        h1, _ = bone_pts(side + digit + "1")
        _, t3 = bone_pts(side + digit + "3")
        if h1 is not None and t3 is not None:
            segs[digit] = (h1, t3)
            continue
        ok = False
    if not ok or not segs:
        return {"side": side, "verdict": "SKIP", "reason": "missing finger chains"}

    # lateral order of digits in the palm plane (for adjacent gap pairs)
    c = P.mean(axis=0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    order = np.argsort(w)[::-1]
    e2 = V[:, order[1]]

    def seg_dist(q, a, b):
        ab = b - a
        t = np.clip((q - a) @ ab / float(ab @ ab), 0.0, 1.0)
        return np.linalg.norm(q - (a + t[:, None] * ab[None, :]), axis=1)

    MAXD = 0.012 * su
    digits = list(segs)
    DALL = np.stack([seg_dist(P, a, b) for a, b in (segs[d] for d in digits)], axis=1)
    best = DALL.argmin(axis=1)
    okmin = DALL.min(axis=1)
    clouds = {}
    counts = {}
    for k, digit in enumerate(digits):
        mask = (best == k) & (okmin < MAXD)
        clouds[digit] = P[mask]
        counts[digit] = int(mask.sum())

    # min pairwise distance between adjacent digit clouds
    order_lat = sorted(segs, key=lambda k: float(np.dot(segs[k][0], e2)))
    gaps = []
    for i in range(len(order_lat) - 1):
        A, B = clouds[order_lat[i]], clouds[order_lat[i + 1]]
        if len(A) == 0 or len(B) == 0:
            gaps.append(0.0)
            continue
        # subsample for speed on dense meshes
        if len(A) > 3000:
            A = A[:: max(1, len(A) // 3000)]
        if len(B) > 3000:
            B = B[:: max(1, len(B) // 3000)]
        dmin = float(np.min(np.linalg.norm(
            A[:, None, :] - B[None, :, :], axis=2)))
        gaps.append(round(dmin, 6))
    min_gap = min(gaps) if gaps else 0.0
    assigned = sum(counts.values())
    n_digits = sum(1 for v in counts.values() if v >= 8)

    if n_digits >= 4 and min_gap >= 0.0015 * su:
        verdict = "RESOLVABLE"
    elif n_digits >= 3 and min_gap >= 0.0008 * su:
        verdict = "PARTIAL"
    else:
        verdict = "PADDLE"
    log("%s: digits=%s assigned=%d min_gap=%.4f su verdict=%s"
        % (side, counts, assigned, min_gap, verdict))
    return {"side": side, "verdict": verdict, "digit_verts": counts,
            "assigned_verts": int(assigned),
            "adjacent_gaps_m": gaps, "min_gap_m": round(min_gap, 6)}


sides = [analyze_side("Left"), analyze_side("Right")]
rank = {"RESOLVABLE": 0, "PARTIAL": 1, "PADDLE": 2, "SKIP": 1}
worst = max(sides, key=lambda s: rank.get(s["verdict"], 3))["verdict"]
if worst == "RESOLVABLE":
    overall = "RESOLVABLE"
elif worst == "SKIP":
    overall = "UNCERTAIN"
elif worst == "PARTIAL":
    overall = "PARTIAL"
else:
    overall = "PADDLE"
log("finger_audit VERDICT=%s (L=%s R=%s)" % (overall,
                                             sides[0]["verdict"],
                                             sides[1]["verdict"]))
result = {"model": GLB, "height_m": round(h, 3), "sides": sides,
          "verdict": overall}
print("@@JSON@@" + json.dumps(result))
if OUT:
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    log("report:", OUT)
if STRICT and overall == "PADDLE":
    log("finger_audit FAIL: distal hand geometry is fused; the mesh cannot "
        "support articulated fingers — regenerate stage 1 or treat hands as "
        "rigid (--freeze-fingers)")
    sys.exit(1)
sys.exit(0)
