#!/usr/bin/env python3
# Third-party: Mixamo (Adobe), Blender (GPL). See NOTICE.
"""Canonicalize imported characters: landmark-fitted rig, skinning, validation
poses, Mixamo movement clips and GLB export.

Pipeline per character:

  1. import + join the baked mesh, measure landmarks (scripts/landmark_lib.py)
  2. normalise into the runtime space (1.8 m tall, feet on y=0, centred)
  3. build a 23-bone Mixamo-named rig whose joints sit on the measured
     landmarks (not on fixed fractions of height)
  4. voxel-remesh a watertight proxy, let Blender's bone-heat solver weight it,
     then transfer those weights to the detailed mesh
  5. run validation poses and measure edge stretch (a skinning defect shows up
     as a stretched edge, so this is the real gate)
  6. retarget Idle/Walk/Run and repeat the measurement every frame
  7. export a rigged GLB with the clips and write a report

Usage:
  blender -b --python scripts/build-canonical.py -- --models astronaut
  blender -b --python scripts/build-canonical.py -- --models all --no-render
"""
import importlib.util
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import landmark_lib as LL
import face_morphs as FM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
        return True
    return default


# Output roots default to this repo; the avatarforge body/garment project
# passes --forge-root to re-root all of them (and to reuse its own
# bone-overrides.json / --models list).
FORGE_ROOT = os.path.abspath(os.path.expanduser(
    arg("--forge-root", os.environ.get("CANONICAL_FORGE_ROOT", ROOT))))
GLB_DIR = os.path.join(FORGE_ROOT, "assets", "glb")
OUT_DIR = os.path.join(FORGE_ROOT, "assets", "imported")
DATA_DIR = os.path.join(FORGE_ROOT, "data", "canonical")
RENDER_DIR = os.path.join(FORGE_ROOT, "data", "renders")
for d in (OUT_DIR, DATA_DIR, RENDER_DIR):
    os.makedirs(d, exist_ok=True)

ALL_MODELS = ["astronaut", "orc-marauder", "samurai", "knight", "barbarian",
              "robot-humanoid", "street-kid", "fox-mascot"]

# pose_lib supplies the shared pose helpers + Mixamo asset dir. (The
# avatarforge body/garment engine is NOT required by this rig path.)
import pose_lib as be

MODELS = arg("--models", "astronaut")
if MODELS == "all":
    MODELS = ALL_MODELS
else:
    MODELS = [m.strip() for m in MODELS.split(",") if m.strip()]
RENDER = "--no-render" not in argv
CLIPS = "--no-clips" not in argv
POSES = "--no-poses" not in argv


# ── rig ────────────────────────────────────────────────────────────────────
BONE_TREE = [
    ("Hips", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"),
    ("Spine2", "Neck"), ("Neck", "Head"), ("Head", "HeadTop_End"),
    ("Spine2", "LeftShoulder"), ("LeftShoulder", "LeftArm"),
    ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"),
    ("Spine2", "RightShoulder"), ("RightShoulder", "RightArm"),
    ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"),
    ("Hips", "LeftUpLeg"), ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"),
    ("LeftFoot", "LeftToeBase"),
    ("Hips", "RightUpLeg"), ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot"),
    ("RightFoot", "RightToeBase"),
]
PARENT_OF = {child: parent for parent, child in BONE_TREE}
# the bone a joint's tail points at (first child in the tree)
TAIL_CHILD = {}
for _p, _c in BONE_TREE:
    TAIL_CHILD.setdefault(_p, _c)
LEAF_EXT = {
    "LeftToeBase": Vector((0, 0, 0.08)),
    "RightToeBase": Vector((0, 0, 0.08)),
    "HeadTop_End": Vector((0, 0.06, 0)),
}


def joint_positions(lm, ob=None, model_id=None):
    """Mixamo bone heads in the normalised Y-up space."""
    def v(key):
        return Vector(lm[key])

    j = {
        "Hips": v("hips"), "Spine": v("spine"), "Spine1": v("spine1"),
        "Spine2": v("spine2"), "Neck": v("neck"), "Head": v("head"),
        "HeadTop_End": v("headTop"),
    }
    for side, pre in (("l", "Left"), ("r", "Right")):
        j[pre + "Shoulder"] = Vector((j["Spine2"].x, j["Spine2"].y, j["Spine2"].z))
        j[pre + "Arm"] = v(f"arm_{side}")
        j[pre + "ForeArm"] = v(f"forearm_{side}")
        j[pre + "Hand"] = v(f"hand_{side}")
        j[pre + "UpLeg"] = v(f"upleg_{side}")
        j[pre + "Leg"] = v(f"leg_{side}")
        j[pre + "Foot"] = v(f"foot_{side}")
        j[pre + "ToeBase"] = v(f"toe_{side}")
        # The medial tracer anchors the hip pivot just above the crotch, but
        # the ball joint sits ~3-4 cm higher, just under the pelvis centre.
        # With a low pivot the leg folds the hip crease low instead of
        # swinging from inside the hip (user-visible on the cyborg). Raise the
        # pivot to just below the Hips joint; rebalance_pelvis's ramp follows
        # the new height automatically.
        ul = j[pre + "UpLeg"]
        floor = j["Hips"].y - 0.04
        if ul.y < floor:
            j[pre + "UpLeg"] = Vector((ul.x, floor, ul.z))

    # User-editable bone overrides. See docs/BONE-EDITING.md. Coordinates are
    # the normalised Y-up landmark space; "offset" is relative to the detected
    # landmark, "head"/"tail" are absolute. Children follow their parents via
    # TAIL_CHILD, so lowering Head also moves Neck's tail.
    if model_id:
        override_path = os.path.join(FORGE_ROOT, "data", "bone-overrides.json")
        try:
            with open(override_path) as f:
                overrides = json.load(f).get(model_id, {})
        except (OSError, ValueError):
            overrides = {}
        for name, spec in overrides.items():
            if name not in j or not isinstance(spec, dict):
                continue
            cur = j[name]
            if "head" in spec:
                cur = Vector(spec["head"])
            if "offset" in spec:
                cur = cur + Vector(spec["offset"])
            j[name] = cur
    if arg("--mixamo-head-pivot", False):
        # Mixamo's Head bone starts at the skull base (~0.88 of height), not
        # at the tracer's head landmark which sits high on the forehead.
        # A high pivot leaves the jaw below the Head bone, so Mixamo's ~22 deg
        # run head turns shear the lower face against Neck/Spine2.
        H = float(lm["height"])
        top = j["HeadTop_End"]
        j["Head"] = Vector((top.x, top.y - 0.18 * H / 1.8, top.z))
        j["Neck"] = Vector((j["Head"].x,
                            max(j["Spine2"].y + 0.01,
                                j["Head"].y - 0.10 * H / 1.8),
                            j["Head"].z))
        print("[canon] Mixamo-style head pivot: neck %.3f head %.3f" %
              (j["Neck"].y, j["Head"].y), file=sys.stderr)
    return j


def build_rig(joints):
    """One bone per unique joint, parented per BONE_TREE."""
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
        head = LL.yup_to_blender(joints[name])
        child = TAIL_CHILD.get(name)
        if child:
            tail = LL.yup_to_blender(joints[child])
        elif name.endswith("Hand") and PARENT_OF.get(name):
            # The hand leaf must point INTO the hand: bone-heat weights the
            # hand by distance to this segment, and the old fixed downward
            # stub left hand verts far from it, leaking ForeArm weight
            # (measured cyborg: 508/710 hand verts carried >0.1 ForeArm, so
            # posing bent the hand out of shape). Continue the forearm axis
            # ~12 cm so the whole hand is covered for any arm pose.
            d = head - LL.yup_to_blender(joints[PARENT_OF[name]])
            tail = head + (d.normalized() * 0.12 if d.length > 1e-4
                           else LL.yup_to_blender(Vector((0, 0.05, 0))))
        else:
            tail = head + LL.yup_to_blender(LEAF_EXT.get(name, Vector((0, 0.05, 0))))
        b = arm_data.edit_bones.new(name)
        b.head = head
        b.tail = tail if (tail - head).length > 1e-4 else head + Vector((0, 0, 0.03))
        # VRM's humanoid head bone has -Z facing forward; roll 0 on an upright
        # bone gives +Z forward, so the head is turned half a revolution about
        # its own axis. Limb bones are retargeted by absolute orientation and
        # are roll-independent.
        b.roll = math.pi if name == "Head" else 0.0
        if parent:
            b.parent = eb[parent]
            b.use_connect = False
        eb[name] = b
        return b

    for name in joints:
        create(name)
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


# ── skinning ───────────────────────────────────────────────────────────────
def weight_coverage(obj):
    """Fraction of vertices that carry any weight."""
    n = 0
    for v in obj.data.vertices:
        if sum(g.weight for g in v.groups) > 0.0:
            n += 1
    return n / max(1, len(obj.data.vertices))


def bone_heat_weights(proxy, arm):
    bpy.ops.object.select_all(action="DESELECT")
    proxy.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except RuntimeError as e:
        print(f"[canon] bone heat raised: {e}", file=sys.stderr)
        return False
    # Bone heat reports failure as a *warning*, not an exception: some meshes
    # end up with empty vertex groups and the exporter then drops the skin
    # entirely. Verify coverage instead of trusting the operator.
    cov = weight_coverage(proxy)
    if cov < 0.95:
        print(f"[canon] bone heat coverage {cov:.2f} — falling back", file=sys.stderr)
        proxy.parent = None
        for m in list(proxy.modifiers):
            if m.type == "ARMATURE":
                proxy.modifiers.remove(m)
        proxy.vertex_groups.clear()
        return False
    return True


def fallback_weights(proxy, arm):
    """Distance-to-bone weights with a side gate, used if bone heat fails.

    Vertices on one side of the body are penalised against bones on the other
    side, otherwise a hand near the hip picks up thigh weight.
    """
    groups = {b.name: proxy.vertex_groups.new(name=b.name) for b in arm.data.bones}
    segs = [(b.name, b.head_local.copy(), b.tail_local.copy()) for b in arm.data.bones]
    centre_x = sum(b.head_local.x for b in arm.data.bones) / max(1, len(arm.data.bones))
    for v in proxy.data.vertices:
        p = proxy.matrix_world @ v.co
        ds = []
        for name, a, b in segs:
            d = LL_dist_point_seg(p, a, b)
            if name.startswith("Left") and p.x < centre_x - 0.05:
                d *= 3.0
            elif name.startswith("Right") and p.x > centre_x + 0.05:
                d *= 3.0
            ds.append((d, name))
        ds.sort()
        near = ds[:3]
        w = {name: 1.0 / max(d, 1e-3) ** 4 for d, name in near}
        tot = sum(w.values()) or 1.0
        for name, val in w.items():
            groups[name].add([v.index], val / tot, "REPLACE")


def LL_dist_point_seg(p, a, b):
    ab = b - a
    t = 0.0 if ab.length_squared < 1e-12 else max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + t * ab)).length


def transfer_weights(src, dst, arm, k=3, sharpen=2.0):
    """Transfer the proxy's bone-heat weights to the detail mesh.

    Simple top-3 inverse-distance blend. Attempts to gate weights by anatomy
    (absolute reach caps, relative reach, adjacency) were measured and all made
    the stretch worse: any hard filter creates a weight discontinuity between
    neighbouring vertices, which tears the mesh exactly where the filter
    switches. A smooth blend is the better default; the remaining defects are
    handled downstream (rigid props) rather than by weight surgery.
    """
    kd = KDTree(len(src.data.vertices))
    for v in src.data.vertices:
        kd.insert(src.matrix_world @ v.co, v.index)
    kd.balance()
    names = {g.index: g.name for g in src.vertex_groups}
    src_w = []
    for v in src.data.vertices:
        src_w.append({names[g.group]: g.weight for g in v.groups})
    groups = {b.name: dst.vertex_groups.new(name=b.name) for b in arm.data.bones}
    for v in dst.data.vertices:
        p = dst.matrix_world @ v.co
        found = kd.find_n(p, k)
        acc, tot = {}, 0.0
        for co, idx, dist in found:
            w = 1.0 / (dist + 1e-4)
            tot += w
            for name, gw in src_w[idx].items():
                acc[name] = acc.get(name, 0.0) + gw * w
        if tot <= 0:
            continue
        items = sorted(acc.items(), key=lambda kv: -kv[1])[:3]
        s = sum(val for _, val in items) or 1.0
        items = [(name, (val / s) ** sharpen) for name, val in items]
        t = sum(val for _, val in items) or 1.0
        for name, val in items:
            if val / t > 0.002:
                groups[name].add([v.index], val / t, "REPLACE")


def bind(ob, arm):
    ob.parent = arm
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = arm


def rigidify_head(ob, arm, face_rigid=False):
    """Rigidify the skull to the Head bone so head yaw/roll turns the whole
    head cleanly instead of shearing the scalp against the neck. Bone-heat
    leaves skull-top verts partly Neck-weighted (measured mean Head 0.77 on
    cyborg, 862 scalp verts sharing Neck). Technique from vtuber-rigging
    vrm_refine.py fix 1 (head/neck rebalance), upgraded after measured
    failures of the fixed z-band zone: the band was anchored to the Neck
    JOINT, but head geometry hangs far below it (fox-mascot: the snout
    reaches 0.30 below; cyborg: the chin sat inside the band) so the muzzle
    lagged the rotating skull. The rigid set is now GROWN GEOMETRICALLY from
    bone-heat's core skull across the surface — a vert joins if the torso
    bones (Spine*/Shoulders/Arms/Hips/legs) have not claimed it and it is not
    on the neck axis, so the growth covers muzzle/jowls/ears/chin whatever
    their height and stops at the collar. The neck cylinder (on-axis) stays
    blendable. Outside the grown set the Head share is pinned to a smoothstep
    of distance-to-skull (flat at both seams) after diffusing the noisy heat
    rows spatially, so the head/neck transition is continuous per-edge
    (distance rings lerped each vert's own noisy heat row; graph/harmonic
    blends let pole verts lag their rigid neighbours — both tore). Coincident
    duplicate verts (UV seams) share a position and so receive identical
    weights — rigid/skin twins never tear."""
    import numpy as np
    from mathutils.kdtree import KDTree
    bones = arm.data.bones
    if "Head" not in bones or "Neck" not in bones:
        return
    gi = {g.name: g.index for g in ob.vertex_groups}
    H, N, S = gi.get("Head"), gi.get("Neck"), gi.get("Spine2")
    if H is None:
        return
    nv, ng = len(ob.data.vertices), len(ob.vertex_groups)
    W = np.zeros((nv, ng))
    for v in ob.data.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    wp = np.array([ob.matrix_world @ v.co for v in ob.data.vertices])

    blockers = [gi[n] for n in ("Spine", "Spine1", "Spine2",
                                "LeftShoulder", "RightShoulder",
                                "LeftArm", "RightArm", "Hips",
                                "LeftUpLeg", "RightUpLeg") if n in gi]
    claim = W[:, blockers].max(axis=1) if blockers else np.zeros(nv)

    # neck axis guard: verts hugging the Neck bone's line are the neck
    # cylinder — they must stay blendable or the Neck bone stops bending
    nb = bones["Neck"]
    n0 = arm.matrix_world @ nb.head_local
    n1 = arm.matrix_world @ nb.tail_local
    d = n1 - n0
    L = max(d.length, 1e-4)
    d /= L
    rel = wp - np.array(n0)
    tproj = np.clip(rel @ np.array(d), -0.25 * L, 1.25 * L)
    closest = np.array(n0) + tproj[:, None] * np.array(d)
    axis_dist = np.linalg.norm(wp - closest, axis=1)
    on_axis = axis_dist < (0.045 if face_rigid else 0.07)

    core = (W[:, H] > 0.45) & ~on_axis
    from scipy.spatial import cKDTree
    skd = cKDTree(wp)
    grown = np.zeros(nv, dtype=bool)
    grown[core] = True
    frontier = list(np.where(core)[0])
    steps = 0
    while frontier and steps < 2000:
        steps += 1
        new = []
        for i in frontier:
            for j in skd.query_ball_point(wp[i], 0.022):
                if not grown[j] and claim[j] < 0.35 and not on_axis[j]:
                    grown[j] = True
                    new.append(j)
        frontier = new
    n_core = int(grown.sum())
    if face_rigid:
        # The pixel-style sculpts leave part of the lower face near the jaw
        # below the heat core (avatarforge measured 0.79 head / 0.20 neck).
        # Extend the rigid set geometrically to the front of the head, still
        # protecting the neck axis and anything a torso bone has claimed.
        hb = arm.matrix_world @ bones["Head"].head_local
        face = ((wp[:, 2] > hb.z - 0.08) & (wp[:, 2] < hb.z + 0.15) &
                (wp[:, 1] < hb.y - 0.015) & (claim < 0.50) & ~on_axis)
        grown |= face
        print(f"[canon] rigidify_head: face extension added "
              f"{int(face.sum())} verts", file=sys.stderr)
    if not grown.any():
        # No heat-core skull (bone-heat gave the head low Head weight, e.g.
        # samurai/barbarian/robot). Leave the heat weights untouched — the
        # spatial field below would otherwise write Head 0 onto every vert
        # and unbind the head from the Head bone.
        print("[canon] rigidify_head: no heat-core skull verts — keeping bone-heat weights",
              file=sys.stderr)
        return
    # Spatial transition. Bone-heat leaves adjacent verts with wildly
    # different Head shares (measured cyborg neck base: Head 0.57 vs 0.04
    # five mm apart). A graph blend (harmonic average over mesh neighbours)
    # does not bound the per-edge difference: a pole vert with many torso
    # neighbours settles far from its rigid skull neighbour and the micro-edge
    # between them still tears (fox-mascot 35x). So pin the Head share to a
    # smooth SPATIAL field — distance to the grown skull — which makes two
    # verts a few mm apart carry near-equal Head regardless of mesh degree.
    # The falloff is a smoothstep (flat at the skull boundary AND at the far
    # end) so neither seam has a gradient cliff; this is vrm_refine's neck
    # gradient, anchored to distance-to-skull instead of height so the fox
    # muzzle / cyborg chin that hang below the neck line stay rigid. First
    # diffuse the heat rows over physical neighbourhoods to remove solver
    # noise, then override Head by distance and rescale the rest (preserving
    # the Neck:Spine2 ratio that keeps the neck bendable). Coincident UV twins
    # share a position => identical field => they can never tear.
    def smoothstep(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    # 1. diffuse the noisy heat rows over physical neighbourhoods
    hn0 = W[:, H] + (W[:, N] if N is not None else 0.0)
    region = np.where((hn0 > 0.02) | grown)[0]
    for _ in range(3):
        nbrs_all = skd.query_ball_point(wp[region], 0.015)
        newW = W.copy()
        for k, i in enumerate(region):
            nbrs = nbrs_all[k]
            if len(nbrs):
                newW[i] = W[nbrs].mean(axis=0)
        W = newW
    # recompute torso ownership from the diffused rows (less noisy)
    claim = W[:, blockers].max(axis=1) if blockers else np.zeros(nv)
    # 2. Head share as a smooth SPATIAL field: distance-to-skull smoothstep
    #    tapered by a smooth torso-ownership ramp (no hard cutoff — a hard
    #    claim threshold put Head 0.8 next to Head 0.0 across one edge, 18x).
    R = 0.16
    h_field = np.zeros(nv)
    if grown.any():
        gk = cKDTree(wp[grown])
        d, _ = gk.query(wp, k=1)
        torso = smoothstep((claim - 0.50) / 0.30)
        h_field = 0.97 * (1.0 - smoothstep(d / R)) * (1.0 - torso)
    h_field[grown] = 0.97
    # 3. diffuse the field itself so adjacent verts carry near-equal Head
    #    regardless of mesh degree or shard gaps (kills pole-vert lag and any
    #    taper seam). The sculpture has 4-5 cm gaps between shards, so the
    #    radius must exceed that — 2 cm left the jaw shards 0.97 next to 0.5.
    for _ in range(6):
        nbrs_all = skd.query_ball_point(wp[region], 0.06)
        nh = h_field.copy()
        for k, i in enumerate(region):
            nbrs = nbrs_all[k]
            if len(nbrs):
                nh[i] = h_field[nbrs].mean()
        h_field = nh
    h_field[grown] = 0.97
    # 4. write Head from the field, rescale the rest to preserve the diffused
    #    Neck:Spine2 ratio (keeps the neck bendable); grown skull stays rigid
    cols = [c for c in (H, N, S) if c is not None]
    tgt = np.array([0.97, 0.02, 0.01])[:len(cols)]
    n_blend = int((~grown & (h_field > 0.005)).sum())
    for i in range(nv):
        if grown[i]:
            W[i] = 0.0
            for c, t in zip(cols, tgt):
                W[i, c] = t
            continue
        h = h_field[i]
        scale = (1.0 - h) / max(1.0 - W[i, H], 1e-6)
        W[i] *= scale
        W[i, H] = h
    sums = W.sum(axis=1, keepdims=True)
    W /= np.where(sums > 1e-9, sums, 1.0)
    if face_rigid:
        # UV twins sit at identical positions; if their heat rows differ they
        # separate under head rotation (the residual jaw crack). Average the
        # weight rows of every coincident group before writing them back.
        groups = {}
        for i, p in enumerate(np.round(wp, 5)):
            groups.setdefault(tuple(p), []).append(i)
        twins = 0
        for ids in groups.values():
            if len(ids) > 1:
                twins += len(ids)
                avg = W[ids].mean(axis=0)
                for i in ids:
                    W[i] = avg
        print(f"[canon] rigidify_head: unified {twins} coincident UV twins",
              file=sys.stderr)
    for g in ob.vertex_groups:
        g.remove(list(range(nv)))
    for i in range(nv):
        for c in np.nonzero(W[i] > 1e-4)[0]:
            ob.vertex_groups[c].add([i], float(W[i, c]), "REPLACE")
    print(f"[canon] rigidify_head: {n_core} skull verts rigid + {n_blend} "
          f"spatial-blend (growth walk from {int(core.sum())} heat-core verts)",
          file=sys.stderr)


def ensure_landmarks(lm, ob):
    """Small-mesh fallback: fill landmark keys that the medial-axis tracer
    skipped (tiny meshes produce too few slices per limb). Strategy:
      1. mirror a missing side from the opposite side when it exists;
      2. measured_arm_landmarks centreline fallback for arms;
      3. height-fraction symmetric estimates as the last resort.
    The tracer leaves lm partial (e.g. only arm_l present); joint_positions
    cannot cope with a missing key, so anything absent after this function
    would otherwise crash with KeyError. Never invents asymmetric joints:
    every synthesised limb is symmetric about x=0.
    """
    import numpy as np
    H = float(lm.get("height", 1.8))
    widths = lm.get("widths") or {}
    shoulder_half = float(widths.get("shoulder", 0.36 * H)) / 2.0
    shoulder_half = float(np.clip(shoulder_half, 0.12 * H, 0.22 * H))

    # 1. mirror any missing side from the opposite side
    for side, other in (("l", "r"), ("r", "l")):
        for base in ("upleg", "leg", "foot", "toe", "arm", "forearm", "hand", "handtip"):
            km, ko = f"{base}_{side}", f"{base}_{other}"
            if km not in lm and ko in lm:
                p = np.array(lm[ko], dtype=float)
                p[0] = -p[0]
                lm[km] = p.tolist()
    # 2. arms: centreline fallback for whatever is still missing
    if "arm_l" not in lm or "arm_r" not in lm:
        fix = measured_arm_landmarks(ob, lm)
        if fix:
            for k, v in fix.items():
                lm.setdefault(k, v)
    # 3. height-fraction symmetric estimates for anything still missing
    def frac_arm(sgn):
        return ([sgn * (shoulder_half + 0.05 * H), 0.80 * H, 0.0],   # arm
                [sgn * (shoulder_half + 0.05 * H), 0.64 * H, 0.0],   # forearm
                [sgn * (shoulder_half + 0.05 * H), 0.45 * H, 0.0])   # hand
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        if "arm_%s" % side not in lm:
            lm["arm_%s" % side], lm["forearm_%s" % side], lm["hand_%s" % side] = frac_arm(sgn)
        if "forearm_%s" % side not in lm:
            lm["forearm_%s" % side] = lm["hand_%s" % side] if "hand_%s" % side in lm else frac_arm(sgn)[1]
        if "hand_%s" % side not in lm:
            lm["hand_%s" % side] = frac_arm(sgn)[2]
        if "handtip_%s" % side not in lm:
            hp = np.array(lm["hand_%s" % side], dtype=float)
            lm["handtip_%s" % side] = (hp + np.array([0, -0.045, 0.02])).tolist()
        if "upleg_%s" % side not in lm:
            lm["upleg_%s" % side] = [sgn * 0.15 * H, 0.46 * H, 0.0]
        if "leg_%s" % side not in lm:
            lm["leg_%s" % side] = [sgn * 0.17 * H, 0.27 * H, 0.0]
        if "foot_%s" % side not in lm:
            lm["foot_%s" % side] = [sgn * 0.17 * H, 0.05 * H, 0.0]
        if "toe_%s" % side not in lm:
            lm["toe_%s" % side] = [sgn * 0.17 * H, 0.01 * H, 0.05 * H]


def measured_arm_landmarks(ob, lm):
    """Fallback arm landmarks measured from the mesh centreline, used when the
    medial-axis tracer mis-traces an arm (the containment gate catches it).
    Technique from vtuber-rigging rigify_chain.py: torso half-width from the
    waist column, arm span from the verts outside it, shoulder/elbow/wrist
    placed at fixed fractions of the span on the measured centreline —
    symmetric by construction, so one mis-traced side can no longer produce a
    lopsided rig (cyborg: the right arm traced DOWN the body, Y 1.46 -> 0.92,
    while the left stayed horizontal)."""
    import numpy as np
    wv = LL.world_verts(ob)
    norm = lm["normalisation"]
    s, (cx, y0, cz) = norm["scale"], norm["origin"]
    P = np.column_stack([(wv[:, 0] - cx) * s, (wv[:, 1] - y0) * s,
                         (wv[:, 2] - cz) * s])
    H = lm["height"]
    # torso half-width: waist band (T-pose arms live at shoulder height, so a
    # waist slice is pure torso even on armoured characters); robust
    # percentile, clamped so pauldrons/skirts cannot run away with it
    waist = P[(P[:, 1] > 0.50 * H) & (P[:, 1] < 0.68 * H) &
              (np.abs(P[:, 2]) < 0.09 * H)]
    if len(waist) < 50:
        return None
    torso_hw = float(np.percentile(np.abs(waist[:, 0]), 85))
    torso_hw = float(np.clip(torso_hw, 0.10 * H, 0.22 * H))
    arm = P[(np.abs(P[:, 0]) > torso_hw * 1.15) &
            (P[:, 1] > 0.50 * H) & (P[:, 1] < 0.90 * H)]
    if len(arm) < 50:
        return None
    span = float(np.abs(arm[:, 0]).max())
    shoulder_x = max(torso_hw * 0.95, 0.11 * H)

    def centerline(xt):
        sel = arm[np.abs(np.abs(arm[:, 0]) - xt) < 0.04 * H]
        if len(sel) < 12:
            sel = arm[np.abs(np.abs(arm[:, 0]) - xt) < 0.08 * H]
        if len(sel) < 6:
            return None
        return float(np.median(sel[:, 1])), float(np.median(sel[:, 2]))

    out = {}
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        pts = {}
        for name, frac in (("arm", 0.06), ("forearm", 0.42), ("hand", 0.76)):
            xt = shoulder_x + frac * (span - shoulder_x)
            cl = centerline(xt)
            if cl is None:
                return None
            pts[name] = [sgn * xt, cl[0], cl[1]]
        out[f"arm_{side}"] = pts["arm"]
        out[f"forearm_{side}"] = pts["forearm"]
        out[f"hand_{side}"] = pts["hand"]
    return out


def relax_extremities(ob, arm, iterations=3):
    """Locally relax foot/hand creases baked in by the T-pose correction.

    Dense sculpts get small zigzag seams where the proxy weights switch at
    toe/finger joints; smoothing only those regions (not the whole mesh)
    keeps face/body detail while removing the break.
    """
    import numpy as np

    names = {"LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase",
             "LeftHand", "RightHand"}
    for side in ("Left", "Right"):
        for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            for i in (1, 2, 3, 4):
                names.add(f"{side}Hand{digit}{i}")
    idx = {g.index for g in ob.vertex_groups if g.name in names}
    if not idx:
        return 0
    sel = np.zeros(len(ob.data.vertices), dtype=bool)
    for v in ob.data.vertices:
        sel[v.index] = any(ge.group in idx and ge.weight >= 0.35
                           for ge in v.groups)
    n = int(sel.sum())
    if n < 16:
        return 0
    adj = [[] for _ in ob.data.vertices]
    for e in ob.data.edges:
        a, b = e.vertices
        adj[a].append(b)
        adj[b].append(a)
    co = np.array([v.co[:] for v in ob.data.vertices], dtype=np.float64)
    chosen = np.where(sel)[0]
    for it in range(iterations):
        avg = co.copy()
        for i in chosen:
            nbrs = [j for j in adj[i] if sel[j]]
            if nbrs:
                avg[i] = co[nbrs].mean(axis=0)
        f = 0.35 if it % 2 == 0 else -0.36  # Taubin: relax without shrinking
        co[chosen] += f * (avg[chosen] - co[chosen])
    for i in chosen:
        ob.data.vertices[i].co = co[i]
    ob.data.update()
    print(f"[canon] relaxed {n} extremity verts ({iterations} Taubin passes)",
          file=sys.stderr)
    return n


def check_head_pivot(lm, joints, corrected):
    """Gate the Mixamo skeleton contract on Head/Neck pivot proportions.

    Mixamo's Head joint sits at the skull base (~0.88-0.90 of head top), not
    high on the forehead. A high pivot leaves the jaw below the rotating Head
    bone, so a normal Mixamo head turn shears the lower face. Report the raw
    deviation even when the correction was applied so it stays auditable.
    """
    raw_head = float(lm.get("head", [0, 0, 0])[1])
    top = float(lm.get("headTop", [0, 0, 1])[1])
    raw_ratio = raw_head / max(top, 1e-6)
    final_ratio = joints["Head"].y / max(joints["HeadTop_End"].y, 1e-6)
    gap = joints["Head"].y - joints["Neck"].y
    flags = []
    if raw_ratio > 0.92:
        flags.append(f"head pivot at {raw_ratio:.3f} of head top (> 0.92)")
    if gap < 0.05 or gap > 0.20:
        flags.append(f"neck length {gap:.3f} outside 0.05-0.20 m")
    return {"rawRatio": round(raw_ratio, 3),
            "finalRatio": round(final_ratio, 3),
            "neckGap": round(gap, 3),
            "corrected": bool(corrected), "flags": flags}


def validate_arm_landmarks(ob, lm):
    """Reject arm joints that fold back on themselves.

    landmark_lib traces arms from per-height slices, which is right for
    hanging/bent arms but wrong for a horizontal T-pose: every slice through
    the arm contains the whole outstretched limb, so its centroid lands
    mid-arm. The resulting 'wrist' sits INBOARD of the 'elbow'; tpose_normalise
    then rotates the forearm ~135 deg and drags chest vertices into a sail.

    For high, outward-going arms, check that elbow -> wrist continues away
    from the shoulder rather than folding back, and that the wrist is out near
    the mesh's arm tip. When it doesn't, replace all arm joints with the
    symmetric horizontal-centreline measurement (the same fallback the
    containment gate uses). Must be called BEFORE normalise(), which changes
    the coordinates measured_arm_landmarks works in.
    """
    import numpy as np
    H = float(lm.get("height", 1.8))
    reasons = []
    for side in ("l", "r"):
        keys = (f"arm_{side}", f"forearm_{side}", f"hand_{side}")
        if any(k not in lm for k in keys):
            continue
        a, f, h = (np.array(lm[k], dtype=float) for k in keys)
        v1, v2 = f - a, h - f
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 0.02 * H or n2 < 0.02 * H:
            continue
        # upper-arm and elbow high, elbow outboard of shoulder => T-pose arms
        if not (a[1] > 0.68 * H and f[1] > 0.62 * H and
                abs(f[0]) - abs(a[0]) > 0.03 * H):
            continue
        cosang = float(np.dot(v1, v2) / (n1 * n2))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        if ang > 90.0:
            reasons.append(f"{side}: elbow-to-wrist folds back {ang:.0f} deg")
        elif abs(h[0]) < abs(f[0]) + 0.02 * H:
            reasons.append(f"{side}: wrist {abs(h[0]):.3f} not outboard of "
                           f"elbow {abs(f[0]):.3f}")
    if reasons:
        fix = measured_arm_landmarks(ob, lm)
        if fix:
            print(f"[canon] arm landmark gate: {'; '.join(reasons)}; "
                  f"using measured horizontal centreline", file=sys.stderr)
            print("[canon] arm landmarks replaced: " + str(
                {k: [round(x, 3) for x in v] for k, v in fix.items()}),
                file=sys.stderr)
            lm.update(fix)
        else:
            print("[canon] arm landmark gate FAILED to find a centreline "
                  f"fallback: {'; '.join(reasons)}", file=sys.stderr)
    return reasons


def measure_hand_specs(ob, arm):
    """Measure finger axes from a high-detail hand mesh (PCA + 1D k-means).

    Returns {side: {digit: (knuckle, direction, (len1, len2, len3, len4))}} or
    None when the hand region is too thin to resolve (older paddle hands).
    Four segment lengths follow Mixamo's phalanx proportions (measured on
    idle.fbx: index 0.31/0.24/0.23/0.22, thumb 0.33/0.27/0.20/0.20 of the
    digit's total length) while the knuckle/direction stay fitted to the mesh.
    """
    import numpy as np

    out = {}
    for side in ("Left", "Right"):
        hb, fb = arm.data.bones.get(side + "Hand"), arm.data.bones.get(side + "ForeArm")
        if hb is None or fb is None:
            return None
        wrist = np.asarray(arm.matrix_world @ hb.head_local, dtype=float).reshape(-1)[:3]
        fore = np.asarray(arm.matrix_world @ fb.head_local, dtype=float).reshape(-1)[:3]
        d = wrist - fore
        if np.linalg.norm(d) < 1e-6:
            return None
        d /= np.linalg.norm(d)
        pts = np.array([ob.matrix_world @ v.co for v in ob.data.vertices])
        rel = pts - wrist
        along = rel @ d
        sel = (along > 0.005) & (along < 0.16) & (np.linalg.norm(rel, axis=1) < 0.19)
        P = pts[sel]
        if len(P) < 300:
            return None
        # Palm plane: two dominant PCA axes, normal is the thinnest.
        c = P.mean(axis=0)
        w, V = np.linalg.eigh(np.cov((P - c).T))
        order = np.argsort(w)[::-1]
        e1, e2 = V[:, order[0]], V[:, order[1]]
        if float(np.dot(e1, d)) < 0:
            e1 = -e1
        u = (P - c) @ e1
        v = (P - c) @ e2
        distal = u > np.percentile(u, 65)
        if distal.sum() < 60:
            return None
        # 1D k-means over the spread axis: five digits.
        centres = np.percentile(v[distal], [5, 27, 50, 73, 95])
        for _ in range(8):
            lab = np.abs(v[distal, None] - centres[None, :]).argmin(axis=1)
            for k in range(5):
                if (lab == k).any():
                    centres[k] = v[distal][lab == k].mean()
        order = np.argsort(centres)
        centres = centres[order]
        specs = []
        for k in range(5):
            lab = np.abs(v[distal] - centres[k]).argmin()
            members = np.abs(v - centres[k]) < max(0.006, 0.25 * np.median(np.diff(centres)))
            Q = P[members & (u > 0)]
            if len(Q) < 12:
                return None
            qa = (Q - c) @ e1
            tip = Q[qa >= np.percentile(qa, 92)].mean(axis=0)
            knuckle = Q[qa <= np.percentile(qa, 20)].mean(axis=0)
            length = float(np.linalg.norm(tip - knuckle))
            if length < 0.012:
                return None
            direction = (tip - knuckle) / length
            specs.append((centres[k], knuckle, direction, length))
        # Thumb = shortest digit; the other four are ordered along e2.
        thumb_i = int(np.argmin([s[3] for s in specs]))
        digits = ["Index", "Middle", "Ring", "Pinky"]
        rest = [s for i, s in enumerate(specs) if i != thumb_i]
        # Map by lateral order; mirrored hands invert the sequence.
        if side == "Right":
            rest = rest[::-1]
        out[side] = {}
        for name, (_, knuckle, direction, length) in zip(digits, rest):
            out[side][name] = (Vector(knuckle), Vector(direction),
                               (length * 0.31, length * 0.24,
                                length * 0.23, length * 0.22))
        _, knuckle, direction, length = specs[thumb_i]
        out[side]["Thumb"] = (Vector(knuckle), Vector(direction),
                              (length * 0.33, length * 0.27,
                               length * 0.20, length * 0.20))
    print("[canon] measured finger bones from mesh geometry", file=sys.stderr)
    return out


def add_finger_bones(ob, arm, measured=None):
    """Add Mixamo-compatible finger chains: four phalanges per digit, each
    parented to the previous one (Hand -> Index1 -> Index2 -> Index3 -> Index4),
    with Mixamo's LeftHandIndex1 naming. The Mixamo FBX animates 40 finger
    bones (measured: 400 finger fcurves in walking.fbx) and the clip baker maps
    by name, so matching both the chain and the names picks that motion up.
    Knuckles/directions come from the mesh (measured) or a procedural fan;
    segment proportions come from Mixamo. Weighting is handled separately by
    weight_hands — the 1.2 cm voxel proxy cannot resolve fingers."""
    for side in ("Left", "Right"):
        hb = arm.data.bones.get(f"{side}Hand")
        fb = arm.data.bones.get(f"{side}ForeArm")
        if hb is None or fb is None:
            continue
        wrist = hb.head_local.copy()
        d = wrist - fb.head_local
        if d.length < 1e-4:
            continue
        d.normalize()
        if measured and side in measured:
            bpy.context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode="EDIT")
            eb = arm.data.edit_bones
            hand_e = eb[f"{side}Hand"]
            for digit, (base, direction, lengths) in measured[side].items():
                p = base.copy()
                prev = hand_e
                for i, L in enumerate(lengths, 1):
                    b = eb.new(f"{side}Hand{digit}{i}")
                    b.head = p
                    b.tail = p + direction * L
                    b.roll = 0.0
                    b.parent = prev
                    b.use_connect = False
                    prev = b
                    p = b.tail
            bpy.ops.object.mode_set(mode="OBJECT")
            continue
        fwd = Vector((0.0, -1.0, 0.0))            # canonical forward (-Y)
        fwd = fwd - d * fwd.dot(d)                # forward within the hand plane
        if fwd.length < 1e-4:
            continue
        fwd.normalize()
        # index side of the hand: left palm-down thumb points forward,
        # right thumb backward — mirror the fan per side
        s = fwd * (1.0 if side == "Left" else -1.0)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        eb = arm.data.edit_bones
        hand_e = eb[f"{side}Hand"]

        def chain(prefix, base, direction, lengths):
            prev = hand_e
            p = base.copy()
            for i, L in enumerate(lengths, 1):
                b = eb.new(f"{side}Hand{prefix}{i}")
                b.head = p
                b.tail = p + direction * L
                b.roll = 0.0
                b.parent = prev
                b.use_connect = False
                prev = b
                p = b.tail

        base0 = wrist + d * 0.035
        for name, off in (("Index", 0.026), ("Middle", 0.009),
                          ("Ring", -0.009), ("Pinky", -0.027)):
            fan = (d + s * (off / 0.026) * 0.15).normalized()
            chain(name, base0 + s * off, fan,
                  (0.038, 0.029, 0.028, 0.027))
        tdir = (d * 0.45 + s * 0.85).normalized()
        chain("Thumb", wrist + d * 0.018 + s * 0.030, tdir,
              (0.041, 0.034, 0.026, 0.025))
        bpy.ops.object.mode_set(mode="OBJECT")
    print("[canon] finger bones: 20 per hand (Mixamo chains)", file=sys.stderr)


def rig_tail(ob, arm):
    """Give tail-like appendages their own bone chain instead of letting the
    leg bones drag them (user-visible on fox-mascot: the tail was weighted to
    RightUpLeg/RightLeg and swung with every step).

    v2 — fork-aware and fragmentation-proof. v1 grew its reweight set over
    mesh connected-components, but these AI sculptures are FRAGMENTED
    (fox-mascot: 527 surface shards), so components are arbitrary shard
    unions: v1 bound only the tail's upper prong to Tail1-4 and left the
    lower prong (946 verts) on RightLeg — the fork tore along that weight
    boundary every step. v2 instead seeds on leg-claimed verts behind and
    below the pelvis and FLOOD-FILLS by spatial proximity (2.5 cm hops,
    crossing shard gaps) through every vert that stays clear of the
    leg-bone segments, so the tail is captured whole whatever its weights
    or connectivity; the flooded core is clustered by spatial proximity
    into prong blobs — one blob per prong, a shared short trunk when there
    are several — and each blob gets its own chain along its own principal
    axis; every flooded vert is
    reweighted onto the new chain with a Hips blend at the root, so no leg
    weight survives inside the tail and the rump junction stays smooth.
    No-op when no tail-sized region is found: the volume must reach well
    below the pelvis, which keeps the chain off tailless humanoids."""
    import numpy as np
    from mathutils import Vector
    from mathutils.kdtree import KDTree
    names = [g.name for g in ob.vertex_groups]
    legs = [n for n in ("RightUpLeg", "RightLeg", "LeftUpLeg", "LeftLeg")
            if n in names]
    if not legs:
        return
    me = ob.data
    nv = len(me.vertices)
    a = np.empty(nv * 3)
    me.vertices.foreach_get("co", a)
    co = a.reshape(-1, 3)
    wleg = np.zeros(nv)
    for tgt in legs:
        gi = names.index(tgt)
        for v in me.vertices:
            for ge in v.groups:
                if ge.group == gi:
                    wleg[v.index] += ge.weight
    hips_b = arm.data.bones.get("Hips")
    if hips_b is None:
        return
    hips = np.array(arm.matrix_world @ hips_b.head_local)
    # distance from every vert to the nearest leg-bone SEGMENT (3D — prongs
    # hug the leg surface, so a 2D circle around the bone midpoint cannot
    # separate them); this gate keeps the flood inside the tail, out of the
    # legs
    seg_pts = []
    for n in legs:
        b = arm.data.bones[n]
        seg_pts.append((np.array(arm.matrix_world @ b.head_local),
                        np.array(arm.matrix_world @ b.tail_local)))

    def seg_dists(s0, s1):
        ab = s1 - s0
        L2 = float(ab @ ab) or 1e-12
        t = np.clip((co - s0) @ ab / L2, 0.0, 1.0)
        return np.linalg.norm(co - (s0 + t[:, None] * ab), axis=1)

    dleg = np.minimum.reduce([seg_dists(s0, s1) for s0, s1 in seg_pts])
    # seeds: leg-claimed, behind the body (Blender front is -Y), well below
    # the pelvis top, clear of the legs
    seed_m = ((wleg > 0.4) & (co[:, 1] > hips[1] + 0.06) &
              (co[:, 2] < hips[2] - 0.25) & (dleg > 0.07))
    if int(seed_m.sum()) < 60:
        return
    kd = KDTree(nv)
    for i in range(nv):
        kd.insert(co[i], i)
    kd.balance()
    # proximity flood: crosses fragmentation gaps and claims the whole tail
    flooded = np.zeros(nv, dtype=bool)
    frontier = list(np.where(seed_m)[0])
    flooded[frontier] = True
    z_cap = hips[2] - 0.10      # the tail stays under the pelvis top
    y_floor = hips[1] - 0.02    # and behind the body
    while frontier:
        new = []
        for i in frontier:
            for (_, j, _) in kd.find_range(co[i], 0.025):
                if flooded[j] or dleg[j] <= 0.045:
                    continue
                if co[j][2] > z_cap or co[j][1] < y_floor:
                    continue
                if wleg[j] <= 0.25:
                    # Hips/spine-owned skin only bridges where it sits
                    # between tail skin (shard gaps); free rump stays put
                    near_tail = any(flooded[k] and wleg[k] > 0.25
                                    for (_, k, _) in kd.find_range(co[j], 0.05))
                    if not near_tail:
                        continue
                flooded[j] = True
                new.append(j)
        frontier = new
    fidx = np.where(flooded)[0]
    if len(fidx) < 400:
        return
    fco = co[fidx]
    # a tail hangs WELL below the pelvis (fox: 1.19 below the Hips joint);
    # hip/skirt armour only reaches ~0.40 — this gate keeps the chain off
    # tailless humanoids
    if (hips[2] - fco[:, 2].min()) < 0.45:
        return
    # appendage gate: the region must hang CLEAR of the legs. Garments and
    # limb backs hug the leg bones — rebinding them to the static tail
    # chain splits the animated limb surface and tears every step
    # (measured walk p99 1.6 -> 3.5 on the astronaut's suit-leg backs, the
    # samurai's hakama and the robot's rear; their tail regions sit at
    # median 0.14-0.19 from the leg segments). A real tail hangs clear:
    # fox-mascot median 0.52. Gate at 0.35.
    if float(np.median(dleg[fidx])) < 0.35:
        print(f"[canon] rig_tail: skipped — region hugs the legs "
              f"(median clearance {float(np.median(dleg[fidx])):.2f} < 0.35)",
              file=sys.stderr)
        return
    core_m = wleg[fidx] > 0.25
    cco = fco[core_m]
    core_idx = fidx[core_m]
    # ── chain fit: spatial blobs = prongs; one chain per blob ──────────────
    # A forked tail's prongs diverge along DIFFERENT directions (the fox's
    # upper prong curls up while the lower hangs down), so a single global
    # axis cannot parameterize both — band slicing along one PCA axis
    # starved the second prong (its strand never accumulated bands). Cluster
    # the core by spatial proximity instead: each blob is one prong (or an
    # unforked tail), and each gets its own chain fitted along its own
    # principal axis from its own root.
    mu = cco.mean(0)
    _, _, vt = np.linalg.svd(cco - mu, full_matrices=False)
    axis = vt[0]
    if float(axis @ (mu - hips)) < 0:
        axis = -axis
    root_i = int(core_idx[np.argmin(np.linalg.norm(cco - hips, axis=1))])
    root = co[root_i]

    parent = list(range(len(cco)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    cell = 0.04
    grid = {}
    for k in range(len(cco)):
        grid.setdefault(tuple(np.floor(cco[k] / cell).astype(int)), []).append(k)
    for key, members in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    other = grid.get((key[0] + dx, key[1] + dy, key[2] + dz))
                    if not other:
                        continue
                    for a in members:
                        for b2 in other:
                            if b2 <= a:
                                continue
                            if np.linalg.norm(cco[a] - cco[b2]) < cell * 1.2:
                                ra, rb = find(a), find(b2)
                                if ra != rb:
                                    parent[ra] = rb
    from collections import Counter as _Counter
    labs = [find(k) for k in range(len(cco))]
    blobs = []
    for lab, cnt in _Counter(labs).most_common():
        if cnt < 250:
            continue
        blobs.append(np.array([k for k in range(len(cco)) if labs[k] == lab]))
        if len(blobs) >= 2:
            break

    if len(blobs) <= 1:
        # single tail: bands along the core's principal axis from the root
        ts = (cco - root) @ axis
        tmax = float(ts.max())
        if tmax < 0.20:
            return
        nb = max(3, int(np.ceil(tmax / 0.09)))
        band_edges = np.linspace(0.0, tmax, nb + 1)
        cens = []
        for b in range(nb):
            m = ((ts >= band_edges[b]) & (ts < band_edges[b + 1])) \
                if b < nb - 1 else (ts >= band_edges[b])
            if int(m.sum()) >= 8:
                cens.append(cco[m].mean(0))
        if len(cens) > 3:
            cens = [cens[int(round(k * (len(cens) - 1) / 3.0))]
                    for k in range(1, 4)]
        chains = {"": [root] + [np.array(c) for c in cens]}
    else:
        # forked: shared short trunk, then one chain per prong blob
        base = np.mean([cco[midx][np.argmin(
            np.linalg.norm(cco[midx] - hips, axis=1))] for midx in blobs],
            axis=0)
        chains = {}
        if np.linalg.norm(base - root) >= 0.06:
            chains[""] = [root, base]
        for i, midx in enumerate(blobs[:2]):
            bco2 = cco[midx]
            bmu = bco2.mean(0)
            _, _, bvt = np.linalg.svd(bco2 - bmu, full_matrices=False)
            baxis = bvt[0]
            if float(baxis @ (bmu - hips)) < 0:
                baxis = -baxis
            broot = bco2[np.argmin(np.linalg.norm(bco2 - hips, axis=1))]
            bts = (bco2 - broot) @ baxis
            btmax = float(bts.max())
            bnb = max(2, int(np.ceil(btmax / 0.10)))
            edges2 = np.linspace(0.0, btmax, bnb + 1)
            bcens = []
            for b in range(bnb):
                m = ((bts >= edges2[b]) & (bts < edges2[b + 1])) \
                    if b < bnb - 1 else (bts >= edges2[b])
                if int(m.sum()) >= 6:
                    bcens.append(bco2[m].mean(0))
            if not bcens:
                continue
            if len(bcens) > 3:
                bcens = [bcens[int(round(k * (len(bcens) - 1) / 3.0))]
                         for k in range(1, 4)]
            start = np.array(base) if chains.get("") else root
            chains["L" if i == 0 else "R"] = [start] + \
                [np.array(c) for c in bcens]
    # stride long chains down to <= 3 segments each
    fit_chains = {}
    for label, pts in chains.items():
        if len(pts) > 4:
            pts = [pts[int(round(k * (len(pts) - 1) / 3.0))] for k in range(4)]
        fit_chains[label] = [np.array(p) for p in pts]
    all_segs = []
    for label, pts in fit_chains.items():
        for k in range(len(pts) - 1):
            nm = f"Tail{label}{k + 1}" if label else f"Tail{k + 1}"
            all_segs.append((nm, pts[k], pts[k + 1]))

    # ── bones ──────────────────────────────────────────────────────────────
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    for b in list(eb):
        if b.name.startswith("Tail"):
            eb.remove(b)
    last_trunk = None
    cur_label = None
    parent_b = eb["Hips"]
    for nm, s0, s1 in all_segs:
        label = nm[4:5] if len(nm) > 4 and nm[4:5] in ("L", "R") else ""
        if label != cur_label:
            if label and last_trunk is not None:
                parent_b = last_trunk     # branches fork off the trunk end
            cur_label = label
        b = eb.new(nm)
        b.head = Vector(s0)
        b.tail = Vector(s1)
        b.roll = 0.0
        b.parent = parent_b
        b.use_connect = False
        if not label:
            parent_b = b
            last_trunk = b
    bpy.ops.object.mode_set(mode="OBJECT")

    # ── reweight EVERY flooded vert onto the chain (nearest 2 segments) ──
    gi = {g.name: g.index for g in ob.vertex_groups}
    for nm, _, _ in all_segs:
        if nm not in gi:
            ob.vertex_groups.new(name=nm)
            gi = {g.name: g.index for g in ob.vertex_groups}
    hips_gi = gi["Hips"]
    seg_arr = [(nm, np.asarray(s0, dtype=float), np.asarray(s1, dtype=float))
               for nm, s0, s1 in all_segs]
    n_weighted = 0
    for i in fidx:
        p = co[i]
        ds = []
        for nm, s0, s1 in seg_arr:
            ab = s1 - s0
            L2 = float(ab @ ab) or 1e-12
            tt = float(np.clip((p - s0) @ ab / L2, 0.0, 1.0))
            ds.append((float(np.linalg.norm(p - (s0 + ab * tt))), nm))
        ds.sort()
        near = ds[:2]
        w = {nm: 1.0 / (dd + 0.03) ** 2 for dd, nm in near}
        tot = sum(w.values()) or 1.0
        # blend the root ring into Hips so the rump junction stays smooth
        w_hips = 0.5 * max(0.0, 1.0 - float(np.linalg.norm(p - root)) / 0.07)
        vv = me.vertices[i]
        for ge in list(vv.groups):
            ob.vertex_groups[ge.group].add([int(i)], 0.0, "REPLACE")
        for nm, wt in w.items():
            ob.vertex_groups[gi[nm]].add([int(i)],
                                         float(wt * (1.0 - w_hips) / tot),
                                         "REPLACE")
        if w_hips > 0:
            ob.vertex_groups[hips_gi].add([int(i)], float(w_hips), "REPLACE")
        n_weighted += 1
    fork_note = f" ({len(blobs)} prong blob(s))" if len(blobs) > 1 else ""
    print(f"[canon] rig_tail: {n_weighted} verts -> "
          f"{'+'.join(nm for nm, _, _ in all_segs)}{fork_note} "
          f"(bbox z {fco[:, 2].min():.2f}..{fco[:, 2].max():.2f})",
          file=sys.stderr)


def weight_hands(ob, arm):
    """Direct hand weighting: the voxel proxy cannot resolve fingers, so
    bone-heat + transfer leave the hand region on Hand/ForeArm (measured:
    508/710 hand verts carried >0.1 ForeArm before the finger bones).
    Overwrite hand verts with inverse-distance weights over the finger
    segments — the fallback_weights technique applied locally."""
    import numpy as np
    gi = {g.name: g.index for g in ob.vertex_groups}
    co = np.array([v.co[:] for v in ob.data.vertices])
    n_weighted = 0
    for side in ("Left", "Right"):
        hb = arm.data.bones.get(f"{side}Hand")
        fb = arm.data.bones.get(f"{side}ForeArm")
        if hb is None or fb is None:
            continue
        wrist = hb.head_local.copy()
        d = wrist - fb.head_local
        if d.length < 1e-4:
            continue
        d.normalize()
        rel = co - wrist
        lat = rel @ d
        segs = [(f"{side}Hand", wrist, hb.tail_local.copy())]
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            for i in (1, 2, 3, 4):
                b = arm.data.bones.get(f"{side}Hand{finger}{i}")
                if b is not None:
                    segs.append((f"{side}Hand{finger}{i}",
                                 b.head_local.copy(), b.tail_local.copy()))
        inhand = (lat > 0.004) & (np.linalg.norm(rel, axis=1) < 0.17)
        idx = np.where(inhand)[0]
        for i in idx:
            p = co[i]
            ds = []
            for name, a, b2 in segs:
                ab = b2 - a
                L2 = float(ab.dot(ab))
                t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, (p - a).dot(ab) / L2))
                ds.append((float(np.linalg.norm(p - (a + ab * t))), name))
            ds.sort()
            near = ds[:3]
            w = {nm: 1.0 / max(dd, 0.004) ** 4 for dd, nm in near}
            tot = sum(w.values()) or 1.0
            vv = ob.data.vertices[i]
            for ge in list(vv.groups):
                ob.vertex_groups[ge.group].add([int(i)], 0.0, "REPLACE")
            for nm, wt in w.items():
                c = gi.get(nm)
                if c is not None:
                    ob.vertex_groups[c].add([int(i)], float(wt / tot), "REPLACE")
            n_weighted += 1
    print(f"[canon] weight_hands: {n_weighted} verts bound to finger chains",
          file=sys.stderr)



# ── T-pose normalisation ───────────────────────────────────────────────────
# The Mixamo clips (Idle/Walk/Run) are authored relative to a T-pose, but
# these AI-generated meshes arrive in whatever pose the generator produced
# (arms angled down, bent elbows, hands tipped up, splayed fingers).
# Retargeting a T-pose-relative delta onto such a rest pose OVER-rotates the
# limbs: measured on the eight imports, the Idle upper arm landed 100-160 deg
# from vertical (i.e. swung past straight-down and INTO the body) instead of
# the intended ~55-65 deg down from horizontal. Baking a T-pose into both the
# mesh and the armature rest makes the clips land where Mixamo intends, and
# hands downstream consumers (the vtuber app's world-space IK) a canonical
# rest pose to aim from.
TPOSE_DIRS = {
    "LeftArm": (1, 0, 0), "LeftForeArm": (1, 0, 0), "LeftHand": (1, 0, 0),
    "RightArm": (-1, 0, 0), "RightForeArm": (-1, 0, 0), "RightHand": (-1, 0, 0),
    # Blender is Z-up: "down" is -Z (glTF export maps it to -Y)
    "LeftUpLeg": (0, 0, -1), "LeftLeg": (0, 0, -1),
    "RightUpLeg": (0, 0, -1), "RightLeg": (0, 0, -1),
}
# parents before children: each bone is aimed in the pose the parent left it
TPOSE_ORDER = ["LeftArm", "LeftForeArm", "LeftHand",
               "RightArm", "RightForeArm", "RightHand",
               "LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg"]


def apply_modifier_keep_shapekeys(ob, mod_name):
    """modifier_apply refuses shape-keyed meshes, but the exporter re-emits
    morphs (export_morph=bool(ob.data.shape_keys)) — VRM inputs legitimately
    ship expression keys. Strip -> apply -> rebuild: the T-pose bake moves
    the BODY while face verts are rigidly bound to the head bone, so the
    stored expression deltas stay valid against the new rest positions."""
    keys = ob.data.shape_keys
    if keys is None or not len(keys.key_blocks):
        bpy.ops.object.modifier_apply(modifier=mod_name)
        return
    n = len(ob.data.vertices)

    def as_arr(seq):
        out = np.empty(n * 3, dtype=np.float64)
        seq.foreach_get("co", out)
        return out.reshape(n, 3)

    basis = keys.key_blocks[0]
    saved = []
    for kb in keys.key_blocks[1:]:
        ref = kb.relative_key if kb.relative_key is not None else basis
        saved.append((kb.name, as_arr(kb.data) - as_arr(ref.data)))
    # bpy.ops strip+apply both poll-fail in background mode; the depsgraph
    # evaluation bakes the posed basis (keys consumed) and drops the key
    # containers in one step. Armature is the only modifier here.
    ob.hide_set(False)
    ob.hide_viewport = False
    deps = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(deps)
    evaluated = bpy.data.meshes.new_from_object(ev, depsgraph=deps,
                                                preserve_all_data_layers=True)
    print(f"[canon] depsgraph mesh: {len(evaluated.vertices)} verts "
          f"(source {len(ob.data.vertices)})")
    ob.modifiers.clear()
    ob.data = evaluated
    new_base = np.empty(n * 3, dtype=np.float64)
    ob.data.vertices.foreach_get("co", new_base)
    new_base = new_base.reshape(n, 3)
    ob.shape_key_add(name="Basis", from_mix=False)
    for nm, delta in saved:
        kb = ob.shape_key_add(name=nm, from_mix=False)
        kb.data.foreach_set("co", (new_base + delta).ravel())
    print(f"[canon] preserved {len(saved)} shape keys through {mod_name} bake")


def tpose_normalise(ob, arm):
    """Aim the limb bones at a T-pose, bake that deformation into the mesh,
    make it the armature rest pose and re-bind. Returns the rotation applied
    per bone (degrees) for the report."""
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    applied = {}
    for name in TPOSE_ORDER:
        pb = arm.pose.bones.get(name)
        if pb is None:
            continue
        bpy.context.view_layer.update()
        cur = (pb.tail - pb.head).normalized()
        tgt = Vector(TPOSE_DIRS[name]).normalized()
        q = cur.rotation_difference(tgt)
        applied[name] = round(math.degrees(q.angle), 1)
        rot = q @ pb.matrix.to_quaternion()
        pb.matrix = Matrix.Translation(pb.head) @ rot.to_matrix().to_4x4()
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")

    # 1. bake the posed geometry into the mesh
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    apply_modifier_keep_shapekeys(ob, "Armature")
    # 2. the pose becomes the rest pose
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    # 3. re-bind the (now T-posed) mesh to the (now T-posed) rest pose
    bind(ob, arm)
    return applied



def limb_mesh_dir(ob, bone_name, head, min_weight=0.5, min_verts=8):
    """Direction of the MESH segment dominantly weighted to `bone_name`,
    measured from the bone's head to the mean of its vertices."""
    g = ob.vertex_groups.get(bone_name)
    if g is None:
        return None
    idx = g.index
    tot = Vector((0.0, 0.0, 0.0))
    n = 0
    for v in ob.data.vertices:
        for ge in v.groups:
            if ge.group == idx and ge.weight >= min_weight:
                tot += v.co
                n += 1
                break
    if n < min_verts:
        return None
    d = (tot / n) - head
    return d.normalized() if d.length > 1e-4 else None


def straighten_limbs(ob, arm, max_arm_deg=85.0, max_leg_deg=40.0):
    """Un-bend limb geometry that was MODELLED bent (a knight holding a sword,
    a samurai in a ready stance).

    The T-pose bake aligns the BONES; this aligns the MESH to them. For each
    elbow/knee the vertices weighted to the distal segment are rotated about
    the joint by the angle between the distal mesh direction and the proximal
    bone direction, blended per vertex by its skin weight so the crease bends
    smoothly instead of shearing. Returns the measured bend per joint."""
    report = {}
    for side in ("Left", "Right"):
        # ── elbow ──────────────────────────────────────────────────────────
        upper, fore, hand = f"{side}Arm", f"{side}ForeArm", f"{side}Hand"
        if fore in arm.data.bones and upper in arm.data.bones:
            elbow = arm.data.bones[fore].head_local
            shoulder = arm.data.bones[upper].head_local
            up_dir = (elbow - shoulder).normalized()
            fore_dir = limb_mesh_dir(ob, fore, elbow)
            if fore_dir is not None:
                q = fore_dir.rotation_difference(up_dir)
                ang = math.degrees(q.angle)
                report[f"{side}Elbow"] = round(ang, 1)
                if ang >= 1.0:
                    if ang > max_arm_deg:
                        q = Quaternion().slerp(q, max_arm_deg / ang)
                    g_f = ob.vertex_groups.get(fore)
                    g_h = ob.vertex_groups.get(hand) if hand in arm.data.bones else None
                    idxs = {g.index for g in (g_f, g_h) if g is not None}
                    for v in ob.data.vertices:
                        w = 0.0
                        for ge in v.groups:
                            if ge.group in idxs:
                                w += ge.weight
                        if w <= 0.0:
                            continue
                        v.co = elbow + Quaternion().slerp(q, min(1.0, w)) @ (v.co - elbow)
        # ── knee ───────────────────────────────────────────────────────────
        thigh, shank, foot = f"{side}UpLeg", f"{side}Leg", f"{side}Foot"
        if shank in arm.data.bones and thigh in arm.data.bones:
            knee = arm.data.bones[shank].head_local
            hip = arm.data.bones[thigh].head_local
            thigh_dir = (knee - hip).normalized()
            shank_dir = limb_mesh_dir(ob, shank, knee)
            if shank_dir is not None:
                q = shank_dir.rotation_difference(thigh_dir)
                ang = math.degrees(q.angle)
                report[f"{side}Knee"] = round(ang, 1)
                if ang >= 1.0:
                    if ang > max_leg_deg:
                        q = Quaternion().slerp(q, max_leg_deg / ang)
                    g_s = ob.vertex_groups.get(shank)
                    g_f = ob.vertex_groups.get(foot) if foot in arm.data.bones else None
                    idxs = {g.index for g in (g_s, g_f) if g is not None}
                    for v in ob.data.vertices:
                        w = 0.0
                        for ge in v.groups:
                            if ge.group in idxs:
                                w += ge.weight
                        if w <= 0.0:
                            continue
                        v.co = knee + Quaternion().slerp(q, min(1.0, w)) @ (v.co - knee)
    return report


def rebalance_pelvis(ob, hip_z, lo_off=-0.02, hi_off=0.10):
    """Move thigh weight above the hip line to Hips on a smooth ramp.

    Bone-heat hands the thighs the pelvis: measured on the imports, the thigh
    bones own vertices up to 15 cm ABOVE the hip pivot (street-kid: 995 verts,
    top y=1.03 against a 0.88 pivot) while Hips owns 3 vertices — so the waist
    geometry swings with each leg, which reads as "the legs are hinged at the
    waist". The ramp keeps the hip crease bending with the thigh."""
    groups = {g.name: g for g in ob.vertex_groups}
    hips = groups.get("Hips")
    if hips is None:
        return 0
    # Blender is Z-up: height is v.co.z (the glTF export maps it to Y)
    lo, hi = hip_z + lo_off, hip_z + hi_off
    moved = 0
    for v in ob.data.vertices:
        y = v.co.z
        if y <= lo:
            continue
        t = min(1.0, (y - lo) / (hi - lo))
        for name in ("LeftUpLeg", "RightUpLeg"):
            g = groups.get(name)
            if g is None:
                continue
            for ge in list(v.groups):
                if ge.group != g.index or ge.weight <= 0.0:
                    continue
                take = ge.weight * t
                if take <= 0.0:
                    continue
                g.add([v.index], ge.weight - take, "REPLACE")
                hips.add([v.index], take, "ADD")
                moved += 1
    return moved


# ── measurement ────────────────────────────────────────────────────────────
def rest_edges(ob):
    verts = [v.co.copy() for v in ob.data.vertices]
    edges = [(e.vertices[0], e.vertices[1]) for e in ob.data.edges]
    lengths = np.array([(verts[a] - verts[b]).length for a, b in edges])
    # Drop degenerate micro-edges: a 0.1 mm edge stretching to 5 mm is a
    # ratio of 50 and would dominate the max without meaning anything.
    keep = lengths > 0.003
    return [e for e, k in zip(edges, keep) if k], lengths[keep]


def deformed_coords(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    eo = ob.evaluated_get(dg)
    me = eo.to_mesh()
    out = np.empty((len(me.vertices), 3))
    for i, v in enumerate(me.vertices):
        out[i] = tuple(v.co)
    eo.to_mesh_clear()
    return out


def edge_metrics(ob, edges, rest_lengths):
    co = deformed_coords(ob)
    if not np.isfinite(co).all():
        return {"nan": True}
    lengths = np.array([np.linalg.norm(co[a] - co[b]) for a, b in edges])
    ratio = lengths / rest_lengths
    # tear locator: when a pose stretches an edge past 3x, report where and
    # which bone weights straddle the seam (head_turn max was 17 on
    # fox-mascot and the location was invisible in clay renders)
    if ratio.max() > 3.0:
        worst = int(np.argmax(ratio))
        ea, eb2 = int(edges[worst][0]), int(edges[worst][1])

        def _top(vi):
            gs = sorted(((ge.weight, ob.vertex_groups[ge.group].name)
                         for ge in ob.data.vertices[vi].groups),
                        reverse=True)[:2]
            return ",".join(f"{n}:{round(w, 2)}" for w, n in gs)

        print(f"[canon] tear {ratio[worst]:.1f}x at "
              f"({co[ea][0]:+.2f},{co[ea][1]:+.2f},{co[ea][2]:+.2f})->"
              f"({co[eb2][0]:+.2f},{co[eb2][1]:+.2f},{co[eb2][2]:+.2f}) "
              f"A[{_top(ea)}] B[{_top(eb2)}]", file=sys.stderr)
    return {
        "p50": round(float(np.percentile(ratio, 50)), 3),
        "p95": round(float(np.percentile(ratio, 95)), 3),
        "p99": round(float(np.percentile(ratio, 99)), 3),
        "max": round(float(ratio.max()), 3),
        "over_1_5": round(float((ratio > 1.5).mean()), 4),
        "min_y": round(float(co[:, 1].min() if False else co[:, 2].min()), 4),
    }


# ── validation poses ───────────────────────────────────────────────────────
# Each pose is a list of (bone, [(global_axis, degrees)]). Rotations are
# applied hierarchically, which is what a real animation does.
# Axes are Blender world axes: X = left/right, Y = depth (front is -Y),
# Z = up. The rig is built in that space, so abduction is a Y rotation,
# flexion an X rotation, and twist/head-turn a Z rotation.
POSES = {
    "rest": [],
    "arms_out": [("LeftArm", [("Y", -78)]), ("RightArm", [("Y", 78)])],
    "arms_up": [("LeftArm", [("Y", -160)]), ("RightArm", [("Y", 160)])],
    "arms_forward": [("LeftArm", [("X", -80)]), ("RightArm", [("X", -80)])],
    "elbows_90": [("LeftArm", [("Y", -78)]), ("RightArm", [("Y", 78)]),
                  ("LeftForeArm", [("Z", -88)]), ("RightForeArm", [("Z", 88)])],
    "hips_flex": [("LeftUpLeg", [("X", -70)]), ("RightUpLeg", [("X", -55)])],
    "knees_bend": [("LeftLeg", [("X", 95)]), ("RightLeg", [("X", 80)])],
    "squat": [("LeftUpLeg", [("X", -55)]), ("RightUpLeg", [("X", -55)]),
              ("LeftLeg", [("X", 85)]), ("RightLeg", [("X", 85)]),
              ("Spine", [("X", 12)])],
    "twist": [("Spine1", [("Z", 18)]), ("Spine2", [("Z", 20)])],
    "head_turn": [("Head", [("Z", 45)]), ("Neck", [("Z", 15)])],
    "wave": [("LeftArm", [("Y", -150)]), ("LeftForeArm", [("Z", -40)]),
             ("LeftHand", [("Z", 20)])],
}

# joints whose world position proves a pose actually happened
POSE_PROBES = {
    "arms_out": [("LeftHand", "x"), ("LeftHand", "z")],
    "arms_up": [("LeftHand", "z"), ("RightHand", "z")],
    "arms_forward": [("LeftHand", "y")],
    "elbows_90": [("LeftHand", "y")],
    "hips_flex": [("LeftFoot", "y"), ("LeftFoot", "z")],
    "knees_bend": [("LeftFoot", "z")],
    "squat": [("LeftFoot", "z")],
    "head_turn": [("HeadTop_End", "x")],
}


def probe_joints(arm, bones):
    out = {}
    for name, axis in bones:
        pb = arm.pose.bones.get(name)
        if not pb:
            continue
        p = arm.matrix_world @ pb.head
        out[f"{name}.{axis}"] = round(float(getattr(p, axis)), 3)
    return out


def apply_pose(arm, spec_pose):
    be.reset_pose(arm)
    for bone, rots in spec_pose:
        pb = arm.pose.bones.get(bone)
        if not pb:
            continue
        be.global_rot(pb, [(axis, math.radians(deg)) for axis, deg in rots])
    bpy.context.view_layer.update()


# ── rendering ──────────────────────────────────────────────────────────────
def setup_render(ob, res=512):
    scn = bpy.context.scene
    scn.render.engine = "BLENDER_WORKBENCH"
    scn.display.shading.light = "STUDIO"
    scn.display.shading.color_type = "OBJECT"
    scn.display.shading.show_shadows = True
    scn.display.shading.show_cavity = True
    scn.render.resolution_x = res
    scn.render.resolution_y = res
    ob.color = (0.58, 0.60, 0.66, 1)
    vs = [ob.matrix_world @ v.co for v in ob.data.vertices]
    lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    centre = (lo + hi) / 2
    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(hi.z - lo.z, hi.x - lo.x, hi.y - lo.y) * 1.35
    cam = bpy.data.objects.new("cam", cam_data)
    scn.collection.objects.link(cam)
    scn.camera = cam
    return cam, centre


def render_view(cam, centre, view, path):
    d = 6.0
    if view == "front":
        cam.location = centre + Vector((0, -d, 0))
        cam.rotation_euler = (math.radians(90), 0, 0)
    elif view == "side":
        cam.location = centre + Vector((d, 0, 0))
        cam.rotation_euler = (math.radians(90), 0, math.radians(90))
    else:
        cam.location = centre + Vector((d * 0.7, -d * 0.7, 0.4 * d))
        cam.rotation_euler = (math.radians(75), 0, math.radians(45))
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def verify_glb(path):
    """Parse the exported GLB and report skin/animation presence."""
    import struct
    with open(path, "rb") as f:
        data = f.read()
    magic, ver, length = struct.unpack("<III", data[:12])
    off = 12
    chunks = []
    while off < length:
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        off += 8
        chunks.append((ctype, data[off:off + clen]))
        off += clen
    j = json.loads(chunks[0][1].decode("utf-8"))
    prims = [p for m in j.get("meshes", []) for p in m.get("primitives", [])]
    skinned = all("JOINTS_0" in p["attributes"] for p in prims)
    return {
        "bytes": length,
        "nodes": len(j.get("nodes", [])),
        "skins": len(j.get("skins", [])),
        "skinJoints": len(j["skins"][0]["joints"]) if j.get("skins") else 0,
        "animations": [a.get("name") for a in j.get("animations", [])],
        "meshes": len(j.get("meshes", [])),
        "allPrimsSkinned": skinned,
    }


# ── per-model build ────────────────────────────────────────────────────────
def import_model(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # VRM containers are glTF: the importer needs a .glb/.gltf extension
    tmp = None
    if path.lower().endswith(".vrm"):
        import shutil
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".glb", delete=False)
        tmp.close()
        shutil.copyfile(path, tmp.name)
        path = tmp.name
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    # re-rigging support: sculptures may carry a fake/placeholder armature
    # (all weights on hips) — strip it so the measured rig starts clean
    for o in [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]:
        bpy.data.objects.remove(o, do_unlink=True)
    for o in meshes:
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        o.vertex_groups.clear()
        o.parent = None
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = "body"
    LL.apply_transforms(ob)
    if tmp:
        os.unlink(tmp.name)
    return ob


def normalise(ob, norm):
    s = norm["scale"]
    cx, y0, cz = norm["origin"]
    ob.scale = (s, s, s)
    ob.location = (-cx * s, cz * s, -y0 * s)
    bpy.context.view_layer.update()
    LL.apply_transforms(ob)


def build(model_id, src_path=None):
    path = src_path or os.path.join(GLB_DIR, f"{model_id}.glb")
    if not os.path.exists(path):
        raise RuntimeError(f"missing {path}")
    ob = import_model(path)
    lm, ldiag = LL.detect(ob, 1.8)
    # Facing normalisation: the landmark labeller and the Mixamo retargeter
    # both assume the canonical convention (character faces +Z in Y-up, i.e.
    # -Y in Blender space; +X = anatomical left). Scenario GLBs already do;
    # VRM/pixal3d sculptures face the opposite way (-Z in glTF). Without this
    # turn their L/R labels come out anatomically mirrored and every clip
    # plays front-to-back flipped. Measured from the detected toe direction.
    if "toe_l" in lm and "foot_l" in lm and lm["toe_l"][2] - lm["foot_l"][2] < 0:
        print(f"[canon] {model_id}: input faces -Z (Y-up); turning 180 deg to canonical convention", file=sys.stderr)
        for v in ob.data.vertices:
            v.co.x = -v.co.x
            v.co.y = -v.co.y
        ob.data.update()
        lm, ldiag = LL.detect(ob, 1.8)
    # Small-mesh fallback: tiny inputs can leave the tracer with partial
    # landmarks; fill missing keys before the containment gate consumes them.
    ensure_landmarks(lm, ob)
    # Arm fallback: when the medial-axis tracer mis-traces an arm (measured by
    # the containment gate), replace the arm landmarks with the symmetric
    # centreline measurement so the rig stays anatomically plausible.
    arm_fail = [k for k in ldiag.get("containment_fail", [])
                if any(seg.split("_")[0] in ("arm", "forearm", "hand")
                       for seg in k.split("-"))]
    if arm_fail:
        print(f"[canon] {model_id}: arm landmark containment failed {arm_fail};"
              f" measuring centreline fallback", file=sys.stderr)
        fix = measured_arm_landmarks(ob, lm)
        if fix:
            lm.update(fix)
            print(f"[canon] {model_id}: arm landmarks replaced: "
                  f"{ {k: [round(x, 3) for x in v] for k, v in fix.items()} }",
                  file=sys.stderr)
    # Horizontal/T-pose arms break the height-slice tracer (it returns a
    # mid-arm centroid as the wrist); repair those before normalising.
    arm_gate = validate_arm_landmarks(ob, lm)
    normalise(ob, lm["normalisation"])

    # optional surface smoothing for raw pixal3d sculptures (pre-skinning,
    # so weights are unaffected); default off keeps the stock flow unchanged
    smooth_report = None
    smooth_iters = int(arg("--smooth", "0"))
    if smooth_iters > 0:
        import rig_lib
        smooth_report = rig_lib.taubin_smooth(ob, iters=smooth_iters)
        print(f"[canon] {model_id}: taubin smoothing {smooth_report}", file=sys.stderr)

    joints = joint_positions(lm, ob, model_id)
    mixamo_pivot = bool(arg("--mixamo-head-pivot", False))
    head_pivot = check_head_pivot(lm, joints, mixamo_pivot)
    if head_pivot["flags"]:
        prefix = "[canon] head pivot gate: corrected: " if mixamo_pivot else \
                 "[canon] WARN head pivot gate: "
        print(prefix + "; ".join(head_pivot["flags"]), file=sys.stderr)
    arm = build_rig(joints)
    measured_fingers = (measure_hand_specs(ob, arm)
                        if arg("--measure-fingers", False) else None)
    add_finger_bones(ob, arm, measured_fingers)

    proxy = LL.make_proxy(ob, voxel=0.012)
    heat_ok = bone_heat_weights(proxy, arm)
    if not heat_ok:
        fallback_weights(proxy, arm)
    transfer_weights(proxy, ob, arm, sharpen=float(arg("--sharpen", "2.0")))
    weight_hands(ob, arm)
    rig_tail(ob, arm)
    # detach and remove the proxy; its weights are already transferred
    proxy.parent = None
    bpy.data.objects.remove(proxy, do_unlink=True)
    bind(ob, arm)
    rigidify_head(ob, arm, face_rigid=bool(arg("--head-face-rigid", False)))

    # canonical rest pose: the clips below are T-pose-relative
    tpose_applied = {} if arg("--skip-tpose", False) else tpose_normalise(ob, arm)
    straighten_applied = ({} if arg("--skip-straighten", False)
                          else straighten_limbs(ob, arm))
    hip_z = arm.data.bones["LeftUpLeg"].head_local.z
    pelvis_moved = (False if arg("--skip-pelvis", False)
                    else rebalance_pelvis(ob, hip_z))
    if arg("--relax-extremities", False):
        relax_extremities(ob, arm,
                          iterations=int(arg("--relax-iterations", "3")))

    edges, rest_lengths = rest_edges(ob)
    cam = None
    centre = None
    if RENDER:
        cam, centre = setup_render(ob)

    pose_report = {}
    if POSES:
        for name, spec_pose in POSES.items():
            apply_pose(arm, spec_pose)
            m = edge_metrics(ob, edges, rest_lengths)
            m["probes"] = probe_joints(arm, POSE_PROBES.get(name, []))
            pose_report[name] = m
            if RENDER:
                for view in ("front", "side"):
                    render_view(cam, centre, view,
                                os.path.join(RENDER_DIR, f"{model_id}-pose-{name}-{view}.png"))
        be.reset_pose(arm)

    clip_report = {}
    actions = []
    if CLIPS:
        # The proven clip bake: auto_rig.py routes every rig through
        # scripts/bake_clips.py (absolute frame-1 retarget + facing
        # alignment + spine-chain distribution + pelvis translation/in-place
        # bob). Verified on the cyborg: idle arms hang, run pumps with bent
        # elbows, face clean.
        import bake_clips as BC
        _, inv = BC.bone_map(arm)
        for b in arm.data.bones:
            base = b.name.split(":")[-1]
            inv.setdefault(base, []).append(b.name)   # fingers map 1:1
        for clip_name, filename in (("Idle", "idle.fbx"),
                                    ("Walk", "walking.fbx"),
                                    ("Run", "running.fbx")):
            clip_path = os.path.join(be.MIXAMO_DIR, filename)
            if not os.path.exists(clip_path):
                continue
            act = BC.retarget_mixamo(arm, clip_name, clip_path, inv)
            actions.append(act)
            arm.animation_data.action = act
            frames = int(act.frame_range[1] - act.frame_range[0]) + 1
            worst = {"p99": 0.0, "max": 0.0, "frame": 0}
            for f in range(int(act.frame_range[0]), int(act.frame_range[1]) + 1, max(1, frames // 12)):
                bpy.context.scene.frame_set(f)
                bpy.context.view_layer.update()
                m = edge_metrics(ob, edges, rest_lengths)
                if m.get("nan"):
                    continue
                if m["p99"] > worst["p99"]:
                    worst = {"p99": m["p99"], "max": m["max"], "frame": f,
                             "min_y": m.get("min_y")}
            clip_report[clip_name] = {"frames": frames, "worst": worst}
        if actions:
            arm.animation_data.action = actions[0]
            bpy.context.scene.frame_set(int(actions[0].frame_range[0]))
        # contact sheet of the walk clip
        if RENDER and "Walk" in clip_report:
            walk = next((a for a in actions if a.name == "Walk"), None)
            if walk:
                arm.animation_data.action = walk
                for i, frac in enumerate((0.0, 0.25, 0.5, 0.75)):
                    f = int(walk.frame_range[0] + frac * (walk.frame_range[1] - walk.frame_range[0]))
                    bpy.context.scene.frame_set(f)
                    render_view(cam, centre, "threequarter",
                                os.path.join(RENDER_DIR, f"{model_id}-walk-{i}.png"))
                arm.animation_data.action = actions[0]
                bpy.context.scene.frame_set(int(actions[0].frame_range[0]))

    # export
    be.reset_pose(arm)
    bpy.context.scene.frame_set(1)
    face_report = {}
    try:
        FM.build_face_morphs(ob, arm, face_report, tag=model_id)
    except Exception as exc:  # a failed morph build must not lose the rig
        face_report["faceMorphs"] = {"ok": False, "why": f"error: {exc}"}
    out = os.path.join(OUT_DIR, f"{model_id}-canonical.glb")
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=out, export_format="GLB", use_selection=True, export_yup=True,
        export_apply=False, export_animations=bool(actions),
        export_animation_mode="ACTIONS", export_anim_single_armature=True,
        export_skins=True, export_morph=bool(ob.data.shape_keys), export_materials="EXPORT",
        export_image_format="AUTO",
    )

    tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
    export_info = verify_glb(out)
    deforms = max((m.get("p99", 1.0) for m in pose_report.values()), default=1.0)
    # Quality gates: the old check only asked "does it deform at all", so a
    # 137-degree forearm rotation and 1.9x arm stretch were reported OK. A
    # healthy geometry rig needs small rest-arm corrections and moderate arm
    # pose stretch; flag anything beyond that as SUSPECT even when the mesh
    # technically deforms.
    arm_bones = ("Arm", "ForeArm", "Hand")
    arm_tpose_deg = max((v for k, v in tpose_applied.items()
                         if k.endswith(arm_bones)), default=0.0)
    arm_poses = ("arms_out", "arms_up", "arms_forward", "elbows_90", "wave")
    arm_stretch = max((m.get("p99", 1.0) for k, m in pose_report.items()
                       if k in arm_poses), default=1.0)
    suspect = []
    if arm_tpose_deg > 80.0:
        suspect.append(f"arm-tpose-rotation {arm_tpose_deg:.0f} deg > 80")
    if arm_stretch > 1.6:
        suspect.append(f"arm-pose-stretch {arm_stretch:.2f} > 1.6")
    report = {
        "id": model_id,
        "landmarks": lm,
        "landmarkDiagnostics": ldiag,
        "armLandmarkGate": arm_gate,
        "headPivot": head_pivot,
        "quality": {"armTposeDeg": arm_tpose_deg,
                    "armPoseStretchP99": round(arm_stretch, 3),
                    "suspect": suspect},
        "rig": {"bones": len(arm.data.bones),
                "boneHeat": heat_ok,
                "weightCoverage": round(weight_coverage(ob), 3),
                "names": [b.name for b in arm.data.bones]},
        "tpose": {"appliedDeg": tpose_applied,
                  "straightenDeg": straighten_applied,
                  "pelvisReweight": pelvis_moved},
        "smoothing": smooth_report,
        "poses": pose_report,
        "clips": clip_report,
        "faceMorphs": face_report.get("faceMorphs", {}),
        "export": export_info,
        "output": os.path.relpath(out, ROOT),
        "stats": {"triangles": tris, "vertices": len(ob.data.vertices),
                  "height": 1.8},
    }
    with open(os.path.join(DATA_DIR, f"{model_id}-rig.json"), "w") as f:
        json.dump(report, f, indent=1)
    ok = export_info["skins"] == 1 and deforms > 1.01 and not suspect
    verdict = "SUSPECT" if suspect else ("OK" if ok else "SUSPECT")
    print(f"[canon] {model_id}: bones={len(arm.data.bones)} heat={heat_ok} "
          f"cov={report['rig']['weightCoverage']} skins={export_info['skins']} "
          f"pose_p99_max={deforms:.2f} "
          f"arm_tpose={arm_tpose_deg:.0f}deg arm_stretch={arm_stretch:.2f} "
          f"clips={list(clip_report)} -> {out} {verdict}", file=sys.stderr)
    if suspect:
        print(f"[canon] {model_id}: SUSPECT reasons: {'; '.join(suspect)}",
              file=sys.stderr)
    return report


def main():
    reports = []
    src = arg("--src", None)
    if src:
        # arbitrary external sculpture: geometry-inspection rigging path
        # (used by vtuber-rigging/scripts/rig-geometry.sh for pixal3d models)
        model_id = arg("--name", None) or os.path.splitext(os.path.basename(src))[0]
        try:
            reports.append(build(model_id, src_path=os.path.expanduser(src)))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[canon] {model_id} FAILED: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        for m in MODELS:
            try:
                reports.append(build(m))
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[canon] {m} FAILED: {e}", file=sys.stderr)
    with open(os.path.join(DATA_DIR, "canonical-summary.json"), "w") as f:
        json.dump({"models": [{k: r[k] for k in ("id", "output", "rig", "clips", "stats")}
                              for r in reports]}, f, indent=1)
    print(f"[canon] wrote {len(reports)} reports", file=sys.stderr)


if __name__ == "__main__":
    main()
