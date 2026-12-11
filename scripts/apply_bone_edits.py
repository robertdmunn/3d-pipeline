#!/usr/bin/env python3
"""apply_bone_edits.py — bake viewer hand-bone edits into a canonical GLB.

The viewer's "hand edit" mode exports bone-edits.json (format
3d-pipeline-bone-edits-v1) with each edited bone's new local position and
quaternion plus the values it had at load. glTF node-local transforms and
Blender bone-local transforms are numerically identical for these rigs
(verified against pixal3d_00016-mixamo), so the edit is a small local delta:

    basis_location = rest_quat^-1 @ (new_pos - rest_pos)
    basis_rotation = rest_quat^-1 @ new_quat

The pose is then applied as the new rest pose, so the exported GLB carries
edited bone rest transforms with the mesh intact. Re-bake clips afterwards.

Usage:
  blender -b --python-exit-code 1 --python scripts/apply_bone_edits.py -- \
      --model assets/imported/NAME-canonical.glb \
      --edits bone-edits.json --out assets/imported/NAME-canonical.glb
"""
import bpy
import json
import os
import sys
from mathutils import Vector, Quaternion

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    if name in argv:
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) else True
    return default


MODEL = os.path.expanduser(arg("--model") or "")
EDITS = os.path.expanduser(arg("--edits") or "")
OUT = os.path.expanduser(arg("--out") or MODEL)
REWEIGHT = not bool(arg("--no-reweight-hands", False))

if not MODEL or not EDITS:
    raise SystemExit("--model and --edits are required")

with open(EDITS) as f:
    data = json.load(f)
if data.get("format") != "3d-pipeline-bone-edits-v1":
    raise SystemExit("unexpected edits format: %r" % data.get("format"))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=MODEL)
arm = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
if arm is None:
    raise SystemExit("no armature in " + MODEL)

# Start from an identity pose basis: a clean glTF rest, not whatever frame the
# importer happened to leave active.
if arm.animation_data:
    arm.animation_data_clear()
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"
    pb.location = (0, 0, 0)
    pb.rotation_quaternion = (1, 0, 0, 0)
    pb.scale = (1, 1, 1)
bpy.context.view_layer.update()


def quat_xyzw(vals):
    """viewer order (x,y,z,w) -> mathutils (w,x,y,z)"""
    x, y, z, w = vals
    return Quaternion((w, x, y, z))


applied = []
skipped = []
for name, e in data.get("bones", {}).items():
    pb = arm.pose.bones.get(name)
    if pb is None:
        skipped.append(name)
        continue
    pos = Vector(e["position"])
    quat = quat_xyzw(e["quaternion"])
    rpos = Vector(e.get("restPosition") or (0, 0, 0))
    rquat = quat_xyzw(e["restQuaternion"]) if e.get("restQuaternion") else Quaternion()
    inv = rquat.conjugated()
    pb.location = inv @ (pos - rpos)
    pb.rotation_quaternion = inv @ quat
    if e.get("scale"):
        rs = e.get("restScale") or (1, 1, 1)
        pb.scale = Vector([float(s) / float(r) for s, r in zip(e["scale"], rs)])
    applied.append(name)

bpy.context.view_layer.update()

# Make the edited pose the new rest pose; the glTF exporter then writes the
# edited bone transforms together with matching inverse bind matrices.
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
bpy.ops.pose.armature_apply()
bpy.ops.object.mode_set(mode="OBJECT")
if arm.animation_data:
    arm.animation_data_clear()
bpy.context.view_layer.update()


def reweight_hands(arm):
    """Re-bind the hand-region vertices to the EDITED finger bones.

    Viewer bone edits move bones while the mesh stays fixed (bones-only
    mode), so afterwards the vertex weights still point at the pre-edit bone
    positions and every motion deforms the hand worse than the un-edited rig
    (measured on pixal3d_00016: unfrozen Walk hand-edge stretch p99 2.29 on
    the edited bake vs 1.46 on the un-edited base). This mirrors
    build-canonical.py's weight_hands — inverse-distance^4 over the nearest
    3 of Hand + 20 phalanges, zeroing the previous groups — computed in
    armature space against the edited rest. Selection per side: the same
    wrist-ball test weight_hands uses (re-run against the edited wrist) plus
    vertices that still carry >= 0.3 on this side's hand groups from the
    previous bind, so no originally-bound vertex is left stale.
    """
    import numpy as np

    ob = None
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        names = {g.name for g in o.vertex_groups}
        if any(n.endswith("HandIndex1") or n.endswith("Index1") for n in names):
            ob = o
            break
    if ob is None:
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        ob = max(meshes, key=lambda o: len(o.data.vertices)) if meshes else None
    if ob is None:
        print("[apply-edits] re-weight: no mesh object; skipped", file=sys.stderr)
        return

    gi = {g.name: g.index for g in ob.vertex_groups}
    n = len(ob.data.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    # mesh-local -> armature space (the bone head/tail vectors below are in
    # armature space; in the build scene both coincide, in an imported GLB
    # the mesh node may carry its own transform)
    M = arm.matrix_world.inverted() @ ob.matrix_world
    R = np.array(M.to_3x3(), dtype=np.float64)
    t = np.array(M.to_translation(), dtype=np.float64)
    co_arm = co @ R.T + t

    # per-vertex weights on the hand groups (GLB skins carry <= 4 groups/vert)
    group_ids = {}
    for side in ("Left", "Right"):
        hnames = [f"{side}Hand"] + [f"{side}Hand{f}{i}"
                                    for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")
                                    for i in (1, 2, 3, 4)]
        group_ids[side] = [gi[nm] for nm in hnames if nm in gi]
    hw = np.zeros((n, 2), dtype=np.float64)
    for v in ob.data.vertices:
        for ge in v.groups:
            for si, gids in enumerate(group_ids.values()):
                if ge.group in gids and ge.weight > hw[v.index, si]:
                    hw[v.index, si] = ge.weight

    total = 0
    for si, side in enumerate(("Left", "Right")):
        hb = arm.data.bones.get(f"{side}Hand")
        fb = arm.data.bones.get(f"{side}ForeArm")
        if hb is None or fb is None:
            continue
        wrist = hb.head_local.copy()
        d = wrist - fb.head_local
        if d.length < 1e-4:
            continue
        d.normalize()
        rel = co_arm - np.array(wrist, dtype=np.float64)
        lat = rel @ np.array(d, dtype=np.float64)
        segs = [(f"{side}Hand", np.array(hb.head_local, dtype=np.float64),
                 np.array(hb.tail_local, dtype=np.float64))]
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            for i in (1, 2, 3, 4):
                b = arm.data.bones.get(f"{side}Hand{finger}{i}")
                if b is not None:
                    segs.append((f"{side}Hand{finger}{i}",
                                 np.array(b.head_local, dtype=np.float64),
                                 np.array(b.tail_local, dtype=np.float64)))
        inball = (lat > 0.004) & (np.linalg.norm(rel, axis=1) < 0.17)
        # the previously-owned path stays within 0.35 of the edited wrist: the
        # original bind ball is 0.17, so this covers it even if the edit moved
        # the wrist a few cm, while excluding far body verts that still carry
        # small heat leftovers on a Hand group
        own = (hw[:, si] >= 0.3) & (np.linalg.norm(rel, axis=1) < 0.35)
        sel = np.where(inball | own)[0]
        for i in sel:
            p = co_arm[i]
            ds = []
            for name, a, b2 in segs:
                ab = b2 - a
                L2 = float(ab.dot(ab))
                tt = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float((p - a).dot(ab)) / L2))
                ds.append((float(np.linalg.norm(p - (a + ab * tt))), name))
            ds.sort()
            near = ds[:3]
            w = {nm: 1.0 / max(dd, 0.004) ** 4 for dd, nm in near}
            tot = sum(w.values()) or 1.0
            vv = ob.data.vertices[int(i)]
            for ge in list(vv.groups):
                ob.vertex_groups[ge.group].add([int(i)], 0.0, "REPLACE")
            for nm, wt in w.items():
                c = gi.get(nm)
                if c is not None:
                    ob.vertex_groups[c].add([int(i)], float(wt / tot), "REPLACE")
        total += len(sel)
        print("[apply-edits] re-weight %s: %d verts" % (side, len(sel)), file=sys.stderr)
    print("[apply-edits] re-weighted hands: %d verts total" % total, file=sys.stderr)


HAND_BONES = ("Hand", "HandThumb", "HandIndex", "HandMiddle",
              "HandRing", "HandPinky")
edited_hand_bones = [n for n in data.get("bones", {})
                     if any(k in n for k in HAND_BONES)]
if REWEIGHT and edited_hand_bones:
    reweight_hands(arm)
elif REWEIGHT:
    print("[apply-edits] no hand bones edited; re-weight skipped", file=sys.stderr)

bpy.ops.export_scene.gltf(
    filepath=OUT,
    export_format="GLB",
    export_animations=False,
    export_skins=True,
    export_yup=True,
)
print("[apply-edits] applied=%d skipped=%s -> %s" % (len(applied), skipped, OUT))
