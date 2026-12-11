#!/usr/bin/env python3
# Third-party: Blender (GPL). See NOTICE.
"""Shared rig construction for canonicalized imported characters.

Kept separate from build-canonical.py so the equipment-separation pass can
build the same skeleton without running the build pipeline.
"""
import bpy
from math import pi
from mathutils import Vector

import landmark_lib as LL

# Bones whose local axes must be re-rolled to match the VRM humanoid
# convention. Roll 0 on an upright bone gives +Z forward; VRM's head bone has
# -Z forward, so it is turned half a revolution about its own axis.
ROLL_OVERRIDES = {"Head": pi}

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
TAIL_CHILD = {}
for _p, _c in BONE_TREE:
    TAIL_CHILD.setdefault(_p, _c)
LEAF_EXT = {
    "LeftHand": Vector((0, -0.07, 0.02)),
    "RightHand": Vector((0, -0.07, 0.02)),
    "LeftToeBase": Vector((0, 0, 0.08)),
    "RightToeBase": Vector((0, 0, 0.08)),
    "HeadTop_End": Vector((0, 0.06, 0)),
}


def joint_positions(lm):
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
    return j


def build_rig(joints, name="AvatarRig"):
    """One bone per unique joint, parented per BONE_TREE."""
    arm_data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, arm_data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}

    def create(bone_name):
        if bone_name in eb:
            return eb[bone_name]
        parent = PARENT_OF.get(bone_name)
        if parent:
            create(parent)
        head = LL.yup_to_blender(joints[bone_name])
        child = TAIL_CHILD.get(bone_name)
        if child:
            tail = LL.yup_to_blender(joints[child])
        else:
            tail = head + LL.yup_to_blender(LEAF_EXT.get(bone_name, Vector((0, 0.05, 0))))
        b = arm_data.edit_bones.new(bone_name)
        b.head = head
        b.tail = tail if (tail - head).length > 1e-4 else head + Vector((0, 0, 0.03))
        # Roll 0 gives a bone pointing up the axes (+X right, +Z forward). VRM's
        # humanoid convention has the head's -Z facing forward (see the app's
        # closeup camera and head-yaw/pitch deltas), so the head needs a half
        # turn about its own axis. Limb bones are driven by absolute-orientation
        # retargeting, which is roll-independent, so only the head is overridden.
        b.roll = ROLL_OVERRIDES.get(bone_name, 0.0)
        if parent:
            b.parent = eb[parent]
            b.use_connect = False
        eb[bone_name] = b
        return b

    for jname in joints:
        create(jname)
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def bone_segments(arm):
    """(name, head, tail) in Blender world space."""
    out = []
    m = arm.matrix_world
    for b in arm.data.bones:
        out.append((b.name, m @ b.head_local, m @ b.tail_local))
    return out


def dist_point_segment(p, a, b):
    ab = b - a
    if ab.length_squared < 1e-12:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + t * ab)).length


# ── skinning ───────────────────────────────────────────────────────────────
# idle.fbx / idle (3).fbx are extreme clips (measured: the whole spine chain
# rocks 37-50 deg and the head sweeps 80-115 deg from frame 1 — the face
# hyperextends backward and smears at the neck gradient). idle (2).fbx is a
# calm idle (≤2.6 deg on Hips/Head) — use it for the preview clips.
MIXAMO_CLIPS = [("Idle", "idle (2).fbx"),
                ("Walk", "walking.fbx"), ("Run", "running.fbx")]


def taubin_smooth(ob, iters=8, clamp_m=0.00075, exclude=None):
    """Volume-preserving lambda|mu surface smoothing for raw sculptures.

    Image->3D (pixal3d) meshes carry high-frequency lumpiness that reads as
    dirty shading. Alternating positive/negative Laplacian passes relax it
    without the shrinkage of plain Laplacian smoothing. A per-pass displacement
    clamp bounds shape drift on thin features (fingers, cloth edges).

    `exclude` is an optional callable(Vector world_pos) -> bool marking verts
    to keep anchored (eye patches, seam rims). Returns displacement stats.
    Runs BEFORE skinning, so no weights are affected.
    """
    import numpy as np
    me = ob.data
    me.calc_loop_triangles()
    mw = ob.matrix_world
    P = np.array([mw @ v.co for v in me.vertices], dtype=np.float64)
    n = len(P)
    # adjacency from loop triangles (undirected, deduplicated)
    loops = np.array([l.vertices[:] for l in me.loop_triangles], dtype=np.int64)
    e = np.sort(np.concatenate(
        [loops[:, [0, 1]], loops[:, [1, 2]], loops[:, [0, 2]]]), axis=1)
    ue = np.unique(e, axis=0)
    src, dst = ue[:, 0], ue[:, 1]
    deg = np.bincount(src, minlength=n) + np.bincount(dst, minlength=n)
    deg_ok = deg > 0
    free = np.ones(n, bool)
    if exclude is not None:
        for i in range(n):
            if exclude(P[i]):
                free[i] = False
    before = P.copy()
    for it in range(iters):
        factor = 0.5 if it % 2 == 0 else -0.53
        acc = np.zeros((n, 3), dtype=np.float64)
        np.add.at(acc, src, P[dst])
        np.add.at(acc, dst, P[src])
        L = np.zeros((n, 3), dtype=np.float64)
        L[deg_ok] = acc[deg_ok] / deg[deg_ok][:, None] - P[deg_ok]
        step = factor * L
        sn = np.linalg.norm(step, axis=1)
        step *= np.minimum(1.0, clamp_m / np.maximum(sn, 1e-12))[:, None]
        P[free] += step[free]
    # write back in local space
    from mathutils import Vector
    mwi = mw.inverted()
    for i, v in enumerate(me.vertices):
        v.co = mwi @ Vector(P[i])
    me.update()
    disp = np.linalg.norm(P - before, axis=1)[free]
    return {
        "iters": iters,
        "freeVerts": int(free.sum()),
        "verts": n,
        "dispP50mm": round(float(np.median(disp)) * 1000, 3) if len(disp) else 0.0,
        "dispP99mm": round(float(np.percentile(disp, 99)) * 1000, 3) if len(disp) else 0.0,
        "dispMaxmm": round(float(disp.max()) * 1000, 3) if len(disp) else 0.0,
    }


def weight_coverage(obj):
    n = 0
    for v in obj.data.vertices:
        if sum(g.weight for g in v.groups) > 0.0:
            n += 1
    return n / max(1, len(obj.data.vertices))


def bone_heat_weights(proxy, arm):
    """Bone-heat weights on a manifold proxy, verified by coverage.

    Blender reports failure as a warning, not an exception, and leaves empty
    groups; the exporter then drops the skin entirely.
    """
    import sys as _sys
    bpy.ops.object.select_all(action="DESELECT")
    proxy.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except RuntimeError as e:
        print(f"[rig] bone heat raised: {e}", file=_sys.stderr)
        return False
    cov = weight_coverage(proxy)
    if cov < 0.95:
        print(f"[rig] bone heat coverage {cov:.2f} — falling back", file=_sys.stderr)
        proxy.parent = None
        for m in list(proxy.modifiers):
            if m.type == "ARMATURE":
                proxy.modifiers.remove(m)
        proxy.vertex_groups.clear()
        return False
    return True


def fallback_weights(proxy, arm):
    groups = {b.name: proxy.vertex_groups.new(name=b.name) for b in arm.data.bones}
    segs = [(b.name, b.head_local.copy(), b.tail_local.copy()) for b in arm.data.bones]
    segmap = {name: (a, b) for name, a, b in segs}
    centre_x = sum(b.head_local.x for b in arm.data.bones) / max(1, len(arm.data.bones))
    # Limb capture: vertices inside a limb's tube belong to that limb chain,
    # even when a torso segment is geometrically closer (arms-at-side poses
    # otherwise fuse the arms to the chest — the samurai/robot defect).
    chains = {
        "LeftArm": ["LeftArm", "LeftForeArm", "LeftHand"],
        "RightArm": ["RightArm", "RightForeArm", "RightHand"],
        "LeftUpLeg": ["LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"],
        "RightUpLeg": ["RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"],
    }
    tubes = []
    for root, chain in chains.items():
        if root in segmap:
            a, b = segmap[root]
            r = 0.35 * (b - a).length
            if r > 1e-4:
                tubes.append((root, chain, r))
    for v in proxy.data.vertices:
        p = proxy.matrix_world @ v.co
        captured = None
        for root, chain, r in tubes:
            a, b = segmap[root]
            d = dist_point_segment(p, a, b)
            if d < r and (captured is None or d < captured[0]):
                captured = (d, chain)
        if captured is not None:
            ds = []
            for name in captured[1]:
                if name in segmap:
                    a, b = segmap[name]
                    ds.append((dist_point_segment(p, a, b), name))
            ds.sort()
            near = ds[:2]
            w = {name: 1.0 / max(d, 1e-3) ** 4 for d, name in near}
            tot = sum(w.values()) or 1.0
            for name, val in w.items():
                groups[name].add([v.index], val / tot, "REPLACE")
            continue
        ds = []
        for name, a, b in segs:
            d = dist_point_segment(p, a, b)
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


def transfer_weights(src, dst, arm, k=3, sharpen=2.0):
    """Top-3 inverse-distance blend from the proxy's weights onto the detail mesh."""
    from mathutils.kdtree import KDTree
    kd = KDTree(len(src.data.vertices))
    for v in src.data.vertices:
        kd.insert(src.matrix_world @ v.co, v.index)
    kd.balance()
    names = {g.index: g.name for g in src.vertex_groups}
    src_w = [{names[g.group]: g.weight for g in v.groups} for v in src.data.vertices]
    groups = {b.name: dst.vertex_groups.new(name=b.name) for b in arm.data.bones}
    for v in dst.data.vertices:
        p = dst.matrix_world @ v.co
        acc, tot = {}, 0.0
        for co, idx, dist in kd.find_n(p, k):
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


def assign_weights_from_samples(dst, arm, positions, weights, k=3, sharpen=2.0):
    """Assign weights to `dst` from sampled positions/weights (e.g. a proxy).

    `positions` are world-space Vectors, `weights` a list of {bone: w} dicts of
    the same length. Used when the weight source has to be discarded before the
    destination is edited (deleting gear reindexes vertices).
    """
    from mathutils.kdtree import KDTree
    kd = KDTree(len(positions))
    for i, p in enumerate(positions):
        kd.insert(p, i)
    kd.balance()
    groups = {b.name: dst.vertex_groups.new(name=b.name) for b in arm.data.bones}
    for v in dst.data.vertices:
        p = dst.matrix_world @ v.co
        acc, tot = {}, 0.0
        for co, idx, dist in kd.find_n(p, k):
            w = 1.0 / (dist + 1e-4)
            tot += w
            for name, gw in weights[idx].items():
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


def bind(obj, arm):
    obj.parent = arm
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)


def retarget_clip(path, arm, clip_name):
    """Retarget a Mixamo FBX clip onto a Blender-space rig.

    The FBX armature imports with a +90 deg X world rotation (Y-up bone space),
    so each pose delta is conjugated into world space before it is applied.
    """
    import math
    import sys as _sys
    from mathutils import Quaternion

    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    new_objs = [o for o in bpy.context.scene.objects if o not in before]
    src_arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
    if not src_arm or not src_arm.animation_data or not src_arm.animation_data.action:
        raise RuntimeError(f"{path}: no animated armature")
    src_action = src_arm.animation_data.action
    src_fps = bpy.context.scene.render.fps
    R = src_arm.matrix_world.to_quaternion()
    Ri = R.inverted()

    src_rest = {b.name: b.matrix_local.to_quaternion() for b in src_arm.data.bones}
    dst_rest = {b.name: b.matrix_local.to_quaternion() for b in arm.data.bones}
    dst_parent = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
    dst_rest_local = {}
    for b in arm.data.bones:
        dst_rest_local[b.name] = (dst_rest[b.parent.name].inverted() @ dst_rest[b.name]
                                  if b.parent else dst_rest[b.name])

    order = []
    def walk(bone):
        order.append(bone.name)
        for child in bone.children:
            walk(child)
    for bone in arm.data.bones:
        if not bone.parent:
            walk(bone)

    if not arm.animation_data:
        arm.animation_data_create()
    act = bpy.data.actions.new(clip_name)
    act.use_fake_user = True
    arm.animation_data.action = act
    reset_pose(arm)

    start, end = src_action.frame_range
    duration = max(0.001, (end - start) / src_fps)
    out_frames = max(2, int(round(duration * 24)) + 1)
    for i in range(out_frames):
        frame = 1 + i
        t = min(duration, i / 24.0)
        src_frame = start + t * src_fps
        whole = int(math.floor(src_frame))
        bpy.context.scene.frame_set(whole, subframe=src_frame - whole)
        bpy.context.view_layer.update()

        delta = {}
        for pb in src_arm.pose.bones:
            dst_name = pb.name.split(":")[-1]
            if dst_name not in dst_rest:
                continue
            delta[dst_name] = R @ (pb.matrix.to_quaternion() @ src_rest[pb.name].inverted()) @ Ri

        global_rot = {}
        for name in order:
            pb = arm.pose.bones[name]
            parent = dst_parent[name]
            parent_g = global_rot[parent] if parent else Quaternion()
            if name in delta:
                target = delta[name] @ dst_rest[name]
                basis = (parent_g @ dst_rest_local[name]).inverted() @ target
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = basis
                global_rot[name] = target
            else:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = (1, 0, 0, 0)
                global_rot[name] = parent_g @ dst_rest_local[name]

        for pb in arm.pose.bones:
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=pb.name)

    for o in new_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.actions.remove(src_action)
    bpy.context.scene.render.fps = 24
    return act
