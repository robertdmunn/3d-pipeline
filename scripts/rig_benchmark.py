# rig_benchmark — fair deformation comparison across auto-rigging methods.
# Third-party: RigAnything (Adobe/UCSD), UniRig (MIT), Blender (GPL). See NOTICE.
#
# Builds an aligned rig (RigAnything from npz+source faces; UniRig/other from a
# rigged GLB), labels the core humanoid bones by POSITION (so generic-named and
# semantic rigs get the SAME semantic pose), applies a standard pose sequence,
# and measures per-edge stretch (deformed/rest length) — a rig-independent
# deformation-quality metric. Renders posed frames.
#
# Usage (Blender headless):
#   blender -b --python rig_benchmark.py -- npz NPZ SRC_GLB TAG
#   blender -b --python rig_benchmark.py -- glb RIGGED_GLB TAG
import sys, os, json, math
import bpy
import numpy as np
from mathutils import Vector, Euler, Matrix

OUT = os.environ.get("RIG_BENCH_OUT", os.path.expanduser("~/.hermes/profiles/coder/cache/scratch/rigtrial"))
a = sys.argv[sys.argv.index("--") + 1:]
mode = a[0]


def build_from_npz(npz_path, src_glb):
    d = np.load(npz_path)
    pc = d["pointcloud"].astype(np.float64)
    joints_npz = d["joints"].astype(np.float64)
    parents = d["parents"]
    W = d["skinning_weights"].astype(np.float32)
    if W.shape[0] == len(joints_npz) and W.shape[1] != len(joints_npz):
        W = W.T
    # Import the source via bpy so mesh faces are in the SAME vert order as the
    # npz pointcloud (which the inference produced from a bpy import). Using raw
    # glTF accessor faces would scramble the mesh (different vert ordering).
    bpy.ops.import_scene.gltf(filepath=src_glb)
    src_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    src = max(src_meshes, key=lambda o: len(o.data.vertices))
    V = np.array([v.co[:] for v in src.data.vertices], dtype=np.float64)
    F = np.array([p.vertices[:] for p in src.data.polygons], dtype=np.int32)
    # triangulate quads/ngons for a clean tri mesh
    tris = []
    for p in src.data.polygons:
        vs = p.vertices[:]
        for k in range(1, len(vs) - 1):
            tris.append([vs[0], vs[k], vs[k + 1]])
    F = np.array(tris, dtype=np.int32)
    # npz frame = (V @ XFORM)*scale + center ; recover scale/center, map joints back
    XFORM = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    Vx = V @ XFORM
    n = min(len(pc), len(Vx))
    scale = float(np.linalg.norm(pc[:n] - pc[:n].mean(0)) / max(np.linalg.norm(Vx[:n] - Vx[:n].mean(0)), 1e-9))
    center = pc[:n].mean(0) - scale * Vx[:n].mean(0)
    XINV = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
    joints = ((joints_npz - center) / scale) @ XINV  # back to bpy import frame
    # build mesh in the bpy import frame (intact faces), weights align with V order
    me = bpy.data.meshes.new("BenchMesh")
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    ob = bpy.data.objects.new("BenchMesh", me)
    bpy.context.scene.collection.objects.link(ob)
    for o in src_meshes:
        bpy.data.objects.remove(o, do_unlink=True)
    arm_data = bpy.data.armatures.new("BenchArm")
    arm = bpy.data.objects.new("BenchArm", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    names = []
    for i, jnt in enumerate(joints):
        bn = f"J{i}"
        eb = arm_data.edit_bones.new(bn)
        eb.head = jnt.tolist()
        kids = [k for k in range(len(joints)) if parents[k] == i and k != i]
        tail = joints[kids].mean(0) if kids else jnt + np.array([0, 0, 0.02])
        if np.linalg.norm(tail - jnt) < 1e-5:
            tail = jnt + np.array([0, 0, 0.02])
        eb.tail = tail.tolist()
        names.append(bn)
    for i in range(len(joints)):
        p = int(parents[i])
        if p != i and 0 <= p < len(joints):
            eb_i = arm_data.edit_bones[names[i]]
            eb_i.parent = arm_data.edit_bones[names[p]]
            eb_i.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for bn in names:
        ob.vertex_groups.new(name=bn)
    topk = np.argsort(-W, axis=1)[:, :4]
    topw = np.take_along_axis(W, topk, axis=1)
    topw = topw / (topw.sum(1, keepdims=True) + 1e-8)
    for vidx in range(len(V)):
        for k in range(4):
            w = float(topw[vidx, k])
            if w > 1e-4:
                ob.vertex_groups[names[topk[vidx, k]]].add([vidx], w, "REPLACE")
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    ob.parent = arm
    return ob, arm, names, joints_npz, pc


def build_from_glb(path):
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    ob = max(meshes, key=lambda o: len(o.data.vertices))
    names = [b.name for b in arm.data.bones]
    return ob, arm, names


def label_bones(arm, ob, pos_override=None, bbox_override=None):
    # semantic rigs (VRM / Mixamo names): map directly by name
    NAME_TO_ROLE = {
        "hips": "hips", "spine": "spine", "chest": "chest", "upper_chest": "chest",
        "neck": "neck", "head": "head",
        "upper_arm.L": "upper_arm.L", "lower_arm.L": "lower_arm.L", "hand.L": "hand.L",
        "upper_arm.R": "upper_arm.R", "lower_arm.R": "lower_arm.R", "hand.R": "hand.R",
        "upper_leg.L": "upper_leg.L", "lower_leg.L": "lower_leg.L", "foot.L": "foot.L",
        "upper_leg.R": "upper_leg.R", "lower_leg.R": "lower_leg.R", "foot.R": "foot.R",
        "Hips": "hips", "Spine": "spine", "Spine1": "chest", "Spine2": "chest",
        "Neck": "neck", "Head": "head",
        "LeftArm": "upper_arm.L", "LeftForeArm": "lower_arm.L", "LeftHand": "hand.L",
        "RightArm": "upper_arm.R", "RightForeArm": "lower_arm.R", "RightHand": "hand.R",
        "LeftUpLeg": "upper_leg.L", "LeftLeg": "lower_leg.L", "LeftFoot": "foot.L",
        "RightUpLeg": "upper_leg.R", "RightLeg": "lower_leg.R", "RightFoot": "foot.R",
    }
    bnames = {b.name for b in arm.data.bones}
    named = {}
    for bn in bnames:
        base = bn.split(":")[-1]
        if base in NAME_TO_ROLE:
            named.setdefault(NAME_TO_ROLE[base], bn)
    if "upper_arm.L" in named and "hips" in named:
        return named
    # generic rigs (RigAnything Bone_N / J_N): label by position + hierarchy.
    # pos_override lets us label in the npz frame (z=height, anatomy clear) even
    # though the mesh/armature live in the converted bpy frame.
    if pos_override is not None:
        bh = {n: Vector(p) for n, p in pos_override.items()}
        lo, hi = bbox_override
    else:
        pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        lo = Vector((min(p[i] for p in pts) for i in range(3)))
        hi = Vector((max(p[i] for p in pts) for i in range(3)))
        bh = {b.name: arm.matrix_world @ b.head_local for b in arm.data.bones}
    H = hi.z - lo.z; cx = (lo.x + hi.x) / 2; z0 = lo.z
    par = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
    kids = {n: [] for n in bh}
    for n, p in par.items():
        if p:
            kids[p].append(n)
    def nz(n): return (bh[n].z - z0) / H
    def nx(n): return (bh[n].x - cx) / H
    def chain_up(n):
        out = []
        while n is not None:
            out.append(n); n = par.get(n)
        return out
    roles = {}
    roots = [n for n in bh if par.get(n) is None]
    hips = roots[0] if roots else min(bh, key=nz)
    head = max(bh, key=nz)
    roles["hips"] = hips; roles["head"] = head
    # spine = central bones on the hips->head path, by height
    spine_path = [n for n in chain_up(head) if abs(nx(n)) < 0.15]
    spine_path.sort(key=nz)
    mids = [n for n in spine_path if n not in (hips, head)]
    for i, r in enumerate(["spine", "chest", "neck"]):
        if mids:
            roles[r] = mids[min(int(i * len(mids) / 3), len(mids) - 1)]
    upper_spine = roles.get("chest") or roles.get("spine") or hips
    # ARMS: trace from the hand extremity (max |x| per side) up to the spine
    for side, sgn in (("L", -1), ("R", 1)):
        side_bones = [n for n in bh if nx(n) * sgn > 0.05]
        if not side_bones:
            continue
        hand = max(side_bones, key=lambda n: abs(nx(n)))
        ch = [n for n in chain_up(hand) if abs(nx(n)) > 0.10]
        ch.sort(key=lambda n: abs(nx(n)))  # outward: upper_arm, lower_arm, hand
        # take the 3 outermost distinct steps below the hand extremity cluster
        uniq = []
        for n in ch:
            if not uniq or abs(nx(n) - nx(uniq[-1])) > 0.04:
                uniq.append(n)
        # uniq is inner->outer; the arm chain is the first three (shoulder-side)
        for i, r in enumerate(["upper_arm", "lower_arm", "hand"]):
            if i < len(uniq):
                roles[f"{r}.{side}"] = uniq[i]
    # LEGS: trace from the foot extremity (min z per side) up to hips
    for side, sgn in (("L", -1), ("R", 1)):
        side_bones = [n for n in bh if nx(n) * sgn > 0.01 and nz(n) < nz(hips) + 0.05]
        if not side_bones:
            continue
        foot = min(side_bones, key=nz)
        ch = [n for n in chain_up(foot) if n in side_bones or n == hips]
        ch = [n for n in ch if n != hips]
        ch.sort(key=lambda n: -nz(n))  # top->bottom: upper_leg, lower_leg, foot
        uniq = []
        for n in ch:
            if not uniq or abs(nz(n) - nz(uniq[-1])) > 0.04:
                uniq.append(n)
        for i, r in enumerate(["upper_leg", "lower_leg", "foot"]):
            if i < len(uniq):
                roles[f"{r}.{side}"] = uniq[i]
    return roles


def edge_lengths(ob, co):
    me = ob.data
    eidx = np.array([e.vertices[:] for e in me.edges])
    return np.linalg.norm(co[eidx[:, 0]] - co[eidx[:, 1]], axis=1), eidx


def eval_co(ob):
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    ev = ob.evaluated_get(dg); me = ev.to_mesh()
    arr = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", arr)
    ev.to_mesh_clear(); return arr.reshape(-1, 3)


# standard semantic poses as WORLD-axis rotations (role, axis, degrees) about the
# joint pivot — identical world motion for every rig regardless of bone roll.
POSES = {
    "rest": [],
    "arms_up": [("upper_arm.L", "Y", -70), ("upper_arm.R", "Y", 70)],
    "elbows_bend": [("lower_arm.L", "Y", -90), ("lower_arm.R", "Y", -90)],
    "arms_fwd": [("upper_arm.L", "X", -70), ("upper_arm.R", "X", -70)],
    "hip_flex": [("upper_leg.L", "X", -60), ("upper_leg.R", "X", -60)],
    "knee_bend": [("lower_leg.L", "X", 60), ("lower_leg.R", "X", 60)],
    "spine_twist": [("chest", "Z", 40), ("spine", "Z", 20)],
}


def main():
    if mode == "npz":
        ob, arm, names, jnpz, pc = build_from_npz(a[1], a[2]); tag = a[3]
        pos_ov = {names[i]: Vector(jnpz[i]) for i in range(len(names))}
        roles = label_bones(arm, ob, pos_ov, (Vector(pc.min(0)), Vector(pc.max(0))))
    else:
        ob, arm, names = build_from_glb(a[1]); tag = a[2]
        roles = label_bones(arm, ob)
    rest = eval_co(ob)
    rest_len, eidx = edge_lengths(ob, rest)
    # exclude near-zero rest edges (unwelded duplicate verts) that corrupt the ratio
    valid = rest_len > 1e-4
    rest_len_v = rest_len[valid]
    eidx_v = eidx[valid]
    bpy.context.view_layer.objects.active = arm
    metrics = {}
    renders = {}
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x = 560; sc.render.resolution_y = 560
    sc.render.film_transparent = True; sc.display.shading.color_type = "SINGLE"
    sc.display.shading.single_color = (0.7, 0.72, 0.78); sc.display.shading.show_cavity = True
    cd = bpy.data.cameras.new("C"); cam = bpy.data.objects.new("C", cd); sc.collection.objects.link(cam)
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    lo = Vector((min(p[i] for p in pts) for i in range(3))); hi = Vector((max(p[i] for p in pts) for i in range(3)))
    span = max(hi - lo); center = (lo + hi) / 2
    cam.data.type = "ORTHO"; cam.data.ortho_scale = span * 1.2; sc.camera = cam
    cam.location = (center.x, lo.y - span * 3, center.z)
    cam.rotation_euler = (center - Vector(cam.location)).to_track_quat("-Z", "Y").to_euler()
    for pname, pose in POSES.items():
        bpy.ops.object.mode_set(mode="POSE")
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (1, 0, 0, 0)
        applied = []
        for role, axis, deg in pose:
            bn = roles.get(role)
            if bn and bn in arm.pose.bones:
                pb = arm.pose.bones[bn]
                ml_q = pb.bone.matrix_local.to_quaternion()
                R_q = Matrix.Rotation(math.radians(deg), 3, axis).to_quaternion()
                # world rotation expressed in the bone's local rest frame; pure
                # rotation about the bone head (no translation -> no flying verts)
                pb.rotation_quaternion = ml_q.inverted() @ R_q @ ml_q
                applied.append(role)
        bpy.ops.object.mode_set(mode="OBJECT")
        co = eval_co(ob)
        def_len = np.linalg.norm(co[eidx_v[:, 0]] - co[eidx_v[:, 1]], axis=1)
        stretch = def_len / rest_len_v
        metrics[pname] = {"applied": applied, "max_stretch": round(float(stretch.max()), 3),
                          "p99_stretch": round(float(np.percentile(stretch, 99)), 3),
                          "edges_gt_1.5": int((stretch > 1.5).sum()),
                          "edges_gt_1.2": int((stretch > 1.2).sum()),
                          "moved_verts": int((np.linalg.norm(co - rest, axis=1) > 0.01).sum())}
        if pname in ("arms_up", "elbows_bend", "hip_flex"):
            sc.render.filepath = f"{OUT}/bench_{tag}_{pname}.png"
            bpy.ops.render.render(write_still=True); renders[pname] = sc.render.filepath
    print("@@JSON@@" + json.dumps({"tag": tag, "n_bones": len(names), "roles": roles,
                                   "metrics": metrics, "renders": renders}))


if __name__ == "__main__":
    main()
