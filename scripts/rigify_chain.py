# rigify_chain — Blender headless: seat a (cleaned) character GLB, fit a Rigify
# Third-party: Rigify (Blender), Blender (GPL). See NOTICE.
# basic_human metarig, place arms from the measured mesh centerline, generate the
# control rig + game skeleton, skin via bone-heat/voxel-proxy, trim to 4 influences,
# export a textured rigged GLB. Run via: blender -b --python rigify_chain.py -- SRC DST
import sys, os, json
import bpy
import bmesh
import numpy as np
from mathutils import Vector

SKILLS = os.environ.get("BLENDER_SKILLS", os.path.expanduser("~/git/blender-skills/skills"))
sys.path.insert(0, os.path.join(SKILLS, "blender-character-rigging", "scripts"))
import rigify_build, bind_mesh

a = sys.argv[sys.argv.index("--") + 1:]
SRC, DST = a[0], a[1]
TARGET_H = float(a[2]) if len(a) > 2 else 1.8

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
# drop tiny helper objects (e.g. pixal3d unit Icosphere) < 100 verts
for o in list(meshes):
    if len(o.data.vertices) < 100:
        bpy.data.objects.remove(o, do_unlink=True)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
body = max(meshes, key=lambda o: len(o.data.vertices))

# seat: scale to TARGET_H, feet z=0, centred x/y; face -Y (flip if toes point +Y)
def bbox(o):
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    return Vector((min(p[i] for p in pts) for i in range(3))), Vector((max(p[i] for p in pts) for i in range(3)))

lo, hi = bbox(body)
s = TARGET_H / max(hi.z - lo.z, 1e-6)
for o in meshes:
    o.scale = (s, s, s)
bpy.context.view_layer.objects.active = body
for o in meshes:
    o.select_set(True)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
lo, hi = bbox(body)
# facing: toes = forward extremum of the feet; want them at -Y
feet = [o for o in meshes]
n = len(body.data.vertices)
co = np.empty(n * 3); body.data.vertices.foreach_get("co", co); co = co.reshape(n, 3)
foot = co[co[:, 2] < (hi.z - lo.z) * 0.08]
toe_y = foot[:, 1].min() if abs(foot[:, 1].min()) > abs(foot[:, 1].max()) else foot[:, 1].max()
flip = toe_y > 0  # toes toward +Y -> rotate 180 about Z
if flip:
    for o in meshes:
        o.rotation_euler = (0, 0, np.pi)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
lo, hi = bbox(body)
shift = Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z))
for o in meshes:
    o.location = shift
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
lo, hi = bbox(body)

# measure arm centerline (verts outside the torso column, upper body)
n = len(body.data.vertices)
co = np.empty(n * 3); body.data.vertices.foreach_get("co", co); co = co.reshape(n, 3)
H = hi.z - lo.z
# torso half-width measured ABOVE the arm band (neck/upper-chest column) so the
# arms don't inflate it; the shoulder pivot sits near this central column width.
torso_hw = float(np.percentile(np.abs(co[(co[:, 2] > 0.76 * H) & (co[:, 2] < 0.86 * H), 0]), 90))
torso_hw = min(torso_hw, 0.25 * H)
arm_mask = (np.abs(co[:, 0]) > torso_hw * 1.15) & (co[:, 2] > 0.45 * H) & (co[:, 2] < 0.85 * H)
arm = co[arm_mask]
span = float(np.abs(arm[:, 0]).max()) if len(arm) else 0.45 * H
shoulder_x = max(torso_hw, 0.12 * H)
def centerline(xt):
    sel = co[(np.abs(co[:, 0] - xt) < 0.05 * H) & (co[:, 2] > 0.45 * H) & (co[:, 2] < 0.85 * H) & (np.abs(co[:, 0]) > torso_hw)]
    if len(sel) < 20:
        return (0.0, 0.62 * H)
    return (float(np.median(sel[:, 1])), float(np.median(sel[:, 2])))
elbow_x = shoulder_x + 0.40 * (span - shoulder_x)
wrist_x = shoulder_x + 0.72 * (span - shoulder_x)
tip_x = shoulder_x + 0.92 * (span - shoulder_x)
root_yz = centerline(shoulder_x + 0.05 * H)
elbow_yz = centerline(elbow_x)
wrist_yz = centerline(wrist_x)
tip_yz = centerline(tip_x)

# fit metarig + place arms
res = rigify_build.run(add="basic_human", fit=body.name)
meta = bpy.data.objects[res["metarig"]]
bpy.context.view_layer.objects.active = meta
bpy.ops.object.mode_set(mode="EDIT")
eb = meta.data.edit_bones
def setb(name, head, tail):
    b = eb[name]; b.head = head; b.tail = tail
for sd, sx in (("L", 1), ("R", -1)):
    sh = Vector((shoulder_x * sx, root_yz[0], root_yz[1]))
    el = Vector((elbow_x * sx, elbow_yz[0], elbow_yz[1]))
    wr = Vector((wrist_x * sx, wrist_yz[0], wrist_yz[1]))
    hd = Vector((tip_x * sx, tip_yz[0], tip_yz[1]))
    setb(f"shoulder.{sd}", Vector((0.03 * sx, -0.02, 0.74 * H)), sh)
    setb(f"upper_arm.{sd}", sh, el)
    setb(f"forearm.{sd}", el, wr)
    setb(f"hand.{sd}", wr, hd)
for b in eb:
    b.select = b.name.startswith(("upper_arm", "forearm", "hand"))
bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Z")
bpy.ops.object.mode_set(mode="OBJECT")

gen = rigify_build.run(metarig=meta.name, generate=True)
ctrl = gen["rig"]

# skin every mesh to the CONTROL rig first (its DEF bones are deform, so
# bone-heat / voxel-proxy weighting works), then build the game skeleton which
# retargets the now-skinned meshes onto the clean game hierarchy.
names = [o.name for o in meshes]
bind = bind_mesh.run(armature=ctrl, meshes=names, method="auto", limit=4, clean=0.01)
# bone heat (and the voxel proxy, which also uses heat) fails atomically when a
# joint sits outside the mesh volume — common on AI sculptures. Fall back to
# envelope weights (proximity-based, no solver) for any poorly-covered mesh.
for o in meshes:
    deform = {b.name for b in bpy.data.objects[ctrl].data.bones if b.use_deform}
    gi = {g.index for g in o.vertex_groups if g.name in deform}
    uw = sum(1 for v in o.data.vertices if not any(g.group in gi and g.weight > 1e-4 for g in v.groups))
    if uw > 0.05 * len(o.data.vertices):
        bind_mesh.run(armature=ctrl, meshes=[o.name], method="envelope", limit=4, clean=0.01)
        bind.setdefault("envelope_fallback", []).append(o.name)
gs = rigify_build.run(rig=ctrl, game_skel=True)
game = gs["game_skeleton"]["name"]
for b in bpy.data.objects[game].data.bones:
    b.use_deform = True

# trim to 4 influences + normalize
for o in meshes:
    bpy.context.view_layer.objects.active = o
    for x in bpy.data.objects:
        x.select_set(False)
    o.select_set(True)
    bpy.ops.object.vertex_group_limit_total(limit=4)
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)

# make the game skeleton standalone: mark its bones deform, drop Copy-Transforms
# constraints to the control rig (rest transforms are already correct), and remove
# the control rig + metarig + widget objects so the export carries a single skin.
game_arm = bpy.data.objects[game]
for b in game_arm.data.bones:
    b.use_deform = True
for pb in game_arm.pose.bones:
    for c in list(pb.constraints):
        pb.constraints.remove(c)
for o in list(bpy.data.objects):
    if (o.type == "ARMATURE" and o.name != game) or o.name.startswith("WGT-"):
        bpy.data.objects.remove(o, do_unlink=True)
# ensure each mesh's armature modifier targets the game rig
for o in meshes:
    for m in o.modifiers:
        if m.type == "ARMATURE":
            m.object = game_arm
    # drop degenerate faces (the validator gates on any zero-area tri)
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges[:])
    bm.to_mesh(o.data); bm.free(); o.data.update()

bpy.ops.export_scene.gltf(filepath=DST, export_format="GLB", export_image_format="AUTO",
                          export_materials="EXPORT", export_skins=True, export_def_bones=True,
                          export_animations=False, export_apply=True)
print("@@JSON@@" + json.dumps({"seated_bbox": [list(lo), list(hi)], "flipped_facing": flip,
                               "arm_span": round(span, 3), "torso_hw": round(torso_hw, 3),
                               "generate": gen, "bind": bind, "dst": DST}, default=str))
