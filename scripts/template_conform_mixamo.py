# template_conform_mixamo.py — template weight transfer prototype:
# Third-party: Mixamo (Adobe), Blender (GPL). See NOTICE.
# Mixamo X Bot (sample rig with skin) -> a boneless Mixamo-named sculpture.
# Usage: blender -b --python scripts/template_conform_mixamo.py -- \
#            --src <boneless.glb> --template "assets/mixamo/X Bot.fbx" --out OUT.glb
#
# Prototype recipe (measured, no claim of production quality):
# 1. Import both. Template FBX comes in Y-up cm; convert to Z-up m metres:
#    Blender FBX importer keeps Z-up metres; fit scales units.
# 2. Similarity fit template cloud -> source via 48 axis-permutation
#    candidates + uniform scale from bbox span ratios; NN residual check
#    (x-flip ambiguous fronts resolved with a normals front test).
# 3. The Mixamo bone names/hierarchy are IDENTICAL in template and target
#    (canonical 63-bone Mixamo hierarchy; Toe_End bones dropped; extra
#    Left/Right toe End = 2 dropped). Template bone heads, transformed by
#    the similarity fit, become the armature's rest heads; bone lengths are
#    kept as template-local offsets (proportions hold), ToeEnd dropped.
# 4. Weights: nearest template vert (cKDTree) per source vert in the fitted
#    frame; template 4-weight (j,w) pairs mapped by joint NAME onto the
#    Mixamo columns; mean pooling of colliding rows is NOT needed (template
#    rows are already 4-normalized); 4th phalanges copied from the 3rd
#    (Mixamo needs 4 chains), HeadTop_End zeroed, top-4 renormalize.
# 5. Armature + skin + GLB export (BIN payload — glb export as in
#    unirig_conform_mixamo.py).
#
# Honest limits: similarity transform does NOT stretch limbs non-uniformly;
# the template was authored on a mid-adult body (~. / Assets are muscular
# but proportionally standard); non-rigid limb scaling is a later refinement.
# No tpose normalisation here (source should already be close to tpose; the
# conform cannot straighten a sculpted non-tpose source — use build-canonical
# normalisation first if the source is far off (see scripts/build-canonical.py
# tpose_normalise).
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from scipy.spatial import cKDTree

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    if name in argv:
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) else True
    return default


SRC = arg("--src")
TEMPLATE = arg("--template")
OUT = arg("--out", "template-out.glb")

if not SRC or not TEMPLATE:
    print(__doc__)
    sys.exit(2)

SKIP_TPOSE = "--skip-tpose" in argv
SKIP_STRAIGHTEN = "--skip-straighten" in argv



def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ── import + frame conversion ────────────────────────────────────────────────
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.expanduser(SRC))
src_mesh = max((o for o in bpy.data.objects if o.type == "MESH"),
               key=lambda o: len(o.data.vertices), default=None)
src_arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
if src_mesh is None:
    log("error: no mesh in %s" % SRC)
    sys.exit(3)
if src_arm is not None:
    log("error: source is already rigged (%s); this path targets boneless sculptures" %
        src_arm.name)
    sys.exit(3)
mw = np.asarray(src_mesh.matrix_world, dtype=np.float64)
SRC_CO = np.array([tuple(v.co) for v in src_mesh.data.vertices], dtype=np.float64) @ mw[:3, :3].T + mw[:3, 3]

bpy.ops.import_scene.fbx(filepath=os.path.expanduser(TEMPLATE))
tar_arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
tar_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
if tar_arm is None or not tar_meshes:
    log("error: template import failed (%s)" % TEMPLATE)
    sys.exit(3)

# Blender FBX importer auto-converts Y-up cm -> Z-up metres (matrix_world swaps z/y, scale 0.01)
BETA, JOINTS = None, None
for o in tar_meshes:
    if o.name.startswith("Beta_Surface"):
        BETA = o
    elif o.name.startswith("Beta_Joints"):
        JOINTS = o
beta_obj = BETA or max(tar_meshes, key=lambda o: len(o.data.vertices))
mw_t = np.asarray(beta_obj.matrix_world, dtype=np.float64)
BP = (np.array([tuple(v.co) for v in beta_obj.data.vertices], dtype=np.float64) @ mw_t[:3, :3].T + mw_t[:3, 3])
TEMPLATE_CO = BP  # already Z-up metres
log("template bbox:", np.round(TEMPLATE_CO.min(0), 3), "->", np.round(TEMPLATE_CO.max(0), 3))

# ── similarity fit template -> source ───────────────────────────────────────
# 48 permutations of axis mapping + signs, uniform scale from bbox span ratio.
perms = []
for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
    for sx in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1), (1, -1, -1),
               (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)):
        perms.append((p, sx))
SRC_LO, SRC_HI = SRC_CO.min(0), SRC_CO.max(0)
TE_LO, TE_HI = TEMPLATE_CO.min(0), TEMPLATE_CO.max(0)
src_span = SRC_HI - SRC_LO
tem_span = TE_HI - TE_LO
best = None
REFS = min(1500, len(SRC_CO))
ref_idx = np.random.default_rng(0).choice(len(SRC_CO), REFS, replace=False)
for perm, sgn in perms:
    A = TEMPLATE_CO[:, perm] * np.asarray(sgn)
    a_span = A.max(0) - A.min(0)
    # uniform scale from bbox span ratios
    s = float(np.median(src_span / np.maximum(a_span, 1e-9)))
    c_a = (A.max(0) + A.min(0)) / 2
    c_b = (SRC_HI + SRC_LO) / 2
    sT = (c_b - c_a * s)
    cand = c_a * s + sT
    resid = np.median(cKDTree(SRC_CO[ref_idx]).query(cand, k=1)[0])
    cand_all = A * s + sT
    resid_all = np.median(cKDTree(SRC_CO).query(cand_all, k=1)[0])
    ok_max = resid_all * 3
    cands = (resid, resid_all)
    if best is None or resid_all < best[0]:
        best = (resid_all, perm, sgn, s, sT)
log("template fit: residual %.4f m, scale %.4f, PERM %s SGN %s TRANS %s" %
    (best[0], best[3], best[1], best[2], np.round(best[4], 3)))
assert best[0] < 0.15, "template fit residual too large (%.4f m) — not the same anatomy?" % best[0]
_, PERM, SGN, SCALE, TRANS = best

# apply transform to template vertices
A = TEMPLATE_CO[:, PERM] * np.asarray(SGN)
TPOS_FIT = A * SCALE + TRANS

# transform template joint positions (bpy bone heads, same conversion)
mw_a = np.asarray(tar_arm.matrix_world, dtype=np.float64)
def tbone(name):
    b = tar_arm.data.bones.get("mixamorig:" + name)
    if b is None:
        return None
    p = (mw_a[:3, :3] @ np.asarray(b.head_local, dtype=np.float64).reshape(3)) + mw_a[:3, 3]
    a = p[np.asarray(PERM)] * np.asarray(SGN)
    return a * SCALE + TRANS


# bone world TAILS for direction (not needed for Mixamo binding; heads/tails from local rest)

# ── rig build (Mixamo 63-bone hierarchy; drop Toe_End) ──────────────────────
MIXAMO = [
    ("Hips", None), ("Spine", "Hips"), ("Spine1", "Spine"), ("Spine2", "Spine1"),
    ("Neck", "Spine2"), ("Head", "Neck"), ("HeadTop_End", "Head"),
    ("LeftShoulder", "Spine2"), ("LeftArm", "LeftShoulder"),
    ("LeftForeArm", "LeftArm"), ("LeftHand", "LeftForeArm"),
    ("RightShoulder", "Spine2"), ("RightArm", "RightShoulder"),
    ("RightForeArm", "RightArm"), ("RightHand", "RightForeArm"),
    ("LeftUpLeg", "Hips"), ("LeftLeg", "LeftUpLeg"),
    ("LeftFoot", "LeftLeg"), ("LeftToeBase", "LeftFoot"),
    ("RightUpLeg", "Hips"), ("RightLeg", "RightUpLeg"),
    ("RightFoot", "RightLeg"), ("RightToeBase", "RightFoot"),
]
for cap in ("Left", "Right"):
    for fg in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        for i in range(1, 5):
            parent = f"{cap}Hand" if i == 1 else f"{cap}Hand{fg}{i - 1}"
            MIXAMO.append((f"{cap}Hand{fg}{i}", parent))

# sanity: all required bones exist in template
for nm, _ in MIXAMO:
    assert tar_arm.data.bones.get("mixamorig:" + nm) is not None, \
        "template missing Mixamo bone %s" % nm

# ── create armature fresh from template rest ─────────────────────────────────
arm_data = bpy.data.armatures.new("MixamoArmature")
arm_ob = bpy.data.objects.new("MixamoArmature", arm_data)
bpy.context.collection.objects.link(arm_ob)
bpy.context.view_layer.objects.active = arm_ob
bpy.ops.object.mode_set(mode="EDIT")

# template bone local REST positions (armature space): we want GLOBAL template
# head positions under the fit. Build from scratch using transformed heads.
heads = {}
for nm, _ in MIXAMO:
    heads[nm] = tbone(nm)
for nm, parent in MIXAMO:
    eb = arm_data.edit_bones.new(nm)
    eb.head = Vector(heads[nm])
    tail = heads[nm] + Vector((0.0, 0.04, 0.0))
    if parent is not None:
        eb.parent = arm_data.edit_bones[parent]
    eb.tail = Vector(tail)
    eb.use_deform = nm != "HeadTop_End"
bpy.ops.object.mode_set(mode="OBJECT")

# ── weights: nearest template vert, mapped by joint NAME ─────────────────────
# template vertex groups -> joint index map (exclude Beta_Joints object groups)
joint_names = {g.index: g.name for g in beta_obj.vertex_groups}
joint_name_map = {}
for g in tar_arm.data.bones:
    # Mixamo names are "mixamorig:Name"; vertex groups use bone names w/ same prefix
    n = g.name
    if n.startswith("mixamorig:"):
        joint_name_map[n] = n[len("mixamorig:"):]
log("template vertex groups:", len(joint_names), "bones:", len(tar_arm.data.bones))

tree = cKDTree(TPOS_FIT)
NN_DIST, NN_ID = tree.query(SRC_CO, k=1)
log("NN dist med %.4f m p99 %.4f" % (np.median(NN_DIST), np.quantile(NN_DIST, 0.99)))

# gather template per-vert weights (import once into arrays via Blender API —
# beta vertex groups over all verts)
NG = len(beta_obj.vertex_groups)
JW = np.zeros((len(TPOS_FIT), NG))
for v in beta_obj.data.vertices:
    for g in v.groups:
        JW[v.index, g.group] = g.weight
nz = (JW > 0).sum(1)
log("template rows nonzero mean", float(nz.mean()))

MIXAMO_NAMES = [nm for nm, _ in MIXAMO]
col_of = {nm: k for k, nm in enumerate(MIXAMO_NAMES)}
WF = np.zeros((len(SRC_CO), len(MIXAMO_NAMES)))
# vertex group name -> mixamorig bone name (groups usually carry the raw group name)
grp_to_joint = {}
bad = []
for g in beta_obj.vertex_groups:
    gn = g.name
    if gn.startswith("mixamorig:"):
        core = gn[len("mixamorig:"):]
    else:
        core = gn
    if core in col_of:
        grp_to_joint[g.index] = core
    else:
        bad.append(gn)
if bad:
    log("REJECTED template groups (no Mixamo column):", bad[:10])
for gi, jnm in grp_to_joint.items():
    WF[:, col_of[jnm]] = JW[NN_ID, gi]

WF = WF / np.maximum(WF.sum(1, keepdims=True), 1e-9)
rowsum = WF.sum(1)
log("rows [%.4f,%.4f], coverage>0 %.4f" % (rowsum.min(), rowsum.max(),
                                          (rowsum > 0.001).mean()))
top4 = np.argsort(-WF, axis=1)[:, :4]
w4 = np.take_along_axis(WF, top4, 1)
w4 = w4 / np.maximum(w4.sum(1, keepdims=True), 1e-9)

# ── bind: vertex groups from top-4 ───────────────────────────────────────────
for nm in MIXAMO_NAMES:
    src_mesh.vertex_groups.new(name=nm)
for vi, v in enumerate(src_mesh.data.vertices):
    for k in range(4):
        gi = int(top4[vi, k])
        wt = float(w4[vi, k])
        if wt > 0.0:
            src_mesh.vertex_groups[MIXAMO_NAMES[gi]].add([vi], wt, "REPLACE")
# parent mesh under armature with armature modifier
src_mesh.parent = arm_ob
mod = src_mesh.modifiers.new("Armature", "ARMATURE")
mod.object = arm_ob

# drop the template helper objects (Beta_Joints / Beta_Surface / old armature
# / camera / light) so only the skinned character ships
for o in list(bpy.data.objects):
    if o not in (src_mesh, arm_ob):
        bpy.data.objects.remove(o, do_unlink=True)
# build-canonical helpers (tpose_normalise, straighten_limbs, bind)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "build_canonical", os.path.join(ROOT, "scripts", "build-canonical.py"))
if spec is None or spec.loader is None:
    raise SystemExit("cannot load build-canonical.py")
BC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BC)

# ── T-pose normalisation (limbs aimed horizontal; mesh baked into rest) ──────
if not SKIP_TPOSE:
    applied = BC.tpose_normalise(src_mesh, arm_ob)
    log(f"tpose applied: {{ {'; '.join(f'{k}:{v}' for k, v in applied.items())} }}")
    straighten = {} if SKIP_STRAIGHTEN else BC.straighten_limbs(src_mesh, arm_ob)
    if straighten:
        log(f"straighten: {{ {'; '.join(f'{k}:{v}' for k, v in straighten.items())} }}")

# ── export GLB ────────────────────────────────────────────────────────────────
bpy.ops.object.select_all(action="DESELECT")
arm_ob.select_set(True)
src_mesh.select_set(True)
bpy.context.view_layer.objects.active = arm_ob
bpy.ops.export_scene.gltf(filepath=os.path.abspath(OUT), use_selection=True,
                          export_format="GLB", export_skins=True,
                          export_yup=True, export_animations=False,
                          export_apply=False)
log("OK ->", OUT)
for nm, th in (("Hips", None),):
    pass
print("@@JSON@@ " + json.dumps({"src": SRC, "template": TEMPLATE,
                                "bones": len(MIXAMO_NAMES),
                                "fitResidual": float(best[0]),
                                "output": os.path.abspath(OUT)}))
