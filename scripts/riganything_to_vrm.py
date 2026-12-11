# riganything_to_vrm — build a clean VRM-named rigged GLB from a RigAnything npz
# Third-party: RigAnything (Adobe/UCSD), Mixamo (Adobe), Blender (GPL). See NOTICE.
# so the production bake_clips.py can retarget the same Mixamo clips onto it.
# Usage: blender -b --python riganything_to_vrm.py -- NPZ SRC_GLB OUT_GLB
import sys, os, json
import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig_benchmark as rb

a = sys.argv[sys.argv.index("--") + 1:]
NPZ, SRC, OUT = a[0], a[1], a[2]
ob, arm, names, jnpz, pc = rb.build_from_npz(NPZ, SRC)
pos_ov = {names[i]: Vector(jnpz[i]) for i in range(len(names))}
roles = rb.label_bones(arm, ob, pos_ov, (Vector(pc.min(0)), Vector(pc.max(0))))

VRM = {"hips": "hips", "spine": "spine", "chest": "chest", "neck": "neck", "head": "head",
       "upper_arm.L": "upper_arm.L", "lower_arm.L": "lower_arm.L", "hand.L": "hand.L",
       "upper_arm.R": "upper_arm.R", "lower_arm.R": "lower_arm.R", "hand.R": "hand.R",
       "upper_leg.L": "upper_leg.L", "lower_leg.L": "lower_leg.L", "foot.L": "foot.L",
       "upper_leg.R": "upper_leg.R", "lower_leg.R": "lower_leg.R", "foot.R": "foot.R"}
PARENT = {"spine": "hips", "chest": "spine", "neck": "chest", "head": "neck",
          "upper_arm.L": "chest", "lower_arm.L": "upper_arm.L", "hand.L": "lower_arm.L",
          "upper_arm.R": "chest", "lower_arm.R": "upper_arm.R", "hand.R": "lower_arm.R",
          "upper_leg.L": "hips", "lower_leg.L": "upper_leg.L", "foot.L": "lower_leg.L",
          "upper_leg.R": "hips", "lower_leg.R": "upper_leg.R", "foot.R": "lower_leg.R"}

rename = {bn: VRM[role] for role, bn in roles.items() if role in VRM}
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
for old, new in rename.items():
    if old in eb:
        eb[old].name = new
# reparent the core humanoid bones into a clean VRM tree (keep predicted heads)
for role, par_role in PARENT.items():
    bn = VRM[role]; pn = VRM[par_role]
    if bn in eb and pn in eb:
        eb[bn].parent = eb[pn]
        eb[bn].use_connect = False
if "hips" in eb:
    eb["hips"].parent = None
for b in eb:
    b.use_deform = True
bpy.ops.object.mode_set(mode="OBJECT")
# rename vertex groups to match
for old, new in rename.items():
    if old in ob.vertex_groups:
        ob.vertex_groups[old].name = new
# ensure armature modifier targets the arm
for m in ob.modifiers:
    if m.type == "ARMATURE":
        m.object = arm
# drop leftover imported source objects so only the bench mesh + rig export
for o in list(bpy.data.objects):
    if o not in (ob, arm):
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_skins=True,
                          export_def_bones=True, export_animations=False, export_apply=False,
                          export_materials="NONE")
print("@@JSON@@" + json.dumps({"roles": roles, "renamed": rename, "out": OUT,
                               "bones": len(arm.data.bones)}))
