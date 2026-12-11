#!/usr/bin/env python3
"""shrink_glb.py — decimate a high-density textured GLB (Blender headless).

Measured on pixal3d's ComfyUI_00011.glb: ratio 0.25 keeps 136k of 401k verts
with no visible loss at face/hand/foot closeups. Region-guarded decimation was
tried and REJECTED — it tore the shins and face apart — so this script uses
plain uniform collapse decimation.

Usage:
  blender -b --python scripts/shrink_glb.py -- SRC DST [--ratio 0.25]
"""
import bpy
import sys

a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
if len(a) < 2:
    raise SystemExit("usage: shrink_glb.py SRC DST [--ratio 0.25]")
src, dst = a[0], a[1]
ratio = float(a[a.index("--ratio") + 1]) if "--ratio" in a else 0.25

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
for ob in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
    before = len(ob.data.vertices)
    mod = ob.modifiers.new("shrink", "DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier=mod.name)
    print(f"SHRINK {ob.name}: {before} -> {len(ob.data.vertices)} verts "
          f"(ratio {ratio})")
bpy.ops.export_scene.gltf(
    filepath=dst, export_format="GLB", export_yup=True, export_apply=True,
    export_materials="EXPORT", export_image_format="AUTO",
)
print(f"WROTE {dst}")
