# bench_frames — measure deformation quality of a baked (animated) rig GLB by
# sampling frames of each clip and computing per-edge stretch vs the bind pose.
# Usage: blender -b --python bench_frames.py -- GLB TAG [frames_per_clip]
import sys, json
import bpy
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
GLB, TAG = a[0], a[1]
N = int(a[2]) if len(a) > 2 else 12

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
ob = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
eidx = np.array([e.vertices[:] for e in ob.data.edges])


def eco():
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    ev = ob.evaluated_get(dg); me = ev.to_mesh()
    arr = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", arr)
    ev.to_mesh_clear(); return arr.reshape(-1, 3)


# bind/rest pose: clear any action, evaluate
if arm.animation_data:
    arm.animation_data.action = None
rest = eco()
rl = np.linalg.norm(rest[eidx[:, 0]] - rest[eidx[:, 1]], axis=1)
valid = rl > 1e-4
rl_v = rl[valid]; ei_v = eidx[valid]

actions = [act for act in bpy.data.actions if act.frame_range[1] > act.frame_range[0]]
if not arm.animation_data:
    arm.animation_data_create()
results = {}
for act in actions:
    arm.animation_data.action = act
    f0, f1 = act.frame_range
    frames = np.linspace(f0, f1, N)
    maxs, p99s, tear15, tear12 = [], [], [], []
    for f in frames:
        bpy.context.scene.frame_set(int(f))
        co = eco()
        dl = np.linalg.norm(co[ei_v[:, 0]] - co[ei_v[:, 1]], axis=1)
        st = dl / rl_v
        maxs.append(float(st.max())); p99s.append(float(np.percentile(st, 99)))
        tear15.append(int((st > 1.5).sum())); tear12.append(int((st > 1.2).sum()))
    results[act.name] = {"frames": N, "max_stretch": round(max(maxs), 3),
                         "p99_stretch_worst": round(max(p99s), 3),
                         "p99_stretch_mean": round(float(np.mean(p99s)), 3),
                         "tear_gt1.5_worst": max(tear15), "tear_gt1.2_worst": max(tear12)}
print("@@JSON@@" + json.dumps({"tag": TAG, "clips": results}))
