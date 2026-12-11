# clothing_weights — decouple loose hanging clothing (skirts/robes/cloaks) from
# the leg bones so they follow the pelvis gross motion instead of stretching with
# each leg bend. Tight clothing on the legs is left alone.
#
# Heuristic: a vertex is "loose cloth" if it sits below the hips, carries leg-bone
# weight, but lies OUTSIDE the leg core (far from the nearest leg bone segment).
# Such verts get their leg weight blended toward hips (pelvis), then weights are
# spatially smoothed to remove the discontinuities that tear under deformation.
#
# Usage: blender -b --python clothing_weights.py -- IN_GLB OUT_GLB [--blend 0.6]
import sys, json
import bpy
import numpy as np
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
IN, OUT = a[0], a[1]
BLEND = 0.6
if "--blend" in a:
    BLEND = float(a[a.index("--blend") + 1])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=IN)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
ob = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
bpy.context.view_layer.objects.active = arm
bw = {b.name: (arm.matrix_world @ b.head_local, arm.matrix_world @ b.tail_local)
      for b in arm.data.bones}

LEG = ["upper_leg.L", "lower_leg.L", "upper_leg.R", "lower_leg.R"]
leg_present = [n for n in LEG if n in bw]
hips = bw.get("hips")
if not leg_present or hips is None:
    print("@@JSON@@" + json.dumps({"error": "no legs/hips", "bones": list(bw)[:10]}))
    sys.exit(0)
z_hips = hips[0].z
# leg segments for distance test
segs = [(bw[n][0], bw[n][1]) for n in leg_present]


def seg_dist(P, a0, b0):
    ab = b0 - a0; L2 = float(ab @ ab)
    t = np.clip(((P - a0) @ ab) / max(L2, 1e-12), 0, 1)
    return np.linalg.norm(P - (a0 + t[:, None] * ab), axis=1)


co = np.array([ob.matrix_world @ v.co for v in ob.data.vertices])
# per-vertex weight vectors over the leg groups + hips
gi = {g.name: g.index for g in ob.vertex_groups}
W = np.zeros((len(co), len(ob.vertex_groups)))
for v in ob.data.vertices:
    for g in v.groups:
        W[v.index, g.group] = g.weight
leg_cols = [gi[n] for n in leg_present if n in gi]
hips_col = gi.get("hips")
leg_w = W[:, leg_cols].sum(axis=1)
# distance to nearest leg segment
dmin = np.full(len(co), 1e9)
for a0, b0 in segs:
    dmin = np.minimum(dmin, seg_dist(co, np.array(a0), np.array(b0)))
# loose cloth: below hips, leg-weighted, outside the leg core
loose = (co[:, 2] < z_hips + 0.02) & (leg_w > 0.25) & (dmin > 0.055)
n_loose = int(loose.sum())
if hips_col is not None and n_loose:
    moved = W[loose][:, leg_cols].sum(axis=1) * BLEND
    for c in leg_cols:
        W[loose, c] *= (1 - BLEND)
    W[loose, hips_col] += moved
# spatial smoothing of weights on the loose region (Laplacian, 3 iters) using
# mesh adjacency — removes sharp weight boundaries that tear
import bmesh
bm = bmesh.new(); bm.from_mesh(ob.data)
bm.verts.ensure_lookup_table()
adj = [[] for _ in range(len(co))]
for e in bm.edges:
    adj[e.verts[0].index].append(e.verts[1].index)
    adj[e.verts[1].index].append(e.verts[0].index)
bm.free()
idx = np.where(loose)[0]
for _ in range(3):
    for i in idx:
        nb = adj[i]
        if nb:
            W[i] = 0.5 * W[i] + 0.5 * W[nb].mean(axis=0)
# renormalize + write back
W = np.clip(W, 0, None)
s = W.sum(axis=1); s[s == 0] = 1; W /= s[:, None]
all_idx = list(range(len(co)))
for g in ob.vertex_groups:
    g.remove(all_idx)
for i in range(len(co)):
    nz = np.nonzero(W[i] > 1e-4)[0]
    for c in nz:
        ob.vertex_groups[c].add([i], float(W[i, c]), "REPLACE")
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_skins=True,
                          export_animations=False, export_materials="NONE")
print("@@JSON@@" + json.dumps({"loose_verts": n_loose, "blend": BLEND,
                               "total_verts": len(co), "out": OUT}))
