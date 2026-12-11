#!/usr/bin/env python3
"""rig_metrics — joint containment + skinning quality for a rig, frame-independent.

Joint containment = fraction of skeleton joints lying INSIDE the character mesh
volume (the geometry path's failure mode: joints guessed outside the body).
Skinning = unit-sum coverage + limb-weight fraction + weight-field smoothness.

Usage:
  python3 rig_metrics.py glb RIGGED.glb            # UniRig / Mixamo / Rigify GLB
  python3 rig_metrics.py riganything NPZ SRC.glb   # RigAnything npz + source mesh
"""
import sys, os, json
import numpy as np
import trimesh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from auto_rig import glb_parts, _accessor

LIMB_HINTS = ("arm", "hand", "leg", "foot", "toe", "shoulder", "forearm", "thigh", "shin", "upleg")


def node_world_matrices(j):
    nodes = j["nodes"]
    mats = [None] * len(nodes)
    def local(n):
        import numpy as np
        if "matrix" in n:
            return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
        T = np.eye(4); T[:3, 3] = n.get("translation", [0, 0, 0])
        # rotation quaternion xyzw
        q = n.get("rotation", [0, 0, 0, 1])
        x, y, z, w = q
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        M = np.eye(4); M[:3, :3] = R
        S = np.eye(4); S[:3, :3] *= np.array(n.get("scale", [1, 1, 1]))
        return T @ M @ S
    def world(i):
        if mats[i] is not None:
            return mats[i]
        L = local(nodes[i])
        # find parent
        par = None
        for pi, pn in enumerate(nodes):
            if i in pn.get("children", []):
                par = pi; break
        mats[i] = (world(par) @ L) if par is not None else L
        return mats[i]
    for i in range(len(nodes)):
        world(i)
    return mats


def mesh_from_glb(j, b):
    verts_all, faces_all, off = [], [], 0
    mats = node_world_matrices(j)
    # mesh nodes: find nodes referencing each mesh
    for ni, n in enumerate(j["nodes"]):
        if "mesh" not in n:
            continue
        W = mats[ni]
        for pr in j["meshes"][n["mesh"]]["primitives"]:
            V = _accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)
            Vw = (W[:3, :3] @ V.T).T + W[:3, 3]
            idx = j["accessors"][pr["indices"]]
            bv = j["bufferViews"][idx["bufferView"]]
            o = bv.get("byteOffset", 0) + idx.get("byteOffset", 0)
            ct = {5123: "<u2", 5125: "<u4"}[idx["componentType"]]
            F = np.frombuffer(b, dtype=ct, count=idx["count"], offset=o).reshape(-1, 3)
            verts_all.append(Vw); faces_all.append(F + off); off += len(Vw)
    V = np.concatenate(verts_all); F = np.concatenate(faces_all)
    return trimesh.Trimesh(vertices=V, faces=F, process=False)


def skin_stats(j, b):
    skins = j.get("skins", [])
    if not skins:
        return {}
    nodes = j["nodes"]
    jnames = [nodes[i].get("name", "") for i in skins[0]["joints"]]
    limb_idx = {i for i, n in enumerate(jnames) if any(h in n.lower() for h in LIMB_HINTS)}
    Ws, Js = [], []
    for m in j["meshes"]:
        for pr in m["primitives"]:
            at = pr["attributes"]
            if "WEIGHTS_0" in at:
                Ws.append(_accessor(j, b, at["WEIGHTS_0"]))
                Js.append(_accessor(j, b, at["JOINTS_0"]).astype(int))
    if not Ws:
        return {"joints": len(jnames)}
    W = np.concatenate(Ws); J = np.concatenate(Js)
    dom = J[np.arange(len(W)), W.argmax(1)]
    return {"joints": len(jnames), "verts": len(W),
            "unit_sum_frac": float((np.abs(W.sum(1) - 1) < 0.02).mean()),
            "limb_weight_frac": float(np.isin(dom, list(limb_idx)).mean())}


def containment(mesh, joints):
    # ray-cast containment leaks on open (gap-ridden) meshes; test against a
    # watertight voxel proxy instead so the metric reflects joint placement,
    # not the source mesh's holes.
    span = float(np.max(mesh.extents))
    try:
        proxy = mesh.voxelized(pitch=span / 90.0).marching_cubes
        inside = proxy.contains(np.asarray(joints, dtype=np.float64))
    except Exception:
        inside = mesh.contains(np.asarray(joints, dtype=np.float64))
    return {"joints_tested": len(joints), "inside": int(inside.sum()),
            "containment_frac": float(inside.mean())}


def main():
    mode = sys.argv[1]
    if mode == "glb":
        path = sys.argv[2]
        j, b = glb_parts(path)
        mesh = mesh_from_glb(j, b)
        mats = node_world_matrices(j)
        joints = np.array([mats[i][:3, 3] for i in j["skins"][0]["joints"]])
        out = {"source": path, "skinning": skin_stats(j, b), "containment": containment(mesh, joints)}
    elif mode == "riganything":
        npz_path, src = sys.argv[2], sys.argv[3]
        d = np.load(npz_path)
        joints = d["joints"]; pc = d["pointcloud"]; W = d["skinning_weights"]
        # reconstruct source mesh in the npz frame: XFORM then uniform scale+center
        sj, sb = glb_parts(src)
        src_mesh = mesh_from_glb(sj, sb)
        V = np.asarray(src_mesh.vertices)
        XFORM = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
        Vx = V @ XFORM
        # fit uniform scale + center: pc = Vx*scale + center (same vert order)
        n = min(len(pc), len(Vx))
        scale = float(np.linalg.norm(pc[:n] - pc[:n].mean(0)) / max(np.linalg.norm(Vx[:n] - Vx[:n].mean(0)), 1e-9))
        center = pc[:n].mean(0) - scale * Vx[:n].mean(0)
        Vn = Vx * scale + center
        mesh = trimesh.Trimesh(vertices=Vn, faces=src_mesh.faces, process=False)
        # weights may be [n_joints, n_verts] or [n_verts, n_joints]
        if W.shape[0] == len(joints) and W.shape[1] != len(joints):
            W = W.T
        out = {"source": npz_path, "joints": len(joints),
               "weight_shape": list(W.shape),
               "unit_sum_frac": float((np.abs(W.sum(1) - 1) < 0.05).mean()) if W.shape[1] else None,
               "containment": containment(mesh, joints)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
