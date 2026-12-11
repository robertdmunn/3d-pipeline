#!/usr/bin/env python3
# Third-party: Anymate (Stanford). See NOTICE.
"""export_anymate.py — export Anymate test-set assets to plain GLBs + GT JSON.

Usage (inside ~/venvs/anymate, or any env with torch+numpy):
  python3 scripts/export_anymate.py --indices 3130,822,660 [--out-dir assets/anymate]
  python3 scripts/export_anymate.py --select N [--exclude stems.txt]   # print ranked candidates

Export matches the tranche convention: GLB = POSITION-only mesh (y in [0,1]
normalized as in the source mesh_pc), gt.json = {index, name, joints_num,
bones_num, height, joints, bones} with raw GT coordinates.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import torch

PT = "/home/rmunn/git/Anymate/Anymate/data/Anymate_test.pt"


def write_glb(path, positions, faces):
    pos = np.ascontiguousarray(positions, dtype=np.float32)
    idx = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)
    pos_min = pos.min(axis=0)
    pos_max = pos.max(axis=0)
    face_count = int(idx.size)
    bin_pos = pos.tobytes()
    bin_idx = idx.tobytes()
    pad = lambda b: b + b"\x00" * ((4 - len(b) % 4) % 4)
    bin_pos = pad(bin_pos)
    bin_idx = pad(bin_idx)
    bin_data = bin_pos + bin_idx
    bin_len = len(bin_data)
    pos_bv = 0
    idx_bv = 1
    pos_accessor = 0
    idx_accessor = 1
    gltf = {
        "asset": {"version": "2.0", "generator": "export_anymate.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": pos_accessor},
                                      "indices": idx_accessor,
                                      "mode": 4}]}],
        "accessors": [
            {"bufferView": pos_bv, "componentType": 5126, "count": int(pos.shape[0]),
             "type": "VEC3", "min": [float(x) for x in pos_min],
             "max": [float(x) for x in pos_max]},
            {"bufferView": idx_bv, "componentType": 5125, "count": face_count, "type": "SCALAR",
             "min": [int(idx.min())], "max": [int(idx.max())]},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(bin_pos), "target": 34962},
            {"buffer": 0, "byteOffset": len(bin_pos), "byteLength": len(bin_idx), "target": 34963},
        ],
        "buffers": [{"byteLength": bin_len}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad_json = lambda b: b + b" " * ((4 - len(b) % 4) % 4)
    json_bytes = pad_json(json_bytes)
    total = 12 + 8 + len(json_bytes) + 8 + bin_len
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", bin_len, 0x004E4942))
        f.write(bin_data)


def load_test():
    return torch.load(PT, weights_only=False, map_location="cpu")


def export_asset(d, out_dir, index):
    verts = d["mesh_pc"][:, :3].numpy().astype(np.float32)
    faces = d["mesh_face"].numpy().astype(np.int32)
    stem = f"anymate_{index}"
    glb = os.path.join(out_dir, f"{stem}.glb")
    gt = os.path.join(out_dir, f"{stem}-gt.json")
    write_glb(glb, verts, faces)
    joints = d["joints"][:d["joints_num"]].numpy().astype(np.float64)
    bones = d["bones"][:d["bones_num"]].numpy().astype(np.float64)
    height = float(joints[:, 1].max() - joints[:, 1].min()) if len(joints) else 0.0
    with open(gt, "w") as f:
        json.dump({"index": index, "name": d["name"],
                   "joints_num": int(d["joints_num"]), "bones_num": int(d["bones_num"]),
                   "height": height,
                   "joints": joints.tolist(),
                   "bones": bones.tolist()}, f)
    return stem


def score_asset(d):
    """Humanoid-ness: narrow x-spread, y-tall, bilateral mirror fraction."""
    joints = d["joints"][:d["joints_num"]].numpy().astype(np.float64)
    h = joints[:, 1].max() - joints[:, 1].min()
    if h < 0.5:
        return None
    x_spread = joints[:, 0].max() - joints[:, 0].min()
    # degenerate: all joints collapsed onto the vertical axis
    if x_spread < 0.12 * h:
        return None
    # bilateral mirror fraction: fraction of joints that have a near-mirror partner
    # bilateral mirror fraction: distance from each joint's mirror image
    # (x flipped across the x=0 plane) to its nearest neighbouring joint
    mirror = joints.copy()
    mirror[:, 0] *= -1.0
    dmat = np.linalg.norm(mirror[:, None, :] - joints[None, :, :], axis=2)
    matched = dmat.min(axis=1) < 0.35
    dist = dmat.min(axis=1)
    mirror_err = np.where(matched, dist, 2 * h)
    mirror_frac = 1.0 - min(1.0, float(np.mean(mirror_err)) / max(h, 1e-6))
    x_ratio = x_spread / h
    return {"joints": int(d["joints_num"]), "bones": int(d["bones_num"]),
            "vert_count": int(d["mesh_pc"].shape[0]),
            "x_ratio": round(x_ratio, 3),
            "mirror_frac": round(mirror_frac, 3),
            "score": round(0.75 * mirror_frac - 0.25 * min(1.0, x_ratio / 1.2), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indices", default=None)
    ap.add_argument("--select", type=int, default=None)
    ap.add_argument("--exclude", default=None, help="JSON list of stems to exclude")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    ds = load_test()
    if args.select:
        exclude = set()
        if args.exclude and os.path.exists(args.exclude):
            exclude = set(json.load(open(args.exclude)))
        scored = []
        for i, d in enumerate(ds):
            s = score_asset(d)
            if s is None:
                continue
            stem = f"anymate_{i}"
            if stem in exclude:
                continue
            scored.append((i, s))
        scored.sort(key=lambda x: x[1]["score"], reverse=True)
        for i, s in scored[: args.select]:
            stem = f"anymate_{i}"
            if stem in exclude:
                continue
            print(f"{i:5d}  joints={s['joints']:3d} bones={s['bones']:3d} "
                  f"verts={s['vert_count']:6d} x_ratio={s['x_ratio']:.3f} "
                  f"mirror={s['mirror_frac']:.2f} score={s['score']:.3f}  {stem}")
        return
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "anymate")
    os.makedirs(out_dir, exist_ok=True)
    for i in [int(x) for x in args.indices.split(",")]:
        stem = export_asset(ds[i], out_dir, i)
        print("exported", stem)


if __name__ == "__main__":
    sys.exit(main())
