#!/usr/bin/env python3
# Third-party: Anymate (Stanford). See NOTICE.
"""compare_rig.py — score our pipeline's rig against Anymate ground truth.

Space mapping: Anymate GT joints live in pc space (y-up, centered, ~2.0
tall); our rigged GLB is the pipeline's canonical output (re-normalized,
T-POSED — arms rotated out per the rig's tpose normalisation). An affine
(y-height scale + ground/bbox-center offsets) maps rigged-Glb -> pc space
and is valid for the POSE-INVARIANT structure: central column, legs,
shoulder joints. Arm joints are excluded from positional comparison (the
T-pose rotates them); arms are compared as BONE LENGTHS instead.

GT correspondences are DECODED FROM THE BONES ARRAY (measured, not
eyeballed): the bones (head,tail) segments chain joints into
pelvis/spine/neck/head, hip->knee->ankle->toe legs, and single-bone
shoulder->wrist arms with finger chains — see the LANDMARKS table comments.

Usage:
  ~/venvs/anymate/bin/python scripts/compare_rig.py RIGGED.glb GT.json
"""
import argparse
import json
import struct
import sys

import numpy as np


def load_glb(path):
    raw = open(path, "rb").read()
    ln = struct.unpack("<I", raw[12:16])[0]
    J = json.loads(raw[20:20 + ln])
    bin_off = 20 + ln
    cl, _ = struct.unpack("<I4s", raw[bin_off:bin_off + 8])
    return J, raw[bin_off + 8:bin_off + 8 + cl]


def accessor(J, BIN, idx):
    a = J["accessors"][idx]
    bv = J["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    ct = {5126: "f4", 5123: "u2", 5125: "u4", 5121: "u1"}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    return np.frombuffer(BIN, dtype=np.dtype(ct), count=a["count"] * n,
                         offset=off).reshape(a["count"], n)


def our_joints(glb_path):
    """skin-joint world positions at rest (root->node TRS composition)."""
    J, BIN = load_glb(glb_path)
    if not J.get("skins"):
        sys.exit("no skin in rigged GLB")
    joints_idx = J["skins"][0]["joints"]
    parent = {}
    for i, nd in enumerate(J["nodes"]):
        for c in nd.get("children", []):
            parent[c] = i

    def local(ni):
        nd = J["nodes"][ni]
        if "matrix" in nd:
            return np.array(nd["matrix"], np.float64).reshape(4, 4).T
        M = np.eye(4)
        q = np.array(nd.get("rotation", [0, 0, 0, 1]), np.float64)
        x, y, z, w = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M[:3, :3] = R @ np.diag(nd.get("scale", [1, 1, 1]))
        M[:3, 3] = nd.get("translation", [0, 0, 0])
        return M

    def world(ni):
        chain = []
        cur = ni
        while cur is not None:
            chain.append(cur)
            cur = parent.get(cur)
        M = np.eye(4)
        for n in reversed(chain):
            M = M @ local(n)
        return M[:3, 3]

    pts = np.array([world(ni) for ni in joints_idx])
    names = [J["nodes"][ni].get("name", "?") for ni in joints_idx]
    return pts, dict(zip(names, pts))


def mesh_extents(glb_path):
    J, BIN = load_glb(glb_path)
    mins, maxs = [], []
    for m in J["meshes"]:
        for pr in m["primitives"]:
            acc = J["accessors"][pr["attributes"]["POSITION"]]
            mins.append(acc["min"])
            maxs.append(acc["max"])
    return np.array(mins).min(0), np.array(maxs).max(0)


# our Mixamo joint -> decoded GT joint index (asset-3130 decode; see
# decode_gt output: every correspondence below is a bones-array segment
# endpoint, except HeadTop_End <-> j29 (topmost GT joint = head/hat top)).
LANDMARKS = [
    ("Hips", 1, "pelvis (bone1 head)"),
    ("Spine", 27, "spine lower (bone1 tail)"),
    ("Spine1", 2, "chest (y=0.34)"),
    ("Spine2", 28, "spine mid (bone2 tail)"),
    ("Neck", 3, "neck base (bone3 head)"),
    ("Head", 4, "head (bone3 tail / bone4 head)"),
    ("HeadTop_End", 29, "head top (bone4 tail, topmost GT joint)"),
    ("LeftUpLeg", 19, "hip L (bone19 head)"),
    ("LeftLeg", 20, "knee L (bone19 tail / bone20 head)"),
    ("LeftFoot", 23, "ankle L (near-ground pair)"),
    ("LeftToeBase", 24, "toe L (bone23 tail)"),
    ("RightUpLeg", 21, "hip R (bone21 head)"),
    ("RightLeg", 22, "knee R (bone21 tail / bone22 head)"),
    ("RightFoot", 0, "ankle R (near-ground pair)"),
    ("RightToeBase", 25, "toe R (bone25 head)"),
]
# Mixamo's Shoulder is a clavicle sitting at the torso center (x~0) while the
# GT arm attaches at the deltoid (x~+-0.19); the pose-invariant counterpart of
# the GT shoulder is the ARM-CHAIN ROOT (UpperArm), so it is compared too.
ARM_ROOT = [("LeftArm", 5, "arm root L vs GT shoulder (bone5 head)"),
            ("RightArm", 12, "arm root R vs GT shoulder (bone12 head)")]

# The GT bones array carries NO left/right naming — L/R assignment on the GT
# side is ours. Bilateral structures are therefore matched mirror-agnostically:
# each landmark may align with its GT joint OR its decoded mirror partner.
GT_MIRROR = {19: 21, 21: 19, 20: 22, 22: 20, 23: 0, 0: 23, 24: 25, 25: 24,
             5: 12, 12: 5}  # central-column joints self-mirror (absent = self)
# arms: bone-length comparison (pose-invariant). GT arm = single
# shoulder->wrist bone (bone5/12, len 0.390) + hand (bone6/13 -> j30/j33).
GT_ARM = {"upper_plus_fore": (5, None), "hand": (6, None)}
SIDE = {"Left": (5, 6), "Right": (12, 13)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rigged")
    ap.add_argument("gt")
    ap.add_argument("--threshold", type=float, default=0.1,
                    help="Anymate joint hit threshold (pc space)")
    ARGS = ap.parse_args()

    import torch
    ds = torch.load("/home/rmunn/git/Anymate/Anymate/data/Anymate_test.pt",
                    weights_only=False)
    gtmeta = json.load(open(ARGS.gt))
    d = ds[gtmeta["index"]]
    pc = d["pc"][:, :3].numpy().astype(np.float64)
    gt_j = d["joints"][:int(d["joints_num"]), :3].numpy().astype(np.float64)
    gt_bones = d["bones"][:int(d["bones_num"]), :6].numpy().astype(np.float64)
    pc_h = float(pc[:, 1].max() - pc[:, 1].min())

    our, byname = our_joints(ARGS.rigged)
    mmin, mmax = mesh_extents(ARGS.rigged)
    m_h = float(mmax[1] - mmin[1])
    s = pc_h / m_h
    # ground (min y) + x/z center alignment
    off = np.array([(pc[:, 0].max() + pc[:, 0].min()) / 2 - s * (mmax[0] + mmin[0]) / 2,
                    pc[:, 1].min() - s * mmin[1],
                    (pc[:, 2].max() + pc[:, 2].min()) / 2 - s * (mmax[2] + mmin[2]) / 2])
    print(f"affine rigged->pc: scale={s:.4f} (heights {m_h:.3f}->{pc_h:.3f}) "
          f"offset={np.round(off, 4).tolist()}")

    def to_pc(p):
        return p * s + off

    print(f"\nour joints: {len(our)} | GT joints: {len(gt_j)} | "
          f"model height pc-space: {pc_h:.3f}")
    print("\n== pose-invariant landmark comparison (positions in pc space; "
          "bilateral rows matched mirror-agnostically) ==")
    print(f"{'landmark':<16} {'ours (pc)':<28} {'GT (pc)':<28} {'dist':>6} {'/H':>6}")
    dists = []
    for name, gi, why in LANDMARKS:
        if name not in byname:
            print(f"{name:<16} MISSING in our rig")
            continue
        o = to_pc(byname[name])
        g = gt_j[gi]
        gm = gt_j[GT_MIRROR.get(gi, gi)]
        dist = float(min(np.linalg.norm(o - g), np.linalg.norm(o - gm)))
        dists.append(dist)
        print(f"{name:<16} {np.round(o, 3).tolist()!s:<28} {np.round(g, 3).tolist()!s:<28} "
              f"{dist:6.3f} {dist / pc_h:6.3f}  # {why}")
    print(f"\nlandmark mean dist: {np.mean(dists):.4f}  "
          f"max: {np.max(dists):.4f}  (fractions of height: "
          f"{np.mean(dists) / pc_h:.3f} / {np.max(dists) / pc_h:.3f})")

    print("\n== arm-chain root vs GT shoulder (pose-invariant position; "
          "mirror-agnostic) ==")
    for name, gi, why in ARM_ROOT:
        if name not in byname:
            print(f"{name:<16} MISSING")
            continue
        o = to_pc(byname[name])
        g = gt_j[gi]
        gm = gt_j[GT_MIRROR.get(gi, gi)]
        dist = float(min(np.linalg.norm(o - g), np.linalg.norm(o - gm)))
        print(f"{name:<16} {np.round(o, 3).tolist()!s:<28} {np.round(g, 3).tolist()!s:<28} "
              f"{dist:6.3f} {dist / pc_h:6.3f}  # {why}")

    print("\n== arm comparison (bone LENGTHS, pose-invariant) ==")
    for side, (gt_arm_bi, gt_hand_bi) in SIDE.items():
        gt_arm = float(np.linalg.norm(gt_bones[gt_arm_bi][3:] - gt_bones[gt_arm_bi][:3]))
        gt_hand = float(np.linalg.norm(gt_bones[gt_hand_bi][3:] - gt_bones[gt_hand_bi][:3]))
        arm = byname.get(f"{side}Arm")
        fore = byname.get(f"{side}ForeArm")
        hand = byname.get(f"{side}Hand")
        if arm is None or fore is None or hand is None:
            print(f"{side}: arm joints missing")
            continue
        ours_total = float(np.linalg.norm(to_pc(fore) - to_pc(arm))
                           + np.linalg.norm(to_pc(hand) - to_pc(fore)))
        ours_hand = float(np.linalg.norm(to_pc(byname[f"{side}Middle3"])
                                         - to_pc(hand))) if f"{side}Middle3" in byname else float("nan")
        print(f"{side}: shoulder->wrist ours={ours_total:.3f} "
              f"gt seg1={gt_arm:.3f} gt seg1+2={gt_arm + gt_hand:.3f} "
              f"(Δ vs seg1+2 {ours_total - gt_arm - gt_hand:+.3f}) | "
              f"hand ours={ours_hand:.3f} gt seg2={gt_hand:.3f}")
        print("      (GT segment semantics ambiguous at this rig granularity: "
              "seg1 0.390 is either the full arm or the upper arm with seg2 as "
              "forearm/hand — the robust check is seg1+2 vs our shoulder->wrist)")

    # Anymate-style joint metrics, with the pose caveat stated
    dm = np.sqrt(((gt_j[:, None, :] - to_pc(our)[None, :, :]) ** 2).sum(-1))
    print("\n== Anymate-style joint metrics (CAVEAT: our rig is T-posed, GT "
          "is arms-down — arm joints count as misses by construction) ==")
    print(f"precision@{ARGS.threshold}: {(dm.min(0) < ARGS.threshold).mean():.3f} "
          f"recall: {(dm.min(1) < ARGS.threshold).mean():.3f} "
          f"chamfer: {(dm.min(0).mean() + dm.min(1).mean()) / 2:.4f}")


if __name__ == "__main__":
    main()
