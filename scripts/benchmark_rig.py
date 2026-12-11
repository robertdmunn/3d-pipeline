#!/usr/bin/env python3
# Third-party: Anymate (Stanford), Blender (GPL). See NOTICE.
"""benchmark_rig — pose-normalized rig-accuracy benchmark vs Anymate GT.

Pure-python (no Blender, no numpy): parses the GLB rest joint transforms
directly, so ours (glTF y-up) and the Anymate GT json are compared in the
SAME frame (x lateral, y up, z depth).

Usage:
    python3 scripts/benchmark_rig.py [--gt-dir DIR] [--stem NAME ...]
                                     [--out FILE] [--limit N]

Recipe (see references/anymate-gt-benchmark.md):
  - affine align: scale = gt_height / our joint height (feet~0);
    offset: centroid x/z, ground-aligned y (pc_min_y -> gt_min_y)
  - mirror-agnostic per-joint nearest matching (accept x->-x)
  - pose-invariant bone-length comparison (W1 over a 41-point quantile grid,
    all bones and fingers-excluded)
  - finger chain lengths (pose-invariant, ours-only sanity record)
  - finger chains folded in via both naming conventions
    (LeftHandIndex1.., legacy LeftIndex1..)
"""
import argparse
import glob
import json
import math
import os
import struct
import sys


def glb_json(path):
    with open(path, "rb") as f:
        head = f.read(20)
        if head[:4] != b"glTF":
            raise ValueError("%s: not a glTF container" % path)
        ln = struct.unpack("<I", head[12:16])[0]
        return json.loads(f.read(ln))


def qrot(q):
    """quaternion (x,y,z,w) -> 3x3 rotation rows"""
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    x, y, z, w = x / n, y / n, z / n, w / n
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def compose(path):
    j = glb_json(path)
    nodes = j["nodes"]
    skins = j.get("skins", [])
    if not skins:
        return None
    joint_idx = skins[0]["joints"]
    children = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            children[c] = i
    roots = [i for i in range(len(nodes)) if i not in children]

    world_t = {}

    def walk(i, parent_rot, parent_t):
        n = nodes[i]
        t = n.get("translation", [0.0, 0.0, 0.0])
        r = qrot(n.get("rotation", [0.0, 0.0, 0.0, 1.0]))
        s = n.get("scale", [1.0, 1.0, 1.0])
        r_local = mat_mul(r, tuple(tuple(s[k] if k == m else 0.0 for k in range(3))
                                   for m in range(3)))
        if parent_rot is None:
            wrot = r_local
            wt = list(t)
        else:
            wrot = mat_mul(parent_rot, r_local)
            wt = [parent_t[k] + sum(parent_rot[k][m] * t[m] for m in range(3))
                  for k in range(3)]
        world_t[i] = wt
        for c in n.get("children", []):
            walk(c, wrot, wt)

    for r in roots:
        walk(r, None, [0.0, 0.0, 0.0])

    return {nodes[i].get("name", "node_%d" % i): world_t[i] for i in joint_idx}


def load_gt(path):
    with open(path) as f:
        d = json.load(f)
    J = d["joints"]
    lens = []
    for seg in d["bones"]:
        lens.append(math.dist(tuple(seg[:3]), tuple(seg[3:])))
    h = float(d.get("height") or (max(p[1] for p in J) - min(p[1] for p in J)))
    return J, lens, h


FINGER_KEYS = ("Index", "Middle", "Ring", "Pinky", "Thumb")


def is_finger_name(name):
    base = name.split(":")[-1]
    if not (base.startswith("Left") or base.startswith("Right")):
        return False
    return any(k in base for k in FINGER_KEYS)


def is_digit_name(name):
    base = name.split(":")[-1]
    return (base.startswith("Left") or base.startswith("Right")) and \
        any(k in base for k in FINGER_KEYS)


def quantile_w1(a, b, n=41):
    if not a or not b:
        return None
    qs = [i / (n - 1) for i in range(n)]

    def q(arr, p):
        s = sorted(arr)
        i = p * (len(s) - 1)
        lo = int(math.floor(i))
        hi = int(math.ceil(i))
        if lo == hi:
            return s[lo]
        frac = i - lo
        return s[lo] * (1 - frac) + s[hi] * frac

    qa = [q(a, p) for p in qs]
    qb = [q(b, p) for p in qs]
    return sum(abs(x - y) for x, y in zip(qa, qb)) / n


def mirror_min(pc, gt):
    best = None
    for p in pc:
        dx, dy, dz = p[0] - gt[0], p[1] - gt[1], p[2] - gt[2]
        d2 = dx * dx + dy * dy + dz * dz
        mx = -p[0] - gt[0]
        dm2 = mx * mx + dy * dy + dz * dz
        m = min(d2, dm2)
        if best is None or m < best:
            best = m
    return math.sqrt(best)


def score_one(stem, glb, gt_path):
    p = os.path.expanduser(glb)
    joints = compose(p)
    if joints is None:
        return {"stem": stem, "ok": False, "reason": "no skin/joints"}
    names = list(joints)
    pts = [joints[n] for n in names]
    min_y, max_y = min(q[1] for q in pts), max(q[1] for q in pts)
    our_h = max(max_y - min_y, 1e-3)
    gt_j, gt_lens, gt_h = load_gt(gt_path)
    scale = gt_h / our_h
    pc = [(x * scale, y * scale, z * scale) for x, y, z in pts]
    off = [sum(g[0] for g in gt_j) / len(gt_j) - sum(q[0] for q in pc) / len(pc),
           min(g[1] for g in gt_j) - min(q[1] for q in pc),
           sum(g[2] for g in gt_j) / len(gt_j) - sum(q[2] for q in pc) / len(pc)]
    pc = [(q[0] + off[0], q[1] + off[1], q[2] + off[2]) for q in pc]
    H = gt_h

    gt_to_our = [mirror_min(pc, g) for g in gt_j]
    our_to_gt = []
    for p_ in pc:
        d = min(sum((a - b) ** 2 for a, b in zip(p_, g)) for g in gt_j)
        p2 = (-p_[0], p_[1], p_[2])
        dm = min(sum((a - b) ** 2 for a, b in zip(p2, g)) for g in gt_j)
        our_to_gt.append(math.sqrt(min(d, dm)))
    chamfer = (sum(gt_to_our) / len(gt_to_our) +
               sum(our_to_gt) / len(our_to_gt)) / 2.0
    precision = sum(1 for d in gt_to_our if d <= 0.1 * H) / len(gt_to_our)
    recall = sum(1 for d in our_to_gt if d <= 0.1 * H) / len(our_to_gt)

    j = glb_json(p)
    nodes = j["nodes"]
    parent_of = {}
    for i2, n2 in enumerate(nodes):
        for c in n2.get("children", []):
            parent_of[c] = n2
    bone_lens = []
    for idx_s in j["skins"][0]["joints"]:
        nm = nodes[idx_s].get("name")
        par = parent_of.get(idx_s)
        if par is None:
            continue
        pn = par.get("name")
        if pn in joints:
            bone_lens.append((nm, math.dist(joints[nm], joints[pn])))
    w1_all = quantile_w1([s for _, s in bone_lens], gt_lens)
    w1_nf = quantile_w1([s for nm, s in bone_lens if not is_finger_name(nm)],
                        gt_lens)

    result = {
        "stem": stem,
        "ok": True,
        "our_joints": len(pts),
        "our_bones": len(bone_lens),
        "gt_joints": len(gt_j),
        "gt_bones": len(gt_lens),
        "scale": round(scale, 4),
        "chamfer_fracH": round(chamfer / H, 4),
        "precision@0.1": round(precision, 3),
        "recall@0.1": round(recall, 3),
        "landmark_mean_fracH": round(sum(gt_to_our) / len(gt_to_our) / H, 4),
        "landmark_max_fracH": round(max(gt_to_our) / H, 4),
        "len_w1": round(w1_all, 4) if w1_all is not None else None,
        "len_w1_no_fingers": round(w1_nf, 4) if w1_nf is not None else None,
    }

    # Finger chain lengths (pose-invariant; GT hand regions are too irregular
    # to anchor a meaningful wrist-nearest chamfer — GT exports arms-down bone
    # sets where elbows sit closer to a T-pose wrist than GT wrists do).
    # Reported per asset for OUR sanity tracking; GT has no per-digit labels.
    chains = {}
    for side, tag in (("Left", "L"), ("Right", "R")):
        chain_lens = []
        for digit in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
            seg = []
            for i in (1, 2, 3, 4):
                nm = "%sHand%s%d" % (side, digit, i)
                if nm not in joints:
                    nm = "%s%s%d" % (side, digit, i)  # legacy naming
                if nm in joints:
                    seg.append(joints[nm])
            if len(seg) >= 2:
                ln = sum(math.dist(seg[k], seg[k + 1])
                         for k in range(len(seg) - 1))
                chain_lens.append({"digit": digit,
                                   "bones": len(seg),
                                   "length_m": round(ln, 4)})
        chains[tag] = chain_lens
        if chain_lens:
            result[tag + "_finger_chain_len_mean_m"] = round(
                sum(c["length_m"] for c in chain_lens) / len(chain_lens), 4)
            chains[tag + "_chains"] = chain_lens
    result["finger_chains"] = chains
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", default=os.path.expanduser(
        "~/git/vtuber-rigging/assets/anymate"))
    ap.add_argument("--stem", action="append", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    canonicals = sorted(glob.glob(os.path.join(
        repo, "assets", "imported", "anymate_*-canonical.glb")))
    pairs = []
    for p in canonicals:
        stem = os.path.basename(p)[: -len("-canonical.glb")]
        gt = os.path.join(os.path.expanduser(a.gt_dir), stem + "-gt.json")
        if not os.path.exists(gt):
            continue
        if a.stem and stem not in a.stem:
            continue
        pairs.append((stem, p, gt))
    if a.limit:
        pairs = pairs[: a.limit]
    print("benchmark_rig: %d assets to score (gt-dir %s)" % (len(pairs),
                                                            a.gt_dir))

    results = []
    for stem, glb, gt_path in pairs:
        try:
            r = score_one(stem, glb, gt_path)
        except Exception as e:
            r = {"stem": stem, "ok": False, "reason": repr(e)}
        results.append(r)
        print("%s: ok=%s chamfer=%s landmark_mean=%s len_w1=%s finger_L=%s finger_R=%s"
              % (stem, r.get("ok"), r.get("chamfer_fracH"),
                 r.get("landmark_mean_fracH"), r.get("len_w1"),
                 r.get("L_finger_chain_len_mean_m"),
                 r.get("R_finger_chain_len_mean_m")))

    ok_res = [r for r in results if r.get("ok")]
    summary = {"assets_scored": len(results), "assets_ok": len(ok_res)}
    if ok_res:
        for key in ("chamfer_fracH", "precision@0.1", "recall@0.1",
                    "landmark_mean_fracH", "landmark_max_fracH",
                    "len_w1", "len_w1_no_fingers"):
            vals = [r[key] for r in ok_res if r.get(key) is not None]
            summary["mean_" + key] = round(sum(vals) / len(vals), 4)
        vals = [r[k] for r in ok_res for k in ("L_finger_chain_len_mean_m",
                                                 "R_finger_chain_len_mean_m")
                if r.get(k) is not None]
        if vals:
            summary["mean_finger_chain_len_m"] = round(sum(vals) / len(vals), 4)
    print("summary: " + json.dumps(summary))
    report = {"generated": "2026-12-06", "gt_dir": a.gt_dir,
              "assets": results, "summary": summary}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)
        print("report:", a.out)


if __name__ == "__main__":
    main()
