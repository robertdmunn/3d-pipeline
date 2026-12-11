#!/usr/bin/env python3
"""Automated validator for auto-rig pipeline outputs (pure Python + numpy).

Asserts, on a rigged GLB:
  1. Complete Mixamo-named humanoid bone hierarchy (22 bones, correct parent
     tree; extra bones — fingers, eyes, tails, root — are allowed).
  2. 100% of skinned vertices carry non-zero skin weights normalized to 1
     (tolerance 1e-3), joint indices in range, no NaN/inf.
  3. No NaN/inf positions, no degenerate (zero-area) triangles, indices in
     range.
  4. Required animation clips present and playable: channels target existing
     nodes, finite monotonic keyframe times, finite values, unit quaternions,
     non-zero duration, and actual motion (not a dead constant clip).

Usage:
  python3 scripts/validate_rigged.py <model.glb> [--require-swings]
                                   [--report out.json]
Exit 0 = PASS, 1 = FAIL. Writes a JSON report with per-check detail.
"""
import argparse
import json
import struct
import sys

import numpy as np

REQUIRED_BONES = [
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
]
# (parent, child) — HeadTop_End is optional and not asserted
BONE_TREE = [
    ("Hips", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"),
    ("Spine2", "Neck"), ("Neck", "Head"),
    ("Spine2", "LeftShoulder"), ("LeftShoulder", "LeftArm"),
    ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"),
    ("Spine2", "RightShoulder"), ("RightShoulder", "RightArm"),
    ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"),
    ("Hips", "LeftUpLeg"), ("LeftUpLeg", "LeftLeg"),
    ("LeftLeg", "LeftFoot"), ("LeftFoot", "LeftToeBase"),
    ("Hips", "RightUpLeg"), ("RightUpLeg", "RightLeg"),
    ("RightLeg", "RightFoot"), ("RightFoot", "RightToeBase"),
]
BASE_CLIPS = {"Idle", "Run", "Walk"}
SWING_CLIPS = {"Forehand", "Backhand", "Serve", "Lob"}


def read_glb(path):
    with open(path, "rb") as f:
        d = f.read()
    if d[:4] != b"glTF":
        raise ValueError("not a GLB file")
    ln = struct.unpack("<I", d[12:16])[0]
    j = json.loads(d[20:20 + ln])
    off = 20 + ln
    bin_data = b""
    while off + 8 <= len(d):
        clen, ctype = struct.unpack("<II", d[off:off + 8])
        if ctype == 0x004E4942:
            bin_data = d[off + 8:off + 8 + clen]
            break
        off += 8 + clen
    return j, bin_data


def accessor(j, bin_data, idx):
    a = j["accessors"][idx]
    bv = j["bufferViews"][a["bufferView"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    comp = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2",
            5125: "<u4", 5126: "<f4"}[a["componentType"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
             "MAT4": 16}[a["type"]]
    count = a["count"] * ncomp
    arr = np.frombuffer(bin_data, dtype=np.dtype(comp), count=count,
                        offset=start).reshape(a["count"], ncomp)
    if a.get("normalized") and comp != "<f4":
        info = np.iinfo(arr.dtype)
        arr = arr.astype(np.float64) / max(abs(info.min), info.max)
    return arr.astype(np.float64), a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--require-swings", action="store_true")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    j, bin_data = read_glb(args.model)
    nodes = j.get("nodes", [])
    checks = {}
    failures = []

    def check(name, ok, detail):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            failures.append(name)

    # ── 1. Mixamo hierarchy ──────────────────────────────────────────────
    skins = j.get("skins", [])
    if not skins:
        check("hierarchy", False, "no skin in file")
    else:
        joint_nodes = skins[0]["joints"]
        names = {nodes[n].get("name", ""): n for n in joint_nodes}
        missing = [b for b in REQUIRED_BONES if b not in names]
        parent_of = {}
        for ni, n in enumerate(nodes):
            for c in n.get("children", []):
                parent_of[c] = ni
        bad_links = []
        for p, c in BONE_TREE:
            if p in names and c in names:
                if parent_of.get(names[c]) != names[p]:
                    bad_links.append(f"{p}->{c}")
        check("hierarchy", not missing and not bad_links,
              {"missing": missing, "badLinks": bad_links,
               "jointCount": len(joint_nodes)})

    # ── 2/3. per-primitive geometry + weights ────────────────────────────
    prim_reports = []
    weights_ok = True
    geom_ok = True
    for mi, m in enumerate(j.get("meshes", [])):
        for pi, p in enumerate(m.get("primitives", [])):
            attrs = p.get("attributes", {})
            rep = {"mesh": mi, "prim": pi}  # type: dict
            if "POSITION" not in attrs:
                continue
            P, _ = accessor(j, bin_data, attrs["POSITION"])
            finite = np.isfinite(P).all()
            F = None
            if "indices" in p:
                F, _ = accessor(j, bin_data, p["indices"])
                F = F.astype(np.int64).reshape(-1, 3)
                idx_ok = bool((F >= 0).all() and (F < len(P)).all())
            else:
                F = np.arange(len(P)).reshape(-1, 3)
                idx_ok = True
            tri = P[F]
            area = 0.5 * np.linalg.norm(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            degen = int((area <= 1e-12).sum())
            rep.update({"verts": len(P), "tris": len(F),
                        "finitePositions": bool(finite),
                        "indicesInRange": idx_ok, "degenerateTris": degen})
            geom_ok &= bool(finite) and idx_ok and degen == 0
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                J, _ = accessor(j, bin_data, attrs["JOINTS_0"])
                W, _ = accessor(j, bin_data, attrs["WEIGHTS_0"])
                nj = len(skins[0]["joints"]) if skins else 0
                j_ok = bool((J >= 0).all() and (J < nj).all())
                sums = W.sum(axis=1)
                zero = int((sums <= 1e-6).sum())
                bad_norm = int((np.abs(sums - 1.0) > 1e-3).sum())
                w_finite = bool(np.isfinite(W).all())
                rep.update({"skinned": True, "jointsInRange": j_ok,
                            "zeroWeightVerts": zero,
                            "nonUnitSumVerts": bad_norm,
                            "finiteWeights": w_finite,
                            "weightSumMin": float(sums.min()),
                            "weightSumMax": float(sums.max())})
                weights_ok &= j_ok and zero == 0 and bad_norm == 0 and w_finite
            else:
                rep["skinned"] = False
                weights_ok = False
            prim_reports.append(rep)
    check("skinWeights", weights_ok,
          "100% non-zero unit-sum weights, indices in range, finite")
    check("geometry", geom_ok,
          "no NaN/inf positions, no degenerate tris, indices in range")
    checks["primitives"] = prim_reports

    # ── 4. clips ─────────────────────────────────────────────────────────
    anims = j.get("animations", [])
    by_name = {a.get("name", ""): a for a in anims}
    required = set(BASE_CLIPS)
    if args.require_swings:
        required |= {"Forehand", "Backhand", "Serve"}
    missing_clips = sorted(required - set(by_name))
    clip_reports = {}
    clips_ok = not missing_clips
    for name in sorted(set(by_name) & required):
        a = by_name[name]
        problems = []
        duration = 0.0
        moved = False
        for ch in a.get("channels", []):
            tgt = ch.get("target", {})
            node = tgt.get("node")
            if node is None or node >= len(nodes):
                problems.append("channel targets missing node")
                continue
            s = a["samplers"][ch["sampler"]]
            t, _ = accessor(j, bin_data, s["input"])
            v, _ = accessor(j, bin_data, s["output"])
            t = t.reshape(-1)
            if not np.isfinite(t).all() or not np.isfinite(v).all():
                problems.append("non-finite keyframe data")
            if len(t) < 2 or np.any(np.diff(t) <= 0):
                problems.append("times not strictly increasing")
            duration = max(duration, float(t[-1]) if len(t) else 0.0)
            path = tgt.get("path")
            if path == "rotation":
                norms = np.linalg.norm(v.reshape(-1, 4), axis=1)
                if np.any(np.abs(norms - 1.0) > 0.05):
                    problems.append("non-unit quaternions")
            if v.reshape(len(t), -1).max() - v.reshape(len(t), -1).min() > 1e-6:
                moved = True
        if duration <= 0.0:
            problems.append("zero duration")
        if not moved:
            problems.append("dead clip (no motion)")
        clip_reports[name] = {"duration": round(duration, 3),
                              "channels": len(a.get("channels", [])),
                              "problems": problems}
        clips_ok &= not problems
    check("clips", clips_ok,
          {"missing": missing_clips, "clips": clip_reports,
           "allAnimations": sorted(by_name)})

    report = {"model": args.model, "pass": not failures,
              "failures": failures, "checks": checks}
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=1)
    print(json.dumps({"model": args.model, "pass": not failures,
                      "failures": failures,
                      "clips": {k: v["duration"] for k, v in clip_reports.items()}},
                     indent=1))
    print("VALIDATOR " + ("PASS" if not failures else "FAIL"))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
