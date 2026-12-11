#!/usr/bin/env python3
"""compare_batch.py — scale-out GT scoring for the Anymate tranche.

Per asset (pose-invariant, semantics-free — the per-asset landmark decode
used for 3130 doesn't generalize):
  - pipeline exit + joint/bone counts ours vs GT
  - bone-length spectrum: Wasserstein-1 distance between our skin-joint
    parent-child lengths and GT bone lengths, both sorted and normalized by
    GT model height (units: fraction of model height)
  - topmost-joint height fraction, ours vs GT
Writes docs/anymate-tranche-scores.json + prints a table.
"""
import json
import sys

import numpy as np
import torch
from scipy.stats import wasserstein_distance
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "cr", os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_rig.py"))
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)

RIGGED = os.path.join(ROOT, "assets", "rigged")
GTDIR = os.path.join(ROOT, "assets", "anymate")
manifest = json.load(open(f"{GTDIR}/tranche-manifest.json"))

print("loading test set once ...")
ds = torch.load("/home/rmunn/git/Anymate/Anymate/data/Anymate_test.pt",
                weights_only=False)

results = []
for m in manifest:
    stem = m["stem"]
    out = {"stem": stem, "tier": m["tier"], "gt_joints": m["joints"],
           "gt_bones": m["bones"], "gt_verts": m["verts"]}
    d = ds[m["i"]]
    gt_j = d["joints"][:m["joints"], :3].numpy().astype(np.float64)
    gt_bones = d["bones"][:m["bones"], :6].numpy().astype(np.float64)
    pc = d["pc"][:, :3].numpy().astype(np.float64)
    pc_h = float((pc.max(0) - pc.min(0)).max())
    gt_lengths = np.linalg.norm(gt_bones[:, 3:] - gt_bones[:, :3], axis=1) / pc_h
    gt_top = float(gt_j[:, 1].max() - gt_j[:, 1].min()) / pc_h

    try:
        our, byname = cr.our_joints(f"{RIGGED}/{stem}.glb")
        mmin, mmax = cr.mesh_extents(f"{RIGGED}/{stem}.glb")
        s = pc_h / float(mmax[1] - mmin[1])
        our_pc = our * s + np.array([
            (pc[:, 0].max() + pc[:, 0].min()) / 2 - s * (mmax[0] + mmin[0]) / 2,
            pc[:, 1].min() - s * mmin[1],
            (pc[:, 2].max() + pc[:, 2].min()) / 2 - s * (mmax[2] + mmin[2]) / 2])
        # our bone lengths: parent-child pairs among skin joints
        J, BIN = cr.load_glb(f"{RIGGED}/{stem}.glb")
        jset = set(J["skins"][0]["joints"])
        lengths = []
        for i, nd in enumerate(J["nodes"]):
            for c in nd.get("children", []):
                if i in jset and c in jset:
                    pi = our[list(J["skins"][0]["joints"]).index(i)]
                    ci = our[list(J["skins"][0]["joints"]).index(c)]
                    lengths.append(float(np.linalg.norm(ci - pi)) * s / pc_h)
        out["our_joints"] = len(our)
        out["our_bones"] = len(lengths)
        out["len_w1"] = round(float(wasserstein_distance(
            np.sort(lengths), np.sort(gt_lengths))), 4)
        out["top_frac_ours"] = round(float(our_pc[:, 1].max() - our_pc[:, 1].min()) / pc_h, 3)
        out["top_frac_gt"] = round(gt_top, 3)
        out["ok"] = True
    except Exception as e:
        out["ok"] = False
        out["error"] = str(e)[:120]
    results.append(out)
    print(f"{stem:<16} ok={out['ok']} joints {out.get('our_joints')}/{m['joints']} "
          f"bones {out.get('our_bones')}/{m['bones']} "
          f"len_w1={out.get('len_w1')} top {out.get('top_frac_ours')}/{out.get('top_frac_gt')}")

with open(os.path.join(ROOT, "docs", "anymate-tranche-scores.json"), "w") as f:
    json.dump(results, f, indent=1)
ok = [r for r in results if r["ok"]]
print(f"\n{len(ok)}/{len(results)} rigs extracted | median len_w1 = "
      f"{np.median([r['len_w1'] for r in ok]):.4f} (fraction of model height)")
print("wrote docs/anymate-tranche-scores.json")
