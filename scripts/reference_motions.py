#!/usr/bin/env python3
"""reference_motions.py — normative joint-angle curves per archetype.

The motion contracts (motion_contracts.py) threshold an asset against a
hardcoded band. This module supplies the normative reference instead:

  * For each .glb in a library, compute per-clip joint-angle curves over frames.
  * Take the per-frame median across assets in the library (humanoid or
    archetype-filtered) as the REFERENCE curve.
  * Score a target asset against the reference: per-frame deviation stats
    (mean/max absolute deviation, # samples > 3 * MAD).

Data source is self-contained (the repo's own rigged GLBs, no external or
copyrighted normative datasets). The humanoid metric set:
  knee_L/R_flex, elbow_L/R_flex, head_pitch, hips_height, torso_pitch
The generic set (all archetypes):
  root_height, head_pitch (or neck pitch), torso_pitch

Usage:
    blender -b --python scripts/reference_motions.py -- --glb <file.glb> [--out curve.json]
    blender -b --python scripts/reference_motions.py -- --library <dir> [--archetype <kind>] [--limit N] [--glb <target.glb>] [--out report.json]
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy
from mathutils import Vector
import rig_archetype as RA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HUM_METRICS = ["knee_L_flex", "knee_R_flex", "elbow_L_flex", "elbow_R_flex",
              "head_pitch", "hips_height", "torso_pitch"]
GENERIC_METRICS = ["root_height", "head_pitch", "torso_pitch"]


def _pos(arm, name):
    pb = arm.pose.bones.get(name)
    if pb is None:
        return None
    return (arm.matrix_world @ pb.matrix.to_4x4()).to_translation()


def _angle_between(a, b, c):
    """Flex angle at bone b: angle between (a->b) and (b->c)."""
    if a is None or b is None or c is None:
        return None
    v1, v2 = b - a, c - b
    n1, n2 = v1.length, v2.length
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    c = v1.normalized().dot(v2.normalized())
    c = max(-1.0, min(1.0, c))
    return math.degrees(math.acos(c))


def _tilt_angle(arm, base_name, end_name, ref_vec=None):
    """Angle between (base->end) and the bind-time direction of the same vector.

    bind_vec is (end - base) in the bind pose. Deviation from 0 means the
    chain is tilted relative to where it starts — meaningful and axis-invariant.
    """
    base = _pos(arm, base_name)
    end = _pos(arm, end_name)
    if base is None or end is None or ref_vec is None:
        return None
    v = end - base
    if v.length < 1e-9:
        return None
    c = max(-1.0, min(1.0, v.normalized().dot(ref_vec.normalized())))
    return math.degrees(math.acos(c))


def _chain_of_role(arm, role):
    """First same-role chain as bones in topological order."""
    bones = list(arm.data.bones)
    parents = {b.name: (b.parent.name if b.parent else None) for b in bones}
    roles = {b.name: RA.bone_role(b.name) for b in bones}
    hits = [b for b in bones if roles[b.name] == role]
    if not hits:
        return []
    root = hits[0].name
    while True:
        p = parents.get(root)
        if p is None or roles.get(p) != role:
            break
        root = p
    members = {root}
    queue = [root]
    while queue:
        cur = queue.pop()
        for b in bones:
            if roles[b.name] == role and parents.get(b.name) == cur and b.name not in members:
                members.add(b.name)
                queue.append(b.name)
    return sorted(members, key=lambda n: _depth(n, parents))


def _depth(name, parents):
    d, p = 0, name
    while p is not None and p in parents:
        p = parents[p]
        if p is not None and parents.get(p) is not None:
            d += 1
    return d


def _generic_chain_bones(arm, role):
    return _chain_of_role(arm, role)


class Curves:
    def __init__(self, arm, is_humanoid):
        self.arm = arm
        self.is_humanoid = is_humanoid
        self.root_z = 0.0
        self._head_base = None
        self._head_name = None
        self._torso_base = None
        self._torso_end = None
        self._ref_head = None   # bind direction vector for head
        self._ref_torso = None  # bind direction vector for torso
        if is_humanoid:
            self.knee_bones = [("LeftUpLeg", "LeftLeg", "LeftFoot"),
                                ("RightUpLeg", "RightLeg", "RightFoot")]
            self.elbow_bones = [("LeftArm", "LeftForeArm", "LeftHand"),
                                 ("RightArm", "RightForeArm", "RightHand")]
            self.hips = "Hips"
            self.neck = "Neck" if _pos(arm, "Neck") else "Spine2"
            self.head_name = "Head" if _pos(arm, "Head") else None
            self.spine_name = "Spine2" if _pos(arm, "Spine2") else None
            self._head_base = self.neck
            self._head_name = self.head_name
            self._torso_base = self.hips
            self._torso_end = self.spine_name
        else:
            roots = _generic_chain_bones(arm, "root")
            self.root_name = roots[0] if roots else None
            chains = _generic_chain_bones(arm, "spine")
            self.spine_name = chains[0] if chains else None
            heads = _generic_chain_bones(arm, "head")
            self.head_name = heads[0] if heads else None
            necks = _generic_chain_bones(arm, "neck")
            self.neck_name = necks[0] if necks else None
            self._head_base = self.neck_name or self.root_name
            self._head_name = self.head_name
            self._torso_base = self.root_name
            self._torso_end = self.spine_name

    def set_bind_refs(self):
        """Record bind-pose direction vectors (called with an idle frame)."""
        if self._head_base and self._head_name:
            b = _pos(self.arm, self._head_base)
            h = _pos(self.arm, self._head_name)
            if b and h:
                self._ref_head = h - b
        if self._torso_base and self._torso_end:
            b = _pos(self.arm, self._torso_base)
            t = _pos(self.arm, self._torso_end)
            if b and t:
                self._ref_torso = t - b

    def frame_curves(self):
        arm = self.arm
        out = {}
        if self.is_humanoid:
            knee_vals = [_angle_between(_pos(arm, t), _pos(arm, s), _pos(arm, f))
                         for (t, s, f) in self.knee_bones]
            out["knee_L_flex"] = knee_vals[0] if len(knee_vals) > 0 else None
            out["knee_R_flex"] = knee_vals[1] if len(knee_vals) > 1 else None
            elb_vals = [_angle_between(_pos(arm, u), _pos(arm, fo), _pos(arm, h))
                         for (u, fo, h) in self.elbow_bones]
            out["elbow_L_flex"] = elb_vals[0] if len(elb_vals) > 0 else None
            out["elbow_R_flex"] = elb_vals[1] if len(elb_vals) > 1 else None
            hips = _pos(arm, "Hips")
            out["hips_height"] = hips.z if hips else None
            out["head_pitch"] = _tilt_angle(arm, self._head_base, self._head_name, self._ref_head) if (self._head_base and self._head_name) else None
            out["torso_pitch"] = _tilt_angle(arm, self._torso_base, self._torso_end, self._ref_torso) if (self._torso_base and self._torso_end) else None
        else:
            root_name = self.root_name
            root = _pos(arm, root_name) if root_name else None
            if root is None and self.spine_name:
                root = _pos(arm, self.spine_name)
            out["root_height"] = root.z if root else None
            out["head_pitch"] = _tilt_angle(arm, self._head_base, self._head_name, self._ref_head) if (self._head_base and self._head_name) else None
            out["torso_pitch"] = _tilt_angle(arm, self._torso_base, self._torso_end, self._ref_torso) if (self._torso_base and self._torso_end) else None
        return out


def curves_for(glb_path):
    """Load a rigged GLB and return {archetype, clips: {name: {frames, curves}}}."""
    path = os.path.expanduser(glb_path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    arm = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise RuntimeError(f"{path}: no armature found")
    classification = RA.classify(arm)
    is_humanoid = classification["archetype"] == "humanoid"
    metrics = HUM_METRICS if is_humanoid else GENERIC_METRICS
    vc = Curves(arm, is_humanoid)
    clips = {}
    for act in list(bpy.data.actions):
        prev = arm.animation_data.action if arm.animation_data else None
        arm.animation_data.action = act
        s, e = act.frame_range
        frames = list(range(int(s), int(e) + 1))
        # record bind-time neutral references at the START frame
        bpy.context.scene.frame_set(int(s))
        bpy.context.view_layer.update()
        vc.set_bind_refs()
        curves = {m: [] for m in metrics}
        for f in frames:
            bpy.context.scene.frame_set(f)
            bpy.context.view_layer.update()
            fc = vc.frame_curves()
            for m in metrics:
                curves[m].append(fc.get(m))
        clips[act.name] = {"frames": frames, "curves": curves}
        arm.animation_data.action = prev
    return {"archetype": classification["archetype"],
            "archetype_reason": classification.get("reason"),
            "is_humanoid": is_humanoid,
            "clips": clips}


def dtw_distance(a, b):
    """DTW distance between two curves, normalized by path length.

    Returns (distance_per_point, frames_aligned) where the distance is the
    average per-point cost along the optimal alignment path (lower = closer).
    """
    n, m = len(a), len(b)
    if n < 1 or m < 1:
        return None, 0
    d = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    d[0][0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            c = abs(ai - b[j - 1])
            d[i][j] = c + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    total = d[n][m]
    return (total / (n + m), n + m) if total != float("inf") else (None, 0)


def _median(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    vals = sorted(vals)
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2


def _mad(vals):
    med = _median(vals)
    if med is None:
        return None
    dev = [abs(v - med) for v in vals if v is not None]
    return _median(dev) if dev else None


def library_reference(paths, archetype=None, limit=None):
    paths = paths[:limit] if limit else paths
    archs = {}
    per_clip = {}
    n_ok = 0
    for p in paths:
        try:
            out = curves_for(p)
        except Exception as e:
            print("  skip %s: %s" % (os.path.basename(p), e), file=sys.stderr)
            continue
        if archetype and out["archetype"] != archetype:
            continue
        n_ok += 1
        archs[os.path.basename(p)] = out["archetype"]
        for clip_name, data in out["clips"].items():
            per_clip.setdefault(clip_name, []).append(data)
    refs = {}
    for clip_name, datasets in per_clip.items():
        if len(datasets) < 2:
            continue
        min_len = min(len(d["frames"]) for d in datasets)
        if min_len < 2:
            continue
        metrics = list(datasets[0]["curves"].keys())
        ref = {"frames": datasets[0]["frames"][:min_len], "curves": {}}
        for m in metrics:
            cols = []
            for d in datasets:
                if len(d["frames"]) >= min_len:
                    cols.append(d["curves"][m][:min_len])
            med = []
            mad = []
            for i in range(min_len):
                col = [v[i] for v in cols if v is not None and i < len(v) and v[i] is not None]
                # median over assets
                med.append(_median(col))
                mad.append(_mad(col))
            ref["curves"][m] = {"median": med, "mad": mad}
        refs[clip_name] = ref
    return refs, archs, n_ok


def _score_asset(asset_clips, ref):
    out = {}
    for clip_name, data in asset_clips.items():
        ref_clip = ref.get(clip_name)
        if not ref_clip:
            continue
        min_len = min(len(data["frames"]), len(ref_clip["frames"]))
        if min_len < 2:
            continue
        per_metric = {}
        for m, series in data["curves"].items():
            ref_metric = ref_clip["curves"].get(m)
            if not ref_metric:
                continue
            series = series[:min_len]
            med = ref_metric["median"][:min_len]
            mad = ref_metric["mad"][:min_len]
            pairs = [(s, m2) for s, m2 in zip(series, med) if s is not None and m2 is not None]
            if not pairs:
                continue
            deviations = [abs(s - m2) for s, m2 in pairs]
            n = len(deviations)
            over_3mad = sum(1 for (s, m2), i in zip(pairs, range(len(pairs))) if abs(s - m2) > 3 * (mad[i] or 0))
            sv = [p[0] for p in pairs]
            rv = [p[1] for p in pairs]
            dtw_val, _ = dtw_distance(sv, rv)
            per_metric[m] = {
                "samples": n,
                "mean_abs_dev": sum(deviations) / n,
                "max_abs_dev": max(deviations),
                "samples_over_3mad": over_3mad,
                "dtw_norm": round(dtw_val, 4) if dtw_val is not None else None,
            }
        out[clip_name] = {"metrics": per_metric}
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

    def arg(name, default=None):
        if name in argv:
            i = argv.index(name)
            return argv[i + 1] if i + 1 < len(argv) else True
        return default

    glb_arg = arg("--glb")
    library_dir = arg("--library")
    limit = arg("--limit")
    limit = int(limit) if limit else None
    archetype = arg("--archetype")
    out_path = arg("--out", None)

    if glb_arg and not library_dir:
        out = curves_for(glb_arg)
        summary = {}
        for clip_name, data in out["clips"].items():
            metrics = {}
            for m, s in data["curves"].items():
                vals = [v for v in s if v is not None]
                metrics[m] = {"frames": len(data["frames"]), "median": _median(vals),
                             "min": min(vals) if vals else None,
                             "max": max(vals) if vals else None}
            summary[clip_name] = metrics
        print(json.dumps(summary, indent=1))
        if out_path:
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)
        return

    if not library_dir:
        print(__doc__)
        sys.exit(2)

    glb_paths = [os.path.join(library_dir, f) for f in sorted(os.listdir(library_dir))
                 if f.endswith(".glb")
                 and not f.endswith("-cleaned.glb")
                 and "-repaired" not in f]
    if glb_arg:
        target_name = os.path.basename(glb_arg)
        glb_paths = [p for p in glb_paths if os.path.basename(p) != target_name]
    if not glb_paths:
        print("no .glb files in", library_dir)
        sys.exit(1)

    print("library: %d assets (archetype=%s, limit=%s)" % (len(glb_paths), archetype, limit))
    refs, archs, n_ok = library_reference(glb_paths, archetype=archetype, limit=limit)
    print("reference clips: %d (computed from %d assets)" % (len(refs), n_ok))
    for clip_name, ref in refs.items():
        print("  %s: frames=%d, metrics=%d" % (clip_name, len(ref["frames"]), len(ref["curves"])))

    if glb_arg:
        asset = curves_for(glb_arg)
        scored = _score_asset(asset["clips"], refs)
        print()
        for clip_name, data in scored.items():
            print("=== %s vs reference" % clip_name)
            for metric, st in data["metrics"].items():
                if st is None:
                    continue
                print("  %-16s samples=%d  mean_abs_dev=%.3f  max_abs_dev=%.3f  >3 MAD=%d  dtw=%.3f" % (
                    metric, st["samples"], st["mean_abs_dev"], st["max_abs_dev"], st["samples_over_3mad"],
                    st.get("dtw_norm") if st.get("dtw_norm") is not None else float("nan")))
        report = {"target": glb_arg, "archetype": asset["archetype"],
                  "reference_clips": len(refs), "scores": scored}
        if out_path:
            with open(out_path, "w") as f:
                json.dump(report, f, indent=1)
    else:
        report = {"library": library_dir, "reference_clips": len(refs), "refs": refs}
        if out_path:
            with open(out_path, "w") as f:
                json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
