#!/usr/bin/env python3
"""Motion contracts: measurable, model-independent rules for baked clips.

A contract says what a motion archetype should look like mechanically (foot
contact, arm/leg coupling, elbow flexion, symmetry ...), independent of which
source FBX or target rig produced it. Rules are evaluated on the baked joint
positions and produce a JSON report plus a short text summary, so problems are
found as classes instead of being spotted one model at a time.

Rig archetype: before any rules are checked, the rig is classified
(humanoid biped / quadruped / avian / aquatic / machine / abstract) by
scripts/rig_archetype.py. Humanoid rigs keep the historical per-motion-kind
rules (walk/run/idle/ready/stroke); every other archetype gets its own rule
set (quadruped contact + gait + tail inertia, avian wing symmetry, machine
joint limits + wheel spin, aquatic/abstract continuity + teleport). Rules that
cannot be measured on a rig (e.g. finger curl when the rig has no finger
bones) are reported as `skip`, not a failure.

Usage (standalone):
    blender -b --python scripts/motion_contracts.py -- --glb <file.glb> [--out <report.json>]

Called from bake_clips.py after all actions are built; writes <out>.contracts.json.
"""
import json
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig_archetype as RA

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

_HAND_KEYS = ("Index", "Middle", "Ring", "Pinky", "Thumb")


def _hand_mesh_state():
    """Locate the skinned mesh, resolve hand vertex groups, precompute hand edges."""
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        return None
    ob = max(meshes, key=lambda o: len(o.data.vertices))
    names = [g.name for g in ob.vertex_groups]
    hand_idx = []
    for i, n in enumerate(names):
        nl = n.lower()
        if n in ("LeftHand", "RightHand"):
            hand_idx.append(i)
            continue
        if (n.startswith("Left") or n.startswith("Right")) and \
                any(k.lower() in nl for k in _HAND_KEYS):
            hand_idx.append(i)
    if not hand_idx:
        return None
    import numpy as np
    nverts = len(ob.data.vertices)
    mask = np.zeros(nverts, dtype=bool)
    for v in ob.data.vertices:
        for g in v.groups:
            if g.group in hand_idx and g.weight > 0.05:
                mask[v.index] = True
                break
    eidx = np.array([e.vertices[:] for e in ob.data.edges])
    hand_edges = eidx[mask[eidx[:, 0]] & mask[eidx[:, 1]]]
    if len(hand_edges) == 0:
        return None
    rls = np.zeros(len(hand_edges))
    # rest length baseline is captured later (needs an unevaluated frame)
    return {"ob": ob, "edges": hand_edges, "rest_len": None}


def _hand_eco(ob):
    import numpy as np
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    arr = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", arr)
    ev.to_mesh_clear()
    return arr.reshape(-1, 3)


def _hand_stretch(ob, edges, rest_len):
    import numpy as np
    co = _hand_eco(ob)
    dl = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
    keep = rest_len > 1e-3  # sub-1mm edges are weld dust; ratio is noise
    st = np.where(keep, dl / np.maximum(rest_len, 1e-3), 1.0)
    st = st[keep] if keep.any() else st
    return {"p99": float(np.percentile(st, 99)),
            "max": float(st.max()),
            "tear15_frac": float((st > 1.5).mean()),
            "tear12_frac": float((st > 1.2).mean())}


def arg(name, default=None):
    if name in argv:
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) else True
    return default


HAND_GATE = arg("--hand-gate", False)


def _corr(a, b):
    n = min(len(a), len(b))
    if n < 3:
        return 0.0
    a, b = a[:n], b[:n]
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va < 1e-10 or vb < 1e-10:
        return 0.0
    return sum((a[i] - ma) * (b[i] - mb) for i in range(n)) / math.sqrt(va * vb)


def _stats(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"min": None, "max": None, "mean": None}
    return {"min": round(min(vals), 3), "max": round(max(vals), 3),
            "mean": round(sum(vals) / len(vals), 3)}


# ── measurement (humanoid, historical) ─────────────────────────────────────
def rig_forward(arm):
    """Forward direction of THIS rig, measured from its rest toe bones.

    The historical rules used world +Y. Generated canonical rigs face -Y, so
    a 180 deg front/back correction makes those rules report phantom knee
    hyperextension and flipped arm/leg coupling. Measuring the toe direction
    keeps the rules rig-relative (avatar rigs that face +Y are unchanged).
    """
    bones = arm.data.bones
    for side in ("Left", "Right"):
        foot, toe = bones.get(side + "Foot"), bones.get(side + "ToeBase")
        if foot is None or toe is None:
            continue
        d = toe.head_local - foot.head_local
        d.z = 0.0
        if d.length > 1e-5:
            return d.normalized()
    return Vector((0.0, 1.0, 0.0))


def measure(arm, act, samples=14):
    """Sample a baked action and return raw metrics keyed by name."""
    fwd = rig_forward(arm)
    prev = arm.animation_data.action if arm.animation_data else None
    hand = None
    if HAND_GATE:
        hand = _hand_mesh_state()
        if hand is not None:
            arm.animation_data.action = None
            bpy.context.scene.frame_set(int(act.frame_range[0]))
            co = _hand_eco(hand["ob"])
            import numpy as np
            hand["rest_len"] = np.linalg.norm(
                co[hand["edges"][:, 0]] - co[hand["edges"][:, 1]], axis=1)
            arm.animation_data.action = prev
    arm.animation_data.action = act
    s, e = act.frame_range
    frames = [int(s) + i * (int(e) - int(s)) // max(1, samples - 1)
              for i in range(samples)]
    flat_frames = []
    raw = {k: [] for k in (
        "toe_drop_L", "toe_drop_R", "elbow_L", "elbow_R",
        "armL", "armR", "legL", "legR", "curl", "hand_x_L", "hand_x_R",
        "shoulder_x_L", "shoulder_x_R", "knee_L", "knee_R",
        "hand_p99", "hand_max", "hand_tear15_frac", "hand_tear12_frac",
        "curl_max_L_Thumb", "curl_max_L_Index", "curl_max_L_Middle",
        "curl_max_L_Ring", "curl_max_L_Pinky", "curl_max_R_Thumb",
        "curl_max_R_Index", "curl_max_R_Middle", "curl_max_R_Ring",
        "curl_max_R_Pinky")}
    frame_of = {k: [] for k in raw}

    for f in frames:
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()

        def pos(name):
            pb = arm.pose.bones.get(name)
            if pb is None:
                return None
            return (arm.matrix_world @ pb.matrix.to_4x4()).to_translation()

        hip = pos("Hips")
        shL, shR = pos("LeftShoulder"), pos("RightShoulder")
        if hip is None:
            continue
        any_flat = False
        for side, tag in (("Left", "L"), ("Right", "R")):
            ank, toe = pos(side + "Foot"), pos(side + "ToeBase")
            # toe drop: positive means the toe sits below the ankle, as a
            # flat foot does. Zero or negative means balancing on the heel.
            if ank and toe and ank.z > 1e-4:
                drop = (ank.z - toe.z) / ank.z
                raw["toe_drop_" + tag].append(drop)
                frame_of["toe_drop_" + tag].append(f)
                any_flat = any_flat or drop > 0.25
            sh, el, wr = pos(side + "Shoulder"), pos(side + "ForeArm"), pos(side + "Hand")
            if sh and el and wr:
                v1, v2 = el - sh, wr - el
                if v1.length > 1e-6 and v2.length > 1e-6:
                    angle = math.degrees(math.acos(max(-1.0, min(1.0,
                        v1.normalized().dot(v2.normalized())))))
                    raw["elbow_" + tag].append(angle)
                    frame_of["elbow_" + tag].append(f)
                raw["arm" + tag].append((wr - sh).dot(fwd))
                frame_of["arm" + tag].append(f)
                raw["hand_x_" + tag].append(abs(wr.x))
                raw["shoulder_x_" + tag].append(abs(sh.x))
            ft = pos(side + "Foot")
            hup, knee = pos(side + "UpLeg"), pos(side + "Leg")
            if ft:
                raw["leg" + tag].append((ft - hip).dot(fwd))
                frame_of["leg" + tag].append(f)
            if hup and knee and ft:
                raw["knee_" + tag].append((knee - (hup + ft) * 0.5).dot(fwd))
                frame_of["knee_" + tag].append(f)
        if hand is not None and hand["rest_len"] is not None:
            st = _hand_stretch(hand["ob"], hand["edges"], hand["rest_len"])
            raw["hand_p99"].append(st["p99"])
            raw["hand_max"].append(st["max"])
            raw["hand_tear15_frac"].append(st["tear15_frac"])
            raw["hand_tear12_frac"].append(st["tear12_frac"])
            frame_of["hand_p99"].append(f)
            frame_of["hand_max"].append(f)
            frame_of["hand_tear15_frac"].append(f)
            frame_of["hand_tear12_frac"].append(f)
        # finger curl: angle between the middle-finger segments; 0 = straight
        seg = []
        for i in (1, 2):
            a, b = pos("J_Bip_L_Middle%d" % i), pos("J_Bip_L_Middle%d" % (i + 1))
            if a and b:
                seg.append(b - a)
        if len(seg) == 2 and all(v.length > 1e-6 for v in seg):
            ang = math.degrees(math.acos(max(-1.0, min(1.0,
                seg[0].normalized().dot(seg[1].normalized())))))
            raw["curl"].append(180.0 - ang)
            frame_of["curl"].append(f)
        # per-digit curl (thumb/index/middle/ring/pinky): chain flexion,
        # summed across the digit. Informational — no rule reads it
        # (knee_delta lesson: uncalibrated thresholds do not ship). Feeds
        # the per-digit curl-clamp plan: once a golden asset exists, clamp
        # baked finger fcurves to the measured per-digit max in bake_clips.
        for side in ("Left", "Right"):
            tag = "L" if side == "Left" else "R"
            for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                chain = []
                for i in range(1, 5):
                    nm = f"{side}Hand{digit}{i}"
                    if arm.data.bones.get(nm) is None and arm.data.bones.get(f"{side}{digit}{i}") is not None:
                        nm = f"{side}{digit}{i}"
                    a = pos(nm)
                    if a is not None:
                        chain.append(a)
                if len(chain) >= 3:
                    ang2 = 0.0
                    ok = True
                    for k in range(len(chain) - 2):
                        d0, d1 = chain[k + 1] - chain[k], chain[k + 2] - chain[k + 1]
                        if d0.length <= 1e-6 or d1.length <= 1e-6:
                            ok = False
                            break
                        ang2 += math.degrees(math.acos(max(-1.0, min(1.0,
                            d0.normalized().dot(d1.normalized())))))
                    if ok:
                        raw[f"curl_max_{tag}_{digit}"].append(ang2)
                        frame_of[f"curl_max_{tag}_{digit}"].append(f)
        flat_frames.append(any_flat)
    arm.animation_data.action = prev

    out = {k: _stats(v) for k, v in raw.items()}
    out["contra_corr"] = round(_corr(raw["armL"], raw["legR"]), 3)
    out["ipsi_corr"] = round(_corr(raw["armL"], raw["legL"]), 3)
    toe_mins = [v["min"] for k, v in out.items()
                if k.startswith("toe_drop") and v["min"] is not None]
    out["toe_drop"] = round(min(toe_mins), 3) if toe_mins else None
    out["flat_foot_ratio"] = round(sum(flat_frames) / len(flat_frames), 3) if flat_frames else 0.0
    # 2.5 cm tolerance: the original broken bake hyperextended by 14 cm.
    # Knee rest placement differs per rig (avatar +0.012 m, some man3 rigs
    # -0.011 m). Judge deviation from the rig's own rest instead of an
    # absolute forward offset, so the rule tests hyperextension, not anatomy.
    for side, tag in (("Left", "L"), ("Right", "R")):
        H = arm.data.bones[side + "UpLeg"].head_local
        K = arm.data.bones[side + "Leg"].head_local
        F = arm.data.bones[side + "Foot"].head_local
        rest_off = (K - (H + F) * 0.5).dot(fwd)
        v = out.get("knee_" + tag, {}).get("min")
        out["knee_" + tag + "_delta"] = round(v - rest_off, 3) if v is not None else None
    out["_frames"] = {k: list(zip(frame_of[k], raw[k])) for k in raw}
    return out


# ── archetype-aware generic measurement ────────────────────────────────────
def load_roles(arm):
    """Split the armature into spine/head/arm/wing/tail/wheel/leg chains."""
    bones = list(arm.data.bones)
    parents = {b.name: (b.parent.name if b.parent else None) for b in bones}
    roles = {b.name: RA.bone_role(b.name) for b in bones}

    def chain_of(name, role):
        root = name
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
        def depth(n):
            d, p = 0, n
            while p is not None and p in parents:
                p = parents[p]
                if p is not None and roles.get(p) == role:
                    d += 1
            return d
        members_sorted = sorted(members, key=depth)
        # tip = member with no same-role children
        members_set = set(members_sorted)
        children = {parents[b] for b in members_sorted if parents.get(b) in members_set}
        tips = [b for b in members_sorted if b not in children]
        return {"bones": members_sorted, "root": root, "tip": tips[0] if tips else members_sorted[-1]}

    spine_bones = [n for n, r in roles.items() if r == "spine"]
    head_bones = [n for n, r in roles.items() if r == "head"]
    spine_chain = chain_of(spine_bones[0], "spine")["bones"] if spine_bones else []

    wing_chains, tail_chains, wheel_chains, leg_chains, arm_chains = [], [], [], [], []
    seen = set()

    def add(name, role):
        chain = chain_of(name, role)
        if chain["root"] not in seen:
            seen.add(chain["root"])
            out = {"bones": chain["bones"], "root": chain["root"], "tip": chain["tip"]}
            if role == "wing":
                wing_chains.append(out)
            elif role == "tail":
                tail_chains.append(out)
            elif role == "wheel":
                wheel_chains.append(out)
            elif role == "leg":
                leg_chains.append(out)
            elif role == "arm":
                arm_chains.append(out)

    for n, r in roles.items():
        if r in ("wing", "tail", "wheel", "leg", "arm"):
            add(n, r)

    return {
        "bones": bones,
        "roles": roles,
        "parents": parents,
        "spine_chain": spine_chain,
        "head_bones": head_bones,
        "wing_chains": wing_chains,
        "tail_chains": tail_chains,
        "wheel_chains": wheel_chains,
        "leg_chains": leg_chains,
        "arm_chains": arm_chains,
    }


def measure_generic(arm, act, archetype, roles, samples=14):
    """Sample a baked action and return (metrics, frame_data).

    frame_data maps a metric name to [(frame, value), ...] for worst-frame
    annotation. The metrics dict is the only thing serialized into the report.
    """
    prev = arm.animation_data.action if arm.animation_data else None
    hand = None
    if HAND_GATE:
        hand = _hand_mesh_state()
        if hand is not None:
            arm.animation_data.action = None
            bpy.context.scene.frame_set(int(act.frame_range[0]))
            co = _hand_eco(hand["ob"])
            import numpy as np
            hand["rest_len"] = np.linalg.norm(
                co[hand["edges"][:, 0]] - co[hand["edges"][:, 1]], axis=1)
            arm.animation_data.action = prev
    arm.animation_data.action = act
    s, e = act.frame_range
    frames = [int(s) + i * (int(e) - int(s)) // max(1, samples - 1)
              for i in range(samples)]
    fps = float(getattr(bpy.context.scene.render, "fps", 24) or 24)

    rest = {b.name: arm.matrix_world @ b.matrix_local.to_4x4() for b in arm.data.bones}
    spine_chain = roles["spine_chain"]
    spine_axis = None
    rest_spine_perp = {}
    if len(spine_chain) >= 2:
        a = rest[spine_chain[0]].to_translation()
        b = rest[spine_chain[-1]].to_translation()
        v = b - a
        if v.length > 1e-6:
            spine_axis = v.normalized()
            for nm in spine_chain:
                p = rest[nm].to_translation()
                perp = (p - a) - ((p - a).dot(spine_axis)) * spine_axis
                rest_spine_perp[nm] = perp.length

    root_name = next((b.name for b in arm.data.bones if b.parent is None), None)
    root_rest = rest.get(root_name) if root_name else None

    frames_data = {}

    def push(key, f, v):
        if v is not None:
            frames_data.setdefault(key, []).append((f, v))

    # per-frame snapshots
    per_frame = []
    for f in frames:
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        pos = {}
        rot = {}
        for name, pb in arm.pose.bones.items():
            m = arm.matrix_world @ pb.matrix.to_4x4()
            pos[name] = m.to_translation()
            rot[name] = m.to_quaternion()
        per_frame.append({"frame": f, "pos": pos, "rot": rot})
    arm.animation_data.action = prev

    if len(frames) >= 2:
        dt_seconds = (frames[-1] - frames[0]) / max(1, (len(frames) - 1)) / fps
    else:
        dt_seconds = 1.0 / fps

    # spine collapse: max perpendicular deviation over the clip
    if spine_chain and spine_axis is not None:
        a = rest[spine_chain[0]].to_translation()
        for pf in per_frame:
            worst = 0.0
            for nm in spine_chain:
                p = pf["pos"].get(nm)
                if p is None:
                    continue
                perp = (p - a) - ((p - a).dot(spine_axis)) * spine_axis
                rest_dev = rest_spine_perp.get(nm, 0.0)
                worst = max(worst, perp.length - rest_dev)
            push("spine_collapse", pf["frame"], worst)

    # foot contact (contact plane: foot at/below rest plane + tolerance)
    contact_series = {}
    for c in roles["leg_chains"]:
        tip = c["tip"]
        rest_z = rest[tip].to_translation().z if (tip and tip in rest) else None
        vals = []
        for pf in per_frame:
            p = pf["pos"].get(tip)
            if tip is None or p is None or rest_z is None:
                vals.append(None)
                continue
            # contact: foot at or below the rest plane (+3 cm tolerance)
            vals.append(1.0 if (p.z - rest_z) <= 0.03 else 0.0)
        contact_series[c["root"]] = vals
    min_ratio = None
    for root, vals in contact_series.items():
        valid = [v for v in vals if v is not None]
        if valid:
            ratio = sum(valid) / len(valid)
            min_ratio = ratio if min_ratio is None else min(min_ratio, ratio)
    if min_ratio is not None and per_frame:
        push("foot_contact_ratio", per_frame[0]["frame"], min_ratio)

    # tail inertia: max per-sample-step tip step / tail length
    for c in roles["tail_chains"]:
        tip = c["tip"]
        rest_len = (rest[tip].to_translation() - rest[c["root"]].to_translation()).length \
            if (tip and tip in rest and c["root"] in rest) else 0.0
        if tip is None or rest_len <= 1e-6:
            continue
        ps = [pf["pos"].get(tip) for pf in per_frame]
        worst_step, worst_f = 0.0, per_frame[0]["frame"]
        for i in range(1, len(per_frame)):
            if ps[i - 1] is None or ps[i] is None:
                continue
            step = (ps[i] - ps[i - 1]).length / rest_len
            if step > worst_step:
                worst_step = step
                worst_f = per_frame[i]["frame"]
        push("tail_inertia", worst_f, worst_step)

    # wing symmetry + body pitch vs flap lift
    wing_lift_per_frame = []   # [wing_idx][frame_idx]
    amps = []
    for c in roles["wing_chains"]:
        tip = c["tip"]
        rest_z = rest[tip].to_translation().z if (tip and tip in rest) else None
        lifts = []
        for pf in per_frame:
            p = pf["pos"].get(tip)
            if tip is None or p is None or rest_z is None:
                lifts.append(None)
                continue
            lifts.append(p.z - rest_z)
        valid = [v for v in lifts if v is not None]
        if valid:
            amps.append(max(valid) - min(valid))
        wing_lift_per_frame.append(lifts)
    if len(amps) >= 2:
        a, b = amps[0], amps[1]
        sym = abs(a - b) / max(a, b) if max(a, b) > 1e-6 else 0.0
        if per_frame:
            push("wing_symmetry", per_frame[0]["frame"], sym)
    # body pitch coupled to flap phase (correlation of spine pitch vs mean lift)
    pitch_series, lift_series = [], []
    if spine_chain and len(per_frame) >= 2 and spine_axis is not None:
        for i, pf in enumerate(per_frame):
            p_first = pf["pos"].get(spine_chain[0])
            p_last = pf["pos"].get(spine_chain[-1])
            if p_first is None or p_last is None:
                continue
            v2 = p_last - p_first
            if v2.length < 1e-6:
                continue
            cur = v2.normalized()
            pitch = math.degrees(math.acos(max(-1.0, min(1.0, cur.dot(spine_axis)))))
            lifts = [v for lift in wing_lift_per_frame
                     if i < len(lift) and (v := lift[i]) is not None]
            lift_avg = sum(lifts) / len(lifts) if lifts else 0.0
            pitch_series.append(pitch)
            lift_series.append(lift_avg)
    if len(pitch_series) >= 3:
        corr = abs(_corr(pitch_series, lift_series))
        push("body_pitch_flap_phase", per_frame[len(per_frame) // 2]["frame"], corr)

    # joint continuity + joint deviation + frame teleport
    max_gap = 0.0
    max_gap_f = 0
    max_dev = 0.0
    max_dev_f = 0
    max_speed = 0.0
    max_speed_f = 0
    for i, pf in enumerate(per_frame):
        f = pf["frame"]
        for b in arm.data.bones:
            name = b.name
            if b.parent is None:
                continue
            # joint continuity: parent tail end (in pose) vs child head
            p_head = pf["pos"].get(b.parent.name)
            p_q = pf["rot"].get(b.parent.name)
            pb = pf["pos"].get(name)
            if p_head is not None and p_q is not None and pb is not None:
                rest_tail_off = b.parent.tail_local - b.parent.head_local
                cur_tail = p_head + p_q @ rest_tail_off
                gap = (cur_tail - pb).length
                if gap > max_gap:
                    max_gap = gap
                    max_gap_f = f
            # joint deviation vs rest
            if name in pf["rot"] and name in rest:
                q_rest = rest[name].to_quaternion()
                q_cur = pf["rot"][name]
                delta = q_rest.inverted() @ q_cur
                angle = math.degrees(2 * math.acos(min(1.0, abs(delta.w))))
                if angle > max_dev:
                    max_dev = angle
                    max_dev_f = f
        # speed
        if i > 0 and dt_seconds:
            prev = per_frame[i - 1]
            for name, p in pf["pos"].items():
                pp = prev["pos"].get(name)
                if pp is None or p is None:
                    continue
                sp = (p - pp).length / dt_seconds
                if sp > max_speed:
                    max_speed = sp
                    max_speed_f = f
    push("joint_continuity", max_gap_f, max_gap)
    push("joint_deviation", max_dev_f, max_dev)
    push("frame_teleport", max_speed_f, max_speed)

    # wheel spin direction vs root travel direction (heuristic)
    travel = 0.0
    spin_total = 0.0
    if root_name and root_name in per_frame[0]["pos"]:
        facing_rest = rest[root_name].to_quaternion() @ Vector((0, 1, 0))
        facing_rest.z = 0
        if facing_rest.length > 1e-6:
            facing = facing_rest.normalized()
            dt_total = max(1e-6, frames[-1] - frames[0]) / fps
            vel = (per_frame[-1]["pos"][root_name] - per_frame[0]["pos"][root_name]) / dt_total
            travel = vel.dot(facing)
        if abs(travel) > 1e-3:
            spin_total = 0.0
            for c in roles["wheel_chains"]:
                root = c["root"]
                if root not in rest:
                    continue
                lateral = rest[root].to_quaternion() @ Vector((1, 0, 0))
                lateral.z = 0
                if lateral.length < 1e-6:
                    lateral = rest[root].to_quaternion() @ Vector((0, 0, 1))
                lateral = lateral.normalized()
                rest_q = rest[root].to_quaternion()
                tot = 0.0
                for pf in per_frame:
                    q = pf["rot"].get(root)
                    if q is None:
                        continue
                    delta = rest_q.inverted() @ q
                    angle = 2 * math.acos(min(1.0, abs(delta.w)))
                    axis = delta.to_axis()
                    tot += angle * (1.0 if axis.dot(lateral) >= 0 else -1.0)
                spin_total += tot
            wheel_sign = 1.0 if (travel * spin_total) > 0.0 else -1.0
            push("wheel_sign", per_frame[0]["frame"], wheel_sign)

    # gait sequence (quadruped): diagonal vs lateral footfall correlation
    if len(roles["leg_chains"]) >= 3:
        roots = [c["root"] for c in roles["leg_chains"]]
        n_roots = len(roots)
        if n_roots >= 3:
            series = {r: contact_series[r] for r in roots}
            n = min(len(series[r]) for r in roots)
            if n >= 3:
                diag = 0.0
                diag_n = 0
                # diagonal pairs
                if n_roots >= 4:
                    diag += _corr(series[roots[0]][:n], series[roots[-1]][:n])
                    diag += _corr(series[roots[-2]][:n], series[roots[1]][:n])
                    diag_n = 2
                elif n_roots == 3:
                    diag += _corr(series[roots[0]][:n], series[roots[-1]][:n])
                    diag_n = 1
                lat = 0.0
                lat_n = 0
                if n_roots >= 3:
                    lat += _corr(series[roots[0]][:n], series[roots[2]][:n])
                    lat_n = 1
                if n_roots >= 4:
                    lat += _corr(series[roots[1]][:n], series[roots[3]][:n])
                    lat_n = 2
                diag_corr = diag / diag_n if diag_n else 0.0
                lat_corr = lat / lat_n if lat_n else 0.0
                gait = max(diag_corr, lat_corr)
                push("gait_sequence", per_frame[0]["frame"] if per_frame else 0, gait)

    # serialize metrics
    out = {}
    for key, pts in frames_data.items():
        vals = [v for _, v in pts if v is not None]
        out[key] = _stats(vals)

    return out, frames_data


# ── rules and evaluation ───────────────────────────────────────────────────
def archetype(name):
    n = name.lower()
    if n.startswith("walk"):
        return "walk"
    if n.startswith("run"):
        return "run"
    if n.startswith("idle"):
        return "idle"
    if n.startswith("ready"):
        return "ready"
    return "stroke"


def check_humanoid(metrics, rule):
    (key, op, value, severity) = rule
    m = metrics.get(key)
    if m is None or (isinstance(m, dict) and m.get("min") is None
                     and op in ("min", "range", "corr_min")):
        return "skip", "%s: metric unavailable" % key
    if not isinstance(m, dict):
        if op in ("min", "range"):
            ok = m >= value
            detail = "%s %s (need >= %s)" % (key, m, value)
        elif op == "max":
            ok = m <= value
            detail = "%s %s (need <= %s)" % (key, m, value)
        elif op == "corr_min":
            ok = m >= value
            detail = "%s %s (need >= %s)" % (key, m, value)
        elif op == "corr_max":
            ok = m <= value
            detail = "%s %s (need <= %s)" % (key, m, value)
        else:
            return "skip", "unknown op %s" % op
        return ("pass" if ok else severity), detail
    if op == "min":
        ok = m["min"] is not None and m["min"] >= value
        detail = "%s min %s (need >= %s)" % (key, m["min"], value)
    elif op == "max":
        ok = m["max"] is not None and m["max"] <= value
        detail = "%s max %s (need <= %s)" % (key, m["max"], value)
    elif op == "range":
        lo, hi = value
        ok = m["min"] is not None and m["min"] >= lo and m["max"] <= hi
        detail = "%s range %s..%s (need %s..%s)" % (
            key, m["min"], m["max"], lo, hi)
    elif op == "corr_min":
        ok = m >= value
        detail = "%s %s (need >= %s)" % (key, m, value)
    elif op == "corr_max":
        ok = m <= value
        detail = "%s %s (need <= %s)" % (key, m, value)
    else:
        return "skip", "unknown op %s" % op
    return ("pass" if ok else severity), detail


def check_generic(metrics, rule):
    key, op, value, severity = rule["rule"], rule["op"], rule["value"], rule["severity"]
    m = metrics.get(key)
    if m is None:
        return "skip", "%s: no measurement" % key
    if isinstance(m, dict):
        if m.get("min") is None and m.get("max") is None:
            return "skip", "%s: no measurement" % key
        if op == "range":
            lo, hi = value
            ok = (m.get("min") is not None and m["min"] >= lo
                  and m.get("max") is not None and m["max"] <= hi)
            detail = "%s range %s..%s (need %s..%s)" % (key, m.get("min"), m.get("max"), lo, hi)
        elif op in ("max", "corr_max"):
            v = m.get("max")
            ok = v is not None and v <= value
            detail = "%s max %s (need <= %s)" % (key, v, value)
        else:
            v = m.get("min")
            ok = v is not None and v >= value
            detail = "%s min %s (need >= %s)" % (key, v, value)
    else:
        if m is None:
            return "skip", "%s: no measurement" % key
        v = m
        if op in ("max", "corr_max"):
            ok = v <= value
            detail = "%s %s (need <= %s)" % (key, v, value)
        else:
            ok = v >= value
            detail = "%s %s (need >= %s)" % (key, v, value)
    return ("pass" if ok else severity), detail


# (metric key, operator, threshold, severity)  severity: warn | fail
RULES = {
    "walk": [
        ("flat_foot_ratio", "min", 0.30, "warn"),
        ("contra_corr", "corr_min", 0.30, "warn"),
        ("ipsi_corr", "corr_max", -0.30, "warn"),
        ("elbow_L", "range", (10, 65), "warn"),
        ("elbow_R", "range", (10, 65), "warn"),
        ("knee_L_delta", "min", -0.025, "fail"),
        ("knee_R_delta", "min", -0.025, "fail"),
    ],
    "run": [
        ("flat_foot_ratio", "min", 0.20, "warn"),
        ("contra_corr", "corr_min", 0.30, "warn"),
        ("ipsi_corr", "corr_max", -0.30, "warn"),
        ("elbow_L", "range", (55, 120), "warn"),
        ("elbow_R", "range", (55, 120), "warn"),
        ("curl", "min", 40.0, "warn"),
        ("knee_L_delta", "min", -0.025, "fail"),
        ("knee_R_delta", "min", -0.025, "fail"),
    ],
    "idle": [
        ("toe_drop", "min", 0.30, "warn"),
        # The Mixamo idle source itself has ~53 deg elbows; a faithful
        # retarget can legitimately sit well above the damped avatar value.
        ("elbow_L", "range", (0, 60), "warn"),
        ("elbow_R", "range", (0, 60), "warn"),
    ],
    "ready": [
        ("toe_drop", "min", 0.30, "warn"),
        ("elbow_L", "range", (0, 65), "warn"),
        ("elbow_R", "range", (0, 65), "warn"),
    ],
    "stroke": [
        ("toe_drop", "min", 0.20, "warn"),
        ("knee_L_delta", "min", -0.025, "fail"),
        ("knee_R_delta", "min", -0.025, "fail"),
    ],
}

HAND_P99 = float(arg("--hand-p99", "1.6"))
HAND_TEAR = float(arg("--hand-tear", "0.01"))

if HAND_GATE:
    # hand-region edge-stretch gate (bench_frames semantics restricted to
    # hand vertex groups). Defaults p99 <= 1.6x and <=1% of hand edges >1.5x;
    # override with --hand-p99/--hand-tear when calibrating on a gold asset.
    for _kind in ("walk", "run", "stroke", "ready"):
        RULES[_kind] = RULES.get(_kind, []) + [
            ("hand_p99", "max", HAND_P99, "fail"),
            ("hand_tear15_frac", "max", HAND_TEAR, "fail"),
        ]

# bones a finding should point at (so the viewer can highlight them)
_HUMAN_FINDING_BONES = {
    "toe_drop": ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"],
    "flat_foot_ratio": ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"],
    "knee_L_delta": ["LeftLeg", "LeftFoot"],
    "knee_R_delta": ["RightLeg", "RightFoot"],
    "contra_corr": ["LeftHand", "RightHand", "LeftFoot", "RightFoot"],
    "ipsi_corr": ["LeftHand", "LeftFoot", "RightHand", "RightFoot"],
    "elbow_L": ["LeftForeArm", "LeftHand"],
    "elbow_R": ["RightForeArm", "RightHand"],
    "curl": ["LeftHandIndex1", "LeftHandMiddle1", "LeftIndex1", "LeftMiddle1"],
    "hand_p99": ["LeftHand", "RightHand", "LeftHandIndex1", "RightHandIndex1"],
    "hand_max": ["LeftHand", "RightHand", "LeftHandIndex1", "RightHandIndex1"],
    "hand_tear15_frac": ["LeftHand", "RightHand", "LeftHandIndex1", "RightHandIndex1"],
    "hand_tear12_frac": ["LeftHand", "RightHand", "LeftHandIndex1", "RightHandIndex1"],
    "curl_max_L_Thumb": ["LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3", "LeftHandThumb4"],
    "curl_max_L_Index": ["LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3", "LeftHandIndex4"],
    "curl_max_L_Middle": ["LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3", "LeftHandMiddle4"],
    "curl_max_L_Ring": ["LeftHandRing1", "LeftHandRing2", "LeftHandRing3", "LeftHandRing4"],
    "curl_max_L_Pinky": ["LeftHandPinky1", "LeftHandPinky2", "LeftHandPinky3", "LeftHandPinky4"],
    "curl_max_R_Thumb": ["RightHandThumb1", "RightHandThumb2", "RightHandThumb3", "RightHandThumb4"],
    "curl_max_R_Index": ["RightHandIndex1", "RightHandIndex2", "RightHandIndex3", "RightHandIndex4"],
    "curl_max_R_Middle": ["RightHandMiddle1", "RightHandMiddle2", "RightHandMiddle3", "RightHandMiddle4"],
    "curl_max_R_Ring": ["RightHandRing1", "RightHandRing2", "RightHandRing3", "RightHandRing4"],
    "curl_max_R_Pinky": ["RightHandPinky1", "RightHandPinky2", "RightHandPinky3", "RightHandPinky4"],
}


def _worst_frame(pts, op):
    if not pts:
        return None
    values = [v for _, v in pts if v is not None]
    if not values:
        return None
    if op in ("max", "range"):
        worst = max(values)
    elif op == "corr_max":
        worst = max(values)
    else:
        worst = min(values)
    for f, v in pts:
        if v is not None and v == worst:
            return f
    return None


def _annotate_humanoid(findings, m):
    frames = m.pop("_frames", {})
    for f in findings:
        key = f["rule"]
        bones = _HUMAN_FINDING_BONES.get(key)
        if bones is None:
            continue
        f["bones"] = bones
        f["frame"] = None
        if key == "toe_drop" or key == "flat_foot_ratio":
            worst_v, worst_f = None, None
            for tag in ("L", "R"):
                for fr, v in frames.get("toe_drop_" + tag, []):
                    if worst_v is None or v < worst_v:
                        worst_v, worst_f = v, fr
            f["frame"] = worst_f
        elif key in ("knee_L_delta", "knee_R_delta"):
            tag = "L" if key == "knee_L_delta" else "R"
            worst_v, worst_f = None, None
            for fr, v in frames.get("knee_" + tag, []):
                if worst_v is None or v < worst_v:
                    worst_v, worst_f = v, fr
            f["frame"] = worst_f
        elif key in ("elbow_L", "elbow_R"):
            tag = "L" if key == "elbow_L" else "R"
            worst_v, worst_f = None, None
            for fr, v in frames.get("elbow_" + tag, []):
                if worst_v is None or v > worst_v:
                    worst_v, worst_f = v, fr
            f["frame"] = worst_f
    return findings


def _generic_bones(key, roles):
    if key == "foot_contact_ratio":
        return [c["tip"] for c in roles["leg_chains"]]
    if key == "spine_collapse":
        return roles["spine_chain"]
    if key == "tail_inertia":
        return [c["tip"] for c in roles["tail_chains"]]
    if key == "wing_symmetry":
        return [c["tip"] for c in roles["wing_chains"]]
    if key == "body_pitch_flap_phase":
        return [c["tip"] for c in roles["wing_chains"]] + list(roles["spine_chain"])
    if key == "wheel_sign":
        return [c["root"] for c in roles["wheel_chains"]]
    if key == "gait_sequence":
        return [c["tip"] for c in roles["leg_chains"]]
    if key == "joint_continuity":
        return [b.name for b in roles["bones"] if b.parent]
    if key == "frame_teleport" or key == "joint_deviation":
        return [b.name for b in roles["bones"]]
    return None


def evaluate_all(arm, actions, model="", force_archetype=None, samples=14):
    classification = RA.classify(arm) if force_archetype is None else {
        "archetype": force_archetype, "reason": "forced", "evidence": {}}
    rig_kind = classification["archetype"]
    roles = load_roles(arm) if rig_kind != "humanoid" else None
    rules = RA.rule_set(rig_kind) if rig_kind != "humanoid" else None

    results = []
    for act in actions:
        findings = []
        display_archetype = None
        if rig_kind == "humanoid":
            display_archetype = archetype(act.name)
            m = measure(arm, act, samples=samples)
            for rule in RULES.get(display_archetype, []):
                status, detail = check_humanoid(m, rule)
                findings.append({"rule": rule[0], "op": rule[1], "threshold": rule[2],
                                 "status": status, "detail": detail})
            findings = _annotate_humanoid(findings, m)
            metrics_out = {k: v for k, v in m.items() if not k.startswith("_")}
        else:
            display_archetype = archetype(act.name)  # kept for display symmetry
            m, frame_data = measure_generic(arm, act, rig_kind, roles, samples=samples)
            for rule in rules:
                key = rule["rule"]
                status, detail = check_generic(m, rule)
                f = {"rule": key, "op": rule["op"], "threshold": rule["value"],
                     "status": status, "detail": detail}
                bones = _generic_bones(key, roles)
                if bones:
                    f["bones"] = bones
                pts = frame_data.get(key, [])
                f["frame"] = _worst_frame(pts, rule["op"]) if pts else None
                findings.append(f)
            metrics_out = m
        results.append({"clip": act.name, "archetype": display_archetype,
                        "rig_archetype": rig_kind, "metrics": metrics_out,
                        "findings": findings})
    return {"model": model, "rig_archetype": classification, "clips": results}


def write_report(report, path):
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    return path


def summary(report, limit=40):
    lines = ["motion contracts: %s" % (report.get("model") or "unnamed")]
    ra = report.get("rig_archetype") or {}
    if ra and ra.get("archetype"):
        lines.append("rig archetype: %s (%s)" % (ra.get("archetype"), ra.get("reason")))
    for clip in report["clips"]:
        bad = [f for f in clip["findings"] if f["status"] in ("warn", "fail")]
        tag = "OK" if not bad else ", ".join("%s(%s)" % (f["rule"], f["status"]) for f in bad)
        lines.append("  %-10s %s" % (clip["clip"], tag))
        for f in bad[:limit]:
            lines.append("      %-8s %s" % (f["status"], f["detail"]))
    return "\n".join(lines)


if __name__ == "__main__":
    glb = arg("--glb")
    if not glb:
        print(__doc__)
        sys.exit(2)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.expanduser(glb))
    arm = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    if arm is None:
        print("error: no armature found", file=sys.stderr)
        sys.exit(3)
    force = arg("--force-archetype", None)
    report = evaluate_all(arm, list(bpy.data.actions), os.path.basename(glb),
                          force_archetype=force)
    out = arg("--out") or os.path.expanduser(glb) + ".contracts.json"
    write_report(report, out)
    print(summary(report))
    print("report:", out)
