#!/usr/bin/env python3
# Third-party: Mixamo (Adobe), Blender (GPL). See NOTICE.
"""Bake movement clips onto an ALREADY-RIGGED humanoid model (GLB/VRM).

Unlike build-canonical.py (which rigs boneless sculptures from measured
landmarks), this tool takes a finished rig — e.g. the vtuber-rigging refined
VRMs or neon-district's kiri.glb — and bakes game-ready animation clips:

  * Mixamo FBX packs (idle/walk/run/turns) retargeted by the absolute
    frame-1 reference mapping (the proven technique — world-delta mapping
    compounded source/dst rest mismatch and smeared the face), with an
    anatomical baseline for the arms (constant +-90 deg hang + per-clip
    elbow flex), spine-chain distribution, and pelvis translation with
    linear root-motion subtraction (in-place, vertical bob kept, damped).
  * Authored tennis strokes (Ready/Forehand/Backhand/Lob/Serve) keyframed as
    world-space bone aims, so they are rig-independent and read anatomically.

Output: one GLB with every clip as a named glTF animation (ACTIONS mode),
skins/morphs preserved. Bevy weight/orphan fixups run afterwards via the
neon-district scripts. Verification stills (front + side, per clip) render to
--render-dir for visual inspection.

Usage:
  blender -b --python scripts/bake_clips.py -- \
      --model ~/git/vtuber-rigging/assets/generated/man3_refined.vrm \
      --out /tmp/player0.glb --clips idle,walk,run,ready,forehand,backhand,lob,serve \
      --render-dir /tmp/bake_renders
"""
import importlib.util
import json
import math
import os
import shutil
import struct
import sys
import tempfile

import bpy
from mathutils import Matrix, Quaternion, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Mixamo FBX sources: this repo's assets/mixamo first, then the legacy
# avatarforge location (the same untracked FBX files, shared).
_AF = os.environ.get("AVATARFORGE", os.path.expanduser("~/git/avatarforge"))
_candidates = [os.path.join(ROOT, "assets", "mixamo"),
               os.path.join(_AF, "assets", "mixamo")]
MIXAMO_DIR = os.environ.get("MIXAMO_DIR") or next(
    (d for d in _candidates if os.path.isdir(d)), _candidates[0])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
        return True
    return default


MODEL = os.path.expanduser(arg("--model") or "")
OUT = os.path.expanduser(arg("--out") or "")
CLIPS = [c.strip() for c in arg("--clips", "idle,walk,run").split(",") if c.strip()]
RENDER_DIR = os.path.expanduser(arg("--render-dir", "")) if arg("--render-dir") else ""
NO_RENDER = bool(arg("--no-render", False))
# Mixamo FBX / authored-pose facing convention vs the generated canonical rigs:
# both appear to face -Y, but the FBX bone basis and the authored +Y-forward
# pose dictionaries come out front-to-back once retargeted. This applies one
# explicit half-turn to the animated orientation (and authored aim vectors).
FLIP_FACING = bool(arg("--flip-facing", False))
WELD_EXPORT = bool(arg("--weld-export", False))
FREEZE_TOES = bool(arg("--freeze-toes", False))
# Raw AI sculptures have fused/cracked fingers that tear into claws when the
# source's finger phalanges are rotated. The source clips are effectively
# static-handed anyway, so raw rigs hold their measured finger rest pose;
# pre-rigged inputs keep animated fingers. --no-freeze-fingers opts out.
FREEZE_FINGERS = bool(arg("--freeze-fingers", False))
FPS = 24

# ── repair flags (see scripts/motion_repairs.py) ───────────────────────────
# A repair is applied by re-baking with the matching flag. The flags are
# explicit and auditable in the bake command; they never change silent defaults.
REPAIRS = set(x.strip() for x in (arg("--repair", "") or "").split(",") if x.strip())
# known-good repair ids (the registry in scripts/motion_repairs.py mirrors this)
KNOWN_REPAIRS = {"toe-drop", "leg-bind", "face-arms"}

def _resolve_anchors(clip_name):
    anchors = dict(LIMB_START_ANCHOR)
    anchors.update(CLIP_START_ANCHOR_OVERRIDES.get(clip_name.lower(), {}))
    if "leg-bind" in REPAIRS:
        anchors["leg"] = "bind"  # force the leg bind anchor for this clip
    return anchors

# Mixamo FBX sources for the locomotion clips.
MIXAMO_SOURCES = {
    "idle": "idle (2).fbx",
    "walk": "walking.fbx",
    "run": "running.fbx",
    "turn_left": "left turn.fbx",
    "turn_right": "right turn.fbx",
    "run_to_stop": "run to stop.fbx",
}

# ── limb start-pose policy ─────────────────────────────────────────────────
# A motion expects the limbs to begin in the pose it was authored against.
# The source's clip frame 1 is not always that pose: walking.fbx frame 1 is
# mid-stride with a 0.24 m bent left knee. Anchoring that frame to the
# destination's straight rest subtracts the bend from every later frame and
# hyperextends the knee. Each limb family therefore declares which source
# pose is its neutral start:
#   "bind"  - source bone's rest matrix (limb straight in its authored neutral,
#             absolute joint bend is preserved)
#   "first" - source pose at clip frame 1 (carries the FBX bind-convention
#             offsets that a glTF/VRM rest does not have, so they cancel out)
LIMB_START_ANCHOR = {
    "leg": "bind",
    "arm": "first",
    "core": "first",
}
# Per-clip overrides: motions whose frame 1 already IS the neutral leg pose
# must use "first", otherwise the bind reference adds a backward offset at the
# very first frame. Derived by baking each clip under both anchors and checking
# the start-frame knee bend (see the gait validator below).
CLIP_START_ANCHOR_OVERRIDES = {
    "idle": {"leg": "first"},
    "turn_left": {"leg": "first"},
    "turn_right": {"leg": "first"},
    "run_to_stop": {"leg": "first"},
}

LEG_BONES = {
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
}
ARM_BONES = {
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
}
for _side in ("Left", "Right"):
    for _digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        for _i in (1, 2, 3, 4):
            ARM_BONES.add(f"{_side}Hand{_digit}{_i}")


def rig_forward(arm):
    """Measured fore/aft direction of this rig (toe minus ankle, flat)."""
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


def measured_hang(arm, inv, hang_deg=75.0):
    """Per-bone world rotation swinging a rest limb down and slightly out.

    A hardcoded world-Y quaternion only suits T-pose rigs with one specific
    handedness: mirrored or tilted arm rests end up with arms in the air (the
    custom man3 rigs). Measuring each bone's rest limb direction makes the
    hang correct on any rig that went through to_mixamo_names.
    """
    dirs = rest_limb_dirs(arm)
    parent = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}

    def limb_dir(name):
        # Leaf bones (Hand, fingers) have no chain child so rest_limb_dirs
        # falls back to +Z; swinging that to "down" would flip the wrist.
        # Walk up the chain to the first real limb direction instead.
        cur = name
        for _ in range(6):
            d = dirs.get(cur)
            if d is not None and abs(d.z) < 0.85:
                return d
            cur = parent.get(cur)
            if cur is None:
                break
        return dirs.get(name, Vector((0, 0, 1)))

    names = {"LeftArm", "RightArm", "LeftForeArm", "RightForeArm",
             "LeftHand", "RightHand"}
    for side in ("Left", "Right"):
        for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            for i in (1, 2, 3, 4):
                names.add(f"{side}Hand{digit}{i}")
    out = {}
    off = math.radians(90.0 - hang_deg)  # 75 deg from horizontal = 15 off vertical
    for mix, dnames in inv.items():
        base = mix.split(":")[-1]
        if base not in names:
            continue
        for dn in dnames:
            d = limb_dir(dn)
            if d is None:
                continue
            outward = 1.0 if d.x >= 0 else -1.0
            target = Vector((outward * math.sin(off), 0.0, -math.cos(off))).normalized()
            out[base] = d.rotation_difference(target)
            break
    return out


def limb_family(base):
    """Mixamo base bone name -> limb family used by the start-pose policy."""
    if base in LEG_BONES:
        return "leg"
    if base in ARM_BONES:
        return "arm"
    return "core"


def clip_anchors(clip_name):
    return _resolve_anchors(clip_name)


def source_ref_quat(src_arm, pb, mw, A, Ai, anchor):
    """Facing-aligned source quaternion for a bone's neutral start pose."""
    if anchor == "bind":
        srcb = src_arm.data.bones[pb.name]
        return A @ (mw @ srcb.matrix_local).to_quaternion() @ Ai
    return A @ (mw @ pb.matrix).to_quaternion() @ Ai

# VRM0 humanoid node names -> Mixamo bone names. The spine chain is handled
# specially: Mixamo has Spine/Spine1/Spine2, VRM rigs have 1-3 spine bones;
# deltas are distributed in order and leftovers compose onto the last bone.
VRM_TO_MIXAMO = {
    "hips": "Hips", "spine": "Spine", "chest": "Spine1", "upper_chest": "Spine2",
    "neck": "Neck", "head": "Head",
    "shoulder.L": "LeftShoulder", "upper_arm.L": "LeftArm",
    "lower_arm.L": "LeftForeArm", "hand.L": "LeftHand",
    "shoulder.R": "RightShoulder", "upper_arm.R": "RightArm",
    "lower_arm.R": "RightForeArm", "hand.R": "RightHand",
    "upper_leg.L": "LeftUpLeg", "lower_leg.L": "LeftLeg",
    "foot.L": "LeftFoot", "toes.L": "LeftToeBase",
    "upper_leg.R": "RightUpLeg", "lower_leg.R": "RightLeg",
    "foot.R": "RightFoot", "toes.R": "RightToeBase",
    # VRoid / VRM 0.x J_Bip naming (AvatarSample_* professional models)
    "J_Bip_C_Hips": "Hips", "J_Bip_C_Spine": "Spine",
    "J_Bip_C_Chest": "Spine1", "J_Bip_C_UpperChest": "Spine2",
    "J_Bip_C_Neck": "Neck", "J_Bip_C_Head": "Head",
    "J_Bip_L_Shoulder": "LeftShoulder", "J_Bip_L_UpperArm": "LeftArm",
    "J_Bip_L_LowerArm": "LeftForeArm", "J_Bip_L_Hand": "LeftHand",
    "J_Bip_R_Shoulder": "RightShoulder", "J_Bip_R_UpperArm": "RightArm",
    "J_Bip_R_LowerArm": "RightForeArm", "J_Bip_R_Hand": "RightHand",
    "J_Bip_L_UpperLeg": "LeftUpLeg", "J_Bip_L_LowerLeg": "LeftLeg",
    "J_Bip_L_Foot": "LeftFoot", "J_Bip_L_ToeBase": "LeftToeBase",
    "J_Bip_R_UpperLeg": "RightUpLeg", "J_Bip_R_LowerLeg": "RightLeg",
    "J_Bip_R_Foot": "RightFoot", "J_Bip_R_ToeBase": "RightToeBase",
}
MIXAMO_SPINE = ["Spine", "Spine1", "Spine2"]
VRM_SPINE = ["spine", "chest", "upper_chest"]

# Rigify basic_human game skeleton (DEF- prefix stripped by build-canonical /
# rigify_chain): 7-bone spine chain + thigh/shin/forearm/toe naming. The hips
# bone is "spine"; spine.005 is an extra neck segment left un-renamed (it follows
# the Neck->Head chain). Detected by the Rigify-specific bone names.
RIGIFY_TO_MIXAMO = {
    "spine": "Hips", "spine.001": "Spine", "spine.002": "Spine1", "spine.003": "Spine2",
    "spine.004": "Neck", "spine.006": "Head",
    "shoulder.L": "LeftShoulder", "upper_arm.L": "LeftArm", "forearm.L": "LeftForeArm", "hand.L": "LeftHand",
    "shoulder.R": "RightShoulder", "upper_arm.R": "RightArm", "forearm.R": "RightForeArm", "hand.R": "RightHand",
    "thigh.L": "LeftUpLeg", "shin.L": "LeftLeg", "foot.L": "LeftFoot", "toe.L": "LeftToeBase",
    "thigh.R": "RightUpLeg", "shin.R": "RightLeg", "foot.R": "RightFoot", "toe.R": "RightToeBase",
}
_RIGIFY_MARKERS = {"spine.001", "thigh.L", "shin.L", "forearm.L"}


def conv_map(arm):
    """Pick the bone-name -> Mixamo map for this rig's convention."""
    names = {b.name.split(":")[-1] for b in arm.data.bones}
    if names & _RIGIFY_MARKERS:
        return RIGIFY_TO_MIXAMO
    return VRM_TO_MIXAMO


def log(msg):
    print(f"[bake] {msg}", flush=True)


# ── import ─────────────────────────────────────────────────────────────────
def import_model(path):
    tmp = None
    if path.lower().endswith(".vrm"):
        tmp = tempfile.NamedTemporaryFile(suffix=".glb", delete=False)
        tmp.close()
        shutil.copyfile(path, tmp.name)
        path = tmp.name
    before = set(bpy.context.scene.objects)
    before_actions = set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.context.scene.objects if o not in before]
    arm = next((o for o in new if o.type == "ARMATURE"), None)
    # drop any actions baked into the input: clips are re-baked fresh here,
    # and stale actions would collide ("Idle.001") and bloat the export
    if arm and arm.animation_data:
        arm.animation_data_clear()
    for act in set(bpy.data.actions) - before_actions:
        bpy.data.actions.remove(act)
    # Only skinned meshes are character geometry. The glTF importer emits
    # helper meshes for VRM collider nodes (a unit Icosphere) that would
    # occlude renders and inflate camera bounds — drop them.
    meshes = [o for o in new if o.type == "MESH"
              and any(m.type == "ARMATURE" for m in o.modifiers)]
    drop = [o for o in new if o.type == "MESH" and o not in meshes]
    for o in drop:
        log(f"dropping helper mesh {o.name}")
        bpy.data.objects.remove(o, do_unlink=True)
    new = [o for o in new if o not in drop]
    if not arm:
        raise RuntimeError(f"{path}: no armature found")
    if tmp:
        os.unlink(tmp.name)
    # apply object transforms so pose math is in world metres
    for o in new:
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return arm, meshes, new


def to_mixamo_names(arm, meshes):
    """Rename VRM-convention bones (and their vertex groups) to Mixamo names
    so every pipeline output carries one uniform, retargetable hierarchy.
    Extra bones (fingers, eyes, tails, root) keep their names. Blender
    rewrites action data paths on bone rename; vertex groups are manual."""
    ren = {}
    cmap = conv_map(arm)
    for b in arm.data.bones:
        base = b.name.split(":")[-1]
        if base in cmap and b.name != cmap[base]:
            ren[b.name] = cmap[base]
    if not ren:
        return {}
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for old, new in ren.items():
        if old in arm.data.edit_bones:
            arm.data.edit_bones[old].name = new
    # VRM rigs carry a 2-bone spine (spine, chest -> Spine, Spine1). Insert
    # an unweighted Spine2 between Spine1 and Neck so the output carries the
    # complete Mixamo hierarchy. Same world rest orientation => the mesh is
    # unchanged at rest; the retargeter drives it with the source Spine2
    # delta (better torso fidelity than folding Spine2 into Spine1).
    eb = arm.data.edit_bones
    if "Spine1" in eb and "Neck" in eb:
        if "Spine2" not in eb:
            s1 = eb["Spine1"]
            s2 = eb.new("Spine2")
            d = (s1.tail - s1.head)
            d = d.normalized() if d.length > 1e-6 else Vector((0, 0, 1))
            s2.head = s1.tail.copy()
            s2.tail = s2.head + d * 0.02
            s2.roll = s1.roll
            s2.parent = s1
            s2.use_connect = False
        # Mixamo tree: neck AND shoulders hang off Spine2 (VRM had them on
        # chest/Spine1; VRoid may map UpperChest->Spine2 but leave the
        # shoulders on Chest). World rest is unchanged — same parent
        # orientation. No-op when the hierarchy is already Mixamo-correct.
        s2 = eb["Spine2"]
        for child in list(eb["Spine1"].children):
            if child != s2:
                child.parent = s2
                child.use_connect = False
    # Collapse Rigify twist / intermediate deform bones (upper_arm.L.001,
    # forearm.L.001, spine.005, ...) into their Mixamo parent so the export
    # carries direct Mixamo parent links. Their weights merge into the parent.
    keep = set(cmap.values())
    HELPERS = ("finger", "thumb", "index", "middle", "ring", "pinky", "little",
               "eye", "palm", "tail", "breast", "pelvis", "heel", "root")
    merges = []
    changed = True
    while changed:
        changed = False
        for b in list(eb):
            base = b.name.split(":")[-1]
            if base in keep or b.parent is None:
                continue
            if any(h in base.lower() for h in HELPERS):
                continue
            par = b.parent
            for ch in list(b.children):
                ch.parent = par
                ch.use_connect = False
            merges.append((b.name, par.name))
            eb.remove(b)
            changed = True
    bpy.ops.object.mode_set(mode="OBJECT")
    for m in meshes:
        for old, new in ren.items():
            if old in m.vertex_groups:
                m.vertex_groups[old].name = new
        for child, par in merges:
            if child in m.vertex_groups and par in m.vertex_groups:
                cg = m.vertex_groups[child]; pg = m.vertex_groups[par]
                for v in m.data.vertices:
                    w = 0.0
                    for g in v.groups:
                        if g.group == cg.index:
                            w = g.weight; break
                    if w <= 0:
                        continue
                    pw = 0.0
                    for g in v.groups:
                        if g.group == pg.index:
                            pw = g.weight; break
                    pg.add([v.index], pw + w, "REPLACE")
                m.vertex_groups.remove(cg)
    if merges:
        log(f"collapsed {len(merges)} twist/intermediate bones into Mixamo parents")
    log(f"renamed {len(ren)} bones to Mixamo convention")
    return ren


FINGER_DIGITS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def bone_map(arm):
    """destination bone name -> Mixamo name, from VRM node names or Mixamo names."""
    names = {b.name for b in arm.data.bones}
    m = {}
    cmap = conv_map(arm)
    for b in arm.data.bones:
        base = b.name.split(":")[-1]
        if base in cmap:
            m[b.name] = cmap[base]
        elif base in set(cmap.values()):
            m[b.name] = base
    # Finger bones are not in the VRM map (their names never collide with it).
    # The Mixamo FBX uses 4 phalanges per digit (Thumb1..4, Index1..4, ...);
    # 3-phalanx rigs get the proximal three. On pre-rigged inputs this is what
    # picks up the source's real finger animation. The retarget maps each
    # phalanx's parent-relative delta onto this rig's own rest orientation
    # (see finger_ref_world in retarget_mixamo), so mesh-fitted fingers no
    # longer snap into claws when animated. Raw sculptures still default to
    # --freeze-fingers (auto_rig passes it): their fused finger geometry
    # tears under any bending, whatever the mapping quality.
    if not FREEZE_FINGERS:
        for side in ("Left", "Right"):
            for digit in FINGER_DIGITS:
                for j in (1, 2, 3, 4):
                    mix = f"{side}Hand{digit}{j}"
                    # New Mixamo-named chains already carry the canonical name
                    # and map to themselves. Legacy 3-phalanx rigs still use
                    # LeftIndex1 -> LeftHandIndex1.
                    if mix in names:
                        m[mix] = mix
                    legacy = f"{side}{digit}{j}"
                    if j <= 3 and legacy in names:
                        m[legacy] = mix
    inv = {}
    for dst, mix in m.items():
        inv.setdefault(mix, []).append(dst)
    return m, inv


def rest_info(arm):
    rest = {b.name: b.matrix_local.copy() for b in arm.data.bones}
    parent = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
    rest_local = {}
    for b in arm.data.bones:
        p = parent[b.name]
        rest_local[b.name] = (rest[p].inverted() @ rest[b.name]) if p else rest[b.name].copy()
    order = []

    def walk(b):
        order.append(b.name)
        for c in b.children:
            walk(c)
    for b in arm.data.bones:
        if not b.parent:
            walk(b)
    return rest, parent, rest_local, order


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)


# ── Mixamo retarget ────────────────────────────────────────────────────────
def facing_alignment(src_arm, arm):
    """World-Z rotation aligning the source character's facing to the dest's.

    Mixamo FBX characters face -Y in Blender space (FBX +Z forward), while
    glTF/VRM characters face +Y (glTF -Z forward) — a 180 deg mismatch that
    silently mirrors every clip front-to-back (moonwalk knees, arms pumping
    backwards). Measured from the shoulder line (toe-out makes feet noisy):
    forward = up x (left_shoulder -> right_shoulder).
    """
    def shoulder_fwd(a, names):
        rest = {b.name: b.matrix_local for b in a.data.bones}
        ln, rn = names
        if ln not in rest or rn not in rest:
            return None
        axis = (rest[rn].to_translation() - rest[ln].to_translation())
        axis.z = 0
        if axis.length < 1e-6:
            return None
        right = axis.normalized()
        fwd = Vector((0, 0, 1)).cross(right)
        return fwd.normalized()

    src_names = next(((l, r) for l, r in
                      (("mixamorig:LeftShoulder", "mixamorig:RightShoulder"),
                       ("LeftShoulder", "RightShoulder"))
                      if l in src_arm.data.bones and r in src_arm.data.bones), None)
    dst_names = next(((l, r) for l, r in
                      (("shoulder.L", "shoulder.R"), ("LeftShoulder", "RightShoulder"))
                      if l in arm.data.bones and r in arm.data.bones), None)
    sf = shoulder_fwd(src_arm, src_names) if src_names else None
    df = shoulder_fwd(arm, dst_names) if dst_names else None
    if sf is None or df is None:
        log("WARN: facing alignment unavailable (no shoulders); assuming identity")
        return Quaternion()
    ang = math.atan2(sf.x * df.y - sf.y * df.x, sf.x * df.x + sf.y * df.y)
    log(f"facing alignment: src=({sf.x:.2f},{sf.y:.2f}) dst=({df.x:.2f},{df.y:.2f}) -> {math.degrees(ang):.1f} deg")
    return Quaternion(Vector((0, 0, 1)), ang)


def validate_limb_start(arm, act, inv, out_frames, clip_name):
    """Guard the per-clip start-pose policy: knees must flex forward.

    Run on the baked action; logs a warning if any frame hyperextends a knee,
    which is the symptom of anchoring a mid-stride source frame to rest.
    """
    joints = {k: (inv.get(k) or [None])[0] for k in
              ("LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot")}
    if not all(joints.values()):
        return
    fwd = rig_forward(arm)
    prev = arm.animation_data.action if arm.animation_data else None
    arm.animation_data.action = act
    bad_start, later, worst = [], [], {"Left": 1e9, "Right": 1e9}
    for f in range(1, out_frames + 1):
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        for side in ("Left", "Right"):
            pts = [(arm.matrix_world @ arm.pose.bones[joints[side + suffix]].matrix.to_4x4()).to_translation()
                   for suffix in ("UpLeg", "Leg", "Foot")]
            h, k, ft = pts
            bend = (k - (h + ft) * 0.5).dot(fwd)
            worst[side] = min(worst[side], bend)
            if bend < -0.01:
                (bad_start if (f == 1 and bend < -0.02) else later).append((f, side, round(bend, 3)))
    arm.animation_data.action = prev
    if bad_start:
        log(f"WARN {clip_name}: wrong leg start-pose anchor, frame 1 bends backward at {bad_start}")
    elif later:
        log(f"{clip_name}: start OK; {len(later)} later frames flex backward "
            f"(inherent to the motion) worst={later[0]}")
    else:
        log(f"gait check {clip_name}: OK (min forward bend "
            f"L={worst['Left']:+.3f} R={worst['Right']:+.3f})")


def retarget_mixamo(arm, clip_name, fbx_path, inv):
    """Retarget a Mixamo FBX clip onto `arm` (name-mapped).

    Absolute per-bone mapping (frame-1 reference), not world-delta: frame-1
    normalises the Mixamo bind-convention offsets (hips ~43 deg, spine ~31-39,
    arms ~72-89 off the imported rest) so the clip maps 1:1 onto our rest.
    Plus an anatomical baseline for the arms (T-pose rest needs a constant
    +-90 deg hang on Arm/ForeArm/Hand/fingers + per-clip elbow flex), and
    pelvis translation with root-motion removal (in-place) + bob damp.
    """
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.fbx(filepath=fbx_path)
    new_objs = [o for o in bpy.context.scene.objects if o not in before]
    src_arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
    if not src_arm or not src_arm.animation_data or not src_arm.animation_data.action:
        raise RuntimeError(f"{fbx_path}: no animated armature")
    src_action = src_arm.animation_data.action
    src_fps = bpy.context.scene.render.fps
    mw = src_arm.matrix_world.copy()

    A = facing_alignment(src_arm, arm)
    # The measured shoulder line confirms which way the two rigs face, but it
    # cannot see the FBX->glTF bone-basis half-turn that leaves the retargeted
    # motion front-to-back. When asked, flip that basis once. Rigs whose
    # measured facing really is opposite already get the old gait-only flip
    # below, so they are left alone here to avoid a double correction.
    align_deg = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, A.w))))
    if FLIP_FACING and align_deg <= 90.0:
        A = Quaternion(Vector((0, 0, 1)), math.radians(180.0)) @ A
        log("facing flip: 180 deg correction applied to retargeted motion")
    # Legacy gait-only flip for rigs whose MEASURED facing is opposite. Kept
    # separate from FLIP_FACING so a rig can never receive two half-turns.
    # face-arms repair: force the arms through a 180 deg facing alignment
    # (the Mixamo -> glTF correction) even when the measured alignment is
    # unavailable — the gait-flip case that leaves arms swinging with the
    # same-side leg (measured contra_corr ~ -0.97 instead of ~ +0.9).
    A_facing = (Quaternion(Vector((0, 0, 1)), math.radians(180.0)) @ A) if "face-arms" in REPAIRS else A.copy()
    gait_flip = clip_name.lower() in ("walk", "run") and align_deg > 90.0
    if gait_flip:
        A = Quaternion(Vector((0, 0, 1)), math.radians(180.0)) @ A
    Ai = A.inverted()
    # The flip is a leg/pelvis correction. Arms must keep the real facing
    # alignment or they swing WITH the same-side leg (measured contra_corr
    # -0.97 instead of +0.9). Select the alignment per limb family.
    Afi = A_facing.inverted()
    log(f"gait flip: {'yes' if align_deg > 90.0 and clip_name.lower() in ('walk','run') else 'no'} "
        f"(facing alignment {align_deg:.1f} deg)")

    rest, parent, rest_local, order = rest_info(arm)
    dst_rest = {b.name: b.matrix_local.to_quaternion() for b in arm.data.bones}

    # reverse map: dst bone name -> Mixamo base (for hang/flex baselines)
    dst_to_mix = {}
    for mix_name, dst_list in inv.items():
        for dn in dst_list:
            dst_to_mix.setdefault(dn, mix_name)

    hips_dst = inv.get("Hips", [None])[0]
    src_hips = next((pb for pb in src_arm.pose.bones
                     if pb.name.split(":")[-1] == "Hips"), None)
    # scale pelvis delta by the rig-height ratio (same convention as the forge)
    zs = [(mw @ b.matrix_local).to_translation().z for b in src_arm.data.bones]
    src_h = max(zs) - min(zs) if zs else 0.0
    zd = [b.head_local.z for b in arm.data.bones]
    dst_h = max(zd) - min(zd) if zd else 0.0
    loc_scale = (dst_h / src_h) if src_h > 1e-6 and dst_h > 1e-6 else 1.0

    if not arm.animation_data:
        arm.animation_data_create()
    act = bpy.data.actions.new(clip_name)
    act.use_fake_user = True
    arm.animation_data.action = act
    reset_pose(arm)

    start, end = src_action.frame_range
    duration = max(0.001, (end - start) / src_fps)
    out_frames = max(2, int(round(duration * FPS)) + 1)

    # For each bone, anchor the source's neutral start pose to the destination
    # rest. See LIMB_START_ANCHOR / CLIP_START_ANCHOR_OVERRIDES for the policy.
    src_align = {}
    anchors = clip_anchors(clip_name)
    bpy.context.scene.frame_set(int(math.floor(start)),
                               subframe=start - math.floor(start))
    bpy.context.view_layer.update()
    for pb in src_arm.pose.bones:
        base = pb.name.split(":")[-1]
        dsts = inv.get(base, [])
        if not dsts:
            continue
        anchor = anchors.get(limb_family(base), "first")
        Af, Aif = (A_facing, Afi) if (gait_flip and limb_family(base) == "arm") else (A, Ai)
        q_ref = source_ref_quat(src_arm, pb, mw, Af, Aif, anchor)
        for dn in dsts:
            src_align[dn] = dst_rest[dn] @ q_ref.inverted()
    log(f"start-pose anchors: {anchors}")

    # Finger retarget reference, captured at the SAME anchor frame the arms
    # use. The old follow-formula copied the source's absolute hand-relative
    # finger pose, which embeds Mixamo's rest geometry (fingers horizontal in
    # a palm-down hand). Rigs with mesh-fitted fingers hang ~100 deg
    # differently (measured 97-127 deg per digit on pixal3d_00016), so every
    # phalanx snapped away from the mesh into claws. Instead: keep each
    # phalanx's rotation DELTA relative to its source parent (vs the anchor)
    # and re-base it onto the destination parent's rest frame, so fingers
    # stay on the mesh and bend the way the source moves them.
    finger_ref_world = {}
    src_hand_ref = {}
    if not FREEZE_FINGERS:
        for side in ("Left", "Right"):
            hb = src_arm.pose.bones.get(f"mixamorig:{side}Hand")
            hd = (inv.get(f"{side}Hand") or [None])[0]
            if hb is None or hd is None:
                continue
            Af_h, Aif_h = (A_facing, Afi) if (gait_flip and limb_family(f"{side}Hand") == "arm") else (A, Ai)
            src_hand_ref[side] = source_ref_quat(src_arm, hb, mw, Af_h, Aif_h,
                                                 anchors.get("arm", "first"))
            for digit in FINGER_DIGITS:
                for j in (1, 2, 3, 4):
                    fp = src_arm.pose.bones.get(f"mixamorig:{side}Hand{digit}{j}")
                    if fp is None:
                        continue
                    finger_ref_world[(side, digit, j)] = (
                        Af_h @ (mw @ fp.matrix).to_quaternion() @ Aif_h)

    # Anatomical baseline: swing the limbs from their MEASURED rest direction
    # to a down-and-slightly-out pose, plus per-clip elbow flex.
    hang = measured_hang(arm, inv, 75.0)
    # How much of the source's arm swing to keep. The raw Mixamo swing is too
    # wide for these rigs and drives the hands through the torso.
    arm_swing = {"Idle": 0.25, "Walk": 0.35, "Run": 0.35}.get(clip_name, 1.0)
    if FLIP_FACING and clip_name.lower() == "run":
        # The inverted/extrapolated swing is weaker than the source's; the
        # high-detail rigs otherwise lose contra-coupling on the run.
        arm_swing = 0.60
    shoulder_swing = {"Idle": 0.30, "Walk": 0.45, "Run": 0.20}.get(clip_name, 1.0)
    swing_bones = {"LeftArm", "RightArm", "LeftForeArm", "RightForeArm",
                   "LeftHand", "RightHand"}
    flex_deg = {"Idle": 15.0, "Walk": 35.0, "Run": 80.0}.get(clip_name, 30.0)
    if FLIP_FACING and clip_name.lower() == "walk":
        # The flipped flex axis adds to the source's own elbow bend; trim the
        # authored baseline so the walk stays inside the 65 deg elbow band.
        flex_deg = 20.0
    # Finger bones survive to_mixamo_names now; curl them gently toward the
    # palm instead of leaving every phalanx rigid and spread straight out.
    finger_curl = {}
    for b in arm.data.bones:
        if b.name.endswith("_end") or b.parent is None:
            continue
        if any(k in b.name for k in ("Index", "Middle", "Ring", "Pinky", "Little")):
            sign = -1.0 if rest[b.name].to_translation().x < 0 else 1.0
            finger_curl[b.name] = Quaternion((0, 1, 0), math.radians(20.0 * sign))
    def fname(side, digit, i):
        """Resolve a finger bone name across Mixamo-named and legacy rigs."""
        new = f"{side}Hand{digit}{i}"
        return new if new in rest else f"{side}{digit}{i}"

    # Curl axis from the MEASURED hand: fingers point along the index bone,
    # they fan toward the pinky, so palm normal = finger x spread and the
    # flexion axis = normal x finger. A world-X guess curls splayed hands
    # sideways when the palm faces the camera.
    def finger_flex_quats(angle_deg):
        quats = {}
        for side in ("Left", "Right"):
            idx = rest.get(fname(side, "Index", 1))
            pink = rest.get(fname(side, "Pinky", 1))
            if idx is None or pink is None:
                continue
            idir = (idx.to_quaternion() @ Vector((0, 1, 0))).normalized()
            spread = pink.to_translation() - idx.to_translation()
            spread -= idir * spread.dot(idir)
            if spread.length < 1e-5:
                continue
            spread.normalize()
            nrm = idir.cross(spread).normalized()
            axis = nrm.cross(idir).normalized()
            q = Quaternion(axis, math.radians(angle_deg))
            for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky", "Little"):
                for i in (1, 2, 3, 4):
                    quats[fname(side, digit, i)] = q
        return quats

    finger_flex = finger_flex_quats(25.0)
    qflex = Quaternion((1.0, 0.0, 0.0), math.radians(flex_deg))
    if FLIP_FACING:
        # The elbow flex axis is authored in +Y-forward space. Mirror it so
        # the forearms fold toward the generated model's face, not its back.
        qflex = Quaternion((0, 0, 1), math.radians(180.0)) @ qflex @ Quaternion((0, 0, 1), math.radians(-180.0))
    flex = {}
    if flex_deg > 0.5:
        for side in ("Left", "Right"):
            for nm in ("ForeArm", "Hand"):
                flex[f"{side}{nm}"] = qflex
            for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                for i in (1, 2, 3, 4):
                    nm = fname(side, digit, i)
                    fq = finger_flex.get(nm)
                    if fq is not None:
                        flex[nm] = fq

    # pelvis world positions per frame + linear drift for root-motion removal
    pelvis = []
    src_hips_rest = None
    if src_hips is not None:
        bpy.context.scene.frame_set(int(math.floor(start)),
                                    subframe=start - math.floor(start))
        bpy.context.view_layer.update()
        src_hips_rest = (mw @ src_hips.matrix).to_translation()
        for i in range(out_frames):
            t = min(duration, i / FPS)
            sf = start + t * src_fps
            bpy.context.scene.frame_set(int(math.floor(sf)),
                                        subframe=sf - math.floor(sf))
            bpy.context.view_layer.update()
            pelvis.append((mw @ src_hips.matrix).to_translation())
        d0 = pelvis[0] - src_hips_rest
        d1 = pelvis[-1] - src_hips_rest

    for i in range(out_frames):
        frame = 1 + i
        t = min(duration, i / FPS)
        src_frame = start + t * src_fps
        whole = int(math.floor(src_frame))
        bpy.context.scene.frame_set(whole, subframe=src_frame - whole)
        bpy.context.view_layer.update()

        # world rotation per Mixamo bone, facing-aligned
        target = {}
        for pb in src_arm.pose.bones:
            base = pb.name.split(":")[-1]
            dsts = inv.get(base, [])
            if not dsts:
                continue
            Af, Aif = (A_facing, Afi) if (gait_flip and limb_family(base) == "arm") else (A, Ai)
            q_world = Af @ (mw @ pb.matrix).to_quaternion() @ Aif
            for dn in dsts:
                tgt = src_align[dn] @ q_world
                mix_base = dst_to_mix.get(dn, base)
                h = hang.get(mix_base)
                if h is not None:
                    full = h @ tgt
                    if arm_swing < 1.0 and mix_base in swing_bones:
                        neutral = h @ dst_rest[dn]
                        if FLIP_FACING:
                            # blender's slerp rejects negative factors; build
                            # the opposite swing by extrapolating the delta
                            # from the hang baseline instead.
                            delta = neutral.inverted() @ full
                            opposite = Quaternion().slerp(delta.inverted(), arm_swing)
                            tgt = neutral @ opposite
                        else:
                            tgt = neutral.slerp(full, arm_swing)
                    else:
                        tgt = full
                f = flex.get(mix_base)
                if f is not None:
                    tgt = f @ tgt
                target[dn] = tgt

        if FREEZE_TOES:
            # Geometry-rigged toes are pivoted at the tip; absolute Mixamo toe
            # rotations fold the big toe down ~150 deg. Keep them rigid in the
            # foot's frame instead.
            for side in ("Left", "Right"):
                target.pop(side + "ToeBase", None)
        # Wrist: keep the hand in the forearm's frame instead of applying an
        # independent hang/flex. The raw source leaves the palm flat and the
        # fingers splayed at 90 deg to the arm; following the forearm gives a
        # relaxed hand that continues the arm line.
        for side in ("Left", "Right"):
            fa = (inv.get(f"{side}ForeArm") or [None])[0]
            hd = (inv.get(f"{side}Hand") or [None])[0]
            sh = (inv.get(f"{side}Shoulder") or [None])[0]
            if fa and hd and fa in target:
                delta = target[fa] @ dst_rest[fa].inverted()
                target[hd] = delta @ dst_rest[hd]
            if sh and sh in target and shoulder_swing < 1.0:
                target[sh] = dst_rest[sh].slerp(target[sh], shoulder_swing)
        # Fingers follow the (wrist-hacked) hand frame using each phalanx's
        # source-parent-relative motion DELTA (vs the anchor frame), re-based
        # onto the destination parent's rest frame (see finger_ref_world
        # above). On a rig whose finger rest matches Mixamo's this reduces
        # exactly to the old absolute-pose copy; on mesh-fitted fingers it
        # keeps them on the mesh.
        _arm_family_rule = lambda base: limb_family(base) == "arm"
        for side in ("Left", "Right"):
            hd = (inv.get(f"{side}Hand") or [None])[0]
            if not hd or hd not in target or side not in src_hand_ref:
                continue
            src_hand = src_arm.pose.bones.get(f"mixamorig:{side}Hand")
            if src_hand is None:
                continue
            Af_h, Aif_h = (A_facing, Afi) if (gait_flip and _arm_family_rule(f"{side}Hand")) else (A, Ai)
            src_hand_world = Af_h @ (mw @ src_hand.matrix).to_quaternion() @ Aif_h
            for digit in FINGER_DIGITS:
                for j in (1, 2, 3, 4):
                    mixname = f"mixamorig:{side}Hand{digit}{j}"
                    pb = src_arm.pose.bones.get(mixname)
                    ref_w = finger_ref_world.get((side, digit, j))
                    if pb is None or ref_w is None:
                        continue
                    dst = fname(side, digit, j)
                    p_dst = parent.get(dst)
                    if dst not in target or p_dst not in target:
                        continue
                    Af, Aif = (A_facing, Afi) if (gait_flip and _arm_family_rule(mixname)) else (A, Ai)
                    src_finger_world = Af @ (mw @ pb.matrix).to_quaternion() @ Aif
                    # The dst parent's source counterpart: the previous
                    # phalanx on chained rigs, the hand on flat legacy rigs.
                    if (j > 1 and p_dst == fname(side, digit, j - 1)
                            and (side, digit, j - 1) in finger_ref_world):
                        p_ref = finger_ref_world[(side, digit, j - 1)]
                        p_pb = src_arm.pose.bones.get(f"mixamorig:{side}Hand{digit}{j - 1}")
                        p_world = Af @ (mw @ p_pb.matrix).to_quaternion() @ Aif
                    else:
                        p_ref = src_hand_ref[side]
                        p_world = src_hand_world
                    rel = p_world.inverted() @ src_finger_world
                    delta = rel @ (p_ref.inverted() @ ref_w).inverted()
                    C = dst_rest[p_dst].inverted() @ p_ref
                    target[dst] = target[p_dst] @ (C @ delta @ C.inverted()) @ rest_local[dst].to_quaternion()

        # pelvis delta (facing-aligned, root drift removed, vertical damped)
        if src_hips_rest is not None:
            w = i / max(1, out_frames - 1)
            d = pelvis[i] - src_hips_rest - (d0 + (d1 - d0) * w)
            d = A @ d
            d = Vector((d.x, d.y, d.z * 0.5)) * loc_scale
            hips_dt = d
        else:
            hips_dt = Vector((0.0, 0.0, 0.0))

        global_rot = {}
        global_mat = {}
        for name in order:
            pb = arm.pose.bones[name]
            p = parent[name]
            parent_g = global_rot[p] if p else Quaternion()
            parent_m = global_mat[p] if p else Matrix.Identity(4)
            if name in target:
                tgt = target[name]
                basis = (parent_g @ rest_local[name].to_quaternion()).inverted() @ tgt
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = basis
                global_rot[name] = tgt
            else:
                base_world = parent_g @ rest_local[name].to_quaternion()
                pb.rotation_mode = "QUATERNION"
                curl = finger_curl.get(name)
                if curl is not None:
                    pb.rotation_quaternion = base_world.inverted() @ curl @ base_world
                    global_rot[name] = curl @ base_world
                else:
                    pb.rotation_quaternion = (1, 0, 0, 0)
                    global_rot[name] = base_world
            # hips translation: place at rest + bob (drift-subtracted)
            if name == hips_dst:
                desired = rest[name].to_translation() + hips_dt
                channel = parent_m @ rest_local[name]
                pb.location = channel.inverted() @ desired
            global_mat[name] = parent_m @ rest_local[name] @ Matrix.Translation(pb.location) @ pb.rotation_quaternion.to_matrix().to_4x4()

        for pb in arm.pose.bones:
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=pb.name)
            if pb.name == hips_dst:
                pb.keyframe_insert(data_path="location", frame=frame, group=pb.name)

    validate_limb_start(arm, act, inv, out_frames, clip_name)

    for o in new_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.actions.remove(src_action)
    bpy.context.scene.render.fps = FPS
    log(f"retargeted {clip_name}: {out_frames} frames, {duration:.2f}s")
    return act


# ── authored tennis clips ──────────────────────────────────────────────────
# Poses are world-space bone aims in Blender space (Z-up, character faces +Y
# after glTF import). Side signs are MEASURED from the rig so left/right never
# guess. `aim` entries: bone -> direction the bone should point; `yaw` entries:
# extra world-Z rotation delta applied to a bone on top of the aim.
def measure_sides(arm):
    rest, _, _, _ = rest_info(arm)
    sides = {}
    for side, bones in (("L", ("upper_arm.L", "LeftArm")),
                        ("R", ("upper_arm.R", "RightArm"))):
        sign = 1.0 if side == "L" else -1.0
        for bone in bones:
            if bone in rest:
                sign = 1.0 if rest[bone].to_translation().x >= 0 else -1.0
                break
        sides[side] = sign
    return sides


def rest_limb_dirs(arm):
    """Actual limb direction per bone = head -> first chain child's head.

    VRM-pipeline rigs carry identity rest rotations (bone local Y points UP,
    not along the limb), so aiming must use the measured joint chain, not the
    bone's local axes. Leaf bones fall back to their finger/toe children or up.
    """
    rest, parent, _, _ = rest_info(arm)
    children = {b.name: [c.name for c in b.children] for b in arm.data.bones}
    # spine chain + head stand vertical at rest; their "aim" reference is up,
    # not the measured child direction (head's children are the eyes = forward)
    vertical = {"hips", "spine", "chest", "upper_chest", "neck", "head",
                "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"}
    dirs = {}
    for b in arm.data.bones:
        if b.name in vertical:
            dirs[b.name] = Vector((0, 0, 1))
            continue
        h = rest[b.name].to_translation()
        kids = children[b.name]
        target = None
        if kids:
            # prefer the chain child (same naming family) over attachments
            target = rest[kids[0]].to_translation()
            for k in kids:
                if k.split(".")[0].rstrip("0123456789") == b.name.split(".")[0].rstrip("0123456789"):
                    target = rest[k].to_translation()
                    break
        d = (target - h) if target is not None else Vector((0, 0, 1))
        if d.length < 1e-5:
            d = Vector((0, 0, 1))
        dirs[b.name] = d.normalized()
    return dirs


def aim_pose(arm, pose, sides, limb_dirs=None):
    """Apply one authored pose: {bone: aim_dir or (aim_dir, yaw_rad)}.

    The world rotation applied is the shortest arc from the bone's MEASURED
    rest limb direction to the aim, so it works on any rest convention.
    """
    rest, parent, rest_local, order = rest_info(arm)
    if limb_dirs is None:
        limb_dirs = rest_limb_dirs(arm)
    reset_pose(arm)
    global_rot = {}
    for name in order:
        pb = arm.pose.bones[name]
        p = parent[name]
        parent_g = global_rot[p] if p else Quaternion()
        target = rest[name].to_quaternion()
        spec = pose.get(name)
        if spec is not None:
            if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], (tuple, list, Vector)):
                aim, yaw = spec
            else:
                aim, yaw = spec, 0.0
            aim = Vector(aim).normalized()
            if FLIP_FACING:
                # Authored pose dictionaries use +Y as forward; generated
                # canonical rigs face -Y. Mirror the front/back component and
                # the twist yaw so strokes swing toward the model's face.
                aim.y = -aim.y
                yaw = -yaw
            rest_dir = limb_dirs.get(name, Vector((0, 0, 1)))
            arc = rest_dir.rotation_difference(aim)
            target = arc @ target
            if yaw:
                target = Quaternion(Vector((0, 0, 1)), yaw) @ target
        basis = (parent_g @ rest_local[name].to_quaternion()).inverted() @ target
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = basis
        global_rot[name] = target
    return global_rot


# Authored poses are written in VRM bone names; resolve them onto whichever
# convention the target rig carries (VRM or Mixamo).
POSE_ALIASES = {
    "spine": "Spine", "chest": "Spine1", "upper_chest": "Spine2",
    "neck": "Neck", "head": "Head",
    "upper_arm.L": "LeftArm", "lower_arm.L": "LeftForeArm", "hand.L": "LeftHand",
    "upper_arm.R": "RightArm", "lower_arm.R": "RightForeArm", "hand.R": "RightHand",
    "upper_leg.L": "LeftUpLeg", "lower_leg.L": "LeftLeg", "foot.L": "LeftFoot",
    "upper_leg.R": "RightUpLeg", "lower_leg.R": "RightLeg", "foot.R": "RightFoot",
}


def resolve_pose(pose, rest):
    out = {}
    for k, v in pose.items():
        if k in rest:
            out[k] = v
        elif k in POSE_ALIASES and POSE_ALIASES[k] in rest:
            out[POSE_ALIASES[k]] = v
    return out


def authored_action(arm, name, keys, sides, loop=False):
    """keys: list of (t_seconds, pose_dict, hips_offset Vector|None)."""
    if not arm.animation_data:
        arm.animation_data_create()
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    arm.animation_data.action = act
    rest, parent, rest_local, order = rest_info(arm)
    hips = next((n for n in ("hips", "Hips") if n in rest), None)
    duration = keys[-1][0]
    frames = max(2, int(round(duration * FPS)) + 1)
    # pre-compute pose quats per keyframe
    key_rots = []
    for t, pose, hips_off in keys:
        # Authored strokes should keep the feet flat on the ground. Their pose
        # dictionaries aim the foot forward, which tilts the toes up (the
        # "balancing on heels" symptom); the crouch is absorbed by the knees.
        pose = {k: v for k, v in pose.items()
                if k not in ("foot.L", "foot.R", "toes.L", "toes.R")}
        reset_pose(arm)
        global_rot = aim_pose(arm, resolve_pose(pose, rest), sides)
        # Authored poses never list finger bones, so they would stay rigid and
        # splayed. Give them the same gentle curl as the retargeted clips.
        for pb in arm.pose.bones:
            if pb.name.endswith("_end") or pb.parent is None:
                continue
            if not any(k in pb.name for k in ("Index", "Middle", "Ring", "Pinky", "Little")):
                continue
            base = global_rot.get(pb.parent.name, Quaternion()) @ rest_local[pb.name].to_quaternion()
            sign = -1.0 if rest[pb.name].to_translation().x < 0 else 1.0
            curl = Quaternion((0, 1, 0), math.radians(20.0 * sign))
            pb.rotation_quaternion = base.inverted() @ curl @ base
        rots = {pb.name: pb.rotation_quaternion.copy() for pb in arm.pose.bones}
        key_rots.append((t, rots, hips_off))
    for i in range(frames):
        frame = 1 + i
        t = min(duration, i / FPS)
        # find bracketing keys and slerp
        k0 = key_rots[0]
        k1 = key_rots[-1]
        for a, b in zip(key_rots, key_rots[1:]):
            if a[0] <= t <= b[0]:
                k0, k1 = a, b
                break
        span = max(k1[0] - k0[0], 1e-6)
        u = min(1.0, max(0.0, (t - k0[0]) / span))
        u = u * u * (3 - 2 * u)  # smoothstep between keys
        for pb in arm.pose.bones:
            q0 = k0[1].get(pb.name, Quaternion())
            q1 = k1[1].get(pb.name, Quaternion())
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = q0.slerp(q1, u)
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=pb.name)
        if hips:
            off0 = k0[2] or Vector((0, 0, 0))
            off1 = k1[2] or Vector((0, 0, 0))
            if FLIP_FACING:
                off0 = off0.copy(); off0.y = -off0.y
                off1 = off1.copy(); off1.y = -off1.y
            pb = arm.pose.bones[hips]
            pb.location = off0.lerp(off1, u)
            pb.keyframe_insert(data_path="location", frame=frame, group=pb.name)
    reset_pose(arm)
    log(f"authored {name}: {frames} frames, {duration:.2f}s")
    return act


def tennis_poses(sides):
    """Pose library for the authored strokes. Directions in Blender world
    (Z-up, +Y forward). s = outboard sign per side."""
    sL, sR = sides["L"], sides["R"]

    def arm_dirs(side, out, fwd, up):
        s = sL if side == "L" else sR
        return (s * out, fwd, up)

    # athletic ready stance: knees loaded, torso leaned, both hands forward
    ready = {
        "upper_leg.L": arm_dirs("L", 0.06, 0.18, -1.0),
        "upper_leg.R": arm_dirs("R", 0.06, 0.18, -1.0),
        "lower_leg.L": arm_dirs("L", 0.03, -0.14, -1.0),
        "lower_leg.R": arm_dirs("R", 0.03, -0.14, -1.0),
        # Feet stay in their flat rest orientation: the crouch is absorbed by
        # the knees. Aiming the foot forward here tilted the toes up and left
        # the character balancing on its heels (contract toe_drop ~0.12).
        "spine": ((0, 0, 1), -0.10), "chest": ((0, 0, 1), -0.06),
        "head": ((0, 0, 1), 0.06),
        "upper_arm.R": arm_dirs("R", 0.30, 0.72, -0.55),
        "lower_arm.R": arm_dirs("R", 0.12, 0.90, -0.25),
        "hand.R": arm_dirs("R", 0.05, 0.95, -0.10),
        "upper_arm.L": arm_dirs("L", 0.34, 0.66, -0.52),
        "lower_arm.L": arm_dirs("L", 0.16, 0.86, -0.30),
        "hand.L": arm_dirs("L", 0.06, 0.92, -0.14),
    }
    # forehand: backswing -> contact (0.20s) -> follow-through. Right-handed.
    fh_back = {
        "spine": ((0, 0, 1), -0.08), "chest": ((0, 0, 1), -sR * 0.50),
        "upper_arm.R": arm_dirs("R", 0.80, -0.52, -0.28),
        "lower_arm.R": arm_dirs("R", 0.55, -0.75, -0.15),
        "hand.R": arm_dirs("R", 0.40, -0.85, -0.05),
        "upper_arm.L": arm_dirs("L", 0.45, 0.55, -0.35),
        "lower_arm.L": arm_dirs("L", 0.20, 0.80, -0.30),
        "upper_leg.L": arm_dirs("L", 0.08, 0.22, -1.0),
        "lower_leg.L": arm_dirs("L", 0.03, -0.16, -1.0),
        "upper_leg.R": arm_dirs("R", 0.10, -0.10, -1.0),
        "lower_leg.R": arm_dirs("R", 0.04, -0.20, -1.0),
        "foot.L": (0, 1, -0.12), "foot.R": (0, 1, -0.12),
    }
    fh_contact = {
        "spine": ((0, 0, 1), -0.10), "chest": ((0, 0, 1), sR * 0.38),
        "upper_arm.R": arm_dirs("R", -0.30, 0.86, -0.18),
        "lower_arm.R": arm_dirs("R", -0.18, 0.92, -0.05),
        "hand.R": arm_dirs("R", -0.10, 0.97, 0.05),
        "upper_arm.L": arm_dirs("L", 0.55, -0.30, -0.30),
        "lower_arm.L": arm_dirs("L", 0.35, -0.55, -0.25),
        "upper_leg.L": arm_dirs("L", 0.10, 0.30, -1.0),
        "lower_leg.L": arm_dirs("L", 0.04, -0.18, -1.0),
        "upper_leg.R": arm_dirs("R", 0.08, -0.18, -1.0),
        "lower_leg.R": arm_dirs("R", 0.03, -0.22, -1.0),
        "foot.L": (0, 1, -0.12), "foot.R": (0, 1, -0.12),
    }
    fh_follow = {
        "spine": ((0, 0, 1), -0.06), "chest": ((0, 0, 1), sR * 0.55),
        "upper_arm.R": arm_dirs("R", -0.55, 0.30, 0.62),
        "lower_arm.R": arm_dirs("R", -0.35, 0.10, 0.85),
        "hand.R": arm_dirs("R", -0.20, 0.0, 0.95),
        "upper_arm.L": arm_dirs("L", 0.50, -0.45, -0.20),
        "lower_arm.L": arm_dirs("L", 0.30, -0.60, -0.20),
        "upper_leg.L": arm_dirs("L", 0.08, 0.24, -1.0),
        "lower_leg.L": arm_dirs("L", 0.03, -0.16, -1.0),
        "upper_leg.R": arm_dirs("R", 0.08, -0.12, -1.0),
        "lower_leg.R": arm_dirs("R", 0.03, -0.20, -1.0),
        "foot.L": (0, 1, -0.12), "foot.R": (0, 1, -0.12),
    }
    # backhand: mirrored sweep (one-handed style, off arm balances back)
    bh_back = {
        "spine": ((0, 0, 1), -0.08), "chest": ((0, 0, 1), sR * 0.55),
        "upper_arm.R": arm_dirs("R", -0.65, 0.45, -0.30),
        "lower_arm.R": arm_dirs("R", -0.45, 0.70, -0.20),
        "hand.R": arm_dirs("R", -0.30, 0.85, -0.10),
        "upper_arm.L": arm_dirs("L", 0.60, -0.35, -0.30),
        "lower_arm.L": arm_dirs("L", 0.40, -0.55, -0.25),
        "upper_leg.L": arm_dirs("L", 0.08, 0.20, -1.0),
        "lower_leg.L": arm_dirs("L", 0.03, -0.16, -1.0),
        "upper_leg.R": arm_dirs("R", 0.10, -0.08, -1.0),
        "lower_leg.R": arm_dirs("R", 0.04, -0.20, -1.0),
        "foot.L": (0, 1, -0.12), "foot.R": (0, 1, -0.12),
    }
    bh_contact = {
        "spine": ((0, 0, 1), -0.10), "chest": ((0, 0, 1), -sR * 0.40),
        "upper_arm.R": arm_dirs("R", 0.42, 0.82, -0.12),
        "lower_arm.R": arm_dirs("R", 0.25, 0.90, 0.02),
        "hand.R": arm_dirs("R", 0.15, 0.96, 0.10),
        "upper_arm.L": arm_dirs("L", 0.60, -0.40, -0.25),
        "lower_arm.L": arm_dirs("L", 0.40, -0.60, -0.20),
        "upper_leg.L": arm_dirs("L", 0.10, 0.26, -1.0),
        "lower_leg.L": arm_dirs("L", 0.04, -0.18, -1.0),
        "upper_leg.R": arm_dirs("R", 0.08, -0.14, -1.0),
        "lower_leg.R": arm_dirs("R", 0.03, -0.20, -1.0),
        "foot.L": (0, 1, -0.12), "foot.R": (0, 1, -0.12),
    }
    bh_follow = {
        "spine": ((0, 0, 1), -0.05), "chest": ((0, 0, 1), -sR * 0.55),
        "upper_arm.R": arm_dirs("R", 0.60, 0.25, 0.55),
        "lower_arm.R": arm_dirs("R", 0.40, 0.05, 0.80),
        "hand.R": arm_dirs("R", 0.25, -0.05, 0.92),
        "upper_arm.L": arm_dirs("L", 0.55, -0.45, -0.20),
        "lower_arm.L": arm_dirs("L", 0.35, -0.60, -0.20),
        "upper_leg.L": arm_dirs("L", 0.08, 0.22, -1.0),
        "lower_leg.L": arm_dirs("L", 0.03, -0.16, -1.0),
        "upper_leg.R": arm_dirs("R", 0.08, -0.10, -1.0),
        "lower_leg.R": arm_dirs("R", 0.03, -0.18, -1.0),
        "foot.L": (0, 1, -0.12), "foot.R": (0, 1, -0.12),
    }
    # lob: same shape as forehand but contact higher, face open, steep follow
    lob_contact = dict(fh_contact)
    lob_contact.update({
        "upper_arm.R": arm_dirs("R", -0.25, 0.70, 0.45),
        "lower_arm.R": arm_dirs("R", -0.15, 0.60, 0.70),
        "hand.R": arm_dirs("R", -0.08, 0.50, 0.85),
        "spine": ((0, 0, 1), -0.16),
    })
    lob_follow = dict(fh_follow)
    lob_follow.update({
        "upper_arm.R": arm_dirs("R", -0.40, 0.10, 0.88),
        "lower_arm.R": arm_dirs("R", -0.25, -0.05, 0.95),
        "hand.R": arm_dirs("R", -0.15, -0.10, 0.98),
    })
    # serve: toss (left arm up) -> trophy -> extension (contact ~0.47s) -> follow
    sv_toss = {
        "spine": ((0, 0, 1), -0.04), "chest": ((0, 0, 1), -sR * 0.18),
        "upper_arm.L": arm_dirs("L", 0.18, 0.30, 0.90),
        "lower_arm.L": arm_dirs("L", 0.10, 0.20, 0.97),
        "hand.L": arm_dirs("L", 0.05, 0.15, 0.99),
        "upper_arm.R": arm_dirs("R", 0.45, -0.25, -0.55),
        "lower_arm.R": arm_dirs("R", 0.35, -0.50, -0.40),
        "upper_leg.L": arm_dirs("L", 0.05, 0.10, -1.0),
        "lower_leg.L": arm_dirs("L", 0.02, -0.08, -1.0),
        "upper_leg.R": arm_dirs("R", 0.05, -0.05, -1.0),
        "lower_leg.R": arm_dirs("R", 0.02, -0.10, -1.0),
        "foot.L": (0, 1, -0.1), "foot.R": (0, 1, -0.1),
    }
    sv_trophy = {
        "spine": ((0, 0, 1), -0.10), "chest": ((0, 0, 1), -sR * 0.42),
        "upper_arm.L": arm_dirs("L", 0.12, 0.10, 0.98),
        "lower_arm.L": arm_dirs("L", 0.06, 0.05, 0.99),
        "upper_arm.R": arm_dirs("R", 0.62, -0.42, 0.55),
        "lower_arm.R": arm_dirs("R", 0.30, -0.20, 0.92),
        "hand.R": arm_dirs("R", 0.15, -0.10, 0.98),
        "upper_leg.L": arm_dirs("L", 0.08, 0.24, -1.0),
        "lower_leg.L": arm_dirs("L", 0.04, -0.22, -1.0),
        "upper_leg.R": arm_dirs("R", 0.10, -0.16, -1.0),
        "lower_leg.R": arm_dirs("R", 0.05, -0.28, -1.0),
        "foot.L": (0, 1, -0.12), "foot.R": (0, 1, -0.12),
    }
    sv_contact = {
        "spine": ((0, 0, 1), -0.02), "chest": ((0, 0, 1), sR * 0.22),
        "upper_arm.L": arm_dirs("L", 0.30, 0.15, -0.60),
        "lower_arm.L": arm_dirs("L", 0.20, 0.10, -0.85),
        "upper_arm.R": arm_dirs("R", -0.12, 0.42, 0.88),
        "lower_arm.R": arm_dirs("R", -0.06, 0.30, 0.95),
        "hand.R": arm_dirs("R", -0.03, 0.22, 0.97),
        "upper_leg.L": arm_dirs("L", 0.05, 0.12, -1.0),
        "lower_leg.L": arm_dirs("L", 0.02, -0.06, -1.0),
        "upper_leg.R": arm_dirs("R", 0.05, -0.10, -1.0),
        "lower_leg.R": arm_dirs("R", 0.02, -0.12, -1.0),
        "foot.L": (0, 1, -0.2), "foot.R": (0, 1, -0.3),
    }
    sv_follow = {
        "spine": ((0, 0, 1), -0.12), "chest": ((0, 0, 1), sR * 0.40),
        "upper_arm.L": arm_dirs("L", 0.40, 0.20, -0.55),
        "lower_arm.L": arm_dirs("L", 0.25, 0.15, -0.80),
        "upper_arm.R": arm_dirs("R", -0.55, 0.35, -0.55),
        "lower_arm.R": arm_dirs("R", -0.35, 0.25, -0.75),
        "hand.R": arm_dirs("R", -0.20, 0.15, -0.90),
        "upper_leg.L": arm_dirs("L", 0.08, 0.20, -1.0),
        "lower_leg.L": arm_dirs("L", 0.03, -0.14, -1.0),
        "upper_leg.R": arm_dirs("R", 0.06, -0.05, -1.0),
        "lower_leg.R": arm_dirs("R", 0.02, -0.10, -1.0),
        "foot.L": (0, 1, -0.12), "foot.R": (0, 1, -0.12),
    }
    return {
        "ready": ready,
        "forehand": [(0.0, ready, None), (0.08, fh_back, Vector((sR * 0.02, -0.02, -0.03))),
                     (0.20, fh_contact, Vector((-sR * 0.03, 0.03, -0.02))),
                     (0.38, fh_follow, Vector((-sR * 0.02, 0.02, 0.0))),
                     (0.58, ready, None)],
        "backhand": [(0.0, ready, None), (0.08, bh_back, Vector((-sR * 0.02, -0.02, -0.03))),
                     (0.20, bh_contact, Vector((sR * 0.03, 0.03, -0.02))),
                     (0.38, bh_follow, Vector((sR * 0.02, 0.02, 0.0))),
                     (0.58, ready, None)],
        "lob": [(0.0, ready, None), (0.08, fh_back, Vector((sR * 0.02, -0.02, -0.04))),
                (0.20, lob_contact, Vector((-sR * 0.03, 0.02, -0.05))),
                (0.38, lob_follow, Vector((-sR * 0.02, 0.01, -0.01))),
                (0.58, ready, None)],
        "serve": [(0.0, ready, None), (0.16, sv_toss, Vector((0, 0, -0.01))),
                  (0.34, sv_trophy, Vector((0, -0.02, -0.06))),
                  (0.47, sv_contact, Vector((0, 0.04, 0.05))),
                  (0.66, sv_follow, Vector((0, 0.03, -0.02))),
                  (1.0, ready, None)],
    }


# ── export + fixups ────────────────────────────────────────────────────────
def export_glb(arm, meshes, actions, out):
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = arm
    arm.animation_data.action = actions[0] if actions else None
    has_morph = any(m.data.shape_keys for m in meshes)
    # Bevy's GltfLoader rejects EXT_texture_webp (scenario-3d sources ship
    # webp). Re-encode every texture as PNG so the export is loader-agnostic.
    for img in bpy.data.images:
        try:
            if img.file_format != "PNG":
                img.file_format = "PNG"
        except Exception:
            pass
    if WELD_EXPORT:
        import bmesh
        for m in meshes:
            before = len(m.data.vertices)
            # Source sculpts often arrive with per-face flat normals; the
            # glTF exporter then splits one vertex per corner. Smooth shading
            # lets the welded topology actually shrink the file.
            for poly in m.data.polygons:
                poly.use_smooth = True
            bm = bmesh.new()
            bm.from_mesh(m.data)
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-7)
            bm.to_mesh(m.data)
            bm.free()
            m.data.update()
            log(f"welded export mesh {m.name}: {before} -> {len(m.data.vertices)} verts")
    bpy.ops.export_scene.gltf(
        filepath=out, export_format="GLB", use_selection=True, export_yup=True,
        export_apply=False, export_animations=bool(actions),
        export_animation_mode="ACTIONS", export_anim_single_armature=True,
        export_skins=True, export_morph=has_morph, export_materials="EXPORT",
        export_image_format="AUTO",
    )
    log(f"exported {out} ({os.path.getsize(out) / 1e6:.1f} MB, {len(actions)} clips)")


def strip_anim_suffix(path, arm_name):
    """ACTIONS-mode export names clips '<Action>_<Armature>'; strip the suffix
    so game code sees clean names (Idle, Run, Forehand...)."""
    with open(path, "rb") as f:
        d = bytearray(f.read())
    ln = struct.unpack("<I", d[12:16])[0]
    j = json.loads(d[20:20 + ln])
    suffix = "_" + arm_name
    changed = False
    for a in j.get("animations", []):
        n = a.get("name", "")
        if n.endswith(suffix):
            a["name"] = n[:-len(suffix)]
            changed = True
    if not changed:
        return
    out = json.dumps(j, separators=(",", ":")).encode()
    pad = (-len(out)) % 4
    out += b" " * pad
    new = d[:12] + struct.pack("<I", len(out)) + out + d[20 + ln:]
    struct.pack_into("<I", new, 8, len(new))
    with open(path, "wb") as f:
        f.write(new)
    log(f"stripped '{suffix}' from animation names")


def bevy_fixups(out, arm_name):
    strip_anim_suffix(out, arm_name)
    nd = os.path.expanduser("~/git/neon-district/scripts")
    import subprocess
    for script in ("fix_skin_attrs.py", "normalize_weights.py", "fix_glb_orphans.py"):
        p = os.path.join(nd, script)
        if os.path.exists(p):
            r = subprocess.run([sys.executable, p, out], capture_output=True, text=True)
            if r.returncode != 0:
                log(f"WARN {script}: {r.stderr.strip()[:300]}")
            else:
                log(f"bevy fixup {script}: {r.stdout.strip()[:160]}")


def glb_report(path):
    with open(path, "rb") as f:
        d = f.read()
    ln = struct.unpack("<I", d[12:16])[0]
    j = json.loads(d[20:20 + ln])
    return {
        "animations": [a.get("name") for a in j.get("animations", [])],
        "skins": len(j.get("skins", [])),
        "meshes": len(j.get("meshes", [])),
    }


# ── verification renders ───────────────────────────────────────────────────
def setup_render():
    scene = bpy.context.scene
    # Workbench: proven headless (build-canonical uses it), studio light gives
    # readable form for pose verification without GPU/EGL dependencies.
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.studiolight_rotate_z = 0.6
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "BOTH"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 768
    scene.render.film_transparent = False
    scene.world = bpy.data.worlds.new("bake_world") if not scene.world else scene.world
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.05, 0.06, 0.09, 1)
        bg.inputs[1].default_value = 1.0
    # camera + light rig
    cam_data = bpy.data.cameras.new("bake_cam")
    cam = bpy.data.objects.new("bake_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam
    sun_data = bpy.data.lights.new("bake_sun", "SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("bake_sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(55), 0, math.radians(30))
    fill_data = bpy.data.lights.new("bake_fill", "AREA")
    fill_data.energy = 120.0
    fill_data.size = 3.0
    fill = bpy.data.objects.new("bake_fill", fill_data)
    bpy.context.collection.objects.link(fill)
    fill.location = (2.0, -2.5, 1.6)
    fill.rotation_euler = (math.radians(70), 0, math.radians(140))
    return cam, sun, fill


def frame_model(arm, meshes):
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for m in meshes:
        for v in m.data.vertices:
            p = m.matrix_world @ v.co
            lo = Vector((min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z)))
            hi = Vector((max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z)))
    return lo, hi


def render_pose(cam, lo, hi, path, azimuth_deg):
    center = (lo + hi) / 2
    height = hi.z - lo.z
    dist = height * 2.3
    az = math.radians(azimuth_deg)
    # character faces +Y; front camera sits at +Y looking back
    cam.location = center + Vector((math.sin(az) * dist, math.cos(az) * dist, height * 0.10))
    direction = center + Vector((0, 0, height * 0.02)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 40
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def skeleton_overlay(arm, meshes):
    """Temporary bright cylinders along the ACTUAL joint chains (head -> child
    head), for visual rig checks. VRM rest bones point local-Y up, so drawing
    along local axes would show a forest of vertical sticks instead of a rig."""
    import bmesh
    me = bpy.data.meshes.new("rig_overlay")
    bm = bmesh.new()
    rest, _, _, _ = rest_info(arm)
    ld = rest_limb_dirs(arm)
    children = {b.name: [c.name for c in b.children] for b in arm.data.bones}
    vertical = {"hips", "spine", "chest", "upper_chest", "neck", "head",
                "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"}
    mixamo_chain = {
        "Hips": "Spine", "Spine": "Spine1", "Spine1": "Spine2",
        "Spine2": "Neck", "Neck": "Head",
        "LeftShoulder": "LeftArm", "LeftArm": "LeftForeArm",
        "LeftForeArm": "LeftHand", "RightShoulder": "RightArm",
        "RightArm": "RightForeArm", "RightForeArm": "RightHand",
        "LeftUpLeg": "LeftLeg", "LeftLeg": "LeftFoot", "LeftFoot": "LeftToeBase",
        "RightUpLeg": "RightLeg", "RightLeg": "RightFoot", "RightFoot": "RightToeBase",
    }
    for name, mat in rest.items():
        h = mat.to_translation()
        kids = children[name]
        chain_kid = None
        for k in kids:
            if k in vertical and name in vertical:
                chain_kid = k
                break
            if mixamo_chain.get(name) == k:
                chain_kid = k
                break
            if k.split(".")[0] == name.split(".")[0] or (name.startswith("upper") and k.startswith("lower")) \
               or (name in ("spine", "chest", "upper_chest") and k in ("chest", "upper_chest", "neck")) \
               or (name == "neck" and k == "head") or (name.startswith("hand") and "proximal" in k) \
               or (name.startswith("foot") and k.startswith("toes")):
                chain_kid = k
                break
        if chain_kid:
            t = rest[chain_kid].to_translation()
        else:
            t = h + ld[name] * 0.05
        seg = t - h
        if seg.length < 1e-5:
            continue
        r = 0.006
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=6,
                                    radius1=r, radius2=r, depth=seg.length)
        verts = ret["verts"]
        mid = (h + t) / 2
        quat = seg.to_track_quat("Z", "Y")
        mw = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
        for v in verts:
            v.co = mw @ v.co
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("rig_overlay", me)
    bpy.context.collection.objects.link(ob)
    mat = bpy.data.materials.new("rig_overlay_mat")
    # Workbench renders the viewport diffuse_color, not the shader nodes
    mat.diffuse_color = (1.0, 0.12, 0.08, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (1.0, 0.15, 0.1, 1)
        bsdf.inputs["Emission Color"].default_value = (1.0, 0.15, 0.1, 1)
        bsdf.inputs["Emission Strength"].default_value = 2.0
    ob.data.materials.append(mat)
    return ob


def main():
    if not MODEL or not OUT:
        print(__doc__)
        sys.exit(2)
    # start from an empty scene: the default startup Cube would otherwise sit
    # around the character and occlude every verification render
    bpy.ops.wm.read_factory_settings(use_empty=True)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    arm, meshes, all_objs = import_model(MODEL)
    # drop zero-area faces inherited from source sculptures/imports so the
    # validator's "no degenerate tris" gate holds for every pipeline output
    import bmesh
    dropped = 0
    for ob in meshes:
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        # triangulate first: a nonzero-area quad with collinear verts splits into
        # a zero-area tri on export, which a face-area check alone would miss.
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bad = [f for f in bm.faces if f.calc_area() <= 1e-10]
        if bad:
            bmesh.ops.delete(bm, geom=bad, context="FACES")
            dropped += len(bad)
        bm.to_mesh(ob.data)
        ob.data.update()
        bm.free()
    if dropped:
        log(f"cleanup: removed {dropped} degenerate face(s)")
    # optional triangle budget for browser-friendly assets: decimate AFTER
    # skinning (collapse preserves vertex groups). Skipped on meshes with
    # shape keys — Blender refuses modifier application there.
    max_tris = int(arg("--max-tris", 0) or 0)
    if max_tris > 0:
        for ob in meshes:
            tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
            if tris <= max_tris:
                continue
            if ob.data.shape_keys:
                # --max-tris is the opt-in browser/game budget: expression
                # morphs (unused by the games) are dropped so the mesh can
                # be decimated. Expression-critical outputs skip --max-tris.
                log(f"decimate: clearing {len(ob.data.shape_keys.key_blocks)} shape keys on {ob.name}")
                ob.shape_key_clear()
            mod = ob.modifiers.new("auto_rig_decimate", "DECIMATE")
            mod.ratio = max_tris / tris
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.modifier_apply(modifier=mod.name)
            now = sum(len(p.vertices) - 2 for p in ob.data.polygons)
            log(f"decimated {ob.name}: {tris} -> {now} tris")
    if arg("--mixamo-names", False):
        to_mixamo_names(arm, meshes)
    m, inv = bone_map(arm)
    log(f"rig: {len(arm.data.bones)} bones, mapped {len(m)} to Mixamo names")
    missing = [k for k in ("Hips", "Spine", "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg", "Head") if k not in inv]
    if missing:
        raise RuntimeError(f"rig missing essential Mixamo mappings: {missing}")
    sides = measure_sides(arm)
    log(f"measured side signs: {sides}")
    # print rest arm directions so pose authoring can be audited
    rest, _, _, _ = rest_info(arm)
    ld = rest_limb_dirs(arm)
    for b in ("upper_arm.L", "upper_arm.R", "upper_leg.L", "head"):
        if b in rest:
            d = rest[b].to_3x3() @ Vector((0, 1, 0))
            log(f"rest dir {b}: localY=({d.x:.2f}, {d.y:.2f}, {d.z:.2f}) limb=({ld[b].x:.2f}, {ld[b].y:.2f}, {ld[b].z:.2f}) head={rest[b].to_translation()}")

    actions = []
    lib = tennis_poses(sides)
    for clip in CLIPS:
        if clip in MIXAMO_SOURCES:
            src = os.path.join(MIXAMO_DIR, MIXAMO_SOURCES[clip])
            if not os.path.exists(src):
                log(f"SKIP {clip}: missing {src}")
                continue
            actions.append(retarget_mixamo(arm, clip.capitalize(), src, inv))
        elif clip in lib:
            spec = lib[clip]
            if isinstance(spec, dict):
                # looping stance: subtle sway between two near-identical keys
                sway = dict(spec)
                sway["chest"] = ((0, 0, 1), -0.04)
                sway["head"] = ((0, 0, 1), 0.09)
                crouch = Vector((0, 0, -0.045))
                actions.append(authored_action(arm, clip.capitalize(),
                                               [(0.0, spec, crouch), (0.8, sway, crouch + Vector((0, 0, 0.008))), (1.6, spec, crouch)],
                                               sides, loop=True))
            else:
                keys = spec
                if clip in ("forehand", "backhand", "lob"):
                    # knees stay loaded through the stroke: add a base crouch
                    keys = [(t, p, (off or Vector((0, 0, 0))) + Vector((0, 0, -0.025)))
                            for t, p, off in keys]
                actions.append(authored_action(arm, clip.capitalize(), keys, sides))
        else:
            log(f"SKIP unknown clip {clip}")

    if not actions:
        raise RuntimeError("no clips produced")
    # Evaluate every clip against the model-independent motion contracts and
    # write a report next to the GLB. Diagnostics are classes of problems
    # (foot contact, contralateral coupling, elbow range, symmetry), not
    # per-model eyeballing.
    import motion_contracts
    contract_report = motion_contracts.evaluate_all(arm, actions, os.path.basename(OUT))
    contract_path = OUT + ".contracts.json"
    motion_contracts.write_report(contract_report, contract_path)
    log("motion contracts:\n" + motion_contracts.summary(contract_report))
    log(f"contracts report: {contract_path}")
    export_glb(arm, meshes, actions, OUT)
    bevy_fixups(OUT, arm.name)
    log(f"final: {glb_report(OUT)}")

    if RENDER_DIR and not NO_RENDER:
        os.makedirs(RENDER_DIR, exist_ok=True)
        cam, sun, fill = setup_render()
        lo, hi = frame_model(arm, meshes)
        # rest + skeleton overlay (clear the action so the pose is truly rest)
        arm.animation_data.action = None
        reset_pose(arm)
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        overlay = skeleton_overlay(arm, meshes)
        render_pose(cam, lo, hi, os.path.join(RENDER_DIR, "rest_skeleton_front.png"), 0)
        render_pose(cam, lo, hi, os.path.join(RENDER_DIR, "rest_skeleton_side.png"), 90)
        bpy.data.objects.remove(overlay, do_unlink=True)
        render_pose(cam, lo, hi, os.path.join(RENDER_DIR, "rest_front.png"), 0)
        # per-clip key frames
        for act in actions:
            arm.animation_data.action = act
            start, end = act.frame_range
            for label, f in (("start", start), ("mid", (start + end) / 2), ("end", end)):
                bpy.context.scene.frame_set(int(f))
                bpy.context.view_layer.update()
                render_pose(cam, lo, hi, os.path.join(RENDER_DIR, f"{act.name}_{label}_front.png"), 0)
                if label == "mid":
                    render_pose(cam, lo, hi, os.path.join(RENDER_DIR, f"{act.name}_{label}_side.png"), 90)
        log(f"renders in {RENDER_DIR}")
    log("BAKE DONE")


if __name__ == "__main__":
    main()
