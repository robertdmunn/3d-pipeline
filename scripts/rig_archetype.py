#!/usr/bin/env python3
"""rig_archetype.py — classify a rig by bone topology and names.

The anymate library is not all humanoids. Applying humanoid contracts to a
quadruped/avian/machine rig produces meaningless warnings (knee rules on a
dog, wing symmetry on a biped). This module is the triage step: it inspects
the armature and returns:

    {"archetype": "humanoid"|"quadruped"|"avian"|"aquatic"|"machine"|"abstract",
     "reason": "...",
     "evidence": {...}}

The classification is heuristic and auditable — `evidence` reports what
matched, so a bad call can be caught by a human rather than drifting past.

`rule_set(archetype)` gives each archetype its own measurable rule set
(same shape as motion_contracts.py rules) so the runner can share code.

Usage (Blender CLI):
    blender -b --python scripts/rig_archetype.py -- --glb <file.glb>

Testable without Blender (names-only heuristic, no parent structure):
    python3 scripts/rig_archetype.py --names Hips,Spine,LeftUpLeg,...
"""
import json
import re
import sys

CLASSES = ("humanoid", "quadruped", "avian", "aquatic", "machine", "abstract")

# ── role detection (substring, order matters) ───────────────────────────────
_ROLE_PATTERNS = [
    ("wheel", r'(wheel|axle|pinion|gear|sprocket|turbine|rotor|piston|motor|roller|bearing)'),
    ("wing",  r'(wing|feather|flap|alula|wingtip|wing_tip)'),
    ("tail",  r'(tail|wag|fluke|fin|flukes|fin_|tailfin|fluked)'),
    ("leg",   r'(leg|thigh|shin|knee|ankle|foot|toe|paw|hoof|shank|calf|calve|tarsus|claw|talon)'),
    ("arm",   r'(forearm|lower_arm|upper_arm|arm|shoulder|hand|wrist|elbow|forepaw|glove)'),
    ("head",  r'(head|skull|jaw|snout|beak|face|head_top|headtop|top_end|head_end|neck_top)'),
    ("spine", r'(spine|torso|trunk|chest|pelvis|hips|body|thorax|neck)'),
]
_COMPILED = [(role, re.compile(pat, re.I)) for role, pat in _ROLE_PATTERNS]

# Side tokens used to group same-limb bones (names-only fallback).
_SIDE_SETS = ('left','right','front','rear','back','lf','rf','hl','hr','fl','fr','bl','br')

def _side_tokens(name):
    """Coarse names-only side extraction (parent-graph mode uses parents)."""
    parts = re.split(r'(?<=[a-z])(?=[A-Z])', name or "")
    words = re.split(r'[^a-zA-Z]+', ' '.join(parts))
    return sorted({w.lower() for w in words if w.lower() in _SIDE_SETS})


def _chain_id(name, parents):
    """Chain identity for one bone with topology info when available,
    otherwise a side-token heuristic from the name."""
    if parents:
        role = bone_role(name)
        root = name
        while True:
            p = parents.get(root)
            if p is None:
                break
            if bone_role(p) != role:
                break
            root = p
        return root
    sides = _side_tokens(name)
    return "/".join(sorted(set(s.lower() for s in sides))) if sides else name


def bone_role(name):
    n = name or ""
    for role, pat in _COMPILED:
        if pat.search(n):
            return role
    return "other"


def classify_from_names(names, parents=None):
    """Classify a bone set from names (parents optional: name -> parent)."""
    names = [n for n in names if n]
    roles = {n: bone_role(n) for n in names}

    chains = {}
    for n in names:
        r = roles[n]
        if r in ("leg", "arm", "wing", "tail"):
            chains.setdefault(r, set()).add(_chain_id(n, parents or None))

    spines = [n for n, r in roles.items() if r == "spine"]
    heads = [n for n, r in roles.items() if r == "head"]
    wheels = [n for n, r in roles.items() if r == "wheel"]

    leg_chains = chains.get("leg", set())
    arm_chains = chains.get("arm", set())
    wing_chains = chains.get("wing", set())
    tail_chains = chains.get("tail", set())

    evidence = {
        "bones": len(names),
        "spine_bones": len(spines),
        "heads": len(heads),
        "wheels": len(wheels),
        "arm_chains": len(arm_chains),
        "wing_chains": len(wing_chains),
        "tail_chains": len(tail_chains),
        "leg_chains": len(leg_chains),
        "has_spine_structure": bool(spines),
    }

    # wheels exist → articulated machine (dominant signal; humanoid rigs
    # do not carry wheel bones)
    if wheels:
        archetype = "machine"
        reason = "wheel bones present (%d)" % len(wheels)
    elif len(leg_chains) >= 3:
        archetype = "quadruped"
        reason = "%d leg chains" % len(leg_chains)
    elif len(leg_chains) == 2:
        if wing_chains:
            archetype = "avian"
            reason = "2 legs + %d wing chain(s)" % len(wing_chains)
        else:
            archetype = "humanoid"
            reason = "2 leg chains" + (" with spine/head" if spines and heads else "")
    elif not leg_chains:
        if tail_chains or wing_chains or spines:
            archetype = "aquatic"
            reason = "no legs; %d tail chain(s), %d wing chain(s), %d spine bone(s)" % (
                len(tail_chains), len(wing_chains), len(spines))
        else:
            archetype = "abstract"
            reason = "no leg/wing/tail/wheel/spine/head structure"
    else:
        archetype = "abstract"
        reason = "only %d leg chain(s); no distinct class fits" % len(leg_chains)

    return {"archetype": archetype, "reason": reason, "evidence": evidence}


def classify(arm):
    """Classify a Blender armature object."""
    parents = {}
    for b in arm.data.bones:
        parents[b.name] = b.parent.name if b.parent else None
    return classify_from_names([b.name for b in arm.data.bones], parents)


# ── per-archetype rule sets ─────────────────────────────────────────────────
RULE_SETS = {
    "humanoid": [],  # humanoid rules stay in motion_contracts.py (per clip kind)
    "quadruped": [
        {"rule": "foot_contact_ratio", "op": "min", "value": 0.15,
         "severity": "warn", "note": "every leg chain reaches the contact plane"},
        {"rule": "gait_sequence", "op": "corr_min", "value": 0.20,
         "severity": "warn", "note": "diagonal or lateral footfall (heuristic on contact-timeline correlation)"},
        {"rule": "spine_collapse", "op": "max", "value": 0.04,
         "severity": "fail", "note": "spine chain deviates from the rest axis by more than 4 cm"},
        {"rule": "tail_inertia", "op": "max", "value": 0.50,
         "severity": "warn", "note": "tail-tip step per sampled frame (fraction of tail length)"},
    ],
    "avian": [
        {"rule": "foot_contact_ratio", "op": "min", "value": 0.15,
         "severity": "warn", "note": "both legs reach the contact plane"},
        {"rule": "wing_symmetry", "op": "max", "value": 0.35,
         "severity": "warn", "note": "left/right wing-lift amplitude difference (fraction of max)"},
        {"rule": "body_pitch_flap_phase", "op": "corr_min", "value": 0.25,
         "severity": "warn", "note": "correlation between spine pitch and mean wing lift over frames"},
    ],
    "machine": [
        {"rule": "joint_deviation", "op": "max", "value": 2.6,
         "severity": "fail", "note": "per-bone rotation deviation from rest (150 deg generic bound)"},
        {"rule": "wheel_sign", "op": "corr_min", "value": 0.0,
         "severity": "warn", "note": "wheel spin direction vs root travel direction (skip if no root translation)"},
    ],
    "aquatic": [
        {"rule": "joint_continuity", "op": "max", "value": 0.05,
         "severity": "fail", "note": "parent/child segment stretch"},
        {"rule": "tail_inertia", "op": "max", "value": 0.50,
         "severity": "warn", "note": "tail-tip step per sampled frame (fraction of tail length)"},
    ],
    "abstract": [
        # generic only: no self-intersection is unmeasurable skeleton-only.
        {"rule": "joint_continuity", "op": "max", "value": 0.05,
         "severity": "fail", "note": "parent/child segment stretch"},
        {"rule": "frame_teleport", "op": "max", "value": 3.5,
         "severity": "fail", "note": "max bone speed (m/s) between sampled frames"},
        {"rule": "joint_deviation", "op": "max", "value": 2.6,
         "severity": "fail", "note": "generic joint limit (150 deg from rest)"},
    ],
}


def rule_set(archetype):
    return list(RULE_SETS.get(archetype, []))


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if "--names" in argv:
        i = argv.index("--names")
        names = argv[i + 1].split(",")
        print(json.dumps(classify_from_names(names), indent=1))
        sys.exit(0)
    glb = None
    if "--glb" in argv:
        i = argv.index("--glb")
        glb = argv[i + 1]
    if not glb:
        print(__doc__)
        sys.exit(2)
    import os
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.expanduser(glb))
    arm = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    if arm is None:
        print("error: no armature found", file=sys.stderr)
        sys.exit(3)
    print(json.dumps(classify(arm), indent=1))
