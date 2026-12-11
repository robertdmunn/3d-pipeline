#!/usr/bin/env python3
"""motion_repairs.py — close the loop from diagnosis to repair.

A contract finding maps to a known-good repair. The repair is keyed to the
rule violation and is itself a bake-time action:

  toe_drop / flat_foot_ratio fail
      "toe-drop": drop foot/toe aims from authored poses — the foot stays at
      its flat rest orientation and the crouch is absorbed by the knees.
      (Authored clips already do this by default; this repair is explicit
      and re-appliable, and cannot fix retargeted clips — those need a
      source rebake.)

  contra_corr / ipsi_corr fail
      "face-arms": force the arms through the 180 deg facing alignment —
      the Mixamo->glTF correction that stops arms from swinging WITH the
      same-side leg (the -0.97 contra_corr symptom).

  knee_L_delta / knee_R_delta fail
      "leg-bind": force the leg start-pose anchor to the source bind pose —
      preserves the absolute joint bend instead of subtracting frame-1
      bend, which hyperextends the knee.

Each repair maps to a CLI flag on bake_clips.py (--repair <id>), so applying
a repair = re-baking with the flag. The pass proposes what to do; --apply
re-bakes the failing clips (the caller supplies the model path, which the
report deliberately does not record — it carries only artifacts, not sources).

Usage:
    blender -b --python scripts/motion_repairs.py -- \
        --report <contracts.json> [--model <source.glb>] [--apply] [--out <plan.json>]
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAKE = os.path.join(ROOT, "scripts", "bake_clips.py")

# rule -> [repairs in priority order]. Repairs are applied in registry order.
REPAIRS = {
    # foot-flat violations
    "toe_drop": ["toe-drop"],
    "flat_foot_ratio": ["toe-drop"],
    # contralateral coupling violations
    "contra_corr": ["face-arms"],
    "ipsi_corr": ["face-arms"],
    # knee hyperextension
    "knee_L_delta": ["leg-bind"],
    "knee_R_delta": ["leg-bind"],
}

REPAIR_INFO = {
    "toe-drop": {
        "id": "toe-drop",
        "title": "Drop foot/toe aims in authored poses",
        "action": "rebake with --repair toe-drop",
        "detail": "foot/toes aims are stripped from authored clips so the toe stays flat and the crouch is absorbed by the knees (already the default in authored_action; the flag makes the repair explicit and re-appliable)",
    },
    "face-arms": {
        "id": "face-arms",
        "title": "Force 180 deg facing alignment for arms",
        "action": "rebake with --repair face-arms",
        "detail": "arms keep the measured facing alignment + the 180 deg Mixamo->glTF correction, so they no longer swing with the same-side leg",
    },
    "leg-bind": {
        "id": "leg-bind",
        "title": "Anchor legs to the source bind pose",
        "action": "rebake with --repair leg-bind",
        "detail": "leg start-pose anchor = bind for the failing clip, preserving absolute joint bend instead of subtracting frame-1 bend",
    },
}

# finding status that trips a repair
TRIP = ("fail", "warn")


def proposal(report):
    """Group findings by clip and map them to repair actions."""
    plans = []
    for clip in report.get("clips", []):
        actions = []
        seen = set()
        for f in clip.get("findings", []):
            if f.get("status") not in TRIP:
                continue
            repairs = REPAIRS.get(f.get("rule"), [])
            for rid in repairs:
                if rid in seen:
                    continue
                seen.add(rid)
                actions.append({
                    "clip": clip.get("clip"),
                    "repair": rid,
                    "trigger_rule": f.get("rule"),
                    "trigger_status": f.get("status"),
                    "trigger_detail": f.get("detail"),
                    "frame": f.get("frame"),
                    **REPAIR_INFO[rid],
                })
        if actions:
            plans.append({"clip": clip.get("clip"), "actions": actions})
    return plans


def rebake_command(model, clip, out_dir, repair_ids, name=None):
    """Exact re-bake command for one clip with the repair flags set.

    Output lands in a fresh <name>-repaired.glb so an applied repair never
    overwrites the original deliverable.
    """
    ids = ",".join(sorted(set(repair_ids)))
    slug = clip.split("_")[0].lower() + "-" + "-".join(sorted(set(repair_ids)))
    mname = (name or os.path.splitext(os.path.basename(model))[0]) + "-" + slug
    args = [
        "python3", os.path.join(ROOT, "scripts", "auto_rig.py"),
        "--model", model,
        "--name", mname,
        # full clip set: a partial rebake fails the validator (missing clips)
        "--clips", "idle,walk,run,ready,forehand,backhand,lob,serve",
        "--no-render",
        "--repair", ids,
    ]
    out = os.path.join(out_dir, "%s.glb" % mname)
    return args, out


def render_text(plans):
    if not plans:
        return "no findings with a known repair"
    lines = []
    for p in plans:
        for a in p["actions"]:
            lines.append("[%s] %s" % (a["repair"], a["title"]))
            lines.append("    clip=%s  rule=%s (%s)  frame=%s" % (
                a["clip"], a["trigger_rule"], a["trigger_status"], a.get("frame")))
            lines.append("    %s" % a["detail"])
    return "\n".join(lines)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

    def arg(name, default=None):
        if name in argv:
            i = argv.index(name)
            return argv[i + 1] if i + 1 < len(argv) else True
        return default

    report_path = arg("--report")
    if not report_path:
        print(__doc__)
        sys.exit(2)
    model = arg("--model")
    apply_ = bool(arg("--apply", False))
    only_clip = arg("--clip", None)
    out_plan = arg("--out", None) or report_path + ".repair-plan.json"

    with open(report_path) as f:
        report = json.load(f)
    plans = proposal(report)
    if only_clip:
        plans = [p for p in plans if p["clip"] == only_clip]

    print(render_text(plans))

    plan = {
        "report": report_path,
        "model": model,
        "actions": [a for p in plans for a in p["actions"]],
    }
    with open(out_plan, "w") as f:
        json.dump(plan, f, indent=1)

    if not plans:
        print("repair plan:", out_plan)
        return

    if not model:
        print("\n--apply needs --model <source asset> (the report carries artifacts, not sources).")
        print("To apply:")
        for p in plans:
            for a in p["actions"]:
                bake_clip = a["clip"].split("_")[0].lower()
                print("  blender -b --python scripts/bake_clips.py -- --model <MODEL> --clips %s --repair %s" % (
                    bake_clip, a["repair"]))
        print("repair plan:", out_plan)
        return

    # --apply: re-run the pipeline stage for the failing clip(s) with the repair flags.
    root_out = os.path.join(ROOT, "assets", "rigged")
    for p in plans:
        clip = p["clip"]
        repair_ids = sorted({a["repair"] for a in p["actions"]})
        args, out = rebake_command(model, clip, root_out, repair_ids)
        print("\n--apply: %s" % " ".join(args))
        if apply_:
            env = dict(os.environ)
            rc = subprocess.call(args, env=env)
            print("rebake exit:", rc, "->", out)
        else:
            print("(dry-run of rebake — pass --apply to run)")

    with open(out_plan, "a") as f:
        pass  # plan already written
    print("\nrepair plan:", out_plan)


if __name__ == "__main__":
    main()
