#!/usr/bin/env python3
"""trace_gen.py — capture pipeline runs as fine-tuning traces (JSONL).

Wraps the rigging pipeline stages (auto_rig, face_qa, ht_gate, refine_verify),
records exact argv/exit/duration plus parsed metrics and QA verdicts, and
appends one JSONL record per asset run. See docs/trace-gen-design.md.

Usage:
  python3 scripts/trace_gen.py --asset assets/samples/cyborg.vrm --name cyborg
  python3 scripts/trace_gen.py --asset ... --dry-run        # plan only
  python3 scripts/trace_gen.py --asset ... --stages auto_rig,face_qa

Stage wiring (reconciled 2026-11-25 with what the stages actually consume —
vrm_pipeline.py is the reference chain):
  image_qa         stage-0 guard on the SOURCE STILL (--image): sharpness
                   (Laplacian variance, floor 25.0 calibrated on man/man3),
                   resolution >=512, full-body figure framing, exposure —
                   catches soft/washed-out generations BEFORE the image->3D
                   GPU run (docs/rigging-automation-recommendations.md rules)
  auto_rig         --model <asset> --name <name> [--remesh N]
                   → assets/rigged/<name>.glb + <name>-report/-validate.json
                   + renders/<name>/*.png  (the ONLY non-VRM consumer)
  face_qa          intake QA on the SOURCE VRM — vtuber's Avatar::load
                   (crates/avatar/src/lib.rs) rejects non-VRM GLB, so the
                   rigged .glb output is NOT a valid input here
  finger_audit     mesh-side hand separability audit (RESOLVABLE / PARTIAL /
                   PADDLE per side). Needs an armature: audits the rig
                   auto_rig just produced (assets/rigged/<name>.glb) — or,
                   if auto_rig is not in this run's stage list, the input
                   asset itself when it is already rigged. Never a hard gate
                   (source-image fusion is gated by hand_qa); verdicts feed
                   the failure taxonomy. Place member of QA stages.
  clothing_springs IN.vrm OUT.vrm on the source asset (VRM spring bones)
  ht_gate          gates a head-template graft: needs --graft GRAFT.vrm
                   [--target UNGRAFTED.vrm]; auto_rig produces no graft,
                   so the stage is skipped without it
  refine_verify    BEFORE/AFTER VRM pair: BEFORE = source asset,
                   AFTER = --refined R.vrm; --report is markdown
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VTUBER = os.environ.get("VTUBER", os.path.expanduser(
    "~/git/vtuber-rigging/target/debug/vtuber"))
RIGGED = os.path.join(ROOT, "assets", "rigged")
# Seed assets (and their relatives) live in the VTuber app repo; this repo
# consumes them but does not own the multi-GB VRMs. --asset paths are
# resolved against the pipeline first, then VTUBER_REPO (default: sibling
# vtuber-rigging), and the original path is recorded verbatim in the trace.
VTUBER_REPO = os.environ.get("VTUBER_REPO", os.path.expanduser("~/git/vtuber-rigging"))


def resolve_asset(path):
    if os.path.isabs(path):
        return path
    if os.path.exists(path):
        return path
    alt = os.path.join(VTUBER_REPO, path)
    if os.path.exists(alt):
        return alt
    return path  # recording the original (unresolved) path is fine



# QA stages (face_qa/ht_gate/refine_verify/clothing_springs) import numpy+PIL;
# TASK_STATUS gotcha: they need the USER python (vrm_pipeline.py uses the same
# fallback — an agent-shell python without numpy fails with ModuleNotFoundError).
# Probe before trusting it: a host can ship /usr/bin/python3 with a broken
# numpy (mixed install, missing _multiarray_umath — measured 2026-11-29), which
# turns every QA stage into an ImportError exit 1 with no verdict lines.
def _py_with_numpy_pil():
    seen = []
    for py in ("/usr/bin/python3", sys.executable):
        if py in seen:
            continue
        seen.append(py)
        try:
            r = subprocess.run([py, "-c", "import numpy, PIL"],
                               capture_output=True, timeout=60)
            if r.returncode == 0:
                return py
        except Exception:
            pass
    return sys.executable


USER_PY = _py_with_numpy_pil()

# stage name -> callable(argv_builder) ; argv lists are absolute-friendly but
# use repo-relative paths so traces stay portable across hosts.
STAGE_ORDER = ["image_qa", "hand_qa", "auto_rig", "finger_audit", "face_qa",
               "clothing_springs", "ht_gate", "refine_verify"]

# stages whose stderr carries a parseable verdict (real metrics extraction)
QA_STAGES = ("image_qa", "hand_qa", "face_qa", "ht_gate", "finger_audit")


def git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def blender_version():
    for b in ("blender", "blender-4.3.2-linux-x64/blender"):
        try:
            r = subprocess.run([b, "--version"], capture_output=True, text=True, timeout=15)
            m = re.search(r"Blender (\d+\.\d+\.\d+)", r.stdout)
            if m:
                return m.group(1)
        except Exception:
            continue
    return "unknown"


STAGE_TIMEOUTS = {
    "auto_rig": 1800,      # 30 min: weld+remesh+rigify/canonical; a hang guard, not an all-day wait
    "image_qa": 300,
    "hand_qa": 120,
    "face_qa": 600,
    "ht_gate": 900,
    "refine_verify": 600,
    "clothing_springs": 900,
    "finger_audit": 900,
}

BLENDER = os.environ.get("BLENDER", "blender")


def run_stage(stage, argv, cwd=ROOT, timeout=None):
    t0 = time.time()
    if timeout is None:
        timeout = STAGE_TIMEOUTS.get(stage, 600)
    try:
        r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        rec = {"stage": stage, "argv": argv, "exit": r.returncode,
               "duration_s": round(time.time() - t0, 1),
               "stdout_tail": r.stdout[-2000:], "stderr_tail": r.stderr[-2000:]}
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"")
        err = (e.stderr or b"")
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        if isinstance(err, bytes):
            err = err.decode(errors="replace")
        rec = {"stage": stage, "argv": argv, "exit": -9, "timed_out": True,
               "duration_s": round(time.time() - t0, 1),
               "stdout_tail": out[-2000:], "stderr_tail": err[-2000:]}
    return rec


def build_stages(asset, name, stages, image=None, graft=None, target=None,
                 refined=None, remesh=40000, no_weld=False):
    asset = resolve_asset(asset)
    if image:
        image = resolve_asset(image)
    if graft:
        graft = resolve_asset(graft)
    if refined:
        refined = resolve_asset(refined)
    if target:
        target = resolve_asset(target)
    """Return (stage, argv|None, reason) tuples in pipeline order.

    argv=None means the stage cannot run this capture (recorded as a skip,
    never silently dropped). Path conventions match the real consumers:
    - image_qa guards the SOURCE IMAGE before the image->3D run (sharpness,
      resolution, figure framing, exposure — measured thresholds); needs
      --image and is skipped without it.
    - auto_rig writes assets/rigged/<name>.glb (+ -report/-validate.json);
      --remesh reproduces the proven raw-sculpture path (weld/remesh →
      rigify chain → bake) and is ignored by auto_rig for already-rigged
      inputs.
    - face_qa / clothing_springs / ht_gate / refine_verify all consume VRM
      containers (vtuber's Avatar::load bails on plain GLB), so they run on
      the source asset, a graft (--graft) or a refined model (--refined).
    """
    plan = []
    if "image_qa" in stages:
        if image:
            plan.append(("image_qa",
                         [USER_PY, os.path.join(ROOT, "scripts", "image_qa.py"), image],
                         None))
        else:
            plan.append(("image_qa", None,
                         "no --image: image_qa guards the source still before "
                         "image->3D; seed VRM captures have no source image"))
    if "hand_qa" in stages:
        if image:
            plan.append(("hand_qa",
                         [USER_PY, os.path.join(ROOT, "scripts", "hand_qa.py"),
                          image, "--strict"],
                         None))
        else:
            plan.append(("hand_qa", None,
                         "no --image: hand_qa gates the source still's fingers "
                         "(FUSED verdicts fail the capture)"))
    if "auto_rig" in stages:
        argv = [sys.executable, os.path.join(ROOT, "scripts", "auto_rig.py"),
                "--model", asset, "--name", name]
        if remesh > 0:
            argv += ["--remesh", str(remesh)]
        if no_weld:
            argv += ["--no-weld"]
        plan.append(("auto_rig", argv, None))
    if "finger_audit" in stages:
        if "auto_rig" in stages:
            glb = os.path.join(ROOT, "assets", "rigged", f"{name}.glb")
        else:
            glb = asset
        if os.path.isfile(glb):
            plan.append(("finger_audit",
                         [BLENDER, "-b", "--python",
                          os.path.join(ROOT, "scripts", "finger_audit.py"),
                          "--", "--glb", glb],
                         None))
        else:
            plan.append(("finger_audit", None,
                         f"input GLB missing: {glb} (auto_rig output not there "
                         "either — asset not rigged, or rig failed)"))
    if "face_qa" in stages:
        plan.append(("face_qa", [USER_PY, os.path.join(ROOT, "scripts", "face_qa.py"),
                                 asset], None))
    if "clothing_springs" in stages:
        plan.append(("clothing_springs",
                     [USER_PY, os.path.join(ROOT, "scripts", "clothing_springs.py"),
                      asset, os.path.join("assets", "rigged", f"{name}-springs.vrm")],
                     None))
    if "ht_gate" in stages:
        if graft:
            plan.append(("ht_gate",
                         [USER_PY, os.path.join(ROOT, "scripts", "ht_gate.py"),
                          graft, "--target", target or asset], None))
        else:
            plan.append(("ht_gate", None,
                         "no --graft: ht_gate gates a head-template graft "
                         "(GRAFT.vrm --target UNGRAFTED.vrm); auto_rig produces none"))
    if "refine_verify" in stages:
        if refined:
            plan.append(("refine_verify",
                         [USER_PY, os.path.join(ROOT, "scripts", "refine_verify.py"),
                          asset, refined,
                          "--report", os.path.join(RIGGED, f"{name}-refine-report.md")],
                         None))
        else:
            plan.append(("refine_verify", None,
                         "no --refined: refine_verify needs a BEFORE/AFTER VRM pair "
                         "(BEFORE=asset, AFTER=vrm_refine output)"))
    return plan


def parse_metrics(stage, rec):
    """Real metric extraction from each stage's known outputs.

    auto_rig: loads the validate/report JSON artifacts it writes.
    image_qa / face_qa / ht_gate: parse their STDERR verdict lines (all three
    log to stderr; conventions measured on real runs 2026-11-25).
    """
    out = {}
    err = rec.get("stderr_tail", "")
    if stage == "auto_rig":
        for cand in (os.path.join(RIGGED, f"{rec.get('name')}-validate.json"),
                     os.path.join(RIGGED, f"{rec.get('name')}-report.json")):
            if os.path.isfile(cand):
                try:
                    with open(cand) as f:
                        out[cand] = json.load(f)
                except Exception as e:
                    out[cand] = {"parse_error": str(e)}
    elif stage == "image_qa":
        m = re.search(r"IMGQA resolution (\d+)x(\d+)", err)
        if m:
            out["resolution"] = [int(m.group(1)), int(m.group(2))]
        m = re.search(r"IMGQA sharpness lap_var=([\d.]+)", err)
        if m:
            out["lap_var"] = float(m.group(1))
        m = re.search(r"IMGQA figure fig_h=(\d+)% top_margin=([\d.]+)% bot_margin=([\d.]+)%", err)
        if m:
            out["figure"] = {"fig_h_frac": int(m.group(1)) / 100,
                             "top_margin": float(m.group(2)) / 100,
                             "bot_margin": float(m.group(3)) / 100}
        elif "figure gates skipped" in err:
            out["figure"] = "not_separable"
        m = re.search(r"IMGQA exposure luma=([\d.]+) std=([\d.]+)", err)
        if m:
            out["exposure"] = {"luma": float(m.group(1)), "std": float(m.group(2))}
        out["fails"] = re.findall(r"IMGQA FAIL ([a-z_]+)", err)
    elif stage == "hand_qa":
        for side in ("left", "right"):
            m = re.search(r"HANDQA %s runs=(\d+) gaps=(\[[^\]]*\]) "
                          r"min_gap=(\S+) VERDICT=(SEPARATED|FUSED)" % side, err)
            if m:
                out[side] = {"runs": int(m.group(1)),
                             "min_gap": None if m.group(3) == "None"
                             else float(m.group(3)),
                             "verdict": m.group(4).lower()}
        m = re.search(r"HANDQA VERDICT=(FUSED|SEPARATED|UNCERTAIN)", err)
        if m:
            out["verdict"] = m.group(1).lower()
        elif any(isinstance(v, dict) and v.get("verdict") == "fused"
                 for v in out.values()):
            # --strict exits before the overall VERDICT line when fused
            out["verdict"] = "fused"
        else:
            out["verdict"] = f"exit_{rec.get('exit')}"
        if rec.get("exit") != 0:
            out["fails"] = ["fused_hand"]
    elif stage == "face_qa":
        m = re.search(r"eyes (FOUND|MISSING)(?: \(rows (\d+)\.\.(\d+)\))?", err)
        if m:
            out["eyes"] = m.group(1).lower()
            if m.group(2):
                out["eye_rows"] = [int(m.group(2)), int(m.group(3))]
        m = re.search(r"mouth band rows (\d+)\.\.(\d+): (\{[^}]*\})", err)
        if m:
            try:
                out["mouth_band"] = json.loads(m.group(3).replace("'", '"'))
            except Exception:
                out["mouth_band"] = m.group(3)
        m = re.search(r"mouth texture: (PAINTED|BLANK SKIN)", err)
        if m:
            out["mouth"] = m.group(1).lower().replace(" ", "_")
        out["verdict"] = {0: "pass", 3: "no_mouth", 4: "no_eyes",
                          2: "render_failed"}.get(rec.get("exit"), f"exit_{rec.get('exit')}")
    elif stage == "ht_gate":
        for tag in ("blink", "joy", "a"):
            m = re.search(r"GATE expr %s: (\d+) px diff" % tag, err)
            if m:
                out[f"expr_{tag}_px"] = int(m.group(1))
        m = re.search(r"GATE tone:.*\(max off (\d+)%\)", err)
        if m:
            out["tone_off_pct"] = int(m.group(1))
        out["fails"] = [l.split("GATE FAIL ", 1)[1]
                        for l in err.splitlines() if l.startswith("GATE FAIL ")]
        out["pass"] = "HT-GATE PASS" in err
    elif stage == "finger_audit":
        for line in err.splitlines() + (rec.get("stdout_tail", "") or "").splitlines():
            if line.startswith("@@JSON@@"):
                try:
                    out = json.loads(line[len("@@JSON@@"):])
                except Exception as e:
                    out = {"parse_error": str(e)}
                break
        m = re.search(r"finger_audit VERDICT=(RESOLVABLE|PARTIAL|PADDLE)", err)
        if m:
            out["verdict"] = m.group(1).lower()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asset", required=True)
    ap.add_argument("--image", default=None,
                    help="source still for the image_qa stage-0 guard "
                         "(sharpness/resolution/figure/exposure gates)")
    ap.add_argument("--name", required=True, help="short name; auto_rig outputs land in assets/rigged/<name>*")
    ap.add_argument("--out", default=os.path.join(ROOT, "traces", "traces.jsonl"))
    ap.add_argument("--stages", default="image_qa,auto_rig,face_qa",
                    help="subset of " + str(STAGE_ORDER) + "; image_qa needs "
                         "--image, ht_gate needs --graft, refine_verify needs "
                         "--refined (else skipped)")
    ap.add_argument("--graft", default=None,
                    help="head-graft VRM for the ht_gate stage")
    ap.add_argument("--target", default=None,
                    help="ungrafted model for ht_gate's tone gate (default: --asset)")
    ap.add_argument("--refined", default=None,
                    help="refined VRM (AFTER) for the refine_verify stage (BEFORE=asset)")
    ap.add_argument("--remesh", type=int, default=40000,
                    help="auto_rig --remesh quad target for raw sculptures "
                         "(0=off; ignored by auto_rig for already-rigged inputs)")
    ap.add_argument("--no-weld", action="store_true",
                    help="pass --no-weld to auto_rig (skip the weld preprocessing "
                         "step — useful when the weld mis-inflates the mesh)")
    ap.add_argument("--source", default="seed", choices=["seed", "anymate-test", "anymate-train"])
    ap.add_argument("--repair-of", default=None,
                    help="trace_id being repaired: appends a repair entry + this "
                         "pass's stages to THAT record instead of a new one")
    ap.add_argument("--observation", default=None,
                    help="what the previous pass showed (for --repair-of)")
    ap.add_argument("--action", default=None,
                    help="the repair applied (for --repair-of)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGE_ORDER]
    if unknown:
        sys.exit(f"unknown stages: {unknown} (valid: {STAGE_ORDER})")

    trace_id = f"{args.name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%MZ')}"
    plan = build_stages(args.asset, args.name, stages, image=args.image,
                        graft=args.graft, target=args.target,
                        refined=args.refined, remesh=args.remesh,
                        no_weld=args.no_weld)

    record = {
        "trace_id": trace_id,
        "asset": args.asset,
        "source": args.source,
        "dry_run": args.dry_run,
        "env": {"git_sha": git_sha(), "blender": blender_version(),
                "vtuber_mtime": os.path.getmtime(VTUBER) if os.path.isfile(VTUBER) else None},
        "stages": [],
        "validation": {},
        "outcome": "planned" if args.dry_run else "unknown",
        "failure_classes": [],
        "repair": [],
    }

    if args.dry_run:
        record["stages"] = [{"stage": s, "argv": a} if a is not None
                            else {"stage": s, "skipped": why}
                            for s, a, why in plan]
        print(json.dumps(record, indent=2)[:1500])
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[dry-run] plan appended to {args.out}")
        return

    if not any(a is not None for _, a, _ in plan):
        skipped = "; ".join(f"{s}: {why}" for s, a, why in plan if a is None)
        sys.exit(f"[{trace_id}] nothing to run ({skipped})")

    repair_entry = None
    if args.repair_of:
        assert args.observation and args.action, \
            "--repair-of needs --observation and --action"
        with open(args.out) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        match = [r for r in lines if r.get("trace_id") == args.repair_of]
        if not match:
            sys.exit(f"[{trace_id}] --repair-of: no record {args.repair_of} in {args.out}")
        record = match[0]
        repair_entry = {"pass": len(record.get("repair", [])) + 1,
                        "observation": args.observation,
                        "action": args.action}
        record.setdefault("repair", []).append(repair_entry)
        print(f"[{args.repair_of}] repair pass {repair_entry['pass']}: {args.action}",
              flush=True)

    # The hand_qa gate is hard: a FUSED verdict means the source image's
    # fingers are not separable, so the generated mesh will have paddle hands
    # no matter how the rig maps motion (measured all round on pixal3d).
    # Stop the capture here instead of spending rig/bake time on it.
    gate_failed = None
    for stage, argv, why in plan:
        if argv is None:
            record["stages"].append({"stage": stage, "skipped": why,
                                     **({"pass": repair_entry["pass"]}
                                        if repair_entry else {})})
            print(f"[{trace_id}] skipped {stage}: {why}", flush=True)
            continue
        if gate_failed is not None:
            reason = f"hand_qa gate failed: {gate_failed}"
            record["stages"].append({"stage": stage, "skipped": reason,
                                     **({"pass": repair_entry["pass"]}
                                        if repair_entry else {})})
            print(f"[{trace_id}] skipped {stage}: {reason}", flush=True)
            continue
        print(f"[{trace_id}] running {stage} ...", flush=True)
        rec = run_stage(stage, argv)
        rec["name"] = args.name
        rec["metrics"] = parse_metrics(stage, rec)
        if repair_entry:
            rec["pass"] = repair_entry["pass"]
        record["stages"].append(rec)
        if stage in QA_STAGES:
            record["validation"][stage] = {"pass": rec["exit"] == 0,
                                           "metrics": rec["metrics"]}
        print(f"[{trace_id}] {stage} exit={rec['exit']} in {rec['duration_s']}s", flush=True)
        if stage == "hand_qa" and rec["exit"] != 0:
            gate_failed = ("fingers fused in the source image — regenerate "
                           "with splayed fingers before image->3D")

    # outcome = FINAL state after repairs: the last pass's stages decide
    # (earlier passes' failures stay in stages[] as history)
    executed_all = [s for s in record["stages"] if "exit" in s]
    if repair_entry:
        executed = [s for s in executed_all
                    if s.get("pass", 0) == repair_entry["pass"]]
    else:
        executed = executed_all
    record["outcome"] = ("failed" if any(s["exit"] != 0 for s in executed)
                         else "completed")

    # failure classes per docs/trace-gen-design.md
    qa = record["validation"]
    record["failure_classes"] = []
    if qa.get("image_qa", {}).get("pass") is False:
        record["failure_classes"].append("image_quality")
    if qa.get("hand_qa", {}).get("pass") is False:
        record["failure_classes"].append("fused_hands")
    if qa.get("face_qa", {}).get("metrics", {}).get("verdict") in ("no_mouth", "no_eyes"):
        record["failure_classes"].append("facial_detail")
    if qa.get("ht_gate", {}).get("pass") is False:
        record["failure_classes"].append("head_motion")
    for s in record["stages"]:
        if s.get("stage") == "auto_rig" and "exit" in s and s["exit"] != 0:
            record["failure_classes"].append("bone_fit_fail")
        elif s.get("stage") == "finger_audit":
            fa = s.get("metrics", {}) or {}
            v = str(fa.get("verdict", "")).lower()
            if v in ("partial", "paddle"):
                record["failure_classes"].append("hand_tear")
            elif fa.get("exit", s.get("exit")) not in (0, None):
                # armature missing/implausible height = rig could not be audited
                record["failure_classes"].append("bone_fit_fail")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if repair_entry:
        with open(args.out) as f:
            all_lines = [json.loads(l) for l in f if l.strip()]
        with open(args.out, "w") as f:
            for r in all_lines:
                f.write(json.dumps(r if r.get("trace_id") != record["trace_id"]
                                   else record) + "\n")
        print(f"[{record['trace_id']}] repair pass {repair_entry['pass']} recorded "
              f"(outcome now: {record['outcome']})")
    else:
        with open(args.out, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[{trace_id}] record appended to {args.out}")


if __name__ == "__main__":
    main()
