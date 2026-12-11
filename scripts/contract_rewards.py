#!/usr/bin/env python3
"""contract_rewards.py — turn contract reports into per-trace reward signals.

The trace corpus (traces/traces.jsonl) records one CAPTURE per pipeline run:
a stage argv and a validation outcome. The contract reports live alongside
the rigged GLBs (assets/rigged/<name>.glb.contracts.json). This module joins
the two so the orchestration model gets an objective, cheap-to-compute signal:

  * per-trace contract score (fails, warns, severity)
  * per-trace pass/fail against the contracts
  * aggregate stats by outcome (completed vs failed) and archetype

A trace whose final artifact has fewer contract violations is a better trace.
This is deliberately a measurement tool, not a training-target format — the
target format is still awaiting the user's call (see docs/trace-corpus-to-
dataset-design.md).

Usage:
    python3 scripts/contract_rewards.py [--traces traces/traces.jsonl] [--rigged-dir assets/rigged] [--out report.json]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _auto_rig_name(trace):
    for s in trace.get("stages", []):
        if s.get("stage") == "auto_rig":
            argv = s.get("argv") or []
            if "--name" in argv:
                i = argv.index("--name")
                return argv[i + 1] if i + 1 < len(argv) else None
    return None


def _contract_score(report):
    """Per-trace objective score from a contracts report."""
    clips = report.get("clips", [])
    fails = warns = skips = 0
    per_clip = []
    for clip in clips:
        clip_fail = clip_warn = 0
        for f in clip.get("findings", []):
            st = f.get("status")
            if st == "fail":
                clip_fail += 1
                fails += 1
            elif st == "warn":
                clip_warn += 1
                warns += 1
            elif st == "skip":
                skips += 1
        per_clip.append({"clip": clip.get("clip"), "fails": clip_fail, "warns": clip_warn})
    # severity: fail = 1.0 each, warn = 0.25 each, skip = 0
    severity = fails * 1.0 + warns * 0.25
    # a rate-like measure: fails dominate; warns are cheap noise
    penalty = fails + 0.25 * warns
    # pass means: no fails AND no more than 2 warns (mild passes count)
    passing = fails == 0 and warns <= 2
    return {"fails": fails, "warns": warns, "skips": skips,
            "severity": round(severity, 3),
            "penalty": round(penalty, 3),
            "passing": passing,
            "clips": per_clip}


def load_traces(path):
    traces = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                traces.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return traces


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", default=os.path.join(ROOT, "traces", "traces.jsonl"))
    ap.add_argument("--rigged-dir", default=os.path.join(ROOT, "assets", "rigged"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--heldout-only", action="store_true", help="only traces with outcome=failed")
    args = ap.parse_args()

    traces = load_traces(args.traces)

    per_trace = []
    matched = 0
    missing = 0
    for t in traces:
        name = _auto_rig_name(t)
        if not name:
            per_trace.append({"trace_id": t.get("trace_id"), "name": None,
                              "outcome": t.get("outcome"), "note": "no auto_rig --name"})
            continue
        report_path = os.path.join(args.rigged_dir, name + ".glb.contracts.json")
        if not os.path.exists(report_path):
            missing += 1
            per_trace.append({"trace_id": t.get("trace_id"), "name": name,
                              "outcome": t.get("outcome"), "note": "no contracts report"})
            continue
        with open(report_path) as f:
            try:
                rep = json.load(f)
            except json.JSONDecodeError as e:
                per_trace.append({"trace_id": t.get("trace_id"), "name": name,
                                  "outcome": t.get("outcome"), "note": "bad report: %s" % e})
                continue
        score = _contract_score(rep)
        arch = rep.get("rig_archetype") or {}
        per_trace.append({
            "trace_id": t.get("trace_id"),
            "name": name,
            "outcome": t.get("outcome"),
            "source": t.get("source"),
            "archetype": arch.get("archetype"),
            "fails": score["fails"],
            "warns": score["warns"],
            "skips": score["skips"],
            "severity": score["severity"],
            "penalty": score["penalty"],
            "passing": score["passing"],
            "per_clip": score["clips"],
        })
        matched += 1

    if args.heldout_only:
        per_trace = [p for p in per_trace if p.get("outcome") != "completed"]

    # aggregate
    by_outcome = {}
    for p in per_trace:
        outcome = p.get("outcome") or "unknown"
        by_outcome.setdefault(outcome, {"count": 0, "passing": 0, "fails": 0, "warns": 0, "severity": 0.0})
        d = by_outcome[outcome]
        d["count"] += 1
        if p.get("passing"):
            d["passing"] += 1
        d["fails"] += p.get("fails", 0)
        d["warns"] += p.get("warns", 0)
        d["severity"] += p.get("severity", 0.0)

    by_archetype = {}
    for p in per_trace:
        arch = p.get("archetype") or "unknown"
        by_archetype.setdefault(arch, {"count": 0, "passing": 0, "severity": 0.0})
        d = by_archetype[arch]
        d["count"] += 1
        if p.get("passing"):
            d["passing"] += 1
        d["severity"] += p.get("severity", 0.0)

    report = {
        "traces": per_trace,
        "matched": matched,
        "missing": missing,
        "by_outcome": by_outcome,
        "by_archetype": by_archetype,
        "summary": {
            "traces_total": len(per_trace),
            "traces_with_report": matched,
            "traces_missing_report": missing,
            "passing_traces": sum(1 for p in per_trace if p.get("passing")),
            "failing_traces": sum(1 for p in per_trace if p.get("fails")),
            "mean_severity": (sum(p.get("severity", 0) for p in per_trace) / matched) if matched else None,
        },
    }

    print("contract rewards: %d traces, %d with report, %d missing" % (
        len(per_trace), matched, missing))
    for outcome, d in by_outcome.items():
        print("  %-12s n=%d  passing=%d  fails=%d  warns=%d  mean_severity=%.2f" % (
            outcome, d["count"], d["passing"], d["fails"], d["warns"], d["severity"] / max(1, d["count"])))
    for arch, d in by_archetype.items():
        print("  archetype %-12s n=%d  passing=%d  mean_severity=%.2f" % (
            arch, d["count"], d["passing"], d["severity"] / max(1, d["count"])))
    print()
    for p in per_trace:
        if p.get("name") and p.get("fails") is not None:
            print("  %-24s %-12s f=%d w=%d pass=%s sev=%.2f" % (
                p.get("trace_id"), p.get("outcome"), p["fails"], p["warns"],
                "Y" if p["passing"] else "N", p["severity"]))
        else:
            print("  %-24s %-12s %s" % (p.get("trace_id"), p.get("outcome"), p.get("note")))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("\nreport:", args.out)


if __name__ == "__main__":
    main()
