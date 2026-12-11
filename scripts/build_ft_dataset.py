#!/usr/bin/env python3
"""build_ft_dataset.py — read traces/traces.jsonl and emit a chat-style
supervised fine-tuning corpus (format A: one example per trace, decision of
the next action) + held-out eval split.

Usage:
  python3 scripts/build_ft_dataset.py [--traces traces/traces.jsonl]
      [--out-dir .] [--holdout-frac 0.2]

Output:
  <out-dir>/ft-orchestrator.jsonl          training examples (non-held-out)
  <out-dir>/ft-orchestrator-eval.jsonl     held-out eval examples
  <out-dir>/ft-orchestrator-stats.json     counts + per-outcome split

Held-out split: sha256(trace_id) % 5 == 0 (20% default) — deterministic,
trace-held-out (not asset-held-out): same asset can appear in both halves
only by accident of independent captures.
"""
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def system_prompt():
    return (
        "You are the pipeline orchestrator for the character-rigging pipeline. "
        "You are given the record of a pipeline run. You decide whether the "
        "pass is acceptable or must be re-run. You always prefer re-running the "
        "failing stage to accepting a broken artifact, and never accept a stage "
        "whose validator did not pass."
    )


def failed_stages(rec):
    return [s for s in rec.get('stages', []) if s.get('exit', 0) != 0]


def acceptance_decision(rec):
    stages = rec.get('stages', [])
    outcome = rec.get('outcome')
    artifact = rec.get('artifact_path') or None
    # artifact path: take the validate path from the last stage's metrics
    art = None
    for s in stages:
        for path in (s.get('metrics') or {}):
            if path.endswith('-validate.json'):
                art = path.replace('-validate.json', '.glb')
    failed = failed_stages(rec)
    validate_pass = False
    for s in stages:
        for path, val in (s.get('metrics') or {}).items():
            if isinstance(val, dict) and val.get('pass') is True:
                validate_pass = True

    if outcome == 'completed' and not failed:
        # Face_qa-only traces produce no artifacts and no validate.json —
        # the face_qa exit code IS the pass/fail gate for those.
        only_face_qa = all(s.get('stage') == 'face_qa' for s in stages) and not failed
        if only_face_qa:
            return (
                "Accept. The face_qa stage passed (exit 0). "
                "No rigged artifact is produced in this pass."
            )
        return (
            "Accept. The pipeline reached a passing artifact: " +
            (art or "the output GLB") + ". "
            "All validators passed and every stage exited 0. "
            "No repair required for this pass."
        )

    stage_names = sorted({s.get('stage') for s in failed})
    missing_classes = rec.get('failure_classes') or []
    if missing_classes:
        cls_hint = " Recorded failure classes: " + ", ".join(missing_classes) + "."
    else:
        cls_hint = " No failure class recorded — treat the failure as unclassified."
    return (
        "Do NOT accept. "
        + ("Failing stage(s): " + ", ".join(stage_names) + "." if stage_names else
           "The pipeline did not complete cleanly.")
        + cls_hint + "\n"
        "Re-run the failing stage with its recorded argv, capture the failure class, "
        "and only then decide whether to proceed. Do not accept the artifact as-is."
    )


def user_message(rec):
    stages = rec.get('stages', [])
    outcome = rec.get('outcome')
    name = rec.get('name') or rec.get('asset', '').split('/')[-1].replace('.glb', '')
    src = rec.get('source', '?')
    lines = [
        "Asset: " + name + " (" + rec.get('asset', '?') + ") — source " + src,
        "trace_id: " + rec.get('trace_id', '?'),
        "outcome: " + str(outcome),
        "stages:",
    ]
    for s in stages:
        if s.get('skipped'):
            lines.append("  - " + str(s.get('stage')) + ": skipped (" + s['skipped'] + ")")
            continue
        exit_v = s.get('exit')
        dur = s.get('duration_s')
        if exit_v is None:
            lines.append("  - " + str(s.get('stage')) + ": skipped/not-run")
            continue
        extra = []
        if dur is not None:
            extra.append(f"{dur:.1f}s")
        lines.append("  - " + str(s.get('stage')) + ": exit " + str(exit_v) + (" (" + ", ".join(extra) + ")" if extra else ""))

    # carry the validate metrics summary — at most one line per trace.
    # Only auto_rig produces a -validate.json metric; face_qa stages carry
    # a `verdict` metric which is already visible in the face_qa exit code.
    validator_line = None
    for s in stages:
        for path, val in (s.get('metrics') or {}).items():
            if not (isinstance(path, str) and path.endswith('-validate.json')):
                continue
            if isinstance(val, dict):
                checks = val.get('checks') or {}
                fails = [k for k, v in checks.items() if isinstance(v, dict) and v.get('ok') is False]
                if fails:
                    validator_line = "validator failures: " + ", ".join(fails)
                elif val.get('failures'):
                    validator_line = "validator failures: " + ", ".join(str(f) for f in val.get('failures'))
                else:
                    validator_line = "validator: pass"
                break
    if validator_line:
        lines.append(validator_line)

    fcs = rec.get('failure_classes')
    if isinstance(fcs, list) and fcs:
        lines.append("failure classes recorded: " + ", ".join(str(f) for f in fcs))

    lines.append(
        "\nDecide: accept this pass or re-run the failing stage? "
        "Reply with the literal decision ('Accept' or 'Do not accept'), then one "
        "sentence of reasoning."
    )
    return "\n".join(lines)


def held_out(trace_id, frac):
    return int(hashlib.sha256(trace_id.encode()).hexdigest(), 16) % 1000 < int(frac * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', default='traces/traces.jsonl')
    ap.add_argument('--out-dir', default='.')
    ap.add_argument('--holdout-frac', type=float, default=0.2)
    ap.add_argument('--failure-upsample', type=int, default=1,
                    help="duplicate failed train examples this many times "
                         "(balance the accept/reject classes in training)")
    args = ap.parse_args()

    traces = []
    with open(args.traces) as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))

    sys.stdout.write(f"read {len(traces)} traces\n")

    train, eval_ = [], []
    for rec in traces:
        tid = rec.get('trace_id', '?')
        example = {
            'messages': [
                {'role': 'system', 'content': system_prompt()},
                {'role': 'user', 'content': user_message(rec)},
                {'role': 'assistant', 'content': acceptance_decision(rec)},
            ],
            'trace_id': tid,
            'source': rec.get('source'),
            'outcome': rec.get('outcome'),
        }
        if held_out(tid, args.holdout_frac):
            eval_.append(example)
        else:
            train.append(example)

    # Balance classes: upsample failed examples so the model sees the
    # 'reject' signal at /accept at a higher rate than natural frequency.
    if args.failure_upsample > 1:
        failed_train = [ex for ex in train if ex['outcome'] != 'completed']
        for _ in range(args.failure_upsample - 1):
            train.extend(failed_train)
        train.sort(key=lambda e: e['trace_id'])  # deterministic order

    out_train = os.path.join(args.out_dir, 'ft-orchestrator.jsonl')
    out_eval = os.path.join(args.out_dir, 'ft-orchestrator-eval.jsonl')
    with open(out_train, 'w') as f:
        for ex in train:
            f.write(json.dumps(ex) + '\n')
    with open(out_eval, 'w') as f:
        for ex in eval_:
            f.write(json.dumps(ex) + '\n')

    stats = {
        'traces_total': len(traces),
        'train': len(train),
        'eval': len(eval_),
        'train_by_outcome': {},
        'eval_by_outcome': {},
        'holdout_frac': args.holdout_frac,
        'seed_source_split': {},
    }
    for ex in train:
        stats['train_by_outcome'][ex['outcome']] = stats['train_by_outcome'].get(ex['outcome'], 0) + 1
    for ex in eval_:
        stats['eval_by_outcome'][ex['outcome']] = stats['eval_by_outcome'].get(ex['outcome'], 0) + 1
    for ex in train:
        stats['seed_source_split'][ex['source']] = stats['seed_source_split'].get(ex['source'], 0) + 1

    with open(os.path.join(args.out_dir, 'ft-orchestrator-stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)

    print('train:', len(train), 'eval:', len(eval_))
    print('stats:', json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
