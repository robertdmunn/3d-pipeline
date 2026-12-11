# Trace corpus -> dataset design (proposal)

Not yet implemented — this is the planning note. Awaiting the user's call on
(a) target format and (b) eval. Do NOT implement until those are decided.

## The corpus records (traces/traces.jsonl)

One record per trace: trace_id, asset, source, dry_run, env, stages[],
validation{}, outcome, failure_classes[], repair[].

## The corpus cannot be trained as-is

Each record is a CAPTURED pass of the pipeline (argv, exit, duration, metrics,
artifacts). Training target must be DECISION/ACTION — the orchestrator should
not inherit whatever the record already contains; it should decide and be
scored against what actually happened.

## Proposed target format (to be decided)

One example per (trace, pass). Drei flavours:

A. Decision-per-stage: instruction = asset + prior stages' results (pass N),
   output = the NEXT stage's action/argv, consistent with stage order.
   Example (pass 0, raw sculpture):
     user: "assets/anymate/anymate_2434.glb (raw sculpture, 878 verts).
           image_qa skipped (no source image). auto_rig OK.
           face_qa: eyes MISSING (renderer empty). What is the right next action?"
     assistant: "do not re-run auto_rig; retry the renderer with the corrected aim
                 (vtuber --closeup) — the auto_rig artifact is valid."
   -> teaches critique-repair as a staged decision flow.

B. Full pipeline plan: user = raw asset + goal; assistant = the planned stage
   sequence (image_qa -> auto_rig -> face_qa -> ht_gate -> repair), then the
   actual repair outcome.

C. Failure-class classification: user = asset + stage results; assistant =
   the failure classes present (image_quality | head_motion | facial_detail |
   gaps) + the repair to apply.

## Eval proposal

Held-out asset subset (never trained on) through the planner; compare:
  - trace-level score (same chunked-CE NLL as Run5? no — too weak for decisions)
  - decision-level accuracy (does the planner emit the correct next action per
    failure class)

## Open questions

1. Format A/B/C (see above).
2. What does the model NOT know at inference time (only the record is
   input? does the user pass a previous pass?)?
3. Can the trace corpus be re-labeled for histories that failed (when e.g.
   auto_rig failed but the repair could have recovered)?
4. Is the Spark box the right TRAINING machine, or does the user also want the
   billion-dollar architecture decision (different model, higher LORA rank,
   bigger batch)?
