# Trace Generator Design — LLM-driven rigging refinement

Date: 2026-11-24 · Status: scaffold (`scripts/trace_gen.py`) · Companion to the
Qwen3.8-27B fine-tuning plan (QLoRA on the ROCm box).

## Goal

Fine-tune an orchestrator LLM to drive this rigging pipeline with multi-pass
critique-repair, toward one-shot **text → image → 3D → rigged → motion**. The
LLM is the *conductor*; geometry stays with specialists:

| stage | engine | status |
|---|---|---|
| text → image | external image gen | out of scope for v1 FT |
| image → 3D | TRELLIS / Hunyuan3D-2 class | candidate, not wired |
| **stage-1 guard** | **scripts/image_qa.py** (sharpness/resolution/figure/exposure on the source still — before any GPU spend) | **shipped 2026-11-25** |
| **rig + skin** | **this pipeline** (auto_rig.py → face_qa → ht_gate → clothing_springs → refine_verify) | **the FT target** |
| learned rig predictor | Anymate (pretrained ckpts + Blender UI) / RigAnything (already trialled) | integration candidate |
| motion | Mixamo clips via auto_rig `--clips` (exists) + retargeting | after rig loop closes |
| critique | metric reports + VLM (GLM-5.3-Flash, the Spark box:8890) | glue to build |

## Why fine-tune at all, and why 27B

The pipeline encodes months of hard-won rules (rigidify_head neck-shear fix,
clothing springs, face/hair aggregate dilution). The FT teaches a model to
*apply those rules and notice violations* — a narrow, tool-shaped task where a
27B-class QLoRA on the ROCm box (48 GB) with good traces beats a bigger generalist.
Inkling-2-Mini (5.4B effective active) is capable enough for the role but is a
custom looped-MoE with unproven trainer support — deferred
until the ecosystem ships a training path. Head-motion failures are a first-class
*failure class* in the dataset, not a blocker: the ht_gate thresholds and the
2026-11-22 rigidify_head repair are exactly the repair recipes the traces encode.

## Trace schema (JSONL, one line per record)

```json
{
  "trace_id": "cyborg-20261124T2230Z",
  "asset": "assets/samples/cyborg.vrm",
  "source": "seed|anymate-test|anymate-train",
  "env": {"git_sha": "...", "blender": "4.3.2", "vtuber": "target/debug/vtuber"},
  "stages": [
    {"stage": "auto_rig", "argv": ["--model", "...", "--name", "cyborg"],
     "exit": 0, "duration_s": 312.4,
     "artifacts": ["assets/rigged/cyborg-validate.json"],
     "metrics": {"gaps": 14, "head_weight_cliff": 1.2}}
  ],
  "validation": {
    "face_qa": {"pass": true, "metrics": {}},
    "ht_gate": {"pass": false, "min_blink": 300, "observed_blink": 212,
                 "min_joy": 2000, "observed_joy": 1400}
  },
  "outcome": "needs_repair",
  "failure_classes": ["head_motion", "gaps"],
  "repair": [{"pass": 1, "observation": "ht_gate blink below floor",
               "action": "re-run rigidify_head with widened blockers",
               "argv_delta": {...}}]
}
```

* `stages[]` — every subprocess: exact argv, exit, duration, artifacts, metrics.
* `validation` — the QA gates' parsed output (existing JSON reports).
* `repair[]` — one entry per critique-repair pass; `pass 0` = first run.
* Ground truth (Anymate test set): joints/bones/skins tensors to score against.

## Dataset strategy

1. **Seed** — repo assets (cyborg, man3, samples/*): run capture mode, label
   manually. Small, high-trust.
2. **Anymate test set** — original meshes + ground-truth rigs: run the pipeline,
   score against ground truth; every metric delta is a repair signal. ~sized for
   a first corpus.
3. **Anymate train shards** (`Anymate_train_0..7.pt`, 8196-pt clouds + rigs) —
   volume; convert pc/vox → mesh via their Blender 4.0 tooling, then pipeline.
4. **Failure classes** — each becomes a labelled slice: `image_quality`
   (image_qa stage-0 guard: soft/washed-out/cropped source still),
   `head_motion` (ht_gate violations), `gaps` (report gap counts),
   `arm_weights`, `facial_detail` (face_qa), `springs` (clothing sanity),
   `bone_fit_fail` (auto_rig exit ≠ 0, or the rig cannot be audited — e.g.
   no armature / implausible height), `hand_tear` (finger_audit overall
   verdict PARTIAL or PADDLE — mesh-side finger tearing susceptibility,
   feeds the freeze-fingers/bake decision loop).
   Repair recipes come from project history (rigidify_head, blockers,
   spring params).

## Capture flow (trace_gen.py)

```
image_qa --image STILL.png             → stage-0 sharpness/framing guard (exit 1 = regenerate)
hand_qa --image STILL.png              → fused-finger gate (exit 1 = regenerate)
auto_rig --model A --name N            → rigged output + report/validate JSON
finger_audit --glb assets/rigged/N.glb → mesh-side digit separability audit
                                         (RESOLVABLE/PARTIAL/PADDLE; not a hard
                                         gate — runs on the auto_rig output, or
                                         the input asset if already rigged)
face_qa N                              → facial metrics
ht_gate graft --target ...             → head-turn gate verdict
refine_verify before after --report    → before/after delta
```

Each stage: subprocess with captured argv/exit/duration; metrics parsed from
the known JSON artifacts (auto_rig) and the stages' stderr verdict lines
(image_qa IMGQA / face_qa / ht_gate GATE lines — all log to stderr);
`validation{}` carries per-QA-stage pass/metrics; `failure_classes` maps
image_qa→image_quality, face_qa 3/4→facial_detail, ht_gate→head_motion,
hand_qa→fused_hands, auto_rig exit≠0 / un-auditable rig→bone_fit_fail,
finger_audit verdict PARTIAL/PADDLE→hand_tear.
JSONL appended per record; resumable per asset; `--dry-run` emits the planned
argv sequence without executing (schema validation).

## FT plan

1. Trace generator + seed captures (this scaffold).
2. Run 5 (9B QLoRA, already staged on the CUDA box) as trainer shakeout.
3. Qwen3.8-27B QLoRA on the ROCm box (48 GB; 4-bit base ≈ 16 GB) on the trace corpus.
4. Serve: the GPU boxes slot; Inkling-2-Mini FT revisited when trainer support lands.
