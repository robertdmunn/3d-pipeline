# Phase 1 baseline — measurement first (2026-12-06)

Executed per docs/rigging-accuracy-proposal-2026-12-06.md §6 "Phase 1".
No pipeline scoring behavior was changed; three new tools were added and the
findings are recorded here as the pre-change baseline for every later
rig-method decision.

## New tooling

- `scripts/benchmark_rig.py` — pure-python (no Blender/numpy). Parses GLB rest
  joint transforms directly so ours (glTF y-up) and the Anymate GT json share
  one frame. Pose-invariant where possible (bone-length W1, insensitive to
  arms-down vs T-pose); joint chamfer/precision/recall carry the usual
  T-pose-vs-arms-down caveat — report, don't hide it. Hand-region GT chamfer
  was dropped: GT hand topology is too irregular to anchor (elbows land
  within reach of a T-pose wrist; our fingers carry names GT doesn't).
  Finger-chain lengths are reported as ours-only sanity record (pose-invariant).
- `scripts/finger_audit.py` — Blender headless. Rigged GLBs only (needs
  armature wrist/forearm axes). Assigns distal-hand verts to per-digit bones
  (nearest exclusive segment, radius 0.012H), emits per-digit vert counts,
  adjacent-digit gaps, verdict RESOLVABLE / PARTIAL / PADDLE.
- `scripts/motion_contracts.py --hand-gate` — opt-in
  (`--hand-p99` default 1.6, `--hand-tear` default 0.01): hand-vertex-group
  edge-stretch gate restricted to hand edges. Sub-1mm rest edges excluded
  (weld dust, ratio noise). Ships as fail for walk/run/stroke/ready.

## Benchmark baseline (90 Anymate canonicals + GT)

docs/benchmark-rig-2026-12-06.json (mean):

- chamfer_fracH 0.2146 · precision@0.1 0.562 · recall@0.1 0.2645
- landmark_mean_fracH 0.1345 · landmark_max 0.2973
- len_w1 0.157 (best 0.022, worst 0.82) · len_w1_no_fingers 0.132
- finger chain length (ours, identical across all 90 assets: 0.0744 m) —
  procedural finger fit is uniform and unmeasured per-mesh; confirms
  `--measure-fingers` never ran on these canonicals. Finger-chain fit vs GT
  is still UNMEASURED everywhere in the repo.

Worst landmark offenders (candidates to re-rig first): anymate_1930 (0.53),
anymate_1816 (0.50), anymate_5069 (0.40), anymate_1837 (0.33), anymate_2513.

Best: anymate_1814 (0.035), anymate_846 (0.039), anymate_1710 (0.043).

Variance note: mean 0.13 vs 4-asset sample 0.08 — the tranche is the honest
number, not the top-tier sample committed to docs/anymate-tranche-scores.json.

## Finger-audit verdicts (measuring mesh separability, not rig fit)

| asset | L | R | note |
|---|---|---|---|
| pixal3d_00016-mixamo-canonical | PARTIAL (gap 1.3mm) | RESOLVABLE (1.9mm) | starfish clay hands, bones touching webbing |
| pixal3d_00016-raw | PADDLE (0.5mm) | PARTIAL (0.9mm) | near-paddle sculpt — freeze-fingers justified |
| pixal3d_00016-mixamo-edited5 | PARTIAL (1.0mm) | RESOLVABLE (5.5mm) | best asset so far; still marginal |
| anymate_3130-canonical | PADDLE | — | procedural fingers; merged webbing |
| cyborg.glb | SKIP | SKIP | no finger chains (Rigify export, hand bones only) |

Read: the mesh itself, not the rig, bounds articulation. hands at
<1.5 mm gap under load are the tear factories.

## Hand edge-stretch gate — what gold assets do today

All current assets FAIL the 1.6 default. Measured:

| asset | hand_p99 range | tear15 mean | read |
|---|---|---|---|
| pixal3d_00016-mixamo (unfrozen) | 1.88–4.70 | 0.023–0.086 | worst of the 00016 family |
| pixal3d_00016-mixamo-edited4 (frozen, round-4 edits) | 2.10–4.38 | 0.023–0.075 | frozen digits do NOT fix palm/web tear in Lob/Serve |
| pixal3d_00016-mixamo-edited5 (unfrozen, re-weighted) | 2.11–5.27 | 0.020–0.062 | |
| pixal3d_00016-raw (frozen) | 1.70 mean | 0.019 | best of family, still >1.6 |
| anymate_3130.glb | 2.31 mean | 0.090 | worst overall |
| Ready clips (tennis stance) | ~1.0 / 0.00 | static hands pass cleanly |

Sanity check on the gate itself: bind pose evaluates exactly 1.0;
Idle clip deform is genuine (mesh deforms mean 0.099 m v-delta); Ready stance
passes at 1.0/0.00. The measurement is sound; the 1.6 aspiration is not met
by any current asset — hand tearing here is a palm/web skinning problem,
not merely a finger-flexion problem. Freeze-fingers improves but does not
clear the bar.

Calibration (`--hand-p99 2.2 --hand-tear 0.04`): edited4 passes Backhand/Walk;
Run/Forehand/Lob/Serve still fail (max 2.5–4.4).

## Decisions / honest statements

- Gate stays opt-in at 1.6 (proposed default); it is calibrated only after a
  released gold asset passes. Loosening the bar to make current assets pass
  would be moving the goalposts, not calibrating.
- The proposal's freeze-fingers retirement criterion stays: 3 consecutive
  golden-set passes, now measured by this gate, not by eye.
- Stage-1 prompt changes still need the ComfyUI A/B; the hand_qa strict
  verdict is the cheap proxy until that run exists. v3.1 wording note added
  to docs/stage1-prompt-v2.md (relaxed fingers; ControlNet pose lock).
- benchmark_rig and finger_audit join the golden corpus workflow; GT
  per-digit labels remain unavailable, so finger accuracy stays ours-only
  for now (finger chain length 0.0744 constant ⇒ measured-fit finger bones
  are not deployed on these canonicals).

## Files

- scripts/benchmark_rig.py (new), scripts/finger_audit.py (new),
  scripts/motion_contracts.py (--hand-gate, opt-in; no behavior change
  without the flag)
- docs/benchmark-rig-2026-12-06.json (baseline, 90 assets, GT-backed)
