# Man pipeline QA — 2026-09-29 (forehead-blink / no-mouth / arm-pivot fixes)

All numbers are from real runs this pass (`refine_verify --dump`, direct VRM
inspection, rendered pixel diffs). Product model:
`assets/generated/man_refined.vrm` (regenerated end-to-end by
`vrm_pipeline.py --model man --skip-infer`).

## Issue 1 — forehead blinked (FIXED)

| metric (blink morph) | before | after |
|---|---|---|
| verts moved | 9,630 | 3,959 |
| y span | 1.471 .. 1.623 (15.2 cm — brows + whole forehead) | 1.509 .. 1.577 (6.8 cm lid band on the measured eye row) |
| max displacement | 78.4 mm | 38.2 mm |

Cause: the painted-eye fallback box in `vrm_refine.py` was height-fraction
based (0.865..0.955 H) and the squish pulls every band vert to the band
centerline. Now anchored to the measured eye row (-38/+30 mm). Rendered
blink/rest diff rows end at the top sclera edge instead of covering the
forehead. Mage unaffected (its eyes are validated shells, not the fallback).

## Issue 2 — no mouth (ROOT-CAUSED to stage 1; auto-detected now)

The viseme morphs exist and move the right verts (a: 2,444 verts), but the
sculpture's texture has NO mouth painted: `man_unirig.vrm` — before refine
touches a single UV — already renders brows + sclera + a blank lower face.
The thin one-stroke mouth line in `assets/man.png` did not survive the
image->3D texture projection; the projected iris is skin-tan (hollow-eyed).
No rigging-stage fix is possible; the fix is the source image (doc rules
3b/3c + prompt additions in `rigging-automation-recommendations.md`).

New `scripts/face_qa.py` (pipeline stage 3c, non-fatal) detects this
automatically from the rendered closeup: PASS on real VRoid models
(Seed-san, fem_vroid, Avatar_Orion, masc_vroid), WARN exit 3 on man
(correct), and correctly WARNed on the fresh man2 run too.

## Issue 3 — arms bent where they touch the torso (FIXED)

UniRig's man prediction has a 3-node arm chain; the conformer's relabeling
shifted names one segment down. Measured pivots (app frame, y up):

| node | before (bug) | after (correct) | mesh-measured |
|---|---|---|---|
| leftUpperArm | (−0.247, **1.059**, 0.036) = ELBOW | (−0.157, **1.254**, 0.036) | deltoid cap y≈1.25–1.32 |
| leftLowerArm | (−0.322, 0.849, 0.006) = WRIST (no elbow existed) | (−0.247, **1.059**, 0.036) = real elbow node | |
| leftHand | (−0.322, 0.849, 0.006) | (−0.322, 0.849, 0.006) | wrist |

Conformer changes (`unirig_conform.py`, all gated to no-op on good
predictions — mage re-run emits ZERO snaps):
1. measured shoulder-cap detector (arm-column beyond torso half-width
   profile, point nearest the neck) with label-demote for shifted 3-node
   chains and a chord-rebuilt elbow for 2-node chains;
2. smoothstep chord-split re-homes the whole-arm learned mass into
   UpperArm / LowerArm about the reconstructed elbow:
   upper_arm-dominant verts y-span 0.941–1.311 (whole arm) ->
   1.006–1.311 (deltoid region), forearm 0.782–1.163 as its own bone.
   FK verification: -35 deg leftUpperArm raise moves the deltoid band 33 mm
   and the forearm mass 181 mm (rotating about the new elbow pivot) —
   previously the upper-arm bone contained the forearm with zero elbow.

## Gate results (real runs)

- man: `refine_verify` REFINED PASS (head yaw+45 14.6 mm/0 edges >30mm,
  head_bound 1.0, arm-sweep fails 1/25 vs 1/25 baseline, digging verts
  107,654 -> 38,621 on the corrected skeleton).
- mage_simple: conform + refine re-run unchanged; REFINED PASS restored
  after fixing the verify gate's two real defects it exposed (impossible
  adduction poses now outside the gate; a clean 0-vs-0 tie no longer fails
  a strict-improvement clause).
- man2 (new T-pose sculpture): full pipeline PASS end-to-end — generalizes
  the conformer to T-pose legs (reach-bottom leg rule), 2-fan mitten hands
  (finger-slot degradation), and PNG-textured exports. face_qa flagged its
  missing mouth automatically.
- node tests/e2e.mjs + fixture2rig closed loop: running (this pass).

## Prompt guidance (stage 1, for the next sculpture)

`assets/man.png` was a good A-pose reference (arms clear of the torso —
which is what made the arm measurement possible); its failures were purely
textural. For the next image add:

- positive: `visible lips with a distinct lip color slightly darker than
  skin, large eyes with bold dark pupils`
- negative: `thin line mouth, dot eyes, tiny pupils, blank face`
  (plus the standing negatives: crossed arms, hands hidden, back view,
  cropped limbs, props, extreme perspective)

In ComfyUI/Pixel3d: the feature dropout happens in the texturing pass, not
the shape pass (man's MOUTH GEOMETRY exists — the recess measures fine and
morphs drive it). If the workflow exposes texture-resolution or
multi-view-texture settings, raise texture resolution and/or enable more
reference views for the face region; failing that, a small face-region
inpaint on the source image with a stronger mouth is enough.

Concrete v2 prompt text + specific workflow node changes (crop-to-2048,
bake-atlas 4096, background fill) with measured rationale:
**docs/stage1-prompt-v2.md**. Note for future prompts: man.png's v1 prompt
asked for "Minimalist eyebrows" — do not minimize any facial feature; the
projection floor eats exactly those.
