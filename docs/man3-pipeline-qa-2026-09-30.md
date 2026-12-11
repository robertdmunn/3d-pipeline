# Man3 pipeline QA — 2026-09-30 (face crack-ring / jawline-tilt / finger-gap fixes)

Model: `assets/samples/man3.vrm` (mid-50s anime man, T-pose, red armor) ->
`assets/generated/man3_unirig.vrm` (UniRig, unchanged) ->
`assets/generated/man3_refined.vrm` (REGENERATED this pass by vrm_refine.py).
All numbers are from real runs (`refine_verify --dump out/man3/verify_final.json`).

## Issue 1 — head deforms along the jawline on left/right tilt (FIXED)

Cause (measured): refine's head/neck rebalance targeted only 0.85 head /
0.10 neck above the crease, and the eye-shell entangle heal gated at
`head < 0.7`, while man3's face ring AROUND the rigid eye verts carried
head 0.792 / neck 0.196. Pure-eye verts follow the head bone exactly (the
eye nodes add no rotation), so those neighbors lag by
neck_share * radius * (1-cos) under yaw and smear the jawline under TILT
(roll). The yaw tear measured 40.6 mm / 23-30 edges >30 mm; roll was not
even gated before.

Fix (`vrm_refine.py` fix 1): core target 0.85/0.10/0.05 -> 0.97/0.02/0.01
(the differential moves entirely into the neck blend zone below the crease);
entangle threshold 0.7 -> 0.90.

Gate (`refine_verify.py`): head split now ALSO gated on roll+/-30 deg.

| face-above-crease max stretch | v1 (shipped) | v2 (fixed) |
|---|---|---|
| yaw +45 | 40.6 mm, 23 edges >30mm | **17.9 mm, 0 edges** |
| yaw -45 | 42.2 mm, 31 edges | **18.0 mm, 0** |
| pitch +20 | 24.9 mm | **10.4 mm** |
| roll +30 (new gate) | 25.2 mm | **11.3 mm** |
| roll -30 (new gate) | 27.9 mm | **11.6 mm** |

REFINED gate: v1 FAIL -> v2 **PASS**. Roll-displacement audit v1 vs v2:
roll25 jaw-band max 15 mm -> 5 mm, pitch30 jaw-band edges>20mm 139 -> 0.

## Issue 2 — broken spaces on the face (FIXED)

Cause: the eye_bbox verbatim-patch exemption keeps the ORIGINAL positions
while `agg>0` quadric optimization MOVES simplify's pinned border verts
(measured up to 3.8 mm off-surface). The simplified body border retreats
from the patch and a 2-20 mm CRACK RING opens around the eyes: 1,788 patch
verts sat >1.5 mm from any body vert (p50 2.7, p90 8.1 mm) — exactly the
dark broken seams reported around the eye/face area.

Fix: border re-anchor — snap every open-boundary vert of the simplified
body back to its nearest ORIGINAL vertex (bounded 12 mm pull; man3 snapped
495/495, max pull 0.5 mm once weights + weld were aligned).

Render re-read (`out/man3/closeup_v3.png`, vision): the full dark crack
ring around the eyes is gone, floating shards gone, mouth one coherent
opening. Residual look is low-poly faceting + the stage-1 painted-texture
softness (face_qa: eyes FOUND, mouth PAINTED, PASS).

## Issue 3 — gaps in the fingers (FIXED)

Cause: the generator leaves small open boundary LOOPS between the finger
slabs (man3: a 16-edge hole at each hand, present in the SOURCE mesh;
preserve_border keeps them, decimation carries them through).

Fix: micro-hole fan-fill (loops of 3..16 verts, existing verts only,
eye-patch zone protected). man3 open boundary edges **27 -> 14**; mage 24
loops / man2 31 loops / man filled. Hand closeup render: surface closed,
no see-through gaps (vision-confirmed). The remaining 14 open edges are
the mouth cavity and large garment cuts (deliberate, >16-vert loops).

## Issue 4 — arm/torso clipping (no measurable defect in ROM)

Rest geometry: ZERO arm-side verts inside the torso profile on
samples/man3.vrm, man3_unirig, and the refined build (weight-independent
audit, both shoulder heights). Arm-sweep gate: 0/25 fails, same as the
unirig baseline (the "60 mm deepest" line is the arm-crossed-behind-back
pose up-50, outside anatomical adduction ROM and out-of-gate by the rule
documented in refine_verify). Sleeve-weight re-profile (fix 2) was checked
NOT to be the driver: worst-site weights match source to +-0.1; the
residual is decimation vertex placement on the armpit seam. If the user
still sees clipping in the live tracker, it is this out-of-ROM fold.

## Regressions (all rebuilt with every fix, all REFINED PASS)

| model | verdict | notes |
|---|---|---|
| man | PASS | yaw+45 now 6.1 mm (was 40-class), roll +/-30 <= 2.5 mm |
| man2 | PASS | sleeve-inside sum 10161 -> 3334 (improved), roll <= 4.3 mm |
| mage_simple | PASS | unchanged verdict; roll improved 34-37 mm -> ~10 mm |

## Closeup camera fix (found by the new gates)

`vtuber head --closeup` framed the HEAD BONE, which on long-neck
sculptures (man3: head node y=1.223 vs eye row y=1.516) sits at NECK
level — the lid band fell out of frame and blink pixel-diffs read ZERO
even though the morph moves 1,590 verts (CPU + GPU both proven via the new
`blinkprobe` example: 12,539 diff pixels at eye-level aim). The closeup
now aims at the leftEye/rightEye bone midpoint when present. This was the
last e2e failure; the suite is green.

## E2E coverage

`tests/e2e.mjs`: the man block is now a loop over man/man2/MAN3 (info,
morphs, markers with eye centers, blink/aa pixel-diffs, refine_verify pair
gate). Full run: E2E PASS, cargo test green, face_qa PASS on man3.

## Jawline vision confirmation (full-face framing, 2026-09-30 late pass)

The first tiltshot framing cropped at eye level, so the jaw — the reported
failure site — was never in frame. tiltshot now renders roll±30 at 0.95 m
with the aim dropped to mid-face (`out/man3/qa_{new2,old2}/`). Verdicts:
- BEFORE (`qa_old2/roll_r30_face.png`): mouth axis stays level while the
  eye-line rolls ~30 deg (the face midline BENDS), left cheek elongates,
  right jaw contour dissolves into the neck — exactly the smear the user
  reported.
- AFTER (`qa_new2/roll_r30_face.png` and `roll_l30_face.png`): "the head
  rotates rigidly, like a solid object — no smear, no asymmetric stretch,
  no tear along the jaw; mouth keeps its oval form and tilts with the
  head" (both directions independently confirmed). Residual forehead
  streaks are the stage-1 painted texture, not skinning.

This closes the contract item "±30° head tilt ... no jawline collapse" with
direct visual evidence of the jaw itself, matching the numeric gate (roll±30
max face-edge stretch 11.6 mm, 0 edges >30 mm).

## Pipeline rehearsal (end-to-end, this run)

`vrm_pipeline.py --model man3 --skip-infer --skip-gates` (fresh conform of
samples/man3.vrm -> refine -> face_qa) reproduced the passing build:
border re-anchor 495/495, hole fill 12 loops, FACE QA PASS, refine_verify
against the shipped man3_unirig: yaw 17.9/18.0 mm, roll 11.3/11.6 mm,
0 tearing edges, REFINED PASS. Two hardening fixes came out of this:
vrm_pipeline.py now runs its stages with `sys.executable` (plain `python3`
on PATH has no numpy -> the conform stage died), and tests/e2e.mjs prefers
/usr/bin/python3 for the numeric gates. Arm-down 20 deg vision re-check
(out/man3/qa_new/armdown20_front.png): sleeves meet the torso along the
shoulder-to-armpit seam, no intersection (verdict: clean).

## Lesson for the next prompt/run

The stage-1 man3 image (per docs/stage1-prompt-v2.md: no eyebrows
minimization, bold pupils, open mouth) passed face_qa FIRST TRY — mouth
PAINTED, eyes FOUND. Keep the v2 prompt rules; these four defects were
all rig/refine-side, none image-side.
