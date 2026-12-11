Image-generation prompt v2 for the image->VRM pipeline (2026-09-29)
====================================================================

USAGE: paste the POSITIVE and NEGATIVE blocks into the two CLIPTextEncode
nodes of the character-image workflow (the one that produced assets/man.png,
node ids 67 / 71 in the embedded prompt). Keep everything else as-is; only
the two FACE rules below changed from v1 (measured failures man.png/man2:
the thin mouth line and the small dark pupil did not survive the Trellis-2
texture projection, so the finished puppet has no visible mouth or pupils).

--- POSITIVE (v2) ---
Anime character. A man in his mid 50s with grey hair combed back wearing a
red light armor outfit. Arms extended downward, ~20-30 degrees off the
body, hands with fingers spread, palms facing the camera, legs slightly
apart, Full body in frame, front-facing, near-symmetric. Clear defined
eyebrows, calm expression. Visible lips with a distinct lip color slightly
darker than the skin, mouth drawn as a confident shape, not a hairline.
Centered single figure, camera at chest height. Flat even lighting on a
plain background. Large eyes with bold dark pupils filling most of the
eye, distinct white sclera around them. Moderate sleeves/clothing volume.
No props, mounts, or scenery. Consistent character scale, no cut-off limbs
at the image edge.

(changed vs v1: "Minimalist eyebrows" -> "Clear defined eyebrows" — the
v1 wording weakened the whole eye/brow block; the mouth rule is NEW;
the eye rule now demands BOLD PUPILS FILLING MOST OF THE EYE, because
man's small pupil projected as skin-tan = hollow-eyed stare.)

--- NEGATIVE (v2) ---
low quality, bad anatomy, extra digits, missing digits, extra limbs,
missing limbs, photorealistic, 3d, realistic, watercolor, painting,
blurry, lowres, crossed arms, hands hidden, back view, profile view,
cropped limbs, props, heavy occlusion, extreme perspective, thin line
mouth, mouthless, dot eyes, tiny pupils, blank face

(NEW tail after "extreme perspective": thin line mouth, mouthless,
dot eyes, tiny pupils, blank face)

====================================================================
ComfyUI Trellis-2/Pixal3D workflow changes (file: the 3D-workflow json,
nodes by id). Ordered by expected benefit; none of these change the
shape stage, so the current best render is preserved as the baseline:

1. Node 312 ImageCropToMask — currently [1024, 1024, 1.1, 0, "#000000"].
   Raise the crop to 2048x2048. The texture condition image is what the
   voxel texturing samples; the face occupies ~10% of the frame height,
   so at 1024 the mouth is a ~1px feature — below the projection floor.
   At 2048 the same line is ~2-3px and survives (measured dropout
   threshold: sub-2% features of low contrast, man 2026-09-29).

2. Node 147 BakeTextureFromVoxel — currently [2048]. Raise to 4096 if
   VRAM allows (the shipped man2 already carries a 4096 atlas; refine
   re-compresses to whatever the pipeline wants). This multiplies the
   texel budget on the face island directly.

3. Node 193 LoadBackgroundRemovalModel (birefnet) + node 312 fill
   "#000000": the removed background becomes solid black in the
   conditioning image. If an option for "#ffffff" or transparent/grey
   fill exists on 312, prefer white — black halos at the silhouette
   teach the texture prior dark fringe pixels and muddy the jawline.
   (Test as an A/B only; man rendered acceptably with black.)

4. Optional and cheapest of all: keep the workflow unchanged and just
   re-run stage 1 with the v2 prompt above — man's SHAPE passed every
   gate (A-pose, shoulder caps, leg gap); only the texture lost features.
   The prompt fix alone addresses both measured defects (mouth, pupils).

After regenerating the sculpture, run:
    python3 scripts/vrm_pipeline.py --model <name>
Stage 3c (scripts/face_qa.py) automatically verifies the mouth and pupil
survived BEFORE any gate time is spent; exit-3 warning means iterate the
prompt again, not the rigger.

## Hand / finger rule (v3, 2026-11-27) — for image→3D work

Single-view generators only reconstruct digits that are visibly separated in
the conditioning image. Replace the hand clause with:

  Arms extended horizontally in a T-pose, hands relaxed but fingers clearly
  SPREAD APART, all five digits visible and separated by gaps, palms facing
  the camera, thumbs away from the body, no fists, no touching fingers, no
  gloves or mittens, hands fully inside the frame with clear background
  around every fingertip.

Keep the plain background, full-body framing and even lighting rules from v2.
Check the result with `python3 scripts/hand_qa.py IMAGE --strict` (it returns
UNCERTAIN rather than guessing on busy backgrounds or non-T-pose arms). A
FUSED verdict means the hand will still be a paddle in the generated mesh —
regenerate rather than spending the image→3D run. `trace_gen.py` captures
enforce this automatically as the `hand_qa` stage: a FUSED verdict fails the
capture and skips all later stages (failure class `fused_hands`).

## Hand/finger prompt v3.1 (proposed, A/B pending) — 2026-12-06

The v3 hand rule (splayed starfish fingers) measures well with hand_qa but
reads as claws in rest renders and invites webbing in the generated mesh
(finger gaps < 1.5 mm tear under Walk). Proposed wording for the next A/B:

  Arms extended horizontally in a T-pose, palms facing the camera, RELAXED
  hands with all five fingers slightly curled and clearly separated, no
  fists, no touching or webbed fingers, hands fully inside the frame.

Decide v3 vs v3.1 on hand_qa min-gap + finger_audit RESOLVABLE rate over
~20 generated images — not on single renders. Stronger than wording, and
the real fix for cause #1: pose-lock the ComfyUI workflow with a pose
ControlNet (OpenPose/DWPose or a T-pose depth map). That forces separated
digits and arms-horizontal framing at generation time. The A/B cannot run
until the workflow json is reachable from this environment; until then the
v3 rule stays the default and hand_qa remains the backstop.
