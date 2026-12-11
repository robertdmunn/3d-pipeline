# Automating VRM Rigging: Recommendations

Date: 2026-09-26 · Scope: still image → Pixel3d (ComfyUI) → Blender → VRM export →
functional rigged puppet for this app's Rust rig.

This document answers three questions posed about automating rigging and proposes
a concrete pipeline. It changes no code. Everything external named here was
checked against its project page on 2026-09-26 (sources at the end).

## Context: what this repo already proved

`scripts/mage_rigfit.py` (shipped, see `TASK_STATUS.md`) took a boneless
sculpture (`mage_simple.vrm`: 436k welded verts, skeleton present but inert,
all weights rigid to hips) and produced a working rigged puppet
(`assets/generated/mage_rigged.vrm`): refit 53-bone humanoid map, Gaussian
tube skin weights, corrected inverse bind matrices, procedural blink morphs,
VRM0 spring-bone tail. Verified by render checks (behcheck, blink diff
localized to the eye band) and the closed loop `fixture2rig` driving the rig
from a real photo. That script is hand-written for one model — the task here
is to generalize what it does, and to decide which parts to replace with
learned tooling.

The app's own validation harnesses (skin-health metric, behcheck deform
renders, blink diff, fixture2rig closed loop, `cargo test --workspace` +
`node tests/e2e.mjs`) already define what "functional rigged puppet" means.
Any automation pipeline should end in those gates.

## The three questions, answered directly

**1. Could statistical models of anatomy help? — Yes, and two flavors exist.**

- *Learned priors.* UniRig (VAST-AI-Research, SIGGRAPH 2025, MIT license,
  active repo) predicts a skeleton and per-vertex skin weights from a mesh
  using a mesh-native autoregressive model. Its training data includes
  Rig-XL, which contains the VRoid dataset — real rigged VRM-style anime
  models. A learned prior IS a statistical model of anatomy, trained on far
  more bodies than any library we could hand-write. This is Recommendation A.
- *Deterministic priors.* The cheap version is a library of normalized VRM0
  humanoid skeletons in shoulder-width units, plus measured-landmark fitting.
  `mage_rigfit.py` step 2 (refit every joint to measured anatomy: arm tube
  y=1.33 to x=±0.96, eye-shell centroids, foot clusters) is exactly this,
  done for one model. Generalizing it is Recommendation B.

Both compose: learned prediction for the base skeleton, deterministic
measured landmarks to snap humanoid joints to VRM conventions. One caveat
on generic human priors: parametric human-body models like SMPL encode
real-human anatomy statistics, which mismatches stylized anime proportions
(long legs, oversized heads, robes) — priors trained on VRM-family models
(like UniRig's VRoid data) are the correct fit for this domain.

**2. Could we set key points on the model or still images? — Yes on the
mesh; no on stills.**

- *On the still image:* 2D keypoints cannot be lifted to 3D without a body
  prior, and once you grant a prior, the keypoints add nothing — the prior
  already encodes where limbs are. (MediaPipe/BlazePose — already in this
  repo's tracking stack — does produce 33 3D landmarks from images, but it
  is a runtime tracking tool, not a modeling-annotation tool, and its
  accuracy on cel-shaded chibi renders is known-noisy from our own
  verification tiers.)
- *On the mesh:* landmarks are unambiguous. For a T-pose humanoid with a
  frontal face, roughly 20 measured landmarks fully constrain the skeleton:
  shoulder/hip extremes via vertex-cluster analysis, eye-shell centroids,
  foot clusters, mouth line, hand/foot tips. `mage_rigfit.py` already does
  this measurement. So: key points belong in the pipeline, but as
  *automatic measurements on the mesh*, with manual point-dragging demoted
  to a correction UI when validation fails (see pipeline, stage 6). Manual
  annotation of every model is the weak automation of the past.

**3. Could we train an LLM on rigged VRM models? — Not as the ringer;
yes, later, as pipeline glue.**

- VRM is a glTF binary: mesh buffers, skin weights, JSON metadata. It is not
  text, so an off-the-shelf LLM cannot consume it; "training an LLM on VRMs"
  means building a mesh tokenizer and training a model to emit skeleton
  trees — that is precisely what UniRig already built (skeleton tree
  tokenization) and published with code, training scripts, and datasets
  (Rig-XL + VRoid are publicly released). Re-deriving it with a text-LLM
  would cost more and start with worse priors.
- Where an LLM/agent genuinely earns its place: orchestrating the pipeline
  and repairing failures — reading gate output (render diffs, skin-health
  numbers, which joints failed), adjusting parameters, re-running. Worth
  adding once the pipeline below is stable, not before.

## Recommendation A — Learned skeleton/skinning + landmark conformer (main path)

**What.** Run UniRig on the cleaned mesh to predict skeleton + skin weights,
then a Blender-headless "conformer" pass that snaps humanoid joints to the
mesh-measured landmarks and VRM0 T-pose conventions, converts non-humanoid
chains (tails, robe panels, hair strands) to VRM spring-bones instead of
fighting the predictor over them, and exports via the VRM add-on's Python
scripting API.

**Why.** UniRig is verified real and usable: code + inference checkpoint
released (HuggingFace `VAST-AI/UniRig`), MIT license, repo active as of
June 2026, and it bundles a modified VRM-Addon-for-Blender for `.vrm`
import/export — evidence the mesh→VRM path is a supported workflow, not a
paper-only result. It was trained on data including VRoid models, i.e. the
exact shape family we target.

**Feasibility rating: HIGH (with conformer), MEDIUM without it.** The
currently downloadable checkpoint is trained on Articulation-XL2.0; the
full Rig-XL/VRoid-trained checkpoints are listed as "planned" on the repo,
so VRM-specific humanoid conventions may need the deterministic conformer
pass to land correctly — which we already know how to write from
mage_rigfit.py. Bone-attribute (physics stiffness) prediction is "coming
soon" upstream; until then, spring-bone parameters stay hand-tuned
(mage_rigfit's stiffness .28 / drag .45 / gravity .4 are a working default).

**Required data/compute.** No training. Inference on a mesh: one GPU pass
(model is a large autoregressive transformer — exact VRAM requirement to
verify at setup; if local VRAM is insufficient, batch jobs on any rented
GPU). Conformer: CPU-only Python/bpy. No dataset collection needed — the
training data question was answered publicly by UniRig's dataset release.

**First implementation step.** Stand up UniRig inference once: clone the
repo, download the HF checkpoint, run it on `mage_simple.vrm`'s mesh, and
diff the predicted skeleton against `mage_rigfit.py`'s hand-fitted one.
This single experiment measures the prediction quality gap for VRM-anime
shapes and decides how much conformer work is needed. Then wrap
conform→export→mage_check as one Blender-headless script.

**Risks.** Predictor output on stylized anime proportions (chibi, long
robes) may place non-humanoid bones oddly — handled by conformer + spring
conversion, but needs visual review. GPU availability is the only open
resource question (see "Open questions").

## Recommendation B — Deterministic prior-library auto-rigger (always-works path)

**What.** Generalize `scripts/mage_rigfit.py` into `scripts/vrm_autorig.py`:
extract the prior library (normalized VRM0 skeleton proportions in
shoulder-width units), auto-measure the ~20 landmarks from the mesh
(cluster-based shoulder/hip extremes, component classification for rigid
parts like eye shells, foot/eye/mouth measurements), pick the nearest prior
skeleton by measured proportions, fit joints, compute Gaussian tube weights,
fix IBMs, write blink morphs + spring bones, export VRM0.

**Why.** The hard parts are already written and proven on mage_simple
(including its nasty failure cases: floating mesh, rigid-connected
components, empty binds). It is deterministic, offline, CPU-only, and needs
no downloads — it also serves as the cross-check for UniRig output and the
fallback when the GPU path is unavailable.

**Feasibility rating: HIGH certainty, MEDIUM ceiling.** High certainty
because the code exists and its one-model result passed every gate; medium
ceiling because unusual shapes (heavy clothing occluding limbs, non-standard
component layout) need the prior library to grow, and this path cannot
discover anatomy a prior library doesn't contain.

**Required data/compute.** None beyond the repo. Developer time to
parameterize the existing script.

**First implementation step.** Run the generalized script on a second,
deliberately different base mesh (different proportions, ideally a real
VRoid-style model) and see which assumptions break — that diff is the
specification for the prior library.

**Risks.** Maintenance creep: every weird shape tempts another special
case. Cap it — shapes that fail here route to Recommendation A, and only
the union of both failing routes to a human.

## Recommendation C — Facial expressions from a morphable face prior

**What.** Rigging cannot "find" a smile on a sculpture with no expression
geometry — expressions must be *generated*. Keep the proven measurement half
(eye centers/lid lines → blink morphs, as shipped) and add a generative
half: a face-region shape prior (PCA basis over anime face deltas, fitted
on a small set of VRoid-style faces) used to synthesize ARKit-52-style
named targets — visemes A/I/U/E/O, joy, brow — bound to the VRM
blendShapeMaster presets the app's FaceDriver already reads.

**Feasibility rating: MEDIUM.** Measurement-driven morphs (blink) are
proven in this repo. Generative visemes/joy are the risky part: on
low-detail cel sculptures the mouth region is a few hundred vertices, so
results will be subtle — quality tracks mesh resolution around the mouth,
same honest limit as the shipped mage_rigged.vrm (which has blink only).

**Required data/compute.** A small set of face-region vertex deltas
(dozens of rigged VRM faces suffice to fit the basis; VRoid models are
publicly obtainable via VRoid Studio/VRoid Hub). CPU compute; trivial.

**First implementation step.** Extend the morph stage of vrm_autorig.py:
measure the mouth line and lip vertices on mage_simple, synthesize one
viseme from a 3–5 component PCA basis fitted on a handful of downloaded
VRM faces, and check it with the app's exprcheck-style facial verification.

**Risks.** Uncanny or noisy mouth movement on low-poly meshes; gate on
render diff localization (same acceptance machinery as the blink check) and
ship expressions only when they pass.

## Recommendation D — Train a model/LLM on rigged VRMs (evaluated: not now)

**What would be involved.** Collecting rigged VRMs, tokenizing mesh +
skeleton, training a generative model to output rigs.

**Feasibility rating: LOW as a primary path, MEDIUM as future work.** The
field already did this work in mesh-native form (UniRig; its successor
SkinTokens, which the UniRig README reports as improving skinning accuracy
98–133% and bone prediction 17–22% over baselines — vendor-reported). The
datasets that motivated the idea (many rigged VRM models) are already
public. Training our own model would duplicate UniRig at high GPU cost with
no head start. Revisit only if A+B demonstrably fail on real shape variety
— and if so, fine-tune UniRig's released training code on the released
Rig-XL/VRoid data rather than adapting a text LLM. The LLM-shaped win is
the orchestration/repair agent described under question 3 above.

## Image-generation guidance for the 3D stage (stage 1 inputs)

Every downstream failure class measured on mage_simple traces to a property
of the generated sculpture, and the sculpture's properties trace to the
source image Trellis-2 conditions on. These prompt/composition rules for
the still image are the cheapest place to fix the pipeline — they cost
nothing at image time and save entire repair stages. No guidelines existed
before this; these are derived from measured failures, not taste.

1. **A-pose, limbs separated.** Arms ~20-30 degrees off the body (or a
   clean T-pose), legs slightly apart, no crossed arms / hands-in-pockets /
   robe-hidden legs. The skeleton predictor and the conformer need
   measurable limb axes; occluded or touching limbs arrive as lumpy fused
   geometry (measured: 3,830 index fragments, ~89k duplicate verts — the
   "small gaps" the weld pass exists for).
2. **Full body in frame, front-facing, near-symmetric.** Centered single
   figure, camera at chest height, at most a mild 3/4 view, flat even
   lighting on a plain background. Symmetry lets the 3D prior reconstruct
   both sides; heavy foreshortening or a back view forces it to invent
   geometry that then has to be re-rigged blind.
3. **Eyes must be legible in the source image.** Distinct sclera/pupil,
   anime-scale eye size. The eye band's light/dark facet relief is the
   texture of the eyes — a low-contrast or tiny-eyed source yields an eye
   band so thin that decimation averages it away (measured: band edges
   4.9 -> 11.6 mm pre-exemption, closeups read hollow-eyed). This is why
   vrm_refine now exempts the eye region from decimation, but the fix has
   a floor: garbage in, preserved garbage out.
3b. **The mouth must be PAINTED, not a hairline.** Measured on man.vrm
   (2026-09-29): the source image's thin single-stroke mouth line did not
   survive the image->3D texture projection — brows and sclera came
   through, the mouth did not. The rig is then perfect and useless: viseme
   morphs move thousands of verts through a region the texture leaves
   blank skin, so the puppet visibly never opens its mouth. Prompt for a
   mouth with LIP VOLUME: closed lips with a distinct lip color slightly
   darker/redder than skin, or an open mouth with dark interior — not a
   thin line. `scripts/face_qa.py` detects this automatically (renders a
   closeup, compares mouth-band texture stats against a forehead skin
   control; exit 3 = mouth missing) so the sculpture can be regenerated
   before a UniRig run is wasted on it.
3c. **Pupils/iris need contrast against the sclera.** man's projected
   irises landed the same tan as the skin ("hollow-eyed stare" in the
   closeup): the eye white survived, the small dark pupil did not. Same
   mechanism as 3b — sub-2% features of low contrast drop out of the
   projection. Larger eyes with a big dark pupil fix it at zero cost.
4. **Moderate sleeves/clothing volume.** Extremely wide sleeve cones put
   the arm chain far from the cloth; learned weights then split follow
   between hand and forearm and the sleeve lags IK folds (the sleeve-follow
   failure class). Slim-to-moderate sleeves keep the arm chain inside the
   cloth so the Gaussian weights behave.
5. **No props, mounts, or scenery.** Extra components enter the component
   classifier and the spring-bone conversion; a prop either rigs as a
   floppy appendage or needs manual exclusion.
6. **Consistent character scale, no cut-off limbs at the image edge.**
   Cropped limbs are hallucinated by the 3D prior as stumps; the leg
   snap in the conformer expects feet.
7. **Hair grows from the SCALP, not across the face.** Measured on man3
   (2026-10-01/02): the sculpture's hair arrived as a closed helmet/hood
   mass that fills the entire shell-to-skull volume and fringes over the
   face. Three consequences, all expensive: (a) proximity rules cannot
   separate it from the face (the beard fills the volume, measured 3
   failed rule designs) so the head-graft path must CUT whole
   components — the option of keeping the sculpture's own hair or beard
   is lost; (b) the remaining hair reads as a mask around any grafted
   face plate (hard edge, high hairline — the "Halloween mask" look);
   (c) stray strands interpenetrating the face surface render as glitch
   fragments over the eyes. Prompt for hair that starts at a NORMAL
   hairline (mid-forehead), sweeps back and down like a cap, with any
   bangs thin enough that skin shows between the strands. A visible
   hairline arc of skin between brows and hair is the single most
   valuable property: the graft plate then tucks UNDER the hair the way
   VRoid's own seam convention expects, and the sculpture's hair can be
   kept instead of cut.

Suggested negative-prompt additions for the still-image generator:
`crossed arms, hands hidden, back view, profile view, cropped limbs,
props, heavy occlusion, extreme perspective, thin line mouth,
dot eyes, tiny pupils, blank face, hood covering the face, hair over
the eyes, face fully framed by hair, helmet hair`.

Suggested positive-prompt additions (rules 3b/3c/7): `visible lips with a
distinct lip color, large eyes with bold dark pupils, hair with a normal
hairline and visible forehead`.

## Pipeline specification (preserves the chosen stages)

    still image
      │
      ▼
    1. ComfyUI + Pixel3d            (user's stage, unchanged)
      │      out: mesh + texture
      ▼
    2. Blender headless cleanup     (bpy script)
      │      scale/seat (height 1.7 m, feet y=0), weld, T-pose check,
      │      component inventory (rigid shells, panels, strands)
      ▼
    3. Skeleton + weights
      │      A: UniRig prediction (GPU)
      │      B: prior-library fit (CPU fallback / cross-check)
      ▼
    4. Conformer                    (deterministic, bpy)
      │      snap humanoid joints to measured landmarks + VRM0 T-pose
      │      non-humanoid chains → VRM0 spring bones
      │      weight hygiene: IBM recompute, skin-health check
      ▼
    5. Expressions + metadata
      │      blink morphs (measured) + visemes/joy (prior-generated, C)
      │      humanoidMap, blendShapeMaster bindings, secondaryAnimation
      ▼
    6. Export .vrm                  (VRM Add-on for Blender scripting API,
      │      headless; UniRig's bundle proves this path)
      ▼
    7. Acceptance gate              (existing app harnesses)
      │      info (morphs/bones/springs/skin health 1.0)
      │      behcheck deform renders (arm-raise, head-yaw, spine-lean)
      │      blink diff localized to eye band
      │      fixture2rig closed loop from the real photo
      │      cargo test --workspace && node tests/e2e.mjs
      ▼
    PASS → functional rigged puppet
    FAIL → human correction UI: drag joints on the MESH viewer (the
           key-point idea, used only as correction), re-enter at stage 4

Automation coverage: stages 2–5 fully automatic for well-formed humanoid
sculptures (A+B); human touches only (a) upstream mesh quality from the
single-image step and (b) gate failures.

## VRM 0.x vs 1.0

Decide before stage 4. The app's rig currently consumes VRM0
(`mage_rigged.vrm` is VRM0; FaceDriver reads VRM0 blendShapeMaster presets;
spring bones are VRM0 secondaryAnimation), so target **VRM 0.x first** for
compatibility, and keep the exporter's VRM 1.0 option behind a flag once
stage 7 passes on 0.x. The VRM specs (VRM 0.x and VRM 1.0, VRM Consortium)
are published at vrm.dev; verify the add-on's export options per version at
implementation time.

## Open questions for the user (decision points, not blockers)

1. **GPU for inference.** Recommendation A needs one GPU pass per model.
   Is local GPU VRAM available, or should the pipeline target batch runs
   elsewhere / lead with B until A is proven? (B alone is fully functional;
   A is the quality upgrade.)
2. **Expression ambition.** Is subtle-but-automatic expression generation
   (C) worth the basis-fitting effort, or are blink + the app's
   tracking-driven face channels enough for the first pipeline?
3. **Correction UX.** When the gate fails, how much human-in-the-loop UI is
   wanted now (mesh-viewer joint drag) vs. iterating on priors in code?

## Sources (checked 2026-09-26)

- UniRig — github.com/VAST-AI-Research/UniRig (SIGGRAPH 2025, MIT, active;
  skeleton+skinning prediction available; checkpoint `VAST-AI/UniRig` on
  HuggingFace trained on Articulation-XL2.0; Rig-XL + VRoid datasets
  released; full Rig-XL/VRoid checkpoints listed as planned; bundles a
  modified VRM-Addon-for-Blender for .vrm import/export). Successor:
  github.com/VAST-AI-Research/SkinTokens.
- VRM Add-on for Blender — github.com/saturday06/VRM-Addon-for-Blender
  (v4.7.2, 2026-09-23; Blender 2.93–5.2; import/export/editing; documented
  Python scripting API for automation).
- VRM specification (0.x / 1.0) — vrm.dev (VRM Consortium).
- In-repo ground truth: TASK_STATUS.md (mage_rigfit pipeline + verified
  results), docs/TRACKING-FEASIBILITY.md (MediaPipe/BlazePose tracking
  stack and its measured accuracy), scripts/mage_rigfit.py,
  scripts/mage_check.py.
