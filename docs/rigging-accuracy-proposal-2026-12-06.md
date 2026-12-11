# Rigging + motion accuracy proposal (2026-12-06)

Scope: text -> image -> 3D -> rig -> motion, end to end, with emphasis on
accuracy and especially on hands/fingers. Written after reviewing this repo,
`assets/`, `data/`, `docs/`, and the mixedrigging notes in memory. No code
was changed by this pass; this is a proposal with a sequencing plan.

## 1. Where the pipeline stands today (measured)

Chain: prompt -> ComfyUI (Trellis-2/Pixal3D) image+shape -> weld/remesh ->
`build-canonical.py` geometry rig (voxel + slice + medial-axis + bone-heat)
-> `bake_clips.py` Mixamo retarget + authored tennis strokes ->
`validate_rigged.py` gate -> viewer/`apply_bone_edits.py` hand editor.

Scale: 236 GLBs under `assets/rigged/` (2.9 GB), 116 canonical GLBs imported,
~90 Anymate GT models under `assets/imported/anymate_*` / `data/canonical/`,
22 Mixamo source FBX, trace corpus rebuilt against this pipeline, FT
orchestrator at Run 5 shakeout (2026-11-25).

Stage-by-stage state:

- **Text->image**: prompt v2 (`docs/stage1-prompt-v2.md`) + v3 hand rule
  (splayed fingers, palms to camera). `hand_qa.py` now hard-gates captures in
  `trace_gen.py`: FUSED -> capture fails (`fused_hands`), later stages
  skipped. Measured texture dropouts on man.png: thin mouth line and small
  pupils (sub-2% low-contrast features) — prompt-fixed, not rig-fixed.
- **Image->3D**: pixal3d default (high preset: 768 cond / 2048 atlas /
  source color / 160 grid; ultra ~14 GB VRAM). `stable-fast-3d` wired behind
  `STABLE_FAST_3D` env gate (`scripts/image_to_3d.py`); A/B undecided.
  Weld pass on ComfyUI_00016: boundary edges 112,149 -> 17 (verts 407k ->
  350k). Gaps are intrinsic to single-view generation.
- **Mesh->rig**: geometry path ships 63-bone Mixamo-named hierarchy
  (4 phalanges per digit, `LeftHandIndex1..4` names, Hand->digit chains
  verified 10/10 identical to Mixamo on pixal3d_00016-mixamo; joint fit via
  per-height slice + medial axis; finger fit via distal-hand PCA + 1D
  k-means, segment proportions from idle.fbx). Bone-heat on 1.2 cm voxel
  proxy; envelope-weight fallback when heat fails. Brittle on clothing and
  remeshed input (reproduced: T-pose arms rotated up 115.8 deg; remeshed
  containment fails repo-wide). UniRig (SIGGRAPH 2025, MIT) is already
  deployed on the ROCm box via ROCm (`~/git/vtuber-rigging/scripts/vrm_pipeline.py`
  + `unirig_conform.py`) but is NOT wired into this repo's CLI; it expects a
  source skin (identity rest, e.g. VRM import) — boneless GLBs need the raw
  npz->conform path instead. RigAnything (Adobe) trialed on the ROCm box CPU/GPU
  (<2 s diffusion joints, arbitrary pose); UniRig beat it on clothing in
  the same-mesh benchmark (tears 3-5x fewer, p99 1.53-1.75 vs 1.71-2.40).
  Anymate GT comparison (docs/anymate-gt-comparison-3130.txt): our joints vs
  GT expert joints — mean landmark dist 0.0947 (4.7% height), arm length
  within 0.8%, precision@0.1 0.283 / recall 0.375 (caveat: GT is arms-down,
  ours is T-pose, so arm joints score as misses).
- **Rig->motion**: clips baked via absolute frame-1 retarget, facing-aligned
  (measured head axis), pelvis root-drift removal, 75 deg measured arm hang,
  8 clips (idle/walk/run + tennis ready/forehand/backhand/lob/serve).
  Finger retarget fixed 2026-11-29: parent-relative rotation delta re-based
  onto dst parent rest frame (was: absolute source pose copy embedding
  Mixamo's palm-down rest, 97-127 deg off mesh-fitted fingers -> claws).
- **Hands specifically (the pain point)**: raw AI sculptures arrive with
  fused/cracked digits; `--freeze-fingers` (default for raw models) holds
  measured rest and fixes Walk/Run/Serve (verified pixal3d_00016-raw,
  2026-11-28). Measured finger bones are fitted to mesh (not Mixamo rest),
  so absolute Mixamo finger poses never transfer directly. Editing loop:
  viewer hand editor (bones-only skin mode) -> `apply_bone_edits.py`
  (rewrites IBMs; newest: re-weights hand region by default) -> re-bake.
  edited4 (frozen, round-4 edits): Walk f12 p99 1.15 / max 2.77; edited5
  (unfrozen + re-weight): p99 1.48 / max 3.17 vs 2.29 / 6.75 without
  re-weight. vision_analyze over-reads clay-render cracks as tears at close
  zoom — trust the edge-stretch metric (bench_frames), not the eye.
- **Gates**: `validate_rigged.py` (hierarchy, unit-sum weights, no degenerate
  faces, playable clips) PASS on shipped assets; `motion_contracts.py`
  per-clip metrics (toe_drop etc.); `bench_frames.py` edge-stretch p99/max.
  No hand-specific hard gate exists yet.
- **FT track**: pipeline is the FT target; trace corpus rebuilt; Stage
  gating (hand_qa, face_qa, ht_gate) now feeds `failure_classes`
  (image_quality, fused_hands, facial_detail, ...) so the orchestrator
  learns when to regenerate vs proceed.

Honest summary: the torso/limb rig is solved well enough to ship (63-bone
Mixamo-compatible, validator PASS, releases play). Hands are not solved —
we survive them by (a) refusing fused sources at stage 1,
(b) mesh-fitted finger bones + delta retarget for pre-rigged inputs,
(c) freeze-fingers for raw sculptures, (d) human-in-loop edits for the
residual cases. That is three containment layers, not a solution.

## 2. Root causes for the hands/fingers failure class

1. **Single-view generation cannot invent separated digits.** Any digit
   touching in the source image arrives merged in the mesh. Weld hides the
   duplicates but cannot change topology. No rig algorithm recovers
   articulation from geometry that isn't there. (Hence `hand_qa`.)
2. **Finger joint inference is weak.** PCA + 1D k-means over the distal hand
   (needs >=300 hand verts, >=60 distal pts, u>0 percentile) degrades
   gracefully to a procedural fan — which is exactly the claw-pose failure,
   just renamed. Thumb identified as shortest digit (usually true, not always);
   no per-digit segmentation; mirrored-hand ordering is a special case.
3. **Finger skinning can't be resolved by the voxel proxy.** Bone-heat was
   designed for limbs; 1.2 cm voxels cannot see a 1 cm digit. The
   `weight_hands` segment-tube assignment is a proximity heuristic; the
   edited5 win (re-weight after edits) measured that this is the binding
   constraint, not the bones.
4. **Rest-frame mismatch with Mixamo clips.** Mixamo animates 40 finger
   bones from its own palm-down rest; our mesh-fitted rest differs by
   97-127 deg per digit. The 2026-11-29 delta retarget fixes the mapping
   math, but if the mesh's digits are fused or webbed, "correct" rotations
   still tear faces. Freeze-fingers is the honest containment, not a cure.
5. **Texture/detail floor.** Sub-2% low-contrast features (pupils, mouth)
   don't survive projection; the same floor applies to phalange gaps and
   fingernail separation in the atlas. Hand shape quality tracks the
   source image, not the rig.

## 3. Proposed improvements

Grouped by stage. Each item names the change, the reason, and the cost.

### 3.1 Stage 1 — text -> image

- **Pose-lock the image with a ControlNet, not just prompt wording.** The
  v3 prompt asks for splayed fingers but the generator free-samples pose;
  adding OpenPose/DWPose (or a T-pose depth map) ControlNet to the ComfyUI
  workflow forces separated digits and arms-horizontal composition. This is
  the highest-leverage, zero-rig change available: it attacks cause #1 at
  the only point where it's cheap. `hand_qa.py` remains the backstop.
- **Prompt for relaxed, slightly curled fingers** (not "spread apart /
  starfish") — splayed T-pose hands read as claws both in rest renders and
  in animated frames, and invite the mesh to web digits (tent) to satisfy the
  prompt. Keep "all five digits visible and separated"; drop the spread
  emphasis; A/B on hand_qa min-gap verdict.
- **Extend hand_qa** with blob aspect (finger-region height/width) and a
  palms-facing-camera check; return UNCERTAIN (not FUSED) on busy backgrounds,
  keep the strict-exit semantics for trace_gen. Add an equivalent foot_qa
  gate later (toe_drop contract already measures feet).
- **Multi-view conditioning** (front + both palm views) if the generator
  supports it — the front view is the binding constraint for hands; a palm
  view resolves digit ordering/thumb side. (Pixal3D/TRELLIS don't consume
  multi-view today; this is a watch item with Hunyuan3D-2mv / TRELLIS-2.)

### 3.2 Stage 2 — image -> 3D

- **Finish the pixal3d vs stable-fast-3d A/B** (env-gated `image_to_3d.py`
  exists; decide with a fixed golden set — see 3.5 — not per-asset taste).
  Score on: boundary fraction after weld, nonmanifold edges, hand-region
  digit separability (proxy-hand audit), face feature survival (face_qa),
  then rig stretch p99. pixal3d ultra may still win on shape fidelity; SF3D
  wins on remesh cleanliness (8k verts vs 400k) — the right call is a
  documented, measured default, not a flip.
- **Consider TRELLIS 1.0 / Hunyuan3D-2 via ComfyUI-3D-Pack** as alternates in
  the same A/B (docs/goal-2026-11-26-repo-integration.md already reserves
  them). Hunyuan3D-2 is production-licensed (Tencent Hunyuan License —
  check ship terms) and produces PBR texture + a cleaner mesh; worth one
  documented experiment each, not a swap-in.
- **AniGen (VAST, image->rigged end-to-end)**: blocked here — CUDA-only
  extensions (tiny-cuda-nn, cuBVH) and cuBVH's non-commercial license.
  Research pilot on the CUDA box (RTX 3060) is legitimate for evaluation; DO NOT
  ship derived assets. Revisit if ROCm ports land or a CUDA+commercial
  cleared box appears. Watch the HF demo for quality signals.
- **Ban list stays**: sam-3d-objects and MeshAnythingV2 (licenses); no
  changing.
- **Mesh hygiene is a precondition, not a stage.** Keep weld as the default;
  keep `--remesh` only for the Rigify chain; record boundary-edge counts in
  the report (00016 measured 112k->17 — that number belongs in the golden
  corpus record).

### 3.3 Stage 3 — mesh -> rig (core)

- **Promote UniRig to the primary rig method behind `--rig-method unirig`.**
  Same env-gate pattern as `--unwrap-engine` / image_to_3d: default
  unchanged, external binary resolved and availability-checked first, clear
  error if absent. Port `~/git/vtuber-rigging/scripts/unirig_conform.py`
  (predict -> conform to the 63-bone Mixamo hierarchy -> finger chains) into
  this repo as a conform stage for boneless input — the existing conform
  expects a source skin (VRM identity rest) and therefore does NOT run on
  pixal3d sculptures; the boneless path needs UniRig's npz skeleton+skinning
  output conforming directly to Mixamo names, which is new work (bounded:
  the npz parsing and name mapping exist in `riganything_to_vrm.py` /
  `export_anymate.py` as templates).
- **Skinning: use UniRig's learned skin weights for the hand region**
  (and eventually everywhere) instead of bone-heat/proximity. UniRig's
  cross-attention skinner is purpose-built for clothing/topology cases that
  defeat bone-heat — including merged fingers. If global swap is too big a
  step, hybrid: UniRig weights for hands+toes, bone-heat for the torso.
  Measure with bench_frames (hand-vertex stretch, §3.4), not by eye.
- **RigAnything as an ensemble/arbitrator, not a second default.** It
  predicts arbitrary-pose meshes in <2 s with diffusion joint sampling;
  run it as a cross-check on golden assets; where UniRig and RigAnything
  disagree on a chain's joint placement by >N cm, flag the asset for
  hand-editor review instead of silently picking one.
- **SkinTokens (UniRig successor)**: vendor-reported +98-133% skinning and
  +17-22% bone prediction over Rig-XL baselines. Evaluate when checkpoints
  are public; same `--rig-method` harness, no structural change.
- **Deterministic upgrades (valid under any learned path, and as the CPU
  fallback):**
  - **Per-digit segmentation before fitting.** Replace the global 1D
    5-cluster split with: erosion/watershed on the distal hand mask (scipy
    `ndimage.label` after eroding the palm-bridge), per-digit point clouds,
    PCA fit per digit. Same code shape as `measure_hand_specs`, strictly
    more robust on webbed/tented digits; falls back to current behavior when
    fewer than 5 clean blobs are found (paddle) and marks the asset
    `hands: unmeasurable` in the report rather than guessing.
  - **Thumb plane handling.** Identify thumb by palmar offset (lateral
    sign) rather than shortest-digit; current heuristic breaks on mitten
    meshes where all digits are equal length.
  - **Template weight transfer (new, high value).** Deform Mixamo `X Bot`
    (ships in `assets/mixamo/`, rigged with production finger weights) onto
    the sculpt: normalize to the sculpt's height (as build-canonical already
    scales 2.0x), align by measured landmarks (shoulder/hip/wrist), then
    non-rigid align (coherent point drift, `pip install cpd` or hand-rolled
    Kabsch+TPS) and transfer vertex weights by 1-3 nearest neighbors in
    position space. Mixamo's X Bot hand skinning is expert-grade and is the
    exact distribution our clips animates; this turns "weights that survive
    Walk" into a solved problem for meshes that accept the registration.
    Fallback to current `weight_hands` when registration residual > threshold.
  - **MANO/smplx as a hand prior (research path, not shipped).** `pip
    install smplx`; fit hand shape betas + pose to the palm region (Chamfer
    against trimesh of the hand). Yields digit directions/positions even on
    paddle hands and a sanity check on the PCA fit. MANO weights are
    registration-gated research assets — fine for local measurement, DO NOT
    ship them inside pipeline artifacts or commit them.
  - **Keep `--freeze-fingers` as the last-resort gate**, now with an
    explicit retirement criterion: on the golden set, if the learned-skin
    path passes the hand stretch gate (§3.4) for 3 consecutive releases,
    freeze-fingers default flips to opt-in.

### 3.4 Stage 4 — rig -> motion

- **Finalized finger retarget stays** (parent-relative delta vs anchor;
  measured ~5 deg real curl at Walk f12; 0.0 deg injection at anchor).
  Extend it with a **per-digit curl clamp** applied as fcurve post-process:
  clamp index/middle/ring/pinky curl to mesh-consistent limits measured
  from the skinning response (start at 20-25 deg; refine per asset from the
  `hand_qa` + stretch data) — bounds worst-case tears on borderline meshes
  without freezing. Record the clamp in `motion_contracts` as `curl_max`.
- **New hard gate: hand-region edge-stretch.** Extend `bench_frames.py`
  (or add to `motion_contracts.py`) to compute p99/max/%>1.5x stretch for
  the union of hand vertex groups across sampled frames of every Mixamo
  clip. Threshold: p99 <= 1.6x, %>1.5 <= 1% (aligned with `arms_up` quality
  SUSPECT thresholds). Wire as an optional `--hand-gate` in
  `validate_rigged.py` (opt-in first, required for golden assets).
- **Automatic hand closeup renders** at Walk f8/f12 and Run f12 (headless
  Blender, fixed camera framing the right hand) saved per asset; review the
  metric, not the image (vision over-reads clay cracks — measured on
  edited3/edited4). Keep the renders as release evidence.
- **Clip-count accuracy.** "8 clips PASS" is necessary, not sufficient; add
  per-clip finger-activity summaries to `motion_contracts` output so the FT
  orchestrator and the release review can see which clips actually move
  fingers (Idle/Walk/Run do; tennis strokes barely do) and so we don't
  spend gate time "verifying" static fingers.
- **Correction path stays first-class.** Viewer hand editor -> export
  bone-edits.json -> `apply_bone_edits.py` (now re-weights by default;
  `--no-reweight-hands` opts out) -> re-bake. With the §3.3/3.4 gates in
  place this shrinks to the residual "portrait-tier" assets instead of the
  default path.

### 3.5 Accuracy spine — evaluation and benchmarks

This is what makes "with accuracy" measurable rather than aspirational:

- **Golden asset set (committed metrics, GLBs untracked)**: pixal3d_00016
  (clay, worst-case hands), anymate_3130 (tranche top GT), anymate_1181
  (low GT coverage), man3 (refine lineage), cyborg (clothing), mage_simple
  (robe). For each: joint chamfer / precision@0.1 / recall (pose-normalized,
  the Anymate convention), bone-length W1 vs GT (as in the 2026-11-21 doc),
  skinning L1 via Anymate's Evaluate.py, hand-vertex stretch p99/max,
  digit-chain alignment error (knuckles + direction angle vs GT fingers).
  **Finger metrics are not currently measured anywhere — that is the single
  most important benchmark gap to close.**
- **`scripts/benchmark_rig.py`**: runs the whole of the above on a
  tranche (the 116 imported canonical GLBs are already the corpus) and
  writes `docs/anymate-tranche-scores.json` in the same shape. Gate: no
  release may regress mean landmark dist or hand p99 vs the recorded
  baseline without a written rationale in the report.
- **`scripts/finger_audit.py` (mesh-side hand_qa)**: voxel/proxy audit of
  the generated 3D — count resolvable digit blobs in the distal hand,
  measure inter-digit gaps, report `hands: resolvable | paddle | cracked`.
  This moves the fused-hand failure left (cheap reject before rig spend)
  and gives image_qa->hand_qa->finger_audit a clean 3-stage hand gate.
- **Failure classes**: add `bone_fit_fail` (UniRig/conformer residual too
  high) and `hand_tear` (stretch gate breach) alongside `fused_hands` so
  the FT orchestrator learns the full taxonomy; regenerate/route/escalate
  decisions depend on that distinction.
- **Report honesty**: keep the report's `quality` block (arm correction
  deg, stretch p99, SUSPECT flags) and add `hands` (audit verdict +
  finger-fit residual + stretch gate). Releases ship with the report; the
  validator is necessary but not sufficient evidence.

### 3.6 Dependencies / libraries to add

- UniRig (MIT) — already on the ROCm box; this repo needs the env-gated
  caller + conform port (§3.3), not a reinstall.
- SkinTokens — watch; integrate through the same harness.
- Anymate (yfde/Anymate) — benchmark harness only (joint/connectivity/
  skinning metrics + its test set); check license before vendoring any
  code; otherwise shell out.
- trimesh, scipy (label/watershed), scikit-learn — present transitively;
  pin in the repo's requirements once the new stages land.
- smplx/MANO — optional research measurement tool; never committed, never
  shipped.
- open3d — optional, for surface-distance registration residuals if CPD
  disappoints; trimesh+scipy is enough to start.
- ControlNet (ComfyUI: control_v11p / DWPose) — stage-1, no pipeline code.
- New: hand stretch gate in `bench_frames.py` / `motion_contracts.py` — pure
  numpy/bpy, no new deps.

### 3.7 End-to-end architectures (pick by evidence, not preference)

- **Path A (learned primary)**: ControlNet-locked prompt -> pixal3d/SF3D ->
  weld -> UniRig (skeleton + skin) -> conform to Mixamo 63-bone -> delta
  retarget bake -> stretch + hand gates -> release. Highest ceiling; needs
  the GPU boxes time; conform is the new engineering.
- **Path B (deterministic fallback, current default)**: as today (geometry
  rig + bone-heat + weight_hands + freeze-fingers) + §3.3 deterministic
  upgrades + §3.4 gates. CPU-only, always works, lower ceiling.
- **Path C (human-in-loop residue)**: viewer edits -> re-weight -> re-bake.
  Keep as the correction UI for the 5-15% of assets that fail Path A/B
  gates; already proven (edited4/edited5).
- **Path D (future, generative rigged)**: AniGen image->rigged; blocked on
  CUDA + license; watch only.
- Mixamo X Bot weight transfer (§3.3) slots into A or B as the hand skinner.

## 4. Sequencing

Phase 1 (days) — measure first:
- `scripts/benchmark_rig.py` (golden set + Anymate tranche; finger metrics).
- `scripts/finger_audit.py` (mesh-side gate) + `hands` block in reports.
- Hand-stretch gate in `motion_contracts.py` (`--hand-gate` opt-in).
- Stage-1 prompt A/B: curled-finger wording; ControlNet trial render set;
  hand_qa min-gap stats on both variants.

Phase 2 (1-2 weeks) — rig method:
- `--rig-method unirig` env-gated; conform-for-boneless port; golden A/B vs
  geometry path (validation, stretch, finger metrics, release readiness).
- Template weight transfer prototype (X Bot -> 00016 + cyborg); measure.
- Flip freeze-fingers to opt-in only if golden passes; else keep default.

Phase 3 — close the loop:
- curl clamp post-process; per-digit segmentation; finger-audit wired into
  `trace_gen.py` between hand_qa and auto_rig; failure classes extended.
- FT corpus regeneration against the new pipeline; note in
  `docs/trace-gen-design.md`.
- Evaluate SkinTokens / AniGen-on-the-CUDA-box as evidence arrives.

Phase 4 — ship:
- Release report with golden metrics; retire the wrap-and-hope finger
  handling; keep freeze-fingers as documented last resort.

## 5. Risks and honest limits

- Single-view generation cannot invent separated digits — Stage 1 is the
  only place this is cheap. Everything downstream is damage control.
- Clay renders read as torn at close zoom; vision models over-call it.
  Metrics (stretch, gap fraction, containment) are the gate; renders are
  evidence, not verdicts.
- UniRig/SkinTokens numbers are vendor-reported; our GT tranche is the
  arbiter, and pose conventions (T-pose vs arms-down) inflate misses —
  normalize before comparing.
- Template transfer fails on non-humanoid archetypes and heavy clothing
  (sails of 00016-image17); keep the fallback, don't delete the geometry
  path.
- Licenses: UniRig MIT (fine); Anymate demo/CUDA strings (benchmark only);
  AniGen cuBVH non-commercial (no ship); MANO research-only.
- GPU contention on the GPU boxes (LLMs resident); UniRig on the ROCm box
  runs fine today but schedule batch runs off-peak.
- The FT orchestrator only learns what the failure taxonomy names — add
  `bone_fit_fail` / `hand_tear` or it will keep choosing freeze-fingers.

## 6. What this proposal deliberately does NOT do

- No prod changes, no commits, no pipeline edits in this pass.
- No commitment to a school of thought before the Phase-1 numbers exist;
  UniRig promotion is a hypothesis with a measurement plan, not a mandate.
- No new app deploys; Tennis/neon-district consumers are unaffected.
