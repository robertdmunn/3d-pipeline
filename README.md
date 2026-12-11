# 3d-pipeline — prompt→image→3D→rig→motion

The shared 3D character-asset pipeline for the Peopoli games. Everything that
turns a sculpture (or a finished rigged VRM) into a game-ready rigged GLB —
probe → mesh prep → geometry rig → clip bake → validate → report — lives
here. Consumers keep working by importing it, never by forking it.

## Layout

- `scripts/auto_rig.py` — one CLI for every input class (see below)
- `scripts/build-canonical.py` — geometry-inspection rig (voxel occupancy +
  slice analysis + medial-axis landmarks) for boneless sculptures
- `scripts/bake_clips.py` — Mixamo clip bake (absolute frame-1 retarget +
  facing alignment + pelvis translation + in-place root motion) + authored
  tennis strokes + VRM→Mixamo rename + spine/rigid-eye fixups
- `scripts/rigify_chain.py` / `rigify_pipeline.py` — mesh-prep → Rigify path
- `scripts/mesh_prep.py` — weld gaps / AutoRemesher cleanup
- `scripts/validate_rigged.py` — hard gate (complete hierarchy, unit-sum
  weights, no degenerate faces, playable clips)
- `scripts/image_qa.py` — stage-1 guard (sharpness/resolution/figure/exposure
  on the source image, before any GPU spend)
- `scripts/hand_qa.py` — source-image gate that fingers are visibly
  separated; `IMAGE --strict` exits 1 on a high-confidence fused hand (plain
  background + T-pose required, otherwise UNCERTAIN). Hard-enforced as the
  `hand_qa` stage in `trace_gen.py` captures: a FUSED verdict fails the
  capture (`failure_classes: ["fused_hands"]`) and every later stage is
  skipped — regenerate the image rather than rigging a paddle. Prompt
  wording lives in `docs/stage1-prompt-v2.md` under the v3 hand rule.
- `scripts/finger_audit.py` — mesh-side hand audit (Blender headless): distal-hand digit separability, RESOLVABLE/PARTIAL/PADDLE verdicts; `--strict` exits 1 on PADDLE
- `scripts/benchmark_rig.py` — pose-normalized rig-vs-Anymate-GT accuracy benchmark (pure python); writes docs/benchmark-rig-*.json; finger chains and len_w1 tracked per asset
- `scripts/image_to_3d.py` — stage: image -> 3D mesh via stable-fast-3d
  (env-gated: STABLE_FAST_3D / STABLE_FAST_3D_PYTHON; A/B undecided — see
  docs/goal-2026-11-26-repo-integration.md). Defaults to the fork's
  `--source-color` projection and a 2048 texture atlas so face/hands/feet keep
  the source image's detail; `--no-source-color` restores the old triplane-only
  albedo. `--detail low|high|ultra` selects the whole preset (low: 512 cond /
  1024 atlas / 160 grid / triplane color; high, the default: 768 cond / 2048
  atlas / source color / 160 grid; ultra: high + refined 320 grid, ~14 GB
  VRAM); explicit per-flag overrides win, including `--isosurface-resolution`
  and `--face-depth-scale` (off by default — the global shrink flattened the
  upper torso, so use it only with a narrow, explicitly tested value).
- `scripts/face_qa.py` / `ht_gate.py` / `clothing_springs.py` /
  `refine_verify.py` / `ht_tone_calibrate.py` — QA / refine stages
- `scripts/rig_benchmark.py` / `riganything_to_vrm.py` / `bench_frames.py` /
  `compare_*.py` — rig-quality measurement (Anymate compare)
- `scripts/trace_gen.py` / `build_ft_dataset.py` / `capture_*.sh` — the
  fine-tuning trace corpus (the FT target: orchestrating this pipeline)
- `web/` — rigged-asset viewer (three.js): gallery of assets/rigged/*.glb with
  clip playback; `scripts/build_viewer_manifest.py` regenerates the manifest
  (web/manifest.json). `web/serve.mjs` serves the repo root. The **hand editor**
  (focus L/R hand, drag joints, shift-drag to roll, export edits) lets you fix
  finger bone alignment visually; `scripts/apply_bone_edits.py` bakes the
  exported `bone-edits.json` back into a canonical GLB. See "Hand editing" below.
- `traces/` — FT corpus (JSONL, re-generated against the new pipeline)

## Usage

```bash
python3 scripts/auto_rig.py --model <input> --name <name> --no-render
# seed trace capture (corpus regeneration against THIS pipeline):
python3 scripts/trace_gen.py --asset assets/samples/<x>.vrm --name <x>
# viewer: serve the rigged-asset gallery + clip playback
python3 scripts/build_viewer_manifest.py
node web/serve.mjs            # http://localhost:8417/web/
```

Environment: `BLENDER` (default `blender`), `PIPELINE_REPO` (this repo),
`AVATARFORGE` (body/garment engine — only where avatarforge's own models
are built), `VTUBER` / `VTUBER_REPO` (pixel-tier QA + app repo paths),
`MIXAMO_DIR` (Mixamo FBX assets, default this repo's `assets/mixamo/`,
falling back to avatarforge's).

### Horizontal-arm landmark gate

`build-canonical.py` traces arm joints from per-height slices, which assumes
hanging arms. On a T-pose input every slice through the arm contains the whole
outstretched limb, so the traced "wrist" lands mid-arm and the forearm folds
back toward the torso. `tpose_normalise` then rotates it >100°, dragging the
chest into flat sails (measured on `image17`: 137° fold, 1.88x arm stretch).
When arms are high and outward-going but elbow→wrist points back >90°, the
gate replaces those joints with the symmetric horizontal-centreline
measurement before skinning. The rig report records `armLandmarkGate` and
`quality`; the build prints SUSPECT when arm rest correction exceeds 80° or
arm pose stretch exceeds 1.6x, and `auto_rig.py` forwards that to its report
as a warning. The mesh itself is never modified by this gate — a raw-mesh
render is the way to tell a generator fault from a rigging fault.

### Shrinking high-fidelity GLBs

Pixal3d output can be ~45 MB (400k verts / 700k tris and 4096² textures),
far above a game-ready budget. `scripts/shrink_glb.py` (headless Blender,
plain collapse decimation) and `scripts/shrink_glb_textures.py` (texture
downscale + GLB buffer repack) reduce it without visible loss at face / hand /
foot closeups:

```bash
blender -b --python scripts/shrink_glb.py -- IN.glb STAGE.glb --ratio 0.25
python3 scripts/shrink_glb_textures.py STAGE.glb OUT.glb \
    --base 2048 --orm 1024 --normal 1024 --base-jpeg
```

Measured on `ComfyUI_00011.glb`: 45 MB → 8.9 MB (401k → 136k verts; base
4096 PNG → 2048 JPEG q92, ORM → 1024 PNG, normal → 1024 PNG). A fully
lossless variant (ratio 0.35, base/ORM 2048 PNG, normal 1024 PNG) is 15 MB
and looks identical to the original at the tested closeups. Region-guarded
decimation was tried and rejected — it tore the shins and face — so the
shrink script uses uniform decimation only.

When you rig the shrunk mesh, pass `--weld-export` to `auto_rig.py`. Dense
sculpt imports arrive with nearly every face marked flat-shaded, and the glTF
exporter splits one vertex per corner (136k → 524k); the bake-time weld +
smooth-shade pass brings the rigged GLB from ~50 MB to ~17 MB with the same
136k skinned verts.

### Front/back facing correction

Generated canonical rigs face -Y in Blender (toe direction: +Z in glTF), while
Mixamo FBX bone bases and the authored tennis pose dictionaries are written
for +Y. The retarget then ships every clip front-to-back — the recurring
"moonwalk / reversed strokes" report. `auto_rig.py` now passes `--flip-facing`
to the bake for every raw generated model (VRM/pre-rigged inputs are unchanged;
`--no-flip-facing` opts out), which:

- applies one 180 deg Z correction to the retargeted bone basis (the legacy
  gait-only half-turn for genuinely opposite-facing rigs still applies and
  cannot double up),
- mirrors the authored aim vectors, elbow flex axis and hip offsets,
- extrapolates the arm-swing delta from the hang baseline so arm/leg coupling
  survives the flip instead of inverting. Run's swing weight is raised to 0.60
  under the flip, which keeps contra-coupling above the contract threshold on
  high-detail meshes with slightly different arm landmarks.
- freezes the toe bones for raw generated models (`--no-freeze-toes` to opt
  out). Geometry-rigged toe pivots sit at the toe tip, and absolute Mixamo toe
  rotations folded the big toe down 148–177° in Walk/Run; held in the foot
  frame the rotation is 0° and all contracts still pass.
- `--mixamo-head-pivot` is the real head-twist fix, now the default for raw
  generated models (`--no-mixamo-head-pivot` to opt out). Measured against
  `assets/mixamo/running.fbx`, Mixamo starts the Head bone at ~0.88 of height
  (skull base, ~1.60 m normalised); the geometry tracer put ours at 1.69 m,
  leaving the entire jaw below the Head pivot. Mixamo's Run source itself
  turns the head 22°, so the jaw sheared against Neck/Spine2. Placing the
  joints at Mixamo proportions took jaw Head weight to 0.97 with zero lagging
  verts and cut worst face edge stretch from 9.2x to 1.9x (edges >1.3x: 357 →
  74), with no contract regressions. `--head-face-rigid` is an optional extra
  for sculpts whose jaw still lags after the pivot fix. A pre-bake gate records
  `headPivot.rawRatio` / `finalRatio` / `neckGap` in the rig and auto_rig
  reports, and warns when the source pivot is too high and the correction was
  disabled.

  - `--measure-fingers` is the default for raw sculptures: finger joints are
    fitted to PCA clusters of the actual hand mesh (five digit axes, per-digit
    lengths) instead of fixed offsets; `--no-measure-fingers` restores the
    procedural fan. Paddle hands still bind cleanly to the fitted chains.
  - Finger bones now match the Mixamo **chain and naming convention**: four
    phalanges per digit in a real parent chain (`LeftHand -> LeftHandIndex1
    -> ... -> LeftHandIndex4`), 20 per hand instead of 15 sibling phalanges
    named `LeftIndex1..3`. Knuckle/direction are still fitted to the mesh so
    weights bind; only segment proportions and the hierarchy follow Mixamo
    (measured from `idle.fbx`). The baker maps both the new names and legacy
    3-phalanx rigs, so older assets keep working.
  - Finger curl in `bake_clips.py` uses a per-hand flexion axis derived from
    the index direction and index→pinky spread, so splayed palms curl inward.
  - `--freeze-fingers` is the default for raw sculptures (like
    `--freeze-toes`; `--no-freeze-fingers` opts out). Measured finger bones
    are still created and still weight the hand mesh, but the Mixamo source
    phalanges do not drive them: AI-sculpt fingers are fused low-resolution
    shards, and bending them tears the hand even though the source clips are
    effectively static-handed. With fingers held at their measured rest the
    mesh stays intact in every clip; pre-rigged inputs (with real, separable
    fingers) keep animated fingers.
  - The finger retarget is rest-orientation aware (2026-11-29): each phalanx
    copies its source-parent-relative rotation delta (vs the same anchor
    frame the arms use) re-based onto the destination parent's rest frame.
    The previous formula copied the source's absolute hand-relative pose,
    which embeds Mixamo's horizontal-finger rest — on mesh-fitted fingers
    (hanging ~100 deg differently, measured per digit) every phalanx snapped
    away from the mesh into claws whenever `--no-freeze-fingers` animated
    them. With the delta mapping, animated fingers stay on the mesh and bend
    only by the source's motion (pixal3d_00016: 0.0 deg injection at the
    anchor frame, ~5 deg of real curl by Walk frame 12); `pixal3d_00016-mixamo`
    is baked with `--no-freeze-fingers` on that basis.
  - `--no-straighten` skips the mesh straightening pass. On dense pixal3d
    sculpts that pass shears hand/foot vertices (the source limbs are already
    near-straight), producing bright seams at the fingers and toes; skipping it
    keeps the source extremity detail while the T-pose bake still runs.
- `--relax-extremities [--relax-iterations N]` applies local Taubin smoothing
  to foot/hand weights after the T-pose bake; it did not remove the static
  crease behind the toes (10 passes looked the same as 3), so that crease is
  in the source sculpt/normal data, not a weight seam.

The bake logs each `facing flip`, and `image17-report.json` records
`clipBake.flipFacing`. Gait validation, `motion_contracts.py` and the viewer
findings now measure fore/aft along the rig's own toe-derived forward vector,
not a hardcoded +Y, so a flipped clip is judged fairly. Verified on `image17`:
knee bend along model-forward went from -0.20 to +0.20 (Walk), contra-coupling
stays positive (+0.97 Walk), and all eight contract reports pass.

### Motion start-pose policy

`bake_clips.py` anchors each bone family to a source pose before retargeting a
Mixamo clip, because the clip's frame 1 is not always the pose its limbs are
authored from:

- `leg` → `bind` by default: walking/running FBXs start mid-stride, so using
  frame 1 as neutral would subtract the first-frame knee bend from every
  later frame and hyperextend the knee. The bind pose is straight, so the
  motion's absolute bend is preserved.
- `arm` and `core` → `first`: these carry FBX bind-convention offsets that a
  glTF/VRM rest does not have; frame 1 makes them cancel out.

`CLIP_START_ANCHOR_OVERRIDES` in `scripts/bake_clips.py` holds the per-motion
exceptions (idle and the turn/stop clips use `first` for legs — their frame 1
is already neutral). Every bake runs `validate_limb_start`, which logs a WARN
if the first frame bends a knee backward, so a wrong anchor is caught at bake
time instead of showing up as a bad-looking gait in the viewer. To add a new
motion, put its FBX in `assets/mixamo/`, add it to `MIXAMO_SOURCES`, bake once,
and set the override if the validator reports a wrong start.

A few other rig-dependent assumptions were removed from the retarget:

- The 180 deg walk/run flip is applied only when `facing_alignment` actually
  measured an opposite-facing source (the usual -180 deg). Rigs without
  detectable shoulders fall back to identity alignment; flipping those made
  the custom man3 rigs walk backwards. The bake log now prints `gait flip:
  yes/no` and the measured alignment for every clip.
- The arm hang is measured from each rig's own rest limb direction
  (`measured_hang`) instead of a hardcoded world-Y quaternion. That quaternion
  only suited T-pose rigs with one handedness; on rigs with tilted or mirrored
  arm rests it lifted the arms into the air.
- `arm_swing` scales the source's arm swing (Idle 0.25, Walk 0.35, Run 0.35)
  so the hands stay near the hips instead of swinging through the torso;
  `shoulder_swing` damps the shoulders separately (Run 0.20), which were the
  remaining source of exaggerated run motion. Leaf bones inherit their
  parent chain's limb direction so the wrist is not flipped by the hang.
- Hand bones follow the forearm's frame instead of getting their own hang,
  so the palms no longer sit at 90 deg to the arm with fingers splayed.
  Index/middle/ring/pinky bones are kept through `to_mixamo_names` (they were
  being merged into the hand, baking the splay into the mesh) and get a
  gentle 20 deg curl in both retargeted and authored clips.

### Motion contracts

`scripts/motion_contracts.py` holds model-independent rules describing what
each motion archetype should look like mechanically, and evaluates them on
the baked joint positions (no source FBX or target rig needed). Rules cover
foot contact (toe/ankle ratio plus flat-foot frames), contralateral arm/leg
coupling (correlation, so an arms-with-legs gait fails), elbow flexion ranges
per motion, finger curl, knee hyperextension and available joint metrics.

Every bake writes `<output>.glb.contracts.json` next to the GLB and logs a
short summary. To re-check an existing GLB without re-baking:

```bash
blender -b --python scripts/motion_contracts.py -- --glb assets/rigged/avatarsample_c.glb
```

A rule that cannot be measured on a rig (e.g. finger curl when the rig has no
finger bones) is reported as `skip`, not a failure. This is the general
diagnostic layer: add a rule once and every rig gets checked against it.

### Rig archetype classification

`scripts/rig_archetype.py` classifies a rig by bone topology and names —
humanoid, quadruped, avian, aquatic, machine (wheels), abstract — and returns
the evidence. The humanoid rule set in `motion_contracts.py` is unchanged;
non-humanoid rigs get their own per-archetype rules:

- **quadruped** — foot contact ratio (multi-foot stance), diagonal footfall /
  lateral footfall gait sequence, spine not collapsing, tail inertia damping
- **avian** — two legs + wing-flap symmetry, body pitch vs flap phase
- **machine** — joint continuity, wheel rotation sign vs travel direction, no
  knee rules
- **aquatic / abstract** — no self-intersection, joint continuity, no
  frame-to-frame teleportation

`motion_contracts.py` --force-archetype <kind> overrides the classifier for
auditing a rig forced into a different class. Archetype-aware findings carry
`frame` and `bones` annotations for viewer highlighting.

### Repair registry

Known failure classes map to explicit bake-time repairs in
`scripts/motion_repairs.py` — foot-flat violations → `toe-drop` (drop
foot/toe aims), arm-coupling violations → `face-arms` (force the 180 deg
facing alignment), knee hyperextension → `leg-bind` (anchor legs to bind
pose). Repairs ride the bake through `bake_clips.py --repair <ids>`
(propagated by `auto_rig.py --repair`) and are never silent defaults:

```bash
blender -b --python scripts/motion_repairs.py -- \
  --report assets/rigged/<name>.glb.contracts.json \
  --model <source.glb>          # dry-run: prints the re-bake commands
# apply:
blender -b --python scripts/motion_repairs.py -- \
  --report <report> --model <source> --apply --clip <Clip_Name>
```

`--apply` re-runs the pipeline stage (fresh `<name>-<repair>.glb`, never
overwrites the original) and the resulting GLB must pass
`validate_rigged.py` like any other bake.

### Reference motions

`scripts/reference_motions.py` computes per-clip joint-angle curves per rig
(humanoid: knee/elbow flex, head pitch vs bind, hips height, torso pitch;
generic: root height, head/torso pitch) and derives a normative reference
from the corpus — per-frame median + MAD with target-excluded self-reference
— so an asset is scored against a library-derived reference instead of an
absolute band. No external/copyrighted datasets; the reference is built from
this repo's own rigged GLBs.

```bash
blender -b --python scripts/reference_motions.py -- --glb <glb>          # curves for one asset
blender -b --python scripts/reference_motions.py -- --library assets/rigged \
  --limit 10 --glb <asset.glb> --out /tmp/ref-report.json                 # reference + deviation scores
```

### Contract rewards (fine-tuning track)

`scripts/contract_rewards.py` joins the trace corpus (`traces/traces.jsonl`)
to the contract reports and produces an objective per-trace reward signal:
fail/warn severity, pass/fail against contracts, and per-outcome/archetype
aggregates. This is a measurement tool, not a training-target format — the
target format is still awaiting the user's call.

```bash
python3 scripts/contract_rewards.py [--out report.json]
```

### Viewer diagnostics

The three.js viewer (`web/`) reads `assets/rigged/<name>.glb.contracts.json`
next to the GLB (via `web/manifest.json`, which lists `archetype` and
`contracts` per asset) and surfaces the failure report in the clip column:
per-clip finding chips with severity, rule, frame and offending bones.
Clicking a finding jumps to the failing frame, pauses playback, and shows
red/amber markers on each offending bone; a translucent contact-plane grid
(toggle via the `contact plane` button) gives the reference foot plane.
``
Two calibrations now in the rules: elbow ranges reflect the Mixamo source's
own bend (~53 deg in Idle), and the knee rule measures deviation from each
rig's own rest knee placement with a 2.5 cm tolerance — an absolute forward
offset penalised rigs whose knees simply rest slightly further back.

### Authored pose feet

`authored_action` strips `foot`/`toes` aims from every authored pose. The pose
library aimed the foot forward, which tilted the toes up (heels-down stance)
and failed the `toe_drop` contract. Leaving the feet at their flat rest
orientation lets the crouch be absorbed by the knees instead.

### Hand editing (viewer → pipeline)

Finger bones fitted to an AI sculpture follow the mesh, so their rest
direction can differ from Mixamo's palm-down T-pose. Moving a bone to Mixamo's
world position would pull it off the mesh it weights — the useful degrees of
freedom are the joint **positions along the mesh** and the bone **roll**. Use
the viewer to adjust both visually:

1. Load a rigged asset and press **focus L hand** / **focus R hand** (the camera
   zooms to the hand at its rest pose and pauses playback).
2. Press **hand edit: on**. Orange spheres mark every finger joint (at the
   joint in *whole-bone* mode, at the distal end in *joint* mode); the two
   larger blue spheres are the **wrists** (`LeftHand` / `RightHand`), which are
   editable too.
3. Pick the **skin** mode:
   - **mesh follows** — normal skinning; dragging a bone deforms the mesh.
   - **bones only** — the inverse bind matrices are rewritten with each edit,
     so the mesh stays visually fixed while the bones move relative to it.
     Use this to re-position bones *inside* an existing mesh without dragging
     the surface around. Verified: a vertex weighted to the edited bone moved
     0.0 mm while its bone moved 12 mm.
4. Pick the **move** mode:
   - **whole bone** — drag a joint's own attachment point; that bone and its
     descendants move together (the parent stays put).
   - **joint (pin base)** — the bone's attachment stays exactly where it is;
     drag the distal joint instead. The bone swings/stretches to reach it and
     its children follow. Use this when you want to move a joint *independent*
     of where it is currently attached.
   Shift-drag rolls the bone about its own axis in either mode. **reset edits**
   restores the captured rest transforms.
5. **export edits** downloads `bone-edits.json`. The glTF node-local transforms
   are numerically identical to Blender's bone-local transforms, so the file
   carries both the new local position/quaternion and the rest values.

Bake the edits into a canonical GLB, then re-run the clip bake:

```bash
blender -b --python-exit-code 1 --python scripts/apply_bone_edits.py -- \
  --model assets/imported/NAME-canonical.glb \
  --edits bone-edits.json --out assets/imported/NAME-canonical.glb
# re-bake clips (auto_rig.py --name NAME ...) and validate as usual
```

`apply_bone_edits.py` applies each edit as a local delta, then runs *pose →
rest* so the mesh stays undeformed at rest and the exporter writes matching
inverse bind matrices. Verified on `pixal3d_00016-mixamo`: a dragged joint
moved as expected and the mesh bounding box/centroid were unchanged to 5
decimals.

It also **re-weights the hand region by default** (`--no-reweight-hands` opts
out; it only runs when the edit set touches hand bones): the wrist-ball
selection of `build-canonical.py`'s `weight_hands` is re-run against the
edited rest, so the skin follows the bones you moved instead of tearing
against their old weight fields. Measured on pixal3d_00016 with animated
fingers (Walk f12, hand-edge stretch): edited-but-not-re-weighted p99 2.29 /
max 6.75; re-weighted p99 1.48 / max 3.17 — level with the un-edited rig
(1.46 / 3.73).

## Relationship to the other projects

- **vtuber-rigging** — the live VTuber app. Consumes this pipeline's rigged
  GLBs and its trace corpus; keeps the app-side VRM tooling
  (`vrm_pipeline`/`vrm_refine`/`unirig_conform`/`mage_*`) and
  `scripts/glb_flip.py` (app-renderer convention). The historical
  `vtuber-rigging/scripts/auto_rig.py` path survives as a shim.
- **avatarforge** — body/garment engine + viewer. The geometry rig is
  shared (this pipeline's `build-canonical.py`); avatarforge re-roots its
  outputs with `--forge-root` (see `npm run build:canonical` there).
- **centre-court / neon-district** — games that consume rigged GLBs via
  `auto_rig.py`. Re-bake through this pipeline; do not fork its bake.
- **the FT corpus** — re-generated here; `traces/` is corpus data.