# Phase 2 — learned rig method (`--rig-method unirig`) (2026-12-07)

Executed per docs/rigging-accuracy-proposal-2026-12-06.md §4 Phase 2, first two
bullets: the `--rig-method unirig` env-gated path in this repo, and the
conform-for-boneless port. The template weight-transfer prototype and the
freeze-fingers default flip are NOT done (see "Decisions" — the flip criterion
requires a released gold asset passing the hand gate, which none does yet).
No commits made.

## What shipped

- `scripts/unirig_conform_mixamo.py` (new, Blender headless) — conform a
  boneless sculpture's UniRig prediction to the Mixamo 63-bone hierarchy.
  This is the boneless counterpart of the vtuber `unirig_conform.py` (which
  expects a source skin + VRM0 target and therefore does not run on pixal3d
  sculptures). Frame fits are vertex-cloud NN fits, no source skeleton needed:
  - orig->extract: 48 (axis-perm x signs) candidates, uniform scale from
    bbox span ratios, NN residual scored on 1500 samples; x-flip ambiguity on
    near-symmetric meshes resolved by a normals front-patch check.
  - extract->pred: uniform scale+translation (predictor centers/normalizes;
    identical-vertex-order case reduces to pure z-translation, verified by NN).
  - pred->skin: anisotropic bbox scale+translation on the joint bboxes
    (asserts mirror is not the better fit).
- Structural skeleton derivation on the prediction topology (z-up): spine
  chain (height-gaining narrow-centroid walk), arm attach fork (unique
  both-signs child), arm chains (shoulder/upper/lower=wrist fork), finger
  fans (5+: thumb = most-forward mean, rest ordered by forward; 4 fans:
  middle/ring/index/little by tip distance), leg chains (reach-the-floor
  rule off spine nodes). Mirrored from the vtuber conform, validated on
  man (59 bones) / mage / man3.
- Mixamo mapping: Hips=chain[0], Spine=chain[1], Spine1=chain[2],
  Spine2=nearest chain ancestor of the arm attach, Neck=chain[ai+1],
  Head=extended chain tip, HeadTop_End extrapolated. Finger fans ->
  Hand{Thumb,Index,Middle,Ring,Pinky}1..4 with the 4th phalanx extrapolated
  by one segment and its weight column copied from the distal phalanx
  (Mixamo needs 4 phalanges per digit to consume walking.fbx's ~400 finger
  fcurves). Leg chains -> UpLeg/Leg/Foot/ToeBase with measured snaps.
- Measured-anatomy snaps (orig frame, z-up; no-ops when the prediction
  already agrees, verified: man3 snaps []): hips crotch gap, spine-above-hips,
  thigh socket, neck min half-width line in the 0.72-0.92 H band, crown/nose
  median, foot clusters (ankle percentile 75, knee = ankle-hips midpoint),
  leg x from measured mid-leg columns, shoulder cap from the arm-column root
  nearest the neck (degenerate 2-node chains: elbow rebuilt at chord 0.54 +
  degenerate-column weight chord-split, both ported from the vtuber conform).
  `--skip-snaps`, `--skip-tpose`, `--skip-straighten`, `--swap-sides` flags.
- Weights: learned skin (32768 pts x N bones) transferred by 1-NN onto the
  source vertices, folded onto Mixamo columns (extras fold into nearest
  mapped ancestor), leg chains spliced with measured Gaussian tubes (the
  prediction drifts under clothing — same reason the vtuber conform splices),
  top-4 renormalized. Coverage 1.0 by construction; 4th-phalanx columns
  share their distal phalanx's mass.
- `scripts/auto_rig.py --rig-method geometry|unirig` (default geometry, env
  override UNIRIG_METHOD). Raw sculptures only (remesh still implies the
  Rigify chain). Flow: weld -> local Blender extract
  (`run_extract_blender.py`, BLENDER_PYDEPS fast_simplification) -> scp
  raw_data.npz -> the ROCm box inference (get_list + infer_skeleton.sh +
  infer_skin.sh, same scripts the vtuber path uses) -> scp predictions back
  -> conform -> bake (--flip-facing, --freeze-fingers as for any raw model)
  -> validator. Existing predictions in $UNIRIG_LOCAL/tmp/predictions/<name>
  are reused (extract+infer skipped). Failure is loud — the geometry path is
  never a silent fallback. Report carries `rigMethod` and the `unirigRig`
  stage (bones, coverage, weightSumMin, snaps, output) + `unirigLog`.
- `run_extract_blender.py` (UniRig clone, scripts_local/): hardcoded
  `/home/rmunn/git/UniRig` replaced by UNIRIG_LOCAL env (default the moved
  `~/git/third-party/UniRig`); the vtuber clone was moved without updating
  the wrapper.

## Test results (this session)

### man3 (existing UniRig predictions; boneless conform path exercised end-to-end)

`blender -b --python scripts/unirig_conform_mixamo.py -- --src
~/git/vtuber-rigging/assets/samples/man3.vrm --example man3 --out
assets/rigged/man3-unirig.glb`

- orig->extract fit: residual ~0.008 m; extract->pred: pure z-translation
  (spread 5.7e-03, NN med 0.0037); pred->skin: scale 2.048, residual 0.0000
  (mirror fit 1.55x worse).
- Topology: 46 predicted bones, spine chain [0..5], attach fork, 4/4 finger
  fans, legs [38..41]/[42..45]; side label from orig-frame subtree mean x
  (left = B, x +0.392 vs A -0.342).
- Snaps: NONE (prediction already agreed with the mesh — hips/legs/neck/head).
- Weights: coverage 1.0, rows [1.0, 1.0], dominant>0.9 0.28, mean active
  bones/vertex 2.32; near-zero columns: all four thumb phalanges both hands
  (learned thumb mass ~0 — thumb bones ride as rigid passengers; with
  --freeze-fingers they are held at rest anyway) and HeadTop_End (by design).
- 63 bones incl. HeadTop_End + 40 Mixamo finger bones; GLB export OK.
- Baked 8 clips (--freeze-fingers, --flip-facing), validator PASS
  (assets/rigged/man3-unirig-test-validate.json).
- motion_contracts --hand-gate: hand_p99 by clip (Walk 2.109, Run 2.053,
  Lob 5.611, Backhand 2.357, Forehand 2.448, Serve 5.823; tear15 max
  0.043..0.161) — fails the 1.6 default exactly like every current asset.
- knee_L/R_delta -0.051..-0.079 (Walk/Run) — the same contract that fails
  EVERY contract-carrying rig in the repo (GT-backed Anymate rigs measure
  -0.1..-0.39); threshold is systematically unmet pipeline-wide, not a
  unirig defect. Flag for the contracts owner; not calibrated here.
- finger_audit: LEFT PADDLE (0.0 mm min gap), RIGHT RESOLVABLE (0.0128 m).
  MAN3's mesh is the binding constraint — identical verdict class to the
  geometry path. Hands remain a stage-1 problem, not a rig problem.

### pixal3d_00016-unirig (golden asset, worst-case fused clay hands)

Input: assets/rigged/pixal3d_00016-raw-cleaned.glb (welded raw sculpture,
414k verts), run: `scripts/auto_rig.py --model ... --name pixal3d_00016-unirig
--rig-method unirig --no-weld --no-render`

UniRig extract (local Blender, 50k target faces, 25k verts) -> the ROCm box
inference of the 52-bone skeleton + 32768-pt skin -> SCP back -> conform.
First conform run FAILED with `KeyError: 'LeftForeArm'` — arm_parts()'s
outward-descend guards absolute |x| against 0.24, which cut the arms of

this horizontally-stretched pose at node 8 (x=0.473) before reaching
the fan fork at node 9: hand/lower collapsed to the elbow and finger fans
read R=1/L=1. FIX: drop the x cap (the <2-children stop already terminates
at the wrist). Re-run reused the cached predictions — no re-inference.
Second run PASSED end-to-end:

- Frame fits: orig->extract residual 0.0069 m (x-flip ambiguous under
  near-symmetric front; normals check flip=False 0.919/0.873);
  extract->pred pure uniform z-scale 2.244 (NN med 0.00000);
  pred->skin scale 1.0 (mirror 1.53x worse — NOT mirrored).
- Topology: 52 bones; spine chain [0..5]; arm fork at spine node 3;
  finger fans R=5/L=5 (thumb = most-forward mean y); legs R [48..51]/
  L [44..47]; side label left=A (subtree x +0.312 vs -0.346), swap=False.
- Weights: coverage 1.0, dominant>0.9 rate 0.21 (better spread than the
  geometry-rig blend), mean active bones/vertex 3.09; near-zero bones:
  'RightHandThumb3/4', 'RightHandMiddle3/4', 'HeadTop_End' (learned mass
  is small but nonzero elsewhere; left fingers carry more).
- 63 bones incl. extrapolated 4th phalanges; weightSumMin ~1.0;
  snaps NONE. GLB exported. Draco warning (harmless, same as all exports).
- Bake: 8 clips, --freeze-fingers, --flip-facing; facing flip applied
  (raw generated model faces -Y); auto report "pass": true; VALIDATOR PASS
  (assets/rigged/pixal3d_00016-unirig-validate.json).
- motion_contracts --hand-gate (A/B vs geometry path on the same mesh):
  Backhand 2.16->1.73, Forehand 2.30->2.00, Lob 3.77->2.77,
  Serve 3.90->2.82, Walk 1.84->OK, Run 1.77->OK (all need <=1.6).
  Remaining fails: Backhand/Forehand/Lob/Serve.
  hand_tear15_frac geometry 0.026..0.069 -> unirig 0.047..0.092
  (Lob 0.07->0.047 BETTER; Serve 0.069->0.092 WORSE; most worse).
- knee_L/R_delta: NOT failing on this mesh under either method (unlike
  man3 and the corpus-wide failure class).
- finger_audit (A/B vs phase-1 geometry): geometry L=PADDLE/R=PARTIAL ->
  unirig L=RESOLVABLE (min_gap 1.1 mm) / R=PARTIAL (min_gap 0.7 mm).
  Overall VERDICT improved PARTIAL.
- Re-bake with --render-dir assets/rigged/renders/pixal3d_00016-unirig
  (out=pixal3d_00016-unirig-rendercheck.glb, clips idle/walk/forehand)
  is DONE; bone-level handedness check passes (see below).
  - Handedness check PASS: rest bone head positions dumped via Blender on
    BOTH rigs place LeftHand/LeftArm/LeftShoulder at +x and their Right
    counterparts at -x identically (unirig baked: LH 0.308/0.33, RH -0.342;
    geometry: LH 0.678, RH -0.678). The conform's side rule (orig-frame
    subtree mean x -> Left, swap=False, render-validated on mage/man) and
    the geometric rig agree; back-view renders orient the same way.
    Remaining (still unresolved): human eyeball of flesh direction on a
    mesh WITH visible hand asymmetry (00016 is a symmetric clay) — do not
    treat clay symmetry as positive proof of anatomical correctness;
    bone-level check IS consistent though.

Geometry-path baseline for the same mesh (assets/rigged/pixal3d_00016-raw.glb,
contracts): Ready OK; Walk 1.843 / Run 1.770 / Lob 3.769 / Serve 3.904 /
Backhand 2.156 / Forehand 2.297 hand_p99 (all fail 1.6); hand_tear15
0.020..0.070. Finger audit phase-1: PADDLE (L 0.5 mm) / PARTIAL (R 0.9 mm).

## Template weight transfer prototype (Phase 2, second bullet) — 2026-12-08

Donor: Mixamo X Bot (assets/mixamo/X Bot.fbx — Y-up cm, Blender FBX
importer auto-converts to Z-up metres; 65 bones incl. Toe_End x2;
Beta_Surface 14,232 verts, 50 vertex groups, weights non-normalized at
read time but sum≈1). New: scripts/template_conform_mixamo.py applies the
UniRig pipeline shape: fit template→source similarity (48 axis-perm x
signs; uniform scale via bbox ratios) — residual 0.0200 m (PERM (0,1,2),
SGN (1,-1,1), TRANS [0.001 0.004 -0.439]). 4th-phalanx extrapolation NOT
re-mapped (template already HAS Mixamo 4-chain phalanges). NN dist med
0.0178 m p99 0.0710 m; every source vertex assigned ≥1 weight (coverage>0
= 1.0000); top-4 normalized, coverage>0 = 1.0000; 63 Mixamo-chain bones
created.

Two measured outcomes, both artifacts kept under assets/rigged/ (gitignored):

1. `--skip-tpose --skip-straighten` (the smoke test path): export intact
   — GLB span [0.817, 0.891, 0.166] = the source exactly. Rig built,
   bound, exported. finger_audit on this build: VERDICT=PADDLE
   (L=PADDLE R=PADDLE; Index ~340/276, Middle/Ring/Pinky 0, Thumb
   ~1835/1854); adjacent-digit gaps are all 0 except Index–Middle
   (~0.016) — consistent with stage-1 fused-hand topology; not fixable by
   weight transfer.
   Follow-up baked run (`idle,walk,run` only, no renders):
   assets/rigged/pixal3d_00016-template-skip-bake.glb — validator PASS;
   motion_contracts --hand-gate: hand_p99 max 1.479 (Walk), Idle/Run
   ≤1.082; tear15_frac max 0.01 (Walk, exactly the limit), Idle/Run ≤0.004;
   no hand-gate rule triggered. flat_foot_ratio warns (Walk/Run) only.
   This rig PASSES 1.6 on this fused-hand source — but digits are not
   separable in the mesh (finger_audit PADDLE), so the stretch PASS is a
   constraint pass on a rigid pose, not separated-digit articulation.
   Not release-ready; tape-marked capture only.
   Validator rerun on the pre-bake skip rig fails on missing clips — expected
   (no bake step yet) — baked artifacts are the ones to audit.
2. Full tpose path (`tpose applied: LeftArm 90° ...; straighten 28-29°`):
   validator PASS (63 joints, finite weights, unit-sum weights, no missing
   clips) but the baked mesh bounds DETACH from the source: GLB span
   [0.33, 0.571, 0.489] vs source [0.817, 0.166, 0.891] — limb content is
   visibly collapsed/rotated by the fresh-armature aim, leaving the limbs
   no longer anchored correctly. The validator does NOT catch this class
   of deformation — do NOT cite its PASS as proof the rig is sound. The
   tpose-bake bug is in the fresh-armature rest orientation, not in the
   similarity fit or weight transfer; needs its own pass before template
   rigs ship.

Bug found and fixed in the same pass: template_conform_mixamo.py's
`flag()` did `arg(name, False)` and returned the next argv token (e.g.
"--skip-tpose" → "--skip-straighten"), so `--skip-tpose` NEVER actually
skipped tpose. Fix parses the literal flags; the skip path is now
verified working (span matches source). Also repaired the earlier
misuse of this path in the 00016 man3 log — the "tpose applied 90°" rows
predated the fix and are NOT measurements of the skip path.

Caveats measured at this stage: similarity transform, no non-rigid limb
stretch; template NN p99 0.0710 m (fine for torso, edge risk on distal
hands for muscular donors); 00016 is a sculpted male with wider
shoulders — template arms ≈ 0.585 m from thorax.

Compare A/B: geometry (phase-1) / unirig / template, per hand-gate and
finger_audit (this section updated once template runs complete).

## Decisions / honest limits

- Template path is NOT production-ready: tpose collapse measured on the
  current build. Keep as an internal prototype; scratch orientation fixes
  (or `--skip-tpose` smoke runs) only.
- Validator PASS on the tpose run is a structural PASS only
  (joints/weights/clips present), not a deformation-sanity check.

- Gate stays opt-in at 1.6/0.01; the learned path does NOT clear it either
  (man3 measured). The freeze-fingers retirement criterion (3 consecutive
  golden passes under the gate) is still unmet — freeze-fingers stays the
  raw-sculpture default. This does not contradict the phase-1 decision.
- knee_delta contract fails repo-wide incl. GT rigs — the threshold is
  uncalibrated against this retarget lineage; do not read it as unirig
  regressing. Worth a dedicated contract calibration pass, separate from
  rig-method choice.
- Learned thumb weights are ~0 on man3 — UniRig predicts thumb fans but
  assigns them no mass. On Mixamo clips the thumb chains therefore barely
  move (held rigid regardless). Finger articulation on REAL sculptures
  remains mesh-bound (audit verdicts agree).
- Side-label rule (higher orig-frame subtree mean x = Left) inherits the
  legacy convention; --swap-sides exists for opposite-facing sources. Not
  independently validated by closed-loop render on 00016 yet — the bake
  side-assignment A/B render check is still TODO (take renders off the next
  golden run and confirm forehand/backhand anatomy before shipping to the
  tennis roster).
- UniRig on the ROCm box runs alongside the LLM host without stopping it (measured
  on the 890M in the pose tests; ~75 s skeleton + ~25 s skin). GPU contention
  unchanged from the trial.
- Template weight transfer (Mixamo X Bot -> mesh) HAS been attempted and
  a skip-tpose rig exports intact; full tpose path measured as limb
  collapse. Still gated on finger-audit + hand-gate numbers and an
  orientation fix before it can support hands.

## Next steps

1. Finish the 00016 unirig A/B (extract + infer + conform + bake + validate),
   add renders (--render), compare stretch/audit vs geometry baseline; if the
   conform path is not worse than geometry (stretch <=, audit >=), land the
   golden-set runs (anymate_3130/1181, man3, cyborg, mage_simple) and record
   in docs/phase2-a-b-<date>.md.
2. Side-label check: bone-level PASS on 00016 (LH/RH agree across rigs);
   optional human-eye confirmation on a clay/scarred hand mesh with visible
   anatomy asymmetry before shipping hand-side-dependent consumers.
3. Calibrate/report knee_delta contract across the tranche (or fix the
   rule) — pipeline-wide failure class, owner: motion_contracts.
4. Template weight transfer prototype (X Bot -> 00016): needs the
   tpose-bake limb-collapse fix (fresh-armature rest orientation/parenting)
   before it can clear the finger_audit gate; NN p99 0.0710 m is usable
   for torso, borderline for distal hands.
