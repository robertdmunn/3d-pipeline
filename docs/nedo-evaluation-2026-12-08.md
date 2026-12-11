# NeDO evaluation — is it useful in the 3d-pipeline? (2026-12-08)

Subject: https://github.com/zhojyu/nedo (Apache-2.0), paper at
/home/rmunn/Downloads/nedo.pdf. Evaluated for the rigging/motion phases, not
for the runtime viewer. Verdict up front: promising physics tool, wrong layer
for where we are today — do NOT integrate now; revisit once a consumer that
renders cloth dynamics exists.

## What it is

NeDO (Neural Deformable Optimizer) = learned iterative solver for cloth
simulation in PyTorch + NVIDIA Warp. It replaces the per-step Newton/VBD
optimization step with a graph network (113,574 params; khis=3 history) fed
ONLY the current and recent gradients of the implicit-Euler incremental
potential + previous updates. DAT truncation interleaves after every
iteration → zero cloth-cloth intersections with animated bodies (2-layer
outfit: 5 iters, ~65 FPS target on RTX 4090; Breakdancing needs 20 iters).
Trained self-supervised in 98 min on 15 garments x 56 motions; training code
NOT in the release ("simplified implementation ... excluding training,
configurable history ... full implementation in a future update").
Pretrained checkpoint `checkpoints/2026-12-05.pt` included.
No intersections in every run it completes; near-isotropic convergence vs
Newton-CG (residual 2 orders lower than VBD at same wall-clock time).

## Requirements / assets

- Linux + NVIDIA GPU + CUDA 12. the CUDA box (RTX 3060) qualifies; the ROCm box
  (ROCm) does NOT — Warp+CUDA only. GPU contention same class as UTRiG.
- Example scenes ship in the repo + assets from a Dropbox bundle
  (nedo-examples.zip: two-layers, basketball, breakdancing, jump, ballet,
  sphere, twist, franka, rumba...). Garment templates from HOOD and
  ContourCraft (15 single-layer garments, 971–12,146 verts).
- The driven-body model: animated body = deformable surface driven toward a
  prescribed animated target (membrane/bending/spring energies vs target
  geometry) — same network solves both surfaces jointly.
- Training data: HOOD/ContourCraft garments + VTO-Dataset motions — none of
  these exist for our characters: Stage 1 image->3D yields FUSED
  body+garment meshes (no separate garment topology).

## Fit to this pipeline

1. Runtime viewer (apps/neon-dance / Bevy): NO. NeDO needs CUDA+GPU per
   simulation step; it is a physics engine for pre-computation, not a
   shipping component. The viewer today consumes baked clips + VRM
   secondaryAnimation spring chains (scripts/clothing_springs.py).
2. Stage 1 (image->3D): untouched. NeDO plays no role in generating hands,
   tposes, or finger topology — it is strictly cloth.
3. Rig phases (this program, phases 1–4): NO overlap. Hand-gate,
   finger machinery, weight fitting are orthogonal.
4. Where it WOULD help: pre-baking physically plausible garment deformation
   for high-quality render output (marketing/cinematics) once (a) a garment
   mesh is actually available per asset (separation or a draped template),
   and (b) motion clips drive a known target pose per frame. NeDO's
   hand-holding example shows the exact recipe (driven body + garment +
   animation) at ~60 FPS. Our current clips are Mixamo (baked GLB fcurves) —
   retargeting them into NeDO's target pose function is feasible but
   material work: dump per-frame vertex targets from the baked rig via
   Blender (same machinery used for camera work), no SMPL needed.
5. Integration blockers found while evaluating:
   - No garment assets in this repo at all — Stage-1 models bake clothing
     INTO the body surface (00016's "sails" are the tail of that). NeDO
     cannot simulate a garment that isn't a connected shell.
   - NeDO-for-render would require the render pipeline to consume its
     output trajectories (OBJ/PLY per frame or point-cache) — nothing
     consumes that today.
   - Checkpoint is single training SETUP (one potential, one history
     length); config fidelity knobs beyond iteration count are limited by
     the simplified release.
6. Licensing: Apache-2.0 repo + checkpoint; dependencies Warp/PyTorch —
   fine for in-house render tooling; examples' assets belong to HOOD/
   ContourCraft/D-LAYERS/VTO (their own licenses — check before shipping
   derivatives; fine for internal renders).

## Feasibility spike (if we want it later, bounded to ~1 session)

1. Prove the driven-body export path: take a Mixamo-rigged asset (e.g.
   cyborg), bake an existing clip frame-by-frame into vertex targets
   (fbx -> per-frame OBJ), load as NeDO's animation target.
2. Start from nedo-examples (download zip): two-layers scene with a
   garment we draped manually on the cyborg body (coarse OBJ shell).
3. Measure: does NeDO track the motion penetration-free over a 3–5 s clip
   at ≥20 iterations on the CUDA box (RTX 3060)? Frame cost? Are 1756-tri garment
   shells stable against our 400k-vert bodies (Warp broad-phase cost)?
4. Decision gate after spike: render consumption path exists +
   penetration-free on our assets → commit to a render track; otherwise
   keep spring bones.

Cost estimate: 0.5–1 day spike; ongoing render-track work only if the
spike passes. GPU: the CUDA box (Ampere, 12GB) may OOM on full two-layer outfits
+ dense body BVH (paper: 4090); reduce body to 20–30k verts for the pilot.

## What this does NOT change

- freeze-fingers default stays; hand gate untouched.
- No pipeline edits are required for NeDO; nothing is committed except this
  evaluation.
- the ROCm box stays out of scope (ROCm).

## Revised recommendation

Keep NeDO as a Phase-3+ "render quality" candidate, not a Phase-2/3
dependency. Practical triggers to revisit: (1) Stage-1 artist flow begins
emitting separable garment layers; (2) a cinematic render consumer exists
in the app that needs dense cloth motion; (3) DAT-style truncation ideation
is wanted for our spring-chain runtime (concept transfer, not the model).
Until then, spending phase budget here has no measurable effect on any gate
in the pipeline.
