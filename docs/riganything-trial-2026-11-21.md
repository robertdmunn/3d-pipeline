# RigAnything vs UniRig trial (2026-11-21)

## Setup

- **RigAnything** (SIGGRAPH TOG 2025, Adobe/UCSD) deployed on both GPU boxes:
  - **the ROCm box** (AMD, 48 GB, ROCm torch 2.13): shares `~/unirig-venv`; `~/RigAnything`,
    `~/rigtrial`. Runs alongside the LLM host (48 GB is enough; no need to stop it).
    ROCm needs `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` or SDPA falls back to slow
    math attention (~8 min/mesh vs seconds).
  - **the CUDA box** (RTX 3060 12 GB, CUDA torch 2.14.1+cu126): fresh `~/riganything-venv`
    (virtualenv, since python3.12 lacks the apt venv package); `~/RigAnything`.
    Must stop the resident LLM container to free VRAM (3060 is full).
  - Checkpoint `riganything_ckpt.pt` 2.3 GB (HF Isabellaliu/RigAnything).
  - **bpy-free inference**: no py3.12 bpy wheel exists, so `inference_gpu.py` /
    `inference_cpu.py` replace the bpy mesh-load with trimesh (same (x,-z,y) frame).
    CPU variant also neutralizes `.cuda()` (diffusion code hardcodes it) and sets
    device cpu; `model/utils_ar_transformer.py` device default and `diffloss.py`
    `.cuda()` patched for CPU.
  - Run: `python inference_gpu.py --config config.yaml --load ckpt/riganything_ckpt.pt
    -s inference true -s inference_out_dir OUT --mesh_path M.glb` → `OUT/<name>.npz`
    {joints, parents, skinning_weights (per-vertex), pointcloud, mesh_list}.
  - GLB export: RigAnything `inference_utils/vis_skel.py` under local Blender
    (`run_vis.py` wrapper adds `~/venvs/mesh` site-packages for trimesh). Note: the
    exporter truncates to 4 influences and renames bones generically (Bone_N).

## man3 results (preliminary)

| | RigAnything | UniRig | geometry (old) |
|---|---|---|---|
| joints | 46 (generic names) | 57 (VRM humanoid) | 23 |
| skin unit-sum | 1.0 | 1.0 | 1.0 |
| rest mesh+texture | intact | intact | intact |
| bone naming | generic Bone_N | semantic (upper_arm.L...) | Mixamo |

Both learning methods produce a valid, fully-weighted, textured rig on man3 — a
clear step up from the geometry path (which mis-measured the arms and rotated them
up 115.8°, see blender-tools-eval doc).

## Deformation pose test — suggestive, NOT yet a fair benchmark

A crude geometric pose (rotate every arm-region bone by the same Euler angles)
gave: **UniRig clean** (smooth elbows/wrists, volume preserved); **RigAnything
severe candy-wrap/collapse** at the forearms.

**Confound:** the pose rotates parent AND child bones identically, so rotations
compound down RigAnything's deep 46-bone generic chain → extreme folding that is
partly an artifact of the test, not necessarily the rig. UniRig's semantic rig was
posed more gently (upper_arm fell outside the geometric selector). The
`limb_weight_frac` metric also reads 0 for RigAnything only because its bones have
no semantic names. **Do not conclude RigAnything deforms worse from this test.**

## What a fair benchmark needs (next)

1. **Standardized motion retarget**: bake the SAME Mixamo clip (idle/walk/arm-swing)
   onto both rigs and compare deformation (max edge stretch, tearing) frame-by-frame.
   Requires mapping RigAnything's generic bones → Mixamo by position (its skeleton
   has no semantic names — a real integration cost vs UniRig's humanoid output).
2. **Joint accuracy**: run both on Anymate's test set (230K rigged assets, expert
   joints + skinning, `Evaluate.py` metrics) for objective joint/connectivity/skin
   scores rather than eyeballing.
3. **Clothing cases**: test on garments-heavy sculptures (the user's stated pain
   point) where the geometry path fails; both learning methods should handle these
   better — quantify.

## Practical takeaways so far

- **UniRig** outputs a semantic humanoid rig (VRM names) that drops straight into
  the existing clip-bake/validator pipeline and deforms cleanly. Already on the ROCm box.
- **RigAnything** is fast and template-free (arbitrary pose, no rest-pose requirement)
  but outputs a GENERIC skeleton needing a bone-name mapping before it can use the
  Mixamo clip pipeline; its soft weights get truncated to 4 on GLB export.
- Recommendation stands: UniRig primary; RigAnything worth the mapping effort if its
  joint accuracy on Anymate beats UniRig, especially for arbitrary-pose inputs.

## Standardized deformation benchmark (scripts/rig_benchmark.py)

Built a fair cross-rig deformation benchmark:
- **Aligned rig construction**: RigAnything's npz joints/pointcloud share one frame,
  but vis_skel's GLB export misaligns skeleton vs mesh (it imports the original mesh
  separately). The benchmark rebuilds RigAnything's mesh from the bpy-imported source
  (intact faces, same vert order as the npz pointcloud) and maps the joints back into
  that frame. UniRig loads from its rigged GLB directly.
- **Semantic labeling**: VRM/Mixamo rigs map by name; generic rigs (RigAnything J_N)
  map by position+hierarchy in the npz frame (z=height). Both now label the core
  humanoid bones (hips/spine/chest/neck/head, upper/lower_arm, hand L/R).
- **World-space posing**: identical semantic poses (arms_up/elbows_bend/arms_fwd/
  hip_flex/knee_bend/spine_twist) applied as world-axis quaternions about each joint
  pivot, so bone-roll differences don't bias the comparison.
- **Metric**: per-edge stretch (deformed/rest length), excluding sub-0.1mm rest edges
  (unwelded duplicate verts otherwise blow up the ratio). Reports max/p99 + tear counts.

**Validated**: an isolated 70° arm raise on UniRig gives p99 stretch 1.155, max vertex
displacement 0.83 m — clean, plausible.

**Preliminary man3 numbers** (p99 edge stretch; lower = cleaner deformation):
| pose | RigAnything | UniRig |
|---|---|---|
| arms_up | 1.74 | 1.88 |
| elbows_bend | 1.45 | 1.95 |
| arms_fwd | 2.40 | 2.01 |
| spine_twist | 2.32 | 2.01 |

Comparable, mixed — neither dominates. **Caveat**: the combined multi-bone pose still
produces render artifacts (a flying vertex on UniRig's combined pose; shoulder gaps on
RigAnything from the unwelded source mesh), so these numbers are indicative, not final.
The reliable path is to retarget a standard Mixamo clip through the production
`bake_clips.py` (which handles bone frames/rolls correctly) and measure stretch on the
baked frames — the benchmark's posing should be replaced by that retarget for final use.
Welding the source mesh first (mesh_prep.weld_glb) would also remove the shoulder-gap
artifact and the duplicate-vert metric noise.

### Definitive results — bake_clips retarget (scripts/bench_frames.py)

Replaced the crude posing with the production path: `riganything_to_vrm.py` converts a
RigAnything npz into a clean VRM-named rig (extremity-traced bone labeling: hips=root,
head=max-z, hands=max-|x|, feet=min-z, parent chains), then `bake_clips.py` retargets the
SAME Mixamo clips (idle/walk/run) onto both rigs. `bench_frames.py` samples 12 frames per
clip and measures per-edge stretch vs the bind pose. Fair: identical mesh, identical clips.

**man3 (moderate clothing)** — p99 edge stretch (mean over frames) / tearing edges >1.5×:
| clip | RigAnything p99 | UniRig p99 | RA tears | UR tears |
|---|---|---|---|---|
| Idle | 1.61 | 1.76 | 65183 | 43428 |
| Walk | 1.72 | 1.58 | 50940 | 19165 |
| Run  | 1.88 | 1.94 | 83291 | 31426 |

Comparable p99, but **UniRig has 2–3× fewer severely-tearing edges**.

**mage_simple (robed chibi — clothing-heavy, the user's pain point)**:
| clip | RigAnything p99 | UniRig p99 | RA tears | UR tears |
|---|---|---|---|---|
| Idle | 1.71 | 1.53 | 130945 | 34144 |
| Walk | 2.40 | 1.56 | 106056 | 20046 |
| Run  | 2.35 | 1.75 | 159769 | 31299 |

**UniRig clearly better on clothing**: lower p99 stretch AND 3–5× fewer tearing edges.
RigAnything's skinning weights handle the merged robe geometry poorly — exactly the
clothing failure mode the user reported. (Absolute stretch is inflated on both by the
unwelded source mesh's duplicate verts; welding lowers both, but the ranking is fair.)

**Conclusion**: UniRig is the stronger primary rigging method, especially for
clothing-heavy merged sculptures. RigAnything's joint prediction is competitive but its
skinning deforms worse on clothing; it remains a candidate for arbitrary-pose inputs if
its weights improve. Benchmark tooling: rig_benchmark.py (pose preview), riganything_to_vrm.py
(npz→VRM), bench_frames.py (retargeted-clip stretch metric).

## GPU memory finding (the CUDA box (RTX 3060) 12 GB)

RigAnything on the CUDA box: **street-kid rigged OK, man3 OOM** — the diffusion attention
tried to allocate 18.8 GB (>12 GB). Big meshes need flash/chunked attention (or a bigger
card) to fit 12 GB. the ROCm box (55 GB) rigs both comfortably. Both LLM hosts were stopped
for the GPU runs and restored afterwards (each box's resident LLM was
swapped out and back via `llm-model switch`).

## Clothing skinning investigation (the robe tear problem)

Tested what actually reduces the clothing tearing edges on mage_simple (robe), using
bench_frames.py (tear = edges stretched >1.5× under idle/walk/run):

| stage | Idle tears | Walk tears | Run tears |
|---|---|---|---|
| raw UniRig output | 34144 | 20046 | 31299 |
| **vrm_refine.py** | **12536** | **3386** | **7067** |
| + weld (0.5 mm) | 12556 | 3392 | 7080 |
| + rigid skirt leg→hips decoupling | 12608 | 3749 | 7360 |
| + pure weight smoothing | 12467 | 3336 | 6872 |

Findings:
- **vrm_refine.py is the effective clothing fix** — it cuts tearing 3–6× (sleeve weight
  reprofile hand→lower_arm, neck smoothstep, Taubin smoothing, micro-hole fill). The
  earlier benchmark used RAW UniRig output and so overstated the clothing problem.
- Welding adds nothing (the refined mesh is already welded by decimation).
- Rigidly decoupling the skirt from the legs (clothing_weights.py, blend 0.6) does NOT
  help — slightly worse. Loose cloth rigidly following the pelvis still stretches.
- Pure weight smoothing: marginal (~1–3%).
- The remaining tears are genuine loose-cloth stretch under leg motion. The fix is
  **secondary motion** — VRM spring bones (runtime swing in the vtuber app) or baked
  cloth simulation (for game clips) — not rigid weight tweaks. Spring bones don't show
  up in baked Mixamo clips (they're runtime physics), so bench_frames can't measure them.

**Recommended workflow (confirms the minimal-clothing idea):** generate/rig a
minimal-clothing body (clean joints + weights), then add clothing as separate meshes:
- Tight clothing (shirt/pants): transfer skinning weights from the body by proximity.
- Loose clothing (cloak/robe/skirt): give it its own bones — a VRM spring-bone chain
  (secondaryAnimation) for automatic swing, or an explicit cloth bone chain / cloth sim.
This sidesteps the merged-sculpture clothing problem entirely. For existing merged
sculptures, keep vrm_refine (it already does the heavy lifting) and add spring chains
for the loose regions.

Tooling added: scripts/clothing_weights.py (skirt detection + reweight/smooth; the rigid
decoupling is a negative result, the smoothing is mildly useful), scripts/bench_frames.py
(retargeted-clip tear metric). mesh_prep.py main() argv parsing fixed (Blender args leak).

### Spring-bone clothing pass (scripts/clothing_springs.py) — IMPLEMENTED

Standalone glTF-JSON-level pass over a refined VRM (preserves humanoidMap, blendShapes,
existing spring tail, and all node indices). Detects loose cloth (below hips, leg-weighted,
outside the leg core), splits it into N angular sectors around the hips axis, builds a
2-bone spring chain per sector rooted at the hips, reweights those verts onto the chain
(height-blended root/tip), and registers VRM secondaryAnimation (stiffiness 0.22,
gravityPower 0.35, dragForce 0.45) + body colliders (hips/upper-leg spheres) so the cloth
swings at runtime without penetrating the body.

Validated on mage_simple_refined: 54532 loose verts → 4 chains / 8 new joints; VRM imports
cleanly; posing skirt_2_1 35° moves 14235 verts (max 0.147 m) — the chains drive the skirt;
humanoid (53 bones) and the tail spring group preserved.

**Runtime vs baked trade-off (measured):**
| output | Idle tears | Walk tears | Run tears |
|---|---|---|---|
| refined (rigid leg weights) | 12536 | 3386 | 7067 |
| + clothing springs (baked clips) | 13014 | 6483 | 9991 |

Spring bones are RUNTIME physics — they are not driven by baked Mixamo clips, so in a baked
clip the skirt stays at rest while the body moves, detaching at the weight boundary (more
tears). This is expected: **use clothing_springs for the live VRM vtuber app** (the skirt
swings naturally via secondaryAnimation), and **keep vrm_refine's rigid weights for baked
game animation** (or bake cloth sim into the clip). The two targets need different clothing
treatments; the pass is an optional post-refine step, not a replacement.
