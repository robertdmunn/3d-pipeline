# Improved auto-rigging methods — research + recommendation (2026-11-21)

The current geometry-driven rig (avatarforge `build-canonical.py`: voxel
occupancy → slice analysis → medial-axis landmarks → bone-heat skinning) is
mediocre for the reasons the user named: **clothing** merged with the body
confuses the volume/slice analysis, and **joint placement** is guessed from
geometry rather than understood from shape semantics. This pass reproduced both
failures concretely and surveyed learning-based alternatives.

## What breaks in the current method (measured this pass)

- `pixal3d_man3`: the medial-axis arm landmarks mis-measured a near-horizontal
  arm as a hanging chain (`containmentFail: forearm_l-hand_l`), and T-pose
  normalisation then rotated the already-horizontal arms UP 115.8° (arm span
  1.93 → 1.39 m). The validator passed because it gates motion, not rest-pose
  fidelity.
- On a remeshed (clean quad) man3, `build-canonical`'s landmark containment
  failed across almost ALL segments (hips-spine, spine-spine1, ... arms, legs)
  and bone-heat coverage hit 0.00 → a degenerate 23-bone skeleton. The geometry
  method is brittle even on clean input.
- Bone heat (and the voxel-proxy fallback, which also uses heat) fails
  atomically when any joint lies outside the mesh volume — common with clothing
  and AI sculptures. The new `rigify_chain.py` adds an **envelope-weight
  fallback** (proximity-based, no solver) so skinning always completes.

Root cause: joints are inferred from medial-axis geometry, which has no notion
of "this is a shoulder under a jacket". Learning-based methods predict joints
from shape semantics and handle clothing/topology variation far better.

## Survey of learning-based auto-rigging

| Method | Venue | Approach | Code / weights | Pose req. | Speed | Notes |
|---|---|---|---|---|---|---|
| **UniRig** | SIGGRAPH 2025 (VAST/Tsinghua) | autoregressive skeleton (Skeleton Tree Tokenization) + bone-point cross-attention skinning; Rig-XL 14k models | github.com/VAST-AI-Research/UniRig, HF VAST-AI/UniRig | rest-ish | ~100 s | **Already deployed on the ROCm box (ROCm)** in `vrm_pipeline.py`. Claims +215% rigging / +194% motion accuracy over prior SOTA. |
| **RigAnything** | SIGGRAPH TOG 2025 (Adobe/UCSD) | template-free autoregressive transformer; diffusion sampling of joint positions; connectivity module | github.com/Isabella98Liu/RigAnything, HF Isabellaliu/RigAnything | **arbitrary pose** (online pose augmentation) | **<2 s** | Strongest candidate upgrade: no rest-pose requirement, fast, handles diverse topology. |
| **Anymate** | arXiv 2505.06227 (Stanford) | 230K-asset dataset (70× prior) + 3-module baseline: joint (BERT-transformer latent) → connectivity → skinning; diffusion joint weights | github.com/yfde/Anymate, HF yfdeng/Anymate, HF demo | any | — | Primarily a **benchmark + baseline**. CUDA env (torch 2.5/cu124, PointLLM) but transformer-based → ROCm-portable. Best use: objective eval set for our pipeline. |
| **AniGen** | arXiv 2604.08746 (VAST, 2026) | single image → rigged asset via unified S³ fields (shape/skeleton/skin); confidence-decaying skeleton field handles Voronoi-boundary (clothing) ambiguity; dual skin field decouples weights from joint count | github.com/VAST-AI-Research/AniGen, HF demo VAST-AI/AniGen | image input | — | Most aligned with the image→rigged goal, BUT CUDA-only extensions (tiny-cuda-nn, cuBVH, FlexiCubes) + CUBVH **non-commercial** license → barrier on our AMD/the ROCm box box. |
| **RigNet** | SIGGRAPH 2020 | clustering joints + MST topology + skinning | open | rest | ~120 s | Older baseline; superseded by the above. |
| **Rigify** (procedural) | Blender | metarig fit + generate + bone-heat/voxel-proxy/envelope skin | bundled | fit needs pose match | fast | Trialled this pass (`rigify_pipeline.py`): excellent deformation controls (twist, correctives) but joint placement still needs help — same weakness as geometry, mitigated by measured-arm placement + envelope fallback. |

## Recommendation

1. **Promote UniRig to the primary rigging method.** It is already running on
   the ROCm box (ROCm) via `vrm_pipeline.py` and is purpose-built for the clothing /
   topology cases that break the geometry path. Make the geometry path the
   fallback, not the default, for raw sculptures. The `mesh_prep` weld + remesh
   improves UniRig's input quality too (clean welded manifold mesh).
2. **Evaluate RigAnything as the next upgrade** (arbitrary pose, <2 s, code +
   weights public). Stage a the ROCm box inference trial against UniRig on a held-out
   set; its diffusion joint prediction directly targets the joint-placement
   complaint. Needs a deployment trial (PyTorch; check ROCm compatibility).
3. **Use Anymate's test set as the objective benchmark.** The user thinks in
   dataset-design terms; Anymate gives 230K rigged assets with expert joints +
   skinning and ready eval metrics (`Evaluate.py`: joint / connectivity /
   skinning / skeleton). Measure UniRig vs RigAnything vs our geometry/Rigify
   paths on it rather than judging by eye.
4. **AniGen** is the most ambitious (image→rigged end-to-end, clothing-aware
   skeleton field) but is blocked on AMD by CUDA-only extensions and a
   non-commercial component. Revisit if a CUDA box becomes available or the
   extensions get ROCm ports; watch the HF demo for quality.
5. **Keep the Rigify path** (`rigify_pipeline.py`) as the deterministic,
   offline, no-GPU option with superior deformation controls; pair it with
   learning-based joint prediction (UniRig/RigAnything joints → Rigify skin) for
   the best of both.

## What shipped this pass (deterministic improvements)

- `scripts/mesh_prep.py`: weld (gap fix, texture-safe) + remesh (AutoRemesher
  quad retopo + diffuse re-bake).
- `scripts/rigify_chain.py` + `scripts/rigify_pipeline.py`: clean-quad Rigify
  rigging with envelope fallback, single game-skeleton export, degenerate cleanup.
- `auto_rig.py`: weld default-on for raw sculptures; `--remesh N` routes through
  the Rigify chain (geometry landmarks are too fragile on remeshed input).
- `avatarforge/bake_clips.py`: Rigify→Mixamo name map + twist-bone collapse +
  triangulate-then-strip degenerate cleanup (validator gates hold).

All paths verified on man3: weld-only geometry PASS, `--remesh` Rigify PASS,
scenario + VRM regression PASS (see run logs).
