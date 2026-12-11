# 3D-pipeline repo review — 2026-11-26

Goal: evaluate five repos cloned into `~/git/internal/` for the
prompt→image→3D→rig→motion pipeline in vtuber-rigging. Cloned (shallow)
2026-11-26; nothing installed or run — assessment from READMEs, licenses,
structure, and the pipeline's current needs (`docs/trace-gen-design.md` names
the image→3D stage as the one not yet wired: "TRELLIS / Hunyuan3D-2 class").

## Known pipeline state (context)

- Stage-1 guard: `scripts/image_qa.py` (shipped 2026-11-25).
- image→3D: TRELLIS / Hunyuan3D-2 class — candidate, NOT wired. Current raw
  sources (pixal3d meshes, scenario-3d collection) enter at the geometry-rig
  stage.
- rig+skin: this pipeline (auto_rig.py → build-canonical/bake_clips →
  validate_rigged).
- Motion: Mixamo clips baked by avatarforge `bake_clips.py` (facing-aligned,
  renamed, swing-checked), consumed by Bevy games (tennis / neon-district).
  The vtuber-rigging app itself plays NO clip — only live tracking.

## Repos

### stable-fast-3d (Stability-AI) — cloned, 6GB VRAM
- What: fast feedforward single-image → 3D mesh with UV unwrapping and
  illumination disentanglement; triangle/quad remeshing; ~6GB VRAM; GLB out.
- License: Stability AI Community License — commercial use OK below $1M annual
  revenue (register at stability.ai/community-license); attribution notice.
- Fit: **best direct candidate for the image→3D stage.** Ungated-ish weights
  (HF request), one-line CLI (`python run.py <image> --output-dir out/`),
  quad remesh + UV + texture = exactly what the geometry rig needs upstream
  (clean mesh without artifacts + clean UVs for skinning/texture). Also ships
  ComfyUI nodes. Small, single-responsibility, desktop-scale RAM.
- Watch-outs: quality target is general objects (chair etc); our avatar use is
  a person — still worth an A/B. License registration if Peopoli ships.

### ComfyUI-3D-Pack (MrForExample) — cloned, MIT
- What: a ComfyUI node suite wrapping ~20 3D model repos (TRELLIS, Hunyuan3D,
  Hunyuan2.1, InstantMesh, TripoSG, PartCrafter, MV-Adapter, Stable3DGen, LGM,
  Era3D, CRM…) plus a `mesh_processer/` module (mesh cleanup).
- License: MIT.
- Fit: **the natural vehicle for the trace-gen design's "TRELLIS / Hunyuan3D-2
  class" image→3D target** — but the cost is a ComfyUI install + heavyweight
  deps (`my-reqs.txt`, InstantNGP JIT builds). For avatar-class quality
  (humanoid rig, face/hair detail) this is the heavyweight option.
- Worth stealing even if not used whole: the `mesh_processer/mesh.py` +
  `mesh_utils.py` utilities for the gap-healing / cleanliness stage (our
  known "lots of small gaps" defect).

### sam-3d-objects (facebookresearch) — cloned, SAM License
- What: SAM 3D Objects — single image → full 3D shape, texture, layout
  reconstruction, real-world robustness (occlusion, clutter, multi-object).
  Output: Gaussian splats (+ mesh); checkpoints + code under SAM License.
- License: SAM License (Meta) — check before commercial/internal ship;
  publication/acknowledgment duties; redistribution restrictions.
- Fit: **poor fit for the rig pipeline today.** General-object reconstruction
  (not humanoid-rigged); pipeline-hungry (HF checkpoints, heavyweight); output
  is splat/mesh, not game-ready rigged GLB. Useful as a reference for the
  multi-object/scene reconstruction direction; possible future source for
  "photo → 3D mesh" fallback or multi-character scenes. Not a rig input.

### dream-textures (carson-katri) — cloned, GPL v3
- What: Blender addon — text→texture generation with seamless/tile-able option,
  texture projection (depth-to-image), inpaint/outpaint, AI upscaling, Cycles
  render-pass re-style. Multiple backends (diffusers); cloud option via
  DreamStudio.
- License: GPL v3 (copyleft) — fine for internal pipeline use (we don't
  distribute or link the addon); do not ship it as-is.
- Fit: **strong fit for the texturing/projection stage** — the pipeline
  currently relies on avatarforge for texture work; dream-textures covers
  text→texture + projection + inpaint cleanly inside Blender, which is the
  same host as the rig/bake stages. Good candidate for "prompt→textured mesh".
- Watch-outs: GPL (keep it internal), Blender addon not a headless CLI (needs
  Blender GUI or headless invocation), quality depends on the sd_configs
  backend.

### MeshAnythingV2 (buaacyw) — cloned, S-Lab License 1.0
- What: artist-created mesh generation from a dense mesh/point cloud —
  artistic restyle/simplification, not fabrication. Explicitly recommends
  Rodin (dense mesh) as the input source. Targets artistic meshes, not rigged
  characters.
- License: S-Lab License 1.0 — **non-commercial only.** Conflicts with Peopoli
  product use; do not build on this for shipped assets.
- Fit: **low fit for the production pipeline.** Useful concepts:
  adjacent-mesh tokenization + marching-cubes preprocessing + artist-style
  remeshing — conceptually similar to our geometry rig / smoothing stage.
  Not a dependency.

## Summary / recommendation

| repo | role in pipeline | fit |
|---|---|---|
| stable-fast-3d | image→3D stage (general, fast, 6GB) | A — try first |
| ComfyUI-3D-Pack | image→3D (TRELLIS/Hunyuan3D-2 class) + mesh_processer utilities | B/A — viable, heavy |
| dream-textures | texturing/projection stage | B — strong Blender-side fit, GPL |
| sam-3d-objects | future multi-object/scene source | C |
| MeshAnythingV2 | concept reference only (non-commercial) | D |

Suggested trial order: (1) stable-fast-3d for the image→3D stage on a
humanoid-ish input (the head-and-shoulders test case already in the FT notes);
(2) ComfyUI-3D-Pack's mesh_processer utilities for the gap-healing stage;
(3) dream-textures for the texturing stage if the avatarforge texture path
proves insufficient.
