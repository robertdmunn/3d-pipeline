# Goal draft — incorporate review-2026-11-26 items into the 3d-pipeline

Status: 2026-11-26 — Goal A wrapper implemented (`scripts/image_to_3d.py`).
A/B run RESULT (2026-11-26) — image→3D path WORKS. Weights downloaded
(3.8GB); wrapper ran on the Spark box (man3.png → mesh.glb, 9.2k verts / 14.8k tris,
~6GB VRAM peak, remesh_option=none). End-to-end auto_rig on the SF3D mesh:
VALIDATOR PASS, clips same as refined baseline (Idle 9.958s / Walk 1.083s /
Run 0.75s / Serve 1.042s / Backhand+Forehand 0.625s). Legacy man3_refined_mixed
baseline was 186.6k verts / 80.9k tris (dense).
Remeshing NOW WORKS on the Spark box (2026-11-26): pynanoinstantmeshes built from git
with -fpermissive (TBB bundled source incompatible with GCC 13); gpytoolbox built
from the shallow clone + ext/pybind11 submodule, with X11/GLFW/webgpu disabled in
CMakeLists (local patch, -DLIBIGL_EMBREE=OFF). Quad remesh: 9.2k→4.0k verts / 14.8k→8.0k
tris — auto_rig VALIDATOR PASS. Triangle remesh (gpytoolbox subdivide+decimate):
9.2k→3.6k verts / 14.8k→7.2k tris.
License: Stability AI Community License — register before Peopoli ship. Feeds the
three integration decisions in `docs/repo-review-2026-11-26.md`.
Goal source: the repo review (stable-fast-3d, ComfyUI-3D-Pack, dream-textures);
sam-3d-objects and MeshAnythingV2 are explicitly out of scope (see below).

## Non-goals (explicit)

- sam-3d-objects: no pipeline integration. General-object splat/mesh
  reconstruction, not a rig input. Reference only for a future
  multi-object/scene direction. SAM License.
- MeshAnythingV2: do NOT build on. S-Lab License = non-commercial only.
  Concept reference only (tokenization + marching-cubes + remesh).

## Goal A — stable-fast-3d: image→3D stage (try first)

Role: the first candidate for the image→3D stage (currently the one stage not
wired per `trace-gen-design.md`).

- Feed a humanoid-ish input image (head-and-shoulders test case from the FT
  notes; then the avatarforge head-and-shoulders fallback) through
  `run.py <image> --output-dir out/` on a GPU box (>=6GB VRAM).
- Output: remeshed, UV-unwrapped, textured GLB — exactly the upstream
  product geometry-rig / mesh_prep need (clean mesh + clean UVs).
- Gate: A/B against pixal3d/scenario-3d meshes entering at the rig stage —
  compare mesh cleanliness (gap fraction), UV sanity, and rigged-clip
  quality (validate_rigged pass rate). Keep the best of (old path, new path)
  per asset.
- License: Stability AI Community License — register before any Peopoli ship;
  attribution notice in the repo (docs + LICENSE note).
- CLI wiring: a thin wrapper `scripts/image_to_3d.py` (CLI flag, env-gated,
  no implicit install) so the FT trace corpus / trace_gen.py can call it
  without hardwiring the dependency. Do not import stable-fast-3d at module
  load; fail with a clear error when weights are absent.

## Goal B — ComfyUI-3D-Pack: TRELLIS/Hunyuan3D-2-class vehicle + mesh_processer

Role: (1) heavyweight image→3D vehicle for avatar-class quality; (2) steal
mesh_processer utilities regardless of which image→3D path wins.

- Mesh-cleanliness stage: vendor the `mesh_processer/mesh.py` +
  `mesh_utils.py` gap-healing/cleanup logic into the pipeline (e.g. as
  `scripts/mesh_heal.py` or an import-shim) — our known "lots of small gaps"
  defect is already handled by `mesh_prep.py` (weld/AutoRemesher); this
  should be validated against the existing path and the better of the two
  kept. Do not replace weld_glb just because the review says so — A/B it.
- Full TRELLIS/Hunyuan3D-2-class path (ComfyUI install + heavyweight deps,
  InstantNGP JIT) is DEFERRED, not adopted: only worth it if Goal A fails
  the A/B on avatar-class inputs. Do not install ComfyUI on a production
  box without that evidence.
- MIT license — fine to vendor the two mesh_processer modules with attribution.

## Goal C — dream-textures: Blender-side texturing stage (GPL)

Role: candidate for the texturing/projection stage where avatarforge's
texture path is insufficient.

- Use as a Blender-native reference/path (text→texture, seamless/tiling,
  depth-to-image projection, inpaint, render-pass re-style) — same host as
  the rig/bake stages, so no new runtime.
- GPL v3: keep INTERNAL. Do not ship, embed, or link it in a Peopoli product.
  Prefer: re-implement the small useful pieces (text→texture call wrapper,
  projection) as internal scripts, or run dream-textures as a separate
  internal Blender step — never packaged with the app.
- Not a headless CLI: invoke through Blender (`blender -b --python ...`) if
  used at all; do not shell out to it from CI without a GPU box.
- Trigger condition: only if avatarforge texture path proves insufficient —
  do not add now.

## Sequencing

1. Goal A (stable-fast-3d wrapper + A/B) — this session's draft does NOT
   install or run it; that is a separate approved step.
2. Goal B mesh_processer vendoring + A/B in mesh_prep — small, MIT,
   low-risk.
3. Goal C — only if A/B shows the texture path is insufficient.

## Verification (per goal)

- A: wrap + image→3D run on the head-and-shoulders test image; validate_rigged
  pass; gap-fraction + UV stats vs pixal3d baseline. Record in
  `docs/` + feed any findings to the FT trace corpus.
- B: gap-healed mesh stats vs weld_glb on a pixal3d sample; unit test or
  smoke check for the vendored utils.
- C: Blender-headless texture run producing a bakeable material; no
  shipping implication beyond internal use.

## Open questions for the user

- Peopoli revenue/registration status for the Stability AI Community License
  (required before shipping stable-fast-3d output).
- Which input images for the humanoid A/B (head-and-shoulders already in FT
  notes? an avatarforge fallback?).
- Whether the full ComfyUI vehicle should ever be revisited after the A/B.
