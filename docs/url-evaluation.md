# URL applicability evaluation — 3d-pipeline

Date: 2026-11-27. Scope: 7 GitHub URLs vs the 3d-pipeline project (read-only).
No addons were installed or run; no external repos were forked/pushed. All
evidence below is from the repos' READMEs/source/licenses and the pipeline's own
docs (`docs/goal-2026-11-26-repo-integration.md`, `docs/repo-review-2026-11-26.md`,
`scripts/mesh_prep.py`, `scripts/bake_clips.py`, `scripts/clothing_springs.py`,
`scripts/auto_rig.py`).

Pipeline context (why these URLs are judged): input sculptures/images →
remesh + smart-UV + texture bake (`mesh_prep.py`) → geometry rig
(`build-canonical.py` / Rigify / VRM) → clip bake (`bake_clips.py`) → validate
(`validate_rigged.py`) → rigged GLB/VRM for the web viewer + Bevy games.
Output of the pipeline is a game-ready rigged GLB/VRM; no camera, lighting-profile,
or Unreal/PSA/PSK output exists today.

## 1. springbones — https://github.com/artellblender/springbones
- What: Blender addon adding spring/bouncy dynamic effect to bones (pose-mode
  panel; manual "Start" / "Start - Animation Mode" for bake-time use).
- Evidence: README warns it is "very early state, alpha proof of concept... not
  production ready, mainly a toy". 823 stars, 50 commits, Python, no LICENSE
  file (license field empty as of 2026-03-29), last commit 2026-03-29 (8 months
  ago). Bake path = Blender NLA Bake.
- Verdict: NOT APPLICABLE to pipeline code.
- Rationale: The pipeline already solves loose-cloth motion VRM-natively in
  `scripts/clothing_springs.py` (per-sector 2-bone spring chains on VRM glTF,
  secondaryAnimation stiffness/drag/gravity, body colliders, humanoidMap and
  blendShapes preserved) — this is the exact use case springbones targets, but
  with first-class output (VRM secondaryAnimation) that the games consume.
  Springbones cannot export that; it only bakes NLA action channels in Blender.
- Integration notes: Not adopt. Watch the approach for reference only (NLA
  bake pattern). Do not ship/embed (alpha, unlicensed).

## 2. ActionPoser — https://github.com/Arminando/ActionPoser
- What: Blender rigging addon for action-constraint-driven rigs (poses driven
  by bone transforms / properties; action playback in frame range).
- Evidence: README (2026, latest commit 2026-03-07, 129 stars, 48 commits),
  GPL-2.0, 2 tags; 2 contributors. No headless/CLI mode; pose-driven in-UI.
- Verdict: NOT APPLICABLE.
- Rationale: The pipeline's rigs are Rigify/geometry-inspection + VRM with
  clips baked via retarget (bake_clips.py) — no intent to drive joints with
  action constraints, and no headless/CLI entry point, so it cannot slot into
  the `blender -b --python ...` stages.
- Integration notes: Not adopt. No integration.

## 3. UVgami — https://github.com/danielboxer/UVgami
- What: Automatic UV unwrapping add-on for Blender. Engines: OptCuts (CPU),
  xatlas (CPU), PartUV (AI segmentation, NVIDIA-licensed). Part-aware tree
  mode ("add partuv tree mode"). 285 stars, 467 commits, Python 99.8%,
  GPL-3.0, active (updated 2026-11-23, v2.5.0 released last week), has a
  developer CLI (uvgami_cli) and auto-update manifest.
- Verdict: APPLICABLE (highest-value candidate of the 7).
- Rationale: `scripts/mesh_prep.py` remesh stage does a quad-retopology ->
  smart-UV unwrap (`bpy.ops.uv.smart_project`) -> texture re-bake. The
  smart_project unwrap is the single weakest link the pipeline controls itself;
  UVgami replaces it with OptCuts/xatlas quality unwraps and a CLI (`uvgami_cli`)
  that could be invoked from the same `blender -b --python` headless pattern.
  Its tree-mode/part-aware unwraps are directly relevant to the avatar-class
  meshes the pipeline targets (head, body, legs...).
- Watch-outs / caveats: (a) GPL-3.0 — internal use fine; Peopoli is internal,
  but do not ship/embed in a product without license review. (b) PartUV AI
  segmentation is NVIDIA-licensed and cannot be used commercially — use CPU
  engines only. (c) The pipeline already does texture re-bake keyed off the UV
  layout; A/B against the smart_project baseline, keep the better unwrap per
  asset (same discipline as the image→3D A/B in `docs/goal-2026-11-26-repo-integration.md`).
- Integration notes: Candidate for the remesh stage in mesh_prep.py/
  rigify_pipeline.py: swap smart_project -> UVgami unwrap (OptCuts/xatlas) via
  Blender addon or engine CLI, with A/B gate (gap fraction + UV sanity + bake
  pass rate). Do NOT import at module load; keep env/flag-gated.

## 4. LeoMoon LightStudio — https://github.com/leomoon-studios/leomoon-lightstudio
- What: Light Studio plugin for Blender — light profiles, EXR export (lighting),
  EEVEE/Cycles, light-linking. 427 stars, 230 commits, GPL-3.0, active
  (updated 2026-10-12, v3.2.1).
- Verdict: NOT APPLICABLE.
- Rationale: The pipeline has no studio-lighting stage; renders are QA stills
  for the viewer/validate path (bake_clips --render-dir), not product lighting.
  No camera/lights/EXR output in the pipeline.
- Integration notes: Not adopt. No integration.

## 5. camera_shakify — https://github.com/EatTheFuture/camera_shakify
- What: Blender addon for realistic camera shake (action-driven camera
  keyframes; render-farm-friendly). 1281 stars, 40 commits, Python, GPL-3.0
  code + CC0 data, updated 2026-02-07 (v0.5.1), 4 tags. No native Blender
  4.4+ manifest check needed for internal use.
- Verdict: NOT APPLICABLE.
- Rationale: The pipeline produces rigged GLB/VRM + clip playback in a web
  viewer; camera shake is a post-render craft feature with no place in
  probe→remesh→rig→bake→validate. No render-farm path in the repo.
- Integration notes: Not adopt. No integration.

## 6. io_scene_psk_psa — https://github.com/DarklightGames/io_scene_psk_psa
- What: Blender extension for importing/exporting Unreal Engine PSK/PSA meshes
  and animations (mesh, bone collections, PSA sequences, sequences from NLA,
  compression). 643 stars, 535 commits, GPL-2.0, very active (updated
  2026-11-12, 7.1.0 latest), 28 tags, CI + tests.
- Verdict: PARTIALLY APPLICABLE / CONDITIONAL — only if Unreal output opens.
- Rationale: The pipeline's output target is GLB/VRM for a web viewer + Bevy
  games, not Unreal. No Unreal consumer exists today. PSK/PSA would be the
  correct tool for a future Unreal pipeline only.
- Integration notes: Not adopt for the current pipeline. If an Unreal target
  is ever added, evaluate PSA import/export for the bake_clips stage
  (animation sequences already delineated from actions) — the addon handles
  exactly that; expect license review (GPL-2.0).

## 7. Blender-MCP-Assembly-Skill — https://github.com/ProfRino/Blender-MCP-Assembly-Skill
- What: A SKILL.md prompt-workflow for AI agents building geometry in Blender
  via MCP (connection planning, size=2 cube math, bmesh beams, bounds
  verification, finalize/audit). 85 stars, 11 commits, no license file,
  updated 2026-05-25 (v1.0.0).
- Verdict: PARTIALLY APPLICABLE — to the FT/eval side, NOT the pipeline code.
- Rationale: The pipeline is fully automated (headless Blender, no AI-agent
  geometry assembly). This skill helps an AI agent write correct geometry,
  which is exactly the "orchestrating this pipeline" FT trace corpus
  (ft-orchestrator traces) and any agent-driven extension work, not the
  existing scripts.
- Integration notes: Candidate as a companion skill document for agent-driven
  pipeline work (e.g. a 3d-pipeline agent skill), not a dependency of the
  pipeline. Not adopt into pipeline code. Check license (none present) and
  quality before using (single-author, 11 commits, 85 stars).

## Summary table

| # | URL | Verdict | Why (one line) |
|---|-----|---------|----------------|
| 1 | springbones | Not applicable | Alpha toy; pipeline already does VRM spring bones natively |
| 2 | ActionPoser | Not applicable | Action-constraint rigging; pipeline uses Rigify + retarget |
| 3 | UVgami | Applicable | Real unwrap engines (OptCuts/xatlas) + CLI vs smart_project; A/B gate |
| 4 | leomoon-lightstudio | Not applicable | Lighting profiles; no lighting stage in pipeline |
| 5 | camera_shakify | Not applicable | Camera shake; no camera/rendering in pipeline |
| 6 | io_scene_psk_psa | Partially applicable (conditional) | Unreal PSK/PSA only; no Unreal consumer today |
| 7 | blender-mcp-assembly-skill | Partially applicable (agent side) | Agent geometry skill; not pipeline code |

## What to do next

1. A/B UVgami (OptCuts/xatlas) vs smart_project in the mesh_prep remesh stage.
2. Leave (1),(4),(5) unadopted; keep (6) in reserve for a future Unreal target.
3. Optionally adopt (7) as an agent-side companion skill for the FT corpus,
   with a license check.

### Real remesh-path A/B (2026-11-27, same triangulated target)

The small test-sphere metrics above are directional only; the definitive check
runs the actual pipeline remesh stage (weld -> AutoRemesher 177 quads ->
triangulate -> unwrap) on `assets/imported/anymate_2347-canonical.glb` (real
avatar mesh, 366-face triangulated target, 3D area 1.982, target 300 quads):

| engine | total UV area | bounds area | stretch mean / max |
|--------|---------------|-------------|--------------------|
| smart_project | 0.309 | 0.852 | 0.388 / 0.408 |
| optcuts | 0.323 | 0.663 | 0.402 / 0.845 |
| xatlas | 0.444 | 0.954 | 0.483 / 2.011 |

On the real retopologized target, smart_project is the best of the three —
lower mean and max stretch (0.388/0.408 vs 0.402/0.845 and 0.483/2.011), and its
bounds area (0.852, near full-atlas fill) trades against a smaller max stretch.
The test-sphere A/B showed optcuts ahead (0.059 vs 0.209 stretch mean), which
does NOT hold on the real avatar mesh — the engines are not a drop-in win for
this pipeline. Slightly better per-triangle stretch on smooth simple meshes is
real, but the retopologized target (designed sharp-feature-safe) rewards the
built-in smart_project. Recommendation: keep smart_project as the default;
keep engines opt-in for smooth/low-detail assets; do not flip the default
without a real content A/B over a full asset set (same discipline as the
image->3D A/B). All three produced valid textured GLBs (1 UV layer, baked
diffuse) in ~6-7s.

## Implementation status (2026-11-27)

The apply phase is done except the AutoRemesher end-to-end run (AutoRemesher is
not built in this environment):

- `scripts/uvgami_unwrap.py` — CLI `ENGINE SRC_OBJ DST_OBJ` (ENGINE =
  optcuts | xatlas). Triangulates SRC_OBJ via headless Blender, runs the engine
  with absolute paths (optcuts `-o <dir>/`; xatlas `-o <dst> [--max-cost N]`),
  verifies the output carries UVs (vt lines + faces with vt), and fails with a
  clear error + non-zero exit on missing binary, missing source, or empty UV
  output. Engines resolve from `$UVGAMI_ENGINE_DIR` or the repo-local
  `.uvgami-engines/` (gitignored).
- `scripts/mesh_prep.py` — `remesh` gains opt-in `--unwrap-engine
  {smart_project,optcuts,xatlas}` (default smart_project, unchanged). Engine
  mode: quads.obj -> uvgami_unwrap.py -> unwrapped OBJ (UVs) -> Blender bake,
  with the smart_project block skipped. Engine availability is checked before
  any heavy work (fail-fast with the exact expected binary path).
- `.gitignore` — `.uvgami-engines/`.

A/B numbers (same 204-Triangulated test mesh, 3D area ~3.84), engine outputs
produced via `scripts/uvgami_unwrap.py`:

| engine | total UV area | bounds | stretch mean/max |
|--------|---------------|--------|------------------|
| smart_project (baseline) | 0.171 | 0.949 | 0.209 / 0.213 |
| optcuts | 0.013 | 0.712 | 0.059 / 0.068 |
| xatlas | 0.394 | 0.606 | 0.322 / 0.451 |

Directionally (not byte-identical inputs; optcuts semantics differ from atlas
packing): optcuts is the strongest per-triangle stretch at the cost of a smaller
UV footprint; xatlas is worst. smart_project remains the default; engines are
opt-in until an end-to-end A/B on the remesh path is run once AutoRemesher is
built.

Note: smart_project was measured on the same GLB (not byte-identical to the
triangulated inputs); treat all three rows as directional evidence, not a hard
win. The UVgami addon itself (bpy.ops.uvgami.start) could NOT be driven headless
in this environment (timers never fire; xvfb hangs; addon requires bl_ext.<repo>.<id>
package naming; the popup error handler segfaults) — engine CLI invocation is
the cleaner basis and is what the pipeline uses.
