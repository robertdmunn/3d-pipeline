# stable-fast-3d vs internal 3D pipeline — comparison (2026-11-26)

Testing: man3.png (anime style, full body, front-facing) → stable-fast-3d
(default, no remesh) and → quad remesh (4.0k verts / 8.0k tris) vs internal
VRM source assets/man3_refined.vrm → VRM refine → geometry rig (auto_rig).

Artifacts (both rendered through the same bake_clips render harness):
- internal:  assets/rigged/renders/man3_refined_mixed/*.png
- stable-fast-3d (raw):  assets/imported/sf3d_man3.glb  (9.2k verts / 14.8k tris)
- stable-fast-3d remeshed: assets/imported/sf3d_man3_remesh.glb  (4.0k verts / 8.0k tris)
  renders:   assets/rigged/renders/sf3d_man3_remesh/*.png

Both passes: auto_rig VALIDATOR PASS with identical clips (Idle 9.958s, Walk 1.083s,
Run 0.75s, Serve 1.042s, Backhand/Forehand 0.625s). Both are gray clay-look pass —
this is pre-texture inspection only (texture faces are the VRM-render path).

Findings:
- Face: internal shows an expressive face (large eyes, open mouth, hairline crease).
  SF3D renders show a smooth featureless head — no face features at all, no — not
  even by flipping. The stage-1 image is cel-style, which SF3D (general-object
  remesher) does not model; the output is a generic mannequin.
- Orientation: renders show the SF3D model facing away from the camera (back view)
  vs the internal model front-facing. Internal renders ran through the same
  pipeline convention; SF3D raw output is NOT in pipeline orientation.
- Geometry/scale: internal refined model is 186k verts / 80.9k tris (dense, higher
  visual fidelity); SF3D raw is 9.2k / 14.8k, remeshed 4.0k / 8.0k — far lighter,
  similar silhouette and proportions.
- Both: chibi proportions, small-face-ball head, T/stride poses, no fabric detail,
  no face detail in renders.
- Robustness: SF3D passes the same validator gate — the rig/clip pipeline treats
  either source as a raw sculpture and succeeds on both.

Verdict: SF3D is a viable fast raw-sculpture source for the pipeline (clean mesh,
small, remeshable) but is NOT a drop-in replacement for the internal VRM path —
it does not carry the character design (face, cloth, hair) of the internal render.
If the goal is a full-body character asset with the same visual quality as the
internal render, the VRM + refine path is still the right path; SF3D helps as a
fast, usable sculpture source (e.g. head-and-shoulders tests, FACING/MARGINS probes)
or as a remesher.

Open follow-ups:
- orientation fix: glb_flip.py (vtuber-rigging) if the SF3D orientation matters to
  a consumer (the app-renderer convention).
- face/texture remains out of scope for this pipeline (source is cel-style; the
  image→3D model does not reconstruct face features).
