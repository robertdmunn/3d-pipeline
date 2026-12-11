# Geometry-driven auto-rig + movement pipeline

`scripts/auto_rig.py` is the single CLI that turns any character source the
peopoli 3D apps share into a game-ready, validated, animated GLB:

- **raw pixal3d sculptures** (boneless, or with a placeholder armature whose
  weights are 100% hips-bound — the probe measures limb-weight fraction and
  routes fakes through the geometry path),
- **scenario-3d collection imports** (raw GLB),
- **already-rigged models** (VRM humanoid / Mixamo GLB, e.g. the tennis
  players, avatarsample_*, kiri).

## Stages

1. **Probe** — skin present? naming convention? limb-weight fraction
   (real humanoid rigs land ~0.3–0.6; pixal3d placeholder rigs ~0.0).
2. **Geometry rig** (raw inputs only) — avatarforge `build-canonical.py`:
   voxel occupancy → slice analysis → crotch/neck/shoulder detection →
   medial-axis limb centrelines (`landmark_lib.py`), a Mixamo-named skeleton
   on the measured joints, bone-heat skinning, T-pose normalisation, and
   optional volume-preserving Taubin smoothing (`--smooth`, default 8
   iterations, sub-2mm displacement on the man3 sculpture).
3. **Clip bake** — avatarforge `bake_clips.py`: retargets the Mixamo
   idle/walk/run packs (facing-aligned) and authors the tennis strokes
   (ready/forehand/backhand/lob/serve); `--mixamo-names` normalises VRM rigs
   to the full Mixamo hierarchy (inserts Spine2); strips degenerate faces.
4. **Validator hard gate** — `scripts/validate_rigged.py`: complete
   Mixamo-named hierarchy, 100% non-zero unit-sum skin weights, no
   NaN/degenerate faces, playable clips with real motion. Exit 1 rejects
   the output.
5. **Report + renders** — `<name>-report.json`, `<name>-validate.json`,
   verification stills under `renders/<name>/`.

## Usage

```bash
python3 scripts/auto_rig.py --model assets/samples/man3.vrm            # pixal3d
python3 scripts/auto_rig.py --model ~/git/avatarforge/assets/glb/street-kid.glb
python3 scripts/auto_rig.py --model assets/generated/man3_refined.vrm --name tennis_player0
python3 scripts/auto_rig.py --model <rigged.glb> --clips idle,walk,run --no-render
# --force-geometry  treat a skinned input as a raw sculpture
# --smooth N        Taubin iterations (0 = off)
```

Products land in `assets/rigged/` (GLBs are reproducible derived artifacts
and gitignored; reports + renders are committed). Sources stay read-only.

`scripts/rig-geometry.sh` is the older sibling that produces a **VRM** for
the vtuber model picker (same geometry rig, then glb_flip + glb_to_vrm).

## Verified outputs (2026-11-19)

| name | source | path | validator |
|---|---|---|---|
| tennis_player0/1 | man3/man2_refined.vrm | rigged | PASS (8 clips) |
| scenario_streetkid | scenario-3d street-kid.glb | geometry | PASS |
| pixal3d_man3 | samples/man3.vrm (fake rig detected) | geometry | PASS |
| neon_kiri | neon-district kiri.glb | rigged | PASS (idle/walk/run) |
| avatarsample_a | AvatarSample_A.vrm (VRoid J_Bip) | rigged | PASS (504 morphs kept) |
| char_* roster (6) | scenario-3d samurai/orc/astronaut/robot/street-kid/fox | geometry | PASS (8 clips each) |

The Centre Court roster (`char_*`) ships in ~/git/tennis v0.1.4 with a
menu picker. Browser compatibility notes:

- **WebP**: Bevy's GltfLoader rejects EXT_texture_webp; the pipeline
  transcodes images to PNG and promotes per-texture extension sources.
- **Triangle budget**: `--max-tris N` decimates skinned meshes (clearing
  unused expression morphs). street-kid 135k→45k tris; roster 8k–45k.
- **Limb-capture skinning**: when bone-heat fails (overlapping armor),
  the fallback assigns vertices inside a limb tube to that limb chain —
  fixes arms fused to the torso (samurai, robot).
- **Facing**: games must measure facing from the head node axis, not
  toes — hunched characters (orc) point their feet opposite to their
  face. Tennis FacingOffset is calibrated per-model in-engine.

Consumers: `~/git/tennis` (clip state machine + ball-facing yaw, rackets,
per-model measured facing offset) and `~/git/neon-district` (clip
idle/walk/run with stance-calibrated speed-matched playback). In-game
captures: `~/git/tennis/docs/captures/`, `~/git/neon-district/docs/captures/`.
