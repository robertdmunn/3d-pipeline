#!/usr/bin/env python3
# Third-party: Stable Fast 3D. See NOTICE.
"""image_to_3d.py — stage: image -> 3D mesh via Stable Fast 3D.

Thin env-gated wrapper around the stable-fast-3d repo (cloned, unpinned, at
STABLE_FAST_3D or ~/git/internal/stable-fast-3d). NOT wired into auto_rig.py /
trace_gen.py by default — import/call only from the image->3D stage, and only
after the stage-1 guard (image_qa.py) passes. Fails fast with a clear error
when the repo, deps, or weights are missing; it does not download anything.

Expected inputs:
  IMAGE              single image (stage-1 source still). Run image_qa.py
                     on it first.

Env:
  STABLE_FAST_3D     path to the stable-fast-3d checkout
                     (default ~/git/internal/stable-fast-3d)
  STABLE_FAST_3D_PYTHON
                     python interpreter with the stable-fast-3d deps
                     (torch, rembg, etc.); default: this script's interpreter

Output: whatever run.py writes into --output-dir (a GLB per input image).

Usage:  python3 scripts/image_to_3d.py IMAGE --output-dir DIR [--remesh-option quad --target-vertex-count N] [--texture-resolution 1024]
Exit:   0 = produced, 1 = inference failed, 2 = cannot run (missing repo/interpreter/deps)
Metrics print to STDERR as IMAGE3D lines (trace_gen can parse them).
"""
import argparse
import os
import subprocess
import sys

REPO = os.environ.get("STABLE_FAST_3D", os.path.expanduser("~/git/internal/stable-fast-3d"))
PYTHON = os.environ.get("STABLE_FAST_3D_PYTHON", sys.executable)

AP = argparse.ArgumentParser()
AP.add_argument("image")
AP.add_argument("--output-dir", required=True)
AP.add_argument("--remesh-option", choices=["none", "triangle", "quad"], default="none")
AP.add_argument("--target-vertex-count", type=int, default=-1)
AP.add_argument("--texture-resolution", type=int, default=2048)
AP.add_argument("--foreground-ratio", type=float, default=0.85)
AP.add_argument("--no-source-color", action="store_true",
                help="skip source-image color projection (keeps the old, "
                     "blurry 96x96-triplane albedo)")
AP.add_argument("--source-color-strength", type=float, default=1.0,
                help="blend weight for projected source pixels (0..1)")
AP.add_argument("--cond-image-size", type=int, default=None,
                help="override SF3D conditioning image size (needs fork support)")
AP.add_argument("--isosurface-resolution", type=int, default=None,
                help="override SF3D marching-tetrahedra resolution (160/320/...)")
AP.add_argument("--face-depth-scale", type=float, default=None,
                help="override head-region depth scale (1.0=off; 0.6 reduces "
                     "the inferred muzzle)")
AP.add_argument("--detail", choices=["low", "high", "ultra"], default=None,
                help="detail preset: low = 512 cond / 1024 atlas / 160 grid / "
                     "triplane color; high (default) = 768 cond / 2048 atlas / "
                     "source color / 160 grid; ultra = high + 320 grid. "
                     "Explicit per-flag overrides win.")
ARGS = AP.parse_args()

# Presets are applied only to flags the caller did not set explicitly.
DETAIL = ARGS.detail or "high"
if "--texture-resolution" not in sys.argv:
    ARGS.texture_resolution = 1024 if DETAIL == "low" else 2048
if "--no-source-color" not in sys.argv:
    ARGS.no_source_color = DETAIL == "low"
if "--cond-image-size" not in sys.argv:
    ARGS.cond_image_size = 768 if DETAIL in ("high", "ultra") else None
if "--isosurface-resolution" not in sys.argv:
    ARGS.isosurface_resolution = 320 if DETAIL == "ultra" else None
if "--face-depth-scale" not in sys.argv:
    ARGS.face_depth_scale = 1.0


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def bail(msg):
    log("IMAGE3D cannot run: %s" % msg)
    log("IMAGE3D STABLE_FAST_3D=%s" % REPO)
    log("IMAGE3D STABLE_FAST_3D_PYTHON=%s" % PYTHON)
    sys.exit(2)


def main():
    if not os.path.isfile(ARGS.image):
        bail("input image not found: %s" % ARGS.image)
    if not os.path.isfile(os.path.join(REPO, "run.py")):
        bail("stable-fast-3d repo missing run.py at %s (set STABLE_FAST_3D)" % REPO)
    if not os.path.isfile(os.path.join(REPO, "sf3d", "system.py")):
        bail("stable-fast-3d repo missing sf3d/ package at %s" % REPO)

    dep = subprocess.call([PYTHON, "-c", "import torch, rembg, PIL"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if dep != 0:
        bail("interpreter %s cannot import torch/rembg/PIL — set STABLE_FAST_3D_PYTHON to an interpreter with stable-fast-3d deps (torch, rembg, Pillow, tqdm)" % PYTHON)

    os.makedirs(ARGS.output_dir, exist_ok=True)

    run_py = os.path.join(REPO, "run.py")
    with open(run_py) as f:
        run_src = f.read()
    if not ARGS.no_source_color and ("--source-color" not in run_src or
                                     "--cond-image-size" not in run_src or
                                     "--isosurface-resolution" not in run_src or
                                     "--face-depth-scale" not in run_src):
        bail("stable-fast-3d at %s lacks the fork's --source-color / "
             "--cond-image-size / --isosurface-resolution support; pull "
             "shoestringlab/stable-fast-3d or pass --detail low" % REPO)

    cmd = [PYTHON, run_py, ARGS.image,
           "--output-dir", ARGS.output_dir,
           "--remesh_option", ARGS.remesh_option,
           "--target_vertex_count", str(ARGS.target_vertex_count),
           "--texture-resolution", str(ARGS.texture_resolution),
           "--foreground-ratio", str(ARGS.foreground_ratio)]
    if ARGS.cond_image_size is not None:
        cmd += ["--cond-image-size", str(ARGS.cond_image_size)]
    if ARGS.isosurface_resolution is not None:
        cmd += ["--isosurface-resolution", str(ARGS.isosurface_resolution)]
    if ARGS.face_depth_scale is not None:
        cmd += ["--face-depth-scale", str(ARGS.face_depth_scale)]
    if not ARGS.no_source_color:
        cmd += ["--source-color",
                "--source-color-strength", str(ARGS.source_color_strength)]

    log("IMAGE3D run: %s" % " ".join(cmd))
    rc = 2
    try:
        rc = subprocess.call(cmd, cwd=REPO)
    except FileNotFoundError as e:
        bail("interpreter %s not found: %s" % (PYTHON, e))
    if rc != 0:
        log("IMAGE3D run failed (exit %d)" % rc)
        sys.exit(1)
    log("IMAGE3D OK: %s" % ARGS.image)


if __name__ == "__main__":
    main()
