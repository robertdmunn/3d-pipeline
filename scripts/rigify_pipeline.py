#!/usr/bin/env python3
# Third-party: Rigify (Blender), AutoRemesher, Blender (GPL). See NOTICE.
"""rigify_pipeline — clean-quad Rigify rigging path (alternative to the geometry rig).

Chains the proven building blocks into one CLI:

  1. mesh_prep.remesh_glb: weld duplicate verts (gap fix) -> AutoRemesher clean
     quad retopology -> smart-UV unwrap -> re-bake the diffuse texture from the
     original sculpture. Produces a manifold, low-poly, TEXTURED GLB.
     (--no-remesh skips retopology and only welds, keeping the original density.)
  2. rigify_chain (Blender headless): seat the mesh, fit a Rigify basic_human
     metarig, place arms from the measured centerline, generate the control rig
     + game skeleton, skin with bone-heat / voxel-proxy fallback, trim to 4
     influences, export a rigged GLB.
  3. webp->PNG transcode (Bevy compatibility) + a structural skin gate.

Output: <out-dir>/<name>.glb (rigged + textured, no clips), <name>-rigify-report.json.
Clips are a separate bake step (the Rigify game skeleton uses Rigify DEF names,
not Mixamo; map names before bake_clips).

Usage:
  python3 scripts/rigify_pipeline.py --model assets/samples/man3.vrm
  python3 scripts/rigify_pipeline.py --model <sculpture.glb> --target-quads 30000
  python3 scripts/rigify_pipeline.py --model <sculpture.glb> --no-remesh
Env: BLENDER, AUTOREMESHER, BLENDER_SKILLS (see mesh_prep.py / rigify_chain.py).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import mesh_prep
from auto_rig import transcode_webp, glb_parts, log

BLENDER = os.environ.get("BLENDER", "blender")


def skin_gate(path):
    """Structural check: a skin exists, joints are named, weights are unit-sum."""
    import numpy as np
    j, b = glb_parts(path)
    skins = j.get("skins", [])
    if not skins:
        return {"pass": False, "error": "no skin in output"}
    nodes = j.get("nodes", [])
    jnames = [nodes[i].get("name", "") for i in skins[0].get("joints", [])]
    total = 0
    bad_sum = 0
    for m in j.get("meshes", []):
        for pr in m.get("primitives", []):
            at = pr.get("attributes", {})
            if "WEIGHTS_0" not in at:
                continue
            ac = j["accessors"][at["WEIGHTS_0"]]
            bv = j["bufferViews"][ac["bufferView"]]
            off = bv.get("byteOffset", 0) + ac.get("byteOffset", 0)
            W = np.frombuffer(b, dtype="<f4", count=ac["count"] * 4, offset=off).reshape(-1, 4)
            s = W.sum(axis=1)
            total += len(W)
            bad_sum += int((np.abs(s - 1.0) > 0.02).sum())
    return {"pass": bad_sum == 0 and total > 0, "joints": len(jnames),
            "skinned_verts": total, "non_unit_sum": bad_sum,
            "joint_names": jnames[:12]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "assets", "rigged"))
    ap.add_argument("--target-quads", type=int, default=40000)
    ap.add_argument("--adaptivity", type=float, default=0.3)
    ap.add_argument("--tex-size", type=int, default=1024)
    ap.add_argument("--height", type=float, default=1.8)
    ap.add_argument("--no-remesh", action="store_true", help="weld only, keep original mesh density")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    model = os.path.abspath(os.path.expanduser(args.model))
    if not os.path.exists(model):
        log(f"missing input: {model}"); sys.exit(2)
    name = args.name or os.path.splitext(os.path.basename(model))[0]
    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    os.makedirs(out_dir, exist_ok=True)
    wd = args.workdir or tempfile.mkdtemp(prefix="rigify_pipe_")
    os.makedirs(wd, exist_ok=True)
    final = os.path.join(out_dir, f"{name}.glb")
    report = {"model": model, "name": name, "stages": {}}

    # 1. preprocess
    cleaned = os.path.join(wd, "cleaned.glb")
    if args.no_remesh:
        report["stages"]["prep"] = mesh_prep.weld_glb(model, cleaned, log_path=os.path.join(wd, "weld.log"))
        log("welded (no remesh)")
    else:
        prep = mesh_prep.remesh_glb(model, cleaned, args.target_quads, args.adaptivity,
                                    args.tex_size, workdir=wd, log_path=os.path.join(wd, "bake.log"))
        report["stages"]["prep"] = {k: v for k, v in prep.items() if k != "report"}
        report["stages"]["autoremesher"] = prep.get("report", "")
        log(f"remeshed -> {prep.get('verts')} verts")

    # 2. rigify chain
    chain_log = os.path.join(wd, "rigify_chain.log")
    cmd = [BLENDER, "-b", "--python-exit-code", "1", "--python",
           os.path.join(ROOT, "scripts", "rigify_chain.py"), "--", cleaned, final, str(args.height)]
    with open(chain_log, "wb") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        log("rigify chain FAILED:\n" + open(chain_log, "rb").read()[-2000:].decode(errors="replace"))
        sys.exit(1)
    for line in open(chain_log, "rb").read().decode(errors="replace").splitlines():
        if line.startswith("@@JSON@@"):
            report["stages"]["rigify"] = json.loads(line[len("@@JSON@@"):])
    report["stages"]["rigifyLog"] = chain_log

    # 3. transcode + gate
    n_webp = transcode_webp(final)
    report["stages"]["webpTranscoded"] = n_webp
    gate = skin_gate(final)
    report["stages"]["skinGate"] = gate
    report["pass"] = gate["pass"]
    report["output"] = final
    with open(os.path.join(out_dir, f"{name}-rigify-report.json"), "w") as f:
        json.dump(report, f, indent=1)
    if not gate["pass"]:
        log(f"SKIN GATE FAILED: {gate}"); sys.exit(1)
    log(f"RIGIFY PIPELINE PASS: {final} ({gate['joints']} joints, {gate['skinned_verts']} skinned verts)")


if __name__ == "__main__":
    main()
