#!/usr/bin/env python3
# Third-party: UniRig (MIT), Mixamo (Adobe), Blender (GPL). See NOTICE.
"""auto_rig — geometry-driven auto-rig + smoothing + movement pipeline.

One CLI for every character source the peopoli 3D apps share:

  * raw pixal3d sculptures (boneless GLB/VRM)  -> geometry-inspection rig
  * scenario-3d collection imports (raw GLB)  -> geometry-inspection rig
  * already-rigged models (VRM humanoid / Mixamo GLB, e.g. the tennis
    players or avatarsample_*)                  -> clip bake on the existing rig

Stages:
  1. probe the input (skin present?)
  2. raw inputs: build-canonical --src — voxel occupancy + slice
     analysis + medial-axis landmark inference (the "look at the model and
     see where the joints go" technique), Mixamo-named skeleton on the
     measured joints, bone-heat skinning, T-pose normalisation, optional
     Taubin smoothing (--smooth, pre-skinning), validation poses + renders
  3. bake_clips: retarget the Mixamo idle/walk/run packs (facing-aligned)
     and author the tennis strokes (ready/forehand/backhand/lob/serve);
     --mixamo-names normalises VRM rigs to the full Mixamo hierarchy
  4. validate_rigged: hard gate — complete Mixamo hierarchy, 100% non-zero
     unit-sum weights, no NaN/degenerate faces, playable clips
  5. report + verification renders into the output dir

Products (derived artifacts only; sources stay read-only):
  <out-dir>/<name>.glb            game-ready rigged + animated model
  <out-dir>/<name>-report.json    pipeline report
  <out-dir>/<name>-validate.json  validator detail
  <out-dir>/renders/<name>/*.png  verification stills

Usage:
  python3 scripts/auto_rig.py --model assets/samples/mage_simple.vrm
  python3 scripts/auto_rig.py --model ~/git/avatarforge/assets/glb/street-kid.glb
  python3 scripts/auto_rig.py --model assets/generated/man3_refined.vrm --name tennis_player0
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_prep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER = os.environ.get("BLENDER", "blender")
DEFAULT_CLIPS = "idle,walk,run,ready,forehand,backhand,lob,serve"


def log(msg):
    print(f"[auto_rig] {msg}", flush=True)


def glb_parts(path):
    """Parse the JSON + BIN chunks of a GLB/VRM container."""
    p = path
    tmp = None
    if path.lower().endswith(".vrm"):
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".glb", delete=False)
        tmp.close()
        shutil.copyfile(path, tmp.name)
        p = tmp.name
    with open(p, "rb") as f:
        d = f.read()
    if tmp:
        os.unlink(tmp.name)
    if d[:4] != b"glTF":
        raise ValueError(f"{path}: not a glTF container")
    ln = struct.unpack("<I", d[12:16])[0]
    j = json.loads(d[20:20 + ln])
    bin_start = 20 + ln + 8
    bin_len = struct.unpack("<I", d[20 + ln:24 + ln])[0]
    return j, d[bin_start:bin_start + bin_len]


def glb_json(path):
    return glb_parts(path)[0]


def _accessor(j, b, idx):
    import numpy as np
    ac = j["accessors"][idx]
    bv = j["bufferViews"][ac["bufferView"]]
    off = bv.get("byteOffset", 0) + ac.get("byteOffset", 0)
    ct = {5126: "f4", 5123: "u2", 5125: "u4", 5121: "u1"}[ac["componentType"]]
    n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[ac["type"]]
    arr = np.frombuffer(b, dtype=np.dtype(ct), count=ac["count"] * n,
                        offset=off).reshape(ac["count"], n)
    if ac.get("normalized") and ct != "f4":
        arr = arr.astype("f4") / np.iinfo(np.dtype(ct)).max
    return arr


_LIMB_HINTS = ("upper_arm", "lower_arm", "hand", "shoulder", "upper_leg",
               "lower_leg", "foot", "toe", "arm", "forearm", "upleg", "leg")


def _is_limb_name(n):
    nl = n.lower()
    return any(h in nl for h in _LIMB_HINTS)


def _vert_count(j, b):
    """Total vertex count from the POSITION accessors of all primitives."""
    total = 0
    for m in j.get("meshes", []):
        for pr in m.get("primitives", []):
            at = pr.get("attributes", {})
            if "POSITION" in at:
                total += j["accessors"][at["POSITION"]]["count"]
    return total


def probe(path):
    j, b = glb_parts(path)
    info = {"verts": _vert_count(j, b)}
    skins = j.get("skins", [])
    nodes = j.get("nodes", [])
    names = {n.get("name", "") for n in nodes}
    mixamo = {"Hips", "Spine", "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg"}
    vrm = {"hips", "spine", "upper_arm.L", "upper_arm.R",
           "upper_leg.L", "upper_leg.R"}
    vroid = {"J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_L_UpperArm",
             "J_Bip_R_UpperArm", "J_Bip_L_UpperLeg", "J_Bip_R_UpperLeg"}
    convention = ("mixamo" if mixamo <= names else
                  "vrm" if vrm <= names else
                  "vroid" if vroid <= names else "unknown")
    # Weight-quality gate: pixal3d outputs ship a placeholder armature with
    # EVERY vertex rigidly bound to hips — structurally a skin, functionally
    # unrigged. Measure the share of vertices whose dominant weight sits on
    # a limb bone; a real humanoid rig lands ~40-60%, a fake rig ~0%.
    # Per-primitive MAX: face/hair meshes bind to head bones and would
    # dilute an aggregate on multi-mesh VRoid models.
    limb_frac = None
    if skins:
        import numpy as np
        jnames = [nodes[i].get("name", "") for i in skins[0].get("joints", [])]
        limb_idx = {i for i, n in enumerate(jnames) if _is_limb_name(n)}
        best = 0.0
        seen = False
        for m in j.get("meshes", []):
            for pr in m.get("primitives", []):
                at = pr.get("attributes", {})
                if "WEIGHTS_0" not in at or "JOINTS_0" not in at:
                    continue
                W = _accessor(j, b, at["WEIGHTS_0"])
                J = _accessor(j, b, at["JOINTS_0"]).astype(int)
                dom = J[np.arange(len(W)), W.argmax(axis=1)]
                if len(W):
                    seen = True
                    best = max(best, float(np.isin(dom, list(limb_idx)).sum()) / len(W))
        if seen:
            limb_frac = best
    rigged = (bool(skins) and convention != "unknown"
              and (limb_frac is None or limb_frac >= 0.15))
    return {"rigged": rigged, "skins": len(skins), "convention": convention,
            "limbWeightFraction": limb_frac, "verts": info.get("verts")}


def transcode_webp(path):
    """Re-encode EXT_texture_webp images to PNG inside a GLB.

    Bevy's GltfLoader rejects EXT_texture_webp (scenario-3d sources ship
    webp); Blender's exporter keeps packed webp bytes even with
    file_format=PNG. Rebuild the BIN chunk with PNG data and drop the
    extension. Returns the number of images transcoded.
    """
    from PIL import Image
    import io
    with open(path, "rb") as f:
        d = f.read()
    ln = struct.unpack("<I", d[12:16])[0]
    j = json.loads(d[20:20 + ln])
    bin_start = 20 + ln + 8
    bin_len = struct.unpack("<I", d[20 + ln:24 + ln])[0]
    bin_data = d[bin_start:bin_start + bin_len]
    webp_views = {img["bufferView"] for img in j.get("images", [])
                  if img.get("mimeType") == "image/webp" and "bufferView" in img}
    # Blender also writes per-texture EXT_texture_webp {source} entries;
    # promote them to standard texture.source now that the images are PNG.
    tex_fixed = 0
    for t in j.get("textures", []):
        exts = t.get("extensions", {})
        w = exts.pop("EXT_texture_webp", None)
        if w is not None:
            if "source" in w:
                t["source"] = w["source"]
            tex_fixed += 1
            if not exts:
                t.pop("extensions", None)
    if not webp_views and not tex_fixed:
        return 0
    out = bytearray()
    for vi, bv in enumerate(j.get("bufferViews", [])):
        off = bv.get("byteOffset", 0)
        data = bin_data[off:off + bv["byteLength"]]
        if vi in webp_views:
            im = Image.open(io.BytesIO(data)).convert("RGBA")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            data = buf.getvalue()
        while len(out) % 4:
            out.append(0)
        bv["byteOffset"] = len(out)
        bv["byteLength"] = len(data)
        out.extend(data)
    for img in j["images"]:
        if img.get("mimeType") == "image/webp":
            img["mimeType"] = "image/png"
    for key in ("extensionsRequired", "extensionsUsed"):
        if key in j:
            j[key] = [e for e in j[key] if e != "EXT_texture_webp"]
            if not j[key]:
                del j[key]
    j["buffers"][0]["byteLength"] = len(out)
    jb = json.dumps(j, separators=(",", ":")).encode()
    while len(jb) % 4:
        jb += b" "
    while len(out) % 4:
        out.append(0)
    total = 12 + 8 + len(jb) + 8 + len(out)
    glb = struct.pack("<4sII", b"glTF", 2, total)
    glb += struct.pack("<I4s", len(jb), b"JSON") + jb
    glb += struct.pack("<I4s", len(out), b"BIN\x00") + bytes(out)
    with open(path, "wb") as f:
        f.write(glb)
    return len(webp_views)


def unirig_stage(src_glb, name, out_dir):
    """Learned rig (UniRig skeleton+skin, ROCm) conformed to the Mixamo
    63-bone hierarchy. Returns (conformed_glb, summary_dict).

    Reuses existing predictions in $UNIRIG_LOCAL/tmp/predictions/<name> when
    present (extract skipped, inference skipped). Otherwise: local Blender
    extract -> scp raw_data.npz to the inference box -> get_list + skeleton +
    skin inference -> scp predictions back. Any failure raises (the geometry
    path is NOT a silent fallback — this stage is explicitly requested).
    """
    import subprocess
    unirig_local = os.path.abspath(os.path.expanduser(
        os.environ.get("UNIRIG_LOCAL", "~/git/third-party/UniRig")))
    infer_host = os.environ.get("UNIRIG_INFER_HOST", "")
    if not infer_host:
        raise RuntimeError("UNIRIG_INFER_HOST must be set to the GPU box that "
                           "runs UniRig inference (ssh-accessible)")
    blender_pydeps = os.path.expanduser(os.environ.get(
        "BLENDER_PYDEPS", "~/.blender-venv/lib/python3.13/site-packages"))
    pred_dir = os.path.join(unirig_local, "tmp", "predictions", name)
    raw_npz = os.path.join(unirig_local, "tmp", "examples", name, "raw_data.npz")
    skeleton_npz = os.path.join(pred_dir, "predict_skeleton.npz")
    skin_npz = os.path.join(pred_dir, "predict_skin.npz")
    summary = {}

    if not (os.path.isfile(skeleton_npz) and os.path.isfile(skin_npz)):
        extract_script = os.path.join(unirig_local, "scripts_local",
                                      "run_extract_blender.py")
        if not os.path.isfile(extract_script):
            raise RuntimeError(f"UNIRIG_LOCAL missing extract script: {extract_script} "
                               f"(set UNIRIG_LOCAL)")
        if not os.path.isdir(blender_pydeps):
            raise RuntimeError(f"BLENDER_PYDEPS missing: {blender_pydeps} "
                               "(fast_simplification deps for the UniRig extract stage)")
        ex_dir = os.path.join(unirig_local, "examples")
        os.makedirs(ex_dir, exist_ok=True)
        shutil.copy2(src_glb, os.path.join(ex_dir, f"{name}.glb"))
        env = dict(os.environ, BLENDER_PYDEPS=blender_pydeps,
                   UNIRIG_LOCAL=unirig_local)
        cmd = [BLENDER, "-b", "--factory-startup", "--python", extract_script, "--",
               "--config=configs/data/quick_inference.yaml",
               "--require_suffix=obj,fbx,FBX,dae,glb,gltf,vrm",
               "--force_override=false", "--num_runs=1", "--id=0", "--time=manual1",
               "--faces_target_count=50000",
               f"--input=./examples/{name}.glb",
               "--output_dir=tmp"]
        log("unirig extract (local Blender): " + " ".join(cmd[:6]) + " ...")
        r = subprocess.run(cmd, cwd=unirig_local, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=1800)
        with open(os.path.join(out_dir, f"{name}-unirig-extract.log"), "wb") as f:
            f.write(r.stdout)
        if r.returncode != 0:
            raise RuntimeError(f"unirig extract failed (exit {r.returncode}); "
                               f"see {name}-unirig-extract.log")
        if not os.path.isfile(raw_npz):
            raise RuntimeError(f"unirig extract produced no {raw_npz}")
        log("unirig infer (remote GPU box): skeleton + skin")
        def ssh(cmd, timeout=1800):
            r = subprocess.run(["ssh", "-o", "BatchMode=yes",
                                "-o", "ConnectTimeout=10", infer_host, cmd],
                               capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0:
                raise RuntimeError(f"ssh {infer_host}: {cmd}\n{r.stderr}")
            return r.stdout
        ssh(f"mkdir -p ~/UniRig/dataset_inference_clean/examples/{name}")
        subprocess.run(["scp", "-o", "BatchMode=yes", raw_npz,
                        f"{infer_host}:~/UniRig/dataset_inference_clean/examples/{name}/raw_data.npz"],
                       check=True)
        ssh(f"cd ~/UniRig && ~/unirig-venv/bin/python "
            f"src/inference/get_list.py --config=configs/data/quick_inference.yaml")
        ssh(f"cd ~/UniRig && bash scripts_local/infer_skeleton.sh > skeleton_run.log 2>&1")
        ssh(f"cd ~/UniRig && bash scripts_local/infer_skin.sh > skin_run.log 2>&1")
        ssh(f"test -f ~/UniRig/dataset_inference_clean/examples/{name}/predict_skeleton.npz")
        ssh(f"test -f ~/UniRig/results/dataset_inference_clean/examples/{name}/predict_skin.npz")
        os.makedirs(pred_dir, exist_ok=True)
        subprocess.run(["scp", "-o", "BatchMode=yes",
                        f"{infer_host}:~/UniRig/dataset_inference_clean/examples/{name}/predict_skeleton.npz",
                        f"{infer_host}:~/UniRig/results/dataset_inference_clean/examples/{name}/predict_skin.npz",
                        pred_dir + "/"], check=True)
        summary["infer"] = "remote"
    else:
        summary["infer"] = "reused predictions"

    conformed = os.path.join(out_dir, f"{name}-unirig.glb")
    cmd = [BLENDER, "-b", "--python-exit-code", "1", "--python",
           os.path.join(ROOT, "scripts", "unirig_conform_mixamo.py"), "--",
           "--src", src_glb, "--example", name,
           "--unirig", unirig_local, "--pred-dir", pred_dir,
           "--out", conformed]
    log("unirig conform (Mixamo 63-bone): " + " ".join(cmd[:6]))
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=1800)
    with open(os.path.join(out_dir, f"{name}-unirig-conform.log"), "wb") as f:
        f.write(r.stdout)
    if r.returncode != 0:
        tail = r.stdout.decode(errors="replace")[-1500:]
        raise RuntimeError(f"unirig conform failed (exit {r.returncode}); "
                           f"log tail:\n{tail}")
    for line in r.stdout.decode(errors="replace").splitlines():
        if line.startswith("@@JSON@@ "):
            summary.update(json.loads(line[len("@@JSON@@ "):]))
    if not os.path.isfile(conformed):
        raise RuntimeError(f"unirig conform produced no {conformed}")
    return conformed, summary


def run(cmd, log_path):
    log("run: " + " ".join(str(c) for c in cmd[:6]) + " ...")
    with open(log_path, "wb") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        with open(log_path, "rb") as f:
            tail = f.read()[-2000:].decode(errors="replace")
        log(f"FAILED (exit {r.returncode}); log tail:\n{tail}")
        raise RuntimeError(f"stage failed: {cmd[0]} (see {log_path})")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "assets", "rigged"))
    ap.add_argument("--clips", default=DEFAULT_CLIPS)
    ap.add_argument("--smooth", type=int, default=8,
                    help="Taubin iterations for raw sculptures (0=off)")
    ap.add_argument("--no-flip-facing", action="store_true",
                    help="keep the source clip's front/back direction for raw "
                         "generated models (default: flip 180 deg — Mixamo and "
                         "authored poses ship front-to-back on these rigs)")
    ap.add_argument("--weld-export", action="store_true",
                    help="weld duplicate mesh vertices right before GLB export "
                         "(cuts skinned-mesh size on dense sculpts)")
    ap.add_argument("--no-freeze-toes", action="store_true",
                    help="keep animated toe bones for raw generated models "
                         "(default: frozen — tip-pivoted toes otherwise fold down)")
    ap.add_argument("--no-freeze-fingers", action="store_true",
                    help="keep animated finger bones for raw generated models "
                         "(default: frozen — sculpted fingers tear into claws "
                         "when the source phalanges are rotated)")
    ap.add_argument("--relax-extremities", action="store_true",
                    help="relax foot/hand creases locally after the T-pose bake")
    ap.add_argument("--relax-iterations", type=int, default=3,
                    help="Taubin passes for --relax-extremities (default 3)")
    ap.add_argument("--head-face-rigid", action="store_true",
                    help="extend rigid head weighting to the lower face/jaw "
                         "(avatarforge-style jaw-flex fix)")
    ap.add_argument("--no-mixamo-head-pivot", action="store_true",
                    help="keep the tracer's high Head/Neck joints for raw "
                         "generated models (default: place them at Mixamo "
                         "skull-base proportions to avoid jaw shear)")
    ap.add_argument("--no-measure-fingers", action="store_true",
                    help="use procedural finger joints instead of measuring "
                         "them from the hand mesh")
    ap.add_argument("--no-straighten", action="store_true",
                    help="keep the source limb geometry (skip the mesh "
                         "straightening pass that can tear dense hands/feet)")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--force-geometry", action="store_true",
                    help="treat the input as a raw sculpture even if it has a skin")
    ap.add_argument("--max-tris", type=int, default=0,
                    help="decimate skinned meshes above this triangle budget (0=off)")
    ap.add_argument("--repair", default=None,
                    help="comma-separated repair ids (toe-drop,leg-bind,face-arms) applied in the clip bake")
    ap.add_argument("--no-weld", action="store_true",
                    help="skip the duplicate-vertex weld preprocessing on raw sculptures")
    ap.add_argument("--rig-method", choices=("geometry", "unirig"),
                    default=os.environ.get("UNIRIG_METHOD", "geometry"),
                    help="rig stage for raw sculptures: 'geometry' (default, "
                         "landmark-fitted) or 'unirig' (learned skeleton+skin "
                         "via the UniRig ROCm box, conformed to the Mixamo "
                         "63-bone hierarchy; needs UNIRIG_LOCAL, UNIRIG_INFER_HOST and "
                         "BLENDER_PYDEPS — inference reuses existing "
                         "predictions when present)")
    ap.add_argument("--remesh", type=int, default=0, metavar="QUADS",
                    help="quad-remesh raw sculptures to ~QUADS quads + re-bake texture "
                         "(AutoRemesher; 0=off, keeps original density)")
    ap.add_argument("--max-canonical-verts", type=int, default=60000, metavar="N",
                    help="refuse the geometry-inspection path above this raw vert "
                         "count (0=off) — canonicalization can balloon 3-6x")
    ap.add_argument("--adaptivity", type=float, default=0.3,
                    help="AutoRemesher curvature adaptivity (lower=more uniform density)")
    ap.add_argument("--tex-size", type=int, default=1024,
                    help="baked texture resolution when --remesh is used")
    args = ap.parse_args()

    model = os.path.abspath(os.path.expanduser(args.model))
    if not os.path.exists(model):
        log(f"missing input: {model}")
        sys.exit(2)
    name = args.name or os.path.splitext(os.path.basename(model))[0]
    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    os.makedirs(out_dir, exist_ok=True)
    render_dir = os.path.join(out_dir, "renders", name)
    final = os.path.join(out_dir, f"{name}.glb")
    report = {"model": model, "name": name, "rigMethod": args.rig_method,
              "stages": {}}

    info = probe(model)
    if args.force_geometry:
        info["rigged"] = False
        info["forcedGeometry"] = True
    report["input"] = info
    log(f"input: {model} ({'rigged ' + info['convention'] if info['rigged'] else 'raw sculpture'}"
        + (f", limb weight fraction {info['limbWeightFraction']:.2f}" if info.get('limbWeightFraction') is not None else "")
        + ")")
    if not info["rigged"] and args.remesh <= 0 and args.rig_method == "geometry" \
            and args.max_canonical_verts > 0:
        verts = info.get("verts")
        if verts and verts > args.max_canonical_verts:
            log(f"RAW mesh too dense for the geometry-inspection path: {verts} verts "
                f"> {args.max_canonical_verts} budget — canonicalization balloons free "
                f"verts and the weight phase can hang for hours. Use --remesh N "
                f"(e.g. 20000) or --max-canonical-verts.")
            sys.exit(2)

    bake_src = model
    if not info["rigged"]:
        # ── mesh preprocessing (raw sculpture): weld gaps, optional quad remesh ──
        rig_src = model
        if args.remesh > 0 and args.rig_method != "geometry":
            log("note: --remesh implies the Rigify chain; --rig-method ignored")
        if args.remesh > 0:
            cleaned = os.path.join(out_dir, f"{name}-cleaned.glb")
            prep = mesh_prep.remesh_glb(model, cleaned, args.remesh, args.adaptivity,
                                        args.tex_size, workdir=os.path.join(out_dir, f"{name}-prep"))
            report["stages"]["meshPrep"] = {"mode": "remesh", "verts": prep.get("verts"),
                                            "autoremesher": prep.get("report", "")}
            rig_src = cleaned
            log(f"remeshed sculpture -> {prep.get('verts')} verts (texture re-baked)")
        elif not args.no_weld:
            cleaned = os.path.join(out_dir, f"{name}-cleaned.glb")
            prep = mesh_prep.weld_glb(model, cleaned, log_path=os.path.join(out_dir, f"{name}-weld.log"))
            report["stages"]["meshPrep"] = {"mode": "weld", "weld": prep.get("weld")}
            rig_src = cleaned
            log("welded duplicate vertices (gap fix, texture preserved)")
        if args.remesh > 0:
            # ── Rigify rig on the clean quad mesh (geometry landmarks are fragile
            #    on remeshed input; Rigify fit + measured arms + voxel-proxy skin
            #    handles it robustly). Produces a Mixamo-renamable game skeleton. ──
            rigify_log = os.path.join(out_dir, f"{name}-rigify.log")
            rigged = os.path.join(out_dir, f"{name}-rigify.glb")
            cmd = [BLENDER, "-b", "--python-exit-code", "1", "--python",
                   os.path.join(ROOT, "scripts", "rigify_chain.py"), "--", rig_src, rigged]
            run(cmd, rigify_log)
            if not os.path.exists(rigged):
                log(f"missing rigify product: {rigged}"); sys.exit(1)
            for line in open(rigify_log, "rb").read().decode(errors="replace").splitlines():
                if line.startswith("@@JSON@@"):
                    report["stages"]["rigifyRig"] = json.loads(line[len("@@JSON@@"):])
            bake_src = rigged
            report["stages"]["rigifyLog"] = rigify_log
        elif args.rig_method == "unirig":
            # ── learned rig: UniRig skeleton+skin -> Mixamo 63-bone conform ──
            try:
                conformed, summary = unirig_stage(rig_src, name, out_dir)
            except Exception as exc:
                log(f"UNIRIG RIG FAILED: {exc}")
                report["stages"]["unirigRig"] = {"error": str(exc)}
                with open(os.path.join(out_dir, f"{name}-report.json"), "w") as f:
                    json.dump(report, f, indent=1)
                sys.exit(1)
            report["stages"]["unirigRig"] = summary
            report["stages"]["unirigLog"] = os.path.join(out_dir,
                                                         f"{name}-unirig-conform.log")
            bake_src = conformed
            log(f"unirig rig conformed: {summary.get('bones')} bones, "
                f"coverage {summary.get('coverage')}")
        else:
            # ── geometry-inspection rig (raw sculpture) ──────────────────────
            canon_log = os.path.join(out_dir, f"{name}-canonical.log")
            cmd = [BLENDER, "-b", "--python-exit-code", "1", "--python",
                   os.path.join(ROOT, "scripts", "build-canonical.py"), "--",
                   "--src", rig_src, "--name", name, "--no-clips",
                   "--smooth", str(args.smooth)]
            if args.no_render:
                cmd.append("--no-render")
            if args.relax_extremities:
                cmd.append("--relax-extremities")
                cmd += ["--relax-iterations", str(args.relax_iterations)]
            if args.head_face_rigid:
                cmd.append("--head-face-rigid")
            if not args.no_mixamo_head_pivot:
                cmd.append("--mixamo-head-pivot")
            if not args.no_measure_fingers:
                cmd.append("--measure-fingers")
            if args.no_straighten:
                cmd.append("--skip-straighten")
            run(cmd, canon_log)
            canonical = os.path.join(ROOT, "assets", "imported", f"{name}-canonical.glb")
            if not os.path.exists(canonical):
                log(f"missing canonical product: {canonical}")
                sys.exit(1)
            rig_json = os.path.join(ROOT, "data", "canonical", f"{name}-rig.json")
            if os.path.exists(rig_json):
                with open(rig_json) as f:
                    rj = json.load(f)
                report["stages"]["geometryRig"] = {
                    "landmarks": rj.get("landmarks", {}),
                    "containmentFail": rj.get("landmarkDiagnostics", {}).get("containment_fail", []),
                    "weightCoverage": rj.get("rig", {}).get("weightCoverage"),
                    "boneHeat": rj.get("rig", {}).get("boneHeat"),
                    "tpose": rj.get("tpose"),
                    "smoothing": rj.get("smoothing"),
                    "poseStretch": {k: v.get("p99") for k, v in rj.get("poses", {}).items()},
                    "quality": rj.get("quality", {}),
                    "armLandmarkGate": rj.get("armLandmarkGate", []),
                    "headPivot": rj.get("headPivot", {}),
                }
                hp = rj.get("headPivot", {})
                if hp.get("flags") and not hp.get("corrected"):
                    log("WARNING: Mixamo head-pivot gate flagged: " +
                        "; ".join(hp["flags"]))
                if report["stages"]["geometryRig"]["containmentFail"]:
                    log("WARNING: landmark containment gate flagged segments: "
                        + str(report["stages"]["geometryRig"]["containmentFail"]))
                if rj.get("quality", {}).get("suspect"):
                    log("WARNING: geometry rig quality flagged: "
                        + "; ".join(rj["quality"]["suspect"]))
            bake_src = canonical
            report["stages"]["geometryRigLog"] = canon_log
    else:
        report["stages"]["geometryRig"] = "skipped (input already rigged)"

    # ── clip bake (uniform for both modes) ───────────────────────────────
    bake_log = os.path.join(out_dir, f"{name}-bake.log")
    cmd = [BLENDER, "-b", "--python-exit-code", "1", "--python",
           os.path.join(ROOT, "scripts", "bake_clips.py"), "--",
           "--model", bake_src, "--out", final, "--clips", args.clips,
           "--mixamo-names"]
    if args.max_tris > 0:
        cmd += ["--max-tris", str(args.max_tris)]
    if args.repair:
        cmd += ["--repair", args.repair]
    if not args.no_render:
        cmd += ["--render-dir", render_dir]
    else:
        cmd.append("--no-render")
    flip_facing = (not info["rigged"]) and not args.no_flip_facing
    if flip_facing:
        cmd.append("--flip-facing")
        log("facing flip: applying 180 deg correction to all clips "
            "(raw generated model)")
    if args.weld_export:
        cmd.append("--weld-export")
        log("weld-export: merging duplicate vertices before GLB export")
    freeze_toes = (not info["rigged"]) and not args.no_freeze_toes
    if freeze_toes:
        cmd.append("--freeze-toes")
        log("freeze-toes: toe bones held rigid in the foot frame")
    freeze_fingers = (not info["rigged"]) and not args.no_freeze_fingers
    if freeze_fingers:
        cmd.append("--freeze-fingers")
        log("freeze-fingers: finger bones held rigid (sculpted fingers tear when animated)")
    run(cmd, bake_log)
    n_webp = transcode_webp(final)
    if n_webp:
        log(f"transcoded {n_webp} webp texture(s) to PNG (Bevy compatibility)")
    report["stages"]["clipBake"] = {"clips": args.clips.split(","), "log": bake_log,
                                    "webpTranscoded": n_webp,
                                    "flipFacing": flip_facing}

    # ── validator hard gate ──────────────────────────────────────────────
    swings = any(c in args.clips for c in ("forehand", "backhand", "serve"))
    vreport = os.path.join(out_dir, f"{name}-validate.json")
    vcmd = [sys.executable, os.path.join(ROOT, "scripts", "validate_rigged.py"),
            final, "--report", vreport]
    if swings:
        vcmd.append("--require-swings")
    v = subprocess.run(vcmd, capture_output=True, text=True)
    print(v.stdout)
    report["stages"]["validator"] = {"exit": v.returncode, "report": vreport}
    if v.returncode != 0:
        log("VALIDATOR FAILED — pipeline output rejected")
        with open(os.path.join(out_dir, f"{name}-report.json"), "w") as f:
            json.dump(report, f, indent=1)
        sys.exit(1)

    report["pass"] = True
    report["output"] = final
    if not args.no_render:
        report["renders"] = render_dir
    with open(os.path.join(out_dir, f"{name}-report.json"), "w") as f:
        json.dump(report, f, indent=1)
    log(f"PIPELINE PASS: {final}")


if __name__ == "__main__":
    main()
