#!/usr/bin/env python3
# Third-party: xatlas, OptCuts, Blender (GPL). See NOTICE.
"""uvgami_unwrap — engine-based UV unwrap for the remesh stage.

ENGINE SRC_OBJ DST_OBJ
  ENGINE   optcuts | xatlas (anything else -> clean error)
  SRC_OBJ  triangulated (or any) OBJ to unwrap
  DST_OBJ  output; the engine-written unwrapped OBJ (same geometry, UVs added)

Pipeline behaviour:
  1. Triangulate SRC_OBJ via headless Blender (bmesh) -> temp triangulated OBJ
  2. Run the chosen unwrap engine on that OBJ (abs paths)
  3. Verify DST_OBJ exists and carries UVs, else fail with a clear error

Engines are resolved, in order:
  1. $UVGAMI_ENGINE_DIR (dir containing the `optcuts` and `xatlas` binaries)
  2. repo-local `.uvgami-engines/` (gitignored; copy the binaries there or set
     UVGAMI_ENGINE_DIR)

The engines are GPL-3.0 binaries downloaded from the UVgami upstream
repository — do NOT commit them into the repo.

Env: BLENDER (blender), UVGAMI_ENGINE_DIR, UVGAMI_XLATLAS_MAX_COST (optional).
CLI:  python3 uvgami_unwrap.py <engine> <SRC_OBJ> <DST_OBJ>
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

BLENDER = os.environ.get("BLENDER", "blender")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ENGINES = ("optcuts", "xatlas")

_TRIANGILIZE = r"""
import sys, json
import bpy, bmesh
a = sys.argv[sys.argv.index("--") + 1:]
src, out = a[0], a[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=src)
objs = [o for o in bpy.data.objects if o.type == "MESH"]
if not objs:
    print("UVGAMI_ERROR: no mesh in import"); sys.exit(2)
total_before = total_after = 0
for ob in objs:
    bm = bmesh.new(); bm.from_mesh(ob.data)
    total_before += len(bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    total_after += len(bm.faces)
    bm.to_mesh(ob.data); bm.free()
    ob.data.update()
bpy.ops.wm.obj_export(filepath=out, export_materials=False, export_normals=True,
                       export_uv=False, forward_axis="NEGATIVE_Z", up_axis="Y")
print("@@JSON@@" + json.dumps({"faces_before": total_before, "faces_after": total_after, "out": out}))
"""


def _teardown_tmp_dir(tmp_dir):
    try:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        pass


def engine_dir():
    env = os.environ.get("UVGAMI_ENGINE_DIR")
    if env:
        return os.path.abspath(env)
    return os.path.join(REPO_ROOT, ".uvgami-engines")


def find_engine(engine):
    """Return absolute path of the engine binary, or None."""
    if engine not in ENGINES:
        return None
    d = engine_dir()
    candidate = os.path.join(d, engine)
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    return None


def triangulate(src_obj, out_obj, log_path=None):
    """Triangulate SRC_OBJ (headless Blender) -> out_obj. Returns stats dict."""
    tmp = tempfile.mkdtemp(prefix="uvgami_tri_")
    script = os.path.join(tmp, "triangulate.py")
    with open(script, "w") as f:
        f.write(_TRIANGILIZE)
    cmd = [BLENDER, "-b", "--python-exit-code", "1", "--python", script, "--", src_obj, out_obj]
    with open(log_path or (out_obj + ".triangulate.log"), "wb") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not os.path.isfile(out_obj):
        tail = open(log_path or (out_obj + ".triangulate.log"), "rb").read()[-2000:].decode(errors="replace")
        _teardown_tmp_dir(tmp)
        raise RuntimeError(f"triangulation failed (exit {r.returncode}):\n{tail}")
    _teardown_tmp_dir(tmp)
    log_text = open(log_path or (out_obj + ".triangulate.log"), "rb").read().decode(errors="replace")
    for line in log_text.splitlines():
        if line.startswith("@@JSON@@"):
            return json.loads(line[len("@@JSON@@"):])
    return {"faces_before": None, "faces_after": None, "out": out_obj}


def _parse_obj_uvs(path):
    vt = faces_with_vt = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("vt "):
                vt += 1
            elif line.startswith("f "):
                toks = line.split()[1:]
                if any("/" in t and len(t.split("/")) >= 2 and t.split("/")[1] for t in toks):
                    faces_with_vt += 1
    return vt, faces_with_vt


def run_engine(engine, tri_obj, dst_obj, log_path=None, tmp_work=None):
    """Run the unwrap engine on the triangulated OBJ; returns dst_obj."""
    binary = find_engine(engine)
    if binary is None:
        raise RuntimeError(
            f"unwrap engine {engine!r} not available: expected executable at "
            f"{os.path.join(engine_dir(), engine)} "
            "(set UVGAMI_ENGINE_DIR or place the binary in the repo-local "
            ".uvgami-engines/ directory — gitignored)"
        )
    src_abs, dst_abs = os.path.abspath(tri_obj), os.path.abspath(dst_obj)
    os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
    if engine == "optcuts":
        # optcuts writes <stem>.obj into the given output directory; use a temp
        # dir and copy to dst_abs so the output directory stays clean
        engine_out = os.path.join(tmp_work or os.path.dirname(dst_abs), "engine_out")
        os.makedirs(engine_out, exist_ok=True)
        cmd = [binary, "-i", src_abs, "-o", engine_out + "/"]
    elif engine == "xatlas":
        cmd = [binary, "-i", src_abs, "-o", dst_abs]
        mc = os.environ.get("UVGAMI_XLATLAS_MAX_COST")
        if mc:
            cmd += ["--max-cost", mc]
    else:
        raise RuntimeError(f"unknown engine {engine!r} (expected one of {ENGINES})")
    log_path = log_path or (dst_abs + ".engine.log")
    with open(log_path, "wb") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if engine == "optcuts":
        produced = os.path.join(engine_out, os.path.splitext(os.path.basename(src_abs))[0] + ".obj")
        if r.returncode != 0 or not os.path.isfile(produced):
            tail = open(log_path, "rb").read()[-2000:].decode(errors="replace")
            raise RuntimeError(f"optcuts failed (exit {r.returncode}):\n{tail}")
        if os.path.abspath(produced) != dst_abs:
            shutil.copyfile(produced, dst_abs)
    else:
        if r.returncode != 0 or not os.path.isfile(dst_abs):
            tail = open(log_path, "rb").read()[-2000:].decode(errors="replace")
            raise RuntimeError(f"xatlas failed (exit {r.returncode}):\n{tail}")
    if not os.path.isfile(dst_abs):
        raise RuntimeError(f"engine {engine} did not produce {dst_abs}")
    vt, fv = _parse_obj_uvs(dst_abs)
    if vt == 0 or fv == 0:
        raise RuntimeError(f"engine {engine} produced OBJ with no UVs: {dst_abs}")
    log_text = open(log_path, "rb").read().decode(errors="replace") if os.path.isfile(log_path) else ""
    return {"dst": dst_abs, "vt": vt, "faces_with_vt": fv,
            "engine_log_tail": log_text[-1500:]}


def unwrap(engine, src_obj, dst_obj, log_path=None):
    engine = engine.lower()
    if engine not in ENGINES:
        raise RuntimeError(f"unknown engine {engine!r} (expected one of {ENGINES})")
    src_obj, dst_obj = os.path.abspath(src_obj), os.path.abspath(dst_obj)
    if not os.path.isfile(src_obj):
        raise RuntimeError(f"source OBJ not found: {src_obj}")
    tmp_dir, tri_obj = None, None
    try:
        tmp_dir = tempfile.mkdtemp(prefix="uvgami_unwrap_")
        tri_obj = os.path.join(tmp_dir, "tri_input.obj")
        tri_log = os.path.join(tmp_dir, "triangulate.log")
        stats = triangulate(src_obj, tri_obj, tri_log)
        engine_result = run_engine(engine, tri_obj, dst_obj, log_path, tmp_work=tmp_dir)
        engine_result["triangulate"] = stats
        return engine_result
    finally:
        if tmp_dir and os.path.isdir(tmp_dir):
            _teardown_tmp_dir(tmp_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", choices=ENGINES)
    ap.add_argument("src")
    ap.add_argument("dst")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = ap.parse_args(argv)
    res = unwrap(args.engine, args.src, args.dst)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
