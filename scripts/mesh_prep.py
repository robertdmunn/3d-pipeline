#!/usr/bin/env python3
# Third-party: Blender (GPL), AutoRemesher. See NOTICE.
"""mesh_prep — texture-safe mesh preprocessing for the rigging pipelines.

Two operations, both run headless through Blender (so UVs/materials survive):

  weld_glb(src, dst)
      Merge coincident duplicate vertices + consistent normals. This is the fix
      for the pixal3d "small gaps": the raw sculptures ship ~60k unwelded
      duplicate verts that read as ~120k open boundary edges; welding collapses
      them to a few dozen real openings. Texture/UV preserved.

  remesh_glb(src, dst, target_quads, adaptivity, unwrap_engine="smart_project")
      Weld -> AutoRemesher clean quad retopology -> UV unwrap -> bake the
      diffuse colour from the original textured mesh onto the new quads
      (selected-to-active) -> export a textured, manifold, low-poly GLB. Solves
      the dense-mesh problem AND heals gaps; texture is re-baked because
      remeshing discards the original UV layout.

      unwrap_engine: "smart_project" (default, Blender built-in, unchanged) or
      "optcuts" / "xatlas" (UVgami engines via scripts/uvgami_unwrap.py).
      Engine mode requires the engine binary in $UVGAMI_ENGINE_DIR or the
      repo-local .uvgami-engines/ (gitignored); smart_project stays the default.

Env: BLENDER (blender), AUTOREMESHER (~/git/third-party/autoremesher/autoremesher).
CLI:  python3 mesh_prep.py weld SRC DST [--threshold 1e-5]
      python3 mesh_prep.py remesh SRC DST [--target-quads 40000] [--adaptivity 0.3] [--tex-size 1024] [--unwrap-engine smart_project|optcuts|xatlas]
"""
import argparse
import os
import subprocess
import sys
import tempfile

BLENDER = os.environ.get("BLENDER", "blender")
AUTOREMESHER = os.environ.get("AUTOREMESHER", os.path.expanduser("~/git/third-party/autoremesher/autoremesher"))

_WELD = r"""
import sys, json
import bpy, bmesh
a = sys.argv[sys.argv.index("--") + 1:]
src, dst = a[0], a[1]
thr = float(a[2]) if len(a) > 2 else 1e-5
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
def boundary(o):
    bm = bmesh.new(); bm.from_mesh(o.data)
    n = sum(1 for e in bm.edges if len(e.link_faces) == 1); bm.free(); return n
stats = []
for ob in [o for o in bpy.data.objects if o.type == "MESH"]:
    b0, v0 = boundary(ob), len(ob.data.vertices)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=thr)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    stats.append({"name": ob.name, "verts_before": v0, "verts_after": len(ob.data.vertices),
                  "boundary_before": b0, "boundary_after": boundary(ob)})
# Without export_normals=False, Blender writes a per-face NORMALS accessor
# and duplicates every vertex (~6x) — the canonical pipeline then processes
# 208k verts instead of 35k and hangs. Position-only export preserves the
# indexed structure.
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_image_format="AUTO",
                          export_materials="EXPORT", export_normals=False)
print("@@JSON@@" + json.dumps({"weld": stats, "dst": dst}))
"""

_EXPORT_OBJ = r"""
import sys
import bpy
a = sys.argv[sys.argv.index("--") + 1:]
src, obj = a[0], a[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
for ob in [o for o in bpy.data.objects if o.type != "MESH"]:
    bpy.data.objects.remove(ob, do_unlink=True)
bpy.ops.wm.obj_export(filepath=obj, export_materials=False, export_normals=True,
                      export_uv=False, forward_axis="NEGATIVE_Z", up_axis="Y")
"""

_BAKE = r"""
import sys, json
import bpy
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]
src, quads, dst = a[0], a[1], a[2]
tex_size = int(a[3]) if len(a) > 3 else 1024
unwrap_engine = a[4] if len(a) > 4 else "smart_project"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
src_obs = [o for o in bpy.data.objects if o.type == "MESH"]
bpy.ops.wm.obj_import(filepath=quads)
tgt = [o for o in bpy.data.objects if o.type == "MESH" and o not in src_obs][0]
tgt.name = "Remeshed"
# UV unwrap target
# optcuts/xatlas: the target OBJ was already unwrapped by uvgami_unwrap.py
if unwrap_engine == "smart_project":
    bpy.context.view_layer.objects.active = tgt
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
else:
    if not tgt.data.uv_layers:
        raise RuntimeError(f"engine {unwrap_engine} target has no UVs: {quads}")
# baked material
img = bpy.data.images.new("BakedDiffuse", tex_size, tex_size, alpha=False)
mat = bpy.data.materials.new("BakedMat"); mat.use_nodes = True
tex = mat.node_tree.nodes.new("ShaderNodeTexImage"); tex.image = img
mat.node_tree.nodes.active = tex
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf:
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
tgt.data.materials.clear(); tgt.data.materials.append(mat)
# bake diffuse colour source -> target
sc = bpy.context.scene
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 1
sc.render.bake.use_selected_to_active = True
sc.render.bake.cage_extrusion = 0.12
sc.render.bake.max_ray_distance = 0.6
for o in bpy.data.objects:
    o.select_set(False)
for o in src_obs:
    o.select_set(True)
tgt.select_set(True); bpy.context.view_layer.objects.active = tgt
bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"})
img.filepath_raw = dst + ".diffuse.png"; img.file_format = "PNG"; img.save()
for o in bpy.data.objects:
    o.select_set(False)
tgt.select_set(True); bpy.context.view_layer.objects.active = tgt
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True,
                          export_image_format="AUTO", export_materials="EXPORT")
print("@@JSON@@" + json.dumps({"verts": len(tgt.data.vertices), "uv": len(tgt.data.uv_layers),
                               "diffuse": img.filepath_raw, "dst": dst}))
"""


def _run_blender(body, args, log_path):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(body)
        script = f.name
    cmd = [BLENDER, "-b", "--python-exit-code", "1", "--python", script, "--"] + [str(x) for x in args]
    with open(log_path, "wb") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    os.unlink(script)
    if r.returncode != 0:
        tail = open(log_path, "rb").read()[-2000:].decode(errors="replace")
        raise RuntimeError(f"mesh_prep blender stage failed (exit {r.returncode}):\n{tail}")
    return open(log_path, "rb").read().decode(errors="replace")


def weld_glb(src, dst, threshold=1e-5, log_path=None):
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    log_path = log_path or (dst + ".weld.log")
    out = _run_blender(_WELD, [src, dst, threshold], log_path)
    return _json_line(out)


def remesh_glb(src, dst, target_quads=40000, adaptivity=0.3, tex_size=1024,
               workdir=None, log_path=None, unwrap_engine="smart_project"):
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    if unwrap_engine not in ("smart_project", "optcuts", "xatlas"):
        raise RuntimeError(f"unknown unwrap_engine {unwrap_engine!r} (expected smart_project, optcuts or xatlas)")
    if unwrap_engine != "smart_project":
        # fail fast on a missing engine before any heavy work
        import uvgami_unwrap
        if uvgami_unwrap.find_engine(unwrap_engine) is None:
            raise RuntimeError(
                f"unwrap engine {unwrap_engine!r} not available: expected executable at "
                f"{os.path.join(uvgami_unwrap.engine_dir(), unwrap_engine)} "
                "(set UVGAMI_ENGINE_DIR or place the binary in the repo-local "
                ".uvgami-engines/ directory — gitignored)"
            )
    if not os.path.isfile(AUTOREMESHER):
        raise RuntimeError(f"AutoRemesher not built: {AUTOREMESHER} (run ~/git/third-party/autoremesher/build-headless.sh)")
    wd = workdir or tempfile.mkdtemp(prefix="mesh_prep_")
    os.makedirs(wd, exist_ok=True)
    log_path = log_path or (dst + ".remesh.log")
    welded = os.path.join(wd, "welded.glb")
    weld_glb(src, welded, log_path=os.path.join(wd, "weld.log"))
    obj = os.path.join(wd, "input.obj")
    _run_blender(_EXPORT_OBJ, [welded, obj], os.path.join(wd, "export.log"))
    quads = os.path.join(wd, "quads.obj")
    rpt = os.path.join(wd, "autoremesher_report.txt")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    with open(os.path.join(wd, "autoremesher.log"), "wb") as lf:
        r = subprocess.run([AUTOREMESHER, "-i", obj, "-o", quads,
                            "--target-quads", str(target_quads), "--adaptivity", str(adaptivity),
                            "--report", rpt], stdout=lf, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0 or not os.path.isfile(quads):
        raise RuntimeError(f"AutoRemesher failed (exit {r.returncode}); see {wd}/autoremesher.log")
    unwrapped = quads
    unwrap_info = None
    if unwrap_engine != "smart_project":
        import uvgami_unwrap
        unwrapped = os.path.join(wd, "unwrapped.obj")
        unwrap_info = uvgami_unwrap.unwrap(unwrap_engine, quads, unwrapped)
    out = _run_blender(_BAKE, [welded, unwrapped, dst, tex_size, unwrap_engine], log_path)
    res = _json_line(out)
    res["unwrap_engine"] = unwrap_engine
    res["unwrap"] = unwrap_info
    res["workdir"] = wd
    res["report"] = open(rpt).read() if os.path.isfile(rpt) else ""
    return res


def _json_line(out):
    import json
    for line in out.splitlines():
        if line.startswith("@@JSON@@"):
            return json.loads(line[len("@@JSON@@"):])
    return {"raw": out[-500:]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weld"); w.add_argument("src"); w.add_argument("dst"); w.add_argument("--threshold", type=float, default=1e-5)
    r = sub.add_parser("remesh"); r.add_argument("src"); r.add_argument("dst")
    r.add_argument("--target-quads", type=int, default=40000); r.add_argument("--adaptivity", type=float, default=0.3)
    r.add_argument("--tex-size", type=int, default=1024); r.add_argument("--workdir", default=None)
    r.add_argument("--unwrap-engine", default="smart_project", choices=("smart_project", "optcuts", "xatlas"))
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = ap.parse_args(argv)
    if args.cmd == "weld":
        print(weld_glb(args.src, args.dst, args.threshold))
    else:
        res = remesh_glb(args.src, args.dst, args.target_quads, args.adaptivity, args.tex_size, args.workdir, unwrap_engine=args.unwrap_engine)
        print(res.get("report", "")); print({k: v for k, v in res.items() if k != "report"})


if __name__ == "__main__":
    main()
