"""Procedural face morphs for single-mesh, painted-face characters.

The Scenario meshes arrive as ONE skinned mesh with the face painted into the
diffuse texture: no eye geometry, no jaw bone, no morph targets. Such a
character can never blink, talk or emote — the vtuber app reports
`morphs: 0, expressions: []` for all eight imports.

The face layout is derived from the RIG ITSELF. The Head bone runs from the
jaw base to the top of the skull, and its length is the one anatomical ruler
every one of these characters shares (measured on street-kid: eyes at
head_z + 0.50 L, +/- 0.11 L; mouth at head_z + 0.18 L — the same fractions
land on the painted features). The eye/mouth regions are then selected from
the front surface of the head: vertices inside the ellipse, on the camera-
facing side, within the depth band of the face plane.

Morphs built (VRM preset names):

  blink  — collapse the eye region onto the lid line
  aa     — jaw open (lips part symmetrically)
  ih/ee  — jaw open a little, mouth widened
  ou     — pucker (corners pulled in)
  oh     — round open
  happy  — mouth corners up
  angry  — brow band down

The exporter writes these as glTF morph targets; `glb_to_vrm.mjs` binds them
to VRM expressions.
"""

import bpy
from mathutils import Vector

MORPH_NAMES = ("blink", "aa", "ih", "ou", "ee", "oh", "happy", "angry")

# fractions of the Head bone length
EYE_DZ = 0.50
EYE_DX = 0.11
EYE_W = 0.135
EYE_H = 0.075
MOUTH_DZ = 0.18
MOUTH_W = 0.25
MOUTH_H = 0.100
BROW_DZ = 0.10
BROW_W = 0.30
BROW_H = 0.07


def _rest(ob, i):
    return ob.matrix_world @ ob.data.vertices[i].co


def head_frame(arm, ob):
    """Head bone head/tail in world space: the face's anatomical ruler.

    On some of these rigs the Head bone is a degenerate stub (samurai 2.6 cm,
    robot 0.6 cm, barbarian 2.5 cm, all pointing DOWN), so the ruler falls back
    to the head mesh: the vertices weighted to Head/Neck, measured from the
    neck bone's head up to their top."""
    head = arm.data.bones.get("Head")
    if head is None:
        return None
    mw = arm.matrix_world
    hh = mw @ head.head_local
    ht = mw @ head.tail_local
    length = max(head.length, ht.z - hh.z)
    if length >= 0.10:
        return hh, ht, length

    # Final fallback: these are canonicalized to 1.8 m with feet at z=0, so
    # the head is the top ~0.22 m of the mesh whatever the bone weights say
    # (the samurai/barbarian/robot rigs put almost nothing in Head/Neck).
    neck = arm.data.bones.get("Neck")
    neck_z = float((mw @ neck.head_local).z) if neck else float(hh.z)
    cx = float((mw @ neck.head_local).x) if neck else float(hh.x)
    # the head top is the highest vertex near the neck's x (a raised weapon or
    # a fox's ears sit further out and must not stretch the ruler)
    tops = [p.z for p in ((mw @ v.co) for v in ob.data.vertices)
            if abs(p.x - cx) < 0.15 and p.z > neck_z]
    if not tops:
        return None
    z_top = max(tops)
    length = max(0.10, min(0.30, z_top - neck_z))
    head_pts = [p for p in ((mw @ v.co) for v in ob.data.vertices)
                if abs(p.x - cx) < 0.15 and p.z > neck_z]
    y_front = min(p.y for p in head_pts)
    return (Vector((cx, y_front, neck_z)),
            Vector((cx, y_front, neck_z + length)), length)


def face_points(arm, ob):
    framed = head_frame(arm, ob)
    if framed is None:
        return None
    hh, ht, L = framed
    cx = float(hh.x)
    eyes = {
        "eyeL": (cx - EYE_DX * L, hh.z + EYE_DZ * L),
        "eyeR": (cx + EYE_DX * L, hh.z + EYE_DZ * L),
    }
    mouth = (cx, hh.z + MOUTH_DZ * L)
    brow = (cx, hh.z + (EYE_DZ + BROW_DZ) * L)
    return {
        "L": L,
        "cx": cx,
        "eyes": eyes,
        "mouth": mouth,
        "brow": brow,
        "eye_r": (EYE_W * L, EYE_H * L),
        "mouth_r": (MOUTH_W * L, MOUTH_H * L),
        "brow_r": (BROW_W * L, BROW_H * L),
    }


def front_verts(ob, cx, chin, L, y_band):
    """Vertices on the face side of the head.

    The head box is selected FIRST (x near the neck, z between chin and the
    head top): a global "frontmost point" test otherwise locks onto a raised
    hand (barbarian), the chest (robot) or the muzzle, none of which is the
    face."""
    mw = ob.matrix_world
    nrm = mw.to_3x3()
    box = []
    for i, v in enumerate(ob.data.vertices):
        co = mw @ v.co
        if abs(co.x - cx) > 0.70 * L:
            continue
        if co.z < chin - 0.05 * L or co.z > chin + 1.05 * L:
            continue
        box.append(i)
    if not box:
        return []
    y_min = min((mw @ ob.data.vertices[i].co).y for i in box)
    out = []
    for i in box:
        v = ob.data.vertices[i]
        co = mw @ v.co
        n = (nrm @ v.normal).normalized()
        if n.y > -0.05:
            continue
        if co.y > y_min + y_band:
            continue
        out.append(i)
    return out


def _falloff(co, centre, rx, ry, soft=0.35):
    """Plateau falloff: full weight over the core of the ellipse, tapering to
    zero at its edge.

    A plain 1-d falloff zeroes the displacement at the centre (where the
    target is) and at the rim, so a blink moves the lid by a quarter of its
    height and reads as nothing. The plateau collapses the whole eye onto the
    lid line instead."""
    dx = abs(co.x - centre[0]) / max(1e-4, rx)
    dz = abs(co.z - centre[1]) / max(1e-4, ry)
    # Chebyshev metric, not euclidean: a vertex at the corner of the measured
    # bbox is then inside the plateau, where an ellipse through the same bbox
    # rejects it and the morph comes out empty.
    d = max(dx, dz)
    t = max(0.0, min(1.0, (1.0 - d) / soft))
    return t * t * (3.0 - 2.0 * t)


def build_face_morphs(ob, arm, report, tag="model"):
    """Create blink/aa/ih/ou/ee/oh/happy/angry shape keys."""
    fp = face_points(arm, ob)
    if fp is None:
        report["faceMorphs"] = {"ok": False, "why": "no Head bone"}
        return
    L = fp["L"]
    mw = ob.matrix_world
    # head box: x near the neck, z between the chin and the top of the head
    box = []
    for i, v in enumerate(ob.data.vertices):
        co = mw @ v.co
        if abs(co.x - fp["cx"]) > 0.70 * L:
            continue
        if co.z < fp["eyes"]["eyeL"][1] - 1.10 * L:
            continue
        if co.z > fp["eyes"]["eyeL"][1] + 0.60 * L:
            continue
        box.append(i)
    if len(box) < 8:
        report["faceMorphs"] = {"ok": False, "why": f"only {len(box)} head-box vertices"}
        return
    y_front = min((mw @ ob.data.vertices[i].co).y for i in box)

    def near(xz, n, radius):
        """The n nearest FRONT-HALF head-box vertices to a face point.

        Distance is measured in x/z only: a horn or helmet brim makes the
        frontmost y far from the face plane, and a 3D distance from it then
        rejects every face vertex."""
        cand = []
        for i in box:
            co = mw @ ob.data.vertices[i].co
            if co.y > y_front + 0.60 * L:
                continue
            d = ((co.x - xz[0]) ** 2 + (co.z - xz[1]) ** 2) ** 0.5
            if d <= radius:
                cand.append((d, i))
        cand.sort()
        return [i for _, i in cand[:n]]

    eye_verts = []
    for xz in fp["eyes"].values():
        eye_verts += near(xz, 16, 0.55 * L)
    if not eye_verts:
        # antennae or ears inflate the head top, pushing the predicted eye
        # line above the actual head; drop it to the median front-half height
        front_half = [i for i in box
                      if (mw @ ob.data.vertices[i].co).y <= y_front + 0.60 * L]
        if front_half:
            zs = sorted((mw @ ob.data.vertices[i].co).z for i in front_half)
            z_mid = zs[len(zs) // 2]
            eye_verts = []
            for ex, _ in fp["eyes"].values():
                eye_verts += near((ex, z_mid), 16, 0.55 * L)
            if eye_verts:
                eye_z = z_mid + 0.08 * L
                fp["eyes"] = {k: (v[0], eye_z) for k, v in fp["eyes"].items()}
                fp["mouth"] = (fp["mouth"][0], z_mid - 0.14 * L)
                fp["brow"] = (fp["brow"][0], z_mid + 0.22 * L)
                eye_verts = []
                for xz in fp["eyes"].values():
                    eye_verts += near(xz, 16, 0.55 * L)
    mouth_verts = near(fp["mouth"], 16, 0.50 * L)
    brow_verts = near(fp["brow"], 24, 0.60 * L)
    eye_verts = sorted(set(eye_verts))
    mouth_verts = sorted(set(mouth_verts))
    brow_verts = sorted(set(brow_verts))
    if len(eye_verts) < 4 or len(mouth_verts) < 4:
        report["faceMorphs"] = {"ok": False,
                                "why": f"too few vertices (eyes {len(eye_verts)}, mouth {len(mouth_verts)})"}
        return

    # the falloff ellipse must COVER the vertices that were selected, so it is
    # measured from them rather than from the nominal face fractions (a wide
    # search radius with a narrow ellipse selects vertices that never move).
    def extent(idxs, fallback):
        if not idxs:
            return fallback
        pts = [_rest(ob, i) for i in idxs]
        xs = [p.x for p in pts]
        zs = [p.z for p in pts]
        return (max(0.01, 0.5 * (max(xs) - min(xs)) * 1.2),
                max(0.01, 0.5 * (max(zs) - min(zs)) * 1.2))

    rx, rz = extent(eye_verts, fp["eye_r"])
    mrx, mrz = extent(mouth_verts, fp["mouth_r"])
    brx, brz = extent(brow_verts, fp["brow_r"])

    for k in list(ob.data.shape_keys.key_blocks) if ob.data.shape_keys else []:
        ob.shape_key_remove(k)
    ob.shape_key_add(name="Basis", from_mix=False)

    def add_key(name, fn):
        kb = ob.shape_key_add(name=name, from_mix=False)
        for i, co in fn():
            kb.data[i].co = co

    def centroid(idxs, fallback):
        if not idxs:
            return fallback
        pts = [_rest(ob, i) for i in idxs]
        return (sum(p.x for p in pts) / len(pts), sum(p.z for p in pts) / len(pts))

    # the morphs pivot on the CENTROID of the vertices that were actually
    # selected: the nominal face point can sit several centimetres away on a
    # rig with a degenerate head bone, and the falloff then rejects every one
    eye_c = centroid(eye_verts, (0.5 * (fp["eyes"]["eyeL"][0] + fp["eyes"]["eyeR"][0]),
                                 fp["eyes"]["eyeL"][1]))
    mouth_c = centroid(mouth_verts, fp["mouth"])
    brow_c = centroid(brow_verts, fp["brow"])
    eye_pos = [(i, _rest(ob, i)) for i in eye_verts]
    mouth_pos = [(i, _rest(ob, i)) for i in mouth_verts]
    brow_pos = [(i, _rest(ob, i)) for i in brow_verts]

    def blink():
        for i, co in eye_pos:
            t = _falloff(co, eye_c, rx, rz)
            if t <= 0.0:
                continue
            yield i, Vector((co.x, co.y, co.z + (eye_c[1] - co.z) * 0.92 * t))

    def mouth_open(amount, widen, round_x):
        for i, co in mouth_pos:
            t = _falloff(co, mouth_c, mrx, mrz)
            if t <= 0.0:
                continue
            s = 1.0 if co.z >= mouth_c[1] else -1.0
            z = co.z + s * amount * 0.45 * (2.0 * mrz) * t
            x = co.x + (mouth_c[0] - co.x) * round_x * t
            x = mouth_c[0] + (x - mouth_c[0]) * (1.0 + widen * t)
            yield i, Vector((x, co.y, z))

    def happy():
        for i, co in mouth_pos:
            t = _falloff(co, mouth_c, mrx, mrz)
            if t <= 0.0:
                continue
            side = (co.x - mouth_c[0]) / max(1e-4, mrx)
            lift = 0.45 * (2.0 * mrz) * t * min(1.0, abs(side))
            yield i, Vector((co.x, co.y, co.z + lift))

    def angry():
        for i, co in brow_pos:
            t = _falloff(co, brow_c, brx, brz)
            if t <= 0.0:
                continue
            yield i, Vector((co.x, co.y, co.z - 0.4 * (2.0 * brz) * t))

    add_key("blink", blink)
    add_key("aa", lambda: mouth_open(1.0, 0.0, 0.0))
    add_key("ih", lambda: mouth_open(0.45, 0.12, 0.0))
    add_key("ee", lambda: mouth_open(0.35, 0.22, 0.0))
    add_key("ou", lambda: mouth_open(0.30, 0.0, 0.55))
    add_key("oh", lambda: mouth_open(0.70, 0.0, 0.25))
    add_key("happy", happy)
    add_key("angry", angry)

    report["faceMorphs"] = {
        "ok": True,
        "morphs": list(MORPH_NAMES),
        "eyeVerts": len(eye_verts),
        "mouthVerts": len(mouth_verts),
        "browVerts": len(brow_verts),
        "headLen": round(L, 3),
        "eyeZ": round(eye_c[1], 3),
        "mouthZ": round(mouth_c[1], 3),
        "eyeDX": round(EYE_DX * L, 3),
        "eyeW": round(2.0 * rx, 3),
        "eyeH": round(2.0 * rz, 3),
        "mouthW": round(2.0 * mrx, 3),
        "mouthH": round(2.0 * mrz, 3),
    }
