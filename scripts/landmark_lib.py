#!/usr/bin/env python3
"""Landmark detection for imported (single-mesh, baked-clothing) characters.

The Phase 5 prototype placed joints at fixed fractions of height, which shears
every character that is not a 1.8 m standing T-pose humanoid. This module
measures the actual body instead:

  1. voxel-remesh the mesh into a watertight proxy (the source meshes are
     "shell soup": hundreds to thousands of disconnected islands),
  2. rasterise the proxy into an occupancy volume,
  3. compute a thickness field (distance to the surface),
  4. analyse horizontal slices to find the torso core, the crotch split, the
     neck narrowing and the head,
  5. isolate the arm volumes (occupancy outside the torso core) and trace each
     arm's medial centreline from the shoulder to the hand,
  6. simplify those centrelines (Douglas-Peucker) into joint chains.

Everything returned is in metres, Y-up, feet on y=0, body centred on x=0/z=0,
scaled to the requested height. Joint names match the Phase 1 Mixamo rig so
the existing retargeter and clip library apply unchanged.
"""
import heapq
import math
import os

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy import ndimage

RES = 0.015          # occupancy voxel size (metres, pre-normalisation)
PROXY_VOXEL = 0.010  # voxel remesh size for the watertight proxy


# ── geometry helpers ────────────────────────────────────────────────────────
def apply_transforms(ob):
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def world_verts(ob):
    """Vertex positions in the runtime's Y-up space (x, y_up, z_depth).

    Blender's glTF importer converts glTF Y-up to Blender Z-up, so every
    measurement here maps (x, y, z)_blender -> (x, z, -y)_yup. All landmark
    code downstream assumes axis 1 is height.
    """
    m = ob.matrix_world
    out = np.empty((len(ob.data.vertices), 3), dtype=np.float64)
    for i, v in enumerate(ob.data.vertices):
        p = m @ v.co
        out[i] = (p.x, p.z, -p.y)
    return out


def yup_to_blender(p):
    return Vector((p[0], -p[2], p[1]))


def blender_to_yup(p):
    return Vector((p[0], p[2], -p[1]))


def make_proxy(ob, voxel=PROXY_VOXEL):
    """Watertight voxel-remesh proxy of a shell-soup mesh."""
    # Dense meshes explode the voxel grid (measured: a 35.6k-vert sculpture
    # → 208k free verts, and the bone-heat weight phase hanged >1h). The
    # proxy is only a stand-in for the armature: coarse voxels are plenty.
    # Coarsen the voxel until the evaluated proxy stays bounded.
    max_proxy_verts = 80000
    proxy = None
    tries = 0
    while tries < 4:
        tries += 1
        if proxy is not None:
            bpy.data.objects.remove(proxy, do_unlink=True)
        proxy = ob.copy()
        proxy.data = ob.data.copy()
        bpy.context.collection.objects.link(proxy)
        mod = proxy.modifiers.new("voxel", "REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = voxel
        mod.use_smooth_shade = True
        bpy.context.view_layer.objects.active = proxy
        # VRM inputs ship shape keys (expressions); modifier_apply refuses
        # shape-keyed meshes ("Modifier cannot be applied to a mesh with shape
        # keys") and bpy.ops.object.* polls are unreliable in background mode.
        # Evaluate the modifier through the depsgraph instead: the evaluated
        # mesh has the remesh applied and the shape keys baked (rest pose).
        deps = bpy.context.evaluated_depsgraph_get()
        ev = proxy.evaluated_get(deps)
        evaluated = bpy.data.meshes.new_from_object(ev)
        if len(evaluated.vertices) <= max_proxy_verts or voxel >= 0.09:
            proxy.modifiers.clear()
            proxy.data = evaluated
            apply_transforms(proxy)
            return proxy
        voxel *= 1.6
    assert proxy is not None
    return proxy


def occupancy_from_vertices(proxy, res=RES, close_radius=2):
    """Rasterise a watertight proxy into a filled occupancy volume.

    The proxy is closed, so a dense vertex raster + morphological closing +
    hole filling reproduces the solid without per-column ray casting.
    """
    pts = world_verts(proxy)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    pad = res * 2
    lo = lo - pad
    hi = hi + pad
    dims = np.ceil((hi - lo) / res).astype(int)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    idx = np.floor((pts - lo) / res).astype(int)
    idx = np.clip(idx, 0, [nx - 1, ny - 1, nz - 1])
    surf = np.zeros((nx, ny, nz), dtype=bool)
    surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    # close small raster gaps, then fill the interior
    ball = np.zeros((close_radius * 2 + 1,) * 3, dtype=bool)
    g = np.arange(-close_radius, close_radius + 1)
    for dx in g:
        for dy in g:
            for dz in g:
                if dx * dx + dy * dy + dz * dz <= close_radius * close_radius:
                    ball[dx + close_radius, dy + close_radius, dz + close_radius] = True
    surf = ndimage.binary_closing(surf, structure=ball, border_value=0)
    occ = ndimage.binary_fill_holes(surf)
    return occ, lo, res


# ── slice analysis ─────────────────────────────────────────────────────────
def slice_blobs(occ, lo, res, axis_y):
    """Per-height 2-D blob stats in the x/z plane."""
    nx, ny, nz = occ.shape
    out = []
    for iy in range(ny):
        sl = occ[:, iy, :]
        if not sl.any():
            out.append([])
            continue
        lab, n = ndimage.label(sl, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        blobs = []
        for k in range(1, n + 1):
            m = lab == k
            cnt = int(m.sum())
            if cnt < 4:
                continue
            xs = np.where(m.any(axis=1))[0]
            zs = np.where(m.any(axis=0))[0]
            ys, xs_i = np.nonzero(m)
            cx = lo[0] + (xs_i.mean() + 0.5) * res
            cz = lo[2] + (ys.mean() + 0.5) * res
            blobs.append({
                "count": cnt,
                "x0": lo[0] + xs.min() * res, "x1": lo[0] + (xs.max() + 1) * res,
                "z0": lo[2] + zs.min() * res, "z1": lo[2] + (zs.max() + 1) * res,
                "cx": cx, "cz": cz,
            })
        blobs.sort(key=lambda b: -b["count"])
        out.append(blobs)
    return out


def core_blob(blobs):
    """The blob nearest x=0 (the torso/head column)."""
    if not blobs:
        return None
    return min(blobs, key=lambda b: 0.0 if b["x0"] <= 0 <= b["x1"] else min(abs(b["x0"]), abs(b["x1"])))


# ── graph / path helpers ───────────────────────────────────────────────────
NEIGHBOURS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
              (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
              (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
              (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1)]


def dijkstra(occ, thickness, seed, mask=None, res=RES):
    """Thickness-weighted shortest paths inside the occupied volume.

    Cost per step is 1/(thickness^2), so paths run down the middle of a limb
    (the medial axis) instead of hugging the surface. Returns distance array
    and a predecessor array (flat voxel indices).
    """
    nx, ny, nz = occ.shape
    flat_occ = occ.reshape(-1)
    if mask is not None:
        flat_occ = flat_occ & mask.reshape(-1)
    thick = np.maximum(thickness, 0.5).reshape(-1)
    n = flat_occ.size
    dist = np.full(n, np.inf, dtype=np.float64)
    pred = np.full(n, -1, dtype=np.int64)
    sx, sy, sz = seed
    start = (sx * ny + sy) * nz + sz
    dist[start] = 0.0
    heap = [(0.0, start)]
    strides = (ny * nz, nz, 1)
    while heap:
        d, cur = heapq.heappop(heap)
        if d > dist[cur] + 1e-12:
            continue
        iz = cur % nz
        iy = (cur // nz) % ny
        ix = cur // (nz * ny)
        base = 1.0 / (thick[cur] * thick[cur])
        for dx, dy, dz in NEIGHBOURS:
            jx, jy, jz = ix + dx, iy + dy, iz + dz
            if not (0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz):
                continue
            j = (jx * ny + jy) * nz + jz
            if not flat_occ[j]:
                continue
            step = math.sqrt(dx * dx + dy * dy + dz * dz)
            nd = d + step * 0.5 * (base + 1.0 / (thick[j] * thick[j]))
            if nd < dist[j]:
                dist[j] = nd
                pred[j] = cur
                heapq.heappush(heap, (nd, j))
    return dist.reshape(occ.shape), pred


def flat_index(shape, idx):
    nx, ny, nz = shape
    return (int(idx[0]) * ny + int(idx[1])) * nz + int(idx[2])


def decode_index(shape, flat):
    nx, ny, nz = shape
    iz = flat % nz
    iy = (flat // nz) % ny
    ix = flat // (nz * ny)
    return (ix, iy, iz)


def trace_path(pred_flat, end_flat, shape):
    path = [decode_index(shape, end_flat)]
    cur = end_flat
    guard = 0
    while True:
        p = int(pred_flat[cur])
        if p < 0:
            break
        path.append(decode_index(shape, p))
        cur = p
        guard += 1
        if guard > 20000:
            break
    path.reverse()
    return path


def rdp(points, eps):
    """Ramer-Douglas-Peucker polyline simplification."""
    if len(points) < 3:
        return list(range(len(points)))
    a, b = np.array(points[0]), np.array(points[-1])
    ab = b - a
    denom = np.dot(ab, ab)
    keep = set([0, len(points) - 1])
    stack = [(0, len(points) - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 < 2:
            continue
        a, b = np.array(points[i0]), np.array(points[i1])
        ab = b - a
        denom = np.dot(ab, ab) or 1e-12
        best_d, best_i = -1.0, -1
        for k in range(i0 + 1, i1):
            p = np.array(points[k])
            t = np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0)
            d = np.linalg.norm(p - (a + t * ab))
            if d > best_d:
                best_d, best_i = d, k
        if best_d > eps:
            keep.add(best_i)
            stack.append((i0, best_i))
            stack.append((best_i, i1))
    return sorted(keep)


def path_points(path, lo, res):
    return [np.array([lo[0] + (p[0] + 0.5) * res,
                      lo[1] + (p[1] + 0.5) * res,
                      lo[2] + (p[2] + 0.5) * res]) for p in path]


# ── main detection ─────────────────────────────────────────────────────────
def detect(ob, target_height=1.8, debug=False):
    """Detect joints for one mesh object. Returns (landmarks, diagnostics)."""
    apply_transforms(ob)
    proxy = make_proxy(ob)
    occ, lo, res = occupancy_from_vertices(proxy)
    thickness = ndimage.distance_transform_edt(occ, sampling=res)

    nx, ny, nz = occ.shape
    ys = lo[1] + (np.arange(ny) + 0.5) * res
    y_occ = np.where(occ.any(axis=(0, 2)))[0]
    y0i, y1i = y_occ.min(), y_occ.max()
    y0 = lo[1] + y0i * res
    y1 = lo[1] + (y1i + 1) * res
    H = y1 - y0

    blobs_per_slice = slice_blobs(occ, lo, res, ny)

    # per-slice core blob and its width
    core = []
    for iy in range(ny):
        b = core_blob(blobs_per_slice[iy])
        core.append(b)

    def width_at(iy):
        b = core[iy]
        return (b["x1"] - b["x0"]) if b else 0.0

    # crotch: highest slice where the central column is no longer a single
    # blob covering x=0 but two symmetric blobs exist instead.
    crotch_i = None
    for iy in range(int(ny * 0.30), int(ny * 0.65)):
        bs = blobs_per_slice[iy]
        near = [b for b in bs if abs(b["cx"]) < 0.35 * max(H, 1e-6) and b["count"] > 6]
        has_centre = any(b["x0"] <= 0.01 <= b["x1"] for b in bs)
        left = [b for b in near if b["cx"] > 0.01]
        right = [b for b in near if b["cx"] < -0.01]
        if not has_centre and left and right:
            crotch_i = iy
    if crotch_i is None:
        crotch_i = int(ny * 0.48)

    # neck: narrowest single central blob above the shoulders
    neck_i = None
    best = 1e9
    for iy in range(int(ny * 0.66), int(ny * 0.92)):
        bs = blobs_per_slice[iy]
        if len(bs) != 1:
            continue
        w = width_at(iy)
        if 0 < w < best:
            best, neck_i = w, iy
    if neck_i is None:
        neck_i = int(ny * 0.78)

    # shoulders: first slice above the crotch where the core width grows past
    # 1.25x the neck width and the arm blobs appear.
    neck_w = width_at(neck_i) or 0.1 * H
    shoulder_i = None
    for iy in range(crotch_i + 2, neck_i):
        if width_at(iy) > 1.9 * neck_w:
            shoulder_i = iy
            break
    if shoulder_i is None:
        shoulder_i = int((crotch_i + neck_i) / 2)

    # head centre: the widest slice above the neck (the skull, or a helmet)
    widest_i, widest_w = neck_i, 0.0
    for iy in range(neck_i, y1i + 1):
        w = width_at(iy)
        if w > widest_w:
            widest_w, widest_i = w, iy

    xs = lo[0] + (np.arange(nx) + 0.5) * res

    # ── body centre line and symmetry axis ────────────────────────────────
    # The meshes are not centred on x=0 and are not always symmetric about
    # their bounding box, so derive the axis from the solid volume: legs for
    # x (they are the most reliably mirrored feature), torso for z.
    leg_vox = np.zeros_like(occ)
    leg_vox[:, :crotch_i, :] = True
    ix_l, _, _ = np.nonzero(occ & leg_vox)
    torso_vox = np.zeros_like(occ)
    torso_vox[:, crotch_i:neck_i, :] = True
    ix_t, _, iz_t = np.nonzero(occ & torso_vox)
    cx = float(np.mean(lo[0] + (ix_l + 0.5) * res)) if len(ix_l) else \
        float(np.mean(lo[0] + (ix_t + 0.5) * res))
    cz = float(np.mean(lo[2] + (iz_t + 0.5) * res)) if len(iz_t) else 0.0
    x_rel = xs - cx

    # torso half-width relative to the symmetry axis, capped by the torso
    # depth: bulky characters merge arms into the torso blob, so the raw
    # blob width overstates the torso.
    core_half = np.zeros(ny)
    torso_half = np.zeros(ny)
    for iy in range(ny):
        b = core[iy]
        if not b:
            continue
        core_half[iy] = max(abs(b["x1"] - cx), abs(b["x0"] - cx))
        depth = b["z1"] - b["z0"]
        torso_half[iy] = min(core_half[iy], max(0.62 * depth, 0.06 * H))

    def center_at(iy):
        """Per-slice centroid of the torso core (follows hunched spines)."""
        iy = int(np.clip(iy, 0, ny - 1))
        th = torso_half[iy]
        sel = occ[:, iy, :] & (np.abs(x_rel) < th)[:, None]
        if not sel.any():
            return cx, cz
        xi, zi = np.nonzero(sel)
        return (float(np.mean(xs[xi])),
                float(np.mean(lo[2] + (zi + 0.5) * res)))

    # head axis: the neck centreline, and the top of the head at that column
    # (not the global top: crests, horns and raised weapons can be higher)
    n_x, n_z = center_at(neck_i)
    head_cx, head_cz = n_x, n_z
    ixh = int(np.clip(round((head_cx - lo[0]) / res - 0.5), 0, nx - 1))
    izh = int(np.clip(round((head_cz - lo[2]) / res - 0.5), 0, nz - 1))
    col = occ[max(0, ixh - 2):ixh + 3, neck_i:, max(0, izh - 2):izh + 3].any(axis=(0, 2))
    ys_idx = np.where(col)[0]
    head_top_y = lo[1] + (neck_i + ys_idx.max() + 0.5) * res if len(ys_idx) else y1

    def core_half_at(world_y):
        iy = int(np.clip(round((world_y - lo[1]) / res - 0.5), 0, ny - 1))
        return core_half[iy]

    def snap(p_world):
        ix = int(np.clip(round((p_world[0] - lo[0]) / res - 0.5), 0, nx - 1))
        iy = int(np.clip(round((p_world[1] - lo[1]) / res - 0.5), 0, ny - 1))
        iz = int(np.clip(round((p_world[2] - lo[2]) / res - 0.5), 0, nz - 1))
        if occ[ix, iy, iz]:
            return (ix, iy, iz)
        best, best_d = (ix, iy, iz), 1e18
        for r in range(1, 9):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        jx, jy, jz = ix + dx, iy + dy, iz + dz
                        if 0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz and occ[jx, jy, jz]:
                            d2 = dx * dx + dy * dy + dz * dz
                            if d2 < best_d:
                                best_d, best = d2, (jx, jy, jz)
            if best_d < 1e17:
                return best
        return best

    # ── legs: half-plane centroids below the crotch ────────────────────────
    # Tracked blob centroids, top-down: at each slice pick the blob nearest
    # the previous slice's centroid, so a limb follows one connected piece
    # (armour plates, tails and pads would otherwise drag the centroid off
    # the limb).
    def side_blobs(iy, sign, x_threshold=None):
        sl = occ[:, iy, :]
        lim = 0.005 if x_threshold is None else x_threshold
        sel2d = sl & (sign * x_rel[:, None] > lim)
        lab, n = ndimage.label(sel2d, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        out = []
        for k in range(1, n + 1):
            m = lab == k
            cnt = int(m.sum())
            if cnt < 6:
                continue
            xi, zi = np.nonzero(m)
            out.append({
                "cx": float(np.mean(xs[xi])),
                "cz": float(np.mean(lo[2] + (zi + 0.5) * res)),
                "w": float(xs[xi].max() - xs[xi].min() + res),
                "d": float((zi.max() - zi.min() + 1) * res),
                "count": cnt,
            })
        return out

    leg_slices = {"l": [], "r": []}
    for side, sign in (("l", 1), ("r", -1)):
        prev = None
        for iy in range(crotch_i - 1, y0i - 1, -1):
            blobs = side_blobs(iy, sign)
            if not blobs:
                continue
            if prev is None:
                # leg root: the blob closest to the symmetry axis, not the
                # biggest (a shield or cape hangs beside the leg and wins on
                # area)
                b = min(blobs, key=lambda b: abs(b["cx"] - cx))
            else:
                b = min(blobs, key=lambda b: (b["cx"] - prev[0]) ** 2 + (b["cz"] - prev[1]) ** 2)
                if math.hypot(b["cx"] - prev[0], b["cz"] - prev[1]) > 0.10 * H:
                    b = {"cx": prev[0], "cz": prev[1], "w": prev[2], "d": prev[3], "count": 0}
            prev = (b["cx"], b["cz"], b["w"], b["d"])
            leg_slices[side].append({"y": lo[1] + (iy + 0.5) * res, **b})

    crotch_y = lo[1] + crotch_i * res
    L = max(crotch_y - y0, 1e-6)
    legs = {}
    for side, sign in (("l", 1), ("r", -1)):
        ss = sorted(leg_slices[side], key=lambda s: s["y"])
        if len(ss) < 4:
            continue
        top = ss[-1]
        hip = np.array([top["cx"], crotch_y + 0.04 * L, top["cz"]])
        # ankle: narrowest slice just above the ground (the boot flare sits
        # below it); clamped away from the sole, which is always the widest
        band_a = [s for s in ss if y0 + 0.05 * L <= s["y"] <= y0 + 0.25 * L]
        ankle_s = min(band_a, key=lambda s: s["w"] + s["d"]) if band_a else ss[0]
        # knee: narrowest slice around the middle of hip→ankle, not anywhere
        # in the leg (thin upper thighs would otherwise win)
        mid_y = (hip[1] + ankle_s["y"]) / 2.0
        band_k = [s for s in ss if mid_y - 0.12 * L <= s["y"] <= mid_y + 0.12 * L]
        knee_s = min(band_k, key=lambda s: s["w"] + s["d"]) if band_k else None
        if knee_s is None:
            knee_s = {"cx": (hip[0] + ankle_s["cx"]) / 2, "y": mid_y,
                      "cz": (hip[2] + ankle_s["cz"]) / 2}
        # foot: lowest slices give the toe direction (feet point forward)
        band_f = [s for s in ss if s["y"] <= ankle_s["y"] + 0.03 * L]
        fz = float(np.mean([s["cz"] for s in band_f])) if band_f else ankle_s["cz"]
        fwd = 1.0 if fz >= ankle_s["cz"] else -1.0
        foot_len = max([s["d"] for s in band_f], default=0.08 * H)
        toe = np.array([ankle_s["cx"],
                        y0 + 0.01 * L,
                        ankle_s["cz"] + fwd * 0.5 * foot_len])
        legs[side] = {
            "hip": hip,
            "knee": np.array([knee_s["cx"], knee_s["y"], knee_s["cz"]]),
            "ankle": np.array([ankle_s["cx"], ankle_s["y"], ankle_s["cz"]]),
            "toe": toe,
            "slices": ss,
        }

    # ── biped leg symmetry gate ────────────────────────────────────────────
    # The slice tracker follows the blob nearest the previous centroid, so a
    # volume hanging beside a leg can capture the lower trace: fox-mascot's
    # fat forked tail hangs where the right leg is, and the tracker slid down
    # the tail's lower prong — planting the right ankle 0.47 BEHIND the body
    # (left ankle: 0.01 in front). Every downstream step then faithfully
    # amplified the error: RightFoot/RightToe bones inside the tail, bone-heat
    # binding the tail prong to RightLeg, and a 42.6 deg "correction" bending
    # the whole right-leg chain backward. A biped's ankles sit under its
    # hips, so when the two ankles' depth (front-back) disagrees by more
    # than 12% of H, rebuild the offending side as the mirror of the good
    # one — whichever side tracked further off its hip's depth is the bad
    # one. (Containment can't catch this: the tail prong IS mesh, so the
    # mis-traced chain is fully "inside" the surface.)
    if len(legs) == 2:
        depth_l = legs["l"]["ankle"][2] - legs["l"]["hip"][2]
        depth_r = legs["r"]["ankle"][2] - legs["r"]["hip"][2]
        if abs(legs["l"]["ankle"][2] - legs["r"]["ankle"][2]) > 0.12 * H:
            bad = "l" if abs(depth_l) > abs(depth_r) else "r"
            good = "r" if bad == "l" else "l"
            src = legs[good]
            mir = {}
            for k in ("hip", "knee", "ankle", "toe"):
                p = src[k].copy()
                p[0] = 2 * cx - p[0]
                mir[k] = p
            mir["slices"] = [dict(s, cx=2 * cx - s["cx"]) for s in src["slices"]]
            legs[bad] = mir
            print(f"[landmarks] leg symmetry gate: {bad} ankle depth "
                  f"{depth_l if bad == 'l' else depth_r:+.3f} vs "
                  f"{depth_r if bad == 'l' else depth_l:+.3f} off its hip "
                  f"(delta {abs(depth_l - depth_r):.3f} > {0.12 * H:.3f}); "
                  f"mirrored from {good}")

    # ── arms: per-slice centroids outside an estimated torso ellipse ───────
    # These characters are bulky (suits, pauldrons), so arms merge with the
    # torso in the occupancy and a geodesic path follows the combined slab.
    # Instead, estimate the torso half-width from its depth (a torso is
    # roughly 1.2x deeper than half-wide) and treat everything beyond it as
    # arm volume. Per-slice centroids of that volume give a vertical arm
    # centreline, which is what these hanging/bent-arm poses need.
    arm_slices = {"l": [], "r": []}
    for side, sign in (("l", 1), ("r", -1)):
        prev = None
        for iy in range(neck_i, crotch_i + 1, -1):
            blobs = side_blobs(iy, sign, x_threshold=torso_half[iy] + 0.008)
            if not blobs:
                continue
            if prev is None:
                b = min(blobs, key=lambda b: abs(b["cx"] - sign * (torso_half[iy] + 0.03)))
            else:
                b = min(blobs, key=lambda b: (b["cx"] - prev[0]) ** 2 + (b["cz"] - prev[1]) ** 2)
                if math.hypot(b["cx"] - prev[0], b["cz"] - prev[1]) > 0.10 * H:
                    b = {"cx": prev[0], "cz": prev[1], "w": prev[2], "d": prev[3], "count": 0}
            prev = (b["cx"], b["cz"], b["w"], b["d"])
            arm_slices[side].append({"y": lo[1] + (iy + 0.5) * res, **b})

    # shoulder height: where the arm volume first appears
    arm_tops = [s["y"] for s in arm_slices["l"] + arm_slices["r"]]
    if arm_tops:
        shoulder_i = int(np.clip(round((max(arm_tops) - lo[1]) / res - 0.5), 0, ny - 1))

    arms = {}
    for side in ("l", "r"):
        ss = sorted(arm_slices[side], key=lambda s: s["y"])
        if len(ss) < 3:
            continue
        top, bot = ss[-1], ss[0]
        # Shoulder joint: a little below the top of the arm volume, where the
        # arm itself is centred. The very top slice is often a pauldron rim
        # that sits outboard of the arm.
        span0 = max(top["y"] - bot["y"], 1e-6)
        sh_target = top["y"] - min(0.10 * span0, 0.05 * H)
        sh_s = min(ss, key=lambda s: abs(s["y"] - sh_target))
        shoulder = np.array([sh_s["cx"], sh_s["y"], sh_s["cz"]])
        wrist = np.array([bot["cx"], bot["y"], bot["cz"]])
        # elbow: narrowest slice around the middle of the arm (35-65%), which
        # avoids latching onto the pauldron at the top or a bracer at the wrist
        span = max(shoulder[1] - wrist[1], 1e-6)
        band = [s for s in ss
                if wrist[1] + 0.35 * span <= s["y"] <= shoulder[1] - 0.35 * span]
        elbow = None
        if band:
            es = min(band, key=lambda s: s["w"] + s["d"])
            elbow = np.array([es["cx"], es["y"], es["cz"]])
        if elbow is None:
            elbow = (shoulder + wrist) / 2.0
        arms[side] = {
            "shoulder": shoulder,
            "elbow": elbow,
            "wrist": wrist,
            "slices": ss,
        }

    # ── normalise into the runtime space ────────────────────────────────────
    # x/z centre: solid torso centroid; ground: y0.
    scale = target_height / max(H, 1e-9)

    def norm(p):
        return np.array([(p[0] - cx) * scale, (p[1] - y0) * scale, (p[2] - cz) * scale])

    lm = {"height": target_height, "scale": float(scale), "source_height": float(H),
          "normalisation": {"scale": float(scale), "origin": [float(cx), float(y0), float(cz)]},
          "crotch": float((y0 + crotch_i * res - y0) * scale),
          "neck": float((y0 + neck_i * res - y0) * scale),
          "shoulder": float((y0 + shoulder_i * res - y0) * scale)}

    for side in ("l", "r"):
        g = legs.get(side)
        if not g:
            continue
        lm[f"upleg_{side}"] = norm(g["hip"]).tolist()
        lm[f"leg_{side}"] = norm(g["knee"]).tolist()
        lm[f"foot_{side}"] = norm(g["ankle"]).tolist()
        lm[f"toe_{side}"] = norm(g["toe"]).tolist()
    for side in ("l", "r"):
        a = arms.get(side)
        if not a:
            continue
        lm[f"arm_{side}"] = norm(a["shoulder"]).tolist()
        lm[f"forearm_{side}"] = norm(a["elbow"]).tolist()
        lm[f"hand_{side}"] = norm(a["wrist"]).tolist()
        lm[f"handtip_{side}"] = (norm(a["wrist"]) + np.array([0, -0.055, 0.02])).tolist()

    # Record left/right asymmetry. These characters are not reliably
    # symmetric (a shield, a cape or an asymmetric pose shifts a limb), so
    # joints stay where they were measured instead of being mirrored.
    asym = {}
    for base in ("upleg", "leg", "foot", "toe", "arm", "forearm", "hand", "handtip"):
        kl, kr = f"{base}_l", f"{base}_r"
        if kl not in lm or kr not in lm:
            continue
        pl, pr = np.array(lm[kl]), np.array(lm[kr])
        asym[base] = round(float(abs(abs(pl[0]) - abs(pr[0]))), 4)

    # ── spine / neck / head: follow the body's actual centreline ────────────
    # A straight vertical spine leaves the mesh on hunched characters (orc,
    # barbarian), so each joint sits on the per-slice torso centroid.
    hip_i = min(ny - 1, crotch_i + 3)
    sh_i = shoulder_i
    hip_x_s, hip_z_s = center_at(hip_i)
    hip_y = norm(np.array([hip_x_s, lo[1] + (hip_i + 0.5) * res, hip_z_s]))[1]
    arm_ys = [lm[f"arm_{s}"][1] for s in ("l", "r") if f"arm_{s}" in lm]
    sh_y = float(np.mean(arm_ys)) if arm_ys else norm(np.array([cx, lo[1] + sh_i * res, cz]))[1]

    def spine_point(iy, y_norm):
        x_s, z_s = center_at(iy)
        n = norm(np.array([x_s, lo[1] + (iy + 0.5) * res, z_s]))
        return [n[0], y_norm, n[2]]

    lm["hips"] = spine_point(hip_i, hip_y)
    lm["spine"] = spine_point(int(hip_i + (sh_i - hip_i) * 0.28), hip_y + (sh_y - hip_y) * 0.28)
    lm["spine1"] = spine_point(int(hip_i + (sh_i - hip_i) * 0.60), hip_y + (sh_y - hip_y) * 0.60)
    lm["spine2"] = spine_point(sh_i, sh_y)
    neck_y = float(lm["neck"])
    neck_n = norm(np.array([n_x, lo[1] + (neck_i + 0.5) * res, n_z]))
    lm["neck"] = [neck_n[0], neck_y, neck_n[2]]
    head_xy = norm(np.array([head_cx, y0, head_cz]))
    lm["head"] = [head_xy[0], neck_y + (target_height - neck_y) * 0.28, head_xy[2]]
    lm["headTop"] = [head_xy[0], norm(np.array([head_cx, head_top_y, head_cz]))[1], head_xy[2]]

    # widths for station fitting
    def width_norm(iy):
        return width_at(iy) * scale
    lm["widths"] = {
        "neck": float(width_at(neck_i) * scale),
        "shoulder": float(2.0 * torso_half[shoulder_i] * scale),
        "chest": float(2.0 * torso_half[int((shoulder_i + crotch_i) / 2)] * scale),
        "waist": float(2.0 * torso_half[int(crotch_i + (neck_i - crotch_i) * 0.25)] * scale),
        "hips": float(2.0 * torso_half[min(ny - 1, crotch_i + 3)] * scale),
        "head": float(widest_w * scale),
    }

    # ── gate: every bone segment must lie inside the body volume ────────────
    # A joint that sits outside the mesh is a joint that will tear the skin,
    # so this is measured, not assumed.
    BONE_PAIRS = [
        ("hips", "spine"), ("spine", "spine1"), ("spine1", "spine2"),
        ("spine2", "neck"), ("neck", "head"), ("head", "headTop"),
        ("spine2", "arm_l"), ("arm_l", "forearm_l"), ("forearm_l", "hand_l"),
        ("spine2", "arm_r"), ("arm_r", "forearm_r"), ("forearm_r", "hand_r"),
        ("hips", "upleg_l"), ("upleg_l", "leg_l"), ("leg_l", "foot_l"), ("foot_l", "toe_l"),
        ("hips", "upleg_r"), ("upleg_r", "leg_r"), ("leg_r", "foot_r"), ("foot_r", "toe_r"),
    ]
    containment = {}
    dist_out = ndimage.distance_transform_edt(~occ, sampling=res)
    tol = 0.030  # joints sit on the surface at limb roots; 3 cm tolerance
    for a, b in BONE_PAIRS:
        if a not in lm or b not in lm:
            continue
        pa = np.array(lm[a], dtype=float)
        pb = np.array(lm[b], dtype=float)
        if pa.shape != (3,) or pb.shape != (3,):
            continue
        ok, clear = 0, []
        n = 12
        for t in np.linspace(0.0, 1.0, n):
            q = pa + (pb - pa) * t
            src = np.array([q[0] / scale + cx, q[1] / scale + y0, q[2] / scale + cz])
            ix = int(np.clip(round((src[0] - lo[0]) / res - 0.5), 0, nx - 1))
            iy = int(np.clip(round((src[1] - lo[1]) / res - 0.5), 0, ny - 1))
            iz = int(np.clip(round((src[2] - lo[2]) / res - 0.5), 0, nz - 1))
            if occ[ix, iy, iz] or dist_out[ix, iy, iz] <= tol:
                ok += 1
                if occ[ix, iy, iz]:
                    clear.append(float(thickness[ix, iy, iz]))
        containment[f"{a}-{b}"] = {
            "inside": round(ok / n, 3),
            "clearance": round(float(np.min(clear)), 4) if clear else 0.0,
        }

    diag = {
        "grid": [int(nx), int(ny), int(nz)],
        "occupied_voxels": int(occ.sum()),
        "proxy_verts": len(proxy.data.vertices),
        "crotch_i": int(crotch_i), "neck_i": int(neck_i), "shoulder_i": int(shoulder_i),
        "asymmetry": {k: round(v, 4) for k, v in asym.items()},
        "arms": {s: {"slices": len(a["slices"])} for s, a in arms.items()},
        "leg_slices": {s: len(v) for s, v in leg_slices.items()},
        "arm_slice_samples": {s: [[round(x, 3) for x in (q["y"], q["cx"], q["cz"], q["w"])]
                                  for q in arm_slices[s][::4]] for s in ("l", "r")},
        "leg_slice_samples": {s: [[round(x, 3) for x in (q["y"], q["cx"], q["cz"], q["w"])]
                                  for q in leg_slices[s][::4]] for s in ("l", "r")},
        "containment": containment,
        "containment_fail": [k for k, v in containment.items() if v["inside"] < 0.9],
    }
    bpy.data.objects.remove(proxy, do_unlink=True)
    return lm, diag
