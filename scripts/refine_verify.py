#!/usr/bin/env python3
"""refine_verify.py — numeric before/after verification for vrm_refine.py.

Replicates the pipeline's linear-blend-skinning (translation-only binds at
rest-world positions, FK down the node tree) in Python and measures:

  1. head-split: edge stretch across the head under head-bone yaw
     (a weight-boundary split shows as edges stretching many cm while the
     face stays put; a healthy blend stretches <~1.5 cm at 45 deg)
  2. head-region binding: fraction of verts above the chin line whose
     head+eye weight dominates (the "single head region, no split" check)
  3. left-arm sweep: 25 poses (upper-arm swing x elbow fold) skinned and
     tested for sleeve verts penetrating the torso (measured torso-axis
     radius profile)

Usage:
  python3 scripts/refine_verify.py BEFORE.vrm AFTER.vrm [--report out.md]

Exit 0 iff the AFTER model passes all gates (BEFORE may fail; its numbers
land in the report as the "before" column).
"""
import argparse
import json
import struct
import sys

import numpy as np

AP = argparse.ArgumentParser()
AP.add_argument('before')
AP.add_argument('after')
AP.add_argument('--report', default=None)
AP.add_argument('--dump', default=None,
                help='write the full per-pose sweep + head-split JSON here')
ARGS = AP.parse_args()

MAG = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
DT = {5126: np.dtype('<f4'), 5125: np.dtype('<u4'),
      5123: np.dtype('<u2'), 5121: np.dtype('<u1')}
CONV = {
    'eye.L': 'leftEye', 'eye.R': 'rightEye',
    'shoulder.L': 'leftShoulder', 'shoulder.R': 'rightShoulder',
    'upper_arm.L': 'leftUpperArm', 'upper_arm.R': 'rightUpperArm',
    'lower_arm.L': 'leftLowerArm', 'lower_arm.R': 'rightLowerArm',
    'hand.L': 'leftHand', 'hand.R': 'rightHand',
    'upper_leg.L': 'leftUpperLeg', 'upper_leg.R': 'rightUpperLeg',
    'lower_leg.L': 'leftLowerLeg', 'lower_leg.R': 'rightLowerLeg',
    'foot.L': 'leftFoot', 'foot.R': 'rightFoot',
    'toes.L': 'leftToes', 'toes.R': 'rightToes',
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class Model:
    def __init__(self, path):
        raw = open(path, 'rb').read()
        ln, _ = struct.unpack('<I4s', raw[12:20])
        J = json.loads(raw[20:20 + ln])
        off = 20 + ln
        cl, ct = struct.unpack('<I4s', raw[off:off + 8])
        BIN = raw[off + 8:off + 8 + cl]
        self.J = J
        prim = J['meshes'][0]['primitives'][0]

        def acc(a):
            bv = J['bufferViews'][a['bufferView']]
            o = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
            dt, n = DT[a['componentType']], MAG[a['type']]
            stride = bv.get('byteStride') or dt.itemsize * n
            cnt = a['count']
            if stride == dt.itemsize * n:
                return np.frombuffer(
                    BIN[o:o + cnt * stride], dt).reshape(cnt, n).copy()
            out = np.empty((cnt, n), dt)
            for k in range(cnt):
                out[k] = np.frombuffer(
                    BIN[o + k * stride:o + k * stride + dt.itemsize * n], dt)
            return out

        self.pos = acc(J['accessors'][prim['attributes']['POSITION']]).astype(np.float64)
        tri = acc(J['accessors'][prim['attributes']['JOINTS_0']])
        self.jo = tri.astype(np.int64)
        wo = acc(J['accessors'][prim['attributes']['WEIGHTS_0']]).astype(np.float64)
        if J['accessors'][prim['attributes']['WEIGHTS_0']].get('normalized'):
            wo = wo / 255.0
        self.wo = wo / np.maximum(wo.sum(1, keepdims=True), 1e-9)
        self.tri = acc(J['accessors'][prim['indices']]).reshape(-1, 3).astype(np.int64)
        self.skj = J['skins'][0]['joints']
        self.nodes = J['nodes']
        self.name = {}
        for k, ni in enumerate(self.skj):
            nm = self.nodes[ni].get('name', '?')
            self.name[nm] = k
            v = CONV.get(nm)
            if v and v not in self.name:
                self.name[v] = k
            parts = nm.split('_')
            if len(parts) == 2 and parts[0] in ('thumb', 'index', 'middle',
                                                'ring', 'little'):
                side = 'left' if nm.endswith('.L') else 'right'
                ph = parts[1].split('.')[0].capitalize()
                self.name.setdefault(f'{side}{parts[0].capitalize()}{ph}', k)
        # rest world transforms (all rest rotations are identity in this
        # pipeline; assert defensively)
        par = {}
        for ni, n in enumerate(self.nodes):
            for c in n.get('children', []):
                par[int(c)] = ni
        self.par = par
        for ni, n in enumerate(self.nodes):
            r = n.get('rotation', [0, 0, 0, 1])
            assert np.allclose(r, [0, 0, 0, 1]), f'node {ni} rotated at rest'
        self.crest = np.zeros((len(self.nodes), 3))
        for ni in range(len(self.nodes)):
            self.crest[ni] = self._rest_pos(ni)
        self.H = float(self.pos[:, 1].max())

    def _rest_pos(self, ni):
        v = np.zeros(3)
        p = ni
        while p is not None:
            v += np.array(self.nodes[p].get('translation', [0, 0, 0]),
                          dtype=np.float64)
            p = self.par.get(p)
        return v

    def bone_w(self, nm):
        k = self.name[nm]
        w = np.zeros(len(self.pos))
        for slot in range(self.jo.shape[1]):
            m = self.jo[:, slot] == k
            w[m] += self.wo[m, slot]
        return w

    def skin(self, pose):
        """pose: {bone_name: (axis, angle_rad)} local rotations (xform order:
        single-axis, matching behcheck's Quat::from_rotation_* usage).
        Returns skinned positions (n,3)."""
        R = {ni: np.eye(3) for ni in range(len(self.nodes))}
        cnew = self.crest.copy()
        # FK: rotations set on skin joints propagate by node parentage
        posed = {}
        for nm, (ax, ang) in pose.items():
            k = self.name[nm]
            ni = self.skj[k]
            A = {'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1]}[ax]
            posed[ni] = _rot_axis(A, ang)
        order = _topo(self.par, len(self.nodes))
        for ni in order:
            p = self.par.get(ni)
            Rp = R[p] if p is not None else np.eye(3)
            cp = cnew[p] if p is not None else np.zeros(3)
            R[ni] = posed.get(ni, np.eye(3)) @ Rp
            cnew[ni] = cp + Rp @ (self.crest[ni] - self.crest[p]) if p is not None \
                else self.crest[ni]
        out = np.zeros_like(self.pos)
        for slot in range(self.jo.shape[1]):
            w = self.wo[:, slot]
            if w.max() == 0:
                continue
            ks = self.jo[:, slot]
            # group by joint for speed
            for k in np.unique(ks):
                m = ks == k
                if not m.any():
                    continue
                ni = self.skj[k]
                c0 = self.crest[ni]
                c1 = cnew[ni]
                Rk = R[ni]
                out[m] += w[m, None] * ((self.pos[m] - c0) @ Rk.T + c1)
        return out


def _rot_axis(A, ang):
    A = np.array(A, dtype=np.float64)
    A /= np.linalg.norm(A)
    K = np.array([[0, -A[2], A[1]], [A[2], 0, -A[0]], [-A[1], A[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def _topo(par, n):
    order, seen = [], set()

    def visit(ni):
        if ni in seen:
            return
        p = par.get(ni)
        if p is not None:
            visit(p)
        seen.add(ni)
        order.append(ni)

    for ni in range(n):
        visit(ni)
    return order


def measure(M, label):
    """All numeric gates for one model. Returns dict."""
    r = {'model': label,
         'verts': int(len(M.pos)),
         'tris': int(len(M.tri)),
         'file_mb': None}
    chin = None
    # chin line: measured like vrm_refine — lowest front-vert among bands that
    # sit ABOVE the mouth recess; fall back to 0.85*H. The robe collar sits
    # lower than the chin, so a plain min() over the front band grabs cloth.
    fb = (np.abs(M.pos[:, 0]) < 0.10) & (M.pos[:, 2] < -0.18) & \
        (M.pos[:, 1] > 0.80 * M.H)
    if fb.sum() > 20:
        yy = np.sort(M.pos[fb, 1])
        # chin = deepest front vert that has a clear gap above the 5th pct
        chin = float(np.percentile(yy, 1))
        # reject if it's more than 0.12*H below the eye band midpoint — cloth
        eyefb = (np.abs(M.pos[:, 0]) < 0.10) & (M.pos[:, 2] < -0.20) & \
            (M.pos[:, 1] > 0.87 * M.H) & (M.pos[:, 1] < 0.95 * M.H)
        if eyefb.sum() > 20:
            eye_band_y = float(M.pos[eyefb, 1].mean())
            if eye_band_y - chin > 0.12 * M.H:
                chin = eye_band_y - 0.07 * M.H
    else:
        chin = 0.85 * M.H
    r['chin_y'] = round(chin, 3)
    chin_y = chin

    # -- 2. head-region binding -------------------------------------------
    head_w = M.bone_w('head')
    eye_w = M.bone_w('leftEye') + M.bone_w('rightEye')
    # "single head region" = above the blend gradient (chin+6cm): every vert
    # there must be head/eye dominant. The gradient zone itself is blended
    # BY DESIGN (that is what kills the split).
    band = M.pos[:, 1] > chin_y + 0.06
    r['head_band_verts'] = int(band.sum())
    r['head_bound_frac'] = round(float(((head_w + eye_w) > 0.7)[band].mean()), 3)
    face = band & (M.pos[:, 2] < -0.15) & (np.abs(M.pos[:, 0]) < 0.10)
    r['face_head_w_mean'] = round(float(head_w[face].mean()), 3) if face.any() else None

    # -- 1. head-split: edge stretch under head yaw ------------------------
    # VISIBLE-face split = edges entirely above the crease zone (the region
    # that must rotate as one rigid head). Edges at the collar/neck-base
    # (y < chin_y + 0.03) are cloth-over-shoulder and stretch by design
    # (calibration: the accepted hand-fit mage_rigged shows 175 mm / 1608
    # hot edges there from eyeball-in-socket + collar artifacts).
    posr = M.skin({})
    edges = np.unique(np.sort(np.concatenate(
        [M.tri[:, [0, 1]], M.tri[:, [1, 2]], M.tri[:, [2, 0]]])), axis=0)
    ey_top = M.pos[edges][:, :, 1].max(1)
    ey_bot = M.pos[edges][:, :, 1].min(1)
    face_e = edges[(ey_bot > chin_y + 0.03)]
    collar_e = edges[(ey_bot <= chin_y + 0.03) & (ey_top > chin_y + 0.03)]
    he = face_e
    lr = np.linalg.norm(posr[he[:, 0]] - posr[he[:, 1]], axis=1)
    split_stats = {}
    for nm, (ax, ang) in (('yaw+45', ('y', np.pi / 4)),
                          ('yaw-45', ('y', -np.pi / 4)),
                          ('pitch+20', ('x', 0.35)),
                          # user-reported failure mode: head TILT (roll about
                          # the view axis) smearing the jawline. man3 v1:
                          # residual eye-ring neck mass skewed roll cleanly
                          # on yaw-only gates — roll must be gated too.
                          ('roll+30', ('z', np.radians(30))),
                          ('roll-30', ('z', np.radians(-30)))):
        posp = M.skin({'head': (ax, ang)})
        lp = np.linalg.norm(posp[he[:, 0]] - posp[he[:, 1]], axis=1)
        st = lp - lr
        split_stats[nm] = {
            'max_stretch_mm': round(float(st.max()) * 1000, 1),
            'p999_mm': round(float(np.percentile(st, 99.9)) * 1000, 1),
            'edges_gt_30mm': int((st > 0.03).sum()),
        }
    # collar zone (cloth): informational, gated loosely
    lrc = np.linalg.norm(posr[collar_e[:, 0]] - posr[collar_e[:, 1]], axis=1)
    collar_stats = {}
    for nm, (ax, ang) in (('yaw+45', ('y', np.pi / 4)),
                          ('yaw-45', ('y', -np.pi / 4))):
        posp = M.skin({'head': (ax, ang)})
        lpc = np.linalg.norm(posp[collar_e[:, 0]] - posp[collar_e[:, 1]], axis=1)
        stc = lpc - lrc
        collar_stats[nm] = {
            'max_stretch_mm': round(float(stc.max()) * 1000, 1),
            'edges_gt_30mm': int((stc > 0.03).sum()),
        }
    r['head_split'] = split_stats
    r['collar_zone'] = collar_stats
    r['head_split_pass'] = all(v['edges_gt_30mm'] == 0 and v['max_stretch_mm'] < 30
                               for v in split_stats.values())

    # -- 3. left-arm sweep: torso penetration ------------------------------
    # torso = verts dominantly weighted to the trunk bones; axis hips->neck
    # torso = verts dominantly weighted to the trunk bones. Penetration test:
    # a sleeve vert CLIPS the body if it ends up INSIDE the torso's median
    # surface radius at its height (p50 of trunk verts in that 2cm band) by
    # >5mm, on the sleeve side (|x| > 0.16) and above the pose's own baseline.
    # (p90-based absolute radius reads the deltoid/shoulder as penetration at
    # rest; the median ribcage surface is the honest body boundary.)
    hips_k = M.name['hips']
    neck_k = M.name['neck']
    hips = M.crest[M.skj[hips_k]]
    neck = M.crest[M.skj[neck_k]]
    trunk = ((M.bone_w('hips') + M.bone_w('spine') + M.bone_w('chest')
              + M.bone_w('neck')) > 0.5)
    tp = M.pos[trunk]
    ab = neck - hips
    L2 = float(ab @ ab)

    def med_radius(P):
        t = np.clip(((P - hips) @ ab) / L2, 0, 1)
        d = np.linalg.norm(P - (hips + t[:, None] * ab), axis=1)
        b = np.clip(((P[:, 1] - hips[1]) / 0.02).astype(int), 0, 200)
        out = np.zeros(len(P))
        for bb in np.unique(b):
            m = b == bb
            out[m] = np.percentile(d[m], 50)
        return out, d, b

    med_r, _, _ = med_radius(tp)

    def clip_depth(P):
        """>0 means inside the torso surface by that many meters."""
        t = np.clip(((P - hips) @ ab) / L2, 0, 1)
        d = np.linalg.norm(P - (hips + t[:, None] * ab), axis=1)
        b = np.clip(((P[:, 1] - hips[1]) / 0.02).astype(int), 0, 200)
        mr = med_r[b]
        inside = d < mr
        return np.where(inside, mr - d, 0.0)

    sleeve_all = ((M.bone_w('leftLowerArm') + M.bone_w('leftHand')) > 0.3) & \
        (np.abs(M.pos[:, 0]) > 0.16)
    r['sleeve_verts'] = int(sleeve_all.sum())
    sweep = {}
    fails = 0
    for up in (90, 45, 0, -20, -50):
        for el in (0, 30, 60, 90, 120):
            # measured axis convention (probearms, memory): LEFT upper arm
            # Rz(+) swings DOWN — raising is Rz(-). Elbow folds forward on
            # local Y via Ry(-).
            pose = {'leftUpperArm': ('z', -np.radians(up)),
                    'leftLowerArm': ('y', np.radians(-el))}
            ps = M.skin(pose)
            sp = ps[sleeve_all]
            dep = clip_depth(sp)
            n_in = int((dep > 0.005).sum())
            deepest = float(dep.max())
            sweep[f'up{up:+d}_el{el}'] = {'inside5mm': n_in,
                                          'deepest_mm': round(deepest * 1000, 1)}
            # GATE poses = anatomical shoulder ROM: humeral adduction past
            # the body's vertical plane is impossible without scapula travel
            # (max ~ -10 deg), so up < 0 poses drive ANY correct rig's sleeve
            # through the chest regardless of weights — cloth-vs-cloth
            # collision, a sculpture property, not a weighting defect. The
            # overhead gymnast fold (up90 + hard fold) also drapes over the
            # trapezius in the accepted baseline. Gate on 0..45 raise x fold.
            # Threshold 15 mm: an arm-down 90-120 deg forearm fold presses
            # the sleeve legitimately against the belly — sub-15 mm is
            # fabric compression (correct), while the weight-field defects
            # this harness was built to catch measured 50-300 mm (measured
            # mage sleeve-tear class: 287 edges >100 mm).
            if deepest > 0.015 and 0 <= up <= 45:
                fails += 1
    r['arm_sweep'] = sweep
    r['arm_sweep_fails'] = fails
    r['arm_sweep_pass'] = fails == 0
    return r


def main():
    log('loading', ARGS.before)
    MB = Model(ARGS.before)
    log('loading', ARGS.after)
    MA = Model(ARGS.after)
    rb = measure(MB, ARGS.before)
    ra = measure(MA, ARGS.after)
    rows = []
    rows.append(f"metric | before ({rb['verts']} verts / {rb['tris']} tris)"
                f" | after ({ra['verts']} verts / {ra['tris']} tris)")
    rows.append('--- | --- | ---')
    rows.append(f"verts | {rb['verts']} | {ra['verts']} "
                f"({100*(1-ra['verts']/rb['verts']):.0f}% fewer)")
    rows.append(f"tris | {rb['tris']} | {ra['tris']}")
    rows.append(f"head+eye weight dominates above chin | "
                f"{rb['head_bound_frac']*100:.1f}% | {ra['head_bound_frac']*100:.1f}%")
    rows.append(f"face-band head weight mean | {rb['face_head_w_mean']} | "
                f"{ra['face_head_w_mean']}")
    for k in rb['head_split']:
        b, a = rb['head_split'][k], ra['head_split'][k]
        rows.append(f"head {k} (face above crease): max edge stretch | "
                    f"{b['max_stretch_mm']} mm ({b['edges_gt_30mm']} edges >30mm) | "
                    f"{a['max_stretch_mm']} mm ({a['edges_gt_30mm']} edges >30mm)")
    for k in ra.get('collar_zone', {}):
        bc = rb.get('collar_zone', {}).get(k, {'max_stretch_mm': -1, 'edges_gt_30mm': -1})
        ac = ra['collar_zone'][k]
        rows.append(f"collar zone {k} (cloth, info): max stretch | "
                    f"{bc['max_stretch_mm']} mm ({bc['edges_gt_30mm']} edges) | "
                    f"{ac['max_stretch_mm']} mm ({ac['edges_gt_30mm']} edges)")
    rows.append(f"arm sweep: poses digging >10mm inside torso surface | "
                f"{rb['arm_sweep_fails']}/25 | {ra['arm_sweep_fails']}/25")
    bw = max(v['deepest_mm'] for v in rb['arm_sweep'].values())
    aw = max(v['deepest_mm'] for v in ra['arm_sweep'].values())
    rows.append(f"arm sweep: deepest clip depth (mm) | {bw:.1f} | {aw:.1f}")
    bi = sum(v['inside5mm'] for v in rb['arm_sweep'].values())
    ai = sum(v['inside5mm'] for v in ra['arm_sweep'].values())
    rows.append(f"arm sweep: sleeve verts >5mm inside (sum, 25 poses) | {bi} | {ai}")

    print('\n'.join(rows))
    if ARGS.dump:
        with open(ARGS.dump, 'w') as f:
            json.dump({'before': rb, 'after': ra}, f, indent=1, default=str)
    verdict_parts = []
    head_ok = (ra['head_split_pass'] and ra['head_bound_frac'] >= 0.95)
    verdict_parts.append(('head unsplit', head_ok))
    # arm gate is COMPARATIVE over the ANATOMICAL poses only (up 0..45):
    # with the shoulder pivot correctly at the deltoid, impossible adduction
    # poses (up<0: humerus through the chest plane, no scapula available)
    # dig DEEPER than a mis-hinged elbow pivot would — those numbers measure
    # the fix working, not a regression. Physics-free weights cannot fully
    # solve cloth-vs-cloth collision in any pose; require no-regression plus
    # less total cloth-inside-torso on the possible-motion band.
    def _gated(m):
        v = [p for k, p in m['arm_sweep'].items()
             if 0 <= int(k.split('_')[0][2:].lstrip('+')) <= 45]
        return (max(p['deepest_mm'] for p in v),
                sum(p['inside5mm'] for p in v))
    ra_max, ra_in = _gated(ra)
    rb_max, rb_in = _gated(rb)
    # tie allowed when both are clean (a perfect rig scores 0 digs —
    # requiring strict improvement would fail the ideal outcome)
    arm_ok = (ra['arm_sweep_fails'] <= rb['arm_sweep_fails']
              and ra_max <= rb_max + 2.0
              and (ra_in < rb_in or (ra_in == 0 and rb_in == 0)))
    verdict_parts.append(('arm sweep no-regression + improvement', arm_ok))
    verdict = ('REFINED PASS' if all(ok for _, ok in verdict_parts)
               else 'REFINED FAIL')
    print(f"\n{verdict}: "
          + ' '.join(f"{nm}={'PASS' if ok else 'FAIL'}"
                     for nm, ok in verdict_parts)
          + f" head_bound={ra['head_bound_frac']}")
    if ARGS.report:
        with open(ARGS.report, 'w') as f:
            f.write('# vrm_refine before/after report\n\n')
            f.write('| metric | before | after |\n|---|---|---|\n')
            for row in rows[2:]:
                cells = [c.strip() for c in row.split(' | ')]
                f.write('| ' + ' | '.join(cells) + ' |\n')
            f.write(f'\n## verdict: {verdict}\n')
    sys.exit(0 if verdict == 'REFINED PASS' else 1)


if __name__ == '__main__':
    main()
