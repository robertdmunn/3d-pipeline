# clothing_springs — add VRM spring-bone chains for loose hanging clothing
# (skirts/robes/cloaks) so they swing with secondary motion at runtime instead
# of stretching rigidly with the legs. Operates on the VRM glTF JSON directly,
# preserving humanoidMap / blendShapes / existing spring tail and all node indices.
#
# Detects loose cloth (below hips, leg-weighted, outside the leg core), splits it
# into angular sectors around the hips axis, and builds a 2-bone spring chain per
# sector rooted at the hips. Reweights those verts onto the chain and registers
# VRM secondaryAnimation (stiffness/drag/gravity) + body colliders.
#
# Usage: python3 clothing_springs.py IN.vrm OUT.vrm [--sectors 4] [--blend 0.7]
import sys, os, struct, json, math
import numpy as np

a = sys.argv[1:]
IN, OUT = a[0], a[1]
NSEC = int(a[a.index("--sectors") + 1]) if "--sectors" in a else 4
BLEND = float(a[a.index("--blend") + 1]) if "--blend" in a else 0.7


def log(*x):
    print(*x, file=sys.stderr, flush=True)


raw = open(IN, 'rb').read()
ln, _ = struct.unpack('<I4s', raw[12:20]); assert raw[16:20] == b'JSON'
J = json.loads(raw[20:20 + ln])
bo = 20 + ln; cl, ct = struct.unpack('<I4s', raw[bo:bo + 8]); assert ct == b'BIN\x00'
BIN = raw[bo + 8:bo + 8 + cl]
NODES = J['nodes']; PRIM = J['meshes'][0]['primitives'][0]
MAG = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
DT = {5126: np.dtype('<f4'), 5125: np.dtype('<u4'), 5123: np.dtype('<u2'), 5121: np.dtype('<u1')}


def acc(ai):
    A = J['accessors'][ai]; bv = J['bufferViews'][A['bufferView']]
    off = bv.get('byteOffset', 0) + A.get('byteOffset', 0)
    dt, n = DT[A['componentType']], MAG[A['type']]
    stride = bv.get('byteStride') or dt.itemsize * n; cnt = A['count']
    if stride == dt.itemsize * n:
        return np.frombuffer(BIN[off:off + cnt * stride], dt).reshape(cnt, n).copy()
    out = np.empty((cnt, n), dt)
    for k in range(cnt):
        out[k] = np.frombuffer(BIN[off + k * stride:off + k * stride + dt.itemsize * n], dt)
    return out


pos = acc(PRIM['attributes']['POSITION']).astype(np.float64)
SKJ = list(J['skins'][0]['joints'])
NAME = {ni: NODES[ni].get('name', '?') for ni in SKJ}
K = {NAME[ni]: k for k, ni in enumerate(SKJ)}
JO = acc(PRIM['attributes']['JOINTS_0']).astype(np.int64)
WO = acc(PRIM['attributes']['WEIGHTS_0']).astype(np.float64)
if J['accessors'][PRIM['attributes']['WEIGHTS_0']].get('normalized'):
    WO = WO / 255.0
WO = WO / np.maximum(WO.sum(1, keepdims=True), 1e-9)
iba = J['skins'][0]['inverseBindMatrices']
IBMS = acc(iba).astype(np.float64).reshape(len(SKJ), 4, 4)

par_of = {}
for ni, n in enumerate(NODES):
    for c in n.get('children', []):
        par_of[int(c)] = ni


def world(ni):
    v = np.zeros(3); p = ni
    while p is not None:
        v += np.array(NODES[p].get('translation', [0, 0, 0]), float); p = par_of.get(p)
    return v


if 'hips' not in K:
    log('no hips joint; abort'); sys.exit(1)
hips_w = world(SKJ[K['hips']])
LEG = [n for n in ['upper_leg.L', 'lower_leg.L', 'upper_leg.R', 'lower_leg.R'] if n in K]
# leg segments head->tail (tail = child joint world, else head - down)
leg_segs = []
for n in LEG:
    h = world(SKJ[K[n]])
    kids = NODES[SKJ[K[n]]].get('children', [])
    t = world(int(kids[0])) if kids else h + np.array([0, -0.4, 0])
    leg_segs.append((h, t))


def seg_dist(P, a0, b0):
    ab = b0 - a0; L2 = float(ab @ ab)
    t = np.clip(((P - a0) @ ab) / max(L2, 1e-12), 0, 1)
    return np.linalg.norm(P - (a0 + t[:, None] * ab), axis=1)


# dense weights over existing joints
W = np.zeros((len(pos), len(SKJ)))
for slot in range(JO.shape[1]):
    np.add.at(W, (np.arange(len(pos)), JO[:, slot]), WO[:, slot])
leg_cols = [K[n] for n in LEG]
leg_w = W[:, leg_cols].sum(1)
dmin = np.full(len(pos), 1e9)
for h, t in leg_segs:
    dmin = np.minimum(dmin, seg_dist(pos, h, t))
loose = (pos[:, 1] < hips_w[1] + 0.02) & (leg_w > 0.25) & (dmin > 0.055)
n_loose = int(loose.sum())
log('loose cloth verts: %d / %d' % (n_loose, len(pos)))
if n_loose < 200:
    log('too little loose cloth; writing unchanged'); open(OUT, 'wb').write(raw); sys.exit(0)

# angular sectors around hips vertical (y) axis
lp = pos[loose]
ang = np.arctan2(lp[:, 2] - hips_w[2], lp[:, 0] - hips_w[0])
sec_id = np.floor((ang + math.pi) / (2 * math.pi) * NSEC).astype(int) % NSEC
loose_idx = np.where(loose)[0]

new_nodes = []; new_joints = []; new_ibms = []; chains = []
hips_ni = SKJ[K['hips']]
for s in range(NSEC):
    mask = sec_id == s
    if mask.sum() < 100:
        continue
    pts = lp[mask]; vids = loose_idx[mask]
    cx, cz = pts[:, 0].mean(), pts[:, 2].mean()
    y_top = hips_w[1] - 0.02
    y_bot = float(pts[:, 1].mean())
    # two-bone chain: root near hips, tip at the cloth's mean lower height
    p0 = np.array([cx, y_top, cz]); p1 = np.array([cx, y_bot, cz])
    chain = []
    for j, p in enumerate((p0, p1)):
        ni = len(NODES)
        parent = hips_ni if j == 0 else chain[0]
        local = p - world(parent)
        node = {'name': 'skirt_%d_%d' % (s, j), 'translation': local.tolist(), 'children': []}
        NODES.append(node); NODES[parent].setdefault('children', []).append(ni)
        ibm = np.eye(4); ibm[3, 0:3] = -p
        new_nodes.append(ni); new_joints.append(ni); new_ibms.append(ibm)
        chain.append(ni)
    chains.append((s, chain, vids, pts))
    log('  sector %d: %d verts, chain nodes %s' % (s, len(vids), chain))

# reweight: move BLEND of each loose vert's leg weight onto its sector chain,
# split between root/tip by height (upper cloth -> root, lower -> tip)
all_joints = SKJ + new_joints
W2 = np.zeros((len(pos), len(all_joints)))
W2[:, :len(SKJ)] = W
for s, chain, vids, pts in chains:
    k0 = len(SKJ) + new_joints.index(chain[0])
    k1 = len(SKJ) + new_joints.index(chain[1])
    y_top = pts[:, 1].max(); y_bot = pts[:, 1].min()
    frac = np.clip((y_top - pts[:, 1]) / max(y_top - y_bot, 1e-6), 0, 1)  # 0 top ->1 bottom
    lw = W[vids][:, leg_cols].sum(1) * BLEND
    for c in leg_cols:
        W2[vids, c] *= (1 - BLEND)
    W2[vids, k0] += lw * (1 - frac)
    W2[vids, k1] += lw * frac
W2 = np.clip(W2, 0, None)
W2 /= np.maximum(W2.sum(1, keepdims=True), 1e-9)
# top-4 per vertex
top4 = np.argsort(-W2, axis=1)[:, :4]
w4 = np.take_along_axis(W2, top4, axis=1)
w4 /= np.maximum(w4.sum(1, keepdims=True), 1e-9)
JO_new = top4.astype(np.uint16)
WO_new = np.round(w4 * 255).astype(np.uint8)
IBMS_new = np.concatenate([IBMS, np.array(new_ibms)], axis=0).astype(np.float32)

# ---- append new bufferViews/accessors to the existing buffer ----
BUF = bytearray(BIN); BV = list(J['bufferViews']); ACCS = list(J['accessors'])


def add_view(arr):
    global BUF
    a = np.ascontiguousarray(arr); off = len(BUF)
    BUF += a.tobytes(); BUF += b'\x00' * ((4 - len(BUF) % 4) % 4)
    BV.append({'buffer': 0, 'byteOffset': off, 'byteLength': len(a.tobytes())})
    return len(BV) - 1


def mk_acc(arr, ct, vt, mnmx=None, normalized=False):
    bvi = add_view(arr)
    A = {'bufferView': bvi, 'byteOffset': 0, 'componentType': ct, 'count': len(arr), 'type': vt}
    if normalized:
        A['normalized'] = True
    if mnmx is not None:
        A['min'], A['max'] = [float(x) for x in mnmx[0]], [float(x) for x in mnmx[1]]
    ACCS.append(A); return len(ACCS) - 1


ja = mk_acc(JO_new, 5123, 'VEC4')
wa = mk_acc(WO_new, 5121, 'VEC4', normalized=True)
iba_new = mk_acc(IBMS_new.reshape(-1, 16).reshape(len(all_joints), 16), 5126, 'MAT4')
PRIM['attributes']['JOINTS_0'] = ja
PRIM['attributes']['WEIGHTS_0'] = wa
J['skins'][0]['joints'] = all_joints
J['skins'][0]['inverseBindMatrices'] = iba_new

# ---- VRM secondaryAnimation: add spring groups + body colliders ----
vrm = J['extensions']['VRM']
sec = vrm.setdefault('secondaryAnimation', {'boneGroups': [], 'colliderGroups': []})
existing_ids = [g.get('id', 0) for g in sec['boneGroups']]
next_id = max(existing_ids + [0]) + 1
# body colliders (hips + upper legs) to stop cloth penetrating the body
col_start = len(sec['colliderGroups'])
body_cols = []
for nm, r in [('hips', 0.13), ('upper_leg.L', 0.08), ('upper_leg.R', 0.08)]:
    if nm in K:
        ni = SKJ[K[nm]]
        sec['colliderGroups'].append({'node': ni, 'comment': 'body',
                                      'colliders': [{'offset': {'x': 0, 'y': 0, 'z': 0},
                                                     'radius': r, 'node': ni}]})
        body_cols.append(col_start + len(body_cols))
for s, chain, vids, pts in chains:
    sec['boneGroups'].append({
        'id': next_id, 'center': 0, 'comment': 'skirt_%d' % s,
        'stiffiness': 0.22, 'gravityPower': 0.35,
        'gravityDir': {'x': 0.0, 'y': -1.0, 'z': 0.0},
        'dragForce': 0.45, 'hitRadius': 0.02,
        'bones': chain, 'colliderGroups': body_cols})
    next_id += 1
vrm['meta'] = dict(vrm.get('meta', {}))
vrm['meta']['title'] = vrm['meta'].get('title', '') + ' (clothing springs)'

J['accessors'] = ACCS; J['bufferViews'] = BV; J['buffers'] = [{'byteLength': len(BUF)}]
jb = json.dumps(J, separators=(',', ':')).encode(); jb += b' ' * ((4 - len(jb) % 4) % 4)
binb = bytes(BUF) + b'\x00' * ((4 - len(BUF) % 4) % 4)
total = 12 + 8 + len(jb) + 8 + len(binb)
os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
with open(OUT, 'wb') as f:
    f.write(struct.pack('<4sII', b'glTF', 2, total))
    f.write(struct.pack('<I4s', len(jb), b'JSON')); f.write(jb)
    f.write(struct.pack('<I4s', len(binb), b'BIN\x00')); f.write(binb)
log('wrote %s: %d spring chains, %d new joints, %d loose verts reweighted'
    % (OUT, len(chains), len(new_joints), n_loose))
print(json.dumps({'chains': len(chains), 'new_joints': len(new_joints),
                  'loose_verts': n_loose, 'sectors': NSEC, 'blend': BLEND}))
