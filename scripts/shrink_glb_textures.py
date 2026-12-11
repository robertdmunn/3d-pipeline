#!/usr/bin/env python3
"""shrink_glb_textures.py — downscale and repack a GLB's embedded textures.

Roles are read from material[0]: baseColor, metallicRoughness/occlusion, normal.
Base color can be re-encoded as JPEG (glTF supports it); ORM and normal stay
PNG. The GLB buffer is rebuilt with 4-byte-aligned bufferViews.

Usage:
  python3 scripts/shrink_glb_textures.py IN OUT \
      [--base 2048 --orm 1024 --normal 1024 --base-jpeg]
"""
import argparse
import io
import json
import struct

from PIL import Image

RESAMPLE = getattr(Image, "LANCZOS", None) or Image.Resampling.LANCZOS

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--base", type=int, default=2048)
ap.add_argument("--orm", type=int, default=2048)
ap.add_argument("--normal", type=int, default=1024)
ap.add_argument("--base-jpeg", action="store_true")
a = ap.parse_args()

data = open(a.src, "rb").read()
off = 12
chunks = []
while off < len(data):
    clen, ctype = struct.unpack("<II", data[off:off + 8])
    off += 8
    chunks.append((ctype, data[off:off + clen]))
    off += clen
J = json.loads(chunks[0][1].decode())
B = chunks[1][1]


def texture_source(role):
    m = J.get("materials", [{}])[0]
    if role == "base":
        idx = m.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index")
    elif role == "normal":
        idx = m.get("normalTexture", {}).get("index")
    else:
        idx = m.get("pbrMetallicRoughness", {}).get(
            "metallicRoughnessTexture", {}).get("index")
    if idx is None or idx >= len(J.get("textures", [])):
        return None
    return J["textures"][idx]["source"]


roles = {}
for role in ("base", "orm", "normal"):
    source = texture_source(role)
    if source is not None and source not in roles:
        roles[source] = role

image_by_bv = {im["bufferView"]: i for i, im in enumerate(J.get("images", []))}
new_bytes = {}
for i, im in enumerate(J.get("images", [])):
    bv = J["bufferViews"][im["bufferView"]]
    raw = B[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    role = roles.get(i, "orm")
    size = {"base": a.base, "orm": a.orm, "normal": a.normal}[role]
    if max(img.size) > size:
        img = img.resize((size, size), RESAMPLE)
    buf = io.BytesIO()
    if role == "base" and a.base_jpeg:
        img.save(buf, format="JPEG", quality=92, subsampling=0)
        im["mimeType"] = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        im["mimeType"] = "image/png"
    new_bytes[i] = buf.getvalue()
    print(f"TEXTURE {i} {role}: {img.size} {len(raw)} -> {len(new_bytes[i])} bytes")

out = bytearray()
for bv_i, bv in enumerate(J["bufferViews"]):
    while len(out) % 4:
        out.append(0)
    raw = B[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
    if bv_i in image_by_bv:
        raw = new_bytes[image_by_bv[bv_i]]
    bv["byteOffset"] = len(out)
    bv["byteLength"] = len(raw)
    out += raw
J["buffers"][0]["byteLength"] = len(out)

js = json.dumps(J, separators=(",", ":")).encode()
js += b" " * ((4 - len(js) % 4) % 4)
while len(out) % 4:
    out.append(0)
with open(a.dst, "wb") as f:
    f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out)))
    f.write(struct.pack("<II", len(js), 0x4E4F534A))
    f.write(js)
    f.write(struct.pack("<II", len(out), 0x004E4942))
    f.write(out)
print(f"WROTE {a.dst}")
