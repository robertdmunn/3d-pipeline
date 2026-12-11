#!/usr/bin/env python3
"""build_viewer_manifest.py — generate web/manifest.json listing the rigged
GLBs the viewer should show.

Reads assets/rigged/*.glb (skips *-cleaned variants — they are alternate copies
of the same model) and writes web/manifest.json as:

  { "assets": [{ "name": ..., "url": "/assets/rigged/<name>.glb",
                 "contracts": "/assets/rigged/<name>.glb.contracts.json",
                 "archetype": "humanoid"|"..." }, ...] }

The contracts report is fetched by the viewer for failure highlighting; the
archetype comes from the report's own rig_archetype block when present.

Usage:  python3 scripts/build_viewer_manifest.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "web", "manifest.json")
DIR = os.path.join(ROOT, "assets", "rigged")

def main():
    assets = []
    for f in sorted(os.listdir(DIR)):
        if not f.endswith(".glb"):
            continue
        if f.endswith("-cleaned.glb"):
            continue  # alternate copies of the same model
        name = f[:-4]
        url = "/assets/rigged/" + f
        entry = {"name": name, "url": url}
        contracts_path = os.path.join(DIR, f + ".contracts.json")
        if os.path.exists(contracts_path):
            entry["contracts"] = url + ".contracts.json"
            try:
                with open(contracts_path) as fp:
                    rep = json.load(fp)
                arch = rep.get("rig_archetype")
                if isinstance(arch, dict):
                    entry["archetype"] = arch.get("archetype")
            except Exception:
                pass
        assets.append(entry)
    assets.sort(key=lambda a: a["name"])
    with open(OUT, "w") as fp:
        json.dump({"assets": assets}, fp, indent=2)
    print("manifest: %d assets -> %s" % (len(assets), OUT))

if __name__ == "__main__":
    main()
