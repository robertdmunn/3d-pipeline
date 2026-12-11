#!/usr/bin/env bash
# capture_seeds.sh — seed-asset trace capture for the fine-tuning corpus.
# One trace_gen run per line "name|asset|extra-args"; failures are recorded
# in the trace and do NOT stop the batch. Log: traces/capture.log
set -u
cd "$(dirname "$0")/.."
VTUBER_REPO="${VTUBER_REPO:-$HOME/git/vtuber-rigging}"
mkdir -p traces
LOG=traces/capture.log
: > "$LOG"

resolve_asset() {
  local p="$1"
  if [ -f "$p" ]; then echo "$p"; return; fi
  local alt="$VTUBER_REPO/$p"
  if [ -f "$alt" ]; then echo "$alt"; return; fi
  echo "$p"
}

ENTRIES=(
  "cyborg|assets/samples/cyborg.vrm|"
  "avatarsample_a|assets/samples/AvatarSample_A.vrm|"
  "avatarsample_b|assets/samples/AvatarSample_B.vrm|"
  "avatarsample_c|assets/samples/AvatarSample_C.vrm|"
  "vrm1_twist|assets/samples/VRM1_Constraint_Twist_Sample.vrm|"
  "fem_vroid|assets/samples/fem_vroid.vrm|"
  "masc_vroid|assets/samples/masc_vroid.vrm|"
  "man|assets/samples/man.vrm|--image assets/man.png"
  "man3|assets/samples/man3.vrm|--image assets/man3.png"
  "man2|assets/samples/man2.vrm|"
  "seed_san|assets/samples/Seed-san.vrm|"
  "avatar_orion|assets/samples/Avatar_Orion.vrm|"
  "anymate_3130|assets/anymate/anymate_3130.glb|--source anymate-test --remesh 0 --stages auto_rig"
  "anymate_822|assets/anymate/anymate_822.glb|--source anymate-test --remesh 0 --stages auto_rig"
)

for entry in "${ENTRIES[@]}"; do
  IFS='|' read -r name asset extra <<< "$entry"
  echo "[$(date +%H:%M:%S)] START $name ($asset)" | tee -a "$LOG"
  python3 scripts/trace_gen.py --asset "$(resolve_asset "$asset")" --name "$name" $extra >>"$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] END $name exit=$?" | tee -a "$LOG"
done
echo "BATCH DONE" | tee -a "$LOG"
