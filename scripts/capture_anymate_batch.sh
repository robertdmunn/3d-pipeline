#!/usr/bin/env bash
# capture_anymate_batch.sh — scale-out capture for the FT corpus.
# Input: <entries-file> — one "name|asset|extra" per line.
# Per-asset isolation: any failure is recorded in traces/traces.jsonl
# and does NOT stop the batch.
#
# Usage: scripts/capture_anymate_batch.sh <entries-file> [concurrency]
set -u
cd "$(dirname "$0")/.."
VTUBER_REPO="${VTUBER_REPO:-$HOME/git/vtuber-rigging}"

resolve_asset() {
  local p="$1"
  if [ -f "$p" ]; then echo "$p"; return; fi
  local alt="$VTUBER_REPO/$p"
  if [ -f "$alt" ]; then echo "$alt"; return; fi
  echo "$p"
}
ENTRIES="${1:?usage: capture_anymate_batch.sh <entries-file> [concurrency]}"
CONCURRENCY="${2:-3}"
LOG=traces/capture-scale-out.log
: > "$LOG"

run_one() {
  local line="$1"
  local name asset extra
  IFS='|' read -r name asset extra <<< "$line"
  echo "[$(date +%H:%M:%S)] START $name ($asset)" | tee -a "$LOG"
  /usr/bin/python3 scripts/trace_gen.py --asset "$(resolve_asset "$asset")" --name "$name" $extra >>"$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] END $name exit=$?" | tee -a "$LOG"
}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$CONCURRENCY" ]; do wait -n; done
  ( run_one "$line" ) &
done < "$ENTRIES"
wait
echo "BATCH DONE" | tee -a "$LOG"
