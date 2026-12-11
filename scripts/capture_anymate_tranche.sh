#!/usr/bin/env bash
# capture_anymate_tranche.sh — Anymate 20-asset tranche capture
set -u
cd "$(dirname "$0")/.."
LOG=traces/capture-anymate.log
: > "$LOG"
while IFS="|" read -r name asset extra; do
  [ -z "$name" ] && continue
  echo "[$(date +%H:%M:%S)] START $name" | tee -a "$LOG"
  python3 scripts/trace_gen.py --asset "$asset" --name "$name" $extra >>"$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] END $name exit=$?" | tee -a "$LOG"
done < /tmp/tranche_entries.txt
echo "TRANCHE DONE" | tee -a "$LOG"
