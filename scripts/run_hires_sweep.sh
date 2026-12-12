#!/usr/bin/env bash
# RF-DETR Small + EMA resolution sweep on the human pages (Step 2-3 of detector_next_handoff.md).
# Usage: RENT_STARTED=<unix ts> HOURS=6 scripts/run_hires_sweep.sh 640:4 896:4 1024:2 1280:2:gc [seed=43 ...]
# Each argument is SIZE:BATCH[:gc][:seed=N]. Runs are sequential, share one deadline and resume where they stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RENT_STARTED:?set RENT_STARTED to the rental start Unix timestamp}"
DEADLINE=$((RENT_STARTED + ${HOURS:-6} * 3600))
mkdir -p models/rf-hires
for spec in "$@"; do
  IFS=: read -r size batch rest <<<"$spec"
  extra=(--size "$size" --batch-size "$batch")
  for opt in ${rest//:/ }; do
    case "$opt" in
      gc) extra+=(--grad-checkpoint) ;;
      seed=*) extra+=(--seed "${opt#seed=}") ;;
    esac
  done
  log="models/rf-hires/train_${spec//:/_}.log"
  if (( $(date +%s) >= DEADLINE )); then echo "Deadline reached before $spec"; break; fi
  echo "=== $spec: smoke ===" | tee -a "$log"
  if ! uv run --locked python -u scripts/train_hires_detector.py smoke "${extra[@]}" 2>&1 | tee -a "$log"; then
    echo "Smoke failed for $spec; skipping it." | tee -a "$log"; continue
  fi
  echo "=== $spec: train ===" | tee -a "$log"
  timeout --signal=TERM --kill-after=30s "$((DEADLINE - $(date +%s)))s" \
    uv run --locked python -u scripts/train_hires_detector.py train "${extra[@]}" --deadline "$DEADLINE" 2>&1 | tee -a "$log" \
    || echo "Training $spec exited with status $?." | tee -a "$log"
done
uv run --locked python scripts/train_hires_detector.py report
