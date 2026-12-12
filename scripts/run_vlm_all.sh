#!/usr/bin/env bash
# Run the Vast.ai VLM tracks back to back.
#
#   RENT_STARTED=$(date +%s) BUDGET_HOURS=44 scripts/run_vlm_all.sh            # t1 t3 t2
#   RENT_STARTED=... scripts/run_vlm_all.sh t4-4b                              # optional unified track
#
# Per track: smoke-test the largest micro-batch that fits (worst-case crops), train with that batch
# under min(track cap, budget deadline), step down the micro-batch and resume if training dies
# (effective batch is unchanged, so resume stays valid), then write the report. A finished track gets
# a DONE marker and is skipped on rerun; an unfinished one resumes from its last complete epoch.
# UV_RUN can be overridden, e.g. UV_RUN="uv run --no-sync" if extra packages were installed by hand.
set -u
cd "$(dirname "$0")/.."

: "${RENT_STARTED:?set RENT_STARTED to the rental start Unix timestamp}"
BUDGET_HOURS=${BUDGET_HOURS:-44}
UV_RUN=${UV_RUN:-uv run --locked}
BUDGET_DEADLINE=$((RENT_STARTED + BUDGET_HOURS * 3600))
MIN_TRACK_SECS=${MIN_TRACK_SECS:-5400}   # do not start a track with less than 1.5 h left
DRIVER_LOG=models/vlm-driver.log
mkdir -p models

log() { echo "[$(date -u '+%F %T')] $*" | tee -a "$DRIVER_LOG"; }

# name model task cap_hours "micro-batch candidates" default_eval_batch
TRACKS_t1=(t1 qwen35-9b non_hw 10 "4 2 1" 8)
TRACKS_t3=(t3 qwen35-4b htr 14 "16 8 4 2" 16)
TRACKS_t2=(t2 qwen3-vl-8b non_hw 10 "8 4 2 1" 8)
TRACKS_t4_9b=(t4 qwen35-9b unified 18 "4 2 1" 8)
TRACKS_t4_4b=(t4 qwen35-4b unified 14 "4 2 1" 8)

MIN_FREE_GB=${MIN_FREE_GB:-35}
declare -A HUB_DIR=(
  [qwen35-9b]=models--Qwen--Qwen3.5-9B
  [qwen35-4b]=models--Qwen--Qwen3.5-4B
  [qwen3-vl-8b]=models--Qwen--Qwen3-VL-8B-Instruct
)

# With a 60 GB disk the three base models (~46 GB) cannot all stay cached. Before a track starts,
# delete cached base weights of the other models if free space is below MIN_FREE_GB. Adapters under
# models/vlm-* are never touched; base weights can be re-downloaded at their pinned revisions.
free_up_disk() {
  local keep=$1 hub="${HF_HOME:-$HOME/.cache/huggingface}/hub" free key
  for key in "${!HUB_DIR[@]}"; do
    [[ $key == "$keep" ]] && continue
    free=$(df -BG --output=avail . | tail -n 1 | tr -dc '0-9')
    (( free >= MIN_FREE_GB )) && break
    if [[ -d "$hub/${HUB_DIR[$key]}" ]]; then
      log "disk ${free}G free < ${MIN_FREE_GB}G: removing cached base weights $hub/${HUB_DIR[$key]}"
      # Newer hub versions keep the real files in hub/blobs and only link to them, so delete the link targets too.
      find "$hub/${HUB_DIR[$key]}/blobs" -type l -exec readlink -f {} + 2>/dev/null | xargs -r rm -f
      rm -rf "${hub:?}/${HUB_DIR[$key]}"
    fi
  done
}

run_track() {
  local name=$1 model=$2 task=$3 cap_h=$4 batches=$5 eval_default=$6
  local out="models/vlm-${task}-${model}"
  mkdir -p "$out"
  if [[ -f "$out/DONE" ]]; then log "$name: $out already DONE, skipping"; return 0; fi

  local now deadline
  now=$(date +%s)
  deadline=$((now + cap_h * 3600))
  (( deadline > BUDGET_DEADLINE )) && deadline=$BUDGET_DEADLINE
  if (( deadline - now < MIN_TRACK_SECS )); then
    log "$name: only $(( (deadline - now) / 60 )) min left before budget deadline, not starting"
    return 1
  fi
  log "$name: $model/$task, deadline $(date -u -d "@$deadline" '+%F %T') UTC"
  free_up_disk "$model"

  local bs chosen=""
  for bs in $batches; do
    log "$name: smoke at batch $bs"
    if timeout --kill-after=30s 45m $UV_RUN python -u scripts/train_vlm.py smoke \
        --model "$model" --task "$task" --batch-size "$bs" --output "$out" \
        > "$out/smoke_bs${bs}.log" 2>&1 && grep -q 'Smoke PASSED' "$out/smoke_bs${bs}.log"; then
      log "$name: $(grep 'Smoke PASSED' "$out/smoke_bs${bs}.log")"
      chosen=$bs; break
    fi
    log "$name: smoke failed at batch $bs: $(grep -E 'Error|error' "$out/smoke_bs${bs}.log" | tail -n 1)"
  done
  if [[ -z $chosen ]]; then log "$name: no batch size passed smoke, skipping track"; return 1; fi

  local started=0 rc secs eval_bs
  for bs in $batches; do
    (( bs > chosen )) && continue
    secs=$((deadline - $(date +%s)))
    (( secs <= 60 )) && break
    eval_bs=$((2 * bs)); (( eval_bs > eval_default )) && eval_bs=$eval_default
    log "$name: train at batch $bs (eval batch $eval_bs), ${secs}s budget"
    timeout --signal=TERM --kill-after=30s "${secs}s" \
      $UV_RUN python -u scripts/train_vlm.py train \
      --model "$model" --task "$task" --batch-size "$bs" --eval-batch-size "$eval_bs" \
      --output "$out" --deadline "$deadline" 2>&1 | tee -a "$out/train.log"
    rc=${PIPESTATUS[0]}
    started=1
    if (( rc == 0 )); then break; fi
    log "$name: train exited rc=$rc at batch $bs: $(grep -E 'Error|error' "$out/train.log" | tail -n 1)"
  done

  $UV_RUN python scripts/train_vlm.py report --output "$out" 2>&1 | tee -a "$out/train.log"
  if grep -q '"status": "completed"' "$out/human_polish/training.json" 2>/dev/null; then
    touch "$out/DONE"; log "$name: DONE"
  else
    log "$name: not complete (started=$started); rerun the driver to resume"
  fi
  log "$name: disk $(df -h --output=avail . | tail -n 1 | tr -d ' ') free"
}

tracks=("$@")
(( ${#tracks[@]} )) || tracks=(t1 t3 t2)
log "driver start: tracks ${tracks[*]}, budget deadline $(date -u -d "@$BUDGET_DEADLINE" '+%F %T') UTC, UV_RUN='$UV_RUN'"
for t in "${tracks[@]}"; do
  arr="TRACKS_${t//-/_}"
  if ! declare -p "$arr" >/dev/null 2>&1; then log "unknown track $t"; continue; fi
  var="${arr}[@]"
  spec=("${!var}")
  run_track "${spec[@]}"
done
log "driver finished"
