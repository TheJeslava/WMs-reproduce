#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HJEPA_HOME="${HJEPA_HOME:-$ROOT/data}"
PYTHON="${PYTHON:-$ROOT/../SADL/.venv/bin/python}"
LOG="$ROOT/pipeline_antmaze.log"

log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }

while [[ ! -s "$HJEPA_HOME/visual_antmaze_medium_explore_stitch_train.h5" ]]; do
  log "Waiting for complete AntMaze training HDF5 download"
  sleep 60
done
until "$PYTHON" "$ROOT/scripts/check_hjepa_data.py" >>"$LOG" 2>&1; do
  log "AntMaze assets not ready; resuming H-JEPA asset downloads"
  "$PYTHON" "$ROOT/scripts/download_hjepa_assets.py" >>"$LOG" 2>&1 || true
  sleep 20
done
while [[ ! -s "$HJEPA_HOME/ogbench_experts/ant/flags.json" ]]; do
  log "Waiting for OGBench Ant expert policy"
  sleep 20
done
while [[ ! -s "$ROOT/h_jepa/assets/eval_trajs/ant/expert_grid_d3_n100_seed42.pt" ]]; do
  log "Waiting for fixed 100-task AntMaze evaluation set"
  sleep 20
done

"$PYTHON" "$ROOT/scripts/prepare_local_datasets.py" >>"$LOG" 2>&1
"$PYTHON" "$ROOT/scripts/check_hjepa_data.py" >>"$LOG" 2>&1
log "Starting 3-level AntMaze H-JEPA-SADL training; evaluate 100 fixed tasks after every epoch"
while ! bash "$ROOT/scripts/train_antmaze_epoch_eval.sh" >>"$LOG" 2>&1; do
  log "AntMaze training stopped with an error; resume from last.ckpt in 30 seconds"
  sleep 30
done
log "All five AntMaze epochs and per-epoch 100-task evaluations finished"
