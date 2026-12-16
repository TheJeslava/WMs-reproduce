#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HJEPA_HOME="${HJEPA_HOME:-$ROOT/data}"
export MUJOCO_GL=egl
export PYTHONPATH="$ROOT:$ROOT/third_party/H-JEPA:$ROOT/h_jepa:$ROOT/src/model${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-$ROOT/../SADL/.venv/bin/python}"
OUT="$ROOT/h_jepa/assets/eval_trajs/ant/expert_grid_d3_n100_seed42.pt"
LOG="$ROOT/generate_ant100.log"

while [[ ! -s "$HJEPA_HOME/ogbench_experts/ant/flags.json" ]]; do
  sleep 20
done
until [[ -s "$OUT" ]]; do
  if ! "$PYTHON" -u "$ROOT/h_jepa/scripts/generate_maze_expert_grid_eval_tasks.py" \
    --config-name ant_l3 --output-path "$OUT" --d-low 3 --d-high 3 \
    --num-episodes 100 --rollout-budget 125 --seed 42 >>"$LOG" 2>&1; then
    printf '[%s] AntMaze 100-task generation failed; retrying.\n' "$(date -Is)" >>"$LOG"
    sleep 30
  fi
done
"$PYTHON" - "$OUT" <<'PY'
import sys, torch
path = sys.argv[1]
data = torch.load(path, map_location="cpu", weights_only=False)
assert len(data["data"]) == 100, len(data["data"])
print(f"verified {len(data['data'])} AntMaze evaluation tasks: {path}")
PY
