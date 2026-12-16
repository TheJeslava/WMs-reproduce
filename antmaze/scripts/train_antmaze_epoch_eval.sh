#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HJEPA_HOME="${HJEPA_HOME:-$ROOT/data}"
export PYTHONPATH="$ROOT:$ROOT/third_party/H-JEPA:$ROOT/h_jepa:$ROOT/src/model${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-$ROOT/../SADL/.venv/bin/python}"

"$PYTHON" "$ROOT/scripts/prepare_local_datasets.py"
"$PYTHON" "$ROOT/scripts/check_hjepa_data.py"
test -s "$HJEPA_HOME/ogbench_experts/ant/flags.json"
test -s "$ROOT/h_jepa/assets/eval_trajs/ant/expert_grid_d3_n100_seed42.pt"

cd "$ROOT"
# Recover an interrupted epoch evaluation before advancing the training loop.
# Chunk files make this safe to rerun after a process or machine interruption.
RUN="$HJEPA_HOME/ckpts/ant/ant_hjepa_l3/seed42"
for epoch in 1 2 3 4 5; do
  printf -v epoch_tag '%04d' "$epoch"
  checkpoint="$RUN/ant_hjepa_l3_epoch_${epoch}_object.ckpt"
  results="$RUN/planning_eval/epoch_$epoch_tag"
  if [[ -s "$checkpoint" && ! -s "$results/metrics.yaml" ]]; then
    echo "Recovering 100-task AntMaze evaluation for epoch $epoch"
    "$PYTHON" -u "$ROOT/h_jepa/eval.py" --config-name ant_l3 \
      policy="$checkpoint" seed=42 eval.num_eval=100 \
      load_eval_trajs_path="$ROOT/h_jepa/assets/eval_trajs/ant/expert_grid_d3_n100_seed42.pt" \
      output.dir="$results"
  fi
done
"$PYTHON" -u train_hjepa_sadl.py --config-name ant_hjepa_l3 \
  seed=42 trainer.devices=1 trainer.max_epochs=5 \
  loader.batch_size=32 loader.num_workers=4 num_workers=4 \
  planning_eval.every_n_epochs=1 planning_eval.overrides.eval.num_eval=100
