#!/usr/bin/env bash
_sadl_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$_sadl_root/.venv/bin/activate"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WANDB_MODE=disabled
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MPLCONFIGDIR="$_sadl_root/.cache/matplotlib"
# Torch 2.6 cannot trace Transformers 5.9's attention-registry Mapping lookup.
export TORCHDYNAMO_DISABLE=${TORCHDYNAMO_DISABLE:-1}
unset _sadl_root
