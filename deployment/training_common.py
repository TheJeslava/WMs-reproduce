"""Local single-GPU adaptation; the statistical batch stays at 256 windows."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from protocol import read_cell, validate

TASKS = ('pusht', 'cube', 'reacher', 'tworoom')
TRAIN_SEEDS = (3072, 3073, 3074)
EVAL_SEEDS = (0, 1, 42)


def cells():
    result = {}
    for seed in TRAIN_SEEDS:
        name = f'INTACT_4T_S{seed}'
        original = read_cell(ROOT / 'src/matrix.json', name)
        adapted = dict(original, world_size=1, micro_batch=256)
        validate(adapted)
        changes = {k for k in original if original[k] != adapted[k]}
        if changes != {'world_size', 'micro_batch'}:
            raise ValueError(f'Unexpected training adaptation: {changes}')
        result[name] = adapted
    return result
