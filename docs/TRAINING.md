# Single-GPU Tiny-INTACT without SADL

Run from the repository root with the dependencies and four HDF5 files described in the README:

```bash
python train.py --cell INTACT_4T_S3072 --gpus 0 --datasets datasets.json
```

This cell uses one GPU, batch 64, no gradient accumulation, `sadl_weight=0`, and `sigreg_weight=0.015`. Each batch contains 16 windows from each of PushT, Cube, Reacher and TwoRoom, interleaved after per-task shuffling. Each window contains 8 frames at frameskip 5. Smaller tasks repeat until each task has contributed 1,458,000 windows. The run takes 91,125 optimizer updates.

SADL is bypassed in `src/engine.py`. SIGReg, the latent-prediction loss and the local/goal-conditioned action losses remain active. All four tasks share the encoder, projectors, action encoder, Transformer core and actor; the task configuration selects the action dimension and statistics.

Training writes to `runs/INTACT_4T_S3072/`:

- `last.ckpt`: resumable model, optimizer and RNG state, saved on the first update, every 1,000 updates and at completion.
- `exports/{pusht,cube,reacher,tworoom}/`: task configuration, action statistics and the shared final model weights.
- `shared_weights_epoch_1.pt`: deployment model state dictionary.
- `contract.json`, `effective_model.json`, `budget.json`: resolved training recipe.
- `metrics.jsonl`, `progress.json`: objective and progress values.
- `COMPLETE.json`: training completion record.

Rerunning the same command resumes from `last.ckpt`. Completed runs are not restarted automatically.

The committed final model is in `checkpoints/Tiny-INTACT_without_SADL/`. It was exported from our completed local run, not downloaded from the official model release. To construct a task model on CPU or CUDA, expose `src/model` on the Python path:

```python
import sys
from pathlib import Path
import hydra
import torch
from omegaconf import OmegaConf

root = Path.cwd()
sys.path.insert(0, str(root / 'src' / 'model'))
folder = root / 'checkpoints' / 'Tiny-INTACT_without_SADL' / 'pusht'
model = hydra.utils.instantiate(OmegaConf.load(folder / 'config.yaml'))
model.load_state_dict(torch.load(folder / 'weights_epoch_1.pt', map_location='cpu', weights_only=True))
model.eval()
```

Use the selected task's `action_stats.json` for action normalization. The environment inference entry point is `evaluate.py`; see the README for the four-task Direct evaluation command.

The preserved training split is over windows, not episodes; train/validation windows may come from the same trajectory and overlap. This checkpoint does not establish unseen-episode generalization.
