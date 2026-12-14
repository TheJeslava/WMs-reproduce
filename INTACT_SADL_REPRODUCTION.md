# INTACT + SADL training reproduction

This branch packages the INTACT+SADL training implementation, the single-GPU training orchestration and configuration used on the local RTX 4090, and the two completed, locally trained seed checkpoints. The tracked model and training code is provided with its upstream license and notice.

## Training recipe and code

- `train.py`, `src/`, and `src/model/config/train/` contain the training entry point, model/loss implementation, and model/data configuration.
- `deployment/reproduce_paired_training.py` runs the paired-seed controller; `deployment/reproduce_training.py` and `deployment/extend_training_seeds.py` provide the training workers.
- `training/README.md` documents the run plan and resume procedure.
- `training/20261203_*/*single_gpu.json` and `provenance.json` record the single-GPU settings and frozen run inputs.

The completed runs use random initialization, four-task joint training, batch 256, BF16, one full epoch (22,782 updates per seed), SIGReg 0.015 and SADL 0.01. Checkpoints contain the final model and optimizer state. They were trained locally; they are not copies of official released checkpoints.

## Included trained checkpoints

| Seed | Run | Updates | Checkpoint SHA-256 |
|---|---|---:|---|
| 3072 | `20261203_four_task_batch256` | 22,782 | `ea4ac226c02e71dd48004a6efe060ed829520385ee6c225875de58552ae77a7a` |
| 1895 | `20261203_five_seed_batch256` | 22,782 | `8c7c2496b1417839741140217d0566a1000691409bca5e4edd8f7877832d7cc0` |

Both files are stored with Git LFS. Their exact paths and the per-run reports are under `training/20261203_four_task_batch256/train/` and `training/20261203_five_seed_batch256/train/`. The other planned seeds did not complete and are not included as trained weights.

`training/20261203_paired_batch256/RESULTS.md` records the historical run status. The two included seeds completed training and their planned evaluation; the full five-seed experiment was stopped before completion.
