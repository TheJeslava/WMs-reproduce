# Tiny-INTACT without SADL

Four-task Tiny-INTACT training code and the final weights trained locally from scratch on one RTX 4090 D. These are **our locally trained weights**, not the official SADL release weights.

This branch's reproduced cell is `INTACT_4T_S3072`: one GPU, batch 64, SADL weight **0**, SIGReg weight **0.015**. The original matrix's other cells retain their upstream settings; use the command below for the no-SADL run. The separate `Tiny-INTACT_with_SADL` branch preserves the earlier with-SADL pipeline and checkpoints.

## Train

Use Python 3.10 and CUDA PyTorch. The completed run used PyTorch 2.6.0+cu124.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python train.py --cell INTACT_4T_S3072 --gpus 0 --datasets datasets.json
```

Place the four HDF5 datasets in `datasets/`, or edit their `train` paths in `datasets.json`:

- `pusht_expert_train.h5`
- `cube_single_expert.h5`
- `reacher.h5`
- `tworoom.h5`

The training entry point, model/loss code, configurations and GPU execution code are in `train.py` and `src/`. The no-SADL branch in `src/engine.py` bypasses the SADL bridge and retains SIGReg. The portable encoder path disables whole-encoder compilation for Torch 2.6 / Transformers 5.9 compatibility. No downloaded pretrained encoder is used.

## Locally trained final weights

`checkpoints/Tiny-INTACT_without_SADL/weights_epoch_1.pt` is the shared model state dictionary (36,090,918 bytes). The four subdirectories provide task-specific model configurations and action normalization statistics; their weight symlinks refer to this single shared file.

| Setting | Completed run |
|---|---|
| Training seed | 3072 |
| Tasks | PushT, Cube, Reacher, TwoRoom |
| Model | 12-layer ViT-Tiny, hidden size 192; shared 2-block Transformer core |
| Trainable parameters | 8,990,716 |
| GPU / global batch | 1 RTX 4090 D / 64 windows |
| Training budget | 91,125 optimizer updates; 5,832,000 windows |
| Per-task windows | 1,458,000 each |
| SADL / SIGReg weights | 0 / 0.015 |
| Optimizer | AdamW, lr 5e-4, weight decay 1e-3; cosine; 1% warmup |
| Precision | BF16 autocast |
| Training duration | 28,798.71 seconds (about 8 hours, excluding setup) |

SHA-256 of the included weight file:

```text
615e957f5cff6f70f4998cc27f4e78f7ed58402d571be2145a220c6b43e695ad
```

`provenance.json`, `contract.json`, `effective_model.json`, and `budget.json` in the checkpoint directory record the origin and recipe. Optimizer state, datasets, downloaded official weights, deployment controllers, evaluation helpers, smoke-test scripts and historical experiment logs are not included in this branch's working tree.

Batch 64 changes the optimizer update count and BatchNorm population relative to batch 256. The original window-based 90/10 split is retained; the model has not been validated on an episode-disjoint holdout, so training-trajectory evaluations should not be interpreted as unseen-trajectory generalization.

See [docs/TRAINING.md](docs/TRAINING.md) for run outputs and loading the exported model. The inherited source remains covered by [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
