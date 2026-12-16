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

## Direct inference evaluation

With CUDA available and the datasets in `datasets/`, run all four tasks with 30 episodes each:

```bash
for task in pusht cube reacher tworoom; do
  python evaluate.py \
    --checkpoint "checkpoints/Tiny-INTACT_without_SADL/$task" \
    --task "$task" --data-dir datasets --planner direct \
    --seeds 0 --episodes 30 --output "runs/eval_${task}_direct_30.json"
done
```

`evaluate.py`, `eval/`, and `src/model/config/eval/` provide the inference pipeline. Direct uses the actor without candidate search; CUDA and an EGL runtime (`libegl1` on Ubuntu) are required for the environments. Each result includes success counts and the underlying per-episode records. This is the original same-dataset protocol described below, not an episode-disjoint generalization test.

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

`provenance.json`, `contract.json`, `effective_model.json`, and `budget.json` in the checkpoint directory record the origin and recipe. Optimizer state, datasets, downloaded official weights, deployment controllers, smoke-test scripts and historical experiment logs are not included in this branch's working tree.

## Exact samples used by training

`sample_manifest_v1.npz` and its companion `sample_manifest_v1.json` record the exact training/validation window IDs, per-episode lengths, and the complete 5,832,000-window input order. The JSON documents the arrays and mapping. For each task, convert a per-task clip ID to `(episode_id, start_step)` by enumerating episodes in HDF5 order and assigning `max(episode_length - 40 + 1, 0)` consecutive clips to each episode; starts within an episode run from 0 upward. `global_order` indexes the concatenation of the task train subsets in PushT/Cube/Reacher/TwoRoom order; use `global_offsets`, then the task's `train_clip_indices`, to recover each sample.

The included validation indices are absent from the training sample list, but they are a random **window-level** split: windows can overlap in frames and share an episode with training. A strict whole-episode holdout from this completed run is effectively unavailable: no eligible PushT, Cube or Reacher episode has zero training windows, and only three TwoRoom episodes do. Use a newly trained run with episode-level splits for a meaningful four-task held-out test. Dataset file sizes, episode counts and verified source-archive SHA-256 values are in the manifest; the dataset files themselves are not included.

Batch 64 changes the optimizer update count and BatchNorm population relative to batch 256. The original window-based 90/10 split is retained; the model has not been validated on an episode-disjoint holdout, so training-trajectory evaluations should not be interpreted as unseen-trajectory generalization.

See [docs/TRAINING.md](docs/TRAINING.md) for run outputs and loading the exported model. The inherited source remains covered by [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
