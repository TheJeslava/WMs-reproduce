# INTACT+SADL training reproduction

The paired controller and second-pair trainers were stopped at the user's
request on December 4, 2026. The incomplete second pair (921, 3073) is archived
under `../archives/20261204_150916_second_pair_partial/`. See its `README.md` and
`ARCHIVE.json` for logged versus recoverable checkpoint steps. Seed 3074 did
not start. The following execution schedule is historical, not currently active.

Active report: `20261203_paired_batch256/RESULTS.md`.

Seed workflows run in pairs: (3072, 1895), then (921, 3073), then 3074 alone.
Each lane runs its own complete training and four-task evaluation; both lanes
must finish before the next pair starts. All work shares the same RTX 4090.
The original seed-3072 trainer was adopted without interruption. The two old
serial controllers were stopped and their status files mark them as superseded.

## Scope

- From-scratch four-task INTACT+SADL, training seeds 3072, 3073, 3074, 1895, 921.
- Additional seed configurations change only `seed` and the run ID relative
  to the existing single-GPU configuration.
- One full official epoch per seed: 22,782 optimizer updates.
- User-authorized single-GPU adaptation: `world_size=1`, `micro_batch=256`.
- Global batch 256, accumulation 1, 64 windows per task in full batches.
- All other matrix settings are unchanged: BF16, shared BN, SIGReg 0.015,
  SADL 0.01, AdamW lr 5e-4, weight decay 1e-3, cosine with 1% warmup.
- New processes use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce
  allocator fragmentation. The adopted seed-3072 process retains its original
  allocator. Memory management changes do not change the batch or loss.
- One shared BN/SIGReg/SADL population sees the full batch in one forward.
  GPU count, dropout streams and numerical reduction order differ from the
  official four-GPU run; bitwise agreement is not claimed.
- The official tracked training source is unchanged. The adapted matrix and
  orchestration are outside the official source.
- The three-step probe in `../runs/batch256_probe_20261203/` is diagnostic only.
  Its weights and optimizer state are never used to initialize this run.

## Validation

After each seed finishes, `deployment/audit_trained_cell.py` verifies the
complete epoch, per-task sample coverage, deterministic splits and global
sampling order, BN update count, saved optimizer state and exact export tensors.
Evaluation uses only the final epoch, without test-based checkpoint selection.

The unchanged official evaluator runs Direct planning on all four tasks with
evaluation seeds 0, 1 and 42, 100 episodes per cell. Total: 60 cells / 6,000
episodes. Each cell is checked for causal history, zero search, protocol settings
and the same sampled starts as the completed released-weight reproduction.
Within each lane, training precedes evaluation. The two lanes run concurrently
on GPU 0, including evaluation alongside the partner's training or evaluation.
Parallel execution is not assumed to reduce total wall time.

## Progress and outputs

- `20261203_paired_batch256/summary.json` and `RESULTS.md`: combined five-seed
  progress and statistics; original three-seed statistics are shown separately
  for comparison to the paper's three-seed reference.
- `20261203_paired_batch256/status.json`: pair schedule, controller PID, both
  active child PIDs, live progress, training directories and errors.
- `20261203_paired_batch256/provenance.json`: frozen inputs and pair plan.
- `20261203_paired_batch256/controller_transition.json`: old controllers and the
  identity of the adopted trainer.
- `20261203_paired_batch256/evaluation/`: all new evaluation commands and records.
- Training directories retain their locations: seeds 3072/3073/3074 under
  `20261203_four_task_batch256/train/`, seeds 1895/921 under
  `20261203_five_seed_batch256/train/`.
- The paired run's `COMPLETE.json` and `AUDIT.json` appear only after all five
  training seeds and all 6,000 evaluation episodes complete.

## Resume

The official engine saves `last.ckpt` every 1,000 updates and at epoch end.
The paired controller reattaches living recorded children or resumes training
state, and skips valid completed evaluations. A lock prevents duplicate paired
controllers. Initial-batch metadata is preserved because the official resume
path rewrites the first-batch file with the resumed batch.

```bash
cd /wm/INTACT-SADL
source env.sh
python -u deployment/reproduce_paired_training.py \
  --base training/20261203_four_task_batch256 \
  --extension training/20261203_five_seed_batch256 \
  --output training/20261203_paired_batch256
```

Do not start a second controller while this one is alive. Do not restart the
superseded `reproduce_training.py` or `extend_training_seeds.py` commands.
Partial training without a saved checkpoint is preserved for inspection.
If one lane fails, its partner can finish, but subsequent pairs do not start.

The prior LeWM trainer and its controller were stopped at the user's request.
Its existing checkpoints remain in `/wm/lewm-infer/`; this run uses only the
linked HDF5 datasets from that directory.
