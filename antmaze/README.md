# AntMaze H-JEPA-SADL interrupted run

This directory contains the training code and full-state checkpoint for the interrupted AntMaze run. The checkpoint resumes at approximately train batch 130,000 of 264,062 in epoch 1/5. Training data and benchmark assets are not included.

## Resume

1. Check out this branch and install the dependencies from `requirements.txt` in a Python environment compatible with the original run.
2. Restore `checkpoint/seed42/last.ckpt` to `data/ckpts/ant/ant_hjepa_l3/seed42/lightning_resume/last.ckpt`; restore `normalizer.pt` and `config.yaml` to `data/ckpts/ant/ant_hjepa_l3/seed42/`.
3. Ensure the AntMaze training HDF5, OGBench Ant expert assets, and fixed 100-task evaluation set are available under the paths expected by `scripts/` and `h_jepa/`.
4. Run `bash scripts/supervise_antmaze.sh` from this directory after adjusting `PYTHON` or `HJEPA_HOME` if needed.

The supervisor retries failed runs. The training code writes a full-state checkpoint every 2,000 batches, so a later interruption resumes from the latest saved state.
