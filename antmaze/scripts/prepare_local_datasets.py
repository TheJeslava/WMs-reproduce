#!/usr/bin/env python3
"""Create small HDF5 proxy files for the already-present SADL Push-T/Cube data."""
import os
from pathlib import Path
import h5py
import numpy as np

ROOT = Path(os.environ.get("HJEPA_HOME", Path(__file__).resolve().parents[1] / "data"))
DATA = ROOT
SADL_DATA = Path(os.environ.get("SADL_DATA", Path(__file__).resolve().parents[2] / "SADL/datasets/raw/datasets"))
PUSHT = SADL_DATA / "pusht_expert_train.h5"
CUBE = SADL_DATA / "cube_single_expert.h5"
CHUNK = 65_536


def make_pusht_proxy():
    target = DATA / "pusht_expert_train.h5"
    if target.exists():
        with h5py.File(target, "r") as f:
            if "block_ori" in f and "state" in f and len(f["ep_len"]) > 0:
                print(f"ready: {target}")
                return
        target.unlink()
    with h5py.File(PUSHT, "r") as src, h5py.File(target, "w") as dst:
        # External links expose all original columns without duplicating the
        # 46 GB source HDF5. Keep only the derived orientation column local.
        for key in src:
            if key not in ("ep_len", "ep_offset"):
                dst[key] = h5py.ExternalLink(str(PUSHT.resolve()), f"/{key}")
        dst["ep_len"] = src["ep_len"][:]
        dst["ep_offset"] = src["ep_offset"][:]
        state = src["state"]
        ori = dst.create_dataset("block_ori", (state.shape[0], 2), dtype=np.float32,
                                 chunks=(min(CHUNK, state.shape[0]), 2), compression="lzf")
        for start in range(0, state.shape[0], CHUNK):
            angle = state[start:start + CHUNK, 4].astype(np.float64)
            ori[start:start + len(angle)] = np.stack((np.cos(angle), np.sin(angle)), -1)
    print(f"created Push-T proxy: {target}")


def make_cube_splits():
    if not CUBE.is_file():
        raise FileNotFoundError(CUBE)
    with h5py.File(CUBE, "r") as src:
        if len(src["ep_len"]) != 10_000:
            raise ValueError(f"Expected 10,000 Cube episodes, got {len(src['ep_len'])}")
        lengths = src["ep_len"][:]
        offsets = src["ep_offset"][:]
        specs = {"cube_single_expert_train": (0, 9800),
                 "cube_single_expert_val": (9800, 10000)}
        for name, (first, last) in specs.items():
            path = DATA / f"{name}.h5"
            if path.exists():
                with h5py.File(path, "r") as f:
                    if len(f["ep_len"]) == last - first:
                        print(f"ready: {path}")
                        continue
                path.unlink()
            row0 = int(offsets[first])
            row1 = int(offsets[last - 1] + lengths[last - 1])
            with h5py.File(path, "w") as dst:
                dst["ep_len"] = lengths[first:last]
                dst["ep_offset"] = offsets[first:last] - row0
                for key, dataset in src.items():
                    if key in ("ep_len", "ep_offset"):
                        continue
                    virtual_source = h5py.VirtualSource(str(CUBE.resolve()), key, shape=dataset.shape)
                    layout = h5py.VirtualLayout(shape=(row1 - row0, *dataset.shape[1:]), dtype=dataset.dtype)
                    layout[:] = virtual_source[row0:row1]
                    dst.create_virtual_dataset(key, layout)
            print(f"created Cube virtual split: {path} ({last-first} episodes, rows {row1-row0})")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("fourroom_tp35_d1.h5", "fourroom_tp35_d1_val.h5",
                 "fourroom_tp35_d1_probing.h5", "fourroom_tp35_d1_probing_val.h5",
                 "visual_antmaze_medium_explore_stitch_train.h5",
                 "visual_antmaze_medium_stitch_val.h5",
                 "visual_antmaze_medium_probing_train.h5",
                 "visual_antmaze_medium_probing_eval.h5", "pusht_expert_val.h5"):
        source, target = ROOT / name, DATA / name
        if source.is_file() and not target.exists():
            target.symlink_to(source)
    make_pusht_proxy()
    make_cube_splits()
    print(f"dataset views ready under {DATA}")


if __name__ == "__main__":
    main()
