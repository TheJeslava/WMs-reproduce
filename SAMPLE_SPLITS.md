# Training sample IDs

`sample_splits.npz` contains the exact zero-based HDF5 window IDs used by the completed seed 3072 and seed 1895 runs, plus each run's held-out IDs. `sample_splits.json` records the source filenames, sizes, window counts, split seeds, and split-array SHA-256 hashes.

```python
import numpy as np

ids = np.load("sample_splits.npz")
train = ids["seed3072_pusht_train"]
test = ids["seed3072_pusht_heldout"]  # test for seed 3072 only
shared_test = ids["seed3072_pusht_common_test"]  # held out by both included seeds
assert not np.intersect1d(train, test).size
```

IDs are row positions in the configured `stable_worldmodel` HDF5 window sequence after clip/window filtering, with 8 frames sampled at stride 5 and history size 3. Use the same source HDF5 file and window-reader version; IDs are not raw frame or episode IDs. The `*_common_test` arrays are the intersection of the two runs' held-out windows, so they avoid training windows for both checkpoints.

The source HDF5 files are not bundled. The original run recorded file path, byte size and modification time, but no full-file content hash; those identifiers are included for matching, though they cannot cryptographically prove a file is identical. The held-out windows were excluded from optimizer updates, but neighboring windows may share frames. For episode-level generalization, split by source episode before creating windows; this manifest only guarantees window-ID non-overlap.
