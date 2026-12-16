#!/usr/bin/env python3
"""Check the H-JEPA training/evaluation assets under HJEPA_HOME."""
import os
from pathlib import Path

root = Path(os.environ.get("HJEPA_HOME", Path(__file__).resolve().parents[1] / "data"))
files = {
    "Push-T": ["pusht_expert_train.h5", "pusht_expert_val.h5"],
    "OGBench Cube": ["cube_single_expert_train.h5", "cube_single_expert_val.h5"],
    "Visual AntMaze": [
        "visual_antmaze_medium_explore_stitch_train.h5",
        "visual_antmaze_medium_stitch_val.h5",
        "visual_antmaze_medium_probing_train.h5",
        "visual_antmaze_medium_probing_eval.h5",
    ],
    "FourRoom Distractors": [
        "fourroom_tp35_d1.h5",
        "fourroom_tp35_d1_val.h5",
        "fourroom_tp35_d1_probing.h5",
        "fourroom_tp35_d1_probing_val.h5",
    ],
}
missing = []
for task, names in files.items():
    absent = [name for name in names if not (root / name).is_file()]
    print(f"{task}: {'READY' if not absent else 'MISSING ' + ', '.join(absent)}")
    missing.extend((task, name) for name in absent)
print(f"HJEPA_HOME={root}")
raise SystemExit(1 if missing else 0)
