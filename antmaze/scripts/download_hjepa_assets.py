#!/usr/bin/env python3
"""Resume-download the public H-JEPA benchmark HDF5 assets via hf-mirror."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import shutil
import threading
import time
from urllib.request import Request, urlopen

ROOT = Path(os.environ.get("HJEPA_HOME", Path(__file__).resolve().parents[1] / "data"))
FILES = {
    "fourroom_tp35_d1.h5": 4_060_791_442,
    "fourroom_tp35_d1_val.h5": 162_604_262,
    "fourroom_tp35_d1_probing.h5": 648_794_116,
    "fourroom_tp35_d1_probing_val.h5": 162_604_262,
    "visual_antmaze_medium_explore_stitch_train.h5": 21_977_637_109,
    "visual_antmaze_medium_stitch_val.h5": 1_385_783_183,
    "visual_antmaze_medium_probing_train.h5": 3_373_634_511,
    "visual_antmaze_medium_probing_eval.h5": 336_701_660,
    "pusht_expert_val.h5": 16_237_932,
}
BASE = "https://hf-mirror.com/datasets/jepa-world-models/h-jepa/resolve/main/"
LOCK = threading.Lock()
DONE = 0
TOTAL = sum(FILES.values())


def download(name, expected):
    global DONE
    path = ROOT / name
    partial = path.with_suffix(path.suffix + ".part")
    if path.exists() and path.stat().st_size == expected:
        with LOCK:
            DONE += expected
            print(f"already complete: {name}", flush=True)
        return
    path.unlink(missing_ok=True)
    for attempt in range(1, 9):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "HJEPASADL-data-preparation/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = Request(BASE + name, headers=headers)
        try:
            with urlopen(request, timeout=120) as response:
                status = getattr(response, "status", 200)
                if offset and status != 206:
                    offset = 0
                mode = "ab" if offset else "wb"
                with partial.open(mode) as output:
                    while True:
                        block = response.read(4 * 1024 * 1024)
                        if not block:
                            break
                        output.write(block)
            if partial.stat().st_size != expected:
                raise IOError(f"size {partial.stat().st_size} != expected {expected}")
            partial.replace(path)
            with LOCK:
                DONE += expected
                print(f"downloaded {name} ({DONE / TOTAL:.0%} of assets)", flush=True)
            return
        except Exception as exc:
            print(f"retry {attempt}/8 {name}: {exc}", flush=True)
            time.sleep(min(attempt * 2, 15))
    raise RuntimeError(f"Could not download {name}; partial retained at {partial}")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    needed = sum(
        size for name, size in FILES.items()
        if not ((ROOT / name).exists() and (ROOT / name).stat().st_size == size)
    )
    free = shutil.disk_usage(ROOT).free
    if free < needed + 3_000_000_000:
        raise SystemExit(f"Need {needed + 3_000_000_000:,} free bytes, have {free:,}")
    print(f"Downloading {needed / 1e9:.2f} GB into {ROOT}", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(download, name, size) for name, size in FILES.items()]
        for job in as_completed(jobs):
            job.result()
    print("All H-JEPA HDF5 assets downloaded.", flush=True)


if __name__ == "__main__":
    main()
