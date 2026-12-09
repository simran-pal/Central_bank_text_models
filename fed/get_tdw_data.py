"""Download the Fed project's third-party inputs from the Trillion Dollar Words repository.

These files are NOT redistributed in this repo because they are licensed CC BY-NC 4.0
(non-commercial). Source: Shah, Paturi & Chava (ACL 2023),
https://github.com/gtfintechlab/fomc-hawkish-dovish

Downloads into data/raw/ (skips files already present):
    minutes/<YYYYMMDD>.txt                    FOMC minutes text, 1996 to Sep 2024 (230 files)
    master_mm_final_Oct_2024.xlsx             meeting and minutes release dates
    splits/lab-manual-combine-{train,test}-{seed}.xlsx   labelled sentences, 3 split seeds
    lab-manual-combine-{train,test}-5768.xlsx copies of the 5768 split (used by the notebook)

All files were checked to be byte-identical to the ones the results were produced with.

Run (from the fed/ folder):  python get_tdw_data.py
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import requests

RAW = Path(__file__).resolve().parent / "data" / "raw"
REPO = "gtfintechlab/fomc-hawkish-dovish"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/main/"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/main?recursive=1"
SEEDS = (5768, 78516, 944601)


def fetch(remote: str, local: Path) -> None:
    if local.exists():
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(RAW_URL + remote, timeout=60)
    r.raise_for_status()
    local.write_bytes(r.content)
    time.sleep(0.2)


def main() -> None:
    files = {"data/master_files/master_mm_final_Oct_2024.xlsx": RAW / "master_mm_final_Oct_2024.xlsx"}
    for seed in SEEDS:
        files[f"training_data/test-and-training/training_data/lab-manual-combine-train-{seed}.xlsx"] = \
            RAW / "splits" / f"lab-manual-combine-train-{seed}.xlsx"
        files[f"training_data/test-and-training/test_data/lab-manual-combine-test-{seed}.xlsx"] = \
            RAW / "splits" / f"lab-manual-combine-test-{seed}.xlsx"

    tree = requests.get(TREE_URL, timeout=60).json()["tree"]
    for t in tree:
        p = t["path"]
        if p.startswith("data/raw_data/meeting_minutes/") and p.endswith(".txt"):
            files[p] = RAW / "minutes" / Path(p).name

    for i, (remote, local) in enumerate(files.items(), 1):
        fetch(remote, local)
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)} files")

    for k in ("train", "test"):  # the notebook reads the 5768 split from data/raw/ directly
        src = RAW / "splits" / f"lab-manual-combine-{k}-5768.xlsx"
        dst = RAW / f"lab-manual-combine-{k}-5768.xlsx"
        if not dst.exists():
            shutil.copyfile(src, dst)
    print(f"Done: {len(list((RAW / 'minutes').glob('*.txt')))} minutes files in {RAW / 'minutes'}")


if __name__ == "__main__":
    main()
