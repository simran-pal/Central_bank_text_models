"""Download the hand-labelled RBI sentences from the World Central Banks dataset
(Shah et al., NeurIPS 2025; huggingface.co/datasets/gtfintechlab/reserve_bank_of_india,
licence CC BY-NC-SA 4.0) through the Hugging Face dataset-viewer API, which returns
JSON, so no parquet library is needed. Saves one CSV per split seed and split.

Run:  python src/get_wcb_rbi.py
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "wcb_rbi"
API = "https://datasets-server.huggingface.co/rows"
DATASET = "gtfintechlab/reserve_bank_of_india"


def main() -> None:
    for seed in ("5768", "78516", "944601"):
        for split in ("train", "val", "test"):
            f = OUT / seed / f"{split}.csv"
            if f.exists():
                continue
            rows, offset = [], 0
            while True:
                r = requests.get(API, timeout=60, params={"dataset": DATASET, "config": seed,
                                                          "split": split, "offset": offset, "length": 100})
                r.raise_for_status()
                batch = [x["row"] for x in r.json()["rows"]]
                rows += batch
                offset += len(batch)
                if len(batch) < 100:
                    break
                time.sleep(0.5)
            f.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(f, index=False)
            print(f"{seed}/{split}: {len(rows)} rows")


if __name__ == "__main__":
    main()
