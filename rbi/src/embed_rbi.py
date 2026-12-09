"""Embed every sentence of the RBI minutes and resolutions with Qwen3-Embedding (LM Studio).

Same approach as the Fed project's embedding_classifier.py, with an RBI-specific
instruction prefix. Embeddings are cached per (model, prefix) in llm_results/, so a
rerun only embeds new sentences, and any later sentence filter is already covered.

No topic filter is applied here: every sentence of at least 40 characters is embedded
(shorter pieces are mostly headings, table cells and footnote markers).

Sentences are LOWERCASED before embedding, because the hand-labelled RBI training
sentences (World Central Banks dataset) are all lowercase: training and scoring text
should look the same. Splitting happens on the original text first, since the splitter
relies on a capital letter after the full stop. The labelled sentences are embedded in
the same run with the same model and prefix.

Run (LM Studio server on, embedding model loaded):
    python src/embed_rbi.py
"""
from __future__ import annotations

import hashlib
import logging
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "llm_results"
BASE_URL = "http://localhost:1234/v1"
MODEL = "text-embedding-qwen3-embedding-0.6b"
PREFIX = ("Instruct: Classify the monetary policy stance of this Reserve Bank of India sentence "
          "as hawkish, dovish or neutral\nQuery: ")
BATCH = 32  # sentences per request, the Fed script's default
SAVE_EVERY = 640  # write the cache to disk every N new sentences, so an interruption loses little

# Same splitter as the Fed project's stance.py, for comparability
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

log = logging.getLogger("embed_rbi")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if len(s.strip()) >= 40]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(exist_ok=True)
    key = hashlib.md5(f"{MODEL}|{PREFIX}".encode()).hexdigest()[:10]
    cache_path = OUT / f"emb_cache_{key}.pkl"
    cache = pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}

    rows = []
    for folder in ("minutes", "resolutions"):
        for f in sorted((RAW / folder).glob("*.txt")):
            for i, s in enumerate(split_sentences(f.read_text(encoding="utf-8"))):
                rows.append({"prid": int(f.stem), "doc_type": folder, "sent_idx": i,
                             "sentence_original": s, "sentence": s.lower()})
    sents = pd.DataFrame(rows)
    sents.to_csv(OUT / "rbi_sentences.csv", index=False)

    # Hand-labelled sentences (already lowercase); the three split seeds share the same 1,000 sentences
    labelled = pd.concat(pd.read_csv(f) for f in sorted((RAW / "wcb_rbi").glob("*/*.csv")))
    labelled_texts = list(dict.fromkeys(re.sub(r"\s+", " ", s).strip() for s in labelled["sentences"]))

    todo = [s for s in dict.fromkeys(list(sents["sentence"]) + labelled_texts) if s not in cache]
    log.info("%d documents, %d sentences (%d unique) + %d labelled sentences; %d not yet embedded",
             sents["prid"].nunique(), len(sents), sents["sentence"].nunique(), len(labelled_texts), len(todo))

    t0, since_save = time.time(), 0
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        r = requests.post(f"{BASE_URL}/embeddings", timeout=300,
                          json={"model": MODEL, "input": [PREFIX + s for s in chunk]})
        r.raise_for_status()
        for s, d in zip(chunk, sorted(r.json()["data"], key=lambda d: d["index"])):
            cache[s] = np.asarray(d["embedding"], dtype=np.float32)
        since_save += len(chunk)
        done = i + len(chunk)
        if since_save >= SAVE_EVERY or done == len(todo):
            cache_path.write_bytes(pickle.dumps(cache))
            since_save = 0
            log.info("  embedded %d/%d (%.1f/s), cache saved", done, len(todo), done / (time.time() - t0))
    log.info("Done. Cache: %s (%d sentences)", cache_path.name, len(cache))


if __name__ == "__main__":
    main()
