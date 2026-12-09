"""Hawkish / dovish / neutral classifier for RBI sentences, on Qwen3 embeddings.

Labels: World Central Banks dataset, RBI part (Shah et al., NeurIPS 2025; CC BY-NC-SA 4.0).
- 'irrelevant' sentences are DROPPED from training and testing (Sim's choice), leaving 3 classes.
- For each split seed (5768, 78516, 944601): train + val (850 sentences before dropping) are
  used for fitting, with C chosen by 5-fold CV inside them; the 150-sentence test set is
  touched only once, for the final score. This mirrors the Fed project.
- Baseline on the same split: bag-of-words logistic regression (word 1-2 grams, binary,
  min_df 3, C 0.3, balanced), the same settings as the Fed project's dense model.
- Paired comparison per split: exact McNemar test (binomial test on the sentences where
  exactly one of the two models is right).

The classifier fitted on split 5768 is saved for scoring the minutes (as in the Fed project).

Outputs: llm_results/heldout_comparison.csv, llm_results/confusion_5768.csv,
         llm_results/classifier_5768.pkl
Run:     python src/train_classifier.py      (after src/embed_rbi.py has finished)
"""
from __future__ import annotations

import hashlib
import logging
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from embed_rbi import MODEL, OUT, PREFIX, RAW

SEEDS = ["5768", "78516", "944601"]
CLASSES = ["dovish", "hawkish", "neutral"]
# The Fed run chose the lowest value of its grid (0.003), so this grid extends further down
C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SEED = 42

log = logging.getLogger("train_classifier")


def load_split(seed: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = {p: pd.read_csv(RAW / "wcb_rbi" / seed / f"{p}.csv") for p in ("train", "val", "test")}
    train, test = pd.concat([d["train"], d["val"]]), d["test"]
    out = []
    for df in (train, test):
        df = df[df["stance_label"] != "irrelevant"].copy()
        df["sentence"] = df["sentences"].map(lambda s: re.sub(r"\s+", " ", s).strip())
        out.append(df.reset_index(drop=True))
    return out[0], out[1]


def embed(cache: dict, texts: list[str]) -> np.ndarray:
    missing = [t for t in texts if t not in cache]
    if missing:
        raise SystemExit(f"{len(missing)} sentences not embedded yet: run src/embed_rbi.py first")
    X = np.vstack([cache[t] for t in texts])
    return X / np.linalg.norm(X, axis=1, keepdims=True)  # unit length, as in the Fed project


def fit_embedding_head(X: np.ndarray, y: np.ndarray):
    """Logistic regression on standardised embeddings; C by 5-fold CV on the training data only."""
    def make(C):
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED))
    cv = {C: cross_val_score(make(C), X, y, cv=5, scoring="accuracy").mean() for C in C_GRID}
    best = max(cv, key=cv.get)
    edge = " (edge of grid)" if best in (C_GRID[0], C_GRID[-1]) else ""
    log.info("  embedding head: C = %s%s, CV accuracy on train %.3f", best, edge, cv[best])
    return make(best).fit(X, y), best


def fit_bow(train: pd.DataFrame):
    vec = CountVectorizer(ngram_range=(1, 2), min_df=3, binary=True)
    clf = LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced", random_state=SEED)
    return vec, clf.fit(vec.fit_transform(train["sentence"]), train["stance_label"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    key = hashlib.md5(f"{MODEL}|{PREFIX}".encode()).hexdigest()[:10]
    cache = pickle.loads((OUT / f"emb_cache_{key}.pkl").read_bytes())

    rows = []
    for seed in SEEDS:
        train, test = load_split(seed)
        log.info("Split %s: %d train, %d test (irrelevant dropped)", seed, len(train), len(test))
        y = test["stance_label"].to_numpy()

        head, C = fit_embedding_head(embed(cache, train["sentence"].tolist()), train["stance_label"].to_numpy())
        pred_emb = head.predict(embed(cache, test["sentence"].tolist()))
        vec, bow = fit_bow(train)
        pred_bow = bow.predict(vec.transform(test["sentence"]))

        ok_e, ok_b = pred_emb == y, pred_bow == y
        b, c = int((ok_e & ~ok_b).sum()), int((~ok_e & ok_b).sum())
        rows.append({"split": seed, "n_train": len(train), "n_test": len(test), "C": C,
                     "bag_of_words_acc": ok_b.mean(), "embedding_acc": ok_e.mean(),
                     "gain": ok_e.mean() - ok_b.mean(),
                     "embedding_weighted_f1": f1_score(y, pred_emb, average="weighted"),
                     "emb_only_right": b, "bow_only_right": c,
                     "mcnemar_exact_p": binomtest(b, b + c, 0.5).pvalue if b + c else np.nan})

        if seed == SEEDS[0]:
            cm = pd.DataFrame(confusion_matrix(y, pred_emb, labels=CLASSES),
                              index=[f"true {k}" for k in CLASSES], columns=[f"pred {k}" for k in CLASSES])
            log.info("\n%s", cm.to_string())
            cm.to_csv(OUT / "confusion_5768.csv")
            (OUT / "classifier_5768.pkl").write_bytes(pickle.dumps(head))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "heldout_comparison.csv", index=False)
    log.info("\nHeld-out comparison (3 classes, chance about 33%%):\n%s", res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
