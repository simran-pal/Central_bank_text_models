"""Hawkish/dovish sentence classifier and meeting-level stance index.

The classifier is a bag-of-n-grams logistic regression trained on the
Trillion Dollar Words labels (Shah, Paturi & Chava, ACL 2023):
label 0 = dovish, 1 = hawkish, 2 = neutral.

The fitted model is exported as a small JSON dict (intercepts + weights for the
top-K n-grams) so the exact same scoring can run anywhere, including in a
browser for documents that could not be downloaded directly.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

LABELS = {0: "dovish", 1: "hawkish", 2: "neutral"}
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")  # same as sklearn's default token_pattern
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

# A sentence is kept for scoring only if it talks about the economy or policy.
KEYWORDS = [
    "inflation", "price", "employment", "unemployment", "labor", "wage",
    "growth", "economic activity", "output", "spending", "demand", "policy",
    "federal funds", "rate", "tighten", "accommodat", "firming", "easing",
    "restrictive", "stance", "outlook", "risk",
]


# --------------------------------------------------------------------------
# Text handling
# --------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]


def filter_sentences(sentences: list[str]) -> list[str]:
    out = []
    for s in sentences:
        low = s.lower()
        if len(s) >= 40 and any(k in low for k in KEYWORDS):
            out.append(s)
    return out


def ngrams(sentence: str) -> set[str]:
    toks = TOKEN_RE.findall(sentence.lower())
    grams = set(toks)
    grams.update(f"{a} {b}" for a, b in zip(toks, toks[1:]))
    return grams


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train_classifier(train: pd.DataFrame, test: pd.DataFrame, top_k: int = 400,
                     C: float = 0.3, min_df: int = 3) -> tuple[dict, dict]:
    """Fit a dense model, then keep the top_k n-grams by weight magnitude.

    Returns (model_dict, metrics). model_dict is JSON-serialisable.
    """
    vec = CountVectorizer(ngram_range=(1, 2), min_df=min_df, binary=True)
    Xtr = vec.fit_transform(train["sentence"])
    clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
    clf.fit(Xtr, train["label"])

    names = vec.get_feature_names_out()
    W = clf.coef_  # shape (3, n_features), rows ordered by clf.classes_ = [0, 1, 2]
    keep = np.argsort(-np.abs(W).max(axis=0))[:top_k]
    model = {
        "classes": [int(c) for c in clf.classes_],
        "intercept": [round(float(b), 3) for b in clf.intercept_],
        "weights": {str(names[j]): [round(float(w), 3) for w in W[:, j]] for j in keep},
    }

    dense_pred = clf.predict(vec.transform(test["sentence"]))
    pruned_prob = predict_proba(model, test["sentence"].tolist())
    pruned_pred = pruned_prob.argmax(axis=1)
    metrics = {
        "n_train": len(train),
        "n_test": len(test),
        "dense_n_features": int(len(names)),
        "dense_accuracy": accuracy_score(test["label"], dense_pred),
        "pruned_n_features": int(len(keep)),
        "pruned_accuracy": accuracy_score(test["label"], pruned_pred),
        "pruned_weighted_f1": f1_score(test["label"], pruned_pred, average="weighted"),
        "confusion": confusion_matrix(test["label"], pruned_pred, labels=[0, 1, 2]),
    }
    return model, metrics


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def predict_proba(model: dict, sentences: list[str]) -> np.ndarray:
    W = model["weights"]
    b = np.array(model["intercept"], dtype=float)
    out = np.zeros((len(sentences), len(b)))
    for i, s in enumerate(sentences):
        z = b.copy()
        for g in ngrams(s):
            w = W.get(g)
            if w is not None:
                z += w
        z -= z.max()
        e = np.exp(z)
        out[i] = e / e.sum()
    return out


def score_document(model: dict, text: str) -> dict:
    """Stance of one document.

    stance = mean over filtered sentences of P(hawkish) - P(dovish), in [-1, 1].
    share_measure = (#hawkish - #dovish) / #sentences, the paper's measure.
    """
    sents = filter_sentences(split_sentences(text))
    if not sents:
        return {"n_sent": 0, "stance": np.nan, "share_measure": np.nan}
    p = predict_proba(model, sents)
    lab = p.argmax(axis=1)
    return {
        "n_sent": len(sents),
        "stance": float((p[:, 1] - p[:, 0]).mean()),
        "share_measure": float(((lab == 1).sum() - (lab == 0).sum()) / len(sents)),
    }


def save_model(model: dict, path: Path) -> None:
    path.write_text(json.dumps(model))


def load_model(path: Path) -> dict:
    return json.loads(path.read_text())
