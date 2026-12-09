"""Stance index for each set of MPC minutes, using the classifier trained on split 5768.

For every sentence (lowercased, as embedded): P(dovish), P(hawkish), P(neutral).
    stance        = mean over sentences of P(hawkish) - P(dovish), in [-1, 1]
    share_measure = (#hawkish - #dovish) / #sentences  (the Trillion Dollar Words measure)

Two versions are computed side by side, so the choice can be made on evidence:
    *_all       every sentence of at least 40 characters
    *_filtered  only sentences containing an economy / policy keyword (the Fed project's list,
                plus 'repo', which the RBI uses where the Fed says 'federal funds')

Output: data/processed/rbi_minutes_stance.csv
Run:    python src/score_minutes.py
"""
from __future__ import annotations

import hashlib
import logging
import pickle

import numpy as np
import pandas as pd

from embed_rbi import MODEL, OUT, PREFIX, ROOT

PROCESSED = ROOT / "data" / "processed"
KEYWORDS = [  # Fed project's list (stance.py) + 'repo'
    "inflation", "price", "employment", "unemployment", "labor", "wage",
    "growth", "economic activity", "output", "spending", "demand", "policy",
    "federal funds", "rate", "tighten", "accommodat", "firming", "easing",
    "restrictive", "stance", "outlook", "risk", "repo",
]
log = logging.getLogger("score_minutes")


def summarise(P: np.ndarray, i_d: int, i_h: int) -> tuple[float, float]:
    lab = P.argmax(axis=1)
    stance = float((P[:, i_h] - P[:, i_d]).mean())
    share = float(((lab == i_h).sum() - (lab == i_d).sum()) / len(P))
    return stance, share


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    key = hashlib.md5(f"{MODEL}|{PREFIX}".encode()).hexdigest()[:10]
    cache = pickle.loads((OUT / f"emb_cache_{key}.pkl").read_bytes())
    head = pickle.loads((OUT / "classifier_5768.pkl").read_bytes())
    classes = list(head.classes_)
    i_d, i_h = classes.index("dovish"), classes.index("hawkish")

    sents = pd.read_csv(OUT / "rbi_sentences.csv")
    sents = sents[sents["doc_type"] == "minutes"]
    meetings = pd.read_csv(PROCESSED / "rbi_meetings.csv", parse_dates=["meeting_end", "minutes_release"])

    rows = []
    for prid, g in sents.groupby("prid"):
        texts = g["sentence"].tolist()
        X = np.vstack([cache[t] for t in texts])
        P = head.predict_proba(X / np.linalg.norm(X, axis=1, keepdims=True))
        keep = np.array([any(k in t for k in KEYWORDS) for t in texts])
        s_all, sh_all = summarise(P, i_d, i_h)
        s_f, sh_f = summarise(P[keep], i_d, i_h)
        rows.append({"minutes_prid": prid, "n_sent_all": len(texts), "n_sent_filtered": int(keep.sum()),
                     "stance_all": s_all, "share_all": sh_all, "stance_filtered": s_f, "share_filtered": sh_f})

    out = meetings[["meeting_no", "meeting_end", "minutes_prid", "minutes_release"]].merge(
        pd.DataFrame(rows), on="minutes_prid", how="inner").sort_values("meeting_end")
    out.to_csv(PROCESSED / "rbi_minutes_stance.csv", index=False)
    log.info("Scored %d sets of minutes (%d sentences, %d after keyword filter)",
             len(out), out["n_sent_all"].sum(), out["n_sent_filtered"].sum())
    log.info("Correlation stance_all vs stance_filtered: %.3f",
             out["stance_all"].corr(out["stance_filtered"]))
    log.info("\n%s", out[["meeting_end", "n_sent_all", "n_sent_filtered", "stance_all", "stance_filtered"]]
             .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
