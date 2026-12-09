"""Bootstrap 95% confidence intervals for the backtest scores.

Every forecast meeting gets a per-meeting score for each model:
    correct      1 if the most likely class was right
    log_loss     -log P(actual outcome)
    brier        sum over classes of (P - outcome)^2
The backtest scores are means of these over the 40 forecast meetings. We resample the
meetings 2,000 times and take the 2.5th and 97.5th percentiles of the mean.

Two resampling schemes, reported side by side:
    iid    meetings resampled one at a time (treats meetings as independent)
    block  moving blocks of 4 consecutive meetings (~8 months). Decisions come in runs
           (long holds, hiking cycles), so meetings are NOT independent; the block bootstrap
           keeps short runs together and gives more honest (wider) intervals.

Paired differences use the SAME resampled meetings for both models, which is what tells
us whether one model is better than another (interval excludes 0).

Outputs: outputs/bootstrap_scores.csv, outputs/bootstrap_differences.csv
Run:     python src/bootstrap_ci.py   (after src/backtest.py)
"""
from __future__ import annotations

import ast
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import CLASSES, OUTPUTS, PROCESSED

N_BOOT = 2000
BLOCK = 4
SEED = 42
COMPARISONS = [  # (model A, model B): A minus B
    ("Macro + text", "Macro only"),                                    # does text help macro?
    ("Hybrid (macro + text + market)", "Macro + market"),              # does text help macro + market?
    ("Hybrid (macro + text + market)", "Market only"),                 # does the full model beat market alone?
    ("Hybrid (macro + text + market)", "Base rate (no model)"),        # better than knowing nothing?
    ("Market only", "Base rate (no model)"),
]
log = logging.getLogger("bootstrap_ci")


def per_meeting(bt: pd.DataFrame) -> dict[str, pd.DataFrame]:
    y = bt["actual"].to_numpy()
    onehot = (y[:, None] == np.array(CLASSES)[None, :]).astype(float)
    out = {}
    for name in [c for c in bt.columns if c not in ("meeting", "actual")]:
        P = np.clip(np.vstack(bt[name].apply(lambda v: np.array(ast.literal_eval(v)) if isinstance(v, str) else np.array(v))), 1e-6, 1)
        P = P / P.sum(axis=1, keepdims=True)
        out[name] = pd.DataFrame({
            "correct": (np.array(CLASSES)[P.argmax(axis=1)] == y).astype(float),
            "log_loss": -np.log(P[onehot.astype(bool)]),
            "brier": ((P - onehot) ** 2).sum(axis=1),
        })
    out["Always hold"] = pd.DataFrame({"correct": (y == 0).astype(float),
                                       "log_loss": np.nan, "brier": np.nan})
    return out


def resample_indices(n: int, scheme: str, rng: np.random.Generator) -> np.ndarray:
    """N_BOOT x n matrix of resampled meeting positions."""
    if scheme == "iid":
        return rng.integers(0, n, size=(N_BOOT, n))
    starts = rng.integers(0, n - BLOCK + 1, size=(N_BOOT, int(np.ceil(n / BLOCK))))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(N_BOOT, -1)
    return idx[:, :n]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bt = pd.read_csv(PROCESSED / "rbi_backtest.csv")
    pm = per_meeting(bt)
    n = len(bt)
    rng = np.random.default_rng(SEED)
    idx = {s: resample_indices(n, s, rng) for s in ("iid", "block")}
    metrics = ["correct", "log_loss", "brier"]

    rows = []
    for name, d in pm.items():
        for m in metrics:
            v = d[m].to_numpy()
            if np.isnan(v).all():
                continue
            row = {"model": name, "metric": "accuracy" if m == "correct" else m, "estimate": v.mean()}
            for s, I in idx.items():
                boots = v[I].mean(axis=1)
                row[f"{s}_low"], row[f"{s}_high"] = np.percentile(boots, [2.5, 97.5])
            rows.append(row)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUTPUTS / "bootstrap_scores.csv", index=False)

    rows = []
    for a, b in COMPARISONS:
        for m in metrics:
            diff = pm[a][m].to_numpy() - pm[b][m].to_numpy()
            row = {"comparison": f"{a}  minus  {b}", "metric": "accuracy" if m == "correct" else m,
                   "difference": diff.mean()}
            for s, I in idx.items():
                boots = diff[I].mean(axis=1)
                row[f"{s}_low"], row[f"{s}_high"] = np.percentile(boots, [2.5, 97.5])
                # better = higher accuracy, lower loss
                better = boots > 0 if m == "correct" else boots < 0
                row[f"{s}_share_A_better"] = better.mean()
            rows.append(row)
    diffs = pd.DataFrame(rows)
    diffs.to_csv(OUTPUTS / "bootstrap_differences.csv", index=False)

    pd.set_option("display.width", 200)
    log.info("95%% intervals for each score (%d meetings, %d resamples):\n%s",
             n, N_BOOT, scores.round(3).to_string(index=False))
    log.info("\nPaired differences (A minus B; for log loss and Brier, negative = A better):\n%s",
             diffs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
