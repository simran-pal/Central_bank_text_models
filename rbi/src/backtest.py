"""Decision models and expanding-window backtest, mirroring the Fed project's models.py.

For each meeting after the first N_TRAIN complete meetings, every model is refit on all
earlier meetings and predicts this one. Nothing from the test meeting or later is used.
Models are multinomial logistic regressions on standardised features (C = 1, as in the
Fed project), predicting cut / hold / hike.

Benchmarks:
    Base rate (no model)  training-sample frequencies of cut / hold / hike
    Always hold           accuracy only (it gives no probabilities)

Scores per model: accuracy, log loss, Brier score, share of moves (cut/hike) called,
number of false alarms (predicted a move, actual hold).

Outputs: data/processed/rbi_backtest.csv (per meeting), outputs/backtest_scores.csv
Run:     python src/backtest.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
N_TRAIN = 20  # first complete meetings used only for training (Sim's choice)
CLASSES = [-1, 0, 1]  # cut, hold, hike

MACRO = ["infl_yoy", "gdp_yoy", "chg_6m"]
TEXT = ["stance", "d_stance"]
MARKET = ["spread_3m", "slope"]
MODELS = {
    "Macro only": MACRO,
    "Macro + text": MACRO + TEXT,
    "Market only": MARKET + ["chg_6m"],
    "Macro + market": MACRO + MARKET,
    "Hybrid (macro + text + market)": MACRO + TEXT + MARKET,
}
log = logging.getLogger("backtest")


def make_clf(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def proba(clf, X) -> np.ndarray:
    """Probabilities in CLASSES order even if a class was missing from training."""
    p = clf.predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, c in enumerate(clf.classes_):
        out[:, CLASSES.index(int(c))] = p[:, j]
    return out


def backtest(df: pd.DataFrame) -> pd.DataFrame:
    known = df.dropna(subset=["decision"] + MACRO + TEXT + MARKET).reset_index(drop=True)
    recs = []
    for i in range(N_TRAIN, len(known)):
        train, test = known.iloc[:i], known.iloc[[i]]
        rec = {"meeting": test["meeting"].iloc[0], "actual": int(test["decision"].iloc[0])}
        freq = train["decision"].value_counts(normalize=True)
        rec["Base rate (no model)"] = [float(freq.get(c, 0.0)) for c in CLASSES]
        for name, cols in MODELS.items():
            clf = make_clf().fit(train[cols], train["decision"].astype(int))
            rec[name] = proba(clf, test[cols])[0].tolist()
        recs.append(rec)
    return pd.DataFrame(recs)


def score(bt: pd.DataFrame) -> pd.DataFrame:
    y = bt["actual"].to_numpy()
    rows = []
    for name in [c for c in bt.columns if c not in ("meeting", "actual")]:
        P = np.clip(np.vstack(bt[name].to_numpy()), 1e-6, 1)
        P = P / P.sum(axis=1, keepdims=True)
        pred = np.array(CLASSES)[P.argmax(axis=1)]
        onehot = (y[:, None] == np.array(CLASSES)[None, :]).astype(float)
        moves = y != 0
        rows.append({"model": name, "accuracy": (pred == y).mean(),
                     "log_loss": log_loss(y, P, labels=CLASSES),
                     "brier": ((P - onehot) ** 2).sum(axis=1).mean(),
                     "moves_called": (pred[moves] == y[moves]).mean(),
                     "false_alarms": int(((pred != 0) & (y == 0)).sum())})
    rows.append({"model": "Always hold", "accuracy": (y == 0).mean(), "log_loss": np.nan, "brier": np.nan,
                 "moves_called": 0.0, "false_alarms": 0})
    return pd.DataFrame(rows).set_index("model")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUTPUTS.mkdir(exist_ok=True)
    df = pd.read_csv(PROCESSED / "rbi_features.csv", parse_dates=["meeting"])
    bt = backtest(df)
    bt.to_csv(PROCESSED / "rbi_backtest.csv", index=False)
    s = score(bt)
    s.to_csv(OUTPUTS / "backtest_scores.csv")
    y = bt["actual"].map({-1: "cut", 0: "hold", 1: "hike"})
    log.info("Backtest: %d forecast meetings, %s to %s; actual %s",
             len(bt), bt["meeting"].min().date(), bt["meeting"].max().date(), y.value_counts().to_dict())
    log.info("\n%s", s.round(3).to_string())


if __name__ == "__main__":
    main()
