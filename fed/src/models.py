"""Decision models, out-of-sample backtest and the live call."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = [-1, 0, 1]  # cut, hold, hike

MACRO = ["infl_yoy", "unrate", "d_unrate_3m", "chg_6m"]
TEXT = ["stance", "d_stance"]
MARKET = ["spread_3m", "spread_2y"]

MODELS = {
    "Macro only": MACRO,
    "Macro + text": MACRO + TEXT,
    "Market only": MARKET + ["chg_6m"],
    "Macro + market": MACRO + MARKET,
    "Hybrid (macro + text + market)": MACRO + TEXT + MARKET,
}


def make_clf(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def _proba(clf, X) -> np.ndarray:
    """Probabilities in CLASSES order even if a class was missing in training."""
    p = clf.predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, c in enumerate(clf.classes_):
        out[:, CLASSES.index(int(c))] = p[:, j]
    return out


def backtest(df: pd.DataFrame, start: str = "2005-01-01") -> pd.DataFrame:
    """Expanding-window, one-meeting-ahead forecasts.

    For each meeting from `start`, every model is refit on all earlier meetings
    and predicts this one. Nothing from the test meeting or later is used.
    """
    known = df.dropna(subset=["decision"] + MACRO + TEXT + MARKET).reset_index(drop=True)
    recs = []
    for i in known.index[known["meeting"] >= start]:
        train, test = known.iloc[:i], known.iloc[[i]]
        rec = {"meeting": test["meeting"].iloc[0], "actual": int(test["decision"].iloc[0])}
        # climatology baseline: training-sample frequencies of cut / hold / hike
        freq = train["decision"].value_counts(normalize=True)
        rec["Base rate (no model)"] = [float(freq.get(c, 0.0)) for c in CLASSES]
        for name, cols in MODELS.items():
            clf = make_clf().fit(train[cols], train["decision"].astype(int))
            rec[name] = _proba(clf, test[cols])[0].tolist()
        recs.append(rec)
    return pd.DataFrame(recs)


def score_backtest(bt: pd.DataFrame) -> pd.DataFrame:
    y = bt["actual"].to_numpy()
    rows = []
    for name in [c for c in bt.columns if c not in ("meeting", "actual")]:
        P = np.clip(np.vstack(bt[name].to_numpy()), 1e-6, 1)
        P = P / P.sum(axis=1, keepdims=True)
        pred = np.array(CLASSES)[P.argmax(axis=1)]
        onehot = (y[:, None] == np.array(CLASSES)[None, :]).astype(float)
        moves = y != 0
        rows.append({
            "model": name,
            "accuracy": (pred == y).mean(),
            "log_loss": log_loss(y, P, labels=CLASSES),
            "brier": ((P - onehot) ** 2).sum(axis=1).mean(),
            "moves_called": (pred[moves] == y[moves]).mean(),
            "false_alarms": ((pred != 0) & (y == 0)).sum(),
        })
    return pd.DataFrame(rows).set_index("model")


def live_call(df: pd.DataFrame, meeting: str) -> pd.DataFrame:
    """Fit every model on all completed meetings and predict `meeting`."""
    known = df.dropna(subset=["decision"] + MACRO + TEXT + MARKET)
    target = df[df["meeting"] == pd.Timestamp(meeting)]
    out = {}
    for name, cols in MODELS.items():
        clf = make_clf().fit(known[cols], known["decision"].astype(int))
        out[name] = _proba(clf, target[cols])[0]
    return pd.DataFrame(out, index=["P(cut)", "P(hold)", "P(hike)"]).T


def ordered_probit(df: pd.DataFrame, cols: list[str]):
    """Full-sample ordered probit on standardised features (for interpretation, not forecasting)."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    d = df.dropna(subset=["decision"] + cols)
    X = (d[cols] - d[cols].mean()) / d[cols].std()
    y = pd.Categorical(d["decision"].astype(int), categories=CLASSES, ordered=True)
    res = OrderedModel(y, X, distr="probit").fit(method="bfgs", disp=False, maxiter=2000)
    return res
