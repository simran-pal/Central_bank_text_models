"""Meeting-level feature table: one row per MPC meeting, using only information
public before the meeting started.

Information cut-off = meeting end date minus 2 days (MPC meetings last 2-3 days and the
decision is announced on the last day; the start date is not in our data, so this is a
slightly conservative stand-in for it).

Timing rules (same logic as the Fed project):
    CPI          month m counts as known from the 12th of month m+1 (MoSPI releases ~12th)
    GDP          quarter counts as known 5 months after the quarter STARTS, i.e. on the 1st of
                 the third month after the quarter ends (MoSPI releases ~last working day of the
                 second month after the quarter ends)
    market rates average of the last full month before the cut-off
    repo rate    level set at the previous meeting
    stance       latest minutes released before the cut-off (always the previous meeting's
                 minutes, since minutes come out 14 days after a meeting)

Features:
    infl_yoy     CPI inflation, year on year, %
    gdp_yoy      real GDP growth, year on year, %
    chg_6m       change in the repo rate over the previous 6 months, percentage points
    spread_3m    3-month interbank rate minus repo rate (market expects a move?)
    slope        10-year yield minus 3-month rate (medium-term outlook)
    stance       minutes stance index (keyword-filtered version), [-1, 1]
    d_stance     change in stance from the minutes before

Output: data/processed/rbi_features.csv
Run:    python src/build_features.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CUTOFF_DAYS = 2
log = logging.getLogger("build_features")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dec = pd.read_csv(PROCESSED / "rbi_decisions.csv", parse_dates=["meeting_end"]).sort_values("meeting_end")
    macro = pd.read_csv(PROCESSED / "rbi_macro_monthly.csv", parse_dates=["month"]).set_index("month")
    gdp = pd.read_csv(PROCESSED / "rbi_gdp_quarterly.csv", parse_dates=["quarter_start"]).set_index("quarter_start")
    stance = pd.read_csv(PROCESSED / "rbi_minutes_stance.csv", parse_dates=["meeting_end", "minutes_release"])
    stance = stance.sort_values("minutes_release").reset_index(drop=True)
    stance["d_stance"] = stance["stance_filtered"].diff()

    cpi = macro["cpi_yoy"].dropna()
    cpi_known_from = cpi.index + pd.DateOffset(months=1) + pd.Timedelta(days=11)  # 12th of next month
    gdp_yoy = gdp["gdp_yoy"].dropna()
    gdp_known_from = gdp_yoy.index + pd.DateOffset(months=5)

    def repo_before(date: pd.Timestamp) -> float:
        prev = dec[dec["meeting_end"] < date]
        return prev["repo_after"].iloc[-1] if len(prev) else dec["repo_before"].iloc[0]

    rows = []
    for r in dec.itertuples():
        cut = r.meeting_end - pd.Timedelta(days=CUTOFF_DAYS)
        mk_month = (cut.to_period("M") - 1).to_timestamp()  # last full month before the cut-off
        known_stance = stance[stance["minutes_release"] < cut]
        last = known_stance.iloc[-1] if len(known_stance) else None
        cpi_ok, gdp_ok = cpi[cpi_known_from <= cut], gdp_yoy[gdp_known_from <= cut]
        repo = repo_before(r.meeting_end)
        rows.append({
            "meeting_no": r.meeting_no, "meeting": r.meeting_end,
            "decision_bps": r.decision_bps, "decision": r.decision, "label": r.label,
            "repo_before": repo,
            "infl_yoy": cpi_ok.iloc[-1], "cpi_month": cpi_ok.index[-1].strftime("%Y-%m"),
            "gdp_yoy": gdp_ok.iloc[-1], "gdp_quarter_start": gdp_ok.index[-1].strftime("%Y-%m"),
            "chg_6m": repo - repo_before(cut - pd.Timedelta(days=182)),
            # .get: the latest month may not be published yet (then NaN, and the meeting drops out)
            "spread_3m": macro["rate_3m"].get(mk_month, np.nan) - repo,
            "slope": macro["yield_10y"].get(mk_month, np.nan) - macro["rate_3m"].get(mk_month, np.nan),
            "market_month": mk_month.strftime("%Y-%m"),
            "stance": last["stance_filtered"] if last is not None else np.nan,
            "d_stance": last["d_stance"] if last is not None else np.nan,
            "stance_minutes_of": last["meeting_end"].date() if last is not None else None,
        })
    f = pd.DataFrame(rows)
    f.to_csv(PROCESSED / "rbi_features.csv", index=False)
    feats = ["infl_yoy", "gdp_yoy", "chg_6m", "spread_3m", "slope", "stance", "d_stance"]
    log.info("Saved %d meetings; complete feature rows: %d", len(f), f.dropna(subset=feats).shape[0])
    log.info("Missing per feature: %s", f[feats].isna().sum().to_dict())
    log.info("\nTiming spot-check (first and last 3 meetings):\n%s",
             pd.concat([f.head(3), f.tail(3)])[["meeting", "cpi_month", "gdp_quarter_start", "market_month",
                                                 "stance_minutes_of", "label"]].to_string(index=False))
    log.info("\nFeature summary:\n%s", f[feats].describe().round(2).to_string())


if __name__ == "__main__":
    main()
