"""Build the meeting-level dataset: one row per scheduled FOMC meeting.

Every feature uses only information that was public before the meeting started:
- CPI is released around the 13th of the following month,
- unemployment around the first Friday of the following month,
- T-bill / 2-year yields are monthly averages of the previous full month,
- minutes are matched on their release date, not on the meeting they describe
  (before 2005 minutes came out after the next meeting, so this matters).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import stance as st

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------
def load_fred() -> pd.DataFrame:
    """Monthly FRED series pulled from fredgraph.csv (CPIAUCSL, UNRATE, TB3MS, GS2), 1995-01 onwards."""
    rows = []
    for line in (RAW / "fred_monthly_chunks.txt").read_text(encoding="utf-8").strip().splitlines():
        start, body = line.split("|")
        for i, rec in enumerate(body.split(";")):
            rows.append([int(start) + i] + [float(x) if x else np.nan for x in rec.split(",")])
    df = pd.DataFrame(rows, columns=["i", "cpi", "unrate", "tb3m", "gs2"]).sort_values("i")
    assert (df["i"].diff().dropna() == 1).all(), "gap in FRED rows"
    df.index = pd.period_range("1995-01", periods=len(df), freq="M")
    df = df.drop(columns="i")
    # Oct-2025 CPI and unemployment were never published (US government shutdown):
    # fill by linear interpolation between Sep and Nov 2025.
    df[["cpi", "unrate"]] = df[["cpi", "unrate"]].interpolate(limit_area="inside")
    return df


def load_rate_changes() -> pd.DataFrame:
    ch = pd.read_csv(RAW / "fed_rate_changes.csv", parse_dates=["effective_date"])

    def mid(level: str) -> float:
        if "-" in str(level):
            lo, hi = str(level).split("-")
            return (float(lo) + float(hi)) / 2
        return float(level)

    ch["level_mid"] = ch["level"].map(mid)
    return ch


def load_meetings() -> pd.DataFrame:
    """Scheduled meetings 1996-2026 with minutes file id and minutes release date."""
    m = pd.read_excel(RAW / "master_mm_final_Oct_2024.xlsx")
    # one row spans two months, e.g. "April/May/30/2013" (start) and "April/May/1/2013" (end)
    m["StartDate"] = m["StartDate"].str.replace(r"^(\w+)/\w+/(\d+/\d{4})$", r"\1/\2", regex=True)
    m["EndDate"] = m["EndDate"].str.replace(r"^\w+/(\w+)/(\d+/\d{4})$", r"\1/\2", regex=True)
    m["start"] = pd.to_datetime(m["StartDate"], format="mixed")
    m["end"] = pd.to_datetime(m["EndDate"], format="mixed")
    m["minutes_release"] = pd.to_datetime(m["ReleaseDate"])
    m["minutes_id"] = m["Url"].str.extract(r"(\d{8})")[0]
    m = m[["start", "end", "minutes_release", "minutes_id"]]

    new = pd.read_csv(RAW / "fomc_meetings_2024_2026.csv", parse_dates=["start_date", "end_date", "minutes_release"])
    new = new.rename(columns={"start_date": "start", "end_date": "end"})
    new["minutes_id"] = new["end"].dt.strftime("%Y%m%d")
    out = pd.concat([m, new[new["start"] > m["start"].max()]], ignore_index=True)
    return out.sort_values("start").reset_index(drop=True)


# --------------------------------------------------------------------------
# Stance index for every set of minutes
# --------------------------------------------------------------------------
def minutes_stance(model: dict, meetings: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for _, r in meetings.iterrows():
        f = RAW / "minutes" / f"{r.minutes_id}.txt"
        if f.exists():
            # explicit utf-8: on Windows the default (cp1252) cannot read 5 of the minutes files
            s = st.score_document(model, f.read_text(encoding="utf-8"))
            recs.append({"minutes_id": r.minutes_id, **s, "source": "repo text, scored in Python"})
    df = pd.DataFrame(recs)
    recent = pd.read_csv(RAW / "recent_minutes_scores.csv", dtype={"meeting_date": str})
    recent = recent.rename(columns={"meeting_date": "minutes_id"})
    recent = recent[~recent["minutes_id"].isin(df["minutes_id"])]
    recent["source"] = "fetched from federalreserve.gov, scored with the same model"
    return pd.concat([df, recent[df.columns]], ignore_index=True)


# --------------------------------------------------------------------------
# Feature table
# --------------------------------------------------------------------------
def _month_before(d: pd.Timestamp, release_day: int) -> pd.Period:
    """Latest month whose data had been released by date d."""
    lag = 1 if d.day >= release_day else 2
    return d.to_period("M") - lag


def build_dataset(model: dict, as_of: str = "2026-12-08") -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    fred = load_fred()
    ch = load_rate_changes()
    meetings = load_meetings()
    stance_df = minutes_stance(model, meetings).merge(meetings[["minutes_id", "minutes_release"]], on="minutes_id")
    stance_df = stance_df.sort_values("minutes_release").reset_index(drop=True)
    stance_df["d_stance"] = stance_df["stance"].diff()

    def target_before(d: pd.Timestamp) -> float:
        prev = ch[ch["effective_date"] < d]
        return prev["level_mid"].iloc[-1] if len(prev) else 5.50  # 5.50% set Dec-1995

    def val(month: pd.Period, col: str) -> float:
        return fred[col].get(month, np.nan)

    rows = []
    for _, m in meetings.iterrows():
        s, e = m["start"], m["end"]
        move = ch[(ch["effective_date"] >= e) & (ch["effective_date"] <= e + pd.Timedelta(days=2))]
        bps = int(move["change_bps"].sum()) if len(move) else 0

        cpi_m = _month_before(s, 13)
        un_m = _month_before(s, 8)
        mk_m = s.to_period("M") - 1
        tgt = target_before(s)

        known = stance_df[stance_df["minutes_release"] < s]
        last = known.iloc[-1] if len(known) else None

        rows.append({
            "meeting": e.normalize(),
            "decision_bps": bps,
            "decision": int(np.sign(bps)),
            "target_before": tgt,
            "infl_yoy": 100 * (val(cpi_m, "cpi") / val(cpi_m - 12, "cpi") - 1),
            "unrate": val(un_m, "unrate"),
            "d_unrate_3m": val(un_m, "unrate") - val(un_m - 3, "unrate"),
            "chg_6m": tgt - target_before(s - pd.Timedelta(days=182)),
            "spread_3m": val(mk_m, "tb3m") - tgt,
            "spread_2y": val(mk_m, "gs2") - tgt,
            "stance": last["stance"] if last is not None else np.nan,
            "d_stance": last["d_stance"] if last is not None else np.nan,
            "stance_minutes": last["minutes_id"] if last is not None else None,
        })
    df = pd.DataFrame(rows)
    # meetings that have not finished yet have no known decision
    pending = df["meeting"] > as_of
    df["decision_bps"] = df["decision_bps"].astype(float)
    df.loc[pending, ["decision_bps", "decision"]] = np.nan
    df["label"] = df["decision"].map({-1: "cut", 0: "hold", 1: "hike"})
    return df
