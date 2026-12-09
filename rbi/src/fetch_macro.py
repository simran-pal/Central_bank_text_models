"""Indian macro and market data, from free sources that need no API key.

    cpi_index, cpi_yoy  BIS long CPI series (WS_LONG_CPI), India, monthly.
                        Headline CPI; matches MoSPI's published inflation to within a few
                        tenths of a point (BIS computes year-on-year from the index, and
                        uses revised rather than first-release figures).
    rate_3m             FRED INDIR3TIB01STM: 3-month interbank rate, monthly average (OECD).
    yield_10y           FRED INDIRLTLT01STM: 10-year government bond yield, monthly (OECD).
    gdp_real            FRED NGDPRNSAXDCINQ: real GDP, quarterly, not seasonally adjusted,
                        so growth is taken year on year (same quarter a year earlier).

No 2-year yield: no free, scriptable source was found (Sim's decision to go without it).
These are revised (final) figures, not the real-time values the MPC saw: a small
hindsight effect to note in the README.

Outputs:
    data/raw/macro/*.csv                 raw downloads (cached: delete a file to refresh it)
    data/processed/rbi_macro_monthly.csv one row per month
    data/processed/rbi_gdp_quarterly.csv one row per quarter, with year-on-year growth
Run:  python src/fetch_macro.py
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "macro"
PROCESSED = ROOT / "data" / "processed"

BIS_URL = "https://stats.bis.org/api/v1/data/WS_LONG_CPI/{key}?format=csv"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={key}"
SOURCES = {  # name: (url template, series key)
    "cpi_index": (BIS_URL, "M.IN.628"),  # 628 = index
    "cpi_yoy": (BIS_URL, "M.IN.771"),    # 771 = year-on-year change, per cent
    "rate_3m": (FRED_URL, "INDIR3TIB01STM"),
    "yield_10y": (FRED_URL, "INDIRLTLT01STM"),
    "gdp_real": (FRED_URL, "NGDPRNSAXDCINQ"),
}
log = logging.getLogger("fetch_macro")


def download(name: str) -> pd.Series:
    """Cached download; returns a series indexed by period start date."""
    url, key = SOURCES[name]
    f = RAW / f"{name}.csv"
    if not f.exists():
        # FRED leaves requests with an unfamiliar User-Agent hanging; a generic browser-style one works
        r = requests.get(url.format(key=key), timeout=60, headers={"User-Agent": "Mozilla/5.0 (research script)"})
        r.raise_for_status()
        f.write_bytes(r.content)
    df = pd.read_csv(io.BytesIO(f.read_bytes()))
    if "TIME_PERIOD" in df.columns:  # BIS layout
        s = pd.Series(df["OBS_VALUE"].values, index=pd.to_datetime(df["TIME_PERIOD"]))
    else:  # FRED layout: first column is the date, second the value ('.' = missing)
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]))
    s = s.dropna().sort_index()
    log.info("%-10s %-16s %s to %s (%d obs)", name, key, s.index.min().date(), s.index.max().date(), len(s))
    return s.rename(name)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    series = {name: download(name) for name in SOURCES}

    monthly = pd.concat([series[k] for k in ("cpi_index", "cpi_yoy", "rate_3m", "yield_10y")], axis=1)
    monthly = monthly[monthly.index >= "2012-01-01"]
    monthly.index.name = "month"
    monthly.to_csv(PROCESSED / "rbi_macro_monthly.csv")

    gdp = series["gdp_real"].to_frame()
    gdp["gdp_yoy"] = 100 * (gdp["gdp_real"] / gdp["gdp_real"].shift(4) - 1)
    gdp.index.name = "quarter_start"
    gdp.to_csv(PROCESSED / "rbi_gdp_quarterly.csv")

    log.info("\nMonthly table %s to %s; missing values per column:\n%s",
             monthly.index.min().date(), monthly.index.max().date(), monthly.isna().sum().to_string())
    log.info("\nLast 4 months:\n%s", monthly.tail(4).round(2).to_string())
    log.info("\nLast 4 quarters of GDP growth (year on year, %%):\n%s", gdp["gdp_yoy"].tail(4).round(2).to_string())


if __name__ == "__main__":
    main()
