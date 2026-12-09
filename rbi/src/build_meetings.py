"""One row per MPC meeting, linking its resolution and its minutes.

Resolutions from 2016 to early 2020 have titles without meeting dates
("Fourth Bi-monthly Monetary Policy Statement, 2016-17 ..."). For those, the meeting
end date is set to the resolution's release date. This was checked on the 41
resolutions whose titles do give the dates: all 41 were released on the meeting's
last day.

Output: data/processed/rbi_meetings.csv
Run:    python src/build_meetings.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
log = logging.getLogger("build_meetings")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    d = pd.read_csv(PROCESSED / "rbi_documents.csv", parse_dates=["meeting_end", "release_date"])

    res = d[d["doc_type"] == "resolution"].copy()
    filled = res["meeting_end"].isna()
    res.loc[filled, "meeting_end"] = res.loc[filled, "release_date"]
    log.info("Resolutions: %d, meeting date filled from release date for %d", len(res), filled.sum())

    mins = d[d["doc_type"] == "minutes"]
    m = res[["meeting_end", "prid", "url"]].rename(columns={"prid": "resolution_prid", "url": "resolution_url"}).merge(
        mins[["meeting_end", "prid", "release_date", "url"]].rename(
            columns={"prid": "minutes_prid", "release_date": "minutes_release", "url": "minutes_url"}),
        on="meeting_end", how="outer", indicator=True)

    unmatched = m[m["_merge"] != "both"]
    if len(unmatched):
        log.info("Meetings without both documents:\n%s",
                 unmatched[["meeting_end", "resolution_prid", "minutes_prid", "_merge"]].to_string(index=False))
    m = m.drop(columns="_merge").sort_values("meeting_end").reset_index(drop=True)
    m.insert(0, "meeting_no", range(1, len(m) + 1))
    m.to_csv(PROCESSED / "rbi_meetings.csv", index=False)
    log.info("Saved %d meetings, %s to %s", len(m), m["meeting_end"].min().date(), m["meeting_end"].max().date())


if __name__ == "__main__":
    main()
