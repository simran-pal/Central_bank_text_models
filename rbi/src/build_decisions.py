"""Repo rate decision at each MPC meeting, parsed from the resolution text.

Every resolution states the decision in one sentence of the form
    "... decided to: reduce / increase / keep the policy repo rate under the LAF
     by 25 basis points (bps) from 6.5 per cent to 6.25 per cent"  or  "... unchanged at 6.50 per cent".

Three independent readings are cross-checked for every meeting:
  1. the action verb (reduce / increase / keep),
  2. the stated size ("by 25 basis points" / "by 40 bps"), if any,
  3. the change in the stated new level versus the previous meeting's level.
Any disagreement is printed and the row is flagged (check_ok = False).

Output: data/processed/rbi_decisions.csv  (merged onto rbi_meetings.csv)
Run:    python src/build_decisions.py
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
log = logging.getLogger("build_decisions")

ACTION_RE = re.compile(r"\b(reduce|cut|lower|increase|raise|hike|keep|retain|maintain)\w*\s+the\s+policy\s+repo\s+rate",
                       re.I)
SIZE_RE = re.compile(r"by\s+(\d+)\s*(?:basis\s+points|bps)", re.I)
LEVEL_RE = re.compile(r"(?:to|at)\s+(\d+(?:\.\d+)?)\s*per\s*cent", re.I)
FROM_RE = re.compile(r"from\s+(\d+(?:\.\d+)?)\s*per\s*cent", re.I)
DIRECTION = {"reduce": -1, "cut": -1, "lower": -1, "increase": 1, "raise": 1, "hike": 1,
             "keep": 0, "retain": 0, "maintain": 0}


def parse_resolution(text: str) -> dict:
    text = re.sub(r"\s+", " ", text)
    m = ACTION_RE.search(text)
    if not m:
        return {"action": None}
    # the decision clause: from the action verb up to the end of that sentence
    clause = text[m.start():].split("; ")[0]
    clause = re.split(r"(?<=per cent)\.", clause)[0]
    size = SIZE_RE.search(clause)
    level = LEVEL_RE.search(clause)
    prev = FROM_RE.search(clause)
    return {"action": m.group(1).lower(),
            "stated_bps": int(size.group(1)) if size else None,
            "repo_after": float(level.group(1)) if level else None,
            "stated_from": float(prev.group(1)) if prev else None,
            "decision_text": clause[:300]}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meetings = pd.read_csv(PROCESSED / "rbi_meetings.csv", parse_dates=["meeting_end", "minutes_release"])
    rows = [parse_resolution((RAW / "resolutions" / f"{p}.txt").read_text(encoding="utf-8"))
            for p in meetings["resolution_prid"]]
    d = pd.concat([meetings, pd.DataFrame(rows)], axis=1)

    # level before each meeting = previous meeting's level; the first meeting states its starting level
    d["repo_before"] = d["repo_after"].shift(1)
    d.loc[0, "repo_before"] = d.loc[0, "stated_from"]
    d["decision_bps"] = ((d["repo_after"] - d["repo_before"]) * 100).round().astype("Int64")
    d["decision"] = d["decision_bps"].map(lambda x: 0 if x == 0 else (1 if x > 0 else -1)).astype("Int64")
    d["label"] = d["decision"].map({-1: "cut", 0: "hold", 1: "hike"})

    # cross-checks
    verb_dir = d["action"].map(DIRECTION)
    ok_verb = verb_dir == d["decision"]
    ok_size = d["stated_bps"].isna() | (d["stated_bps"] == d["decision_bps"].abs())
    ok_from = d["stated_from"].isna() | (d["stated_from"] == d["repo_before"])
    d["check_ok"] = ok_verb & ok_size & ok_from & d["repo_after"].notna()
    bad = d[~d["check_ok"]]
    if len(bad):
        log.info("CHECK FAILED for %d meetings:\n%s", len(bad), bad[[
            "meeting_end", "action", "stated_bps", "stated_from", "repo_before", "repo_after", "decision_text"]].to_string())

    d.to_csv(PROCESSED / "rbi_decisions.csv", index=False)
    log.info("Saved %d meetings; all checks passed: %s", len(d), d["check_ok"].all())
    log.info("Decisions: %s", d["label"].value_counts().to_dict())
    log.info("\n%s", d[["meeting_end", "label", "decision_bps", "repo_before", "repo_after"]].to_string(index=False))


if __name__ == "__main__":
    main()
