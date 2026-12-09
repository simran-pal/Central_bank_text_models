"""Download RBI Monetary Policy Committee minutes and resolutions (Oct 2016 onwards).

Source: the RBI press-release archive (rbi.org.in), which filters by year through
an ASP.NET form post (hdnYear / hdnMonth=0 means the whole year).

Outputs (idempotent: pages already on disk are not downloaded again):
    data/raw/html/<prid>.html             raw page, cached
    data/raw/minutes/<prid>.txt           extracted text of each set of minutes
    data/raw/resolutions/<prid>.txt       extracted text of each resolution
    data/processed/rbi_documents.csv      one row per document with dates and URL

Run:  python src/fetch_rbi.py
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
INDEX_URL = "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx"
HEADERS = {"User-Agent": "Mozilla/5.0 (research script)"}
YEARS = range(2016, 2027)  # the statutory MPC first met in October 2016
PAUSE_S = 1.0  # be polite: about one request per second

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

log = logging.getLogger("fetch_rbi")


def classify(title: str) -> str | None:
    """Return 'minutes', 'resolution' or None (schedules, rescheduling notices, etc.)."""
    if re.search(r"^Minutes of the Monetary Policy Committee", title, re.I):
        return "minutes"
    if re.search(r"Resolution of the Monetary Policy Committee", title, re.I):
        return "resolution"
    return None


def list_year(session: requests.Session, year: int) -> list[dict]:
    """All MPC minutes / resolutions listed in the archive for one year."""
    first = BeautifulSoup(session.get(INDEX_URL, timeout=60).content, "html.parser")
    form = {i["name"]: i.get("value", "") for i in first.find_all("input") if i.get("name")}
    form.update({"hdnYear": str(year), "hdnMonth": "0", "__EVENTTARGET": "", "__EVENTARGUMENT": ""})
    time.sleep(PAUSE_S)
    page = BeautifulSoup(session.post(INDEX_URL, data=form, timeout=60).content, "html.parser")
    rows = []
    for a in page.find_all("a", href=True):
        m = re.search(r"prid=(\d+)", a["href"])
        title = a.get_text(" ", strip=True)
        if m and classify(title):
            rows.append({"prid": int(m.group(1)), "doc_type": classify(title), "list_title": title})
    return rows


def meeting_end(title: str) -> pd.Timestamp | None:
    """Last day of the meeting from titles like 'December 3 to 5, 2025' or
    'September 29, 30 and October 1, 2025': last month name, last day before the year."""
    m = re.search(r"(\d{1,2})\s*,\s*(\d{4})\s*$", title.strip(" ."))
    months = [mo for mo in MONTHS if mo in title]
    if not m or not months:
        return None
    last_month = max(months, key=title.rfind)
    return pd.Timestamp(datetime.strptime(f"{last_month} {m.group(1)} {m.group(2)}", "%B %d %Y"))


def fetch_page(session: requests.Session, prid: int) -> bytes:
    """Cached download of one press-release page."""
    f = RAW / "html" / f"{prid}.html"
    if f.exists():
        return f.read_bytes()
    r = session.get(INDEX_URL, params={"prid": prid}, timeout=60)
    r.raise_for_status()
    f.write_bytes(r.content)
    time.sleep(PAUSE_S)
    return r.content


def parse_page(content: bytes) -> dict:
    """Release date, full title and body text. The first 'tablebg' block holds all three."""
    s = BeautifulSoup(content, "html.parser")  # bs4 reads the page's declared charset
    block = s.find(class_="tablebg")
    headers = [h.get_text(" ", strip=True) for h in s.find_all(class_="tableheader")]
    date_txt = next((h for h in headers if h.startswith("Date")), "")
    title = next((h for h in headers if "Monetary Policy" in h), "")
    body = block.find(class_="tablecontent1") if block else None
    text = (body or block).get_text("\n", strip=True) if (body or block) else ""
    release = pd.to_datetime(date_txt.replace("Date :", "").strip(), format="%b %d, %Y", errors="coerce")
    return {"release_date": release, "title": title, "text": text}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for d in ("html", "minutes", "resolutions"):
        (RAW / d).mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(HEADERS)

    listed = []
    for y in YEARS:
        rows = list_year(session, y)
        log.info("%d: %d minutes, %d resolutions listed", y,
                 sum(r["doc_type"] == "minutes" for r in rows), sum(r["doc_type"] == "resolution" for r in rows))
        listed += rows
    docs = pd.DataFrame(listed).drop_duplicates("prid").sort_values("prid").reset_index(drop=True)

    out, failed = [], []
    for r in docs.itertuples():
        try:
            p = parse_page(fetch_page(session, r.prid))
        except requests.RequestException as e:
            failed.append(r.prid)
            log.warning("prid %d: download failed (%s)", r.prid, type(e).__name__)
            continue
        title = p["title"] or r.list_title
        folder = "minutes" if r.doc_type == "minutes" else "resolutions"
        (RAW / folder / f"{r.prid}.txt").write_text(p["text"], encoding="utf-8")
        out.append({"prid": r.prid, "doc_type": r.doc_type, "title": title,
                    "meeting_end": meeting_end(title), "release_date": p["release_date"],
                    "n_chars": len(p["text"]), "url": f"{INDEX_URL}?prid={r.prid}"})

    table = pd.DataFrame(out).sort_values(["meeting_end", "doc_type"])
    table.to_csv(PROCESSED / "rbi_documents.csv", index=False)
    log.info("\nSaved %d documents (%d minutes, %d resolutions); %d failed downloads %s",
             len(table), (table.doc_type == "minutes").sum(), (table.doc_type == "resolution").sum(),
             len(failed), failed)
    bad = table[table["meeting_end"].isna() | table["release_date"].isna() | (table["n_chars"] < 2000)]
    if len(bad):
        log.info("Check these (missing date or very short text):\n%s", bad.to_string(index=False))


if __name__ == "__main__":
    main()
