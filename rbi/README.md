# RBI decision model: MPC minutes + macro + market rates (work in progress)

The Fed design applied to the Reserve Bank of India's Monetary Policy Committee (MPC): a hawkish/dovish stance index from **MPC minutes**, plus Indian **macro data** and **market rates**, used to forecast **cut / hold / hike** at each meeting. Results are summarised in the [main README](../README.md).

**Main notebook: [`rbi_decision_model.ipynb`](rbi_decision_model.ipynb)** ([static HTML](rbi_decision_model.html)). It uses the same nine sections and charts as the Fed notebook: data, stance classifier, stance index, meeting dataset, backtest with bootstrap intervals, ordered probit, cut / hold / hike probabilities per meeting (the RBI version reports probabilities and does not call the next decision), the FX angle, and limitations. It reads the saved outputs below and runs offline in under a minute.

## Pipeline

Run from the `rbi/` folder in this order. Every script skips work that is already cached.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `src/fetch_rbi.py` | Downloads all MPC minutes and resolutions from the rbi.org.in press-release archive (Oct 2016 onwards, ~1 request/s) | `data/raw/`, `data/processed/rbi_documents.csv` |
| 2 | `src/get_wcb_rbi.py` | Downloads the 1,000 hand-labelled RBI sentences (WCB dataset, CC BY-NC-SA 4.0) through the Hugging Face viewer API | `data/raw/wcb_rbi/` |
| 3 | `src/embed_rbi.py` | Embeds every sentence (lowercased, to match the labels) with Qwen3-Embedding-0.6B via LM Studio, using an RBI-specific instruction prefix. ~45 min; the cache is saved every 640 sentences | `llm_results/emb_cache_*.pkl` |
| 4 | `src/train_classifier.py` | Embedding classifier vs bag-of-words on 3 split seeds, McNemar tests. 'Irrelevant' sentences are dropped (3 classes) | `llm_results/heldout_comparison.csv`, `confusion_5768.csv` |
| 5 | `src/build_meetings.py` | One row per meeting, linking each resolution to its minutes | `data/processed/rbi_meetings.csv` |
| 6 | `src/build_decisions.py` | Repo rate decision parsed from each resolution, cross-checked three ways | `data/processed/rbi_decisions.csv` |
| 7 | `src/score_minutes.py` | Stance index per set of minutes (all sentences and keyword-filtered) | `data/processed/rbi_minutes_stance.csv` |
| 8 | `src/fetch_macro.py` | CPI (BIS), 3-month interbank rate, 10-year yield and real GDP (FRED) | `data/processed/rbi_macro_monthly.csv`, `rbi_gdp_quarterly.csv` |
| 9 | `src/build_features.py` | Point-in-time features per meeting | `data/processed/rbi_features.csv` |
| 10 | `src/backtest.py` | Expanding-window backtest of the 5 models | `data/processed/rbi_backtest.csv`, `outputs/backtest_scores.csv` |
| 11 | `src/bootstrap_ci.py` | Bootstrap 95% intervals (iid and block) | `outputs/bootstrap_scores.csv`, `bootstrap_differences.csv` |

**Not shipped:** raw minutes and resolution texts, the labelled sentences (CC BY-NC-SA 4.0), the sentence table and the embedding caches. Steps 1–3 recreate them.

## Sample

- **63 MPC meetings**, Oct 2016 to Dec 2026: 40 holds, 13 cuts, 10 hikes. This includes the off-cycle meetings of Mar 2020, May 2020 and May 2022.
- **62 sets of minutes** scored (the Dec 2026 minutes are due around 18 Dec 2026): 17,912 sentences, 13,498 after the keyword filter.
- **Decisions** are parsed from the resolution text and checked three ways: the action verb, the stated size ("by 25 basis points") and the change in the stated level. All 63 pass.
- **Meeting dates:** 22 resolutions from 2016 to early 2020 have no dates in their titles, so their release date is used as the meeting end date. On the 41 resolutions with dates in the title, the release date equals the meeting's last day in all 41 cases.

## Features and timing rules

Information cut-off: meeting end date minus 2 days.

| Feature | Definition | Known from |
|---|---|---|
| `infl_yoy` | CPI inflation, year on year (BIS) | 12th of the following month |
| `gdp_yoy` | real GDP growth, year on year (FRED) | 5 months after the quarter starts |
| `chg_6m` | change in the repo rate over the previous 6 months | previous meetings |
| `spread_3m` | 3-month interbank rate minus repo rate | previous full month's average |
| `slope` | 10-year yield minus 3-month rate | previous full month's average |
| `stance`, `d_stance` | stance index of the previous meeting's minutes (keyword-filtered) and its change | minutes release (14 days after the meeting) |

No 2-year yield is used: no free, scriptable source was found.

## Choices made

- An RBI-specific instruction prefix for the embeddings, so the Fed classifier is **not** reused. The classifier is trained on RBI labels instead.
- Sentences are lowercased before embedding, because the WCB labelled sentences are lowercase.
- The 'irrelevant' label (61 of 1,000 sentences) is dropped from training and testing.
- Keyword-filtered stance index, for consistency with the Fed project. The unfiltered version correlates 0.987 with it.
- The first 20 complete meetings are used only for training; 40 meetings are forecast.
- Decision models use C = 1, as in the Fed project. The classifier's C is chosen by 5-fold CV from 0.0003 to 1.

## Status and next steps

- **Probabilities for the Feb 2027 meeting** from all five models need the Dec 2026 minutes, Nov–Dec market data and Oct–Dec CPI.
- **Handling COVID-era GDP outliers** (−23% to +23% year on year).
- **More meetings:** the pre-MPC policy reviews (before Oct 2016) could extend the sample, with regime-change caveats.
- **2-year yield** (FBIL / CCIL) if a usable source is found.
