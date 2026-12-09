# Fed decision model: FOMC text + macro + market pricing

A proof of concept that estimates the probability of a **cut, hold or hike** at each FOMC meeting by combining:

1. a **stance index** built from FOMC minutes with a hawkish/dovish sentence classifier,
2. **macro data** (CPI inflation, unemployment and its 3-month change, 6-month policy momentum),
3. **market pricing** (3-month T-bill and 2-year Treasury yields relative to the policy rate).

It includes an out-of-sample backtest (175 meetings, 2005 to Oct 2026), a live call for the **8–9 December 2026** meeting, and an **embedding upgrade** of the sentence classifier. Results are summarised in the [main README](../README.md).

## Run it

```bash
pip install -r ../requirements.txt
python get_tdw_data.py                          # downloads the CC BY-NC inputs into data/raw/ (not shipped)
jupyter notebook fed_decision_model.ipynb       # v1, bag-of-words model; or open fed_decision_model.html to just read it
```

**Main notebook: [`fed_decision_model_v2.ipynb`](fed_decision_model_v2.ipynb)** ([static HTML](fed_decision_model_v2.html)). It has the same nine sections and charts as v1, with the embedding stance classifier. It reads the embedding results saved in `llm_results/` and runs offline in under a minute; it needs neither LM Studio nor the downloaded inputs.

The embedding upgrade needs an LM Studio server with `text-embedding-qwen3-embedding-0.6b` loaded:

```bash
python embedding_classifier.py                       # held-out test on split 5768
python embedding_classifier.py --step all            # + score all minutes, rerun backtest and live call
```

or run `embedding_classifier.ipynb`, a thin notebook over the same functions. Scoring all ~36,000 sentences takes about 1.5 hours on a GTX 1650 Ti; the embeddings are cached in `llm_results/`.

## Structure

```
fed_decision_model_v2.ipynb main notebook, embedding stance classifier (executed, with outputs)
fed_decision_model_v2.html same notebook as a static page
fed_decision_model.ipynb   v1 notebook, bag-of-words stance classifier (executed, with outputs)
fed_decision_model.html    v1 as a static page
embedding_classifier.py    embedding upgrade of the sentence classifier (writes only to llm_results/)
embedding_classifier.ipynb thin notebook running the upgrade step by step (executed, with outputs)
get_tdw_data.py            downloads the non-commercial inputs from the Trillion Dollar Words repository
src/stance.py              bag-of-words sentence classifier, export to JSON, document scoring
src/data.py                meeting-level dataset with point-in-time features
src/models.py              models, expanding-window backtest, live call, ordered probit
data/raw/                  public inputs shipped here; non-commercial inputs downloaded by get_tdw_data.py
data/processed/            exported bag-of-words classifier, meeting datasets (v1 and embeddings)
llm_results/               embedding upgrade results (CSV)
outputs/                   charts (v2_*.png from the v2 notebook)
```

## Data

| File | Source | In this repo? |
|---|---|---|
| `lab-manual-combine-*.xlsx`, `splits/` | Labelled sentences from *Trillion Dollar Words* (Shah, Paturi & Chava, ACL 2023), CC BY-NC 4.0 | no, `get_tdw_data.py` |
| `minutes/*.txt`, `master_mm_final_Oct_2024.xlsx` | FOMC minutes text 1996 to Sep 2024 and meeting / release dates, same repository and licence | no, `get_tdw_data.py` |
| `recent_minutes_scores.csv` | Minutes Nov 2024 to Oct 2026, fetched from federalreserve.gov and scored with the exported model (`data/processed/stance_model.json`). The Sep 2024 minutes give identical scores in both pipelines. | yes |
| `fomc_meetings_2024_2026.csv` | federalreserve.gov FOMC calendar | yes |
| `fed_rate_changes.csv` | federalreserve.gov Open Market Operations pages (current and archive) | yes |
| `fred_monthly_chunks.txt` | FRED `CPIAUCSL`, `UNRATE`, `TB3MS`, `GS2`, monthly, Jan 1995 to Nov 2026 | yes |

The downloaded files were checked to be byte-identical to the ones the results were produced with.

Point-in-time rules: CPI uses the latest month released by the 13th, unemployment by the 8th, yields are the previous month's average, and minutes are matched on **release date** (before 2005 they came out after the next meeting). The Oct 2025 CPI and unemployment prints were never published (US government shutdown) and are interpolated.

## Embedding upgrade

`embedding_classifier.py` replaces the bag-of-words sentence classifier with Qwen3-Embedding-0.6B embeddings plus a logistic regression (C chosen by 5-fold CV on the training split only). The instruction prefix asks the model to focus on monetary policy stance. Only the stance index changes; the decision models, features and timing rules are untouched.

| Result | File |
|---|---|
| Held-out accuracy on the three splits | `llm_results/heldout_comparison_all_splits.csv` |
| Paired McNemar tests | `llm_results/mcnemar_by_split.csv` |
| Embedding stance index per set of minutes | `llm_results/minutes_stance_embeddings.csv` |
| Backtest: bag-of-words vs embedding stance | `llm_results/backtest_comparison.csv` |
| Live call: bag-of-words vs embedding stance | `llm_results/live_call_comparison.csv` |

## Changes from the original proof of concept

- `src/data.py` reads text files with an explicit `encoding="utf-8"`. Without it, Windows (default cp1252) cannot read 5 of the minutes files. Results are unchanged; the original runs used UTF-8.
- The CC BY-NC inputs are downloaded by `get_tdw_data.py` instead of being shipped.

## Limitations and next steps

- The bag-of-words classifier reaches 59% three-class accuracy and the embedding classifier 63–68% (chance 33%). The paper's fine-tuned RoBERTa-large reaches about 0.71 F1.
- The sentence labels span the whole sample, so the classifiers (unlike the decision models) are not strictly out-of-sample.
- Monthly-average yields understate what markets knew on the day; daily futures/OIS-implied probabilities are the proper benchmark.
- Next steps: macro surprises against the Fed's own projections, a text-surprise measure, statements and speeches between meetings.
