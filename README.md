# Central Bank Text Models: predicting rate decisions from what central banks write

> **Status: work in progress.** Two proof-of-concept projects that share one idea: read a central bank's own minutes, turn them into a hawkish/dovish **stance index**, and test whether that index helps forecast the next **cut / hold / hike** decision alongside macro data and market rates.

| Project | Central bank | Meetings forecast | Main notebook |
|---|---|---|---|
| Fed decision model | US Federal Reserve (FOMC) | 175 (2005 to Oct 2026) | [`fed/fed_decision_model_v2.ipynb`](fed/fed_decision_model_v2.ipynb) ([static HTML](fed/fed_decision_model_v2.html)) |
| RBI decision model | Reserve Bank of India (MPC) | 40 (May 2020 to Oct 2026) | [`rbi/rbi_decision_model.ipynb`](rbi/rbi_decision_model.ipynb) ([static HTML](rbi/rbi_decision_model.html)) |

Both projects use the same design, the same models and the same test metrics, so the results can be compared directly. Both notebooks follow the same nine sections: 1 Data · 2 Stance classifier · 3 Stance index · 4 Meeting dataset · 5 Out-of-sample backtest · 6 What drives decisions · 7 Live call (Fed) / cut-hold-hike probabilities (RBI) · 8 FX risk angle · 9 Limitations and next steps. They run offline in under a minute from the saved outputs. The original bag-of-words Fed notebook is kept as [`fed/fed_decision_model.ipynb`](fed/fed_decision_model.ipynb) (v1).

## Method

```mermaid
flowchart LR
    A["Minutes text<br/>FOMC / RBI MPC"] --> B["Split into sentences"]
    B --> C["Qwen3-Embedding-0.6B<br/>local, via LM Studio"]
    L["Hand-labelled sentences<br/>hawkish / dovish / neutral"] --> D
    C --> D["Logistic regression<br/>sentence classifier"]
    D --> E["Stance index per minutes<br/>mean of P(hawkish) − P(dovish)"]
    M["Macro data<br/>inflation, activity"] --> F
    K["Market rates<br/>short rate, yield curve"] --> F
    E --> F["Decision models<br/>multinomial logistic regression"]
    F --> G["Expanding-window backtest<br/>cut / hold / hike probabilities"]
```

1. **Sentence classifier.** Each sentence of the minutes is embedded with Qwen3-Embedding-0.6B (run locally). A logistic regression trained on hand-labelled sentences predicts dovish / hawkish / neutral. The baseline is a bag-of-words (word 1–2 gram) logistic regression on the same labels.
2. **Stance index.** For each set of minutes: the mean over policy sentences of P(hawkish) − P(dovish), in [−1, 1].
3. **Decision models.** Five multinomial logistic regressions (macro only, macro + text, market only, macro + market, hybrid). Each meeting uses only information published before it, including the minutes of the previous meeting (matched on release date).
4. **Backtest.** Expanding window: every model is refitted on all earlier meetings and predicts the next one. The scores are accuracy, log loss, Brier score, the share of actual moves (cuts and hikes) called, and false alarms (a move predicted when the bank held).

## Results

### 1. Sentence classifier: embeddings vs bag-of-words (held-out test sentences)

| Split seed | Fed: bag-of-words | Fed: embeddings | RBI: bag-of-words | RBI: embeddings |
|---|---|---|---|---|
| 5768 | 58.8% | **62.8%** | 57.7% | **66.9%** |
| 78516 | 58.6% | **68.1%** | 47.9% | **66.2%** |
| 944601 | 56.3% | **63.0%** | 58.0% | **68.5%** |
| Test sentences per split | 476 | 476 | 142 | 142 (143) |

Three-class accuracy; chance is about 33%. The embedding classifier beats bag-of-words on every split. Paired exact McNemar tests (same test sentences, both models):

| Split seed | Fed p-value | RBI p-value |
|---|---|---|
| 5768 | 0.151 | 0.105 |
| 78516 | 0.0006 | 0.0004 |
| 944601 | 0.012 | 0.028 |

The gain is significant on two of three splits for both banks. The three splits are re-draws of the same labelled pool, so they are not independent tests.

| Fed | RBI |
|---|---|
| ![Fed classifier accuracy by split](fed/outputs/v2_classifier.png) | ![RBI classifier accuracy by split](rbi/outputs/classifier.png) |

**The stance indices track the policy cycles:**

![Fed stance index, embedding vs bag-of-words, against the Fed funds target](fed/outputs/v2_stance_index.png)

![RBI stance index against the repo rate](rbi/outputs/stance_index.png)

### 2. Fed: decision backtest (175 meetings, Feb 2005 to Oct 2026; 124 holds, 33 hikes, 18 cuts)

Original models with the bag-of-words stance index (from `fed/fed_decision_model.ipynb`):

| Model | Out-of-sample accuracy | Log loss | Brier | Actual moves called | False alarms |
|---|---|---|---|---|---|
| Base rate (no model) | 70.9% | 0.806 | 0.458 | 0% | 0 |
| Macro only | 76.6% | 0.515 | 0.313 | 53% | 17 |
| Macro + text | 77.1% | 0.512 | 0.310 | 53% | 16 |
| Market only | **85.1%** | **0.385** | 0.234 | 63% | **7** |
| Macro + market | 83.4% | 0.428 | 0.262 | 71% | 14 |
| **Hybrid (macro + text + market)** | 84.0% | 0.405 | **0.232** | **75%** | 15 |

Replacing the bag-of-words stance index with the embedding stance index (only the two text models change):

| Stance index | Model | Out-of-sample accuracy | Log loss | Brier | Actual moves called | False alarms |
|---|---|---|---|---|---|---|
| bag-of-words | Macro + text | 77.1% | 0.512 | 0.310 | 53% | 16 |
| **embeddings** | Macro + text | **78.9%** | **0.494** | **0.299** | **55%** | **14** |
| bag-of-words | Hybrid | 84.0% | 0.405 | 0.232 | 75% | 15 |
| **embeddings** | Hybrid | **85.1%** | **0.366** | **0.223** | 75% | **13** |

The embedding stance index improves every metric except moves called for the hybrid, which is unchanged. Its correlation with the next decision rises from 0.38 to 0.49. The accuracy gains amount to 2–3 meetings out of 175, so the clearer improvement is in calibration (log loss −0.039 for the hybrid).

![Fed out-of-sample forecasts, hybrid vs market only](fed/outputs/v2_backtest.png)

**Live call for the 8–9 Dec 2026 FOMC meeting** (produced before the announcement):

| Model | P(cut) | P(hold) | P(hike), bag-of-words stance | P(hike), embedding stance |
|---|---|---|---|---|
| Macro only | 10% | 58% | 32% | 32% |
| Macro + text | 5–8% | 49–57% | 35% | 46% |
| Market only | 0% | 44% | 56% | 56% |
| Macro + market | 0% | 21% | 79% | 79% |
| Hybrid | 0% | 7–10% | 90% | **93%** |

![Fed live call probabilities, embedding stance](fed/outputs/v2_live_call.png)

### 3. RBI: decision backtest (40 meetings, May 2020 to Oct 2026; 28 holds, 7 hikes, 5 cuts)

The first 20 complete meetings (Dec 2016 to Feb 2020) are used only for training.

| Model | Out-of-sample accuracy | Log loss | Brier | Actual moves called | False alarms |
|---|---|---|---|---|---|
| Always hold | 70.0% | – | – | 0% | 0 |
| Base rate (no model) | 70.0% | 0.895 | 0.503 | 0% | 0 |
| Macro only | 67.5% | 0.991 | 0.489 | 50% | 7 |
| Macro + text | **77.5%** | 0.835 | 0.377 | **58%** | 4 |
| Market only | 72.5% | **0.630** | 0.393 | 33% | **3** |
| Macro + market | 67.5% | 0.933 | 0.458 | 42% | 6 |
| **Hybrid (macro + text + market)** | **77.5%** | 0.758 | **0.360** | 50% | **3** |

Bootstrap 95% intervals for paired differences (2,000 resamples of the 40 meetings, moving blocks of 4 meetings, because decisions come in runs):

| Comparison | Accuracy | Brier (lower is better) | Log loss (lower is better) |
|---|---|---|---|
| Macro + text vs Macro only | +10.0 pts [0.0, +20.0] | **−0.113 [−0.176, −0.018]** | −0.156 [−0.316, +0.082] |
| Hybrid vs Macro + market | +10.0 pts [0.0, +17.5] | −0.098 [−0.165, +0.003] | −0.175 [−0.438, +0.138] |
| Hybrid vs Market only | +5.0 pts [−7.5, +15.0] | −0.033 [−0.098, +0.076] | +0.128 [−0.113, +0.475] |
| Hybrid vs Base rate | +7.5 pts [−7.5, +25.0] | −0.144 [−0.362, +0.009] | −0.137 [−0.611, +0.268] |
| Market only vs Base rate | +2.5 pts [−12.5, +25.0] | −0.111 [−0.331, +0.019] | **−0.265 [−0.629, −0.076]** |

**Reading the RBI results:** adding the text stance index significantly improves the calibration (Brier) of macro-based forecasts. Market rates alone are the strongest single predictor on log loss. With 40 meetings, the full model and the market-only model cannot be told apart statistically, and no model's accuracy is distinguishable from always predicting "hold" (70%).

![RBI out-of-sample forecasts, hybrid vs market only](rbi/outputs/backtest.png)

**Probabilities rather than calls.** For the RBI, the project reports the models' probabilities of a cut, hold or hike instead of calling the next decision. Out of sample, the hybrid model put on average 77% on a hold when the RBI held, 56% on a hike when it hiked and 39% on a cut when it cut. The first move of each cycle got little probability.

![RBI hybrid model: out-of-sample cut / hold / hike probabilities per meeting](rbi/outputs/probabilities.png)

**Latest meeting, 2–4 Dec 2026** (outside the backtest). The November market averages were not yet published, so only the macro and text models can score it:

| Model | P(cut) | P(hold) | P(hike) |
|---|---|---|---|
| Base rate (no model) | 21% | 65% | 15% |
| Macro only | 6% | 70% | 24% |
| **Macro + text** | 3% | 43% | **55%** |

Adding the stance index from the October minutes (the most hawkish since May 2022) shifts probability from hold to hike. The RBI raised the repo rate by 50bp. This is one meeting, so it shows how the text moves the probabilities rather than proving anything.

## Limitations

- **Small samples, especially for the RBI** (40 forecast meetings, 142 test sentences per split). Treat the RBI results as preliminary.
- **The sentence classifiers see the future.** Labels span the whole sample period and partly come from the same minutes that are scored. The decision models are strictly out-of-sample, but the classifiers are not. This affects the bag-of-words baseline in the same way, so comparisons between the two are fair, but absolute scores are slightly optimistic.
- **Revised data.** Macro series are today's revised values, not the first releases the committees saw.
- **No intraday market expectations.** Monthly average rates stand in for futures/OIS-implied probabilities. The RBI models have no 2-year yield, because no free, scriptable source was found.
- **Qwen3's pre-training data** includes commentary written after many of the meetings.
- **COVID-era GDP swings** (−23% to +23% year on year) are not treated specially. They probably explain why the RBI macro-only models are worse than the base rate on log loss.

## Reproduce

Python 3.12. Embeddings need [LM Studio](https://lmstudio.ai/) serving `text-embedding-qwen3-embedding-0.6b` at `http://localhost:1234/v1`. Embedding all sentences takes 1–2 hours on a GTX 1650 Ti; the results are cached.

```bash
pip install -r requirements.txt

# Fed (see fed/README.md)
cd fed
python get_tdw_data.py                      # download non-commercial inputs (not shipped here)
python embedding_classifier.py --step all --all-splits

# RBI (see rbi/README.md), run in this order
cd ../rbi
python src/fetch_rbi.py          # MPC minutes and resolutions from rbi.org.in
python src/get_wcb_rbi.py        # labelled RBI sentences (not shipped here)
python src/embed_rbi.py          # Qwen3 embeddings via LM Studio (~45 min)
python src/train_classifier.py
python src/build_meetings.py
python src/build_decisions.py
python src/score_minutes.py
python src/fetch_macro.py
python src/build_features.py
python src/backtest.py
python src/bootstrap_ci.py
```

To re-run only the analysis and charts from the saved outputs (no LM Studio, no downloads), open `fed/fed_decision_model_v2.ipynb` or `rbi/rbi_decision_model.ipynb` from its own folder and run all cells.

## Data sources, citations and licences

**Non-commercial data used in this project.** These files are **not** redistributed here; the scripts download them from the original source.

| Data | Used for | Licence | Citation |
|---|---|---|---|
| *Trillion Dollar Words* labelled FOMC sentences, FOMC minutes text 1996–2024, meeting dates | Fed sentence classifier and stance index | **CC BY-NC 4.0** | Shah, A., Paturi, S., & Chava, S. (2023). *Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis.* Proceedings of ACL 2023. [arXiv:2305.07972](https://arxiv.org/abs/2305.07972). Data: [github.com/gtfintechlab/fomc-hawkish-dovish](https://github.com/gtfintechlab/fomc-hawkish-dovish) |
| *World Central Banks* (WCB) labelled sentences, RBI subset (1,000 sentences, 2016–2024) | RBI sentence classifier | **CC BY-NC-SA 4.0** | Shah, A., et al. (2025). *Words That Unite The World: A Unified Framework for Deciphering Central Bank Communications Globally.* NeurIPS 2025 Datasets and Benchmarks Track. [arXiv:2505.17048](https://arxiv.org/abs/2505.17048). Data: [huggingface.co/datasets/gtfintechlab/reserve_bank_of_india](https://huggingface.co/datasets/gtfintechlab/reserve_bank_of_india) |

**Other sources**

| Data / model | Used for | Source |
|---|---|---|
| Qwen3-Embedding-0.6B (Apache 2.0) | sentence embeddings | Qwen Team (2025), [huggingface.co/Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| FOMC minutes Nov 2024–Oct 2026, meeting calendar, rate changes | Fed | [federalreserve.gov](https://www.federalreserve.gov) |
| US CPI, unemployment, T-bill and 2-year yields | Fed | FRED, Federal Reserve Bank of St. Louis |
| MPC minutes and resolutions, Oct 2016–Dec 2026 | RBI | Reserve Bank of India, [rbi.org.in](https://www.rbi.org.in) press releases |
| India CPI (long series) | RBI | Bank for International Settlements, [BIS Data Portal](https://data.bis.org) |
| India 3-month interbank rate, 10-year yield (OECD), real GDP | RBI | FRED, Federal Reserve Bank of St. Louis |

**Licences for this repository**

- **Code** (`*.py`, notebooks): MIT, see [LICENSE](LICENSE).
- **Results derived from the labelled data** (stance model, stance indices, classifier scores and the backtests that use them): Fed results under **CC BY-NC 4.0** and RBI results under **CC BY-NC-SA 4.0**, following the licences of the labels they were built from. Non-commercial use only.
