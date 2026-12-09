"""Hawkish/dovish classifier on local LLM embeddings (LM Studio), as a drop-in
upgrade for the bag-of-words model in fed_decision_model.ipynb.

Standalone: it reads the project's data and code but never edits them.
Everything it writes goes into ./llm_results/.

Put this file in the project root (next to fed_decision_model.ipynb), start the
LM Studio server with an embedding model loaded, then:

    python embedding_classifier.py                 # step 1: held-out accuracy vs the baseline
    python embedding_classifier.py --step all      # + score all minutes, rerun backtest and live call

Recommended model: Qwen3-Embedding-0.6B (GGUF). Fallback: nomic-embed-text-v1.5.
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import stance as st  # noqa: E402  (project code, used read-only)

RAW = ROOT / "data" / "raw"
OUT = ROOT / "llm_results"

# Minutes not in the GitHub repo text (Nov 2024 to Oct 2026). 20240918 is in both: used as a check.
RECENT_MINUTES = ["20240918", "20241107", "20241218", "20250129", "20250319", "20250507", "20250618",
                  "20250730", "20250917", "20251029", "20251210", "20260128", "20260318", "20260429",
                  "20260617", "20260729", "20260916", "20261028"]

QWEN_TASK = "Classify the monetary policy stance of this Federal Reserve sentence as hawkish, dovish or neutral"


# --------------------------------------------------------------------------
# LM Studio embeddings
# --------------------------------------------------------------------------
class Embedder:
    def __init__(self, base_url: str, model: str | None, prefix: str | None, batch: int = 32):
        self.base_url = base_url.rstrip("/")
        self.model = model or self._pick_model()
        self.prefix = self._default_prefix(self.model) if prefix is None else prefix
        self.batch = batch
        key = hashlib.md5(f"{self.model}|{self.prefix}".encode()).hexdigest()[:10]
        self.cache_path = OUT / f"emb_cache_{key}.pkl"
        self.cache = pickle.loads(self.cache_path.read_bytes()) if self.cache_path.exists() else {}

    def _pick_model(self) -> str:
        try:
            ids = [m["id"] for m in requests.get(f"{self.base_url}/models", timeout=10).json()["data"]]
        except requests.exceptions.ConnectionError:
            sys.exit(f"Cannot reach LM Studio at {self.base_url}. Start the server first (see README).")
        emb = [i for i in ids if "embed" in i.lower()]
        print("Models visible to the server:", ids)
        if not emb:
            sys.exit("No embedding model found. Download Qwen3-Embedding-0.6B in LM Studio, or pass --model.")
        pick = next((i for i in emb if "qwen3-embedding" in i.lower()), emb[0])
        print("Using embedding model:", pick)
        return pick

    @staticmethod
    def _default_prefix(model: str) -> str:
        m = model.lower()
        if "qwen3-embedding" in m:
            return f"Instruct: {QWEN_TASK}\nQuery: "   # Qwen3-Embedding is instruction-aware
        if "nomic" in m:
            return "classification: "                    # nomic-embed v1.5 task prefix
        return ""

    def __call__(self, texts: list[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            t0 = time.time()
            for i in range(0, len(todo), self.batch):
                chunk = todo[i:i + self.batch]
                r = requests.post(f"{self.base_url}/embeddings", timeout=300,
                                  json={"model": self.model, "input": [self.prefix + t for t in chunk]})
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda d: d["index"])
                for t, d in zip(chunk, data):
                    self.cache[t] = np.asarray(d["embedding"], dtype=np.float32)
                done = min(i + self.batch, len(todo))
                if done % (self.batch * 20) == 0 or done == len(todo):
                    rate = done / (time.time() - t0)
                    print(f"  embedded {done}/{len(todo)} new sentences ({rate:.0f}/s)", flush=True)
            OUT.mkdir(exist_ok=True)
            self.cache_path.write_bytes(pickle.dumps(self.cache))
        X = np.vstack([self.cache[t] for t in texts])
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    def sanity_check(self) -> None:
        """Similar sentences should be closer than unrelated ones. If not, pooling is probably wrong."""
        a, b, c = ("Inflation pressures remained elevated and further tightening may be needed.",
                   "Price pressures stayed high, so additional rate increases could be appropriate.",
                   "The meeting adjourned and the next meeting was scheduled for March.")
        E = self([a, b, c])
        sim_ab, sim_ac = float(E[0] @ E[1]), float(E[0] @ E[2])
        print(f"Sanity check: similar pair {sim_ab:.2f} vs unrelated pair {sim_ac:.2f}"
              + ("  OK" if sim_ab > sim_ac else "  WARNING: embeddings look wrong (check pooling / model)"))


# --------------------------------------------------------------------------
# Classifier
# --------------------------------------------------------------------------
def fit_head(X: np.ndarray, y: np.ndarray):
    """Logistic regression on standardised embeddings; C chosen by 5-fold CV on the training set only."""
    def make(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    grid = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    cv = {C: cross_val_score(make(C), X, y, cv=5, scoring="accuracy").mean() for C in grid}
    best = max(cv, key=cv.get)
    print(f"  chosen C = {best} (5-fold CV accuracy on train {cv[best]:.3f})")
    return make(best).fit(X, y)


def heldout_comparison(emb: Embedder, seeds: list[int]) -> tuple[object, pd.DataFrame]:
    rows, head = [], None
    for seed in seeds:
        d = RAW / "splits" if (RAW / "splits").exists() else RAW
        tr = pd.read_excel(d / f"lab-manual-combine-train-{seed}.xlsx")
        te = pd.read_excel(d / f"lab-manual-combine-test-{seed}.xlsx")
        print(f"\nSplit {seed}: embedding {len(tr)} train + {len(te)} test sentences")
        Xtr, Xte = emb(tr["sentence"].tolist()), emb(te["sentence"].tolist())
        clf = fit_head(Xtr, tr["label"].to_numpy())
        pred = clf.predict(Xte)
        bow = st.train_classifier(tr, te)[1]["pruned_accuracy"]
        rows.append({"split": seed, "bag_of_words_acc": bow, "embedding_acc": accuracy_score(te["label"], pred),
                     "embedding_weighted_f1": f1_score(te["label"], pred, average="weighted")})
        if head is None:  # keep the model trained on the notebook's split (5768) for scoring minutes
            head = clf
            cm = pd.DataFrame(confusion_matrix(te["label"], pred, labels=[0, 1, 2]),
                              index=["true dovish", "true hawkish", "true neutral"],
                              columns=["pred dovish", "pred hawkish", "pred neutral"])
            print(cm.to_string())
    res = pd.DataFrame(rows)
    print("\nHeld-out accuracy (3 classes; chance 33%; paper's fine-tuned RoBERTa-large about 0.71 F1):")
    print(res.round(3).to_string(index=False))
    return head, res


# --------------------------------------------------------------------------
# Minutes
# --------------------------------------------------------------------------
def fetch_recent_minutes(folder: Path) -> None:
    """Download minutes not in the repo and extract the same section the repo text uses."""
    from bs4 import BeautifulSoup

    folder.mkdir(parents=True, exist_ok=True)
    for d in RECENT_MINUTES:
        f = folder / f"{d}.txt"
        if f.exists():
            continue
        url = f"https://www.federalreserve.gov/monetarypolicy/fomcminutes{d}.htm"
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0 (research script)"})
            r.raise_for_status()
            html = r.text
        except requests.RequestException as e:
            print(f"  {d}: download failed ({type(e).__name__}), skipped")
            continue
        text = re.sub(r"(\r\n|\r|\n)", " ", BeautifulSoup(html, "html.parser").get_text())
        m = re.search(r"Developments in Financial Markets and Open Market Operations(.*?)adjourned", text, re.I | re.S)
        if not m:
            print(f"  {d}: section markers not found, skipped")
            continue
        f.write_text(m.group(1), encoding="utf-8")
        print(f"  {d}: saved")
        time.sleep(0.5)

    # The notebook scored these same documents in a browser; sentence counts should match.
    ref = pd.read_csv(RAW / "recent_minutes_scores.csv", dtype={"meeting_date": str}).set_index("meeting_date")["n_sent"]
    for d in RECENT_MINUTES:
        f = folder / f"{d}.txt"
        if f.exists():
            n = len(st.filter_sentences(st.split_sentences(f.read_text(encoding="utf-8"))))
            if d in ref.index and n != ref[d]:
                print(f"  note: {d} has {n} policy sentences here vs {ref[d]} in the notebook's browser run")


def score_minutes(emb: Embedder, head, recent_dir: Path) -> pd.DataFrame:
    files = {f.stem: f for f in sorted((RAW / "minutes").glob("*.txt"))}
    files.update({f.stem: f for f in sorted(recent_dir.glob("*.txt")) if f.stem not in files})
    docs = {k: st.filter_sentences(st.split_sentences(f.read_text(encoding="utf-8"))) for k, f in files.items()}
    all_sents = [s for v in docs.values() for s in v]
    print(f"\nScoring {len(docs)} sets of minutes ({len(all_sents)} policy sentences)")
    emb(all_sents)  # embeds and caches everything in one pass
    classes = list(head.classes_)
    i_d, i_h = classes.index(0), classes.index(1)
    rows = []
    for k, sents in docs.items():
        if not sents:
            continue
        P = head.predict_proba(emb(sents))
        lab = P.argmax(axis=1)
        rows.append({"minutes_id": k, "n_sent": len(sents), "stance": float((P[:, i_h] - P[:, i_d]).mean()),
                     "share_measure": float(((lab == i_h).sum() - (lab == i_d).sum()) / len(sents)),
                     "source": "embedding classifier"})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "minutes_stance_embeddings.csv", index=False)
    return out


# --------------------------------------------------------------------------
# Rerun the notebook's backtest and live call with the new stance index
# --------------------------------------------------------------------------
def rerun_models(new_stance: pd.DataFrame) -> None:
    import data
    import models

    base_model = st.load_model(ROOT / "data" / "processed" / "stance_model.json")
    df_old = data.build_dataset(base_model)

    missing = set(data.load_meetings()["minutes_id"]) - set(new_stance["minutes_id"]) - {"20261209"}
    if missing:
        print(f"\nMissing minutes text for {sorted(missing)}: run with internet access so they can be fetched.")
        return

    original = data.minutes_stance
    data.minutes_stance = lambda model, meetings: new_stance  # swap the stance source, nothing else
    try:
        df_new = data.build_dataset(None)
    finally:
        data.minutes_stance = original

    print("\nRunning the expanding-window backtest twice (about 20 seconds)")
    s_old = models.score_backtest(models.backtest(df_old))
    s_new = models.score_backtest(models.backtest(df_new))
    keep = ["Macro + text", "Hybrid (macro + text + market)"]
    comp = pd.concat({"bag-of-words stance": s_old.loc[keep], "embedding stance": s_new.loc[keep]})
    print("\nOut-of-sample comparison (only the text-based models change):")
    print(comp.round(3).to_string())
    comp.to_csv(OUT / "backtest_comparison.csv")

    live = pd.concat({"bag-of-words stance": models.live_call(df_old, "2026-12-09"),
                      "embedding stance": models.live_call(df_new, "2026-12-09")})
    print("\nLive call for 9 Dec 2026:")
    print(live.round(3).to_string())
    live.to_csv(OUT / "live_call_comparison.csv")

    m = df_new.dropna(subset=["decision", "stance"])
    print(f"\nCorrelation of stance with next decision: bag-of-words "
          f"{df_old.dropna(subset=['decision', 'stance'])['stance'].corr(df_old['decision']):.2f}, "
          f"embeddings {m['stance'].corr(m['decision']):.2f}")


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--model", default=None, help="embedding model id as LM Studio shows it (auto-detected if omitted)")
    ap.add_argument("--prefix", default=None, help="text put before every sentence (auto-set for Qwen3/nomic)")
    ap.add_argument("--step", choices=["test", "all"], default="test")
    ap.add_argument("--all-splits", action="store_true", help="also test on the dataset's other two random splits")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    emb = Embedder(args.base_url, args.model, args.prefix, args.batch)
    emb.sanity_check()
    seeds = [5768, 78516, 944601] if args.all_splits else [5768]
    head, res = heldout_comparison(emb, seeds)
    res.to_csv(OUT / "heldout_comparison.csv", index=False)

    if args.step == "all":
        recent_dir = OUT / "minutes_recent"
        try:
            fetch_recent_minutes(recent_dir)
        except Exception as e:  # noqa: BLE001
            print(f"Could not fetch recent minutes ({e}); continuing with what is on disk.")
        rerun_models(score_minutes(emb, head, recent_dir))
    print(f"\nResults saved in {OUT}")


if __name__ == "__main__":
    main()
