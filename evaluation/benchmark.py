"""Multi-dataset, multilingual benchmark: todds vs BERTopic / k-means / LDA.

Resumable: one row per (dataset, seed, model) is appended to a JSONL file, assignments
are stored next to the embedding cache; finished units are skipped, and ``--time-budget``
stops cleanly so the benchmark can be run in slices.

    python -m evaluation.benchmark --datasets 20news,agnews --seeds 0,1,2 --judge 150
    python -m evaluation.benchmark --summarize            # tables from the JSONL

Models (all on the same document embeddings):
  todds            default: hierarchical stability selection + adaptive membership filter
  todds-nofilter   same without the membership filter (membership_alpha=None)
  todds-K          flat mode forced to K = number of gold classes
  bertopic         BERTopic defaults (UMAP + HDBSCAN + c-TF-IDF) + stop words
  bertopic-kmeans  BERTopic with k-means (K = gold classes) instead of HDBSCAN: no outliers
  lda              sklearn LDA with K = gold classes
Derived at summary time:
  todds@cov        todds-nofilter thresholded on its membership score to BERTopic's coverage

``--judge N``: an LLM judge (OpenRouter) rates N random inlier documents per run.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from todds import TopicModel, make_embedder
from todds.metrics import evaluate
from todds.preprocessing import get_stopwords, preprocess

from .datasets import BENCHMARK_DATASETS, load_benchmark
from .harness import CachedDocEmbedding

MODELS = ("todds", "todds-nofilter", "todds-K", "bertopic", "bertopic-kmeans", "lda")


# ------------------------------------------------------------------------ models

def _relabel(y):
    y = np.asarray(y)
    ids = np.unique(y[y >= 0])
    return np.where(y >= 0, np.searchsorted(ids, np.maximum(y, 0)), -1), ids


def run_todds(texts, emb, lang, seed, k=None, **extra):
    kw = dict(nr_topics=k, min_topic_size=5) if k else dict(extra)
    r = TopicModel(embedding=emb, lang=lang, seed=seed, verbose=False, **kw).fit(texts)
    keywords = list(r.topics.loc[r.topics.topic >= 0, "keywords"])
    return r.doc_topics, keywords, r.doc_scores


def run_bertopic(texts, X, lang, seed, k=None, min_topic_size=10):
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP
    kw = {}
    if k:
        from sklearn.cluster import KMeans
        kw["hdbscan_model"] = KMeans(n_clusters=k, n_init=10, random_state=seed)
    # language="english" makes BERTopic delete every non-ASCII letter before c-TF-IDF
    # ("cinéma" -> "cinma"): use "multilingual" for the other languages
    bt = BERTopic(language="english" if lang == "en" else "multilingual",
                  vectorizer_model=CountVectorizer(stop_words=sorted(get_stopwords(lang))),
                  umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                                  metric="cosine", random_state=seed),
                  min_topic_size=min_topic_size, **kw)
    y, _ = bt.fit_transform(texts, embeddings=X)
    y, ids = _relabel(y)
    prob = getattr(getattr(bt, "hdbscan_model", None), "probabilities_", None)   # HDBSCAN membership strength
    return y, [[w for w, _ in bt.get_topic(int(t))[:10]] for t in ids], prob


def run_lda(texts, lang, seed, k):
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(stop_words=sorted(get_stopwords(lang)), min_df=5, max_df=0.3,
                         max_features=20000)
    C = cv.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=k, random_state=seed, max_iter=20).fit(C)
    theta = lda.transform(C)
    vocab = cv.get_feature_names_out()
    y, ids = _relabel(theta.argmax(axis=1))
    return y, [[vocab[j] for j in np.argsort(-lda.components_[t])[:10]] for t in ids], \
        theta.max(axis=1)


# ------------------------------------------------------------------------- judge

def judge_run(texts, X, y, keywords, n, seed, model, api_key, protocol="kw3", with_scores=False, batch=1):
    """LLM verdicts for ``n`` random inliers: {doc: belongs}.

    protocol: "kw3" keywords + 3 central documents (historical); "docs5" five central
    documents, no keywords; "kw5" five central documents + keywords. With the last two the
    candidate is never one of its own representatives."""
    from .membership_eval import PROMPT, PROMPT_DOCS, _clean, judge
    inl = np.flatnonzero(y >= 0)
    docs = np.random.default_rng(seed).choice(inl, size=min(n, len(inl)), replace=False)
    n_rep = 3 if protocol == "kw3" else 5
    reps = {}
    for t in np.unique(y[docs]):   # same rule for every model: docs closest to centroid
        g = np.flatnonzero(y == t)
        reps[t] = g[np.argsort(-(X[g] @ X[g].mean(axis=0)))[:n_rep + 1]]
    if batch > 1 and model.startswith("liquid/d") and protocol != "kw3":
        # decision models: several candidates of one topic per request
        from .membership_eval import judge_decision_batched
        blocks, index = [], []
        for t in np.unique(y[docs]):
            ds_t = docs[y[docs] == t]
            desc = (f"TOPIC keywords: {', '.join(keywords[t])}\n" if protocol == "kw5" else "") \
                + "Representative documents:\n" + "\n".join(f"- {_clean(texts[r], 400)}" for r in reps[t][:5])
            for i in range(0, len(ds_t), batch):
                chunk = ds_t[i:i + batch]
                blocks.append((desc, [_clean(texts[d], 1500) for d in chunk])); index.append(chunk)
        res = judge_decision_batched(blocks, model, api_key)
        out = {int(d): v for chunk, vs in zip(index, res) for d, v in zip(chunk, vs) if v[0] is not None}
        return ({d: (v if with_scores else v[0]) for d, v in out.items()}, float("nan"))
    if protocol == "kw3":
        prompts = [PROMPT.format(kw=", ".join(keywords[y[d]]),
                                 reps="\n".join(f"- {_clean(texts[r], 300)}" for r in reps[y[d]][:3]),
                                 doc=_clean(texts[d], 1500)) for d in docs]
    else:
        prompts = [PROMPT_DOCS.format(
            n="five", with_kw=" and its keywords" if protocol == "kw5" else "",
            kw=f"TOPIC keywords: {', '.join(keywords[y[d]])}\n" if protocol == "kw5" else "",
            reps="\n".join(f"- {_clean(texts[r], 400)}" for r in [r for r in reps[y[d]] if r != d][:5]),
            doc=_clean(texts[d], 1500)) for d in docs]
    v = judge(prompts, model, api_key, workers=32)
    ok = ~v.belongs.isna()
    if with_scores:      # {doc: (belongs, judge score in [0, 1])}
        return ({int(d): (bool(b), float(sc)) for d, b, sc in zip(docs[ok], v.belongs[ok], v.score[ok])},
                float(v.cost.sum(skipna=True)))
    return ({int(d): bool(b) for d, b in zip(docs[ok], v.belongs[ok])},
            float(v.cost.sum(skipna=True)))


# --------------------------------------------------------------------------- run

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=",".join(BENCHMARK_DATASETS))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--sample-size", type=int, default=2000)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--judge", type=int, default=0, help="LLM-judged inliers per run")
    p.add_argument("--judge-model", default="anthropic/claude-haiku-5.5")
    p.add_argument("--out", default="results_benchmark.jsonl")
    p.add_argument("--cache", default=".bench_cache")
    p.add_argument("--time-budget", type=float, default=None, help="seconds")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args(argv)
    cache = Path(a.cache)
    if a.summarize:
        return summarize(a.out, cache)
    cache.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    done = set()
    if os.path.exists(a.out):
        done = {(r["dataset"], r["seed"], r["model"])
                for r in map(json.loads, open(a.out, encoding="utf-8"))}
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if a.judge and not api_key:
        raise SystemExit("--judge needs OPENROUTER_API_KEY")
    base = None
    for name in a.datasets.split(","):
        for seed in map(int, a.seeds.split(",")):
            todo = [m for m in a.models.split(",") if (name, seed, m) not in done]
            if not todo:
                continue
            ds = load_benchmark(name, a.sample_size, seed)
            texts, gold, lang = ds.texts, np.array(ds.labels), ds.lang
            k_gold = len(set(ds.labels))
            emb_file = cache / f"X_{name}_{len(texts)}_{seed}.npy"
            base = base or make_embedder(a.embedding)
            if emb_file.exists():
                X = np.load(emb_file)
            else:
                X = base.encode(texts)
                np.save(emb_file, X)
            emb = CachedDocEmbedding(base, texts, X)
            ref = preprocess(texts, lang=lang, stemmer="none", max_features=20000)
            for model in todo:
                if a.time_budget and time.time() - t_start > a.time_budget:
                    print("time budget reached", flush=True)
                    return
                t = time.time()
                if model == "todds":
                    y, kws, score = run_todds(texts, emb, lang, seed)
                elif model == "todds-nofilter":
                    y, kws, score = run_todds(texts, emb, lang, seed, membership_alpha=None)
                elif model == "todds-K":
                    y, kws, score = run_todds(texts, emb, lang, seed, k=k_gold)
                elif model == "bertopic":
                    y, kws, score = run_bertopic(texts, X, lang, seed)
                elif model == "bertopic-kmeans":
                    y, kws, score = run_bertopic(texts, X, lang, seed, k=k_gold)
                elif model == "lda":
                    y, kws, score = run_lda(texts, lang, seed, k_gold)
                else:
                    raise ValueError(model)
                runtime = time.time() - t
                row = dict(dataset=name, lang=lang, seed=seed, model=model, n_docs=len(texts),
                           n_classes=k_gold, runtime=runtime)
                row.update(evaluate(y, kws, tokenized=ref, labels=gold, embeddings=X))
                verdicts = {}
                if a.judge and (y >= 0).any():
                    verdicts, cost = judge_run(texts, X, y, kws, a.judge, seed,
                                               a.judge_model, api_key)
                    row.update(llm_n=len(verdicts), llm_cost=cost,
                               llm_precision=float(np.mean(list(verdicts.values()))))
                np.savez(cache / f"run_{name}_{seed}_{model}.npz", y=y, gold=gold,
                         score=np.zeros(len(y)) if score is None else score,
                         judged=np.array(list(verdicts.keys()), dtype=int),
                         ok=np.array(list(verdicts.values()), dtype=bool))
                (cache / f"kw_{name}_{seed}_{model}.json").write_text(
                    json.dumps(kws, ensure_ascii=False), encoding="utf-8")
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps({k: (float(v) if isinstance(v, np.floating) else v)
                                        for k, v in row.items()}) + "\n")
                print(f"{name} s{seed} {model:16s} topics {row['n_topics']:3d} "
                      f"out {row['outlier_ratio']:.2f} npmi {row['npmi']:.3f} "
                      f"ari {row['ari']:.3f} llm {row.get('llm_precision', float('nan')):.3f} "
                      f"({runtime:.0f}s)", flush=True)
    print("all done", flush=True)


# ----------------------------------------------------------------------- summary

def _derived_rows(df: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """todds@cov: todds thresholded on membership to BERTopic's coverage (same run)."""
    from todds.metrics import external_scores
    rows = []
    for (name, seed), g in df.groupby(["dataset", "seed"]):
        ft, fb = (cache / f"run_{name}_{seed}_{m}.npz" for m in ("todds-nofilter", "bertopic"))
        if not (ft.exists() and fb.exists()):
            continue
        t, b = np.load(ft), np.load(fb)
        y, score = t["y"].copy(), t["score"]
        target_out = float((b["y"] < 0).mean())
        inl = np.flatnonzero(y >= 0)
        n_drop = max(int(round(target_out * len(y))) - (len(y) - len(inl)), 0)
        dropped = inl[np.argsort(score[inl])[:n_drop]]
        y[dropped] = -1
        base = g[g.model == "todds-nofilter"].iloc[0].to_dict()
        kept = ~np.isin(t["judged"], dropped)
        base.update(model="todds@cov", outlier_ratio=float((y < 0).mean()),
                    llm_precision=float(t["ok"][kept].mean()) if kept.any() else np.nan,
                    llm_n=int(kept.sum()), runtime=np.nan, silhouette=np.nan)
        base.update(external_scores(y, t["gold"]))
        rows.append(base)
    return pd.DataFrame(rows)


def summarize(out: str, cache: Path):
    df = pd.DataFrame(map(json.loads, open(out, encoding="utf-8")))
    df = pd.concat([df, _derived_rows(df, cache)], ignore_index=True)
    if "llm_precision" in df:
        df["llm_pure_docs"] = df.llm_precision * (1 - df.outlier_ratio)
    cols = [c for c in ["n_topics", "outlier_ratio", "llm_precision", "llm_pure_docs", "npmi",
                        "diversity", "homogeneity", "ari", "nmi", "ari_inliers", "nmi_inliers",
                        "runtime"]
            if c in df]
    order = ["todds", "todds-nofilter", "todds@cov", "bertopic", "todds-K", "bertopic-kmeans",
             "lda"]
    mean = df.groupby(["dataset", "model"])[cols].mean()
    pd.set_option("display.width", 220)
    for name in dict.fromkeys(df.dataset):
        sub = mean.loc[name].reindex([m for m in order if m in mean.loc[name].index])
        n = df[df.dataset == name].seed.nunique()
        print(f"\n=== {name} ({df[df.dataset == name].lang.iloc[0]}, {n} seeds)")
        print(sub.round(3).to_string())
    overall = df.groupby("model")[cols].mean().reindex(order).dropna(how="all")
    print("\n=== mean over datasets and seeds")
    print(overall.round(3).to_string())
    mean.reset_index().to_csv(out.replace(".jsonl", "_summary.csv"), index=False)


if __name__ == "__main__":
    main()
