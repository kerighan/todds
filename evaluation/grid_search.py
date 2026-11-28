"""Grid search over the essential hyperparameters of the winning todds recipe.

Base recipe (20news winner): bm25 + nr_topics=20 + min_topic_size=5 + assign=centroid
+ outlier quantile 0.05 + stemmer=none + agg_mode=hybrid + semantic_edges
(sem_k=5, sem_min_sim=0.6, sem_weight=0.3) + soft AA (gamma=0.3, community_only)
+ window_size=40 + k=3.

One-factor-at-a-time around that base, plus a few 2-factor combos.
Document embeddings are computed once and shared (CachedDocEmbedding).
Rows are appended to a JSONL file after every config so partial results survive
and ragged override keys are fine.

Run:  python -m evaluation.grid_search --sample-size 1000 [--seed 0]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from todds import TopicModel, make_embedder
from todds.metrics import evaluate
from todds.preprocessing import preprocess

from .datasets import load_20newsgroups
from .harness import CachedDocEmbedding

BASE = dict(
    vectorizer="bm25", stemmer="none", nr_topics=20, min_topic_size=5,
    assign="centroid", outlier_mode="quantile", outlier_quantile=0.05,
    agg_mode="hybrid", semantic_edges=True, sem_k=5, sem_min_sim=0.6, sem_weight=0.3,
    aa_reweight=True, aa_gamma=0.3, aa_community_only=True,
    window_size=40, k=3,
)

# name, overrides on top of BASE
CONFIGS = [
    ("base", {}),
    # Adamic-Adar reweighting
    ("aa_off", dict(aa_reweight=False)),
    ("aa_g01", dict(aa_gamma=0.1)),
    ("aa_g05", dict(aa_gamma=0.5)),
    ("aa_g07", dict(aa_gamma=0.7)),
    ("aa_g10", dict(aa_gamma=1.0)),
    ("aa_comm_off", dict(aa_community_only=False)),
    ("aa_docs", dict(aa_include_docs=True)),
    ("aa_g05_comm_off", dict(aa_gamma=0.5, aa_community_only=False)),
    ("aa_g05_docs", dict(aa_gamma=0.5, aa_include_docs=True)),
    # semantic edges
    ("sem_off", dict(semantic_edges=False)),
    ("sem_w01", dict(sem_weight=0.1)),
    ("sem_w05", dict(sem_weight=0.5)),
    ("sem_min04", dict(sem_min_sim=0.4)),
    ("sem_min08", dict(sem_min_sim=0.8)),
    ("sem_w05_min04", dict(sem_weight=0.5, sem_min_sim=0.4)),
    # aggregation / assignment / outliers
    ("agg_keywords", dict(agg_mode="keywords")),
    ("agg_centroid", dict(agg_mode="centroid")),
    ("assign_keywords", dict(assign="keywords")),
    ("oq00", dict(outlier_quantile=0.0)),
    ("oq02", dict(outlier_quantile=0.02)),
    ("oq10", dict(outlier_quantile=0.10)),
    ("oq20", dict(outlier_quantile=0.20)),
    # graph construction
    ("w20", dict(window_size=20)),
    ("w80", dict(window_size=80)),
    ("w160", dict(window_size=160)),
    ("k1", dict(k=1)),
    ("k2", dict(k=2)),
    ("k5", dict(k=5)),
    ("bm25_k1_12", dict(bm25_k1=1.2)),
    ("bm25_k1_20", dict(bm25_k1=2.0)),
    ("bm25_b_05", dict(bm25_b=0.5)),
    ("bm25_b_10", dict(bm25_b=1.0)),
    # topic count / size
    ("mts3", dict(min_topic_size=3)),
    ("mts10", dict(min_topic_size=10)),
    ("nt10", dict(nr_topics=10)),
    ("nt30", dict(nr_topics=30)),
    # quality filter
    ("q_eig02", dict(quality_metric="eigenvector", quality_quantile=0.2)),
    ("q_eig03", dict(quality_metric="eigenvector", quality_quantile=0.3)),
    ("q_eig05", dict(quality_metric="eigenvector", quality_quantile=0.5)),
    # community detection
    ("algo_infomap", dict(algorithm="infomap")),
    ("algo_lpa", dict(algorithm="lpa")),
]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--stemmer", default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_grid_search.jsonl")
    p.add_argument("--only", default=None, help="comma-separated config names to run")
    args = p.parse_args(argv)

    ds = load_20newsgroups(sample_size=args.sample_size, seed=args.seed)
    texts, labels = ds.texts, np.array(ds.labels)
    base = make_embedder(args.embedding)
    X = base.encode(texts, show_progress=True)
    emb = CachedDocEmbedding(base, texts, X)
    tokenized = preprocess(texts, lang="en", min_df=5, max_df=0.3,
                           max_features=20000, stemmer=args.stemmer)

    configs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        configs = [(n, o) for n, o in CONFIGS if n in wanted]

    for name, over in configs:
        print(f"=== {name} ===", flush=True)
        model = TopicModel(embedding=emb, seed=args.seed, verbose=False, **{**BASE, **over})
        res = model.fit(texts)
        kw = [list(k)[:10] for k in res.topics.loc[res.topics.topic != -1, "keywords"]]
        m = evaluate(res.doc_topics, kw, tokenized=tokenized, labels=labels,
                     embeddings=X, top_n=10)
        row = {"model": name, "n_edges": res.graph.number_of_edges()}
        row.update({k: v for k, v in over.items()})
        row.update(m)
        with open(args.out, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(" ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)

    df = pd.read_json(args.out, lines=True)
    print(f"\n===== GRID SEARCH (20news {args.sample_size} docs, seed {args.seed}) =====")
    cols = ["ari", "nmi", "ari_inliers", "nmi_inliers", "npmi", "umass", "silhouette",
            "outlier_ratio", "n_topics", "diversity"]
    cols = [c for c in cols if c in df.columns]
    print(df.sort_values("ari", ascending=False)[["model"] + cols].round(3).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
