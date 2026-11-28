"""Ablation: sliding-window size for word-word co-occurrence in the graph.

todds builds the graph from a *positional* sliding window: for each distance
d = 1..window_size, every pair (tok[i], tok[i+d]) is counted (self-pairs removed,
duplicates counted per position). window_size=10**9 emulates "no window"
(whole-document co-occurrence).

Configs (winning recipe on top): bm25 + nr_topics=20 + min_topic_size=5 +
centroid assign + quantile outliers(0.05) + stemmer=none + agg_mode=hybrid +
semantic_edges + soft AA (gamma=0.3, community_only).

Run:  python -m evaluation.window_ablation --sample-size 1000
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from todds import TopicModel, make_embedder
from todds.metrics import evaluate
from todds.preprocessing import preprocess

from .datasets import load_20newsgroups
from .harness import CachedDocEmbedding

WHOLE_DOC = 10**9  # sentinel: w = min(window_size, L-1) -> all pairs

WINDOWS = [
    ("w5", 5),
    ("w10", 10),
    ("w20", 20),
    ("w40", 40),       # current default
    ("w80", 80),
    ("w160", 160),
    ("whole_doc", WHOLE_DOC),
]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--nr-topics", type=int, default=20)
    p.add_argument("--min-topic-size", type=int, default=5)
    p.add_argument("--stemmer", default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_ablation_window.csv")
    args = p.parse_args(argv)

    ds = load_20newsgroups(sample_size=args.sample_size, seed=args.seed)
    texts, labels = ds.texts, np.array(ds.labels)
    base = make_embedder(args.embedding)
    X = base.encode(texts, show_progress=True)
    emb = CachedDocEmbedding(base, texts, X)
    tokenized = preprocess(texts, lang="en", min_df=5, max_df=0.3,
                           max_features=20000, stemmer=args.stemmer)

    rows = []
    for name, w in WINDOWS:
        print(f"=== {name} (window_size={w}) ===", flush=True)
        model = TopicModel(embedding=emb, vectorizer="bm25", stemmer=args.stemmer,
                           nr_topics=args.nr_topics, min_topic_size=args.min_topic_size,
                           assign="centroid", outlier_mode="quantile",
                           outlier_quantile=0.05, agg_mode="hybrid",
                           semantic_edges=True, sem_k=5, sem_min_sim=0.6, sem_weight=0.3,
                           aa_reweight=True, aa_gamma=0.3, aa_community_only=True,
                           window_size=w, k=3, seed=args.seed, verbose=False)
        res = model.fit(texts)
        kw = [list(k)[:10] for k in res.topics.loc[res.topics.topic != -1, "keywords"]]
        m = evaluate(res.doc_topics, kw, tokenized=tokenized, labels=labels,
                     embeddings=X, top_n=10)
        row = {"model": name, "window": w if w != WHOLE_DOC else "whole_doc",
               "n_edges": res.graph.number_of_edges(),
               "n_nodes": res.graph.number_of_nodes()}
        row.update(m)
        rows.append(row)
        print(" ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)

    df = pd.DataFrame(rows).set_index("model")
    cols = ["window", "n_nodes", "n_edges", "t_graph_s", "n_topics", "outlier_ratio",
            "npmi", "umass", "diversity", "ari", "nmi", "ari_inliers", "nmi_inliers",
            "silhouette", "runtime_s"]
    cols = [c for c in cols if c in df.columns]
    print("\n===== WINDOW ABLATION (20news, winning recipe) =====")
    print(df[cols].round(3).to_string())
    df.to_csv(args.out)
    print(f"written to {args.out}")
    return df


if __name__ == "__main__":
    main()
