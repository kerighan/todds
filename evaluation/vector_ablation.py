"""Ablation: targeted vectorization inside the todds pipeline.

Configs (winning recipe: bm25 + nr_topics=20 + min_topic_size=5 + centroid assign
+ quantile outliers + stemmer=none):
  - base         : agg_mode=keywords, no semantic edges (current winner)
  - agg_centroid : merge micro-topics by doc-embedding centroid similarity
  - agg_hybrid   : mean of keyword-sim and centroid-sim for merging
  - sem          : + embedding-similarity word-word edges in the graph
  - hybrid_sem   : agg_hybrid + sem edges
  - bertopic     : reference

Run:  python -m evaluation.vector_ablation --sample-size 1000
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from todds import TopicModel, make_embedder
from todds.metrics import evaluate
from todds.preprocessing import preprocess

from .datasets import load_20newsgroups
from .harness import CachedDocEmbedding, make_bertopic

CONFIGS = [
    # name, extra TopicModel kwargs (all on top of agg_mode=hybrid + semantic_edges=True)
    ("hybrid_sem",        {}),
    ("hs_aa_g03",         dict(aa_reweight=True, aa_gamma=0.3)),
    ("hs_aa_docs",        dict(aa_reweight=True, aa_include_docs=True, aa_gamma=0.5)),
    ("hs_aa_comm",        dict(aa_reweight=True, aa_community_only=True, aa_gamma=0.5)),
    ("hs_aa_g03_comm",    dict(aa_reweight=True, aa_gamma=0.3, aa_community_only=True)),
    ("hs_aa_docs_comm",   dict(aa_reweight=True, aa_include_docs=True, aa_community_only=True, aa_gamma=0.5)),
]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--nr-topics", type=int, default=20)
    p.add_argument("--min-topic-size", type=int, default=5)
    p.add_argument("--stemmer", default="none")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    ds = load_20newsgroups(sample_size=args.sample_size, seed=args.seed)
    texts, labels = ds.texts, np.array(ds.labels)
    base = make_embedder(args.embedding)
    X = base.encode(texts, show_progress=True)
    emb = CachedDocEmbedding(base, texts, X)

    rows = []
    for name, extra in CONFIGS:
        print(f"=== {name} ===", flush=True)
        model = TopicModel(embedding=emb, vectorizer="bm25", stemmer=args.stemmer,
                           nr_topics=args.nr_topics, min_topic_size=args.min_topic_size,
                           assign="centroid", outlier_mode="quantile",
                           outlier_quantile=0.05, agg_mode="hybrid",
                           semantic_edges=True, sem_k=5, sem_min_sim=0.6, sem_weight=0.3,
                           aa_mode="mul", k=3, seed=args.seed, verbose=False, **extra)
        res = model.fit(texts)
        kw = [list(k)[:10] for k in res.topics.loc[res.topics.topic != -1, "keywords"]]
        tokenized = preprocess(texts, lang="en", min_df=5, max_df=0.3,
                               max_features=20000, stemmer=args.stemmer)
        m = evaluate(res.doc_topics, kw, tokenized=tokenized, labels=labels,
                     embeddings=X, top_n=10)
        row = {"model": name, "n_edges": res.graph.number_of_edges()}
        row.update(m)
        rows.append(row)
        print(" ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)

    print("=== bertopic ===", flush=True)
    bt = make_bertopic(emb, min_topic_size=args.min_topic_size, seed=args.seed)
    topics, _ = bt.fit_transform(texts)
    topics = np.asarray(topics)
    kw = [[w for w, _ in bt.get_topic(int(t))[:10]] for t in sorted(set(topics) - {-1})]
    tokenized = preprocess(texts, lang="en", min_df=5, max_df=0.3, stemmer=args.stemmer)
    m = evaluate(topics, kw, tokenized=tokenized, labels=labels, embeddings=X, top_n=10)
    row = {"model": "bertopic", "n_edges": 0}
    row.update(m)
    rows.append(row)

    df = pd.DataFrame(rows).set_index("model")
    cols = ["n_edges", "n_topics", "outlier_ratio", "npmi", "umass", "diversity",
            "ari", "nmi", "ari_inliers", "nmi_inliers", "silhouette"]
    print("\n===== VECTORIZATION ABLATION (20news) =====")
    print(df[cols].round(3).to_string())
    df.to_csv("results_ablation_vector.csv")
    print("written to results_ablation_vector.csv")
    return df


if __name__ == "__main__":
    main()
