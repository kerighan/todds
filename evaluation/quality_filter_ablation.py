"""Ablation: quality_metric filter (eigenvector centrality) on the winning recipe.
Run: python -m evaluation.quality_filter_ablation --sample-size 1000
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
    ("hs_aa (ref)", {}),
    ("hs_aa + qfilter-eig q30", dict(quality_metric="eigenvector", quality_quantile=0.3)),
    ("hs_aa + qfilter-eig q50", dict(quality_metric="eigenvector", quality_quantile=0.5)),
    ("hs_aa + qfilter-deg q30", dict(quality_metric="degree", quality_quantile=0.3)),
]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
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
        m = TopicModel(embedding=emb, vectorizer="bm25", stemmer="none", nr_topics=20,
                       min_topic_size=5, assign="centroid", outlier_mode="quantile",
                       outlier_quantile=0.05, agg_mode="hybrid", semantic_edges=True,
                       aa_reweight=True, aa_gamma=0.3, aa_community_only=True,
                       k=3, seed=args.seed, verbose=False, **extra)
        res = m.fit(texts)
        kw = [list(k)[:10] for k in res.topics.loc[res.topics.topic != -1, "keywords"]]
        tokenized = preprocess(texts, lang="en", min_df=5, max_df=0.3,
                               max_features=20000, stemmer="none")
        met = evaluate(res.doc_topics, kw, tokenized=tokenized, labels=labels,
                       embeddings=X, top_n=10)
        row = {"model": name}
        row.update(met)
        rows.append(row)
        print(" ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)

    df = pd.DataFrame(rows).set_index("model")
    cols = ["n_topics", "outlier_ratio", "npmi", "umass", "diversity",
            "ari", "nmi", "ari_inliers", "nmi_inliers", "silhouette"]
    print("\n===== QUALITY FILTER ABLATION =====")
    print(df[cols].round(3).to_string())
    df.to_csv("results_ablation_qfilter.csv")
    return df


if __name__ == "__main__":
    main()
