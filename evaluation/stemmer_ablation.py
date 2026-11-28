"""Ablation: does Snowball stemming help? Compares stemmer=lemmatize/snowball/none
on the same corpus with todds-bm25 (documents embedded once, shared cache).

Run:  python -m evaluation.stemmer_ablation --sample-size 1000
"""

from __future__ import annotations

import argparse

import numpy as np

from todds import TopicModel, make_embedder
from todds.preprocessing import preprocess
from todds.metrics import evaluate

from .datasets import load_20newsgroups
from .harness import CachedDocEmbedding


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
    for stemmer in ["lemmatize", "snowball", "none"]:
        print(f"=== stemmer={stemmer} ===", flush=True)
        model = TopicModel(embedding=emb, vectorizer="bm25", stemmer=stemmer,
                           assign="centroid", outlier_mode="quantile",
                           outlier_quantile=0.05, min_topic_size=10, k=3,
                           seed=args.seed, verbose=False)
        res = model.fit(texts)
        tokenized = preprocess(texts, lang="en", min_df=5, max_df=0.3,
                               max_features=20000, stemmer=stemmer)
        kw = [list(k)[:10] for k in res.topics.loc[res.topics.topic != -1, "keywords"]]
        m = evaluate(res.doc_topics, kw, tokenized=tokenized, labels=labels,
                     embeddings=X, top_n=10)
        row = {"stemmer": stemmer, "vocab_size": len({t for d in tokenized for t in d})}
        row.update(m)
        rows.append(row)
        print(" ", row, flush=True)

    import pandas as pd
    df = pd.DataFrame(rows).set_index("stemmer")
    print("\n===== STEMMER ABLATION =====")
    print(df[["vocab_size", "n_topics", "outlier_ratio", "npmi", "umass",
              "ari", "nmi", "ari_inliers", "nmi_inliers", "silhouette"]].round(3).to_string())
    return df


if __name__ == "__main__":
    main()
