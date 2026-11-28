"""Ablation: number normalization + entity boost on top of the winning recipe.

Usage:
  python -m evaluation.feature_ablation --dataset 20news --sample-size 1000
  python -m evaluation.feature_ablation --dataset news        # synthetic news-events corpus

Configs: baseline / +numbers / +entities / +num+ent, each at special_boost 1 and 2,
plus BERTopic reference. `boost=1` isolates the vocabulary effect from the boost.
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


def news_corpus(seed: int = 0, n_per_event: int = 12):
    """Synthetic press-like corpus: each event = proper-noun place + casualty figure,
    with the figure written in different formats ('15 000' / '15k' / '15000')."""
    rng = np.random.default_rng(seed)
    events = [("Marseille", 15000), ("Paris", 130), ("Lyon", 3200), ("Bordeaux", 42000),
              ("Lille", 800), ("Nice", 77), ("Toulouse", 5600), ("Nantes", 21000)]
    fmts = [lambda n: f"{n:,}".replace(",", " "), lambda n: f"{n}k" if n >= 1000 else str(n),
            lambda n: str(n), lambda n: f"{n} morts"]
    fillers = ["selon les autorités", "le bilan est lourd", "les secours sont sur place",
               "la population est choquée", "une enquête est ouverte", "les hôpitaux mobilisés"]
    texts, labels = [], []
    for i, (ville, n) in enumerate(events):
        for _ in range(n_per_event):
            f = fmts[rng.integers(0, len(fmts))]
            txt = f"Desastre à {ville} : {f(n)}. {ville} déplore les victimes. "
            txt += " ".join(fillers[j] for j in rng.integers(0, len(fillers), size=3))
            texts.append(txt)
            labels.append(i)
    return texts, np.array(labels)


CONFIGS = [
    ("baseline",     False, False, 1.0),
    ("num_b1",       True,  False, 1.0),
    ("num_b2",       True,  False, 2.0),
    ("ent_b1",       False, True,  1.0),
    ("ent_b2",       False, True,  2.0),
    ("num+ent_b1",   True,  True,  1.0),
    ("num+ent_b2",   True,  True,  2.0),
]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["20news", "news"], default="20news")
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--nr-topics", type=int, default=None)
    p.add_argument("--min-topic-size", type=int, default=5)
    p.add_argument("--stemmer", default="none")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.dataset == "20news":
        ds = load_20newsgroups(sample_size=args.sample_size, seed=args.seed)
        texts, labels = ds.texts, np.array(ds.labels)
        nr_topics = args.nr_topics or 20
    else:
        texts, labels = news_corpus(seed=args.seed)
        nr_topics = args.nr_topics or 8

    base = make_embedder(args.embedding)
    X = base.encode(texts, show_progress=True)
    emb = CachedDocEmbedding(base, texts, X)

    rows = []
    for name, numbers, entities, boost in CONFIGS:
        print(f"=== {name} ===", flush=True)
        model = TopicModel(embedding=emb, vectorizer="bm25", stemmer=args.stemmer,
                           nr_topics=nr_topics, min_topic_size=args.min_topic_size,
                           assign="centroid", outlier_mode="quantile",
                           outlier_quantile=0.05,
                           numbers=numbers, entities=entities, special_boost=boost,
                           k=3, seed=args.seed, verbose=False)
        res = model.fit(texts)
        kw = [list(k)[:10] for k in res.topics.loc[res.topics.topic != -1, "keywords"]]
        tokenized = preprocess(texts, lang="en", min_df=2, max_df=0.9,
                               max_features=20000, stemmer=args.stemmer,
                               numbers=numbers, entities=entities)
        m = evaluate(res.doc_topics, kw, tokenized=tokenized, labels=labels,
                     embeddings=X, top_n=10)
        row = {"model": name,
               "num_tok": sum(t.startswith(("num:", "num~:")) for d in tokenized for t in d),
               "ent_tok": sum(t.startswith("ent:") for d in tokenized for t in d)}
        row.update(m)
        rows.append(row)
        print(" ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)

    # BERTopic reference
    print("=== bertopic ===", flush=True)
    bt = make_bertopic(emb, min_topic_size=args.min_topic_size, seed=args.seed)
    topics, _ = bt.fit_transform(texts)
    topics = np.asarray(topics)
    kw = [[w for w, _ in bt.get_topic(int(t))[:10]] for t in sorted(set(topics) - {-1})]
    tokenized = preprocess(texts, lang="en", min_df=2, max_df=0.9, stemmer=args.stemmer)
    m = evaluate(topics, kw, tokenized=tokenized, labels=labels, embeddings=X, top_n=10)
    row = {"model": "bertopic", "num_tok": 0, "ent_tok": 0}
    row.update(m)
    rows.append(row)

    df = pd.DataFrame(rows).set_index("model")
    cols = ["num_tok", "ent_tok", "n_topics", "outlier_ratio", "npmi", "umass",
            "diversity", "ari", "nmi", "ari_inliers", "nmi_inliers", "silhouette"]
    print(f"\n===== FEATURE ABLATION ({args.dataset}) =====")
    print(df[cols].round(3).to_string())
    out = f"results_ablation_{args.dataset}.csv"
    df.to_csv(out)
    print(f"written to {out}")
    return df


if __name__ == "__main__":
    main()
