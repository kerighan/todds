"""Assignment-quality analysis: is a low-confidence assignment a bad assignment?

For each model run we compute:
  1. ARI / NMI vs confidence quantile: keep only inlier docs with
     confidence >= q, for q in {0, .5, .7, .8, .9, .95} -> if ARI rises with q,
     low-confidence assignments are indeed worse.
  2. Per-topic purity (share of gold-majority label) vs mean confidence of the
     topic -> Spearman correlation.
  3. Confidence distribution of outliers vs inliers.

Run:  python -m evaluation.quality_analysis --sample-size 1000
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from todds import TopicModel, make_embedder
from todds.preprocessing import preprocess

from .datasets import load_20newsgroups
from .harness import CachedDocEmbedding

CONFIGS = [
    ("hybrid_sem-q05", dict(agg_mode="hybrid", semantic_edges=True,
                            outlier_mode="quantile", outlier_quantile=0.05)),
    ("hybrid_sem-fix02", dict(agg_mode="hybrid", semantic_edges=True,
                              outlier_mode="fixed", outlier_max_sim=0.2)),
    ("base-q05", dict(agg_mode="keywords", semantic_edges=False,
                      outlier_mode="quantile", outlier_quantile=0.05)),
]


def confidence_curve(res, labels):
    conf = np.asarray(res.doc_scores)
    inl = res.doc_topics != -1
    rows = []
    for q in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95]:
        thr = np.quantile(conf[inl], q) if inl.any() else 0.0
        sel = inl & (conf >= thr)
        if sel.sum() > 10 and len(set(labels[sel])) > 1 and len(set(res.doc_topics[sel])) > 1:
            ari = adjusted_rand_score(labels[sel], res.doc_topics[sel])
            nmi = normalized_mutual_info_score(labels[sel], res.doc_topics[sel])
        else:
            ari = nmi = np.nan
        rows.append({"conf_quantile": q, "kept_docs": int(sel.sum()),
                     "ari": ari, "nmi": nmi, "mean_conf": float(conf[sel].mean()) if sel.any() else np.nan})
    return pd.DataFrame(rows)


def topic_quality(res, labels):
    conf = np.asarray(res.doc_scores)
    rows = []
    for t in sorted(set(res.doc_topics) - {-1}):
        docs = np.where(res.doc_topics == t)[0]
        labs = labels[docs]
        purity = np.bincount(labs).max() / len(docs)
        rows.append({"topic": int(t), "size": len(docs), "purity": purity,
                     "mean_conf": float(conf[docs].mean()),
                     "min_conf": float(conf[docs].min())})
    df = pd.DataFrame(rows)
    rho, pval = spearmanr(df.mean_conf, df.purity) if len(df) > 2 else (np.nan, np.nan)
    return df, rho, pval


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

    all_curves, all_topics = [], []
    for name, over in CONFIGS:
        print(f"=== {name} ===", flush=True)
        model = TopicModel(embedding=emb, vectorizer="bm25", stemmer="none",
                           nr_topics=20, min_topic_size=5, assign="centroid",
                           k=3, seed=args.seed, verbose=False, **over)
        res = model.fit(texts)
        curve = confidence_curve(res, labels)
        curve["model"] = name
        all_curves.append(curve)
        tq, rho, pval = topic_quality(res, labels)
        tq["model"] = name
        all_topics.append(tq)
        conf = np.asarray(res.doc_scores)
        inl = res.doc_topics != -1
        print(f"  outliers: {int((~inl).sum())} docs, mean_conf={conf[~inl].mean():.3f} | "
              f"inliers: {int(inl.sum())}, mean_conf={conf[inl].mean():.3f}")
        print(f"  spearman(mean_conf_topic, purity_topic) = {rho:.3f} (p={pval:.2g})")
        print(curve.round(3).to_string(index=False))

    curves = pd.concat(all_curves).reset_index(drop=True)
    topics = pd.concat(all_topics).reset_index(drop=True)
    curves.to_csv("results_quality_curves.csv", index=False)
    topics.to_csv("results_quality_topics.csv", index=False)

    # plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for name, g in curves.groupby("model"):
            axes[0].plot(g.conf_quantile, g.ari, marker="o", label=f"{name} ARI")
            axes[0].plot(g.conf_quantile, g.nmi, marker="s", ls="--", label=f"{name} NMI")
        axes[0].set_xlabel("confidence quantile kept (inliers only)")
        axes[0].set_ylabel("score vs gold labels")
        axes[0].set_title("ARI / NMI vs assignment confidence")
        axes[0].legend(fontsize=7)
        for name, g in topics.groupby("model"):
            axes[1].scatter(g.mean_conf, g.purity, s=20 + g["size"], alpha=0.6, label=name)
        axes[1].set_xlabel("mean topic confidence (cosine to centroid)")
        axes[1].set_ylabel("topic purity (gold-majority share)")
        axes[1].set_title("Topic purity vs confidence (bubble = size)")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig("results_quality.png", dpi=130)
        print("\nplot written to results_quality.png")
    except ImportError:
        print("matplotlib not available, CSVs still written")

    print("\n===== CONFIDENCE CURVES =====")
    print(curves.round(3).to_string(index=False))
    print("\n===== TOPIC PURITY vs CONF (spearman per model) =====")
    for name, g in topics.groupby("model"):
        rho, pval = spearmanr(g.mean_conf, g.purity)
        print(f"{name:20s} rho={rho:+.3f} p={pval:.2g}  "
              f"purity: low-conf topics={g[g.mean_conf < g.mean_conf.quantile(.33)].purity.mean():.3f} "
              f"high-conf={g[g.mean_conf > g.mean_conf.quantile(.66)].purity.mean():.3f}")
    return curves, topics


if __name__ == "__main__":
    main()
