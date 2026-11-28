"""Which graph metrics correlate best with the LLM (jev) quality score?

Goal: filter bad assignments WITHOUT the LLM, using graph metrics as proxy.

Per document we compute features:
  conf          : embedding assignment confidence (max cosine to topic centroid)
  deg / wdeg    : (weighted) degree of the doc node in the graph
  pagerank, eigenvector, closeness, harmonic, betweenness(approx): doc centralities in G
  topic_wdeg    : weighted degree of the doc inside its topic subgraph
  topic_fit     : share of the doc's edge weight going to its topic's words
Then we judge a sample with aiquery/ask_jev (score 0..1) and compute Spearman/Pearson
of each feature vs judge score, plus a Ridge/GBM combination, and finally measure
ARI/NMI when filtering docs by the predicted score.

Run:
  OPENROUTER_API_KEY=... python -m evaluation.centrality_analysis --sample-size 1000 --per-topic 5
"""

from __future__ import annotations

import argparse
import os

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, KFold

from todds import TopicModel, make_embedder
from todds.preprocessing import preprocess

from .datasets import load_20newsgroups
from .harness import CachedDocEmbedding
from .llm_judge import build_questions, make_state, judge_samples


def doc_features(res, texts) -> pd.DataFrame:
    G = res.graph
    dt = res.doc_topics
    n_docs = len(texts)
    conf = np.asarray(res.doc_scores)

    deg = dict(G.degree())
    wdeg = {n: 0.0 for n in G.nodes}
    for u, v, d in G.edges(data=True):
        wdeg[u] += d["weight"]
        wdeg[v] += d["weight"]
    pr = nx.pagerank(G, weight="weight")
    try:
        ev = nx.eigenvector_centrality(G, weight="weight", max_iter=2000)
    except nx.PowerIterationFailedConvergence:
        ev = nx.degree_centrality(G)
    clo = nx.closeness_centrality(G)
    har = nx.harmonic_centrality(G)
    try:
        bet = nx.betweenness_centrality(G, k=200, weight="weight", seed=0, normalized=True)
    except Exception:
        bet = {n: 0.0 for n in G.nodes}

    # per-topic subgraph features
    topic_wdeg = np.zeros(n_docs)
    topic_fit = np.zeros(n_docs)
    for t in sorted(set(dt) - {-1}):
        docs = np.where(dt == t)[0]
        nodes = set(int(d) for d in docs)
        for d in docs:
            nodes.update(n for n in G.neighbors(int(d)) if isinstance(n, str))
        H = nx.subgraph(G, list(nodes))
        words_t = {n for n in H.nodes if isinstance(n, str)}
        for d in docs:
            dd = int(d)
            w_tot, w_topic = 0.0, 0.0
            for m, data in G[dd].items():
                w_tot += data["weight"]
                if m in words_t:
                    w_topic += data["weight"]
            topic_wdeg[d] = w_topic
            topic_fit[d] = w_topic / w_tot if w_tot > 0 else 0.0

    rows = []
    for d in range(n_docs):
        rows.append({
            "doc": d, "topic": int(dt[d]), "conf": float(conf[d]),
            "deg": deg.get(d, 0), "wdeg": wdeg.get(d, 0.0),
            "pagerank": pr.get(d, 0.0), "eigenvector": ev.get(d, 0.0),
            "closeness": clo.get(d, 0.0), "harmonic": har.get(d, 0.0),
            "betweenness": bet.get(d, 0.0),
            "topic_wdeg": topic_wdeg[d], "topic_fit": topic_fit[d],
        })
    return pd.DataFrame(rows).set_index("doc")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--per-topic", type=int, default=5)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--judge-model", default=os.getenv("DECISION_MODEL", "liquid/d1.2-ultra"))
    p.add_argument("--api-key", default=os.getenv("OPENROUTER_API_KEY"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if not args.api_key:
        raise SystemExit("set OPENROUTER_API_KEY or pass --api-key")

    ds = load_20newsgroups(sample_size=args.sample_size, seed=args.seed)
    texts, labels = ds.texts, np.array(ds.labels)
    base = make_embedder(args.embedding)
    X = base.encode(texts, show_progress=True)
    emb = CachedDocEmbedding(base, texts, X)

    print("=== fit hybrid_sem + soft AA ===", flush=True)
    m = TopicModel(embedding=emb, vectorizer="bm25", stemmer="none", nr_topics=20,
                   min_topic_size=5, assign="centroid", outlier_mode="quantile",
                   outlier_quantile=0.05, agg_mode="hybrid", semantic_edges=True,
                   aa_reweight=True, aa_gamma=0.3, aa_community_only=True,
                   k=3, seed=args.seed, verbose=False)
    res = m.fit(texts)
    feats = doc_features(res, texts)
    feats["gold"] = labels
    kw = {int(r.topic): list(r.keywords)[:10]
          for _, r in res.topics.iterrows() if r.topic != -1}

    # judge a sample
    rng = np.random.default_rng(args.seed)
    inl = np.where(res.doc_topics != -1)[0]
    samples = []
    for t in sorted(set(res.doc_topics[inl].tolist())):
        docs = np.where(res.doc_topics == t)[0]
        pick = rng.choice(docs, size=min(args.per_topic, len(docs)), replace=False)
        samples += [int(d) for d in pick]
    print(f"=== judge {len(samples)} docs ===", flush=True)
    states = [make_state(kw[int(res.doc_topics[d])], texts[d]) for d in samples]
    verdicts = judge_samples(states, args.api_key, args.judge_model)
    jdf = pd.DataFrame({"doc": samples,
                        "judge_choice": [v[0] for v in verdicts],
                        "judge_score": [v[1] for v in verdicts]})
    feats = feats.join(jdf.set_index("doc"))
    judged = feats.dropna(subset=["judge_score"]).copy()
    print(f"judged: {len(judged)} docs, mean score {judged.judge_score.mean():.3f}")

    # correlations (drop constant features, e.g. topic_fit when always 1)
    feat_cols = [c for c in feats.columns
                 if c not in ("topic", "gold", "judge_choice", "judge_score")
                 and judged[c].nunique() > 1]
    rows = []
    for c in feat_cols:
        rho, pr_ = spearmanr(judged[c], judged.judge_score)
        pear, pp = pearsonr(judged[c], judged.judge_score)
        rows.append({"feature": c, "spearman": rho, "p_spearman": pr_, "pearson": pear})
    corr = pd.DataFrame(rows).sort_values("spearman", ascending=False)
    print("\n===== FEATURE vs JUDGE SCORE (spearman) =====")
    print(corr.round(3).to_string(index=False))

    # combination models (cross-validated prediction of judge score)
    Xf = judged[feat_cols].values
    y = judged.judge_score.values
    kf = KFold(5, shuffle=True, random_state=args.seed)
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 20))
    pred_r = cross_val_predict(ridge, Xf, y, cv=kf)
    gbm = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                    random_state=args.seed)
    pred_g = cross_val_predict(gbm, Xf, y, cv=kf)
    for name, pred in [("ridge", pred_r), ("gbm", pred_g)]:
        rho, _ = spearmanr(pred, y)
        print(f"combo {name}: spearman(pred, judge) = {rho:.3f}")
    gbm.fit(Xf, y)
    imp = pd.Series(gbm.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print("\ngbm feature importance:\n", imp.round(3).to_string())

    # filtering: keep docs whose PREDICTED score is above a quantile, measure ARI/NMI
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    all_feats = feats[feat_cols].values
    pred_all = gbm.predict(all_feats)
    feats["pred_score"] = pred_all
    inl_mask = feats.topic != -1
    print("\n===== FILTERING BY PREDICTED SCORE (inliers only) =====")
    for q in [0.0, 0.3, 0.5, 0.7]:
        thr = np.quantile(pred_all[inl_mask.values], q)
        keep = inl_mask & (pred_all >= thr)
        sub = feats[keep]
        ari = adjusted_rand_score(sub.gold, sub.topic)
        nmi = normalized_mutual_info_score(sub.gold, sub.topic)
        # judge precision on kept vs dropped samples
        kept_j = judged[judged.index.isin(list(sub.index))]
        prec_kept = (kept_j.judge_choice == "oui").mean() if len(kept_j) else float("nan")
        print(f"keep top {100-int(q*100):3d}%: n={keep.sum():4d}  ARI={ari:.3f}  NMI={nmi:.3f}  "
              f"judge_prec_kept={prec_kept:.3f}")

    feats.to_csv("results_centrality_features.csv")
    corr.to_csv("results_centrality_corr.csv", index=False)
    print("\nwritten to results_centrality_features.csv / results_centrality_corr.csv")
    return feats, corr


if __name__ == "__main__":
    main()
