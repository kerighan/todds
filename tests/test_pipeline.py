import numpy as np
import pytest

from todds import TopicModel, get_topics


def test_pipeline_end_to_end(synthetic_corpus, embedder):
    texts, labels = synthetic_corpus
    model = TopicModel(embedding=embedder, vectorizer="odds", min_df=2, max_df=0.9,
                       min_topic_size=5, top_n_words=5, window_size=8, k=3,
                       ci=0.5, seed=0, verbose=False)
    res = model.fit(texts)
    assert len(res.doc_topics) == len(texts)
    assert set(res.topics.columns) >= {"topic", "n_docs", "keywords", "docs"}
    assert res.topics.n_docs.sum() == len(texts)
    # topic ids in doc_topics and in the topics table must match exactly
    assert set(res.doc_topics.tolist()) - {-1} == set(res.topics.topic.tolist()) - {-1}
    assert res.doc_scores is not None and len(res.doc_scores) == len(texts)
    # we expect several topics recovered (not necessarily exactly 5)
    assert len(res.topics[res.topics.topic != -1]) >= 2
    # keywords are non-empty strings
    for kw in res.topics.loc[res.topics.topic != -1, "keywords"]:
        assert kw and all(isinstance(w, str) for w in kw)


def test_pipeline_tfidf(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    model = TopicModel(embedding=embedder, vectorizer="tfidf", min_df=2, max_df=0.9,
                       min_topic_size=5, threshold=0.0, window_size=8, k=3,
                       seed=0, verbose=False)
    res = model.fit(texts)
    assert len(res.doc_topics) == len(texts)


def test_pipeline_bm25(synthetic_corpus, embedder):
    texts, labels = synthetic_corpus
    model = TopicModel(embedding=embedder, vectorizer="bm25", min_df=2, max_df=0.9,
                       min_topic_size=5, threshold=0.0, window_size=8, k=3,
                       bm25_k1=1.2, bm25_b=0.75, seed=0, verbose=False)
    res = model.fit(texts)
    assert len(res.doc_topics) == len(texts)
    assert "graph_s" in res.params["timings"]
    assert res.params["vectorizer"] == "bm25"
    from sklearn.metrics import adjusted_rand_score
    assert adjusted_rand_score(labels, res.doc_topics) > 0.3


def test_get_topics_compat(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus[:80]
    df = get_topics(texts, embedding=embedder, vectorizer="odds", min_df=2,
                    max_df=0.9, min_topic_size=5, window_size=8, k=3, ci=0.5)
    assert "keywords" in df.columns and "topic" in df.columns


def test_assignment_consistency(synthetic_corpus, embedder):
    texts, labels = synthetic_corpus
    model = TopicModel(embedding=embedder, vectorizer="odds", min_df=2, max_df=0.9,
                       min_topic_size=5, window_size=8, k=3, ci=0.5,
                       seed=0, verbose=False)
    res = model.fit(texts)
    # ARI vs gold labels should be clearly better than random on this easy corpus
    from sklearn.metrics import adjusted_rand_score
    ari = adjusted_rand_score(labels, res.doc_topics)
    assert ari > 0.3


def test_centroid_refinement(synthetic_corpus, embedder):
    from sklearn.metrics import adjusted_rand_score
    texts, labels = synthetic_corpus
    common = dict(embedding=embedder, vectorizer="bm25", min_df=2, max_df=0.9,
                  min_topic_size=5, threshold=0.0, window_size=8, k=3,
                  seed=0, verbose=False)
    kw = TopicModel(assign="keywords", **common).fit(texts)
    ce = TopicModel(assign="centroid", outlier_mode="quantile", outlier_quantile=0.05,
                    refine_iters=5, **common).fit(texts)
    ari_kw = adjusted_rand_score(labels, kw.doc_topics)
    ari_ce = adjusted_rand_score(labels, ce.doc_topics)
    # centroid refinement stays competitive, and quantile mode caps outliers at ~5%
    assert ari_ce > 0.5
    assert ari_ce >= ari_kw - 0.15
    assert (ce.doc_topics == -1).mean() <= 0.10


def test_pipeline_numbers_entities(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    boosted = [t + f" {15000 + i} morts à Paris" for i, t in enumerate(texts)]
    model = TopicModel(embedding=embedder, vectorizer="bm25", min_df=1, max_df=1.0,
                       min_topic_size=5, threshold=0.0, window_size=8, k=3,
                       numbers=True, entities=True, special_boost=2.0,
                       seed=0, verbose=False)
    res = model.fit(boosted)
    assert len(res.doc_topics) == len(boosted)
    vocab = {n for n in res.graph.nodes if isinstance(n, str)}
    assert any(w.startswith(("num:", "num~:")) for w in vocab)  # number tokens present
    assert any(w.startswith("num~:") for w in vocab)             # shared buckets link close values
    assert "ent:paris" in vocab


def test_agg_modes_and_semantic_edges(synthetic_corpus, embedder):
    texts, labels = synthetic_corpus
    for agg_mode, sem in [("centroid", False), ("hybrid", False), ("keywords", True),
                          ("hybrid", True)]:
        model = TopicModel(embedding=embedder, vectorizer="bm25", min_df=2, max_df=1.0,
                           min_topic_size=5, threshold=0.0, window_size=8, k=3,
                           agg_mode=agg_mode, semantic_edges=sem, sem_k=3,
                           sem_min_sim=0.0, seed=0, verbose=False)
        res = model.fit(texts)
        assert len(res.doc_topics) == len(texts)
        assert res.topics.n_docs.sum() == len(texts)


def test_quality_filter(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    base = dict(embedding=embedder, vectorizer="bm25", min_df=2, max_df=1.0,
                min_topic_size=5, threshold=0.0, window_size=8, k=3, seed=0,
                verbose=False)
    m0 = TopicModel(**base)
    m1 = TopicModel(quality_metric="membership", quality_quantile=0.3, **base)
    r0, r1 = m0.fit(texts), m1.fit(texts)
    # filter drops ~30% of inliers into outliers
    assert (r1.doc_topics == -1).sum() > (r0.doc_topics == -1).sum()
    # ids stay coherent
    assert set(r1.doc_topics.tolist()) - {-1} == set(r1.topics.topic.tolist()) - {-1}


def test_pipeline_disconnected_graph(embedder):
    # two disjoint vocabularies -> disconnected co-occurrence graph
    rng = np.random.default_rng(1)
    A = ["alpha", "bravo", "charlie", "delta"]
    B = ["zulu", "yankee", "xray", "whisky"]
    texts = ([" ".join(rng.choice(A, size=12)) for _ in range(30)]
             + [" ".join(rng.choice(B, size=12)) for _ in range(30)]
             + ["totally unrelated gibberish qqq"])  # isolated doc
    model = TopicModel(embedding=embedder, vectorizer="bm25", min_df=1, max_df=1.0,
                       min_topic_size=3, threshold=0.0, window_size=2, k=1,
                       outlier_mode="quantile", outlier_quantile=0.05,
                       seed=0, verbose=False)
    res = model.fit(texts)
    import networkx as nx
    assert nx.number_connected_components(res.graph) >= 2  # really disconnected
    assert len(res.doc_topics) == len(texts)
    assert set(res.doc_topics.tolist()) - {-1} == set(res.topics.topic.tolist()) - {-1}
    # the isolated gibberish doc ends up an outlier
    assert res.doc_topics[-1] == -1


def test_stemmer_option(synthetic_corpus, embedder):
    from todds.preprocessing import preprocess
    texts, _ = synthetic_corpus
    a = preprocess(texts[:50], lang="en", min_df=1, max_df=1.0, stemmer="snowball")
    b = preprocess(texts[:50], lang="en", min_df=1, max_df=1.0, stemmer="none")
    assert len(a) == len(b) == 50
    # snowball reduces vocabulary vs raw tokens
    va = {t for d in a for t in d}
    vb = {t for d in b for t in d}
    assert len(va) <= len(vb)


def test_fit_with_uncopyable_embedder(synthetic_corpus, embedder):
    """API embedders hold locks / sockets: fit must never deep-copy the embedder."""
    import threading
    texts, _ = synthetic_corpus

    class Locked:
        def __init__(self):
            self.lock = threading.RLock()

        def encode(self, t, **kw):
            return embedder.encode(t)

    res = TopicModel(embedding=Locked(), min_df=2, max_df=0.9, min_topic_size=5,
                     window_size=8, verbose=False).fit(texts)
    assert len(res.doc_topics) == len(texts)


def test_membership_scores(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    res = TopicModel(embedding=embedder, min_df=2, max_df=1.0, min_topic_size=5,
                     window_size=8, verbose=False).fit(texts)
    inl = res.doc_topics >= 0
    assert ((res.doc_scores[inl] > 0) & (res.doc_scores[inl] <= 1)).all()
    assert (res.doc_scores[~inl] == 0).all()
    assert ((res.doc_ppr_share >= 0) & (res.doc_ppr_share <= 1 + 1e-9)).all()
    assert "quality" in res.topics.columns
    # docs of each topic are listed by decreasing membership
    for _, row in res.topics[res.topics.topic >= 0].iterrows():
        s = res.doc_scores[row.docs]
        assert (np.diff(s) <= 1e-12).all()


def test_legacy_centrality_quality_filter(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    res = TopicModel(embedding=embedder, min_df=2, max_df=1.0, min_topic_size=5,
                     window_size=8, quality_metric="eigenvector", quality_quantile=0.2,
                     verbose=False).fit(texts)
    assert (res.doc_topics == -1).mean() >= 0.15


def test_hierarchical_and_flat_modes(synthetic_corpus, embedder):
    from sklearn.metrics import adjusted_rand_score
    texts, labels = synthetic_corpus
    base = dict(embedding=embedder, min_df=2, max_df=1.0, min_topic_size=5, window_size=8,
                verbose=False)
    h = TopicModel(**base).fit(texts)                               # default: hierarchical
    assert h.tree is not None and h.doc_persistence is not None
    assert adjusted_rand_score(labels, h.doc_topics) > 0.5
    f = TopicModel(clustering="flat", **base).fit(texts)
    assert f.tree is None and f.doc_persistence is None
    n = TopicModel(nr_topics=5, **base).fit(texts)                  # nr_topics forces flat
    assert n.tree is None and n.doc_topics.max() + 1 <= 5


def test_significance_filter_hierarchy_table_and_outlier_reassignment(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    noise = ["zzz qqq www " + " ".join(f"rare{i}{j}" for j in range(8)) for i in range(12)]
    base = dict(embedding=embedder, min_df=2, max_df=1.0, min_topic_size=5, window_size=8,
                verbose=False)
    keep_all = TopicModel(membership_alpha=None, **base).fit(texts + noise)
    filt = TopicModel(membership_alpha=0.05, **base).fit(texts + noise)
    assert (filt.doc_topics == -1).sum() >= (keep_all.doc_topics == -1).sum()
    inl = filt.doc_topics >= 0
    assert ((filt.doc_significance > 0) & (filt.doc_significance <= 1)).all()
    assert (filt.doc_significance[~inl] == 1).all()
    h = filt.hierarchy()
    assert {"node", "parent", "n_docs", "stability", "topic", "keywords"} <= set(h.columns)
    assert set(h.topic) - {-1} == set(filt.doc_topics.tolist()) - {-1}
    y = filt.reassign_outliers()
    assert (y >= 0).all() and (y[inl] == filt.doc_topics[inl]).all()
    assert (filt.doc_topics == -1).sum() == (~inl).sum()        # result left untouched


def test_min_topic_size_scales_with_corpus(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    m = TopicModel(embedding=embedder, min_df=2, max_df=1.0, window_size=8, verbose=False)
    m.fit(texts)
    assert m._min_size == 10                       # 200 docs: floor of 10
    m.fit(texts * 15)                              # 3 000 docs -> 15
    assert m._min_size == 15
    m2 = TopicModel(embedding=embedder, min_df=2, max_df=1.0, window_size=8,
                    min_topic_size=7, verbose=False)
    m2.fit(texts)
    assert m2._min_size == 7
