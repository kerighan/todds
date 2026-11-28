import numpy as np
import pytest

from todds import TopicModel, get_topics

BASE = dict(min_df=2, max_df=1.0, min_topic_size=5, window_size=8, verbose=False)


def test_pipeline_end_to_end(synthetic_corpus, embedder):
    texts, labels = synthetic_corpus
    res = TopicModel(embedding=embedder, top_n_words=5, **BASE).fit(texts)
    assert len(res.doc_topics) == len(texts)
    assert set(res.topics.columns) >= {"topic", "n_docs", "quality", "keywords", "docs"}
    assert res.topics.n_docs.sum() == len(texts)
    assert set(res.doc_topics.tolist()) - {-1} == set(res.topics.topic.tolist()) - {-1}
    assert len(res.topics[res.topics.topic != -1]) >= 2
    for kw in res.topics.loc[res.topics.topic != -1, "keywords"]:
        assert kw and all(isinstance(w, str) for w in kw)
    for name in ("doc_scores", "doc_confidence", "doc_ppr_share", "doc_significance",
                 "doc_persistence", "doc_probability"):
        assert len(getattr(res, name)) == len(texts)
    assert ((res.doc_probability >= 0) & (res.doc_probability <= 1)).all()
    assert res.params["timings"]["hierarchy_s"] >= 0


def test_fit_is_deterministic(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    a = TopicModel(embedding=embedder, seed=3, **BASE).fit(texts)
    b = TopicModel(embedding=embedder, seed=3, **BASE).fit(texts)
    assert np.array_equal(a.doc_topics, b.doc_topics)


def test_get_topics(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    df = get_topics(texts, embedding=embedder, **{k: v for k, v in BASE.items() if k != "verbose"})
    assert {"topic", "keywords"} <= set(df.columns)


def test_membership_modes(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    noise = ["zzz qqq www " + " ".join(f"rare{i}{j}" for j in range(8)) for i in range(12)]
    keep_all = TopicModel(embedding=embedder, membership=None, **BASE).fit(texts + noise)
    for mode, kw in (("calibrated", dict(membership_threshold=0.5)),
                     ("pvalue", dict(membership_alpha=0.05))):
        filt = TopicModel(embedding=embedder, membership=mode, **kw, **BASE).fit(texts + noise)
        assert (filt.doc_topics == -1).sum() >= (keep_all.doc_topics == -1).sum()
    strict = TopicModel(embedding=embedder, membership_threshold=0.9, **BASE).fit(texts + noise)
    loose = TopicModel(embedding=embedder, membership_threshold=0.1, **BASE).fit(texts + noise)
    assert (strict.doc_topics == -1).sum() >= (loose.doc_topics == -1).sum()
    with pytest.raises(ValueError):
        TopicModel(embedding=embedder, membership="nope")


def test_hierarchy_table_and_outlier_reassignment(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    res = TopicModel(embedding=embedder, membership="pvalue", membership_alpha=0.05, **BASE).fit(texts)
    inl = res.doc_topics >= 0
    assert ((res.doc_significance > 0) & (res.doc_significance <= 1)).all()
    h = res.hierarchy()
    assert {"node", "parent", "n_docs", "stability", "topic", "keywords"} <= set(h.columns)
    assert set(h.topic) - {-1} == set(res.doc_topics.tolist()) - {-1}
    y = res.reassign_outliers()
    assert (y >= 0).all() and (y[inl] == res.doc_topics[inl]).all()
    assert (res.doc_topics == -1).sum() == (~inl).sum()        # result left untouched


def test_min_topic_size_scales_with_corpus(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    m = TopicModel(embedding=embedder, min_df=2, max_df=1.0, window_size=8, verbose=False)
    m.fit(texts)
    assert m._min_size == 10                       # 200 docs: floor of 10
    m.fit(texts * 15)                              # 3 000 docs -> 15
    assert m._min_size == 15


def test_options(synthetic_corpus, embedder):
    texts, _ = synthetic_corpus
    for kw in (dict(stemmer="snowball"), dict(bigrams=0.3), dict(sharpen="jaccard"),
               dict(lexical_weight=0.0), dict(kw_dedup=True), dict(n_neighbors=15)):
        res = TopicModel(embedding=embedder, **kw, **BASE).fit(texts)
        assert len(res.topics[res.topics.topic != -1]) >= 2


def test_fit_with_uncopyable_embedder(synthetic_corpus, embedder):
    import threading
    texts, _ = synthetic_corpus

    class Locked:
        dimensions = embedder.dimensions
        lock = threading.RLock()

        def encode(self, texts, show_progress=False):
            return embedder.encode(texts)

    res = TopicModel(embedding=Locked(), **BASE).fit(texts)
    assert "embedding" not in res.params


def test_degenerate_corpora_do_not_crash(embedder):
    # no usable vocabulary (digits only), and a corpus smaller than a topic
    res = TopicModel(embedding=embedder, verbose=False).fit([f"{i} {i + 1} {i + 2}" for i in range(40)])
    assert len(res.doc_topics) == 40
    res = TopicModel(embedding=embedder, verbose=False).fit(["apple banana fruit", "goal match team"])
    assert (res.doc_topics == -1).all() and len(res.topics) == 1
