import numpy as np

from evaluation.harness import CachedDocEmbedding, run_comparison
from todds import HashEmbedding, TopicModel


def test_run_comparison_offline(synthetic_corpus):
    texts, labels = synthetic_corpus
    texts = texts[:120]
    labels = labels[:120]
    emb = HashEmbedding(dimensions=128, seed=1)
    X = emb.encode(texts)
    cached = CachedDocEmbedding(emb, texts, X)
    models = {
        "todds-odds": lambda: TopicModel(embedding=cached, vectorizer="odds",
                                         min_df=2, max_df=0.9, min_topic_size=5,
                                         window_size=8, k=3, ci=0.5, verbose=False),
        "todds-tfidf": lambda: TopicModel(embedding=cached, vectorizer="tfidf",
                                          min_df=2, max_df=0.9, min_topic_size=5,
                                          threshold=0.0, window_size=8, k=3,
                                          verbose=False),
        "todds-bm25": lambda: TopicModel(embedding=cached, vectorizer="bm25",
                                         min_df=2, max_df=0.9, min_topic_size=5,
                                         threshold=0.0, window_size=8, k=3,
                                         verbose=False),
    }
    df = run_comparison(texts, labels=labels, models=models, lang="en",
                        min_df=2, max_df=0.9, top_n=5, verbose=False)
    assert list(df.index) == ["todds-odds", "todds-tfidf", "todds-bm25"]
    for col in ["npmi", "umass", "diversity", "n_topics", "outlier_ratio",
                    "ari", "nmi", "runtime_s"]:
        assert col in df.columns
    assert (df["n_topics"] >= 1).all()


def test_cached_embedding_matches():
    emb = HashEmbedding(dimensions=32, seed=2)
    texts = ["hello world", "foo bar", "hello foo"]
    X = emb.encode(texts)
    cached = CachedDocEmbedding(emb, texts, X)
    assert np.array_equal(cached.encode(texts), X)                    # cache hit
    # deduplicated / reordered requests are served from the cache too (no re-encode)
    assert np.array_equal(cached.encode(texts[::-1]), X[::-1])
    dup = CachedDocEmbedding(None, texts + texts[:1], np.vstack([X, X[:1]]))
    assert dup.encode(texts).shape == X.shape   # base=None would crash on a miss
    other = cached.encode(["brand new text"])  # miss -> delegates
    assert other.shape == (1, 32)
