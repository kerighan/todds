"""Comparison harness: run several topic models on the same corpus and score them.

Default comparison set (all on the same document embeddings, computed once):
- todds        : default recipe (bm25 graph, Leiden, graph-smoothed centroid assignment)
- todds-odds   : same with the log-odds graph weighting
- todds-tfidf  : same with the tf-idf graph weighting
- bertopic     : BERTopic (UMAP + HDBSCAN + c-TF-IDF)
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from todds import TopicModel, evaluate
from todds.preprocessing import preprocess

ModelFactory = Callable[[], object]


def make_bertopic(embedding, min_topic_size: int = 10, nr_topics: str | int = "auto",
                  seed: int = 0):
    """BERTopic wired to an external embedder (OpenAI by default)."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                      metric="cosine", random_state=seed)
    hdbscan_model = HDBSCAN(min_cluster_size=min_topic_size, metric="euclidean",
                            cluster_selection_method="eom",
                            prediction_data=True)
    cv = CountVectorizer(stop_words="english", min_df=2, max_df=0.5,
                         max_features=20000, ngram_range=(1, 2))
    return BERTopic(embedding_model=embedding, umap_model=umap_model,
                    hdbscan_model=hdbscan_model, vectorizer_model=cv,
                    nr_topics=nr_topics, verbose=False)


class CachedDocEmbedding:
    """Wraps an embedder so that documents are embedded once and reused across models.
    Lookup is per text (so deduplicated or reordered requests are still served from the
    cache); unknown strings (vocabulary, keyword lists) go through the real embedder."""

    def __init__(self, base, texts: Sequence[str], X: np.ndarray):
        self.base = base
        self._row = {}
        for i, t in enumerate(texts):
            self._row.setdefault(t, i)
        self._X = X

    def encode(self, texts: Sequence[str], **kw) -> np.ndarray:
        texts = list(texts)
        rows = [self._row.get(t) for t in texts]
        if all(r is not None for r in rows):
            return self._X[rows]
        return self.base.encode(texts, **kw)

    @property
    def total_tokens(self) -> int:
        return getattr(self.base, "total_tokens", 0)


def default_models(embedding, min_topic_size: int = 10, seed: int = 0,
                   include_bertopic: bool = True, stemmer: str = "none",
                   include_variants: bool = True,
                   nr_topics: int | None = None) -> dict[str, ModelFactory]:
    """todds (default recipe) + graph-weighting variants + BERTopic, same embeddings."""
    base = dict(embedding=embedding, min_topic_size=min_topic_size, seed=seed,
                verbose=False, stemmer=stemmer, nr_topics=nr_topics)
    models: dict[str, ModelFactory] = {"todds": lambda: TopicModel(**base)}
    if include_variants:
        models["todds-odds"] = lambda: TopicModel(vectorizer="odds", **base)
        models["todds-tfidf"] = lambda: TopicModel(vectorizer="tfidf", **base)
    if include_bertopic:
        models["bertopic"] = lambda: make_bertopic(
            embedding, min_topic_size=min_topic_size, seed=seed,
            nr_topics=nr_topics if nr_topics is not None else "auto")
    return models


def _run_todds(model, texts, top_n):
    res = model.fit(texts)
    kw = [list(k)[:top_n] for k in res.topics.loc[res.topics.topic != -1, "keywords"]]
    timings = res.params.get("timings", {})
    return res.doc_topics, kw, res.embeddings, timings


def _run_bertopic(model, texts, top_n) -> tuple[np.ndarray, list[list[str]], np.ndarray | None]:
    topics, _probs = model.fit_transform(list(texts))
    topics = np.asarray(topics)
    kw = []
    for t in sorted(set(topics) - {-1}):
        words = model.get_topic(int(t))
        kw.append([w for w, _ in words[:top_n]])
    emb = None
    if hasattr(model, "embedding_model") and hasattr(model.embedding_model, "encode"):
        try:
            emb = model.embedding_model.encode(list(texts))
        except Exception:
            emb = None
    return topics, kw, emb


def reference_graph(texts: Sequence[str], embedding, **kwargs):
    """Partition-independent co-occurrence graph used to score the purity of every model."""
    m = TopicModel(embedding=embedding, verbose=False, **kwargs)
    tok = preprocess(list(texts), lang=m.lang, min_df=m.min_df, max_df=m.max_df,
                     max_features=m.max_features, stemmer=m.stemmer)
    G, _ = m._build_graph(tok, sorted({w for d in tok for w in d}))
    return G


def run_one(name: str, factory: ModelFactory, texts: Sequence[str],
            tokenized: Sequence[Sequence[str]] | None = None,
            labels: np.ndarray | None = None, top_n: int = 10,
            doc_embeddings: np.ndarray | None = None, ref_graph=None) -> dict:
    t0 = time.time()
    model = factory()
    timings = {}
    if isinstance(model, TopicModel):
        doc_topics, keywords, emb, timings = _run_todds(model, texts, top_n)
    else:
        doc_topics, keywords, emb = _run_bertopic(model, texts, top_n)
    runtime = time.time() - t0
    metrics = evaluate(doc_topics, keywords, tokenized=tokenized, labels=labels,
                       embeddings=doc_embeddings if doc_embeddings is not None else emb,
                       top_n=top_n)
    row = {"model": name, "runtime_s": round(runtime, 1)}
    row.update(metrics)
    if ref_graph is not None:  # LLM-free purity on the shared reference graph
        from todds.membership import graph_purity
        y = np.asarray(doc_topics)
        if (y >= 0).any():  # relabel to 0..k-1 (BERTopic ids may have gaps)
            ids = np.unique(y[y >= 0])
            y = np.where(y >= 0, np.searchsorted(ids, np.maximum(y, 0)), -1)
        pure, _ = graph_purity(ref_graph, y)
        row["purity"] = float(pure[y >= 0].mean()) if (y >= 0).any() else float("nan")
        row["pure_docs"] = float(pure.mean())
    if timings:
        row["t_graph_s"] = round(timings.get("graph_s", float("nan")), 2)
    if isinstance(model, TopicModel) and hasattr(model.embedder, "total_tokens"):
        row["embedding_tokens"] = model.embedder.total_tokens
    return row


def run_comparison(
    texts: Sequence[str],
    labels: Sequence[int] | None = None,
    models: dict[str, ModelFactory] | None = None,
    embedding_spec: str = "openai:text-embedding-3-large:512",
    lang: str = "en",
    top_n: int = 10,
    min_df: float = 5,
    max_df: float = 0.3,
    max_features: int | None = 20000,
    min_topic_size: int = 10,
    seed: int = 0,
    include_bertopic: bool = True,
    stemmer: str = "none",
    include_variants: bool = True,
    nr_topics: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run every model in `models` on the same texts and return a metrics DataFrame.

    When `models` is None, the default set (todds-odds / todds-tfidf / bertopic) is
    built on a single shared document embedding (one API call for all models).
    """
    texts = list(texts)
    doc_embeddings = None
    ref_graph = None
    if models is None:
        from todds import make_embedder
        base = make_embedder(embedding_spec)
        if verbose:
            print(f"embedding {len(texts)} docs once ({embedding_spec})...", flush=True)
        X = base.encode(texts, show_progress=verbose)
        emb = CachedDocEmbedding(base, texts, X)
        doc_embeddings = X
        models = default_models(emb, min_topic_size=min_topic_size, seed=seed,
                                include_bertopic=include_bertopic, stemmer=stemmer,
                                include_variants=include_variants, nr_topics=nr_topics)
        ref_graph = reference_graph(texts, emb, stemmer=stemmer)
    # coherence reference corpus: raw (unstemmed) tokens, so that todds and
    # BERTopic keywords are scored on the same vocabulary
    tokenized = preprocess(texts, lang=lang, min_df=min_df, max_df=max_df,
                           max_features=max_features, stemmer="none")
    labels_arr = np.asarray(labels) if labels is not None else None
    rows = []
    for name, factory in models.items():
        if verbose:
            print(f"=== {name} ===", flush=True)
        try:
            rows.append(run_one(name, factory, texts, tokenized=tokenized,
                                labels=labels_arr, top_n=top_n,
                                doc_embeddings=doc_embeddings, ref_graph=ref_graph))
        except Exception as e:  # keep going, record the failure
            print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
            rows.append({"model": name, "error": f"{type(e).__name__}: {e}"})
        if verbose:
            print(f"  -> {rows[-1]}", flush=True)
    df = pd.DataFrame(rows).set_index("model")
    return df


def format_report(df: pd.DataFrame) -> str:
    """Markdown table of the comparison."""
    cols = [c for c in ["runtime_s", "t_graph_s", "n_topics", "outlier_ratio", "purity",
                        "pure_docs", "npmi",
                        "umass", "diversity", "ari", "nmi", "ari_inliers", "nmi_inliers",
                        "silhouette", "mean_topic_size", "embedding_tokens", "error"]
            if c in df.columns]
    out = df[cols].copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].map(lambda v: f"{v:.3f}" if pd.notna(v) else "-")
    try:
        return out.to_markdown()
    except ImportError:
        return out.to_string()
