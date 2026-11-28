"""todds topic model.

Pipeline::

    texts -> preprocess -> embed (X)
          -> BM25 document-word matrix (bipartite graph)
          -> document kNN graph (embedding cosine + BM25 cosine)
          -> Leiden (CPM) resolution filtration -> condensed tree
          -> topics selected by stability (excess of mass, HDBSCAN-like)
          -> keywords (specificity x co-occurrence coherence)
          -> membership (word graph PageRank, embedding, neighbours)
          -> calibrated filter P(belongs) >= threshold -> final topics and keywords
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .assignment import centroids, knn_graph
from .embeddings import CachedEmbedding, Embedder, make_embedder
from .graph import CoGraph, build_cograph
from .hierarchy import stability_clustering
from .keywords import extract_keywords
from .membership import (membership_features, membership_probability, membership_scores,
                         membership_significance, neighbour_agreement, ppr_share, topic_ppr)
from .preprocessing import get_stopwords, preprocess


@dataclass
class TopicResult:
    topics: pd.DataFrame            # columns: topic, n_docs, keywords, docs
    doc_topics: np.ndarray          # topic id per document (-1 = outlier)
    embeddings: np.ndarray
    cograph: CoGraph
    doc_scores: np.ndarray | None = None      # membership score in (0, 1] (0 = outlier)
    doc_confidence: np.ndarray | None = None  # cosine to the assigned topic centroid
    doc_ppr_share: np.ndarray | None = None   # share of topic-keyword PPR from own topic
    doc_significance: np.ndarray | None = None  # outsider p-value (small = well attached)
    doc_persistence: np.ndarray | None = None # persistence in the own topic (condensed tree)
    doc_probability: np.ndarray | None = None # calibrated P(belongs), before the filter
                                              # (0 for documents the clustering left out)
    tree: list | None = None                  # condensed tree (hierarchy.Node)
    tree_labels: np.ndarray | None = None     # selected tree node per document
    params: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.topics)

    def keywords(self, topic: int) -> list[str]:
        return self.topics.loc[self.topics.topic == topic, "keywords"].iloc[0]

    def hierarchy(self, top_n: int = 5) -> pd.DataFrame:
        """The condensed topic tree as a table: one row per cluster
        with its parent, size, birth / death resolution, stability, keywords, and the
        final topic id when the cluster was selected (-1 otherwise). Parents of a topic
        are broader themes, children are sub-topics the selection did not keep."""
        if self.tree is None:
            raise ValueError("no topic tree in this result")
        nodes = self.tree[1:]
        G = self.cograph
        kws = extract_keywords([nd.members for nd in nodes], G.doc_word, G.window, G.counts,
                               G.vocab, top_n=top_n, diversify=False)
        lam_end = max(nd.lam_birth for nd in nodes)
        topic_of = {}
        for nid in np.unique(self.tree_labels[self.tree_labels > 0]):
            final = self.doc_topics[self.tree_labels == nid]
            final = final[final >= 0]
            topic_of[int(nid)] = int(np.bincount(final).argmax()) if len(final) else -1
        rows = [{"node": nd.id, "parent": nd.parent if nd.parent > 0 else -1,
                 "n_docs": len(nd.members), "gamma_birth": float(np.exp(nd.lam_birth)),
                 "gamma_death": float(np.exp(min(nd.lam_death, lam_end))),
                 "stability": nd.stability(lam_end), "topic": topic_of.get(nd.id, -1),
                 "keywords": kw} for nd, kw in zip(nodes, kws)]
        return pd.DataFrame(rows)

    def reassign_outliers(self, min_similarity: float = 0.0) -> np.ndarray:
        """Topic ids where every outlier is given to the topic with the nearest centroid
        (kept as outlier if its cosine to that centroid is below ``min_similarity``).
        Raises coverage to ~100 % at the price of precision; the result is not modified."""
        y = self.doc_topics.copy()
        out = np.flatnonzero(y < 0)
        if len(out) == 0 or (y >= 0).sum() == 0:
            return y
        S = self.embeddings[out] @ centroids(self.embeddings, y, int(y.max()) + 1).T
        best = S.argmax(axis=1)
        y[out] = np.where(S.max(axis=1) >= min_similarity, best, -1)
        return y


@dataclass(kw_only=True)
class TopicModel:
    """Topic detection on a document graph built from embeddings and BM25.

    ``TopicModel(lang="fr").fit(texts)`` returns a :class:`TopicResult`. The number of
    topics is not a parameter: topics are the clusters that persist over a range of
    resolutions of the document graph.
    """

    # text and embeddings
    embedding: str | Embedder = "openai:text-embedding-3-large:512"
    lang: str = "en"
    stemmer: str = "none"                 # "none" | "snowball" | "lemmatize"
    min_df: float = 3
    max_df: float = 0.3
    max_features: int | None = 20000
    bigrams: float = 0.0                  # > 0: merge collocations with NPMI >= value into
                                          # one token ("hong kong"); 0.3 is a sensible value
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # document graph and hierarchy
    n_neighbors: int = 30                 # neighbours of the document kNN graph
    lexical_weight: float = 0.5           # share of the BM25 cosine in the similarity
    sharpen: str | None = "auto"          # shared-neighbour sharpening of the graph:
                                          # None | "jaccard" | "jaccard_only" | "mutual" |
                                          # "auto" = "jaccard" on short documents (median
                                          # of fewer than 50 distinct vocabulary words)
    n_resolutions: int = 45               # size of the resolution grid
    n_restarts: int = 5                   # Leiden restarts per level (best quality kept)
    min_topic_size: int | None = None     # None = max(10, n_docs / 200)

    # membership filter
    membership: str | None = "calibrated"  # "calibrated": keep a document when the logistic
                                          # model of todds.membership gives it
                                          # P(belongs) >= membership_threshold; "pvalue":
                                          # outsider test at level membership_alpha;
                                          # None: keep every clustered document
    membership_threshold: float = 0.33
    membership_alpha: float = 0.007

    # keywords
    top_n_words: int = 10
    window_size: int = 20                 # co-occurrence window of the coherence term
    kw_candidates: int = 100
    kw_coherence: float = 2.0
    kw_dedup: bool = False                # skip inflected variants ("film" / "films")
    diversify: bool = True                # a word describes one topic only

    seed: int = 0
    verbose: bool = True

    def __post_init__(self):
        if self.membership not in ("calibrated", "pvalue", None):
            raise ValueError(f"unknown membership {self.membership!r}")
        if self.sharpen not in ("auto", "jaccard", "jaccard_only", "mutual", None):
            raise ValueError(f"unknown sharpen {self.sharpen!r}")
        self.embedder = CachedEmbedding(make_embedder(self.embedding))

    @property
    def stopwords(self) -> set[str]:
        return get_stopwords(self.lang)

    def _log(self, msg: str):
        if self.verbose:
            print(f"[todds] {msg}", flush=True)

    # ------------------------------------------------------------------ fit

    def fit(self, texts: Sequence[str]) -> TopicResult:
        texts = [str(t) for t in texts]
        self._doc_graph = None
        self._min_size = (self.min_topic_size if self.min_topic_size is not None
                          else max(10, int(round(len(texts) / 200))))
        timings: dict[str, float] = {}
        clock = _Clock(timings)
        t_start = time.time()

        with clock("preprocess_s"):
            tokenized = preprocess(texts, lang=self.lang, min_df=self.min_df,
                                   max_df=self.max_df, max_features=self.max_features,
                                   stemmer=self.stemmer, bigrams=self.bigrams)
            vocab = sorted({t for toks in tokenized for t in toks})
        self._log(f"{len(texts)} docs, vocab={len(vocab)}")

        with clock("embed_s"):
            X = np.asarray(self.embedder.encode(texts, show_progress=self.verbose),
                           dtype=np.float32)

        with clock("graph_s"):
            G = build_cograph(tokenized, mode="bm25", window_size=self.window_size,
                              vocab=vocab, bm25_k1=self.bm25_k1, bm25_b=self.bm25_b,
                              word_word=False)

        with clock("hierarchy_s"):
            raw, persist, selected, tree = self._hierarchical(X, G)
            tree_labels = np.where(raw >= 0, np.asarray(selected + [0])[raw], 0)
            doc_topics = self._drop_small_and_relabel(raw)
            conf = self._centroid_confidence(X, doc_topics)
        self._log(f"hierarchy: {len(tree) - 1} clusters in the condensed tree "
                  f"({timings['hierarchy_s']:.2f}s)")

        # the PageRank restarts on the raw keyword list: inflected variants reinforce the
        # core notion of a topic (with deduplicated seeds the filter loses precision)
        with clock("membership_s"):
            seeds = self._keywords(G, _groups(doc_topics), dedup=False)
            share, member, signif = self._membership(G, X, doc_topics, conf, seeds)
            proba = membership_probability(membership_features(
                X, G.doc_word, self._doc_graph, doc_topics, seeds, G.vocab, share, persist))
            proba = np.where(doc_topics >= 0, proba, 0.0)
            filtered = doc_topics
            if self.membership == "calibrated":
                filtered = np.where(proba >= self.membership_threshold, doc_topics, -1)
            elif self.membership == "pvalue":
                filtered = np.where(signif <= self.membership_alpha, doc_topics, -1)
            if not np.array_equal(filtered, doc_topics):
                doc_topics = self._drop_small_and_relabel(filtered)
                conf = self._centroid_confidence(X, doc_topics)
                seeds = self._keywords(G, _groups(doc_topics), dedup=False)
                share, member, signif = self._membership(G, X, doc_topics, conf, seeds)
            keywords = self._keywords(G, _groups(doc_topics))
            # members ordered by membership: most representative documents first
            final_groups = [g[np.argsort(-member[g], kind="stable")]
                            for g in _groups(doc_topics)]

        topics = _topics_frame(doc_topics, final_groups, keywords, member)
        self._log(f"done in {time.time() - t_start:.1f}s: {len(final_groups)} topics "
                  f"({(doc_topics == -1).mean():.1%} outliers)")
        # shallow on purpose: asdict() would deep-copy the embedder (API clients)
        params = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "embedding"}
        params["timings"] = timings
        return TopicResult(topics=topics, doc_topics=doc_topics, embeddings=X, cograph=G,
                           doc_scores=member, doc_confidence=np.where(doc_topics >= 0, conf, 0.0),
                           doc_ppr_share=share, doc_significance=signif, doc_probability=proba,
                           doc_persistence=np.where(doc_topics >= 0, persist, 0.0),
                           tree=tree, tree_labels=tree_labels, params=params)

    # ------------------------------------------------------------- internals

    def _hierarchical(self, X, G: CoGraph):
        """Stability-selected topics on the (semantic + lexical) document kNN graph."""
        snn = self.sharpen
        if snn == "auto":
            # short texts have compressed similarities: without sharpening the filtration
            # sheds almost no document and topics come out too broad
            distinct = np.diff(G.doc_word.indptr)
            snn = "jaccard" if len(distinct) and np.median(distinct) < 50 else None
        self._log(f"document graph: k={self.n_neighbors}, shared-neighbour sharpening={snn}")
        A = knn_graph(X, G.doc_word, k=self.n_neighbors, lexical_weight=self.lexical_weight,
                      normalize=False, snn=snn)
        self._doc_graph = A
        labels, persist, selected, tree = stability_clustering(
            A, min_size=self._min_size, n_steps=self.n_resolutions, seed=self.seed,
            restarts=self.n_restarts)
        return labels, persist, list(selected), tree

    @staticmethod
    def _centroid_confidence(X, doc_topics):
        K = int(doc_topics.max()) + 1 if (doc_topics >= 0).any() else 0
        if K == 0:
            return np.zeros(len(doc_topics))
        C = centroids(X, doc_topics, K)
        return np.where(doc_topics >= 0, (X * C[np.maximum(doc_topics, 0)]).sum(axis=1), 0.0)

    def _keywords(self, G: CoGraph, groups, dedup: bool = True) -> list[list[str]]:
        return extract_keywords(groups, G.doc_word, G.window, G.counts, G.vocab,
                                top_n=self.top_n_words, n_candidates=self.kw_candidates,
                                coherence=self.kw_coherence, diversify=self.diversify,
                                banned=self.stopwords,
                                dedup_variants=dedup and self.kw_dedup)

    def _membership(self, G: CoGraph, X, doc_topics, conf, keywords):
        """(PPR share, membership score, outsider p-value) -- see :mod:`todds.membership`.
        Views: word graph (PPR share), embedding (cosine to centroid) and document
        graph (share of neighbours in the same topic)."""
        if not hasattr(G, "_ppr_cache"):
            G._ppr_cache = {}          # keyword set -> PPR vector (reused across passes)
        ppr = topic_ppr(G.adjacency(), G.n_docs, G.vocab, keywords, cache=G._ppr_cache)
        share = ppr_share(ppr, doc_topics)
        K = len(keywords)
        if K == 0:
            return share, np.zeros(len(doc_topics)), np.ones(len(doc_topics))
        tot = ppr.sum(axis=1, keepdims=True)
        tot[tot == 0] = 1.0
        views = [ppr / tot, X @ centroids(X, doc_topics, K).T]
        own = [conf, share]
        A = getattr(self, "_doc_graph", None)
        if A is not None:
            NT = neighbour_agreement(A, doc_topics, K)
            views.append(NT)
            own.append(NT[np.arange(len(doc_topics)), np.maximum(doc_topics, 0)])
        signif = membership_significance(*views, doc_topics=doc_topics)
        return share, membership_scores(*own, doc_topics=doc_topics), signif

    def _drop_small_and_relabel(self, doc_topics: np.ndarray) -> np.ndarray:
        """Topics below ``min_topic_size`` become outliers; ids 0..k-1 by decreasing size."""
        ids, cnt = np.unique(doc_topics[doc_topics >= 0], return_counts=True)
        keep = ids[cnt >= self._min_size][np.argsort(-cnt[cnt >= self._min_size],
                                                          kind="stable")]
        mapping = np.full(int(doc_topics.max()) + 2 if len(doc_topics) else 1, -1)
        mapping[keep] = np.arange(len(keep))
        return np.where(doc_topics >= 0, mapping[np.maximum(doc_topics, 0)], -1)


# ---------------------------------------------------------------------- helpers

class _Clock:
    def __init__(self, store: dict):
        self.store = store

    def __call__(self, key: str):
        clock = self

        class _Ctx:
            def __enter__(self):
                self.t = time.time()

            def __exit__(self, *exc):
                clock.store[key] = clock.store.get(key, 0.0) + time.time() - self.t
        return _Ctx()


def _groups(doc_topics: np.ndarray) -> list[np.ndarray]:
    n_topics = int(doc_topics.max()) + 1 if (doc_topics >= 0).any() else 0
    return [np.flatnonzero(doc_topics == t) for t in range(n_topics)]


def _topics_frame(doc_topics, groups, keywords, member) -> pd.DataFrame:
    """One row per topic; ``quality`` = mean membership of its documents (low values
    flag catch-all topics whose documents are mostly unrelated)."""
    rows = [{"topic": t, "n_docs": len(g), "quality": float(member[g].mean()) if len(g) else 0.0,
             "keywords": [w.replace("_", " ") for w in kw], "docs": g.tolist()}
            for t, (g, kw) in enumerate(zip(groups, keywords))]
    outliers = np.flatnonzero(doc_topics == -1)
    if len(outliers):
        rows.insert(0, {"topic": -1, "n_docs": len(outliers), "quality": 0.0,
                        "keywords": None, "docs": outliers.tolist()})
    return pd.DataFrame(rows, columns=["topic", "n_docs", "quality", "keywords", "docs"])


def get_topics(texts: Sequence[str], **kwargs: Any) -> pd.DataFrame:
    """One-liner: returns the topics DataFrame directly."""
    kwargs.setdefault("verbose", False)
    return TopicModel(**kwargs).fit(texts).topics
