"""TODDS topic model.

Pipeline::

    texts -> preprocess -> embed (X)
          -> co-occurrence graph (sparse doc/word blocks)
          -> nr_topics=None: topics selected by stability over a Leiden (CPM) resolution
             filtration of the doc kNN graph (hierarchical, HDBSCAN-like)
          -> nr_topics=N: community detection (Leiden/Louvain) -> micro-topics
          -> micro-topic keywords -> similarity (keywords / centroid / hybrid)
          -> aggregation (spectral to ``nr_topics``, or threshold + Louvain)
          -> assignment (keyword cosine, then spherical k-means on graph-smoothed
             embeddings) -> outliers / small topics
          -> final keywords (specificity x co-occurrence coherence)
          -> membership score per document (topic PPR share x embedding confidence)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from functools import cached_property
from typing import Any, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .assignment import centroids, knn_graph, refine_centroids, smooth_embeddings
from .community import detect_communities, node_centrality
from .embeddings import CachedEmbedding, Embedder, make_embedder
from .graph import CoGraph, adamic_adar_weights, build_cograph, semantic_word_edges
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
    doc_persistence: np.ndarray | None = None # hierarchical mode: persistence in own topic
    doc_probability: np.ndarray | None = None # calibrated P(belongs), before the filter
                                              # (0 for documents the clustering left out)
    tree: list | None = None                  # hierarchical mode: condensed tree (Nodes)
    tree_labels: np.ndarray | None = None     # hierarchical mode: selected tree node per doc
    params: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.topics)

    @cached_property
    def graph(self):
        """networkx view of the co-occurrence graph (built lazily)."""
        return self.cograph.to_networkx()

    def keywords(self, topic: int) -> list[str]:
        return self.topics.loc[self.topics.topic == topic, "keywords"].iloc[0]

    def hierarchy(self, top_n: int = 5) -> pd.DataFrame:
        """The condensed topic tree as a table (hierarchical mode): one row per cluster
        with its parent, size, birth / death resolution, stability, keywords, and the
        final topic id when the cluster was selected (-1 otherwise). Parents of a topic
        are broader themes, children are sub-topics the selection did not keep."""
        if self.tree is None:
            raise ValueError("no topic tree: the model was fitted in flat mode")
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
    """TODDS: topic detection from co-occurrence graphs + modern embeddings.

    Defaults follow the recipe that beats BERTopic on 20 newsgroups (README).
    """

    # embeddings / text
    embedding: str | Embedder = "openai:text-embedding-3-large:512"
    lang: str = "en"
    stemmer: str = "none"                 # "none" | "snowball" | "lemmatize"
    numbers: bool = False                 # canonical num:/num~ tokens
    entities: bool = False                # ent: tokens for proper nouns / acronyms
    special_boost: float = 2.0            # graph weight multiplier for num:/ent:
    min_df: float = 3
    max_df: float = 0.3
    max_features: int | None = 20000
    # graph
    vectorizer: str = "bm25"              # "odds" | "tfidf" | "bm25"
    window_size: int = 20
    k: int = 3                            # top-k word neighbours per word
    ci: float = 0.99                      # odds: significance level
    pmi_threshold: float = 0.0            # odds: PMI floor
    threshold: float = 2.0                # tfidf/bm25: min inner product
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    semantic_edges: bool = True           # flat mode: + top-k embedding word-word edges
    sem_k: int = 5
    sem_min_sim: float = 0.6
    sem_weight: float = 0.3
    aa_reweight: bool = False             # Adamic-Adar anti-hub reweighting
    aa_mode: str = "mul"
    aa_gamma: float = 0.3
    aa_include_docs: bool = False
    aa_community_only: bool = True        # AA weights steer communities only
    # topic structure: with nr_topics=None, "hierarchical" selects topics by stability
    # over a Leiden (CPM) resolution filtration of the doc kNN graph (see hierarchy.py);
    # "flat" = micro-topics + aggregation + assignment (always used when nr_topics is set)
    clustering: str = "hierarchical"
    hier_k: int = 30                      # neighbours of the doc kNN graph
    hier_snn: str | None = "auto"         # shared-neighbour sharpening of that graph:
                                          # None | "jaccard" | "jaccard_only" | "mutual" |
                                          # "auto" = "jaccard" on short documents (median
                                          # of fewer than 50 distinct vocabulary words)
    hier_steps: int = 45                  # resolution grid size
    hier_selection: str = "eom"           # "eom" (excess of mass) | "persistence" | "leaf"
    hier_restart_max_size: int | None = None  # restarts only on clusters up to this size
    hier_restarts: int = 5                # Leiden restarts per level (best quality kept):
                                          # more stable hierarchy, cost proportional
    membership: str | None = "calibrated"  # hierarchical mode, document filter: "calibrated"
                                          # keeps a document if a logistic model of the
                                          # judged membership (todds.membership) gives it
                                          # P(belongs) >= membership_threshold; "pvalue" is
                                          # the outsider test below; None keeps everything
    membership_threshold: float = 0.33    # edge of the F1 plateau (0.33-0.55), see README
    membership_alpha: float | None = 0.007  # "pvalue" filter (None also disables any filter):
                                          # a document is kept only if, over the three
                                          # views (word graph, embedding, neighbours), it
                                          # is attached to its topic more strongly than a
                                          # share 1 - alpha of all (document, other topic)
                                          # pairs; drops ~13 % on average (6-21 %).
                                          # None = keep everything
    hier_build: str = "divisive"          # "divisive" (recursive, default) | "agglomerative"
                                          # (one bottom-up pass; slower and worse on 20news)
    # communities / aggregation (flat mode)
    algorithm: str | None = None          # None = leiden if installed, else louvain
    resolution: float = 2.0               # modularity gamma (higher = more micro-topics)
    nr_topics: int | None = None          # None = automatic (agg_threshold)
    agg_mode: str = "hybrid"              # "keywords" | "centroid" | "hybrid"
    agg_threshold: float | None = None    # auto mode: fixed similarity threshold, or
    agg_k: int = 5                        # None = Leiden on the micro-topic kNN graph
    agg_resolution: float = 3.0
    # assignment
    assign: str = "centroid"              # "keywords" | "centroid"
    refine_iters: int = 5
    smooth_alpha: float = 0.8             # graph propagation of doc embeddings (0 = off)
    smooth_k: int = 20
    smooth_iters: int = 2
    smooth_lexical: float = 0.5           # weight of the lexical (graph) similarity
    outlier_mode: str = "quantile"        # "fixed" | "quantile"
    outlier_max_sim: float = 0.2
    outlier_quantile: float = 0.05
    quality_metric: str | None = None     # precision filter: "membership" (recommended)
    quality_quantile: float = 0.0         # or a graph centrality ("eigenvector", ...)
    min_topic_size: int | None = None     # None = max(10, n_docs / 200): a topic is at
                                          # least 0.5 % of the corpus (10 docs up to 2 000)
    # keywords
    top_n_words: int = 10
    kw_candidates: int = 100
    kw_coherence: float = 2.0
    bigrams: float = 0.0                  # > 0: merge collocations with NPMI >= value into one
                                          # token ("hong kong"); 0.3 is a sensible value. Off by
                                          # default: nicer keywords, no gain in judged precision
    kw_dedup: bool = False                # skip inflected variants ("film" / "films") in the
                                          # displayed keywords: nicer lists, but lower NPMI
                                          # (-0.014) and judged precision (-0.013) on average
    diversify: bool = True
    # misc
    seed: int = 0
    verbose: bool = True

    def __post_init__(self):
        if self.vectorizer not in ("odds", "tfidf", "bm25"):
            raise ValueError(f"unknown vectorizer {self.vectorizer!r}")
        if self.agg_mode not in ("keywords", "centroid", "hybrid"):
            raise ValueError(f"unknown agg_mode {self.agg_mode!r}")
        if self.assign not in ("keywords", "centroid"):
            raise ValueError(f"unknown assign {self.assign!r}")
        if self.clustering not in ("hierarchical", "flat"):
            raise ValueError(f"unknown clustering {self.clustering!r}")
        if self.outlier_mode not in ("fixed", "quantile"):
            raise ValueError(f"unknown outlier_mode {self.outlier_mode!r}")
        # keyword strings are re-encoded across stages: memoize them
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
                                   stemmer=self.stemmer, numbers=self.numbers,
                                   entities=self.entities, bigrams=self.bigrams)
            vocab = sorted({t for toks in tokenized for t in toks})
        self._log(f"{len(texts)} docs, vocab={len(vocab)}")
        with clock("embed_s"):
            X = np.asarray(self.embedder.encode(texts, show_progress=self.verbose),
                           dtype=np.float32)
        hierarchical = self.nr_topics is None and self.clustering == "hierarchical"
        with clock("graph_s"):
            # semantic word edges / Adamic-Adar only steer the micro-topics of the flat
            # mode; in hierarchical mode they change nothing (membership AUC identical on
            # 7 datasets) while embedding the vocabulary costs ~60 % of the runtime
            G, ww_comm = self._build_graph(tokenized, vocab, refine=not hierarchical)
        self._log(f"graph: {G.n_docs}+{G.n_words} nodes, "
                  f"{G.doc_word.nnz + G.word_word.nnz // 2} edges ({timings['graph_s']:.2f}s)")

        persist, tree, tree_labels = None, None, None
        if hierarchical:
            with clock("hierarchy_s"):
                raw, persist, selected, tree = self._hierarchical(X, G)
                tree_labels = np.where(raw >= 0, np.asarray(selected + [0])[raw], 0)
                doc_topics = self._drop_small_and_relabel(raw)
                conf = self._centroid_confidence(X, doc_topics)
            self._log(f"hierarchy: {len(tree)} clusters in the condensed tree")
        else:
            with clock("communities_s"):
                micro = self._micro_topics(G, ww_comm)
            self._log(f"{len(micro)} micro-topics")

            with clock("aggregate_s"):
                micro_kw = self._keywords(G, micro)
                groups = self._aggregate(micro, micro_kw, X)
                macro = [sorted({d for m in g for d in micro[m]}) for g in groups]
                macro_kw = self._keywords(G, macro)

            with clock("assign_s"):
                doc_topics, conf = self._assign(X, G, macro_kw)
                doc_topics = self._drop_small_and_relabel(doc_topics)

        # displayed keywords skip inflected variants; the PageRank restarts on the raw list
        # (variants reinforce the core notion of the topic: with deduplicated seeds the
        # membership filter loses precision, e.g. 0.81 -> 0.73 on AG News)
        with clock("membership_s"):
            seeds = self._keywords(G, _groups(doc_topics), dedup=False)
            share, member, signif = self._membership(G, X, doc_topics, conf, seeds)
            filtered = doc_topics
            proba = None
            if hierarchical:
                proba = membership_probability(membership_features(
                    X, G.doc_word, getattr(self, "_doc_graph", None), doc_topics, seeds,
                    G.vocab, share, persist))
                proba = np.where(doc_topics >= 0, proba, 0.0)
            if hierarchical and self.membership_alpha is not None and self.membership:
                if self.membership == "calibrated":
                    filtered = np.where(proba >= self.membership_threshold, doc_topics, -1)
                else:
                    filtered = np.where(signif <= self.membership_alpha, doc_topics, -1)
            if self.quality_metric and self.quality_quantile > 0:
                filtered = self._quality_filter(G, filtered, member)
            if not np.array_equal(filtered, doc_topics):
                doc_topics = self._drop_small_and_relabel(filtered)
                if hierarchical:
                    conf = self._centroid_confidence(X, doc_topics)
                seeds = self._keywords(G, _groups(doc_topics), dedup=False)
                share, member, signif = self._membership(G, X, doc_topics, conf, seeds)
            keywords = self._keywords(G, _groups(doc_topics))
            # members ordered by membership: most representative documents first
            final_groups = [g[np.argsort(-member[g], kind="stable")]
                            for g in _groups(doc_topics)]
        n_topics = len(final_groups)
        topics = _topics_frame(doc_topics, final_groups, keywords, member)
        self._log(f"done in {time.time() - t_start:.1f}s: {n_topics} topics "
                  f"({(doc_topics == -1).mean():.1%} outliers)")
        # shallow on purpose: asdict() would deep-copy the embedder (API clients)
        params = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "embedding"}
        params["timings"] = timings
        conf = np.where(doc_topics >= 0, conf, 0.0)
        return TopicResult(topics=topics, doc_topics=doc_topics, embeddings=X, cograph=G,
                           doc_scores=member, doc_confidence=conf, doc_ppr_share=share,
                           doc_significance=signif, doc_probability=proba,
                           doc_persistence=None if persist is None
                           else np.where(doc_topics >= 0, persist, 0.0),
                           tree=tree, tree_labels=tree_labels, params=params)

    # ----------------------------------------------------------------- graph

    def _build_graph(self, tokenized, vocab, refine: bool = True) -> tuple[CoGraph, sp.csr_matrix]:
        G = build_cograph(tokenized, mode=self.vectorizer, window_size=self.window_size,
                          ci=self.ci, pmi_threshold=self.pmi_threshold,
                          threshold=self.threshold, k=self.k, vocab=vocab,
                          bm25_k1=self.bm25_k1, bm25_b=self.bm25_b,
                          special_boost=self.special_boost
                          if (self.numbers or self.entities) else 1.0,
                          word_word=refine)
        if not refine:  # hierarchical mode: bipartite doc-word graph is all that is used
            return G, G.word_word
        if self.semantic_edges and G.n_words > 1:
            G.word_word = G.word_word + semantic_word_edges(
                G.vocab, self.embedder, k=self.sem_k, min_sim=self.sem_min_sim,
                weight=self.sem_weight, exclude=G.word_word)
        ww_comm = G.word_word
        if self.aa_reweight:
            ww_aa = adamic_adar_weights(G.word_word,
                                        G.doc_word if self.aa_include_docs else None,
                                        mode=self.aa_mode, gamma=self.aa_gamma)
            if self.aa_community_only:
                ww_comm = ww_aa
            else:
                G.word_word = ww_comm = ww_aa
        return G, ww_comm

    def _micro_topics(self, G: CoGraph, ww_comm) -> list[np.ndarray]:
        """Communities of the joint graph that contain at least one doc and one word."""
        if G.n_words == 0:
            return []
        labels = detect_communities(G.adjacency(ww_comm), algorithm=self.algorithm,
                                    resolution=self.resolution, seed=self.seed,
                                    n_topics=self.nr_topics)
        doc_lab, word_lab = labels[:G.n_docs], labels[G.n_docs:]
        has_word = np.zeros(labels.max() + 1, dtype=bool)
        has_word[word_lab] = True
        micro = [np.flatnonzero(doc_lab == c) for c in np.unique(doc_lab) if has_word[c]]
        return [m for m in micro if len(m)]

    # -------------------------------------------------------------- keywords

    def _keywords(self, G: CoGraph, groups, dedup: bool = True) -> list[list[str]]:
        return extract_keywords(groups, G.doc_word, G.window, G.counts, G.vocab,
                                top_n=self.top_n_words, n_candidates=self.kw_candidates,
                                coherence=self.kw_coherence, diversify=self.diversify,
                                banned=self.stopwords,
                                dedup_variants=dedup and self.kw_dedup)

    def _encode_keywords(self, keywords: list[list[str]]) -> np.ndarray:
        return np.asarray(self.embedder.encode([", ".join(k) or "empty" for k in keywords]),
                          dtype=np.float32)

    # ----------------------------------------------------------- aggregation

    def _similarity(self, groups, keywords, X) -> np.ndarray:
        sims = []
        if self.agg_mode in ("keywords", "hybrid"):
            T = self._encode_keywords(keywords)
            sims.append(T @ T.T)
        if self.agg_mode in ("centroid", "hybrid"):
            from .assignment import centroids
            labels = np.full(X.shape[0], -1)
            for i, g in enumerate(groups):
                labels[g] = i
            C = centroids(X, labels, len(groups))
            sims.append(C @ C.T)
        return np.clip(np.mean(sims, axis=0), 0, 1)

    def _aggregate(self, micro, micro_kw, X) -> list[list[int]]:
        n = len(micro)
        if n <= 1:
            return [list(range(n))] if n else []
        sim = self._similarity(micro, micro_kw, X)
        if self.nr_topics is not None:
            from sklearn.cluster import SpectralClustering
            if n <= self.nr_topics:
                return [[i] for i in range(n)]
            y = SpectralClustering(n_clusters=self.nr_topics, affinity="precomputed",
                                   random_state=self.seed).fit_predict(sim)
        elif self.agg_threshold is not None:
            A = sp.csr_matrix(np.where(sim > self.agg_threshold, sim, 0.0))
            A.setdiag(0)
            A.eliminate_zeros()
            y = detect_communities(A, algorithm="louvain", resolution=1.0, seed=self.seed)
        else:  # scale-free: modularity on the kNN graph of micro-topics
            k = min(self.agg_k, n - 1)
            S = sim.copy()
            np.fill_diagonal(S, -np.inf)
            top = np.argpartition(-S, k - 1, axis=1)[:, :k]
            A = sp.csr_matrix((np.take_along_axis(sim, top, 1).ravel(),
                               (np.repeat(np.arange(n), k), top.ravel())), shape=(n, n))
            y = detect_communities(A.maximum(A.T), resolution=self.agg_resolution,
                                   seed=self.seed)
        return [np.flatnonzero(y == c).tolist() for c in np.unique(y)]

    # ---------------------------------------------------------- hierarchical

    def _hierarchical(self, X, G: CoGraph):
        """Stability-selected topics on the (semantic + lexical) doc kNN graph."""
        snn = self.hier_snn
        if snn == "auto":
            # short texts have compressed similarities: without sharpening the filtration
            # sheds almost no document and topics come out too broad (see README)
            distinct = np.diff(G.doc_word.indptr)
            snn = "jaccard" if len(distinct) and np.median(distinct) < 50 else None
        self._log(f"document graph: k={self.hier_k}, shared-neighbour sharpening={snn}")
        A = knn_graph(X, G.doc_word, k=self.hier_k, lexical_weight=self.smooth_lexical,
                      normalize=False, snn=snn)
        self._doc_graph = A
        labels, persist, selected, tree = stability_clustering(
            A, min_size=self._min_size, n_steps=self.hier_steps, seed=self.seed,
            method=self.hier_selection, build=self.hier_build, restarts=self.hier_restarts,
            restart_max_size=self.hier_restart_max_size or 10 ** 12)
        return labels, persist, list(selected), tree

    @staticmethod
    def _centroid_confidence(X, doc_topics):
        K = int(doc_topics.max()) + 1 if (doc_topics >= 0).any() else 0
        if K == 0:
            return np.zeros(len(doc_topics))
        C = centroids(X, doc_topics, K)
        return np.where(doc_topics >= 0, (X * C[np.maximum(doc_topics, 0)]).sum(axis=1), 0.0)

    # ------------------------------------------------------------ assignment

    def _threshold(self, sims: np.ndarray) -> float:
        if self.outlier_mode == "quantile":
            return float(np.quantile(sims, self.outlier_quantile)) if len(sims) else 0.0
        return self.outlier_max_sim

    def _assign(self, X, G: CoGraph, macro_kw) -> tuple[np.ndarray, np.ndarray]:
        n = X.shape[0]
        if not macro_kw:
            return np.full(n, -1), np.zeros(n)
        T = self._encode_keywords(macro_kw)
        sims = np.clip(X @ T.T, 0, 1)
        conf = sims.max(axis=1)
        labels = np.where(conf < self._threshold(conf), -1, sims.argmax(axis=1))
        if self.assign == "centroid":
            Z = smooth_embeddings(X, G.doc_word, k=self.smooth_k, alpha=self.smooth_alpha,
                                  iters=self.smooth_iters,
                                  lexical_weight=self.smooth_lexical)
            labels, conf = refine_centroids(Z, labels, self.refine_iters, self._threshold)
        return labels, conf

    def _membership(self, G: CoGraph, X, doc_topics, conf, keywords):
        """(PPR share, membership score, outsider p-value) -- see :mod:`todds.membership`.
        Views: word graph (PPR share), embedding (cosine to centroid) and, in hierarchical
        mode, the document graph (share of neighbours in the same topic)."""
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

    def _quality_filter(self, G: CoGraph, doc_topics: np.ndarray,
                        member: np.ndarray) -> np.ndarray:
        """Send the ``quality_quantile`` lowest-scoring inliers to outliers (one global
        threshold, so that weak topics as a whole are thinned out too)."""
        inl = np.flatnonzero(doc_topics >= 0)
        if len(inl) == 0:
            return doc_topics
        if self.quality_metric == "membership":
            score = member[inl]
        else:  # legacy: a graph centrality of the document node
            score = node_centrality(G.adjacency(), self.quality_metric)[:G.n_docs][inl]
        out = doc_topics.copy()
        out[inl[score < np.quantile(score, self.quality_quantile)]] = -1
        return out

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
