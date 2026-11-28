"""Document-to-topic membership scores.

Validated against an LLM judge (20 newsgroups, OpenAI embeddings, ~1 200 judged
documents over two seeds, two judges agreeing on 87 %): the best predictor of
"this document really belongs to its topic" is the rank-average of

- **topic PPR share**: personalized PageRank on the joint doc/word graph, restarted
  on each topic's keywords; a document's share = PPR mass of its own topic divided
  by the mass of all topics. It asks "does the graph route this document to the
  topic's vocabulary rather than to another topic's?";
- **embedding confidence**: cosine to the (graph-smoothed) topic centroid.

The two are complementary (lexical graph vs semantics): AUC 0.80 vs 0.76 / 0.74
alone, while global eigenvector centrality only reaches 0.55 (it measures how central
a document is in the corpus, not whether it belongs to *its* topic).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata


def topic_ppr(adjacency: sp.spmatrix, n_docs: int, vocab: Sequence[str],
              keywords: Sequence[Sequence[str]], alpha: float = 0.15,
              iters: int = 12, tol: float = 1e-4, cache: dict | None = None) -> np.ndarray:
    """n_docs x K personalized PageRank, one restart distribution per topic
    (uniform on its keywords). Joint adjacency: docs first, then words.

    Power iteration in float32, topics processed in column chunks on threads (the sparse
    product releases the GIL), stopped when the largest relative change of the document
    scores falls below ``tol`` (or after ``iters`` iterations; 12 iterations give the
    same AUC against the LLM judge as 40, with a rank correlation of 0.9997)."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    N, K = adjacency.shape[0], len(keywords)
    if K == 0:
        return np.zeros((n_docs, 0))
    keys = [tuple(kw or ()) for kw in keywords]
    out = np.zeros((n_docs, K), dtype=np.float32)
    todo = [t for t, key in enumerate(keys) if cache is None or key not in cache]
    for t, key in enumerate(keys):
        if cache is not None and key in cache:
            out[:, t] = cache[key]
    if todo:
        A = sp.csr_matrix(adjacency, dtype=np.float32)
        deg = np.asarray(A.sum(axis=1)).ravel()
        deg[deg == 0] = 1.0
        PT = sp.csr_matrix((sp.diags(1.0 / deg) @ A).T, dtype=np.float32)
        vidx = {w: i for i, w in enumerate(vocab)}
        S0 = np.zeros((N, len(todo)), dtype=np.float32)
        for j, t in enumerate(todo):
            ids = [n_docs + vidx[w] for w in keys[t] if w in vidx]
            if ids:
                S0[ids, j] = 1.0 / len(ids)

        def run(cols):
            s0 = np.ascontiguousarray(S0[:, cols])
            V = s0.copy()
            for _ in range(iters):
                new = alpha * s0 + (1.0 - alpha) * (PT @ V)
                delta = np.abs(new[:n_docs] - V[:n_docs]).max(axis=0)
                scale = np.maximum(new[:n_docs].max(axis=0), 1e-30)
                V = new
                if (delta / scale).max() < tol:
                    break
            return V[:n_docs]

        workers = min(os.cpu_count() or 1, len(todo))
        chunks = [c for c in np.array_split(np.arange(len(todo)),
                                            max(workers, int(np.ceil(len(todo) / 16)))) if len(c)]
        if workers > 1 and len(chunks) > 1:
            with ThreadPoolExecutor(workers) as ex:
                parts = list(ex.map(run, chunks))
        else:
            parts = [run(c) for c in chunks]
        new_cols = np.hstack(parts)
        for j, t in enumerate(todo):
            out[:, t] = new_cols[:, j]
            if cache is not None:
                cache[keys[t]] = new_cols[:, j].copy()
    return out.astype(np.float64)


def ppr_share(ppr: np.ndarray, doc_topics: np.ndarray) -> np.ndarray:
    """Share of a document's PPR mass that comes from its own topic (0 for outliers)."""
    out = np.zeros(len(doc_topics))
    inl = doc_topics >= 0
    if ppr.size and inl.any():
        tot = ppr[inl].sum(axis=1)
        tot[tot == 0] = 1.0
        out[inl] = ppr[inl, doc_topics[inl]] / tot
    return out


def membership_scores(*views: np.ndarray, doc_topics: np.ndarray | None = None) -> np.ndarray:
    """Rank-average over inliers of the per-document signals ``views`` (confidence, PPR
    share, neighbour agreement...), in (0, 1]; outliers get 0. Rank-based, so it is free
    of scale assumptions and of tuned weights. The last positional argument may be
    ``doc_topics`` (backward compatible call ``membership_scores(conf, share, y)``)."""
    if doc_topics is None:
        *views, doc_topics = views
    out = np.zeros(len(doc_topics))
    inl = doc_topics >= 0
    m = int(inl.sum())
    if m:
        out[inl] = sum(rankdata(v[inl]) for v in views) / (len(views) * m)
    return out


def neighbour_agreement(graph: sp.spmatrix, doc_topics: np.ndarray, n_topics: int) -> np.ndarray:
    """n_docs x K matrix: share of each document's graph neighbours that belong to each
    topic. Third view of membership, after the embedding and the word graph: a document
    whose neighbours mostly sit in other topics is suspect. Adding it raises the AUC
    against the LLM judge from 0.825 to 0.846 (7 corpora, 3 150 verdicts)."""
    y = np.asarray(doc_topics)
    n = len(y)
    inl = np.flatnonzero(y >= 0)
    T = sp.csr_matrix((np.ones(len(inl)), (inl, y[inl])), shape=(n, n_topics))
    B = sp.csr_matrix(graph != 0, dtype=np.float64)
    deg = np.asarray(B.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return np.asarray((sp.diags(1.0 / deg) @ (B @ T)).todense())


def outsider_pvalues(M: np.ndarray, doc_topics: np.ndarray, pooled: bool = False) -> np.ndarray:
    """Empirical p-value of each assigned document against *outsiders*.

    pooled=False: p(d) = share of the documents NOT in topic t(d) whose score for t(d)
    (column of ``M``, n_docs x K) is at least as high as d's.
    pooled=True: the reference is the pooled set of all (document, other topic) scores, so
    that a weak topic, whose members barely beat anyone, is thinned as a whole.
    Small p = d is attached to its topic more strongly than almost any outside document.
    Outliers get p = 1."""
    y = np.asarray(doc_topics)
    n, K = M.shape
    p = np.ones(n)
    inl = np.flatnonzero(y >= 0)
    if pooled:
        mask = np.ones(M.shape, dtype=bool)
        mask[inl, y[inl]] = False
        non = np.sort(M[mask])
        if len(non) and len(inl):
            own = M[inl, y[inl]]
            p[inl] = (len(non) - np.searchsorted(non, own, side="left") + 1) / (len(non) + 1)
        return p
    for t in range(K):
        mem = np.flatnonzero(y == t)
        non = np.sort(M[y != t, t])
        if len(mem) and len(non):
            p[mem] = (len(non) - np.searchsorted(non, M[mem, t], side="left") + 1) / (len(non) + 1)
    return p


def membership_significance(*views: np.ndarray, doc_topics: np.ndarray | None = None,
                            pooled: bool = True) -> np.ndarray:
    """Geometric mean of the outsider p-values of the views (n_docs x K score matrices:
    PPR shares, cosines to centroids, neighbour agreement). Thresholding it at a level
    alpha gives a quality filter whose discard rate follows the clustering: few documents
    go when topics are clean and well separated, many when they overlap.

    Measured on 7 corpora (3 150 judged documents): every filter built on these signals
    lies on the same precision / coverage curve (about 0.76 / 0.77 / 0.79 / 0.80 judged
    precision when 10 / 14 / 17 / 20 % of the assigned documents are dropped), so alpha
    is a coverage choice; the pooled three-view test sits on that curve, the per-topic
    two-view test of v0.3.2 was 0.01 below it."""
    if doc_topics is None:
        *views, doc_topics = views
    prod = np.ones(len(doc_topics))
    for M in views:
        prod = prod * outsider_pvalues(M, doc_topics, pooled=pooled)
    return prod ** (1.0 / len(views))


def graph_purity(cograph, doc_topics: np.ndarray, top_n: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Model-agnostic, LLM-free purity of ANY partition, on a reference co-occurrence graph.

    Keywords of every topic are re-extracted from the partition with the same neutral
    extractor (so the keyword quality of the evaluated model does not matter), then a
    document is *pure* when the topic-keyword PPR routes it to its own topic (argmax).
    Returns (pure: bool per doc, False for outliers; PPR share of the own topic).
    Against an LLM judge, docs flagged pure are judged relevant 75-79 % of the time vs
    37-44 % for the others (todds runs, 20news). Caveat: the reference graph is todds'
    lexical graph, so it slightly favours partitions built with lexical smoothing."""
    from .keywords import extract_keywords
    y = np.asarray(doc_topics)
    K = int(y.max()) + 1 if (y >= 0).any() else 0
    if K == 0:
        return np.zeros(len(y), dtype=bool), np.zeros(len(y))
    groups = [np.flatnonzero(y == t) for t in range(K)]
    kw = extract_keywords(groups, cograph.doc_word, cograph.window, cograph.counts,
                          cograph.vocab, top_n=top_n)
    P = topic_ppr(cograph.adjacency(), cograph.n_docs, cograph.vocab, kw)
    pure = (P.argmax(axis=1) == y) & (y >= 0)
    return pure, ppr_share(P, y)


# --------------------------------------------------------------------------- calibrated
# Logistic model of P(document belongs to its topic), fitted on 10,500 verdicts of an LLM
# judge (Liquid D1.2-Ultra; keywords + five central documents) over seven corpora in four
# languages (evaluation/membership_features.py, evaluation/membership_learn.py). Leaving
# one corpus out: AUC 0.89, calibrated (predicted 0.50 -> observed 0.51). Raw-feature
# weights (the standardisation is folded in):
MEMBERSHIP_WEIGHTS = {
    "conf": -0.055118,
    "ppr": 2.844269,
    "nt": 2.674684,
    "kw_bm25": 3.209323,
    "r_ex": 2.571699,
    "persist": 1.267966,
    "t_kwcov": 2.494881,
    "t_ppr": -2.750663,
    "t_nt": -1.971065,
}
MEMBERSHIP_INTERCEPT = -4.347524


def membership_features(E, doc_word, graph, doc_topics, keywords, vocab, share, persistence):
    """Features of the calibrated membership model, one row per document (zeros for
    outliers). ``E``: embeddings; ``doc_word``: BM25 document-word matrix; ``graph``:
    document kNN graph; ``keywords``: topic keywords as vocabulary tokens; ``share``: PPR
    share of the own topic; ``persistence``: persistence in the condensed tree (or None)."""
    from scipy.stats import rankdata
    y = np.asarray(doc_topics)
    n = len(y)
    K = int(y.max()) + 1 if (y >= 0).any() else 0
    out = {k: np.zeros(n) for k in MEMBERSHIP_WEIGHTS}
    if K == 0:
        return out
    a = y >= 0
    yy, ar = np.maximum(y, 0), np.arange(n)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    M = sp.csr_matrix((np.ones(a.sum()), (y[a], np.flatnonzero(a))), shape=(K, n))
    C = M @ E
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    own = (E * C[yy]).sum(axis=1)
    nt = neighbour_agreement(graph, y, K)[ar, yy] if graph is not None else np.zeros(n)
    index = {w: i for i, w in enumerate(vocab)}
    rows, cols = [], []
    for t, kw in enumerate(keywords[:K]):
        for w in kw:
            j = index.get(w.replace(" ", "_"))
            if j is not None:
                rows.append(t); cols.append(j)
    KW = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(K, doc_word.shape[1]))
    B = sp.csr_matrix(doc_word, dtype=np.float64)
    norm = np.sqrt(np.asarray(B.multiply(B).sum(axis=1)).ravel())
    Tk = sp.csr_matrix((np.ones(a.sum()), (np.flatnonzero(a), y[a])), shape=(n, K))   # own topic
    kw_mass = np.asarray(B.multiply(Tk @ KW).sum(axis=1)).ravel()
    kw_bm25 = kw_mass / np.maximum(norm, 1e-12)
    r_ex = np.zeros(n)
    for t in range(K):
        i = np.flatnonzero(y == t)
        top = i[np.argsort(-own[i])[:6]]
        G = E[i] @ E[top].T
        ex = np.sort(G, axis=1)[:, -6:-1].mean(axis=1) if len(top) > 5 else G.mean(axis=1)
        r_ex[i] = (rankdata(ex) - 0.5) / len(i)
    size = np.maximum(np.bincount(yy, a * 1.0, K), 1.0)
    tmean = lambda v: (np.bincount(yy, v * a, K) / size)[yy]
    out.update(conf=own, ppr=np.asarray(share, dtype=float), nt=nt, kw_bm25=kw_bm25, r_ex=r_ex,
               persist=np.zeros(n) if persistence is None else np.asarray(persistence, float),
               t_kwcov=tmean((kw_mass > 0) * 1.0), t_ppr=tmean(np.asarray(share, dtype=float)),
               t_nt=tmean(nt))
    return {k: np.where(a, v, 0.0) for k, v in out.items()}


def membership_probability(features) -> np.ndarray:
    """Calibrated P(belongs) from :func:`membership_features`."""
    z = MEMBERSHIP_INTERCEPT + sum(MEMBERSHIP_WEIGHTS[k] * features[k] for k in MEMBERSHIP_WEIGHTS)
    return 1.0 / (1.0 + np.exp(-z))
