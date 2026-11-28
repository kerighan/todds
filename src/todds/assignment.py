"""Document kNN graph and topic centroids.

:func:`knn_graph` builds the document graph whose similarity mixes the embedding cosine
and the lexical cosine of the BM25 document-word matrix. Memory stays O(n k): the
similarity is computed by row blocks and only the top-k neighbours are kept (approximate
neighbours above ``ann_threshold`` documents when pynndescent is installed).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _l2(M):
    if sp.issparse(M):
        n = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        n[n == 0] = 1.0
        return sp.csr_matrix(sp.diags(1.0 / n) @ M)
    n = np.linalg.norm(M, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return M / n


def _knn_exact(X, L, k, w, block):
    """Blocked brute force; blocks run in threads (BLAS and scipy's sparse product both
    release the GIL)."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    n = X.shape[0]
    idx = np.empty((n, k), dtype=np.int64)
    val = np.empty((n, k), dtype=np.float32)
    LT = None if L is None else sp.csc_matrix(L.T, dtype=np.float32)

    def run(s):
        S = X[s:s + block] @ X.T
        if L is not None:
            S *= (1 - w)
            S += w * (L[s:s + block] @ LT).toarray()
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -np.inf
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        idx[s:s + block], val[s:s + block] = top, np.take_along_axis(S, top, axis=1)

    starts = range(0, n, block)
    workers = min(os.cpu_count() or 1, len(starts))
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(run, starts))
    else:
        for s in starts:
            run(s)
    return idx, val


def _knn_ann(X, L, k, w, seed=0):
    """Approximate neighbours (pynndescent). The mixed similarity is an exact inner
    product of the unit vectors [sqrt(1-w) x, sqrt(w) l], so one index is enough."""
    from pynndescent import NNDescent
    Z = X if L is None else sp.hstack([sp.csr_matrix(np.sqrt(1 - w) * X), np.sqrt(w) * L],
                                      format="csr", dtype=np.float32)
    index = NNDescent(Z, metric="cosine", n_neighbors=k + 1, random_state=seed)
    idx, dist = index.neighbor_graph
    rows = np.arange(len(idx))[:, None]
    val = np.where(idx == rows, -np.inf, 1.0 - dist)        # drop self-matches
    order = np.argsort(-val, axis=1)[:, :k]
    return np.take_along_axis(idx, order, 1), np.take_along_axis(val, order, 1)


def knn_graph(X: np.ndarray, lexical: sp.csr_matrix | None = None, k: int = 20,
              lexical_weight: float = 0.5, block: int = 1024, normalize: bool = True,
              method: str = "auto", ann_threshold: int = 30000,
              snn: str | None = None) -> sp.csr_matrix:
    """Symmetric kNN graph on ``(1 - lexical_weight) cos(X) + lexical_weight cos(lexical)``,
    row-normalized (transition matrix) unless ``normalize=False``.

    method: "exact" (blocked brute force, O(n^2)), "ann" (pynndescent), or "auto"
    (ann above ``ann_threshold`` documents when pynndescent is installed).

    snn: shared-nearest-neighbour sharpening of the edges. "jaccard" multiplies each
    weight by the Jaccard overlap of the two neighbour lists, "jaccard_only" replaces it,
    "mutual" keeps only edges present in both lists."""
    n = X.shape[0]
    k = min(k, n - 1)
    if k <= 0:
        return sp.identity(n, format="csr")
    X = _l2(np.asarray(X, dtype=np.float32))
    L = (sp.csr_matrix(_l2(lexical), dtype=np.float32)
         if (lexical is not None and lexical_weight > 0) else None)
    if method == "auto":
        import importlib.util
        method = "ann" if (n > ann_threshold and importlib.util.find_spec("pynndescent")) \
            else "exact"
    if method == "ann":
        idx, val = _knn_ann(X, L, k, lexical_weight)
    else:
        idx, val = _knn_exact(X, L, k, lexical_weight, block)
    ok = np.isfinite(val) & (idx >= 0)
    rows = np.repeat(np.arange(n), k)[ok.ravel()]
    A = sp.csr_matrix((np.clip(val[ok], 0, None), (rows, idx[ok])), shape=(n, n))
    if snn == "mutual":
        A = A.minimum(A.T)
        A.eliminate_zeros()
    else:
        A = A.maximum(A.T)
    if snn in ("jaccard", "jaccard_only"):
        Nb = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, idx[ok])), shape=(n, n))
        Nb = Nb + sp.identity(n, format="csr", dtype=np.float32)      # a point is its own neighbour
        common = sp.csr_matrix((Nb @ Nb.T).multiply(A != 0))
        size = np.asarray(Nb.sum(axis=1)).ravel()
        r, c = common.nonzero()
        jac = common.data / (size[r] + size[c] - common.data)
        J = sp.csr_matrix((jac, (r, c)), shape=(n, n))
        A = sp.csr_matrix(J if snn == "jaccard_only" else A.multiply(J))
        A.eliminate_zeros()
    if not normalize:
        return sp.csr_matrix(A)
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sp.csr_matrix(sp.diags(1.0 / deg) @ A)


def centroids(Z: np.ndarray, labels: np.ndarray, n_topics: int) -> np.ndarray:
    """L2-normalized mean of member rows per topic (zero row for empty topics)."""
    mask = np.flatnonzero(labels >= 0)
    M = sp.csr_matrix((np.ones(len(mask), dtype=Z.dtype), (labels[mask], mask)),
                      shape=(n_topics, Z.shape[0]))
    return _l2(np.asarray(M @ Z, dtype=np.float64))


