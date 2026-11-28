"""Community detection and centrality on sparse adjacency matrices.

Leiden (``igraph`` + ``leidenalg``) is used when installed — fast C++ and
guarantees well-connected communities; Louvain falls back on igraph's multilevel
or on ``python-louvain``. A ``networkx.Graph`` is still accepted for backward
compatibility (returns ``{node: community}``).
"""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ALGORITHMS = ("leiden", "louvain", "infomap", "lpa")


def _has(module: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(module) is not None


def default_algorithm() -> str:
    return "leiden" if _has("leidenalg") and _has("igraph") else "louvain"


def relabel_by_size(labels):
    """Relabel communities 0..k-1 by decreasing size (array or dict input)."""
    if isinstance(labels, dict):
        order = {old: i for i, (old, _) in enumerate(Counter(labels.values()).most_common())}
        return {node: order[lab] for node, lab in labels.items()}
    labels = np.asarray(labels)
    uniq, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    rank = np.empty(len(uniq), dtype=np.int64)
    rank[np.argsort(-cnt, kind="stable")] = np.arange(len(uniq))
    return rank[inv]


def _to_igraph(A: sp.csr_matrix):
    import igraph as ig
    U = sp.triu(A, k=1).tocoo()
    g = ig.Graph(n=A.shape[0], edges=np.column_stack([U.row, U.col]).tolist(),
                 directed=False)
    g.es["weight"] = U.data.tolist()
    return g


def detect_communities(G, algorithm: str | None = None, resolution: float = 1.0,
                       seed: int = 0, n_topics: int | None = None):
    """Community labels, relabeled by decreasing size.

    ``G`` is a symmetric sparse adjacency (returns an int array, one label per row)
    or a ``networkx.Graph`` (returns ``{node: label}``). ``resolution`` is the
    modularity gamma (higher = more, smaller communities) for every backend."""
    if not sp.issparse(G):
        import networkx as nx
        nodes = list(G.nodes)
        A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight").tocsr()
        labels = detect_communities(A, algorithm, resolution, seed, n_topics)
        return dict(zip(nodes, labels.tolist()))

    A = sp.csr_matrix(G, dtype=np.float64)
    n = A.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    algorithm = algorithm or default_algorithm()
    if algorithm == "leiden" and not (_has("leidenalg") and _has("igraph")):
        algorithm = "louvain"
    if algorithm == "leiden":
        import leidenalg
        g = _to_igraph(A)
        part = leidenalg.find_partition(
            g, leidenalg.RBConfigurationVertexPartition, weights="weight",
            resolution_parameter=resolution, seed=seed)
        labels = np.asarray(part.membership)
    elif algorithm == "louvain":
        labels = _louvain(A, resolution, seed)
    elif algorithm == "infomap":
        labels = _infomap(A, n_topics)
    elif algorithm == "lpa":
        labels = _lpa(A, seed)
    else:
        raise ValueError(f"unknown algorithm {algorithm!r}, expected one of {ALGORITHMS}")
    return relabel_by_size(labels)


def _louvain(A, resolution, seed):
    if _has("igraph"):
        random.seed(seed)  # igraph draws from Python's RNG
        g = _to_igraph(A)
        return np.asarray(g.community_multilevel(weights="weight",
                                                 resolution=resolution).membership)
    import community as community_louvain  # python-louvain
    import networkx as nx
    # python-louvain's "resolution" is the Markov time 1/gamma
    part = community_louvain.best_partition(nx.from_scipy_sparse_array(A), weight="weight",
                                            resolution=1.0 / resolution, random_state=seed)
    return np.array([part[i] for i in range(A.shape[0])])


def _infomap(A, n_topics):
    import infomap as ip
    kwargs = {"preferred_number_of_modules": n_topics} if n_topics else {}
    im = ip.Infomap("--two-level --silent", **kwargs)
    U = sp.triu(A, k=1).tocoo()
    for u, v, w in zip(U.row, U.col, U.data):
        im.addLink(int(u), int(v), float(w))
    im.run()
    labels = np.full(A.shape[0], -1)
    for node, module in im.get_modules().items():
        labels[node] = module
    lonely = labels < 0                    # isolated nodes get their own module
    labels[lonely] = labels.max() + 1 + np.arange(lonely.sum())
    return labels


def _lpa(A, seed):
    import networkx as nx
    from networkx.algorithms.community import asyn_lpa_communities
    labels = np.zeros(A.shape[0], dtype=np.int64)
    comms = asyn_lpa_communities(nx.from_scipy_sparse_array(A), weight="weight", seed=seed)
    for i, nodes in enumerate(comms):
        labels[list(nodes)] = i
    return labels


# --- centrality ---------------------------------------------------------------

def eigenvector_centrality(A: sp.spmatrix, iters: int = 200, tol: float = 1e-8) -> np.ndarray:
    """Weighted eigenvector centrality computed per connected component and scaled
    by component size (a global power iteration would zero every component but
    the dominant one). Isolated nodes score 0; result max-normalized to 1."""
    A = sp.csr_matrix(A, dtype=np.float64)
    n = A.shape[0]
    score = np.zeros(n)
    if n == 0 or A.nnz == 0:
        return score
    n_comp, comp = connected_components(A, directed=False)
    sizes = np.bincount(comp)
    # one power iteration on the whole matrix, normalized per component
    v = np.where(sizes[comp] > 1, 1.0, 0.0)
    shift = sp.identity(n, format="csr")      # A + I: avoids bipartite oscillation
    M = A + shift
    for _ in range(iters):
        w = M @ v
        norms = np.sqrt(np.bincount(comp, weights=w * w, minlength=n_comp))
        norms[norms == 0] = 1.0
        w /= norms[comp]
        if np.abs(w - v).max() < tol:
            v = w
            break
        v = w
    cmax = np.zeros(n_comp)
    np.maximum.at(cmax, comp, v)
    cmax[cmax == 0] = 1.0
    score = v / cmax[comp] * np.where(sizes[comp] > 1, sizes[comp], 0)
    return score / score.max() if score.max() > 0 else score


_NX_CENTRALITIES = ("eigenvector", "closeness", "pagerank", "degree", "katz",
                    "harmonic", "subgraph")


def centrality_scores(H, method: str = "eigenvector") -> list[tuple]:
    """networkx helper: sorted ``(node, score)`` list, highest first. Spectral
    centralities are computed per connected component (see
    :func:`eigenvector_centrality`); falls back to weighted degree on failure."""
    import networkx as nx
    if H.number_of_nodes() == 0:
        return []
    if method not in _NX_CENTRALITIES:
        raise ValueError(f"unknown centrality {method!r}")
    nodes = list(H.nodes)
    if method == "eigenvector":
        A = nx.to_scipy_sparse_array(H, nodelist=nodes, weight="weight")
        scores = dict(zip(nodes, eigenvector_centrality(A).tolist()))
    else:
        func = {"closeness": nx.closeness_centrality, "pagerank": nx.pagerank,
                "degree": nx.degree_centrality, "katz": nx.katz_centrality,
                "harmonic": nx.harmonic_centrality,
                "subgraph": nx.subgraph_centrality}[method]
        try:
            try:
                scores = func(H, weight="weight")
            except TypeError:
                scores = func(H)
        except Exception:
            scores = dict(H.degree(weight="weight"))
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def node_centrality(A: sp.spmatrix, method: str = "eigenvector") -> np.ndarray:
    """Sparse centrality vector for the quality filter."""
    if method == "eigenvector":
        return eigenvector_centrality(A)
    if method == "degree":
        return np.asarray((A != 0).sum(axis=1)).ravel().astype(float)
    if method == "strength":
        return np.asarray(A.sum(axis=1)).ravel()
    import networkx as nx  # other centralities: networkx (slow on big graphs)
    G = nx.from_scipy_sparse_array(sp.csr_matrix(A))
    s = dict(centrality_scores(G, method))
    return np.array([s.get(i, 0.0) for i in range(A.shape[0])])
