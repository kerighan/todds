"""Hierarchical topics by stability over a Leiden resolution filtration.

A topological, HDBSCAN-like selection of topics where every branch chooses its own
level of detail:

1. **Filtration.** The resolution gamma of Leiden (modularity, RB configuration) is
   swept on a geometric grid; lambda = log(gamma) plays the role of HDBSCAN's
   1/distance. Starting from the connected components, every live cluster is
   re-partitioned by Leiden *on its own induced subgraph* at the next gamma, so the
   clusters are nested by construction (a divisive dendrogram).
2. **Condensed tree.** When a cluster splits into >= 2 parts of at least
   ``min_size`` documents it dies and its parts are born; parts smaller than
   ``min_size`` are documents *falling out* of the cluster (noise), the cluster
   lives on with what remains.
3. **Stability** (excess of mass): S(C) = sum over x in C of (lambda_out(x) - lambda_birth(C)),
   with lambda_out(x) = when x falls out or C dies.
4. **Selection.** Bottom-up: keep C if S(C) >= sum of the selected stabilities of
   its children, otherwise keep the children (the root is never selected unless it
   is the only cluster).
5. **Membership** (GLOSH-like): a document's persistence inside its selected
   cluster, (lambda_out(x) - lambda_birth) / (lambda_max(C) - lambda_birth) in [0, 1];
   documents that dropped out of an unselected ancestor are outliers (-1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


@dataclass
class Node:
    """A cluster of the condensed tree (lambda = log gamma)."""
    id: int
    parent: int
    members: np.ndarray            # documents present at birth
    lam_birth: float
    lam_death: float = np.inf
    children: list[int] = field(default_factory=list)
    lam_out: dict = field(default_factory=dict)   # doc -> lambda at which it fell out

    def stability(self, lam_end: float) -> float:
        end = min(self.lam_death, lam_end)
        out = np.array([min(self.lam_out.get(int(d), end), end) for d in self.members])
        return float(np.sum(out - self.lam_birth))


def _igraph(A: sp.csr_matrix):
    import igraph as ig
    U = sp.triu(A, k=1).tocoo()
    g = ig.Graph(n=A.shape[0], edges=np.column_stack([U.row, U.col]))
    g.es["weight"] = U.data
    return g


def _partition(g, gamma: float, seed: int, quality: str = "cpm", restarts: int = 1,
               backend: str = "igraph") -> np.ndarray:
    """Leiden partition at resolution ``gamma``; with ``restarts`` > 1 the best-quality
    partition over several runs is kept (fewer poor local optima).

    backend "igraph": igraph's native C implementation (CPM only), 10-15x faster than
    ``leidenalg`` for the same CPM quality (within 0.3 % on 20 newsgroups); its random
    stream is the generator installed by :func:`stability_clustering`.
    backend "leidenalg": reference implementation (needed for quality="modularity")."""
    best, best_q = None, -np.inf
    if backend == "igraph" and quality == "cpm":
        for r in range(max(restarts, 1)):
            c = g.community_leiden(objective_function="CPM", weights="weight",
                                   resolution=gamma, n_iterations=-1)
            q = c.quality
            if r == 1 and abs(q - best_q) <= 1e-9 * max(abs(q), 1e-12):
                break       # two runs reached the same optimum: further restarts are moot
            if q > best_q:
                best, best_q = c.membership, q
        return np.asarray(best)
    import leidenalg
    cls = (leidenalg.CPMVertexPartition if quality == "cpm"
           else leidenalg.RBConfigurationVertexPartition)
    for r in range(max(restarts, 1)):
        part = leidenalg.find_partition(g, cls, weights="weight", resolution_parameter=gamma,
                                        seed=seed + 7919 * r, n_iterations=-1)
        if part.quality() > best_q:
            best, best_q = part.membership, part.quality()
    return np.asarray(best)


def condensed_tree(A: sp.spmatrix, min_size: int = 10, gamma_min: float = 0.01,
                   gamma_max: float = 30.0, n_steps: int = 40, seed: int = 0,
                   quality: str = "cpm", lookahead: int = 1, restarts: int = 1,
                   backend: str = "igraph", restart_max_size: int = 3000) -> list[Node]:
    """Divisive condensed tree of the graph ``A`` (symmetric, weighted).

    Clusters are independent once created, so each one is followed along the gamma grid
    on its own induced subgraph (built once per cluster state). ``lookahead`` > 1 lets a
    cluster that did not change jump ahead on the grid (doubling up to ``lookahead``
    levels): if it is still a single community at the farther level, the intermediate
    levels are skipped; otherwise it falls back to single steps. Events are therefore
    still located on the exact grid level. ``restarts`` can be limited to clusters of at most
    ``restart_max_size`` documents (with very fine topics, min_size=10 on 18 000 documents,
    restarts on the large clusters cost half of the run time for no stability gain; with
    the default corpus-proportional min_size they do help: 0.87 -> 0.93). Measured: identical trees but ~20 % SLOWER on
    2 000-document corpora (documents fall out at almost every level, so jumps mostly
    fail); off by default."""
    A = sp.csr_matrix(A, dtype=np.float64)
    n = A.shape[0]
    lams = np.linspace(np.log(gamma_min), np.log(gamma_max), n_steps)
    last = n_steps - 1
    nodes: list[Node] = [Node(0, -1, np.arange(n), -np.inf, lam_death=lams[0])]  # root
    _, comp = connected_components(A, directed=False)
    work: list[tuple[int, np.ndarray, int]] = []      # (node id, current docs, level index)
    for c in np.unique(comp):
        docs = np.flatnonzero(comp == c)
        if len(docs) >= min_size:
            nodes.append(Node(len(nodes), 0, docs, lams[0]))
            nodes[0].children.append(nodes[-1].id)
            work.append((nodes[-1].id, docs, 0))
        else:
            for d in docs:
                nodes[0].lam_out[int(d)] = lams[0]
    full = _igraph(A)
    while work:
        nid, docs, t = work.pop()
        node = nodes[nid]
        g = full.induced_subgraph(docs)      # vertex order = increasing doc id
        jump = 1
        while t < last:
            tt = min(t + jump, last)
            labels = _partition(g, float(np.exp(lams[tt])), seed, quality,
                                restarts if len(docs) <= restart_max_size else 1, backend)
            sizes = np.bincount(labels)
            if len(sizes) == 1:                        # unchanged up to level tt
                t, jump = tt, min(jump * 2, max(lookahead, 1))
                continue
            if tt > t + 1:                             # something happens in (t, tt]
                jump = 1
                continue
            lam = lams[tt]                             # event exactly at level t + 1
            big = np.flatnonzero(sizes >= min_size)
            for d in docs[np.isin(labels, np.flatnonzero(sizes < min_size))]:
                node.lam_out[int(d)] = lam             # small fragments fall out
            if len(big) >= 2:                          # true split
                node.lam_death = lam
                for c in big:
                    child = Node(len(nodes), nid, docs[labels == c], lam)
                    nodes.append(child)
                    node.children.append(child.id)
                    work.append((child.id, child.members, tt))
                break
            if len(big) == 0:                          # dissolved
                node.lam_death = lam
                break
            docs = docs[labels == big[0]]              # continues with what remains
            g = full.induced_subgraph(docs)
            t, jump = tt, 1
    return nodes


def select_clusters(nodes: list[Node], lam_end: float, method: str = "eom") -> list[int]:
    """Bottom-up selection (root excluded).

    ``eom``: HDBSCAN excess of mass, keep C if S(C) >= sum of selected children's S.
    ``persistence``: size-free, keep C if its mean per-document lifetime S(C)/|C| is at
    least the size-weighted mean lifetime of its selected descendants."""
    stab = {nd.id: nd.stability(lam_end) for nd in nodes[1:]}
    size = {nd.id: len(nd.members) for nd in nodes[1:]}
    best: dict[int, tuple[float, list[int]]] = {}
    for nd in sorted(nodes[1:], key=lambda x: -x.id):                  # children first
        kids = [best[c] for c in nd.children]
        if method == "leaf":
            best[nd.id] = ((sum(k[0] for k in kids), [i for k in kids for i in k[1]])
                           if kids else (stab[nd.id], [nd.id]))
        elif method == "eom":
            own, child = stab[nd.id], sum(k[0] for k in kids)
            if kids and child > own:
                best[nd.id] = (child, [i for k in kids for i in k[1]])
            else:
                best[nd.id] = (own, [nd.id])
        else:  # best = (sum of size*mean-lifetime, selected ids); compare means
            own = stab[nd.id] / size[nd.id]
            ids = [i for k in kids for i in k[1]]
            mass = sum(size[i] for i in ids)
            child = sum(k[0] for k in kids) / mass if mass else -np.inf
            if kids and child > own:
                best[nd.id] = (sum(k[0] for k in kids), ids)
            else:
                best[nd.id] = (own * size[nd.id], [nd.id])
    tops = nodes[0].children
    if len(tops) == 1 and nodes[tops[0]].children:
        # a single connected component is the true root: like HDBSCAN, never select it
        # (its birth lambda is just the start of the grid, its stability is arbitrary)
        return [i for c in nodes[tops[0]].children for i in best[c][1]]
    return [i for c in tops for i in best[c][1]]


def stability_clustering(A: sp.spmatrix, min_size: int = 10, gamma_min: float | None = None,
                         gamma_max: float | None = None, n_steps: int = 60, seed: int = 0,
                         method: str = "eom", quality: str = "cpm",
                         build: str = "divisive", lookahead: int = 1, restarts: int = 1,
                         backend: str = "igraph", restart_max_size: int = 3000):
    """Labels (-1 = outlier), per-document persistence in [0, 1], selected nodes, tree.

    Default gamma range (CPM) is read from the graph itself: from half the global edge
    density (everything is one community) to the largest edge weight (everything is a
    singleton), so it does not depend on the similarity scale of the embedding model."""
    A = sp.csr_matrix(A, dtype=np.float64)
    n = A.shape[0]
    if gamma_min is None:
        gamma_min = 0.5 * A.sum() / max(n * (n - 1), 1)
    if gamma_max is None:
        gamma_max = float(A.data.max()) if A.nnz else 1.0
    gamma_min = max(float(gamma_min), 1e-12)          # edgeless graph: keep the grid finite
    gamma_max = max(float(gamma_max), 2.0 * gamma_min)
    if build == "divisive":
        import random

        import igraph as ig
        ig.set_random_number_generator(random.Random(seed))   # reproducible, no global seed
        try:
            nodes = condensed_tree(A, min_size, gamma_min, gamma_max, n_steps, seed, quality,
                                   lookahead, restarts, backend, restart_max_size)
        finally:
            ig.set_random_number_generator(random)
    else:
        raise ValueError(f"unknown build {build!r}")
    lam_end = np.log(gamma_max)
    selected = select_clusters(nodes, lam_end, method)
    labels = np.full(n, -1)
    persist = np.zeros(n)
    by_id = {nd.id: nd for nd in nodes}

    def descendants(i):
        out = [i]
        for c in by_id[i].children:
            out += descendants(c)
        return out

    for t, sid in enumerate(selected):
        node = by_id[sid]
        sub = [by_id[i] for i in descendants(sid)]
        # lambda at which each doc finally leaves the selected subtree
        lam_x = {}
        for nd in sub:
            end = min(nd.lam_death, lam_end) if not nd.children else None
            for d in nd.members:
                d = int(d)
                if d in nd.lam_out:
                    lam_x[d] = max(lam_x.get(d, -np.inf), nd.lam_out[d])
                elif end is not None:                  # stayed until the leaf's end
                    lam_x[d] = max(lam_x.get(d, -np.inf), end)
        docs = np.array(sorted(lam_x))
        lx = np.array([lam_x[d] for d in docs])
        span = max(lx.max() - node.lam_birth, 1e-12)
        labels[docs] = t
        persist[docs] = (lx - node.lam_birth) / span
    return labels, persist, selected, nodes


