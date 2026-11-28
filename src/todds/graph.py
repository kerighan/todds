"""Co-occurrence graph construction (scipy-sparse native).

The graph is bipartite doc<->word plus word<->word edges from a sliding window:

- ``odds``  : word-word edges weighted by the Monroe et al. log-odds z-score,
  kept when significant at confidence ``ci`` and above a PMI floor; doc-word
  edges carry raw counts.
- ``tfidf`` : word-word edges = tf-idf inner product on co-occurring pairs,
  kept above ``threshold``; doc-word edges carry the tf-idf weight.
- ``bm25``  : same as ``tfidf`` with a vectorized BM25 weighting.

Everything is computed on CSR matrices; :class:`CoGraph` holds the blocks and
only materializes a ``networkx.Graph`` on demand (:meth:`CoGraph.to_networkx`).
Node convention for the joint adjacency: documents ``0..n-1``, words ``n..n+V-1``
(in networkx: documents are ``int``, words are ``str``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

GRAPH_MODES = ("odds", "tfidf", "bm25")
SPECIAL_PREFIXES = ("num:", "num~", "ent:")


# --------------------------------------------------------------------- container

class WindowCooc:
    """Sliding-window co-occurrence counts computed on demand from the token stream.

    The full V x V matrix is large (tens of millions of entries) while keyword extraction
    only needs the counts among ~50 candidate words per topic: :meth:`sub` computes exactly
    those entries from an inverted index of the tokens; :meth:`full` builds the matrix."""

    def __init__(self, ids: np.ndarray, docs: np.ndarray, n_words: int, window: int):
        self.ids, self.docs = ids.astype(np.int32), docs.astype(np.int32)
        self.n_words, self.window = n_words, int(window)
        self._order = np.argsort(self.ids, kind="stable")           # tokens grouped by word
        self._bounds = np.searchsorted(self.ids[self._order], np.arange(n_words + 1))
        self._full: sp.csr_matrix | None = None

    def sub(self, idx: np.ndarray) -> np.ndarray:
        """Dense symmetric counts among the words ``idx`` (== full()[idx][:, idx])."""
        idx = np.asarray(idx)
        m = len(idx)
        co = np.zeros((m, m))
        spans = [self._order[self._bounds[w]:self._bounds[w + 1]] for w in idx]
        pos = np.concatenate(spans) if spans else np.zeros(0, dtype=np.int64)
        if len(pos) < 2:
            return co
        lab = np.repeat(np.arange(m), [len(x) for x in spans])
        o = np.argsort(pos, kind="stable")
        pos, lab = pos[o], lab[o]
        doc = self.docs[pos]
        for s in range(1, len(pos)):
            near = (pos[s:] - pos[:-s]) <= self.window    # gaps grow with the shift
            if not near.any():
                break
            ok = near & (doc[s:] == doc[:-s]) & (lab[s:] != lab[:-s])
            co += np.bincount(lab[:-s][ok] * m + lab[s:][ok], minlength=m * m).reshape(m, m)
        return co + co.T

    def full(self) -> sp.csr_matrix:
        if self._full is None:
            self._full = _cooc_from_stream(self.ids, self.docs, self.n_words, self.window)
        return self._full


@dataclass
class CoGraph:
    vocab: list[str]
    doc_word: sp.csr_matrix      # n_docs x V   edge weights
    word_word: sp.csr_matrix     # V x V        symmetric edge weights
    window: WindowCooc           # sliding-window co-occurrence counts (lazy)
    counts: sp.csr_matrix        # n_docs x V   raw term counts
    mode: str = "bm25"

    @property
    def cooc(self) -> sp.csr_matrix:
        """Full V x V window co-occurrence counts (built on first access)."""
        return self.window.full()

    @property
    def n_docs(self) -> int:
        return self.doc_word.shape[0]

    @property
    def n_words(self) -> int:
        return len(self.vocab)

    def adjacency(self, word_word: sp.spmatrix | None = None) -> sp.csr_matrix:
        """Joint (n+V)x(n+V) symmetric adjacency; ``word_word`` overrides the WW block."""
        ww = self.word_word if word_word is None else word_word
        return sp.bmat([[None, self.doc_word], [self.doc_word.T, ww]],
                       format="csr", dtype=np.float64)

    def to_networkx(self, word_word: sp.spmatrix | None = None):
        import networkx as nx

        G = nx.Graph(mode=self.mode, vocab=self.vocab)
        G.add_nodes_from(range(self.n_docs))
        G.add_nodes_from(self.vocab)
        dw = self.doc_word.tocoo()
        G.add_weighted_edges_from(
            (int(d), self.vocab[w], float(x)) for d, w, x in zip(dw.row, dw.col, dw.data))
        ww = sp.triu(self.word_word if word_word is None else word_word, k=1).tocoo()
        G.add_weighted_edges_from(
            (self.vocab[a], self.vocab[b], float(x))
            for a, b, x in zip(ww.row, ww.col, ww.data) if x > 0)
        return G


# ------------------------------------------------------------------- primitives

def _flatten(tokenized: list[list[str]], vocab: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(word index, doc index) of every in-vocab token, corpus order preserved."""
    vindex = {w: i for i, w in enumerate(vocab)}
    ids, docs = [], []
    for d, toks in enumerate(tokenized):
        row = [vindex[t] for t in toks if t in vindex]
        ids.extend(row)
        docs.extend([d] * len(row))
    return np.asarray(ids, dtype=np.int64), np.asarray(docs, dtype=np.int64)


def doc_word_counts(tokenized: list[list[str]], vocab: list[str]) -> sp.csr_matrix:
    ids, docs = _flatten(tokenized, vocab)
    X = sp.csr_matrix((np.ones(len(ids)), (docs, ids)), shape=(len(tokenized), len(vocab)))
    X.sum_duplicates()
    return X


_doc_word_matrix = doc_word_counts  # backward-compatible alias


def _tfidf(X: sp.csr_matrix) -> sp.csr_matrix:
    """sklearn-style smooth idf, L2 row-normalized."""
    n_docs = X.shape[0]
    df = np.diff(X.tocsc().indptr)
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    Xt = sp.csr_matrix(X.multiply(idf))
    norms = np.sqrt(np.asarray(Xt.multiply(Xt).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ Xt


def _bm25(X: sp.csr_matrix, k1: float = 1.5, b: float = 0.75) -> sp.csr_matrix:
    """BM25 doc-term weights on the CSR data array.

    score(d, w) = idf(w) * tf (k1+1) / (tf + k1 (1 - b + b |d|/avgdl)),
    idf = log(1 + (N - df + 0.5) / (df + 0.5))  (BM25+, always > 0)."""
    X = sp.csr_matrix(X, dtype=np.float64, copy=True)
    n_docs = X.shape[0]
    df = np.diff(X.tocsc().indptr)
    idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    dl = np.asarray(X.sum(axis=1)).ravel()
    avgdl = dl.mean() if dl.size and dl.mean() > 0 else 1.0
    row_dl = np.repeat(dl, np.diff(X.indptr))
    X.data = X.data * (k1 + 1.0) / (X.data + k1 * (1.0 - b + b * row_dl / avgdl))
    return sp.csr_matrix(X.multiply(idf))


def _cooc_from_stream(ids: np.ndarray, docs: np.ndarray, V: int, window_size: int,
                      chunk: int = 8) -> sp.csr_matrix:
    C = sp.csr_matrix((V, V), dtype=np.float64)
    rows, cols = [], []

    def flush():
        nonlocal C
        if rows:
            r, c = np.concatenate(rows), np.concatenate(cols)
            C = C + sp.csr_matrix((np.ones(len(r)), (np.minimum(r, c), np.maximum(r, c))),
                                  shape=(V, V))
            rows.clear()
            cols.clear()

    for d in range(1, max(int(window_size), 0) + 1):
        if d >= len(ids):
            break
        a, b = ids[:-d], ids[d:]
        keep = (docs[:-d] == docs[d:]) & (a != b)
        if not keep.any():
            break  # no document is longer than d
        rows.append(a[keep])
        cols.append(b[keep])
        if len(rows) >= chunk:
            flush()
    flush()
    return (C + C.T).tocsr()


def sliding_cooccurrence(tokenized: list[list[str]], vocab: list[str],
                         window_size: int, chunk: int = 8) -> sp.csr_matrix:
    """Symmetric VxV counts of word pairs at positional distance <= window_size
    within the same document (each position pair counted once, self-pairs dropped).
    Vectorized over the concatenated corpus, O(window * n_tokens) time; offsets are
    accumulated ``chunk`` at a time so memory stays O(nnz + chunk * n_tokens)."""
    ids, docs = _flatten(tokenized, vocab)
    return _cooc_from_stream(ids.astype(np.int32), docs.astype(np.int32), len(vocab),
                             window_size, chunk)


def _masked_gram(B: sp.csr_matrix, mask: sp.csr_matrix, threshold: float,
                 block: int = 2048) -> sp.csr_matrix:
    """``(B.T @ B)`` restricted to the nonzero pattern of ``mask`` and to values
    >= threshold, computed by blocks of columns (never materializes the full Gram)."""
    Bc = sp.csc_matrix(B)
    V = B.shape[1]
    parts = []
    for s in range(0, V, block):
        G = sp.csr_matrix(Bc[:, s:s + block].T @ Bc)
        G = sp.csr_matrix(G.multiply(mask[s:s + block] != 0))
        G.data[G.data < threshold] = 0
        G.eliminate_zeros()
        parts.append(G)
    return sp.csr_matrix(sp.vstack(parts)) if parts else sp.csr_matrix((V, V))


def _topk_per_row(W: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep the k largest entries of each row (vectorized)."""
    W = sp.csr_matrix(W)
    if k <= 0 or W.nnz == 0:
        return W
    row = np.repeat(np.arange(W.shape[0]), np.diff(W.indptr))
    order = np.lexsort((-W.data, row))          # by row, then decreasing weight
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order)) - W.indptr[row[order]]
    keep = rank < k
    return sp.csr_matrix((W.data[keep], (row[keep], W.indices[keep])), shape=W.shape)


def _log_odds_weights(C: sp.csr_matrix, counts: sp.csr_matrix, ci: float,
                      pmi_threshold: float) -> sp.csr_matrix:
    """Monroe et al. log-odds ratio z-score; keep significant pairs above the PMI floor."""
    n_tokens = float(counts.sum())
    n_word = np.asarray(counts.sum(axis=0)).ravel()
    C = C.tocoo()
    a, b, c12 = C.row, C.col, C.data
    n1, n2 = n_word[a], n_word[b]
    eps = 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        p12 = c12 / np.maximum(n2, eps)
        p10 = (n1 - c12) / np.maximum(n_tokens - n2, 1)
        log_odds = (np.log(np.maximum(p12 / np.maximum(1 - p12, eps), eps))
                    - np.log(np.maximum(p10 / np.maximum(1 - p10, eps), eps)))
        var = (1 / np.maximum(c12, eps) + 1 / np.maximum(n1 - c12, eps)
               + 1 / np.maximum(n2 - c12, eps)
               + 1 / np.maximum(n_tokens - n1 - n2 + c12, eps))
        z = log_odds / np.sqrt(var)
        pmi = np.log(np.maximum(c12 * n_tokens / np.maximum(n1 * n2, eps), eps))
    keep = (z >= norm.ppf(0.5 + ci / 2.0)) & (pmi >= pmi_threshold)
    return sp.csr_matrix((z[keep], (a[keep], b[keep])), shape=C.shape)


# ----------------------------------------------------------- graph refinements

def adamic_adar_weights(word_word: sp.csr_matrix, doc_word: sp.csr_matrix | None = None,
                        mode: str = "mul", gamma: float = 1.0) -> sp.csr_matrix:
    """Adamic-Adar reweighting of the word-word block (anti-hub penalty).

    AA(u, v) = sum over common neighbours z of c(z), with c(z) = 1/log(deg z) for
    words and, when ``doc_word`` is given, c(z) = 1 for documents (docs are
    "specific" neighbours). ``mode='mul'``: w * (AA/max AA)**gamma ; ``'replace'``: AA.
    Edges with no common neighbour keep their weight."""
    WW = sp.csr_matrix(word_word)
    if WW.nnz == 0:
        return WW
    Ab = (WW != 0).astype(np.float64)
    deg = np.asarray(Ab.sum(axis=1)).ravel()
    if doc_word is not None:
        Db = (doc_word != 0).astype(np.float64)
        deg = deg + np.asarray(Db.sum(axis=0)).ravel()
    inv = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2)), 1.0)
    M = Ab @ sp.diags(inv) @ Ab
    if doc_word is not None:
        M = M + Db.T @ Db
    M = sp.csr_matrix(M)
    M.setdiag(0)
    M.eliminate_zeros()
    if M.nnz == 0:
        return WW
    aa = np.asarray(M[WW.nonzero()]).ravel()     # AA value on each existing edge
    r, c = WW.nonzero()
    w = np.asarray(WW[r, c]).ravel()
    if mode == "mul":
        new = np.where(aa > 0, w * (aa / M.data.max()) ** gamma, w)
    elif mode == "replace":
        new = np.where(aa > 0, aa, w)
    else:
        raise ValueError(f"unknown AA mode {mode!r}")
    return sp.csr_matrix((new, (r, c)), shape=WW.shape)


def semantic_word_edges(vocab: list[str], embedder, k: int = 5, min_sim: float = 0.6,
                        weight: float = 0.3, exclude: sp.spmatrix | None = None,
                        block: int = 2048) -> sp.csr_matrix:
    """Symmetric VxV matrix of top-k embedding-similarity edges (weight * cosine),
    restricted to pairs absent from ``exclude``. Blocked to bound memory."""
    V = len(vocab)
    if V < 2 or k <= 0:
        return sp.csr_matrix((V, V))
    E = np.asarray(embedder.encode(list(vocab)), dtype=np.float32)
    k = min(k, V - 1)
    rows, cols, vals = [], [], []
    for s in range(0, V, block):
        S = E[s:s + block] @ E.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -np.inf
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        sims = np.take_along_axis(S, top, axis=1)
        keep = sims >= min_sim
        rows.append(np.nonzero(keep)[0] + s)
        cols.append(top[keep])
        vals.append(sims[keep] * weight)
    S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(V, V))
    S = S.maximum(S.T)
    if exclude is not None and exclude.nnz:
        S = S - S.multiply(exclude != 0)
        S.eliminate_zeros()
    return sp.csr_matrix(S)


# ------------------------------------------------------------------------ build

def build_cograph(
    tokenized: list[list[str]],
    mode: str = "bm25",
    window_size: int = 40,
    ci: float = 0.99,
    pmi_threshold: float = 0.0,
    threshold: float = 2.0,
    k: int = 3,
    min_count: int = 1,
    vocab: list[str] | None = None,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    special_boost: float = 1.0,
    word_word: bool = True,
) -> CoGraph:
    """Build the doc/word co-occurrence graph as sparse blocks (see module doc).

    word_word=False skips the word-word block (bipartite doc-word graph): enough for
    keywords and membership, which is all the hierarchical mode needs.

    k : keep the top-k word neighbours per word (0 = all), then symmetrize.
    min_count : minimum count for a doc-word edge (odds mode).
    special_boost : weight multiplier for num:/num~/ent: columns (1 = off).
    """
    if mode not in GRAPH_MODES:
        raise ValueError(f"mode must be one of {GRAPH_MODES}, got {mode!r}")
    if vocab is None:
        vocab = sorted({t for toks in tokenized for t in toks})
    n, V = len(tokenized), len(vocab)
    ids, docs = _flatten(tokenized, vocab)
    counts = sp.csr_matrix((np.ones(len(ids)), (docs, ids)), shape=(n, V))
    counts.sum_duplicates()
    X = counts
    if special_boost != 1.0 and V:
        scale = np.array([special_boost if w.startswith(SPECIAL_PREFIXES) else 1.0
                          for w in vocab])
        X = sp.csr_matrix(counts.multiply(scale))
    window = WindowCooc(ids, docs, V, window_size)
    C = window.full() if word_word else None      # only the word-word block needs it all

    if mode == "odds":
        doc_word = X.copy()
        doc_word.data[doc_word.data < min_count] = 0
        doc_word.eliminate_zeros()
    else:
        doc_word = _bm25(X, k1=bm25_k1, b=bm25_b) if mode == "bm25" else _tfidf(X)
    if not word_word:
        W = sp.csr_matrix((V, V))
    elif mode == "odds":
        W = _log_odds_weights(C, X, ci=ci, pmi_threshold=pmi_threshold)
    else:
        W = _masked_gram(doc_word, C, threshold)
    if k > 0 and W.nnz:
        W = _topk_per_row(W, k)
        W = W.maximum(W.T)          # symmetric after top-k
    W = sp.csr_matrix(abs(W))
    W.setdiag(0)
    W.eliminate_zeros()
    return CoGraph(vocab=list(vocab), doc_word=sp.csr_matrix(doc_word, shape=(n, V)),
                   word_word=sp.csr_matrix(W, shape=(V, V)), window=window, counts=counts,
                   mode=mode)


# ------------------------------------------------------- networkx compatibility

def build_graph(tokenized, mode: str = "odds", **kwargs):
    """Same as :func:`build_cograph` but returns a ``networkx.Graph`` (legacy API)."""
    if mode not in GRAPH_MODES:
        raise ValueError(f"mode must be one of {GRAPH_MODES}, got {mode!r}")
    import networkx as nx
    if not tokenized:
        return nx.Graph()
    return build_cograph(tokenized, mode=mode, **kwargs).to_networkx()


def _nx_word_block(G):
    words = [n for n in G.nodes if isinstance(n, str)]
    docs = [n for n in G.nodes if not isinstance(n, str)]
    import networkx as nx
    WW = nx.to_scipy_sparse_array(G, nodelist=words, weight="weight").tocsr()
    return words, docs, sp.csr_matrix(WW)


def adamic_adar_reweight(G, mode: str = "mul", gamma: float = 1.0,
                         include_docs: bool = False):
    """networkx wrapper around :func:`adamic_adar_weights` (modifies ``G`` in place)."""
    words, docs, WW = _nx_word_block(G)
    if not words:
        return G
    DW = None
    if include_docs and docs:
        import networkx as nx
        full = nx.to_scipy_sparse_array(G, nodelist=docs + words, weight="weight").tocsr()
        DW = full[:len(docs), len(docs):]
    new = sp.triu(adamic_adar_weights(WW, DW, mode=mode, gamma=gamma), k=1).tocoo()
    for a, b, w in zip(new.row, new.col, new.data):
        G[words[a]][words[b]]["weight"] = float(w)
    return G


def add_semantic_word_edges(G, vocab: list[str], embedder, k: int = 5,
                            min_sim: float = 0.6, weight: float = 0.3):
    """networkx wrapper around :func:`semantic_word_edges` (no duplicate edges)."""
    S = sp.triu(semantic_word_edges(vocab, embedder, k=k, min_sim=min_sim,
                                    weight=weight), k=1).tocoo()
    for a, b, w in zip(S.row, S.col, S.data):
        u, v = vocab[a], vocab[b]
        if not G.has_edge(u, v):
            G.add_edge(u, v, weight=float(w))
    return G
