"""Topic keyword extraction: specificity x co-occurrence coherence.

For each topic t (a set of documents):

1. **specificity** of word w, on document frequencies:
   ``s(w, t) = p(w|t) * log(p(w|t) / p(w))`` -- frequent in the topic, rare elsewhere
   (one term of the KL divergence between the topic and the corpus).
2. the ``n_candidates`` most specific words are re-ranked **greedily**: start from
   the most specific word, then repeatedly add the candidate maximizing
   ``s_norm(w) + coherence * mean NPMI(w, selected)``, where NPMI comes from the
   graph's sliding-window co-occurrence counts. Keywords therefore form a
   co-occurring clique instead of a list of independent frequent words.
   Inflected variants of a selected word ("pitch", "pitches", "pitching") are skipped,
   so the ten slots carry ten different notions.
3. with ``diversify``, topics are processed by decreasing size and a word already
   used by a larger topic is only reused when nothing else is left.

Everything is sparse/vectorized except the tiny per-topic greedy loop
(``top_n x n_candidates`` operations per topic).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp


def membership_matrix(groups: Sequence[Sequence[int]], n_docs: int) -> sp.csr_matrix:
    """K x n_docs binary matrix, row t = documents of topic t."""
    rows = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    cols = np.concatenate([np.asarray(g, dtype=np.int64) for g in groups]) \
        if len(groups) else np.zeros(0, dtype=np.int64)
    return sp.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(groups), n_docs))


def specificity(groups: Sequence[Sequence[int]], doc_word: sp.csr_matrix) -> np.ndarray:
    """K x V specificity scores p(w|t) log(p(w|t)/p(w)) on document frequencies."""
    Xb = sp.csr_matrix(doc_word != 0, dtype=np.float32)
    M = membership_matrix(groups, Xb.shape[0])
    df_t = (M @ Xb).toarray()
    sizes = np.maximum(np.asarray(M.sum(axis=1)).ravel(), 1.0)[:, None]
    p_t = df_t / sizes
    p = np.asarray(Xb.sum(axis=0)).ravel() / max(Xb.shape[0], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = p_t * np.log(p_t / p)
    S[~np.isfinite(S)] = 0.0
    return S


class _NPMI:
    """NPMI between word pairs from sliding-window counts (token-level probabilities).
    ``cooc`` is a V x V sparse matrix or a :class:`todds.graph.WindowCooc` (lazy: only
    the requested entries are computed)."""

    def __init__(self, cooc, counts: sp.csr_matrix):
        self.C = cooc if hasattr(cooc, "sub") else sp.csr_matrix(cooc)
        self.freq = np.asarray(counts.sum(axis=0)).ravel()
        self.total = max(float(self.freq.sum()), 1.0)

    def __call__(self, idx: np.ndarray) -> np.ndarray:
        co = self.C.sub(idx) if hasattr(self.C, "sub") else self.C[idx][:, idx].toarray()
        co = co / self.total
        p = self.freq[idx] / self.total
        with np.errstate(divide="ignore", invalid="ignore"):
            R = np.log((co + 1e-12) / np.outer(p, p)) / -np.log(co + 1e-12)
        R[~np.isfinite(R)] = 0.0
        np.fill_diagonal(R, 0.0)
        return R


def extract_keywords(
    groups: Sequence[Sequence[int]],
    doc_word: sp.csr_matrix,
    cooc,
    counts: sp.csr_matrix,
    vocab: Sequence[str],
    top_n: int = 10,
    n_candidates: int = 50,
    coherence: float = 2.0,
    diversify: bool = True,
    banned: set[str] | None = None,
    dedup_variants: bool = False,
) -> list[list[str]]:
    """Keywords for every group of documents (see module docstring)."""
    if len(groups) == 0:
        return []
    S = specificity(groups, doc_word)
    if banned:
        bad = np.fromiter((w in banned or w.isdigit() for w in vocab), dtype=bool,
                          count=len(vocab))
        S[:, bad] = 0.0
    npmi = _NPMI(cooc, counts)
    sizes = np.array([len(g) for g in groups])
    order = np.argsort(-sizes, kind="stable") if diversify else np.arange(len(groups))
    used = np.zeros(S.shape[1], dtype=bool)
    out: list[list[str]] = [[] for _ in groups]
    for t in order:
        s = S[t]
        pool = np.where(s > 0)[0]
        if diversify:
            fresh = pool[~used[pool]]
            pool = fresh if len(fresh) >= top_n else pool
        if len(pool) == 0:
            continue
        cand = pool[np.argsort(-s[pool])[:n_candidates]]
        sel = _greedy_coherent(s[cand] / s[cand].max(), npmi(cand), top_n, coherence,
                               [vocab[i] for i in cand] if dedup_variants else None)
        words = cand[sel]
        used[words] = True
        out[t] = [vocab[i] for i in words]
    return out


_SHORT_SUFFIXES = ("s", "es", "e", "n", "en", "x", "er")


def is_variant(a: str, b: str) -> bool:
    """Light, language-agnostic test for inflected forms of the same word
    ("christian" / "christians" / "christianity", "pitch" / "pitches", "film" / "films",
    "flüchtlinge" / "flüchtlingen"): the shorter word is, up to its last letter, a prefix
    of the longer one and the lengths differ by at most 4. Words of 3-4 letters must be an
    exact prefix followed by a common inflection ("car" / "cars", not "car" / "card")."""
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 3 or len(long_) - len(short) > 4:
        return False
    if len(short) < 5:
        return long_.startswith(short) and long_[len(short):] in _SHORT_SUFFIXES
    common = 0
    for x, y in zip(short, long_):
        if x != y:
            break
        common += 1
    return common >= len(short) - 1


def _greedy_coherent(spec: np.ndarray, R: np.ndarray, top_n: int, coherence: float,
                     words: Sequence[str] | None = None) -> list[int]:
    n = len(spec)
    sel = [0]                                   # most specific word seeds the clique
    acc = R[0].copy()                           # running sum of NPMI to the selection
    free = np.ones(n, dtype=bool)
    free[0] = False

    def drop_variants(j):
        if words is not None:
            for i in np.flatnonzero(free):
                if is_variant(words[i], words[j]):
                    free[i] = False

    drop_variants(0)
    while len(sel) < min(top_n, n) and free.any():
        val = np.where(free, spec + coherence * acc / len(sel), -np.inf)
        j = int(np.argmax(val))
        sel.append(j)
        free[j] = False
        acc += R[j]
        drop_variants(j)
    return sel
