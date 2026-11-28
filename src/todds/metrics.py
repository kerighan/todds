"""Evaluation metrics for topic models.

All metrics are implemented locally (no gensim dependency):
- NPMI / UMass topic coherence over tokenized documents
- diversity@k (unique words in top-k keywords)
- external agreement (ARI / NMI) against gold labels
- silhouette of the document assignments in embedding space
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np


def _doc_sets(tokenized: Sequence[Sequence[str]]) -> tuple[dict[str, set[int]], int]:
    df: dict[str, set[int]] = {}
    for i, toks in enumerate(tokenized):
        for w in set(toks):
            df.setdefault(w, set()).add(i)
    return df, len(tokenized)


def _window_counts(tokenized: Sequence[Sequence[str]], window: int | None,
                   wanted: set[str]) -> tuple[dict[str, int], dict[tuple[str, str], int], int, set[str]]:
    """gensim-style boolean sliding-window counts, restricted to `wanted` words.

    Each window of `window` tokens (step 1; a doc shorter than the window is a single
    window; window=None -> whole-document boolean) is one virtual boolean document.
    Replicates gensim's incremental `_slide_window` exactly, including its quirk of
    dropping the edge token even when it still occurs inside the next window (duplicate
    tokens within a window are undercounted, as in gensim). Empty docs still increment
    n (gensim increments num_docs per window/document regardless).
    Returns (word->window count, pair->window count, n_windows, full vocab)."""
    df: dict[str, int] = {}
    cooc: dict[tuple[str, str], int] = {}
    vocab: set[str] = set()
    n = 0
    for doc in tokenized:
        L = len(doc)
        if L == 0:
            n += 1
            continue
        vocab.update(doc)
        if window is None:
            n += 1
            inter = wanted.intersection(doc)
            for w in inter:
                df[w] = df.get(w, 0) + 1
            if len(inter) > 1:
                for a, b in combinations(sorted(inter), 2):
                    cooc[(a, b)] = cooc.get((a, b), 0) + 1
            continue
        if L <= window:
            windows: Iterable[Sequence[str]] = [doc]
        else:
            windows = (doc[s:s + window] for s in range(L - window + 1))
        uniq: set[str] | None = None
        prev_edge: str | None = None
        for win in windows:
            mapped = [w if w in wanted else None for w in win]
            if uniq is None:
                uniq = {m for m in mapped if m is not None}
            else:
                if prev_edge is not None:
                    uniq.discard(prev_edge)
                if mapped[-1] is not None:
                    uniq.add(mapped[-1])
            prev_edge = mapped[0]
            n += 1
            for w in uniq:
                df[w] = df.get(w, 0) + 1
            if len(uniq) > 1:
                for a, b in combinations(sorted(uniq), 2):
                    cooc[(a, b)] = cooc.get((a, b), 0) + 1
    return df, cooc, n, vocab


def npmi_coherence(topics: Sequence[Sequence[str]], tokenized: Sequence[Sequence[str]],
                   top_n: int = 10, window: int | None = 10) -> float:
    """NPMI, gensim `c_npmi`-compatible (validated exact vs gensim CoherenceModel).

    Probabilities are boolean over sliding windows of `window` tokens
    (gensim default window=10; pass window=None for whole-document boolean,
    the classic Bouma 2009 definition). Per pair:
    npmi = log((p12+eps)/(p1*p2)) / -log(p12+eps), eps=1e-12 (so p12=0 pairs score
    slightly above -1, exactly like gensim). Per-topic mean over word pairs,
    then unweighted mean over topics. Duplicate and out-of-vocab words removed."""
    if window is not None and window < 1:
        raise ValueError("window must be >= 1 or None")
    wanted = {w for t in topics for w in t}
    df, cooc, n, vocab = _window_counts(tokenized, window, wanted)
    if n == 0:
        return 0.0
    eps = 1e-12
    per_topic = []
    for topic in topics:
        words = list(dict.fromkeys(w for w in topic if w in vocab))[:top_n]
        scores = []
        for i in range(len(words)):
            wi = words[i]
            p1 = df[wi] / n
            for j in range(i + 1, len(words)):
                wj = words[j]
                p2 = df[wj] / n
                key = (wi, wj) if wi < wj else (wj, wi)
                p12 = cooc.get(key, 0) / n
                m_lr = np.log((p12 + eps) / (p1 * p2))
                scores.append(m_lr / (-np.log(p12 + eps)))
        if scores:
            per_topic.append(float(np.mean(scores)))
    return float(np.mean(per_topic)) if per_topic else 0.0


def umass_coherence(topics: Sequence[Sequence[str]], tokenized: Sequence[Sequence[str]],
                    top_n: int = 10) -> float:
    """UMass, gensim-compatible (validated to ~1e-12 vs gensim CoherenceModel):
    per topic, mean over pairs (w_i, w_j) with i > j of
    log((D(wi,wj)/N + 1e-12) / (D(wj)/N))  -- denominator is the EARLIER word (w*),
    epsilon (not +1) smoothing; pairs with an out-of-corpus word or D(wj)==0 score 0.0.
    Then unweighted mean over topics. Duplicate and out-of-corpus words are removed
    (gensim drops OOV words via doc2bow)."""
    df, n = _doc_sets(tokenized)
    if n == 0:
        return 0.0
    eps = 1e-12
    per_topic = []
    for topic in topics:
        words = list(dict.fromkeys(w for w in topic if w in df))[:top_n]
        scores = []
        for j, w_star in enumerate(words):
            dj = len(df[w_star])
            for i in range(j + 1, len(words)):
                w_prime = words[i]
                dij = len(df[w_prime] & df[w_star])
                scores.append(float(np.log((dij / n + eps) / (dj / n))))
        if scores:
            per_topic.append(float(np.mean(scores)))
    return float(np.mean(per_topic)) if per_topic else 0.0


def diversity(topics: Sequence[Sequence[str]], top_n: int = 10) -> float:
    """Fraction of unique words across the top-`top_n` keywords of all topics."""
    all_words: list[str] = []
    for topic in topics:
        all_words.extend(topic[:top_n])
    if not all_words:
        return 0.0
    return len(set(all_words)) / len(all_words)


def external_scores(doc_topics: np.ndarray, labels: np.ndarray) -> dict:
    """ARI / NMI vs gold labels. Computed on all docs and on inliers only."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    doc_topics = np.asarray(doc_topics)
    labels = np.asarray(labels)
    out = {
        "ari": float(adjusted_rand_score(labels, doc_topics)),
        "nmi": float(normalized_mutual_info_score(labels, doc_topics)),
    }
    mask = doc_topics != -1
    if mask.sum() > 1 and len(set(doc_topics[mask])) > 1 and len(set(labels[mask])) > 1:
        from sklearn.metrics import homogeneity_score
        out["ari_inliers"] = float(adjusted_rand_score(labels[mask], doc_topics[mask]))
        out["nmi_inliers"] = float(normalized_mutual_info_score(labels[mask], doc_topics[mask]))
        # homogeneity: do topics contain a single gold class? Unlike ARI/NMI it does not
        # penalize a model for finding finer topics than the gold classes.
        out["homogeneity"] = float(homogeneity_score(labels[mask], doc_topics[mask]))
    else:
        out["ari_inliers"] = float("nan")
        out["nmi_inliers"] = float("nan")
        out["homogeneity"] = float("nan")
    return out


def silhouette(embeddings: np.ndarray, doc_topics: np.ndarray) -> float:
    from sklearn.metrics import silhouette_score

    mask = np.asarray(doc_topics) != -1
    X = np.asarray(embeddings)[mask]
    y = np.asarray(doc_topics)[mask]
    if len(set(y)) < 2 or len(y) <= len(set(y)):
        return float("nan")
    return float(silhouette_score(X, y, metric="cosine"))


def evaluate(
    doc_topics: np.ndarray,
    topics_keywords: Sequence[Sequence[str]],
    tokenized: Sequence[Sequence[str]] | None = None,
    labels: np.ndarray | None = None,
    embeddings: np.ndarray | None = None,
    top_n: int = 10,
) -> dict:
    """Full metric bundle for one model run."""
    doc_topics = np.asarray(doc_topics)
    topics_keywords = [t for t in topics_keywords if t]  # drop outlier "topic"
    n_topics = len(set(doc_topics) - {-1})
    res = {
        "n_topics": int(n_topics),
        "outlier_ratio": float(np.mean(doc_topics == -1)),
        "diversity": diversity(topics_keywords, top_n=top_n),
    }
    if tokenized is not None and topics_keywords:
        res["npmi"] = npmi_coherence(topics_keywords, tokenized, top_n=top_n)
        res["umass"] = umass_coherence(topics_keywords, tokenized, top_n=top_n)
    else:
        res["npmi"] = res["umass"] = float("nan")
    if labels is not None:
        res.update(external_scores(doc_topics, labels))
    if embeddings is not None:
        res["silhouette"] = silhouette(embeddings, doc_topics)
    else:
        res["silhouette"] = float("nan")
    sizes = Counter(doc_topics[doc_topics != -1])
    if sizes:
        res["mean_topic_size"] = float(np.mean(list(sizes.values())))
    else:
        res["mean_topic_size"] = 0.0
    return res
