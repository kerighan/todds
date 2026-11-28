import numpy as np

from todds.metrics import diversity, evaluate, npmi_coherence, umass_coherence

TOK = [
    ["apple", "banana", "fruit"],
    ["apple", "banana"],
    ["goal", "match", "team"],
    ["goal", "match"],
]


def test_npmi_range():
    topics = [["apple", "banana"], ["goal", "match"]]
    v = npmi_coherence(topics, TOK, top_n=2)
    # eps smoothing (gensim convention) can push the bound by ~1e-12
    assert -1.0 - 1e-9 <= v <= 1.0 + 1e-9
    assert v > 0  # co-occurring pairs


def test_npmi_exact_value():
    # N=3, df(a)=3, df(b)=2, df(a&b)=2 (docs shorter than window -> whole-doc boolean)
    texts = [["a", "b"], ["a", "b"], ["a"]]
    p1, p2, p12 = 3 / 3, 2 / 3, 2 / 3
    expected = np.log(p12 / (p1 * p2)) / (-np.log(p12))
    assert np.isclose(npmi_coherence([["a", "b"]], texts), expected)
    assert np.isclose(npmi_coherence([["a", "b"]], texts, window=None), expected)
    # p12 = 0 -> gensim convention: log(eps/(p1*p2)) / -log(eps), slightly above -1
    eps = 1e-12
    p1 = p2 = 1 / 2
    expected0 = np.log(eps / (p1 * p2)) / (-np.log(eps))
    assert np.isclose(npmi_coherence([["a", "b"]], [["a"], ["b"]]), expected0)
    # duplicates in a topic must not count as a perfect self-pair
    with_dup = npmi_coherence([["a", "a", "b"]], texts)
    without_dup = npmi_coherence([["a", "b"]], texts)
    assert np.isclose(with_dup, without_dup)


def test_npmi_sliding_window():
    # doc of length 12, window 10 -> 3 windows: [a,f..], [f..], [f..]
    # D(a)=1, D(f)=3, D(a,f)=1, n=3 -> pmi = log((1/3)/(1/3*1)) = 0 -> npmi = 0
    doc = ["a"] + ["f"] * 11
    assert np.isclose(npmi_coherence([["a", "f"]], [doc], window=10), 0.0)


def test_npmi_sliding_window_duplicate_quirk():
    # gensim's incremental slide drops the edge token even if it re-occurs in the next
    # window. docs [['a','b','a','c'], ['a','b','c']], window=3:
    # windows: [a,b,a]->{a,b}, [b,a,c]->{b,c} (a dropped!), [a,b,c]->{a,b,c}
    # D(a)=2, D(b)=3, D(c)=2, cooc(a,b)=2, cooc(a,c)=1, cooc(b,c)=2, n=3
    docs = [["a", "b", "a", "c"], ["a", "b", "c"]]
    eps = 1e-12
    n = 3
    counts = {("a", "b"): (2, 3, 2), ("a", "c"): (2, 2, 1), ("b", "c"): (3, 2, 2)}
    scores = []
    for (wa, wb), (da, db, dab) in counts.items():
        p1, p2, p12 = da / n, db / n, dab / n
        scores.append(np.log((p12 + eps) / (p1 * p2)) / (-np.log(p12 + eps)))
    expected = float(np.mean(scores))
    assert np.isclose(npmi_coherence([["a", "b", "c"]], docs, window=3), expected)


def test_umass_exact_value():
    # gensim convention: pair (w_i, w_j) i>j, denominator = earlier word w*.
    # topic ['a','b']: w*='a', D(a)=3, D(a,b)=2, N=3 -> log((2/3)/(3/3)) = log(2/3)
    texts = [["a", "b"], ["a", "b"], ["a"]]
    assert np.isclose(umass_coherence([["a", "b"]], texts), np.log(2 / 3))


def test_umass_finite():
    topics = [["apple", "banana"], ["goal", "match"]]
    v = umass_coherence(topics, TOK, top_n=2)
    assert np.isfinite(v)


def test_diversity():
    assert diversity([["a", "b"], ["c", "d"]], top_n=2) == 1.0
    assert diversity([["a", "b"], ["a", "b"]], top_n=2) == 0.5


def test_evaluate_bundle():
    doc_topics = np.array([0, 0, 1, 1, -1])
    labels = np.array([0, 0, 1, 1, 2])
    res = evaluate(doc_topics, [["apple", "banana"], ["goal", "match"]],
                   tokenized=TOK + ["x y"], labels=labels,
                   embeddings=np.random.default_rng(0).normal(size=(5, 8)), top_n=2)
    assert res["n_topics"] == 2
    assert res["outlier_ratio"] == 0.2
    assert 0 <= res["diversity"] <= 1
    assert "ari" in res and "nmi" in res
