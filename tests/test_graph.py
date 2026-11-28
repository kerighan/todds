import numpy as np
import scipy.sparse as sp

from todds.graph import _bm25, build_cograph

DOCS = [
    ["apple", "banana", "fruit", "sweet", "apple"],
    ["apple", "banana", "fruit", "juice", "sweet"],
    ["goal", "match", "team", "score", "goal"],
    ["goal", "match", "team", "cup", "score"],
    ["apple", "goal", "team", "fruit", "match"],
] * 4


def test_bm25_formula_exact():
    # 2 docs x 2 words
    X = sp.csr_matrix(np.array([[2.0, 0.0], [0.0, 1.0]]))
    k1, b = 1.5, 0.75
    B = _bm25(X, k1=k1, b=b).toarray()
    n = 2
    df = np.array([1.0, 1.0])
    idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))          # log(2) pour chaque mot
    dl = np.array([2.0, 1.0])
    avgdl = dl.mean()
    # doc0, mot0 : tf=2
    d00 = 2 * (k1 + 1) / (2 + k1 * (1 - b + b * dl[0] / avgdl)) * idf[0]
    # doc1, mot1 : tf=1
    d11 = 1 * (k1 + 1) / (1 + k1 * (1 - b + b * dl[1] / avgdl)) * idf[1]
    assert np.isclose(B[0, 0], d00)
    assert np.isclose(B[1, 1], d11)
    assert B[0, 1] == 0 and B[1, 0] == 0
    # idf BM25+ toujours positif
    assert (idf > 0).all()




def test_build_cograph_bm25_is_bipartite_by_default_use():
    docs = [["apple", "banana", "fruit"], ["goal", "match", "team"], ["apple", "fruit", "juice"]]
    G = build_cograph(docs, mode="bm25", window_size=3, word_word=False)
    assert G.n_docs == 3 and G.n_words == len(G.vocab) == 7
    assert G.doc_word.shape == (3, 7) and G.word_word.nnz == 0
    assert G.adjacency().shape == (10, 10)
