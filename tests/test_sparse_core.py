"""Sparse core: co-occurrence counts, top-k, communities, keywords, smoothing."""
import numpy as np
import scipy.sparse as sp

from todds.assignment import knn_graph, refine_centroids, smooth_embeddings
from todds.community import detect_communities, eigenvector_centrality
from todds.graph import _masked_gram, _topk_per_row, build_cograph, sliding_cooccurrence
from todds.keywords import extract_keywords, specificity


def _naive_cooc(docs, vocab, w):
    idx = {t: i for i, t in enumerate(vocab)}
    C = np.zeros((len(vocab), len(vocab)))
    for d in docs:
        ids = [idx[t] for t in d if t in idx]
        for i in range(len(ids)):
            for j in range(i + 1, min(i + w + 1, len(ids))):
                if ids[i] != ids[j]:
                    C[ids[i], ids[j]] += 1
                    C[ids[j], ids[i]] += 1
    return C


def test_sliding_cooccurrence_matches_naive():
    rng = np.random.default_rng(0)
    vocab = list("abcdefgh")
    docs = [list(rng.choice(vocab, size=rng.integers(0, 25))) for _ in range(30)]
    for w in (1, 3, 10, 100):
        got = sliding_cooccurrence(docs, vocab, w, chunk=2).toarray()
        assert np.allclose(got, _naive_cooc(docs, vocab, w))


def test_topk_per_row_keeps_largest():
    W = sp.csr_matrix(np.array([[0, 5, 1, 3], [2, 0, 0, 0], [9, 8, 7, 0], [0, 0, 0, 0]], float))
    T = _topk_per_row(W, 2).toarray()
    assert np.array_equal(T[0], [0, 5, 0, 3])
    assert np.array_equal(T[1], [2, 0, 0, 0])
    assert np.array_equal(T[2], [9, 8, 0, 0])


def test_masked_gram_equals_dense():
    rng = np.random.default_rng(1)
    B = sp.csr_matrix(rng.random((20, 9)) * (rng.random((20, 9)) < 0.4))
    M = sp.csr_matrix(rng.random((9, 9)) < 0.5)
    full = (B.T @ B).toarray() * M.toarray()
    full[full < 0.3] = 0
    assert np.allclose(_masked_gram(B, M, 0.3, block=4).toarray(), full)


def test_communities_sparse_and_backends():
    # two dense blocks joined by one weak edge
    A = np.zeros((10, 10))
    A[:5, :5] = 1
    A[5:, 5:] = 1
    A[4, 5] = A[5, 4] = 0.1
    np.fill_diagonal(A, 0)
    for algo in ("leiden", "louvain"):
        lab = detect_communities(sp.csr_matrix(A), algorithm=algo, resolution=1.0)
        assert len(set(lab[:5])) == 1 and len(set(lab[5:])) == 1 and lab[0] != lab[9]


def test_eigenvector_centrality_per_component():
    A = np.zeros((6, 6))
    A[0, 1] = A[1, 0] = A[1, 2] = A[2, 1] = 1     # path 0-1-2
    A[3, 4] = A[4, 3] = 1                         # pair 3-4, node 5 isolated
    c = eigenvector_centrality(sp.csr_matrix(A))
    assert c[1] == 1.0 and c[1] > c[0] > 0 and c[3] > 0 and c[5] == 0


def test_keywords_specific_and_coherent():
    topic_a = [["rocket", "orbit", "launch", "common"]] * 10
    topic_b = [["guitar", "chord", "melody", "common"]] * 10
    docs = topic_a + topic_b
    G = build_cograph(docs, mode="bm25", window_size=3, threshold=0.0, k=0)
    groups = [list(range(10)), list(range(10, 20))]
    S = specificity(groups, G.doc_word)
    assert S[0, G.vocab.index("common")] == 0      # shared word is not specific
    kws = extract_keywords(groups, G.doc_word, G.cooc, G.counts, G.vocab, top_n=3)
    assert set(kws[0]) == {"rocket", "orbit", "launch"}
    assert set(kws[1]) == {"guitar", "chord", "melody"}


def test_smoothing_and_refinement():
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((3, 16))
    y = np.repeat(np.arange(3), 30)
    X = centers[y] + 0.8 * rng.standard_normal((90, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    P = knn_graph(X, k=5)
    assert np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1.0)
    Z = smooth_embeddings(X, k=5, alpha=0.8)
    assert Z.shape == X.shape and np.allclose(np.linalg.norm(Z, axis=1), 1, atol=1e-5)
    noisy = y.copy()
    noisy[rng.choice(90, 20, replace=False)] = rng.integers(0, 3, 20)
    lab, conf = refine_centroids(Z, noisy, 5, lambda s: 0.0)
    assert (lab == y).mean() > (noisy == y).mean() and len(conf) == 90


def test_topic_ppr_routes_docs_to_their_vocabulary():
    from todds.membership import membership_scores, ppr_share, topic_ppr
    docs = [["rocket", "orbit"]] * 5 + [["guitar", "chord"]] * 5 + [["rocket", "chord"]]
    G = build_cograph(docs, mode="bm25", window_size=2, threshold=0.0, k=0)
    y = np.array([0] * 5 + [1] * 5 + [0])
    P = topic_ppr(G.adjacency(), G.n_docs, G.vocab, [["rocket", "orbit"], ["guitar", "chord"]])
    share = ppr_share(P, y)
    assert share[0] > 0.8 and share[5] > 0.8 and 0.2 < share[10] < 0.8   # ambiguous doc
    m = membership_scores(np.ones(11), share, y)
    assert m[10] == m.min()


def test_graph_purity_prefers_true_partition():
    from todds.membership import graph_purity
    docs = [["rocket", "orbit", "launch"]] * 8 + [["guitar", "chord", "melody"]] * 8
    G = build_cograph(docs, mode="bm25", window_size=3, threshold=0.0, k=0)
    good = np.array([0] * 8 + [1] * 8)
    bad = np.array([0, 1] * 8)
    assert graph_purity(G, good)[0].mean() == 1.0
    assert graph_purity(G, bad)[0].mean() < 1.0
    assert not graph_purity(G, np.full(16, -1))[0].any()


def _planted(seed=0, sizes=(30, 40, 50), noise=15):
    """Dense blocks of different density + weakly attached noise nodes."""
    rng = np.random.default_rng(seed)
    n = sum(sizes) + noise
    A = np.zeros((n, n))
    s = 0
    for size, p in zip(sizes, (0.6, 0.4, 0.3)):
        B = (rng.random((size, size)) < p) * rng.uniform(0.5, 1.0, (size, size))
        A[s:s + size, s:s + size] = B
        s += size
    for i in range(s, n):                                  # noise: 2 weak random links
        for j in rng.choice(s, 2, replace=False):
            A[i, j] = 0.1
    A = np.triu(A, 1)
    return sp.csr_matrix(A + A.T), np.repeat(np.arange(len(sizes)), sizes), s


def test_stability_clustering_recovers_planted_blocks():
    from sklearn.metrics import adjusted_rand_score
    from todds.hierarchy import stability_clustering
    A, truth, n_core = _planted()
    lab, persist, sel, tree = stability_clustering(A, min_size=10, n_steps=40)
    assert adjusted_rand_score(truth, lab[:n_core]) > 0.9
    assert (lab[n_core:] == -1).mean() > 0.5                # most noise nodes are outliers
    assert persist[:n_core].mean() > persist[n_core:].mean()
    assert ((persist >= 0) & (persist <= 1)).all()


def test_stability_clustering_scale_free():
    from todds.hierarchy import stability_clustering
    A, _, _ = _planted(seed=1)
    a = stability_clustering(A, min_size=10, n_steps=40)[0]
    b = stability_clustering(A * 7.0, min_size=10, n_steps=40)[0]
    assert np.array_equal(a, b)                            # gamma range follows the weights


def test_agglomerative_build_recovers_planted_blocks():
    from sklearn.metrics import adjusted_rand_score
    from todds.hierarchy import stability_clustering
    A, truth, n_core = _planted(seed=2)
    lab = stability_clustering(A, min_size=10, n_steps=40, build="agglomerative")[0]
    assert adjusted_rand_score(truth, lab[:n_core]) > 0.9
    assert (lab[n_core:] == -1).mean() > 0.5


def test_outsider_pvalues_and_significance():
    from todds.membership import membership_significance, outsider_pvalues
    y = np.array([0, 0, 0, 1, 1, 1, -1])
    M = np.array([[.9, .1], [.8, .2], [.2, .7], [.1, .9], [.2, .8], [.3, .6], [.5, .5]])
    p = outsider_pvalues(M, y)
    assert p[0] < p[2] and p[3] < p[5] and p[6] == 1.0      # doc 2 looks like an outsider
    s = membership_significance(M, M, y)
    assert s[2] == s[:3].max() and (s[:6] <= 1).all()
    pooled = outsider_pvalues(M, y, pooled=True)
    assert pooled[0] < pooled[2] and pooled[6] == 1.0


def test_neighbour_agreement_and_three_view_score():
    from todds.membership import membership_scores, neighbour_agreement
    A = np.zeros((6, 6))
    for i, j in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]:
        A[i, j] = A[j, i] = 1.0
    y = np.array([0, 0, 0, 1, 1, 1])
    NT = neighbour_agreement(sp.csr_matrix(A), y, 2)
    assert np.allclose(NT.sum(axis=1), 1.0) and NT[0, 0] == 1.0 and abs(NT[2, 0] - 2 / 3) < 1e-9
    m = membership_scores(np.ones(6), np.ones(6), NT[np.arange(6), y], doc_topics=y)
    assert m[2] < m[0] and m[3] < m[5]


def test_bipartite_cograph_has_no_word_block():
    docs = [["a", "b", "c"], ["a", "b"], ["c", "d"]]
    G = build_cograph(docs, mode="bm25", threshold=0.0, k=0, word_word=False)
    assert G.word_word.nnz == 0 and G.doc_word.nnz > 0 and G.cooc.nnz > 0   # cooc is lazy


def test_lazy_window_counts_equal_full_matrix():
    rng = np.random.default_rng(3)
    vocab = [f"w{i}" for i in range(40)]
    docs = [list(rng.choice(vocab, size=rng.integers(0, 60))) for _ in range(50)]
    G = build_cograph(docs, mode="bm25", window_size=7, threshold=0.0, k=0, word_word=False)
    full = sliding_cooccurrence(docs, G.vocab, 7).toarray()
    for _ in range(5):
        idx = rng.choice(len(G.vocab), size=12, replace=False)
        assert np.array_equal(G.window.sub(idx), full[np.ix_(idx, idx)])
    assert np.array_equal(G.cooc.toarray(), full)


def test_snn_sharpening_of_knn_graph():
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((3, 16))
    X = centers[np.repeat(np.arange(3), 40)] + 0.9 * rng.standard_normal((120, 16))
    base = knn_graph(X, k=10, normalize=False)
    jac = knn_graph(X, k=10, normalize=False, snn="jaccard")
    mut = knn_graph(X, k=10, normalize=False, snn="mutual")
    assert (jac != 0).nnz <= (base != 0).nnz and (mut != 0).nnz <= (base != 0).nnz
    assert abs(jac - jac.T).max() < 1e-6 and abs(mut - mut.T).max() < 1e-6
    r, c = jac.nonzero()                     # Jaccard factor is in (0, 1]
    assert (jac[r, c] <= base[r, c] + 1e-6).all()
    y = np.repeat(np.arange(3), 40)          # sharpening removes more cross-cluster weight
    cross = lambda A: A[y[:, None] != y[None, :]].sum() / A.sum()
    assert cross(jac.toarray()) < cross(base.toarray())


def test_keyword_variants_are_skipped():
    from todds.keywords import is_variant
    assert is_variant("christian", "christians") and is_variant("christian", "christianity")
    assert is_variant("pitch", "pitches") and is_variant("film", "films")
    assert is_variant("flüchtlinge", "flüchtlingen") and is_variant("car", "cars")
    assert not is_variant("car", "card") and not is_variant("organ", "organization")
    assert not is_variant("space", "orbit")
    docs = [["rocket", "rockets", "orbit", "launch", "common"]] * 10 + \
           [["guitar", "guitars", "chord", "melody", "common"]] * 10
    G = build_cograph(docs, mode="bm25", window_size=4, threshold=0.0, k=0, word_word=False)
    kws = extract_keywords([list(range(10)), list(range(10, 20))], G.doc_word, G.window,
                           G.counts, G.vocab, top_n=3, dedup_variants=True)
    assert not ({"rocket", "rockets"} <= set(kws[0])) and not ({"guitar", "guitars"} <= set(kws[1]))


def test_tokenizer_keeps_all_unicode_letters():
    from todds.preprocessing import preprocess
    toks = preprocess(["Les œuvres du musée, straße und señor"] * 3, lang="xx", min_df=1, max_df=1.0)
    assert {"œuvres", "musée", "straße", "señor"} <= set(toks[0])


def test_membership_probability_is_a_probability_and_rewards_keyword_mass():
    import numpy as np
    from todds.membership import MEMBERSHIP_WEIGHTS, membership_probability
    f = {k: np.array([0.2, 0.2]) for k in MEMBERSHIP_WEIGHTS}
    f["kw_bm25"] = np.array([0.0, 0.5])
    p = membership_probability(f)
    assert ((p > 0) & (p < 1)).all() and p[1] > p[0]
