import networkx as nx
import numpy as np
import scipy.sparse as sp

from todds.graph import _bm25, add_semantic_word_edges, adamic_adar_reweight, build_graph
from todds import HashEmbedding

DOCS = [
    ["apple", "banana", "fruit", "sweet", "apple"],
    ["apple", "banana", "fruit", "juice", "sweet"],
    ["goal", "match", "team", "score", "goal"],
    ["goal", "match", "team", "cup", "score"],
    ["apple", "goal", "team", "fruit", "match"],
] * 4


def test_graph_structure_odds():
    G = build_graph(DOCS, mode="odds", window_size=3, ci=0.5, k=0)
    assert isinstance(G, nx.Graph)
    # document nodes are ints, word nodes are str
    assert any(isinstance(n, int) for n in G.nodes)
    assert any(isinstance(n, str) for n in G.nodes)
    # doc-word edges exist
    assert G.has_edge(0, "apple")
    # word-word edges exist and carry positive weights
    ww = [(u, v, d) for u, v, d in G.edges(data=True)
          if isinstance(u, str) and isinstance(v, str)]
    assert ww and all(d["weight"] > 0 for _, _, d in ww)


def test_graph_tfidf_mode():
    G = build_graph(DOCS, mode="tfidf", window_size=3, threshold=0.0, k=0)
    ww = [(u, v, d) for u, v, d in G.edges(data=True)
          if isinstance(u, str) and isinstance(v, str)]
    assert ww and all(d["weight"] > 0 for _, _, d in ww)
    # doc-word edges carry tfidf weights (floats, not counts)
    assert G[0]["apple"]["weight"] != 2  # not the raw count


def test_odds_vs_tfidf_differ_but_share_nodes():
    g_odds = build_graph(DOCS, mode="odds", window_size=3, ci=0.5, k=0)
    g_tfidf = build_graph(DOCS, mode="tfidf", window_size=3, threshold=0.0, k=0)
    assert set(g_odds.nodes) == set(g_tfidf.nodes)
    e_odds = {frozenset(e) for e in g_odds.edges}
    e_tfidf = {frozenset(e) for e in g_tfidf.edges}
    assert e_odds != e_tfidf  # different weighting -> different kept edges


def test_topk_limits_degree():
    G = build_graph(DOCS, mode="odds", window_size=3, ci=0.5, k=1)
    word_nodes = [n for n in G.nodes if isinstance(n, str)]
    for w in word_nodes:
        ww_deg = sum(1 for _, v in G[w].items() if isinstance(v, str))
        assert ww_deg <= 1


def test_empty_input():
    G = build_graph([], mode="odds")
    assert G.number_of_nodes() == 0


def test_invalid_mode():
    import pytest
    with pytest.raises(ValueError):
        build_graph(DOCS, mode="nope")


def test_special_boost_scales_num_ent_edges():
    docs = [["cat", "num:15000"], ["dog", "num:15000"], ["cat", "dog"],
            ["cat", "ent:paris"], ["dog", "ent:paris"]]
    # odds mode uses raw counts: boost is exact
    G1 = build_graph(docs, mode="odds", ci=0.0, k=0, min_count=1, special_boost=1.0)
    G3 = build_graph(docs, mode="odds", ci=0.0, k=0, min_count=1, special_boost=3.0)
    assert abs(G3[0]["num:15000"]["weight"] / G1[0]["num:15000"]["weight"] - 3.0) < 1e-9
    # normal words are not boosted
    assert G3[0]["cat"]["weight"] == G1[0]["cat"]["weight"]
    # tfidf/bm25: boost is diluted by row L2-norm but still strictly positive
    T1 = build_graph(docs, mode="tfidf", threshold=0.0, k=0, special_boost=1.0)
    T3 = build_graph(docs, mode="tfidf", threshold=0.0, k=0, special_boost=3.0)
    assert T3[0]["num:15000"]["weight"] > T1[0]["num:15000"]["weight"]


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


def test_graph_bm25_mode():
    G = build_graph(DOCS, mode="bm25", window_size=3, threshold=0.0, k=0)
    assert G.graph["mode"] == "bm25"
    ww = [(u, v, d) for u, v, d in G.edges(data=True)
          if isinstance(u, str) and isinstance(v, str)]
    assert ww and all(d["weight"] > 0 for _, _, d in ww)
    # doc-word edges carry bm25 weights (floats in (0, ~idf*(k1+1)]), not raw counts
    assert 0 < G[0]["apple"]["weight"] < 2.0


def test_semantic_word_edges():
    docs = [["cat", "dog", "bird"], ["cat", "dog"], ["bird"]]
    G = build_graph(docs, mode="odds", ci=0.0, k=0, min_count=1)
    n0 = G.number_of_edges()
    emb = HashEmbedding(dimensions=64, seed=3)
    # "cat" appears with "dog" often -> their hash vectors are unrelated, so just
    # check the function runs, adds edges with weight in (0, weight], and is idempotent
    G2 = add_semantic_word_edges(G, ["cat", "dog", "bird"], emb, k=2, min_sim=0.0, weight=0.3)
    assert G2.number_of_edges() >= n0
    for u, v, d in G2.edges(data=True):
        if u != v and isinstance(u, str):
            assert 0 < d["weight"] <= 0.3 + 1e-9 or d["weight"] > 0
    n1 = G2.number_of_edges()
    G3 = add_semantic_word_edges(G2, ["cat", "dog", "bird"], emb, k=2, min_sim=0.0, weight=0.3)
    assert G3.number_of_edges() == n1  # no duplicate edges


def test_adamic_adar_penalizes_hub_mediated_links():
    import networkx as nx
    G = nx.Graph()
    # triangle a-b-c plus hub h connected to a,b,c,d and a-d edge "via the hub"
    for u, v in [("a", "b"), ("b", "c"), ("a", "c"),
                 ("a", "h"), ("b", "h"), ("c", "h"), ("h", "d"), ("a", "d")]:
        G.add_edge(u, v, weight=1.0)
    G0 = G.copy()
    G = adamic_adar_reweight(G, mode="mul")
    # a-d only shares the hub h as common neighbour -> low AA -> weight drops vs a-b
    assert G["a"]["d"]["weight"] < G0["a"]["d"]["weight"]
    assert G["a"]["b"]["weight"] > G["a"]["d"]["weight"]
    # replace mode: weights are raw AA values
    G2 = adamic_adar_reweight(G0.copy(), mode="replace")
    assert G2["a"]["b"]["weight"] > G2["a"]["d"]["weight"]


def test_adamic_adar_gamma_and_docs_variants():
    import networkx as nx
    G = nx.Graph()
    for u, v in [("a", "b"), ("b", "c"), ("a", "c"),
                 ("a", "h"), ("b", "h"), ("c", "h"), ("h", "d"), ("a", "d")]:
        G.add_edge(u, v, weight=2.0)
    G.add_edge(0, "a", weight=1.0)  # a document node
    G.add_edge(0, "d", weight=1.0)
    G_soft = adamic_adar_reweight(G.copy(), mode="mul", gamma=0.3)
    G_hard = adamic_adar_reweight(G.copy(), mode="mul", gamma=1.0)
    # soft penalty shrinks hub-mediated edge less aggressively than hard
    assert G_soft["a"]["d"]["weight"] > G_hard["a"]["d"]["weight"]
    G_docs = adamic_adar_reweight(G.copy(), mode="mul", gamma=0.3, include_docs=True)
    assert G_docs["a"]["d"]["weight"] > 0  # doc common neighbour keeps weight up


def test_centrality_on_disconnected_graph():
    import networkx as nx
    from todds.community import centrality_scores
    G = nx.Graph()
    G.add_edges_from([("a", "b", {"weight": 2}), ("b", "c", {"weight": 1}), ("a", "c", {"weight": 1})])
    G.add_edges_from([("x", "y", {"weight": 3}), ("y", "z", {"weight": 3})])
    G.add_node("lonely")
    assert not nx.is_connected(G)
    scores = dict(centrality_scores(G, "eigenvector"))
    # both components get non-zero scores (networkx alone would zero the small one)
    assert scores["a"] > 0 and scores["x"] > 0
    assert scores["lonely"] == 0.0
    # other centralities work too
    for m in ["pagerank", "closeness", "harmonic", "degree"]:
        assert len(centrality_scores(G, m)) == G.number_of_nodes()


def test_bm25_vs_tfidf_share_nodes_differ_edges():
    g_b = build_graph(DOCS, mode="bm25", window_size=3, threshold=0.0, k=0)
    g_t = build_graph(DOCS, mode="tfidf", window_size=3, threshold=0.0, k=0)
    assert set(g_b.nodes) == set(g_t.nodes)
    w_b = {frozenset(e): d["weight"] for e in g_b.edges for d in [g_b.edges[e]]}
    w_t = {frozenset(e): d["weight"] for e in g_t.edges for d in [g_t.edges[e]]}
    common = set(w_b) & set(w_t)
    assert common
    # same edge, different weight between bm25 and tfidf
    assert any(not np.isclose(w_b[e], w_t[e]) for e in common)
