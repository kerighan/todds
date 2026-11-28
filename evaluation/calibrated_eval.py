"""Calibrated membership filter with leave-one-corpus-out coefficients, judged afresh, against
BERTopic at equal coverage.

    OPENROUTER_API_KEY=... python -m evaluation.calibrated_eval <time budget in s>

Resumable (finished runs are skipped). Needs the embedding cache of evaluation.benchmark and
results/membership_features.csv (evaluation.membership_features).
"""
import sys, os, json, time, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src"); sys.path.insert(0, ".")
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from evaluation.datasets import load_benchmark
from evaluation.harness import CachedDocEmbedding
from evaluation.benchmark import judge_run, run_bertopic
from todds import TopicModel
from todds.membership import neighbour_agreement
C = os.environ.get("TODDS_BENCH_CACHE", ".bench_cache") + "/"   # embeddings X_{corpus}_{n}_{seed}.npy written by evaluation.benchmark
KEY = os.environ["OPENROUTER_API_KEY"]
COLS = ["conf", "ppr", "nt", "kw_bm25", "r_ex", "persist", "t_kwcov", "t_ppr", "t_nt"]
D = pd.read_csv("results/membership_features.csv")
def features(m, r):
    y = r.doc_topics; kw = list(r.topics.loc[r.topics.topic >= 0, "keywords"]); n = len(y); K = y.max() + 1; yy = np.maximum(y, 0); ar = np.arange(n); a = y >= 0
    E = normalize(r.embeddings); M = sp.csr_matrix((np.ones(a.sum()), (y[a], np.flatnonzero(a))), shape=(K, n)); own = (E @ normalize(M @ E).T)[ar, yy]
    DW = r.cograph.doc_word; B = normalize(DW.astype(np.float64)); nt = neighbour_agreement(sp.csr_matrix(m._doc_graph), y, K)[ar, yy]
    vocab = {w: i for i, w in enumerate(r.cograph.vocab)}; KW = sp.lil_matrix((K, DW.shape[1]))
    for t, k in enumerate(kw):
        for w in k:
            w = w.replace(" ", "_")
            if w in vocab: KW[t, vocab[w]] = 1
    KW = sp.csr_matrix(KW); kwh = np.asarray((sp.csr_matrix(DW != 0, dtype=np.float64) @ KW.T).todense())[ar, yy]; bm = np.asarray((B @ KW.T).todense())[ar, yy]
    ex = np.zeros(n); rex = np.zeros(n)
    for t in range(K):
        i = np.flatnonzero(y == t); top = i[np.argsort(-own[i])[:6]]; G = E[i] @ E[top].T; ex[i] = np.sort(G, 1)[:, -6:-1].mean(1) if len(top) > 5 else G.mean(1); rex[i] = (rankdata(ex[i]) - 0.5) / len(i)
    tm = lambda v: (np.bincount(yy, v * a, K) / np.maximum(np.bincount(yy, a * 1.0, K), 1))[yy]
    F = dict(conf=own, ppr=r.doc_ppr_share, nt=nt, kw_bm25=bm, r_ex=rex, persist=r.doc_persistence, t_kwcov=tm((kwh > 0) * 1.0), t_ppr=tm(r.doc_ppr_share), t_nt=tm(nt))
    return np.column_stack([F[c] for c in COLS])
def cut(y, keep, min_size=5):
    y = np.where(keep, y, -1); sz = np.bincount(y[y >= 0], minlength=y.max() + 1); y = np.where((y >= 0) & (sz[np.maximum(y, 0)] < min_size), -1, y)
    ids = np.unique(y[y >= 0]); remap = -np.ones(y.max() + 2, int); remap[ids] = np.arange(len(ids)); return remap[y], ids
budget = float(sys.argv[1]); t0 = time.time(); path = "results/calibrated_filter.jsonl"
done = {(r["dataset"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set(); out = open(path, "a")
for seed in (0, 1, 2):
    for name in "20news,agnews,bbc,dbpedia,gnad10,mlsum-fr,mlsum-es".split(","):
        if (name, seed) in done: continue
        if time.time() - t0 > budget: print("budget"); sys.exit()
        ds = load_benchmark(name, 2000, seed); X = np.load(C + f"X_{name}_{len(ds.texts)}_{seed}.npy")
        m = TopicModel(embedding=CachedDocEmbedding(None, ds.texts, X), lang=ds.lang, seed=seed, verbose=False, membership=None); r = m.fit(ds.texts); y0 = r.doc_topics
        tr = D.corpus != name; lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(D.loc[tr, COLS], D.loc[tr, "ok"])
        p = lr.predict_proba(features(m, r))[:, 1]; p[y0 < 0] = 0
        yb, kwb, pb = run_bertopic(ds.texts, X, ds.lang, seed); out_b = float((yb < 0).mean())
        row = dict(dataset=name, seed=seed, out_bertopic=out_b)
        def todds_at(keep, tag):
            y, ids = cut(y0, keep); kw = [[w.replace("_", " ") for w in k] for k in m._keywords(r.cograph, [np.flatnonzero(y == t) for t in range(y.max() + 1)])]
            v, _ = judge_run(ds.texts, X, y, kw, 500, seed, "liquid/d1.2-ultra", KEY, protocol="kw5")
            row.update({tag: float(np.mean(list(v.values()))), "out_" + tag: float((y < 0).mean()), "topics_" + tag: int(y.max() + 1), "est_" + tag: float(p[y >= 0].mean())})
            return float((y < 0).mean())
        o5 = todds_at(p >= 0.5, "cal50")
        todds_at(p >= np.quantile(p, out_b), "cal_at_b")           # same outlier share as BERTopic
        if pb is not None and o5 > out_b:                            # BERTopic thinned to the coverage of cal50
            inl = np.flatnonzero(yb >= 0); k = int(round((o5 - out_b) * len(yb))); drop = inl[np.argsort(pb[inl], kind="stable")[:k]]; y2 = yb.copy(); y2[drop] = -1
            v, _ = judge_run(ds.texts, X, y2, kwb, 500, seed, "liquid/d1.2-ultra", KEY, protocol="kw5"); row.update(b_at_cal50=float(np.mean(list(v.values()))), out_b_at_cal50=float((y2 < 0).mean()))
        out.write(json.dumps(row) + "\n"); out.flush()
print("done")
