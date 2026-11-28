"""Coverage / precision frontier: todds at several probability thresholds (leave-one-corpus-out
coefficients) and BERTopic thinned by its HDBSCAN probabilities, batched decision judge.

    OPENROUTER_API_KEY=... python -m evaluation.pareto_eval <time budget in s>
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
budget = float(sys.argv[1]); t0 = time.time(); path = "results/pareto.jsonl"
done = {(r["dataset"], r["seed"], r["tag"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set(); out = open(path, "a")
TAGS = ["t20", "t33", "t65", "t80", "b_def", "b45", "b60"]
def J(y, kw, name, seed, tag, ds, X, **extra):
    v, _ = judge_run(ds.texts, X, y, kw, 300, seed, "liquid/d1.2-ultra", KEY, protocol="kw5", batch=8)
    out.write(json.dumps(dict(dataset=name, seed=seed, tag=tag, precision=float(np.mean(list(v.values()))), n=len(v), outliers=float((y < 0).mean()), topics=int(y.max() + 1), **extra)) + "\n"); out.flush()
for seed in (0, 1):
    for name in "20news,agnews,bbc,dbpedia,gnad10,mlsum-fr,mlsum-es".split(","):
        todo = [t for t in TAGS if (name, seed, t) not in done]
        if not todo: continue
        if time.time() - t0 > budget: print("budget"); sys.exit()
        ds = load_benchmark(name, 2000, seed); X = np.load(C + f"X_{name}_{len(ds.texts)}_{seed}.npy")
        if any(t.startswith("t") for t in todo):
            m = TopicModel(embedding=CachedDocEmbedding(None, ds.texts, X), lang=ds.lang, seed=seed, verbose=False, membership=None); r = m.fit(ds.texts); y0 = r.doc_topics
            tr = D.corpus != name; lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(D.loc[tr, COLS], D.loc[tr, "ok"])
            p = lr.predict_proba(features(m, r))[:, 1]; p[y0 < 0] = 0
            for t in [t for t in todo if t.startswith("t")]:
                if time.time() - t0 > budget + 25: break
                y, ids = cut(y0, p >= int(t[1:]) / 100); kw = [[w.replace("_", " ") for w in k] for k in m._keywords(r.cograph, [np.flatnonzero(y == i) for i in range(y.max() + 1)])]
                J(y, kw, name, seed, t, ds, X)
        if any(t.startswith("b") for t in todo) and time.time() - t0 < budget + 10:
            yb, kwb, pb = run_bertopic(ds.texts, X, ds.lang, seed); out_b = float((yb < 0).mean()); inl = np.flatnonzero(yb >= 0); order = inl[np.argsort(pb[inl], kind="stable")]
            for t in [t for t in todo if t.startswith("b")]:
                if time.time() - t0 > budget + 30: break
                y2, kw2 = yb, kwb
                if t != "b_def":
                    k = int(round((int(t[1:]) / 100 - out_b) * len(yb)))
                    if k <= 0: out.write(json.dumps(dict(dataset=name, seed=seed, tag=t, precision=None, n=0, outliers=out_b, topics=0)) + "\n"); out.flush(); continue
                    y2 = yb.copy(); y2[order[:k]] = -1; y2, ids = cut(y2, y2 >= 0); kw2 = [kwb[i] for i in ids]
                J(y2, kw2, name, seed, t, ds, X)
print("done")
