"""Per-document features and judge verdicts on unfiltered todds partitions: the training set of
the calibrated membership model (todds.membership.MEMBERSHIP_WEIGHTS).

    OPENROUTER_API_KEY=... python -m evaluation.membership_features <time budget in s>

Writes one .npz per run in the cache, then results/membership_features.csv once all 21 runs
are done. evaluation.membership_learn fits and validates the model from that table.
"""
import sys, os, time, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src"); sys.path.insert(0, ".")
import numpy as np, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.preprocessing import normalize
from evaluation.datasets import load_benchmark
from evaluation.harness import CachedDocEmbedding
from evaluation.benchmark import judge_run
from todds import TopicModel
from todds.membership import neighbour_agreement
C = os.environ.get("TODDS_BENCH_CACHE", ".bench_cache") + "/"   # embeddings X_{corpus}_{n}_{seed}.npy written by evaluation.benchmark
O = C + "features/"; os.makedirs(O, exist_ok=True)
budget = float(sys.argv[1]); t0 = time.time()
def wrank(v, y):   # within-topic rank in [0, 1]
    o = np.zeros(len(v))
    for t in np.unique(y[y >= 0]):
        i = np.flatnonzero(y == t); o[i] = (rankdata(v[i]) - 0.5) / len(i)
    return o
for seed in (0, 1, 2):
    for name in "20news,agnews,bbc,dbpedia,gnad10,mlsum-fr,mlsum-es".split(","):
        f = O + f"{name}_{seed}.npz"
        if os.path.exists(f): continue
        if time.time() - t0 > budget: print("budget"); sys.exit()
        ds = load_benchmark(name, 2000, seed); X = np.load(C + f"X_{name}_{len(ds.texts)}_{seed}.npy")
        m = TopicModel(embedding=CachedDocEmbedding(None, ds.texts, X), lang=ds.lang, seed=seed, verbose=False, membership=None); r = m.fit(ds.texts)
        y = r.doc_topics; kw = list(r.topics.loc[r.topics.topic >= 0, "keywords"]); n = len(y); K = y.max() + 1; yy = np.maximum(y, 0); ar = np.arange(n)
        ver, cost = judge_run(ds.texts, X, y, kw, 500, seed, "liquid/d1.2-ultra", os.environ["OPENROUTER_API_KEY"], protocol="kw5", with_scores=True)
        E = normalize(r.embeddings); M = sp.csr_matrix((np.ones((y >= 0).sum()), (y[y >= 0], np.flatnonzero(y >= 0))), shape=(K, n))
        S = E @ normalize(M @ E).T; own = S[ar, yy]; S2 = S.copy(); S2[ar, yy] = -1; other = S2.max(1)
        DW = r.cograph.doc_word; B = normalize(DW.astype(np.float64)); L = np.asarray((B @ normalize(M @ B).T).todense()); lown = L[ar, yy]; L2 = L.copy(); L2[ar, yy] = -1; lother = L2.max(1)
        A = sp.csr_matrix(m._doc_graph); NT = neighbour_agreement(A, y, K); nt = NT[ar, yy]; NT2 = NT.copy(); NT2[ar, yy] = 0
        ent = -(np.where(NT > 0, NT * np.log(NT + 1e-12), 0)).sum(1)
        deg = np.asarray(A.sum(1)).ravel(); wmax = A.max(axis=1).toarray().ravel()
        same = A.multiply(sp.csr_matrix((y[A.nonzero()[0]] == y[A.nonzero()[1]]).astype(float).reshape(1, -1)) if False else 1)  # placeholder
        Ac = A.tocoo(); sm = (y[Ac.row] == y[Ac.col]) & (y[Ac.row] >= 0); wown = np.bincount(Ac.row[sm], Ac.data[sm], n) / np.maximum(deg, 1e-12)
        vocab = {w: i for i, w in enumerate(r.cograph.vocab)}; Bin = sp.csr_matrix(DW != 0, dtype=np.float64)
        KW = sp.lil_matrix((K, DW.shape[1]))
        for t, k in enumerate(kw):
            for w in k:
                w = w.replace(" ", "_")
                if w in vocab: KW[t, vocab[w]] = 1
        KW = sp.csr_matrix(KW); hits = np.asarray((Bin @ KW.T).todense()); kwh = hits[ar, yy]; H2 = hits.copy(); H2[ar, yy] = -1; kwo = H2.max(1)
        bm = np.asarray((B @ KW.T).todense())[ar, yy]
        ex = np.zeros(n); loc = np.zeros(n); size = np.bincount(yy, minlength=K)[yy].astype(float)
        for t in range(K):
            i = np.flatnonzero(y == t); top = i[np.argsort(-own[i])[:6]]; G = E[i] @ E[top].T; ex[i] = np.sort(G, 1)[:, -6:-1].mean(1) if len(top) > 5 else G.mean(1)
            G = E[i] @ E[i].T; np.fill_diagonal(G, -1); k = min(10, len(i) - 1); loc[i] = np.sort(G, 1)[:, -k:].mean(1)
        ntok = np.asarray(r.cograph.counts.sum(1)).ravel() if hasattr(r.cograph, "counts") else np.diff(DW.indptr); ndist = np.diff(DW.indptr).astype(float)
        nchar = np.array([len(t) for t in ds.texts], float)
        F = dict(score=r.doc_scores, signif=-np.log10(np.maximum(r.doc_significance, 1e-12)), conf=own, ppr=r.doc_ppr_share, nt=nt, persist=r.doc_persistence,
                 margin=own - other, other=other, lown=lown, lmargin=lown - lother, nt_other=NT2.max(1), nt_ent=ent, deg=deg, wmax=wmax, wown=wown,
                 kw_hits=kwh, kw_margin=kwh - kwo, kw_bm25=bm, ex=ex, loc=loc, log_size=np.log(size), log_ntok=np.log1p(ntok), log_ndist=np.log1p(ndist), log_nchar=np.log1p(nchar))
        for k in ("conf", "ppr", "nt", "lown", "ex", "loc", "wown", "kw_bm25", "persist"): F["r_" + k] = wrank(F[k], y)
        tm = lambda v: (np.bincount(yy, v * (y >= 0), K) / np.maximum(np.bincount(yy, (y >= 0) * 1.0, K), 1))[yy]
        F.update(t_conf=tm(own), t_nt=tm(nt), t_ppr=tm(r.doc_ppr_share), t_fail=tm((r.doc_significance > 0.007) * 1.0), t_kwcov=tm((kwh > 0) * 1.0), t_persist=tm(r.doc_persistence), t_lown=tm(lown))
        d = np.array(sorted(ver)); names = list(F)
        np.savez(f, d=d, ok=np.array([ver[i][0] for i in d]), prob=np.array([ver[i][1] for i in d]), y=y[d], F=np.column_stack([F[k][d] for k in names]), names=names, signif_raw=r.doc_significance[d])
        print(name, seed, len(d), round(float(np.mean([ver[i][0] for i in d])), 3), flush=True)
print("done")
import glob, pandas as pd
rows = []
for f in sorted(glob.glob(O + "*.npz")):
    z = np.load(f, allow_pickle=True); name, seed = os.path.basename(f)[:-4].rsplit("_", 1)
    df = pd.DataFrame(z["F"], columns=list(z["names"])); df["ok"] = z["ok"]; df["prob"] = z["prob"]
    df["corpus"] = name; df["run"] = name + seed; df["signif_raw"] = z["signif_raw"]; rows.append(df)
pd.concat(rows, ignore_index=True).to_csv("results/membership_features.csv", index=False)
