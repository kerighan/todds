"""Fit and validate (leave one corpus out) the calibrated membership model.

    python -m evaluation.membership_learn
"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D = pd.read_csv("results/membership_features.csv")
def run_auc(s): return np.mean([roc_auc_score(g.ok, s[g.index]) for _, g in D.groupby("run")])
def loco(cols, C=0.3):
    s = pd.Series(0.0, index=D.index)
    for c in D.corpus.unique():
        tr = D.corpus != c; m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500)).fit(D.loc[tr, cols], D.loc[tr, "ok"]); s[~tr] = m.predict_proba(D.loc[~tr, cols])[:, 1]
    return s
sets = {"A views": ["conf", "ppr", "nt"],
        "B +kw_bm25": ["conf", "ppr", "nt", "kw_bm25"],
        "C +r_ex,persist": ["conf", "ppr", "nt", "kw_bm25", "r_ex", "persist"],
        "D +topic": ["conf", "ppr", "nt", "kw_bm25", "r_ex", "persist", "t_kwcov", "t_ppr", "t_nt"],
        "E score+kw+topic": ["signif", "kw_bm25", "r_ex", "t_kwcov", "t_ppr", "t_nt"],
        "F no-kw": ["conf", "ppr", "nt", "r_ex", "persist", "t_ppr", "t_nt", "t_lown", "margin", "lown"]}
kept0 = D.signif_raw <= 0.007
def at_cov(s):  # precision when keeping, per run, the same share as the current filter
    return np.mean([g.ok[s[g.index] >= np.quantile(s[g.index], 1 - kept0[g.index].mean())].mean() for _, g in D.groupby("run")])
print("current filter: kept %.3f precision %.3f (per-run mean %.3f)" % (kept0.mean(), D.ok[kept0].mean(), np.mean([g.ok[kept0[g.index]].mean() for _, g in D.groupby("run")])))
for k, cols in sets.items():
    s = loco(cols); kp = s >= 0.5
    print(f"{k:18s} auc {run_auc(s):.3f}  same-coverage precision {at_cov(s):.3f} | p>=0.5: kept {kp.mean():.3f} precision {D.ok[kp].mean():.3f} | p>=0.6: kept {(s>=.6).mean():.3f} prec {D.ok[s>=.6].mean():.3f}")
s = loco(sets["D +topic"]); kp = s >= 0.5
t = pd.DataFrame({"base": D.groupby("corpus").ok.mean(), "cur_kept": kept0.groupby(D.corpus).mean(), "cur_prec": D.ok[kept0].groupby(D.corpus).mean(), "new_kept": kp.groupby(D.corpus).mean(), "new_prec": D.ok[kp].groupby(D.corpus).mean()})
print(t.round(3).to_string())
# calibration of D
b = pd.cut(s, [0, .2, .4, .6, .8, 1]); print(pd.DataFrame({"n": D.ok.groupby(b).size(), "pred": s.groupby(b).mean(), "obs": D.ok.groupby(b).mean()}).round(3).to_string())
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(D[sets["D +topic"]], D.ok); print(dict(zip(sets["D +topic"], m[-1].coef_[0].round(2))))
