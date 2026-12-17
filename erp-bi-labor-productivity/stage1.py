"""Stage 1: tuning (rolling origin), test-period accuracy, moving-block bootstrap, alerts."""
import json, time, warnings
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error as MAE, roc_auc_score, precision_recall_curve
from common import *
warnings.filterwarnings("ignore")
rng = np.random.default_rng(7)

d = load(); X = features(d); y = d["actual_productivity"].values
dates = np.sort(d["date"].unique()); n_tr = int(round(0.7 * len(dates)))
tr = d["date"].isin(dates[:n_tr]).values; te = ~tr
dtr = d["date"].values[tr]; FOLDS = rolling_folds(dtr)
R = dict(n=len(d), n_tr=int(tr.sum()), n_te=int(te.sum()), days_tr=n_tr, days_te=len(dates) - n_tr,
         last_train=str(dates[n_tr - 1])[:10], first_test=str(dates[n_tr])[:10], last_test=str(dates[-1])[:10],
         fold_windows=[w for _, _, w in FOLDS])
tgt = X["target"].values
gap_true = (tgt - y) > GAP

# ---- tuning: per feature set and model kind, rolling-origin CV on the training days (preprocessing refitted inside every fold)
best, cvres, models = {}, {}, {}
for sname, cols in SETS.items():
    Xs = X[cols]; Xtr, ytr = Xs[tr].reset_index(drop=True), y[tr]
    for kind, grid in GRIDS.items():
        sc = []
        for p in grid:
            e = [MAE(ytr[b], make(kind, p).fit(Xtr[a], ytr[a]).predict(Xtr[b])) for a, b, _ in FOLDS]
            sc.append((float(np.mean(e)), float(np.std(e)), p))
        m, s, p = min(sc, key=lambda t: t[0]); best[(sname, kind)] = p; cvres[f"{sname}|{kind}"] = dict(mean=m, sd=s, params=p)
        models[(sname, kind)] = make(kind, p).fit(Xtr, ytr)
        print(sname, kind, round(m, 4), p, flush=True)
R["cv"] = cvres
chosen = {s: min(("Ridge", "RF", "GBM"), key=lambda k: cvres[f"{s}|{k}"]["mean"]) for s in SETS}   # chosen by training CV, not by test
R["chosen"] = chosen; print("chosen by CV:", chosen)

# ---- baselines
dept_mean = pd.Series(y[tr]).groupby(X["dept_sewing"].values[tr]).mean()
last, pers = {}, np.zeros(len(d))
for dt, g in d.groupby("date", sort=True):
    for i in g.index: pers[i] = last.get((d.department[i], d.team[i]), np.nan)
    for i in g.index: last[(d.department[i], d.team[i])] = y[i]
pers = np.where(np.isnan(pers), X["dept_sewing"].map(dept_mean).values, pers)
pred = {"Plant target": tgt[te], "Department mean": X["dept_sewing"].map(dept_mean).values[te], "Persistence": pers[te]}
for (s, k), m in models.items(): pred[f"{k}|{s}"] = m.predict(X[SETS[s]][te])
yte = y[te]
def met(p): return dict(MAE=float(MAE(yte, p)), RMSE=float(np.sqrt(np.mean((yte - p) ** 2))), R2=float(1 - np.sum((yte - p) ** 2) / np.sum((yte - yte.mean()) ** 2)))
R["test"] = {k: met(v) for k, v in pred.items()}
for k, v in R["test"].items(): print(f"{k:22s} MAE {v['MAE']:.4f} RMSE {v['RMSE']:.4f} R2 {v['R2']:.3f}")

# ---- moving-block bootstrap over test days (block = 3 days)
te_days = d["date"].values[te]; ud = np.unique(te_days); idx_by = {u: np.where(te_days == u)[0] for u in ud}
L = 3; K = int(np.ceil(len(ud) / L))
def draw():
    starts = rng.integers(0, len(ud) - L + 1, K); days = np.concatenate([ud[s:s + L] for s in starts])[:len(ud)]
    return np.concatenate([idx_by[u] for u in days])
BOOT = [draw() for _ in range(2000)]
def ci(f):
    v = [f(ii) for ii in BOOT]; v = [a for a in v if a == a]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
rm = lambda ii, p: np.sqrt(np.mean((yte[ii] - p[ii]) ** 2)); ma = lambda ii, p: np.mean(np.abs(yte[ii] - p[ii]))
R["boot"] = {}
for k in pred:
    if k.startswith(("RF", "GBM", "Ridge")):
        R["boot"][k] = dict(rmse_diff=ci(lambda ii: rm(ii, pred[k]) - rm(ii, pred["Plant target"])), mae_diff=ci(lambda ii: ma(ii, pred[k]) - ma(ii, pred["Plant target"])),
                            rmse_rel=ci(lambda ii: 1 - rm(ii, pred[k]) / rm(ii, pred["Plant target"])))
        print(k, "dRMSE", np.round(R["boot"][k]["rmse_diff"], 4), "dMAE", np.round(R["boot"][k]["mae_diff"], 4), flush=True)

# ---- out-of-fold training forecasts for the chosen model of each feature set (for alert thresholds fixed on training data)
Xtr_ = {s: X[SETS[s]][tr].reset_index(drop=True) for s in SETS}; ytr = y[tr]
def oof(s):
    k = chosen[s]; o = np.full(tr.sum(), np.nan)
    for a, b, _ in FOLDS: o[b] = make(k, best[(s, k)]).fit(Xtr_[s][a], ytr[a]).predict(Xtr_[s][b])
    return o
OOF = {s: oof(s) for s in ("S0", "S2")}; msk = ~np.isnan(OOF["S0"])
gt_tr = gap_true[tr]; tt = tgt[tr]
def f1(truth, flag):
    tp = (truth & flag).sum(); fp = (~truth & flag).sum(); fn = (truth & ~flag).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); return p, r, (2 * p * r / (p + r) if p + r else 0.0)
grid = np.round(np.linspace(0, 0.3, 61), 3)
def best_delta(score, truth): return float(grid[int(np.argmax([f1(truth, score > c)[2] for c in grid]))])
score_tr = {"Persistence": (tt - pers[tr])[msk]}; score_te = {"Persistence": (tgt - pers)[te]}
for s in ("S0", "S2"):
    score_tr[f"ML|{s}"] = (tt - OOF[s])[msk]; score_te[f"ML|{s}"] = tgt[te] - pred[f"{chosen[s]}|{s}"]
truth_tr = gt_tr[msk]; truth_te = gap_true[te]
R["prev_tr"] = float(truth_tr.mean()); R["prev_te"] = float(truth_te.mean()); R["n_pos_te"] = int(truth_te.sum())
d_f1 = {k: best_delta(v, truth_tr) for k, v in score_tr.items()}
budget = float((score_tr["Persistence"] > d_f1["Persistence"]).mean())          # alert rate of the persistence rule on training days
d_bud = {k: float(np.quantile(v, 1 - budget)) for k, v in score_tr.items() if k.startswith("ML")}
R["delta_f1"] = d_f1; R["budget_rate_train"] = budget; R["delta_budget"] = d_bud
ops = {"Persistence (F1 point)": ("Persistence", d_f1["Persistence"])}
for s in ("S0", "S2"):
    ops[f"ML {s} (F1 point)"] = (f"ML|{s}", d_f1[f"ML|{s}"]); ops[f"ML {s} (equal budget)"] = (f"ML|{s}", d_bud[f"ML|{s}"])
R["alerts"] = {}
for name, (key, thr) in ops.items():
    flag = score_te[key] > thr; tp = int((truth_te & flag).sum()); fp = int((~truth_te & flag).sum()); fn = int((truth_te & ~flag).sum()); tn = int((~truth_te & ~flag).sum())
    p, r, f = f1(truth_te, flag)
    cis = {nm: ci(lambda ii, j=j, key=key, thr=thr: f1(truth_te[ii], (score_te[key] > thr)[ii])[j]) for j, nm in enumerate(("precision", "recall", "F1"))}
    R["alerts"][name] = dict(thr=float(thr), n_alerts=int(flag.sum()), TP=tp, FP=fp, FN=fn, TN=tn, precision=float(p), recall=float(r), F1=float(f), ci=cis,
                             AUC=float(roc_auc_score(truth_te, score_te[key])))
    print(name, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in R["alerts"][name].items() if a != "ci"}, {a: np.round(b, 2).tolist() for a, b in cis.items()}, flush=True)
R["auc_diff"] = {f"ML {s} - Persistence": ci(lambda ii, s=s: roc_auc_score(truth_te[ii], score_te[f"ML|{s}"][ii]) - roc_auc_score(truth_te[ii], score_te["Persistence"][ii])) if True else None for s in ("S0", "S2")}
print("AUC diff CI", R["auc_diff"])
# precision-recall curves on the test period
pr = {}
for k, v in score_te.items():
    p, r, _ = precision_recall_curve(truth_te, v); pr[k] = dict(p=p.tolist(), r=r.tolist())
json.dump(pr, open("pr_curves.json", "w"))

# ---- save predictions for figures / stage 2
te_df = d[te].copy()
for k, v in pred.items(): te_df["pred_" + k.replace("|", "_").replace(" ", "_")] = v
te_df["gap_true"] = truth_te; te_df.to_csv("test_predictions.csv", index=False)
json.dump(dict(best={f"{s}|{k}": p for (s, k), p in best.items()}), open("best_params.json", "w"), default=str)
json.dump(R, open("results1.json", "w"), indent=1, default=float)
