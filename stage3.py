"""Stage 3 (revision): conservative input set S0c, thresholds and alert rates of every operating point, paired block-bootstrap F1 differences,
sizes of the day-level random splits, selected hyperparameters."""
import json, warnings
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error as MAE
from common import *
warnings.filterwarnings("ignore")
R1 = json.load(open("results1.json")); best = json.load(open("best_params.json"))["best"]
d = load(); X = features(d); y = d["actual_productivity"].values; tgt = X["target"].values
dates = np.sort(d["date"].unique()); n_tr = int(round(0.7 * len(dates))); tr = d["date"].isin(dates[:n_tr]).values; te = ~tr
FOLDS = rolling_folds(d["date"].values[tr]); out = {}
def bp(key): v = best[key]; return v if isinstance(v, dict) else eval(v)
# ---- 1. conservative set S0c: tune by rolling-origin validation, then test
Xs = X[S0C]; Xtr, ytr = Xs[tr].reset_index(drop=True), y[tr]; cv = {}; fitted = {}
for kind, grid in GRIDS.items():
    sc = [(float(np.mean([MAE(ytr[b], make(kind, p).fit(Xtr[a], ytr[a]).predict(Xtr[b])) for a, b, _ in FOLDS])), p) for p in grid]
    m, p = min(sc, key=lambda t: t[0]); cv[kind] = dict(mean=m, params=p); fitted[kind] = make(kind, p).fit(Xtr, ytr)
ch = min(cv, key=lambda k: cv[k]["mean"]); pred = fitted[ch].predict(Xs[te]); yte = y[te]
out["S0c"] = dict(chosen=ch, cv=cv, MAE=float(MAE(yte, pred)), RMSE=float(np.sqrt(np.mean((yte - pred) ** 2))),
                  R2=float(1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2)), n_cols=len(S0C))
# same bootstrap draws as stage 1 (seed 7, blocks of three days, 2000 resamples)
rng = np.random.default_rng(7); te_days = d["date"].values[te]; ud = np.unique(te_days); idx_by = {u: np.where(te_days == u)[0] for u in ud}; L = 3; K = int(np.ceil(len(ud) / L))
def draw():
    st = rng.integers(0, len(ud) - L + 1, K); days = np.concatenate([ud[s:s + L] for s in st])[:len(ud)]; return np.concatenate([idx_by[u] for u in days])
BOOT = [draw() for _ in range(2000)]
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
rm = lambda ii, p: np.sqrt(np.mean((yte[ii] - p[ii]) ** 2)); ma = lambda ii, p: np.mean(np.abs(yte[ii] - p[ii]))
out["S0c"]["rmse_diff"] = ci([rm(ii, pred) - rm(ii, tgt[te]) for ii in BOOT]); out["S0c"]["mae_diff"] = ci([ma(ii, pred) - ma(ii, tgt[te]) for ii in BOOT])
out["S0c"]["rmse_rel"] = ci([1 - rm(ii, pred) / rm(ii, tgt[te]) for ii in BOOT])
print("S0c", out["S0c"]["chosen"], {k: round(v, 4) for k, v in out["S0c"].items() if isinstance(v, float)}, out["S0c"]["rmse_diff"])
# ---- 2. out-of-fold training scores, thresholds, training alert rates
def oof(s):
    k = R1["chosen"][s]; Xt = X[SETS[s]][tr].reset_index(drop=True); o = np.full(tr.sum(), np.nan)
    for a, b, _ in FOLDS: o[b] = make(k, bp(f"{s}|{k}")).fit(Xt[a], ytr[a]).predict(Xt[b])
    return o
OOF = {s: oof(s) for s in ("S0", "S2")}; msk = ~np.isnan(OOF["S0"]); tt = tgt[tr]
last, pers = {}, np.zeros(len(d))
for dt, g in d.groupby("date", sort=True):
    for i in g.index: pers[i] = last.get((d.department[i], d.team[i]), np.nan)
    for i in g.index: last[(d.department[i], d.team[i])] = y[i]
dept_mean = pd.Series(y[tr]).groupby(X["dept_sewing"].values[tr]).mean(); pers = np.where(np.isnan(pers), X["dept_sewing"].map(dept_mean).values, pers)
score_tr = {"Persistence": (tt - pers[tr])[msk], "ML|S0": (tt - OOF["S0"])[msk], "ML|S2": (tt - OOF["S2"])[msk]}
t = pd.read_csv("test_predictions.csv"); truth = t["gap_true"].values.astype(bool)
score_te = {"Persistence": tgt[te] - t["pred_Persistence"].values, "ML|S0": tgt[te] - t["pred_RF_S0"].values, "ML|S2": tgt[te] - t["pred_RF_S2"].values}
keymap = {"Persistence (F1 point)": "Persistence", "ML S0 (F1 point)": "ML|S0", "ML S0 (equal budget)": "ML|S0", "ML S2 (F1 point)": "ML|S2", "ML S2 (equal budget)": "ML|S2"}
def f1(tr_, fl):
    tp = (tr_ & fl).sum(); fp = (~tr_ & fl).sum(); fn = (tr_ & ~fl).sum(); p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); return 2 * p * r / (p + r) if p + r else 0.0
out["ops"] = {}
pers_flag = score_te["Persistence"] > R1["alerts"]["Persistence (F1 point)"]["thr"]
for name, k in keymap.items():
    thr = R1["alerts"][name]["thr"]; fl = score_te[k] > thr
    dF = ci([f1(truth[ii], fl[ii]) - f1(truth[ii], pers_flag[ii]) for ii in BOOT]) if name != "Persistence (F1 point)" else None
    out["ops"][name] = dict(thr=thr, train_rate=float((score_tr[k] > thr).mean()), test_alerts=int(fl.sum()), test_rate=float(fl.mean()), dF1_ci=dF,
                            dF1=float(f1(truth, fl) - f1(truth, pers_flag)), ci=R1["alerts"][name]["ci"])
    print(name, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in out["ops"][name].items() if a != "ci"})
# ---- 3. sizes of the random splits (replicates the draws of stage2a: numpy generator seed 42, record-level then day-level in every repetition)
rngs = np.random.default_rng(42); N = len(d); k_te = int((~tr).sum()); sizes = []
for r in range(40):
    rngs.permutation(N); td = rngs.choice(dates, len(dates) - n_tr, replace=False); m = d.date.isin(td).values; sizes.append((int((~m).sum()), int(m.sum())))
a = np.array(sizes); out["day_level_sizes"] = dict(train_mean=float(a[:, 0].mean()), test_mean=float(a[:, 1].mean()), test_min=int(a[:, 1].min()), test_max=int(a[:, 1].max()), train_min=int(a[:, 0].min()), train_max=int(a[:, 0].max()))
print(out["day_level_sizes"]); out["dup_keys"] = int(d.duplicated(["date", "department", "team"]).sum()); out["n_keys_possible"] = int(d.groupby("department").team.nunique().sum() * len(dates))
print("duplicates of (date, department, team):", out["dup_keys"], "| teams per department:", d.groupby("department").team.nunique().to_dict())
print("selected:", {k: v for k, v in best.items() if k.split("|")[1] in ("RF",)}); print("S0c selected:", {k: v["params"] for k, v in cv.items()}, ch)
out["selected"] = {k: (v if isinstance(v, dict) else eval(v)) for k, v in best.items()}; out["chosen"] = R1["chosen"]
json.dump(out, open("results3.json", "w"), indent=1, default=float)
