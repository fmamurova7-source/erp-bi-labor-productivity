"""ERP-to-BI labor productivity pipeline: validation -> features -> GBM -> KPI/alerts.
Data: UCI 'Productivity Prediction of Garment Employees' (doi:10.24432/C51S6D)."""
import json, time, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, precision_recall_fscore_support
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)

# ---------- 1. ingestion + validation ----------
d = pd.read_csv("garments_worker_productivity.csv")
d["department"] = d["department"].str.strip().replace({"sweing": "sewing"})
d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y")
d["wip_missing"] = d["wip"].isna().astype(int)
d["wip"] = d["wip"].fillna(0.0)
d = d.sort_values(["date", "department", "team"]).reset_index(drop=True)

# ---------- 2. feature engineering ----------
def feats(df):
    X = pd.DataFrame(index=df.index)
    X["dept_sewing"] = (df["department"] == "sewing").astype(int)
    X["team"] = df["team"]
    X["target"] = df["targeted_productivity"]
    X["smv"] = df["smv"]
    X["wip"] = df["wip"]
    X["wip_missing"] = df["wip_missing"]
    X["over_time"] = df["over_time"]
    X["overtime_per_worker"] = df["over_time"] / df["no_of_workers"]
    X["incentive"] = df["incentive"]
    X["idle_time"] = df["idle_time"]
    X["idle_men"] = df["idle_men"]
    X["style_change"] = df["no_of_style_change"]
    X["workers"] = df["no_of_workers"]
    X["workload"] = df["smv"] / df["no_of_workers"]
    for k, nm in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"]):
        X["day_" + nm] = (df["day"] == nm).astype(int)
    X["q"] = df["quarter"].str.extract(r"(\d)").astype(float)[0].fillna(5)
    return X

X = feats(d); y = d["actual_productivity"].values
dates = np.sort(d["date"].unique())
n_tr = int(round(0.7 * len(dates)))
tr_dates, te_dates = dates[:n_tr], dates[n_tr:]
tr = d["date"].isin(tr_dates).values; te = ~tr
# range clipping of continuous features: bounds (1st/99th percentile) are fitted on training days only
CLIP = ["smv", "wip", "over_time", "overtime_per_worker", "incentive", "idle_time", "idle_men", "workers", "workload"]
BOUNDS = {c: (X.loc[tr, c].quantile(0.01), X.loc[tr, c].quantile(0.99)) for c in CLIP}
for c, (lo, hi) in BOUNDS.items(): X[c] = X[c].clip(lo, hi)
print("train days", len(tr_dates), "test days", len(te_dates), "train n", tr.sum(), "test n", te.sum())

def folds(date_arr, k=4, first=0.4):
    """Expanding-window rolling-origin folds over unique train dates."""
    u = np.sort(np.unique(date_arr)); n = len(u); s = int(first * n); step = (n - s) // k
    out = []
    for i in range(k):
        a = s + i * step; b = s + (i + 1) * step if i < k - 1 else n
        out.append((np.isin(date_arr, u[:a]), np.isin(date_arr, u[a:b])))
    return out

Xtr, ytr, dtr = X[tr], y[tr], d["date"].values[tr]
FOLDS = folds(dtr)

from sklearn.base import BaseEstimator, RegressorMixin
class Resid(RegressorMixin, BaseEstimator):
    """Learns y - target (productivity gap) and adds the target back."""
    def __init__(self, base, resid): self.base, self.resid = base, resid
    def fit(self, X_, y_):
        self.base.fit(X_, y_ - X_["target"].values if self.resid else y_); return self
    def predict(self, X_):
        p = self.base.predict(X_); return p + X_["target"].values if self.resid else p

def make(name, resid=False, **p):
    return Resid(_make(name, **p), resid)

def _make(name, **p):
    if name == "Ridge":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(**p))
    if name == "RF": return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, **p)
    if name == "GBM": return GradientBoostingRegressor(n_estimators=300, random_state=SEED, subsample=0.8, **p)

GRID = {
    "Ridge": [dict(resid=r, alpha=a) for r in (False, True) for a in (0.1, 1, 10, 100)],
    "RF": [dict(resid=r, min_samples_leaf=l, max_features=f) for r in (False, True) for l in (1, 3, 5, 10) for f in (0.5, 1.0)],
    "GBM": [dict(resid=r, learning_rate=lr, max_depth=md) for r in (False, True) for lr in (0.03, 0.06) for md in (2, 3, 4)],
}
def cv_mae(name, p):
    errs = []
    for a, b in FOLDS:
        m = make(name, **p).fit(Xtr[a], ytr[a]); errs.append(mean_absolute_error(ytr[b], m.predict(Xtr[b])))
    return float(np.mean(errs)), float(np.std(errs))
best = {}
for name, grid in GRID.items():
    sc = [(cv_mae(name, p)[0], i) for i, p in enumerate(grid)]
    i = min(sc)[1]; best[name] = grid[i]
    print(name, "best", grid[i], "cvMAE", round(min(sc)[0], 4))

# ---------- 3. baselines ----------
dept_mean = pd.Series(ytr).groupby(X["dept_sewing"].values[tr]).mean()
def pred_target(Xa): return Xa["target"].values
def pred_dept(Xa): return Xa["dept_sewing"].map(dept_mean).values
# persistence: last observed actual of same team+department strictly before current date
def persistence(idx_rows):
    allrows = d.copy(); allrows["y"] = y
    last = {}
    res = pd.Series(np.nan, index=d.index)
    for dt, g in allrows.groupby("date", sort=True):
        for i, r in g.iterrows():
            res[i] = last.get((r.department, r.team), np.nan)
        for i, r in g.iterrows():
            last[(r.department, r.team)] = r.y
    # fall back to dept mean (train) when no history
    fb = X["dept_sewing"].map(dept_mean)
    return res.fillna(fb).values
P_pers_all = persistence(None)

models = {}
for name in ("Ridge", "RF", "GBM"):
    models[name] = make(name, **best[name]).fit(Xtr, ytr)
Xte, yte = X[te], y[te]
preds = {"Target (naive)": pred_target(Xte), "Department mean": pred_dept(Xte),
         "Persistence (last value)": P_pers_all[te]}
for name in models: preds[{"Ridge": "Ridge regression", "RF": "Random forest", "GBM": "Gradient boosting"}[name]] = models[name].predict(Xte)

def metr(p): return dict(MAE=mean_absolute_error(yte, p), RMSE=mean_squared_error(yte, p) ** 0.5, R2=r2_score(yte, p))
res = {k: metr(v) for k, v in preds.items()}
# rolling-origin CV mean over train folds for ML models (fixed hyperparams)
cv = {}
for name, lab in (("Ridge", "Ridge regression"), ("RF", "Random forest"), ("GBM", "Gradient boosting")):
    cv[lab] = cv_mae(name, best[name])
for k, v in res.items():
    print(f"{k:28s} MAE {v['MAE']:.4f} RMSE {v['RMSE']:.4f} R2 {v['R2']:.3f}")
print("CV (train, rolling origin):", {k: (round(a, 4), round(b, 4)) for k, (a, b) in cv.items()})

# ---------- 3b. random 80/20 split (protocol of earlier studies) vs temporal split ----------
from sklearn.model_selection import KFold
rs = []; rt = []
for seed in range(10):
    idx = np.random.default_rng(seed).permutation(len(d)); k = int(0.8 * len(d)); a, b = idx[:k], idx[k:]
    m = make("RF", **best["RF"]).fit(X.iloc[a], y[a]); rs.append(mean_absolute_error(y[b], m.predict(X.iloc[b])))
    rt.append(mean_absolute_error(y[b], X["target"].values[b]))
random_split = dict(mae_rf=float(np.mean(rs)), sd=float(np.std(rs)), mae_target=float(np.mean(rt)))
print("random split RF MAE", random_split)

# ---------- 4. block bootstrap by day: MAE difference vs naive target ----------
te_days = d["date"].values[te]; ud = np.unique(te_days)
def boot(p_a, p_b, B=2000):
    diffs = []
    idx_by = {u: np.where(te_days == u)[0] for u in ud}
    for _ in range(B):
        s = rng.choice(ud, len(ud), replace=True); ii = np.concatenate([idx_by[u] for u in s])
        diffs.append(np.abs(yte[ii] - p_a[ii]).mean() - np.abs(yte[ii] - p_b[ii]).mean())
    return np.percentile(diffs, [2.5, 97.5]).tolist()
best_name = min(("Random forest", "Gradient boosting", "Ridge regression"), key=lambda k: res[k]["MAE"])
ci_vs_target = boot(preds[best_name], preds["Target (naive)"])
ci_vs_pers = boot(preds[best_name], preds["Persistence (last value)"])
print("best", best_name, "CI MAE diff vs target", ci_vs_target, "vs persistence", ci_vs_pers)

# ---------- 5. alerting: underperformance = actual < target - 0.10 ----------
GAP = 0.10
gap_true_all = (d["targeted_productivity"].values - y) > GAP
gt_te = gap_true_all[te]; prev_te = gt_te.mean(); prev_tr = gap_true_all[tr].mean()
# out-of-fold predictions on train for threshold selection (expanding window)
oof = np.full(tr.sum(), np.nan)
Xtr_arr = Xtr.reset_index(drop=True)
for a, b in FOLDS:
    m = make("GBM", **best["GBM"]).fit(Xtr_arr[a], ytr[a]); oof[b] = m.predict(Xtr_arr[b])
msk = ~np.isnan(oof)
tt = X["target"].values[tr]
def best_delta(score, truth):
    cands = np.linspace(0, 0.3, 61); f = [precision_recall_fscore_support(truth, score > c, average="binary", zero_division=0)[2] for c in cands]
    return float(cands[int(np.argmax(f))])
gt_tr = gap_true_all[tr]
dl_ml = best_delta((tt - oof)[msk], gt_tr[msk])
pers_tr = P_pers_all[tr]
dl_pers = best_delta((tt - pers_tr)[msk], gt_tr[msk])
def alert_eval(score, thr):
    p, r, f, _ = precision_recall_fscore_support(gt_te, score > thr, average="binary", zero_division=0)
    return dict(precision=p, recall=r, F1=f, AUC=roc_auc_score(gt_te, score), alerts=int((score > thr).sum()))
tg = X["target"].values[te]
alerts = {
    "Persistence rule": alert_eval(tg - P_pers_all[te], dl_pers),
    "Gradient boosting": alert_eval(tg - preds["Gradient boosting"], dl_ml),
    "Random forest": alert_eval(tg - preds["Random forest"], best_delta((tt - oof)[msk], gt_tr[msk])),
}
print("prevalence train/test", round(prev_tr, 3), round(prev_te, 3), "delta ml/pers", dl_ml, dl_pers)
for k, v in alerts.items(): print(k, {a: round(b, 3) for a, b in v.items()})

# ---------- 6. permutation importance (test) for chosen model ----------
bm = models["GBM"] if best_name == "Gradient boosting" else models["RF"]
pi = permutation_importance(bm, Xte, yte, n_repeats=30, random_state=SEED, scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values(ascending=False)
print(imp.head(8).round(4))

# ---------- 7. streaming replay latency ----------
cols = list(X.columns); model = bm
lat = []
rows = d[te].reset_index(drop=True)
def process(r):
    # validation
    assert 0 <= r["targeted_productivity"] <= 1 and r["no_of_workers"] > 0
    f = {"dept_sewing": 1.0 if r["department"] == "sewing" else 0.0, "team": r["team"], "target": r["targeted_productivity"],
         "smv": r["smv"], "wip": r["wip"], "wip_missing": r["wip_missing"], "over_time": r["over_time"],
         "overtime_per_worker": r["over_time"] / r["no_of_workers"], "incentive": r["incentive"], "idle_time": r["idle_time"],
         "idle_men": r["idle_men"], "style_change": r["no_of_style_change"], "workers": r["no_of_workers"],
         "workload": r["smv"] / r["no_of_workers"]}
    for nm in ["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"]: f["day_" + nm] = 1.0 if r["day"] == nm else 0.0
    f["q"] = float(r["quarter"][-1]) if r["quarter"][-1].isdigit() else 5.0
    v = np.array([[f[c] for c in cols]])
    p = model.predict(v)[0]
    return p, r["targeted_productivity"] - p
recs = [r for _, r in rows.iterrows()]
for r in recs[:20]: process(r)
for r in recs:
    t0 = time.perf_counter(); process(r); lat.append((time.perf_counter() - t0) * 1000)
lat = np.array(lat)
print("latency ms: median %.2f p95 %.2f max %.2f" % (np.median(lat), np.percentile(lat, 95), lat.max()))

# ---------- 8. dump ----------
out = dict(n=len(d), n_tr=int(tr.sum()), n_te=int(te.sum()), days_tr=len(tr_dates), days_te=len(te_dates),
           date_tr=[str(tr_dates[0])[:10], str(tr_dates[-1])[:10]], date_te=[str(te_dates[0])[:10], str(te_dates[-1])[:10]],
           best_params=best, random_split=random_split, res=res, cv=cv, best_name=best_name, ci_vs_target=ci_vs_target, ci_vs_pers=ci_vs_pers,
           prev_tr=prev_tr, prev_te=prev_te, delta_ml=dl_ml, delta_pers=dl_pers, alerts=alerts,
           imp=imp.head(10).to_dict(), lat=dict(median=float(np.median(lat)), p95=float(np.percentile(lat, 95)), max=float(lat.max()), n=len(lat)))
json.dump(out, open("results.json", "w"), indent=1, default=float)
te_df = d[te].copy(); te_df["pred_gbm"] = preds["Gradient boosting"]; te_df["pred_rf"] = preds["Random forest"]; te_df["pred_best"] = preds[best_name]
te_df["pred_pers"] = preds["Persistence (last value)"]; te_df["gap_true"] = gt_te
te_df.to_csv("test_predictions.csv", index=False)
