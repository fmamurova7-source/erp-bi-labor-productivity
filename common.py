"""Shared code: data loading, feature sets, forecaster with fold-wise preprocessing, rolling-origin folds."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SEED = 42
GAP = 0.10          # underperformance: target - actual > 0.10
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"]   # Friday = baseline

def load(path="garments_worker_productivity.csv"):
    d = pd.read_csv(path)
    d["department"] = d["department"].str.strip().replace({"sweing": "sewing"})
    d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y")
    d["wip_missing"] = d["wip"].isna().astype(int)
    d["wip"] = d["wip"].fillna(0.0)
    assert d["targeted_productivity"].between(0, 1).all() and (d["no_of_workers"] > 0).all()   # validation rules
    return d.sort_values(["date", "department", "team"]).reset_index(drop=True)

def features(df):
    X = pd.DataFrame(index=df.index)
    X["dept_sewing"] = (df["department"] == "sewing").astype(int)
    X["target"] = df["targeted_productivity"]
    X["smv"] = df["smv"]; X["workers"] = df["no_of_workers"]; X["workload"] = df["smv"] / df["no_of_workers"]
    X["wip"] = df["wip"]; X["wip_missing"] = df["wip_missing"]; X["style_change"] = df["no_of_style_change"]
    X["part_of_month"] = df["quarter"].str.extract(r"(\d)").astype(float)[0].fillna(5)
    for nm in DAYS: X["day_" + nm] = (df["day"] == nm).astype(int)
    for t in range(1, 13): X[f"team_{t}"] = (df["team"] == t).astype(int)
    X["over_time"] = df["over_time"]; X["overtime_per_worker"] = df["over_time"] / df["no_of_workers"]; X["incentive"] = df["incentive"]
    X["idle_time"] = df["idle_time"]; X["idle_men"] = df["idle_men"]
    return X

S0 = ["dept_sewing", "target", "smv", "workers", "workload", "wip", "wip_missing", "style_change", "part_of_month"] + ["day_" + n for n in DAYS] + [f"team_{t}" for t in range(1, 13)]
S1 = S0 + ["over_time", "overtime_per_worker", "incentive"]
S2 = S1 + ["idle_time", "idle_men"]
S0C = [c for c in S0 if c not in ("wip", "wip_missing", "style_change")]   # conservative start of shift: only inputs certain before the shift
SETS = {"S0": S0, "S1": S1, "S2": S2}
SETS_EXTRA = {"S0c": S0C}
CLIP_COLS = ["smv", "workers", "workload", "wip", "over_time", "overtime_per_worker", "incentive", "idle_time", "idle_men"]

class Forecaster:
    """Clip (bounds fitted on the training rows passed to fit) -> [scale] -> model; optional residual target (y - target)."""
    def __init__(self, kind, resid=False, **p): self.kind, self.resid, self.p = kind, resid, p
    def _base(self):
        if self.kind == "Ridge": return Ridge(**self.p)
        if self.kind == "RF": return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, **self.p)
        return GradientBoostingRegressor(n_estimators=300, random_state=SEED, subsample=0.8, **self.p)
    def _clip(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds.items(): X[c] = X[c].clip(lo, hi)
        return X
    def fit(self, X, y):
        self.bounds = {c: (X[c].quantile(0.01), X[c].quantile(0.99)) for c in CLIP_COLS if c in X.columns}
        Xc = self._clip(X); self.cols = list(X.columns)
        self.sc = StandardScaler().fit(Xc) if self.kind == "Ridge" else None
        Z = self.sc.transform(Xc) if self.sc else Xc.values
        self.m = self._base().fit(Z, y - X["target"].values if self.resid else y); return self
    def predict(self, X):
        Xc = self._clip(X[self.cols]); Z = self.sc.transform(Xc) if self.sc else Xc.values
        p = self.m.predict(Z); return p + X["target"].values if self.resid else p

GRIDS = {
    "Ridge": [dict(resid=r, alpha=a) for r in (False, True) for a in (0.1, 1, 10, 100)],
    "RF": [dict(resid=r, min_samples_leaf=l, max_features=f) for r in (False, True) for l in (3, 5, 10) for f in (0.5, 1.0)],
    "GBM": [dict(resid=r, learning_rate=lr, max_depth=md) for r in (False, True) for lr in (0.03, 0.06) for md in (2, 3)],
}
def make(kind, params): return Forecaster(kind, **params)

def rolling_folds(day_values, k=4, first=0.4):
    """Expanding-window folds over the unique training days: returns list of (train_mask, valid_mask)."""
    u = np.sort(np.unique(day_values)); n = len(u); s = int(first * n); step = (n - s) // k; out = []
    for i in range(k):
        a = s + i * step; b = s + (i + 1) * step if i < k - 1 else n
        out.append((np.isin(day_values, u[:a]), np.isin(day_values, u[a:b]), (str(u[0])[:10], str(u[a-1])[:10], str(u[a])[:10], str(u[b-1])[:10])))
    return out
