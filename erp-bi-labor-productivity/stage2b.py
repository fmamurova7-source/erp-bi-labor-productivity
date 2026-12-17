"""Stage 2b: permutation importance, single-row latency, environment, daily plant-level KPI."""
import json, time, platform, warnings, sys
import numpy as np, pandas as pd, sklearn, scipy
from sklearn.metrics import mean_absolute_error as MAE
from common import *
warnings.filterwarnings("ignore")
d = load(); Xall = features(d); y = d["actual_productivity"].values
dates = np.sort(d.date.unique()); n_tr = int(round(0.7 * len(dates))); tr = d.date.isin(dates[:n_tr]).values; te = ~tr
best = json.load(open("best_params.json"))["best"]
bp = lambda s: (best[f"{s}|RF"] if isinstance(best[f"{s}|RF"], dict) else eval(best[f"{s}|RF"]))
out = {}
# permutation importance (30 repeats) of the final random forests on the test period
rng = np.random.default_rng(42)
for s in ("S0", "S2"):
    X = Xall[SETS[s]]; m = make("RF", bp(s)).fit(X[tr], y[tr]); Xte, yte = X[te], y[te]; base = MAE(yte, m.predict(Xte))
    # team one-hot columns are permuted together as one input
    groups = {"team": [c for c in X.columns if c.startswith("team_")], "weekday": [c for c in X.columns if c.startswith("day_")]}
    single = [c for c in X.columns if c not in groups["team"] + groups["weekday"]]
    inc = {}
    for name, cols in list(groups.items()) + [(c, [c]) for c in single]:
        dl = []
        for _ in range(30):
            Z = Xte.copy(); perm = rng.permutation(len(Z)); Z[cols] = Xte[cols].values[perm]
            dl.append(MAE(yte, m.predict(Z)) - base)
        inc[name] = float(np.mean(dl))
    out[f"imp_{s}"] = dict(sorted(inc.items(), key=lambda t: -t[1])[:8]); print(s, {k: round(v, 4) for k, v in out[f"imp_{s}"].items()}, flush=True)
# single-row latency of the complete path: validation -> features -> clipping -> prediction -> gap (model S0 and S2)
rows = d[te].reset_index(drop=True)
for s in ("S0", "S2"):
    m = make("RF", bp(s)).fit(Xall[SETS[s]][tr], y[tr]); lat = []
    def process(r):
        df = pd.DataFrame([r]); assert 0 <= df["targeted_productivity"].iloc[0] <= 1 and df["no_of_workers"].iloc[0] > 0
        x = features(df)[SETS[s]]; p = m.predict(x)[0]; return p, float(df["targeted_productivity"].iloc[0] - p)
    recs = [rows.iloc[i] for i in range(len(rows))]
    for r in recs[:20]: process(r)
    for r in recs:
        t0 = time.perf_counter(); process(r); lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat); out[f"lat_{s}"] = dict(median=float(np.median(lat)), p95=float(np.percentile(lat, 95)), max=float(lat.max()), n=len(lat)); print("lat", s, out[f"lat_{s}"], flush=True)
cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
mem = int([l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")][0]) // 1024
out["env"] = dict(cpu=cpu, cores=1, mem_mb=mem, python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
print(out["env"]); json.dump(out, open("results2b.json", "w"), indent=1, default=float)
