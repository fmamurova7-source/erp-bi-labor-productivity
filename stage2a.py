"""Stage 2a: controlled comparison of validation protocols (same random forest settings, same training and test sizes)."""
import json, sys, time, warnings
import numpy as np, pandas as pd
from common import *
warnings.filterwarnings("ignore")
fs = sys.argv[1]; REP = int(sys.argv[2])
d = load(); X = features(d)[SETS[fs]]; y = d["actual_productivity"].values; tgt = X["target"].values
best = json.load(open("best_params.json"))["best"]; p = eval(best[f"{fs}|RF"]) if isinstance(best[f"{fs}|RF"], str) else best[f"{fs}|RF"]
dates = np.sort(d.date.unique()); n_tr = int(round(0.7 * len(dates)))
def evaluate(a, b):
    m = make("RF", p).fit(X.iloc[a], y[a]); pr = m.predict(X.iloc[b])
    mae = lambda q: np.mean(np.abs(y[b] - q)); rmse = lambda q: np.sqrt(np.mean((y[b] - q) ** 2))
    return mae(tgt[b]), mae(pr), rmse(tgt[b]), rmse(pr)
res = {}
tr = d.date.isin(dates[:n_tr]).values; res["chronological"] = [evaluate(np.where(tr)[0], np.where(~tr)[0])]
rng = np.random.default_rng(42); N = len(d); k = int((~tr).sum()); t0 = time.time()
rec, grp = [], []
for r in range(REP):
    perm = rng.permutation(N); rec.append(evaluate(perm[k:], perm[:k]))                      # record-level random, same sizes (823/374)
    td = rng.choice(dates, len(dates) - n_tr, replace=False); m = d.date.isin(td).values      # day-level random: whole days held out (18 of 59)
    grp.append(evaluate(np.where(~m)[0], np.where(m)[0]))
res["record_random"] = rec; res["day_random"] = grp
summ = {}
for k_, v in res.items():
    a = np.array(v); summ[k_] = dict(n=len(a), mae_target=a[:, 0].mean(), mae_rf=a[:, 1].mean(), mae_rf_sd=a[:, 1].std(), rmse_target=a[:, 2].mean(), rmse_rf=a[:, 3].mean(),
                                       mae_ratio=float((a[:, 1] / a[:, 0]).mean()), rmse_ratio=float((a[:, 3] / a[:, 2]).mean()))
    print(fs, k_, {x: round(float(y_), 4) for x, y_ in summ[k_].items()})
json.dump(summ, open(f"protocols_{fs}.json", "w"), indent=1, default=float); print("sec", round(time.time() - t0))
