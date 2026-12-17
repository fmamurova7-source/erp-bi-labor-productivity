import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 7.5, "axes.linewidth": 0.6, "savefig.dpi": 300})
R = json.load(open("results1.json")); P0, P2 = json.load(open("protocols_S0.json")), json.load(open("protocols_S2.json"))
C = dict(a="#2b4c7e", b="#c0504d", c="#7f7f7f", d="#4f8a5b")

# ---- Fig 1 architecture ----
fig, ax = plt.subplots(figsize=(2.95, 2.8)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 9.4)
boxes = [("ERP-type production records", "team, target, SMV, headcount, WIP, overtime, incentive"),
         ("Validation", "schema and range checks, flags, clipping"),
         ("Feature construction", "workload, calendar and team codes"),
         ("Prediction service", "random forest, one record at a time"),
         ("KPI and alert engine", "gap, plant productivity, alert if gap forecast > delta"),
         ("BI layer", "forecast table read by dashboard")]
h, gap, y0 = 1.08, 0.5, 9.3
for i, (t, s_) in enumerate(boxes):
    y = y0 - i * (h + gap) - h
    ax.add_patch(FancyBboxPatch((0.3, y), 9.4, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#eef2f8" if i not in (0, 5) else "#f6efe0", ec="#333333", lw=0.6))
    ax.text(5, y + h * 0.70, t, ha="center", va="center", fontsize=7.2, fontweight="bold"); ax.text(5, y + h * 0.27, s_, ha="center", va="center", fontsize=6.0)
    if i < 5: ax.add_patch(FancyArrowPatch((5, y), (5, y - gap), arrowstyle="-|>", mutation_scale=6, lw=0.7, color="#333333"))
fig.subplots_adjust(0, 0, 1, 1); fig.savefig("fig1.png"); plt.close(fig)

# ---- Fig 2 protocol comparison (MAE ratio random forest / plant target) ----
fig, ax = plt.subplots(figsize=(2.95, 2.1)); x = np.arange(2); w = 0.26
vals = {"Random, record level": [P0["record_random"]["mae_ratio"], P2["record_random"]["mae_ratio"]],
        "Random, whole days": [P0["day_random"]["mae_ratio"], P2["day_random"]["mae_ratio"]],
        "Chronological": [P0["chronological"]["mae_ratio"], P2["chronological"]["mae_ratio"]]}
for i, (k, v) in enumerate(vals.items()):
    b = ax.bar(x + (i - 1) * w, v, w, label=k, color=[C["c"], C["d"], C["a"]][i], edgecolor="k", lw=0.4)
    for r in b: ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012, f"{r.get_height():.2f}", ha="center", fontsize=6.3)
ax.axhline(1.0, color="k", ls="--", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(["Start of shift (S0)", "End of shift (S2)"])
ax.set_ylabel("MAE ratio, forest / target"); ax.set_ylim(0.5, 1.28); ax.legend(frameon=False, fontsize=6.2, loc="upper left", ncol=1); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.4); fig.savefig("fig2.png"); plt.close(fig)

# ---- Fig 3 precision-recall curves on the test period ----
pr = json.load(open("pr_curves.json")); A = R["alerts"]
fig, ax = plt.subplots(figsize=(2.95, 2.3))
for k, lab, col in (("Persistence", "Persistence rule", C["c"]), ("ML|S0", "Forest, start of shift (S0)", C["d"]), ("ML|S2", "Forest, end of shift (S2)", C["a"])):
    ax.plot(pr[k]["r"], pr[k]["p"], color=col, lw=1.1, label=lab)
ax.axhline(R["prev_te"], color="k", ls=":", lw=0.6)
ops = [("Persistence (F1 point)", C["c"], "s"), ("ML S0 (F1 point)", C["d"], "o"), ("ML S2 (F1 point)", C["a"], "o"), ("ML S2 (equal budget)", C["a"], "^")]
for n_, col, mk in ops: ax.plot(A[n_]["recall"], A[n_]["precision"], mk, color=col, ms=5.5, mec="k", mew=0.7, zorder=10)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=6.2, loc="upper right"); ax.spines[["top", "right"]].set_visible(False)
ax.text(0.02, R["prev_te"] + 0.02, "event rate 0.20", fontsize=6)
fig.tight_layout(pad=0.4); fig.savefig("fig3.png"); plt.close(fig)

# ---- Fig 4 dashboard (end-of-shift variant S2) ----
t = pd.read_csv("test_predictions.csv", parse_dates=["date"]); t["flag"] = (t.targeted_productivity - t["pred_RF_S2"]) > A["ML S2 (F1 point)"]["thr"]
dd = t.groupby("date").apply(lambda x: pd.Series(dict(actual=np.average(x.actual_productivity, weights=x.no_of_workers), target=np.average(x.targeted_productivity, weights=x.no_of_workers),
        pred=np.average(x["pred_RF_S2"], weights=x.no_of_workers), pred0=np.average(x["pred_RF_S0"], weights=x.no_of_workers), true=int(x.gap_true.sum()), flagged=int(x.flag.sum()))))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(2.95, 2.65), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
a1.plot(dd.index, dd.target, color=C["c"], ls="--", lw=1, label="Target"); a1.plot(dd.index, dd.actual, color=C["b"], lw=1.2, marker="o", ms=2.2, label="Actual")
a1.plot(dd.index, dd.pred, color=C["a"], lw=1.2, marker="s", ms=2.2, label="Forecast (S2)")
a1.set_ylabel("Plant productivity"); a1.legend(frameon=False, fontsize=6.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), handlelength=1.6, columnspacing=0.9); a1.spines[["top", "right"]].set_visible(False)
a2.bar(dd.index - pd.Timedelta(days=0.2), dd["true"], width=0.38, color=C["b"], label="Team-days below target by > 0.10", edgecolor="k", lw=0.3)
a2.bar(dd.index + pd.Timedelta(days=0.2), dd["flagged"], width=0.38, color=C["a"], label="Flagged by the model", edgecolor="k", lw=0.3)
a2.set_ylabel("Team-days"); a2.legend(frameon=False, fontsize=6.0, loc="upper right"); a2.spines[["top", "right"]].set_visible(False); a2.set_ylim(0, max(dd["true"].max(), dd["flagged"].max()) * 1.6)
a2.xaxis.set_major_locator(mdates.DayLocator(interval=4)); a2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m")); a2.tick_params(axis="x", labelsize=6.5)
fig.tight_layout(pad=0.4, h_pad=0.6); fig.savefig("fig4.png"); plt.close(fig)
print("daily MAE target", (dd.target - dd.actual).abs().mean(), "RF S2", (dd.pred - dd.actual).abs().mean(), "RF S0", (dd.pred0 - dd.actual).abs().mean(), "n days", len(dd))
# why is delta small? forecast gap (target - forecast) for events and non-events, test period
g = (t.targeted_productivity - t["pred_RF_S2"]); print("forecast gap: events mean %.3f median %.3f | non-events mean %.3f | sd %.3f | share >0.10: %.3f" % (g[t.gap_true].mean(), g[t.gap_true].median(), g[~t.gap_true].mean(), g.std(), (g > 0.10).mean()))
g0 = (t.targeted_productivity - t["pred_RF_S0"]); print("S0 forecast gap: events mean %.3f non-events %.3f share>0.10 %.3f" % (g0[t.gap_true].mean(), g0[~t.gap_true].mean(), (g0 > 0.10).mean()))
print("actual gap among events mean", (t.targeted_productivity - t.actual_productivity)[t.gap_true].mean())
print(json.dumps({k: R["boot"][k] for k in ("RF|S0", "RF|S2")}, indent=0)); print(R["budget_rate_train"], R["delta_f1"], R["delta_budget"], R["prev_tr"], R["n_pos_te"])
