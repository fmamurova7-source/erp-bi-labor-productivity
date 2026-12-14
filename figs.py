import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 7.5, "axes.linewidth": 0.6, "savefig.dpi": 300})
R = json.load(open("results.json"))
C = dict(a="#2b4c7e", b="#c0504d", c="#7f7f7f", d="#4f8a5b")

# ---- Fig 1: architecture (vertical, compact) ----
fig, ax = plt.subplots(figsize=(2.95, 2.8)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 9.4)
boxes = [("ERP production records", "team, target, SMV, headcount, overtime, incentive, WIP"),
         ("Validation", "schema and range checks, flags, clipping"),
         ("Feature construction", "overtime per worker, workload, calendar codes"),
         ("Prediction service", "random forest / gradient boosting, one record at a time"),
         ("KPI and alert engine", "gap, plant productivity, alert if gap forecast > delta"),
         ("BI dashboard", "daily view, flagged teams, drivers")]
h = 1.08; gap = 0.5; y0 = 9.3
for i, (t, s_) in enumerate(boxes):
    y = y0 - i * (h + gap) - h
    ax.add_patch(FancyBboxPatch((0.3, y), 9.4, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#eef2f8" if i not in (0, 5) else "#f6efe0", ec="#333333", lw=0.6))
    ax.text(5, y + h * 0.70, t, ha="center", va="center", fontsize=7.2, fontweight="bold")
    ax.text(5, y + h * 0.27, s_, ha="center", va="center", fontsize=6.0)
    if i < len(boxes) - 1:
        ax.add_patch(FancyArrowPatch((5, y), (5, y - gap), arrowstyle="-|>", mutation_scale=6, lw=0.7, color="#333333"))
fig.subplots_adjust(0, 0, 1, 1); fig.savefig("fig1.png"); plt.close(fig)

# ---- Fig 2: validation protocol effect ----
rs = R["random_split"]; res = R["res"]
fig, ax = plt.subplots(figsize=(2.95, 2.0))
x = np.arange(2); w = 0.34
v_t = [rs["mae_target"], res["Target (naive)"]["MAE"]]; v_r = [rs["mae_rf"], res["Random forest"]["MAE"]]
b1 = ax.bar(x - w/2, v_t, w, color=C["c"], label="Target (naive)", edgecolor="k", lw=0.4)
b2 = ax.bar(x + w/2, v_r, w, color=C["a"], label="Random forest", edgecolor="k", lw=0.4)
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.002, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(["Random 80/20 split\n(10 repeats)", "Chronological split\n(last 18 days)"]); ax.set_ylabel("MAE"); ax.set_ylim(0, 0.135)
ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.4); fig.savefig("fig2.png"); plt.close(fig)

# ---- Fig 3: permutation importance ----
imp = pd.Series(R["imp"]).head(6)[::-1]
lab = {"incentive": "Incentive", "target": "Target productivity", "workers": "Number of workers", "workload": "Workload (SMV per worker)", "team": "Team number", "wip": "Work in progress"}
fig, ax = plt.subplots(figsize=(2.95, 1.7))
ax.barh([lab[i] for i in imp.index], imp.values, color=C["a"], edgecolor="k", lw=0.4)
for i, v in enumerate(imp.values): ax.text(v + 0.0004, i, f"{v:.4f}", va="center", fontsize=6.3)
ax.set_xlabel("Increase in MAE after permutation"); ax.set_xlim(0, 0.028); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.4); fig.savefig("fig3.png"); plt.close(fig)

# ---- Fig 4: dashboard daily view ----
dd = pd.read_csv("daily.csv", parse_dates=["date"]); t = pd.read_csv("test_predictions.csv", parse_dates=["date"])
t["flag"] = (t.targeted_productivity - t.pred_gbm) > R["delta_ml"]
fl = t.groupby("date").agg(true=("gap_true", "sum"), flagged=("flag", "sum"), n=("flag", "size"))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(2.95, 2.65), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
a1.plot(dd.date, dd.target, color=C["c"], ls="--", lw=1, label="Target")
a1.plot(dd.date, dd.actual, color=C["b"], lw=1.2, marker="o", ms=2.2, label="Actual")
a1.plot(dd.date, dd.pred, color=C["a"], lw=1.2, marker="s", ms=2.2, label="Forecast (RF)")
a1.set_ylabel("Plant productivity"); a1.legend(frameon=False, fontsize=6.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), handlelength=1.6, columnspacing=0.9)
a1.spines[["top", "right"]].set_visible(False)
wd = 0.38
a2.bar(fl.index - pd.Timedelta(days=0.2), fl["true"], width=wd, color=C["b"], label="Team-days below target by > 0.10", edgecolor="k", lw=0.3)
a2.bar(fl.index + pd.Timedelta(days=0.2), fl["flagged"], width=wd, color=C["a"], label="Flagged by the model", edgecolor="k", lw=0.3)
a2.set_ylabel("Team-days"); a2.legend(frameon=False, fontsize=6.0, loc="upper right", ncol=1); a2.spines[["top", "right"]].set_visible(False)
a2.set_ylim(0, fl[["true", "flagged"]].values.max() * 1.55)
import matplotlib.dates as mdates
a2.xaxis.set_major_locator(mdates.DayLocator(interval=4)); a2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m")); a2.tick_params(axis="x", labelsize=6.5)
fig.tight_layout(pad=0.4, h_pad=0.6); fig.savefig("fig4.png"); plt.close(fig)
print(fl.sum())
