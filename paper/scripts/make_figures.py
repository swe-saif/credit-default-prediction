import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open(sys.argv[1]))
out = sys.argv[2]
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
models = ["random_forest", "lightgbm", "xgboost"]
names = {"random_forest": "Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost"}
arms = [("row_split", "Row split (leaky)", "#b2182b"),
        ("applicant_split", "Applicant split", "#2166ac"),
        ("aggregated", "One row per applicant", "#7f7f7f")]

# Figure 2: ROC-AUC under the three protocols
fig, ax = plt.subplots(figsize=(3.5, 2.5))
w = 0.26
for i, (key, label, color) in enumerate(arms):
    vals = [r[key][m]["roc_auc"] for m in models]
    xs = [j + (i - 1) * w for j in range(len(models))]
    bars = ax.bar(xs, vals, w, label=label, color=color, hatch=["", "//", ".."][i], edgecolor="white", linewidth=0.5)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
ax.set_xticks(range(len(models)), [names[m] for m in models])
ax.set_ylabel("Test ROC-AUC")
ax.set_ylim(0.5, 1.08)
ax.axhline(0.5, color="black", linewidth=0.6)
ax.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=1)
fig.tight_layout()
fig.savefig(f"{out}/fig_auc_protocols.pdf")
fig.savefig(f"{out}/fig_auc_protocols.png")

# Figure 3: ranking reversal (slope chart)
fig, ax = plt.subplots(figsize=(3.5, 2.5))
left = {m: r["row_split"][m]["roc_auc"] for m in models}
right = {m: r["applicant_split"][m]["roc_auc"] for m in models}
styles = {"random_forest": ("#b2182b", "o", "-"), "lightgbm": ("#2166ac", "s", "--"), "xgboost": ("#4d4d4d", "^", ":")}
for m in models:
    c, mk, ls = styles[m]
    ax.plot([0, 1], [left[m], right[m]], color=c, marker=mk, linestyle=ls, linewidth=1.3, markersize=5)
    rank_l = sorted(models, key=lambda k: -left[k]).index(m) + 1
    rank_r = sorted(models, key=lambda k: -right[k]).index(m) + 1
    dy = {"lightgbm": 0.008, "xgboost": -0.008}.get(m, 0)
    ax.text(-0.06, left[m], f"{names[m]} (#{rank_l}) {left[m]:.3f}", ha="right", va="center", fontsize=7, color=c)
    ax.text(1.06, right[m] + dy, f"{right[m]:.3f} (#{rank_r}) {names[m]}", ha="left", va="center", fontsize=7, color=c)
ax.set_xlim(-1.7, 2.25)
ax.spines["left"].set_position(("data", -1.68))
ax.set_xticks([0, 1], ["Row split\n(leaky)", "Applicant split\n(leakage-free)"])
ax.set_ylabel("Test ROC-AUC")
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0)
fig.tight_layout()
fig.savefig(f"{out}/fig_rank_reversal.pdf")
fig.savefig(f"{out}/fig_rank_reversal.png")

# Figure 4: accuracy vs recall at the 0.5 threshold, both splits
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True)
for ax, metric, title in [(axes[0], "accuracy", "Accuracy at 0.5"), (axes[1], "recall", "Recall at 0.5")]:
    for i, (key, label, color) in enumerate(arms[:2]):
        vals = [r[key][m][metric] for m in models]
        xs = [j + (i - 0.5) * 0.36 for j in range(len(models))]
        ax.bar(xs, vals, 0.36, color=color, hatch=["", "//"][i], edgecolor="white", linewidth=0.5, label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{v:.1%}" if metric == "recall" else f"{v:.3f}", ha="center", va="bottom", fontsize=5.6, rotation=90)
    ax.set_xticks(range(len(models)), ["RF", "LGBM", "XGB"])
    ax.set_title(title, fontsize=8)
    ax.set_ylim(0, 1.25)
axes[0].set_ylabel("Value on test set")
axes[1].legend(fontsize=6, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(f"{out}/fig_accuracy_recall.pdf")
fig.savefig(f"{out}/fig_accuracy_recall.png")
print("figures written")
