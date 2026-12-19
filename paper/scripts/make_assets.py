"""Build every number, table and figure of the paper from the project's result files.

Run from the paper folder:  python scripts/make_assets.py ../reports
Reads:  <reports>/study/{protocols,capacity,corrected,compact}.json and <reports>/{metrics,leakage_check,deploy_model}.json
Writes: numbers.tex (LaTeX macros used in the text), tables/*.tex, figures/*.pdf|png
Nothing in the manuscript is typed in by hand: change the results, re-run this script, rebuild the PDF.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORTS = Path(sys.argv[1] if len(sys.argv) > 1 else "../reports")
HERE = Path(__file__).resolve().parent.parent
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "figures").mkdir(exist_ok=True)

P = json.loads((REPORTS / "study" / "protocols.json").read_text())
CAP = json.loads((REPORTS / "study" / "capacity.json").read_text())
C = json.loads((REPORTS / "study" / "corrected.json").read_text())
CMP = json.loads((REPORTS / "study" / "compact.json").read_text())
METRICS = json.loads((REPORTS / "metrics.json").read_text())
DEPLOY = json.loads((REPORTS / "deploy_model.json").read_text())

MODELS = ["random_forest", "xgboost", "lightgbm", "catboost", "logistic_regression"]
NAME = {"random_forest": "Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost",
        "logistic_regression": "Logistic regression", "catboost": "CatBoost"}
SHORT = {"random_forest": "RF", "lightgbm": "LGBM", "xgboost": "XGB", "logistic_regression": "LR", "catboost": "Cat"}
A, B = "A_row_split", "B_applicant_split"
BINS = ["1", "2-5", "6-15", "16+"]
SEED0 = P["seeds"][0]

macros = {}


def m(name, value):
    assert name.isalpha(), name
    macros[name] = value


def f3(x):
    return f"{x:.3f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def sci(p):
    """p-value for LaTeX text: 0.35, or $6.6\\times10^{-7}$."""
    if p >= 0.01:
        return f"{p:.2f}"
    mant, exp = f"{p:.1e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def run(split, model, seed=SEED0, src=P):
    return next(r for r in src["runs"] if r["split"] == split and r["model"] == model and r["seed"] == seed)


# ------------------------------------------------------------------ numbers used in the text
S = P["summary"]
m("nRows", f"{P['rows']:,}".replace(",", "{,}"))
m("nApplicants", f"{P['applicants']:,}".replace(",", "{,}"))
m("nSeeds", str(len(P["seeds"])))
m("seedList", ", ".join(str(s) for s in P["seeds"]))
m("defaultRateRows", pct(P["default_rate"], 2))
m("expOverlap", pct(P["expected_overlap_row_split"]))
obs = [r["overlap"]["test_rows_seen_in_train"] for r in P["runs"] if r["split"] == A]
m("obsOverlapMin", pct(min(obs)))
m("obsOverlapMax", pct(max(obs)))
for mod in MODELS:
    k = SHORT[mod]
    m(f"Aauc{k}", f3(S[mod]["A_roc_auc"]["mean"]))
    m(f"Bauc{k}", f3(S[mod]["B_roc_auc"]["mean"]))
    m(f"Infl{k}", f3(S[mod]["inflation_roc_auc"]["mean"]))
    m(f"InflSd{k}", f3(S[mod]["inflation_roc_auc"]["sd"]))
    m(f"ArecHalf{k}", pct(S[mod]["A_recall_0.5"]["mean"]))
    m(f"BrecHalf{k}", pct(S[mod]["B_recall_0.5"]["mean"]))
taus = S["kendall_tau_A_vs_B"]["values"]
m("tauValue", f"{taus[0]:.2f}".replace("-", "$-$"))
m("tauAllSame", "all" if len(set(round(t, 6) for t in taus)) == 1 else "not all")
rfA, rfB = run(A, "random_forest"), run(B, "random_forest")
m("RFseen", f"{rfA['auc_seen_applicants']:.4f}")
m("RFunseen", f3(rfA["auc_unseen_applicants"]))
m("RFbinOneA", f3(rfA["auc_by_records"]["1"]["auc"]))
m("RFbinSixA", f3(rfA["auc_by_records"]["6-15"]["auc"]))
m("RFbinMinB", f3(min(rfB["auc_by_records"][b]["auc"] for b in BINS)))
m("RFbinMaxB", f3(max(rfB["auc_by_records"][b]["auc"] for b in BINS)))
xgA = run(A, "xgboost")
m("XGBbinOneA", f3(xgA["auc_by_records"]["1"]["auc"]))
m("XGBbinSixteenA", f3(xgA["auc_by_records"]["16+"]["auc"]))
m("RFbootLow", f3(rfA["bootstrap"]["low"]))
m("RFbootHigh", f3(rfA["bootstrap"]["high"]))

cap = {(r["model"], str(r["value"])): r for r in CAP["runs"]}
m("capRFlow", f"{cap[('random_forest', '4')]['gap']:+.3f}".replace("+", "$+$"))
m("capRFhigh", f"{cap[('random_forest', 'None')]['gap']:+.3f}".replace("+", "$+$"))
m("capLGBMlow", f"{cap[('lightgbm', '7')]['gap']:+.3f}".replace("+", "$+$"))
m("capLGBMhigh", f"{cap[('lightgbm', '2047')]['gap']:+.3f}".replace("+", "$+$"))
m("capXGBlow", f"{cap[('xgboost', '2')]['gap']:+.3f}".replace("+", "$+$"))
m("capXGBhigh", f"{cap[('xgboost', '10')]['gap']:+.3f}".replace("+", "$+$"))
m("capRFbestB", f3(max(cap[("random_forest", v)]["B_applicant_split"] for v in ("4", "8", "16", "None"))))
m("capRFdefaultB", f3(cap[("random_forest", "None")]["B_applicant_split"]))

CS = C["summary"]
for mod in MODELS:
    k = SHORT[mod]
    m(f"Cauc{k}", f3(CS[mod]["roc_auc"]["mean"]))
    m(f"CaucSd{k}", f3(CS[mod]["roc_auc"]["sd"]))
    m(f"Cpr{k}", f3(CS[mod]["pr_auc"]["mean"]))
    m(f"Ccv{k}", f3(CS[mod]["cv_roc_auc"]["mean"]))
    m(f"Crec{k}", pct(CS[mod]["recall_tuned"]["mean"]))


import math
m("cvMaxDiff", f"{math.ceil(1000 * max(abs(CS[k]['roc_auc']['mean'] - CS[k]['cv_roc_auc']['mean']) for k in MODELS)) / 1000:.3f}")
_half = [np.mean([r["at_0.5"]["recall"] for r in C["runs"] if r["model"] == k]) for k in MODELS]
m("CrecHalfMin", pct(min(_half)))
m("CrecHalfMax", pct(max(_half)))
_tuned = [CS[k]["recall_tuned"]["mean"] for k in MODELS]
m("CrecMin", f"{100 * min(_tuned):.0f}")
m("CrecMax", f"{100 * max(_tuned):.0f}")
m("CaucMin", f3(min(CS[k]["roc_auc"]["mean"] for k in MODELS)))
m("CaucMax", f3(max(CS[k]["roc_auc"]["mean"] for k in MODELS)))


def delong(a, b):
    return [t for t in C["delong"] if {t["model_a"], t["model_b"]} == {a, b}]


lx = delong("lightgbm", "xgboost")
m("dlLXmaxP", sci(max(t['p_holm'] for t in lx)))
lc = delong("lightgbm", "catboost")
m("dlLCnSig", str(sum(t["p_holm"] < 0.05 for t in lc)))
m("dlLCdiff", f3(np.mean([t["diff"] if t["model_a"] == "lightgbm" else -t["diff"] for t in lc])))
lr = delong("lightgbm", "logistic_regression")
m("dlLRnSig", str(sum(t["p_holm"] < 0.05 for t in lr)))
cal = C["calibration"]
m("brierLGBM", f"{cal['lightgbm']['brier']:.4f}")
m("eceLGBM", f"{cal['lightgbm']['ece']:.4f}")
imb = {e["method"]: e for e in C["imbalance"]}
m("brierCW", f"{imb['class_weight_balanced']['brier']:.4f}")
m("brierTT", f"{imb['threshold_tuning']['brier']:.4f}")
m("aucSMOTE", f"{imb['smote_train_only']['roc_auc']:.4f}")
m("aucTT", f"{imb['threshold_tuning']['roc_auc']:.4f}")

att = P["attribution_comparison"]
rhos = [att[k]["spearman"] for k in att]
m("rhoMin", f"{min(rhos):.3f}")
m("rhoMax", f"{max(rhos):.3f}")
fair = {mod: (run(A, mod)["fairness"]["flag_top_default_rate"]["gender_gap_F_minus_M"]["tpr_gap"],
              run(B, mod)["fairness"]["flag_top_default_rate"]["gender_gap_F_minus_M"]["tpr_gap"]) for mod in MODELS}
m("fairRFA", f"{fair['random_forest'][0]:+.3f}".replace("+", "$+$").replace("-", "$-$"))
m("fairRFB", f"{fair['random_forest'][1]:+.3f}".replace("+", "$+$").replace("-", "$-$"))
m("fairMaxShift", f"{max(abs(a - b) for a, b in fair.values()):.3f}")

v = CMP["variants"]
dep, wg, gt = v["without_gender (deployed)"], v["with_gender"], v["without_gender_group_thresholds"]
m("proxyAUC", f3(CMP["gender_proxy_auc"]))
m("cmpAUC", f3(dep["roc_auc"]))
m("cmpTPRgapDep", f"{dep['gender_gap_F_minus_M']['tpr_gap']:.3f}".replace("-", "$-$"))
m("cmpTPRgapWith", f"{wg['gender_gap_F_minus_M']['tpr_gap']:.3f}".replace("-", "$-$"))
m("cmpTPRgapGT", f"{gt['gender_gap_F_minus_M']['tpr_gap']:.3f}".replace("-", "$-$"))
m("cmpFPRwomenDep", pct(dep["gender"]["F"]["fpr"]))
m("cmpFPRwomenWith", pct(wg["gender"]["F"]["fpr"]))
m("cmpRecallDep", pct(dep["overall"]["recall"]))
m("cmpRecallGT", pct(gt["overall"]["recall"]))
m("deployAUC", f3(DEPLOY["test"]["roc_auc"]))
m("deployRecall", pct(DEPLOY["test"]["recall"]))
m("fullAUC", f3(METRICS["models"]["lightgbm"]["test"]["roc_auc"]))
m("deployShare", pct(DEPLOY["test"]["roc_auc"] / METRICS["models"]["lightgbm"]["test"]["roc_auc"]))

(HERE / "numbers.tex").write_text(
    "% GENERATED by scripts/make_assets.py from the result files. Do not edit.\n"
    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))


# ------------------------------------------------------------------ tables
def write(name, body):
    (HERE / "tables" / f"{name}.tex").write_text("% GENERATED by scripts/make_assets.py. Do not edit.\n" + body)


def ms(s):
    return f"{s['mean']:.3f} $\\pm$ {s['sd']:.3f}"


rank_a = sorted(MODELS, key=lambda k: -S[k]["A_roc_auc"]["mean"])
rank_b = sorted(MODELS, key=lambda k: -S[k]["B_roc_auc"]["mean"])
rows = []
for mod in rank_a:
    bs = run(A, mod)["bootstrap"]
    rows.append(f"{NAME[mod]} & {ms(S[mod]['A_roc_auc'])} & {rank_a.index(mod) + 1} & {ms(S[mod]['B_roc_auc'])} & "
                f"{rank_b.index(mod) + 1} & {ms(S[mod]['inflation_roc_auc'])} & "
                f"{100 * S[mod]['A_recall_0.5']['mean']:.1f} / {100 * S[mod]['B_recall_0.5']['mean']:.1f} \\\\")
write("protocols", "\\begin{tabular}{lcccccc}\n\\toprule\n"
      " & \\multicolumn{2}{c}{A: row split (leaky)} & \\multicolumn{2}{c}{B: applicant split} & & Recall at 0.5 (\\%) \\\\\n"
      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
      "Model & ROC-AUC & Rank & ROC-AUC & Rank & Inflation (A$-$B) & A / B \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

rows = []
for mod in ["random_forest", "lightgbm", "xgboost"]:
    for r in [r for r in CAP["runs"] if r["model"] == mod]:
        val = "full" if r["value"] == "None" else r["value"]
        param = {"max_depth": "max.\\ depth", "num_leaves": "leaves"}[r["param"]]
        rows.append(f"{NAME[mod]} & {param} = {val} & {r[A]:.3f} & {r[B]:.3f} & {r['gap']:+.3f} \\\\")
    rows.append("\\addlinespace")
write("capacity", "\\begin{tabular}{llccc}\n\\toprule\nModel & Capacity & A: row split & B: applicant split & Gap (A$-$B) \\\\\n\\midrule\n"
      + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

rows = []
for mod in MODELS:
    a, b = run(A, mod), run(B, mod)
    abins = " / ".join(f"{a['auc_by_records'][x]['auc']:.2f}" for x in BINS)
    bbins = " / ".join(f"{b['auc_by_records'][x]['auc']:.2f}" for x in BINS)
    rows.append(f"{NAME[mod]} & {a['auc_seen_applicants']:.3f} & {a['auc_unseen_applicants']:.3f} & {abins} & {bbins} \\\\")
write("records", "\\begin{tabular}{lcccc}\n\\toprule\n"
      " & \\multicolumn{2}{c}{Leaky test set (A), applicants} & \\multicolumn{2}{c}{ROC-AUC by bureau records (1 / 2--5 / 6--15 / 16+)} \\\\\n"
      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
      "Model & seen in training & unseen & A: row split & B: applicant split \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

rows = []
for mod in sorted(MODELS, key=lambda k: -CS[k]["roc_auc"]["mean"]):
    rows.append(f"{NAME[mod]} & {ms(CS[mod]['roc_auc'])} & {ms(CS[mod]['cv_roc_auc'])} & {ms(CS[mod]['pr_auc'])} & "
                f"{100 * CS[mod]['recall_tuned']['mean']:.1f} & {cal[mod]['brier']:.4f} & {cal[mod]['ece']:.4f} \\\\")
write("corrected", "\\begin{tabular}{lcccccc}\n\\toprule\n"
      "Model & ROC-AUC (hold-out) & ROC-AUC (5-fold CV) & PR-AUC & Recall (\\%) & Brier & ECE \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

rows = []
for other in ["catboost", "xgboost", "logistic_regression", "random_forest"]:
    ts = delong("lightgbm", other)
    diffs = [t["diff"] if t["model_a"] == "lightgbm" else -t["diff"] for t in ts]
    ps = [t["p_holm"] for t in ts]
    sig = sum(p < 0.05 for p in ps)
    rows.append(f"LightGBM vs {NAME[other]} & {np.mean(diffs):+.4f} & {min(diffs):+.4f} to {max(diffs):+.4f} & "
                f"{sig} of {len(ps)} & {sci(max(ps))} \\\\")
write("delong", "\\begin{tabular}{lcccc}\n\\toprule\n"
      "Comparison & Mean $\\Delta$AUC & Range over seeds & Seeds with $p<0.05$ & Largest $p$ (Holm) \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

rows = []
for e in C["imbalance"]:
    label = {"threshold_tuning": "Threshold tuning (current)", "class_weight_balanced": "Class weights (balanced)",
             "smote_train_only": "SMOTE on training data"}[e["method"]]
    t = e["at_tuned"]
    rows.append(f"{label} & {e['roc_auc']:.4f} & {e['pr_auc']:.4f} & {e['brier']:.4f} & {t['precision']:.3f} & {t['recall']:.3f} & {t['f1']:.3f} \\\\")
write("imbalance", "\\begin{tabular}{lcccccc}\n\\toprule\n"
      "Method & ROC-AUC & PR-AUC & Brier & Precision & Recall & F1 \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

rows = []
for mod in MODELS:
    a = att.get(mod)
    rho = f"{a['spearman']:.3f}" if a else "--"
    ov = f"{a['top15_overlap']}/15" if a else "--"
    rows.append(f"{NAME[mod]} & {rho} & {ov} & {fair[mod][0]:+.3f} & {fair[mod][1]:+.3f} \\\\")
write("attribution_fairness", "\\begin{tabular}{lcccc}\n\\toprule\n"
      " & \\multicolumn{2}{c}{Feature attributions, A vs B} & \\multicolumn{2}{c}{TPR gap, women $-$ men} \\\\\n"
      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
      "Model & Spearman $\\rho$ & Top-15 overlap & A: row split & B: applicant split \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

rows = []
for label, key in (("Gender excluded (deployed)", "without_gender (deployed)"), ("Gender included", "with_gender"),
                   ("Gender excluded, group thresholds", "without_gender_group_thresholds")):
    e = v[key]
    g = e["gender"]
    auc = f"{e['roc_auc']:.3f}" if "roc_auc" in e else f"{dep['roc_auc']:.3f}"
    rows.append(f"{label} & {auc} & {g['F']['tpr']:.3f} & {g['M']['tpr']:.3f} & {g['F']['fpr']:.3f} & {g['M']['fpr']:.3f} & "
                f"{e['gender_gap_F_minus_M']['tpr_gap']:+.3f} & {e['gender_gap_F_minus_M']['fpr_gap']:+.3f} \\\\")
write("compact", "\\begin{tabular}{lccccccc}\n\\toprule\n"
      " & & \\multicolumn{2}{c}{TPR} & \\multicolumn{2}{c}{FPR} & \\multicolumn{2}{c}{Gap, women $-$ men} \\\\\n"
      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
      "Variant & ROC-AUC & Women & Men & Women & Men & TPR & FPR \\\\\n\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
RED, BLUE = "#b2182b", "#2166ac"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / "figures" / f"{name}.pdf")
    fig.savefig(HERE / "figures" / f"{name}.png")
    plt.close(fig)


# Fig: seeds, A vs B
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for i, mod in enumerate(MODELS):
    for split, color, dx, mk in ((A, RED, -0.16, "o"), (B, BLUE, 0.16, "s")):
        vals = [r["roc_auc"] for r in P["runs"] if r["model"] == mod and r["split"] == split]
        ax.scatter(np.full(len(vals), i + dx), vals, color=color, marker=mk, s=10, zorder=3,
                   label=("A: row split (leaky)" if split == A else "B: applicant split") if i == 0 else None)
ax.set_xticks(range(len(MODELS)), [SHORT[k] for k in MODELS])
ax.set_ylabel("Test ROC-AUC")
ax.legend(frameon=False, fontsize=6.5, loc="upper right")
save(fig, "fig_protocols")

# Fig: rank reversal (means)
fig, ax = plt.subplots(figsize=(3.5, 2.5))
styles = ["o", "^", "s", "D", "v"]
for mod, mk in zip(MODELS, styles):
    a_, b_ = S[mod]["A_roc_auc"]["mean"], S[mod]["B_roc_auc"]["mean"]
    ax.plot([0, 1], [a_, b_], marker=mk, color="#333333" if mod != "random_forest" else RED, linewidth=1, markersize=4)
    ax.text(-0.05, a_, f"{NAME[mod]} (#{rank_a.index(mod) + 1})", ha="right", va="center", fontsize=6.5)
    y_lab = 0.772 - 0.0135 * rank_b.index(mod)  # evenly spaced labels, in rank order, joined to the points
    ax.plot([1.0, 1.08], [b_, y_lab], color="#999999", linewidth=0.5)
    ax.text(1.1, y_lab, f"(#{rank_b.index(mod) + 1}) {NAME[mod]}", ha="left", va="center", fontsize=6.5)
ax.set_xlim(-1.3, 2.3)
ax.spines["left"].set_position(("data", -1.28))
ax.set_xticks([0, 1], ["A: row split\n(leaky)", "B: applicant split"])
ax.set_ylabel("Mean test ROC-AUC")
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0)
save(fig, "fig_rank")

# Fig: capacity
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
for ax, mod in zip(axes, ["random_forest", "lightgbm", "xgboost"]):
    rs = [r for r in CAP["runs"] if r["model"] == mod]
    x = np.arange(len(rs))
    ax.plot(x, [r[A] for r in rs], "-o", color=RED, markersize=3.5, label="A: row split (leaky)")
    ax.plot(x, [r[B] for r in rs], "--s", color=BLUE, markersize=3.5, label="B: applicant split")
    ax.set_xticks(x, ["full" if r["value"] == "None" else str(r["value"]) for r in rs])
    ax.set_xlabel({"max_depth": "maximum tree depth", "num_leaves": "leaves per tree"}[rs[0]["param"]])
    ax.set_title(NAME[mod], fontsize=8)
axes[0].set_ylabel("Test ROC-AUC")
axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
save(fig, "fig_capacity")

# Fig: records
show = ["random_forest", "xgboost", "lightgbm", "logistic_regression"]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1), sharey=True)
for ax, mod in zip(axes, show):
    for split, color, style in ((A, RED, "-o"), (B, BLUE, "--s")):
        r = run(split, mod)
        ax.plot(range(4), [r["auc_by_records"][b]["auc"] for b in BINS], style, color=color, markersize=3.5,
                label="A: row split (leaky)" if split == A else "B: applicant split")
    ax.set_xticks(range(4), ["1", "2–5", "6–15", "16+"])
    ax.set_xlabel("rows per applicant")
    ax.set_title(NAME[mod], fontsize=8)
axes[0].set_ylabel("Test ROC-AUC")
axes[-1].legend(frameon=False, fontsize=6.5, loc="upper left")
save(fig, "fig_records")
print(f"wrote numbers.tex ({len(macros)} macros), {len(list((HERE / 'tables').glob('*.tex')))} tables, figures")
