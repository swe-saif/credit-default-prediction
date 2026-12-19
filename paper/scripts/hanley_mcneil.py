"""Approximate 95% CIs for ROC-AUC (Hanley & McNeil, 1982) from the AUC and class counts in the reports."""
import math
cases = {
 # name: (auc, positives, negatives) from the confusion matrices in reports/*.json
 "row/RF": (0.9944330861765691, 4501 + 19294, 278068 + 6),
 "row/LGBM": (0.8116517633723155, 23077 + 718, 277835 + 239),
 "row/XGB": (0.8598196053134274, 20648 + 3147, 277472 + 602),
 "app/RF": (0.7123269599506433, 23576 + 88, 277079 + 30),
 "app/LGBM": (0.7567627887331558, 23169 + 495, 276536 + 573),
 "app/XGB": (0.7448677022273469, 22484 + 1180, 275568 + 1541),
 "agg/RF": (0.7101, 3060 + 1905, 49425 + 7113),
 "agg/LGBM": (0.7642, 3071 + 1894, 51417 + 5121),
 "agg/XGB": (0.7515, 3025 + 1940, 50437 + 6101),
}
for k, (a, n1, n2) in cases.items():
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = math.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2))
    print(f"{k:9s} AUC {a:.4f}  n+ {n1:6d} n- {n2:6d}  SE {se:.4f}  95% CI [{a-1.96*se:.3f}, {a+1.96*se:.3f}]")
for m in ["RF", "LGBM", "XGB"]:
    d = cases["row/" + m][0] - cases["app/" + m][0]
    print(m, "inflation", round(d, 4), "relative", f"{d / cases['app/' + m][0]:.1%}")
