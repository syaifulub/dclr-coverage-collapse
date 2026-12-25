import numpy as np, csv
from analyze import vec, D, crt
real = ["Iris", "Wine", "Digits", "Digits-MV"]
meths = ["RBF-SVC", "AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "Indep-LR", "Random-CLR",
         "DCLR", "DCLR-A", "DCLR-B", "DCLR-S", "DCLR-J"]
names = {"RBF-SVC": "RBF-SVC", "AvgMKL-SVC": "Avg-MKL-SVC", "AlignMKL-SVC": "Align-MKL-SVC",
         "Shared-MVK": "Shared full-rank MVK", "Indep-LR": "Independent LR-MVK", "Random-CLR": "Random complementary",
         "DCLR": "DCLR", "DCLR-A": "DCLR-A (adaptive ranks)", "DCLR-B": "DCLR-B (balanced $C_m$)",
         "DCLR-S": "DCLR-S (soft, $\\tau$ by CV)", "DCLR-J": "DCLR-J (joint refinement)"}
best = {ds: max(vec(ds, m).mean() for m in meths) for ds in real}
lines = []
for m in meths:
    cells = []
    for ds in real:
        v = vec(ds, m) * 100
        s = f"{v.mean():.2f} $\\pm$ {v.std(ddof=1):.2f}"
        if abs(v.mean() / 100 - best[ds]) < 1e-9: s = "\\textbf{" + s + "}"
        cells.append(s)
    lines.append(f"{names[m]} & " + " & ".join(cells) + " \\\\")
    if m in ("AlignMKL-SVC",): lines.append("\\midrule")
open("table3.tex", "w").write("\n".join(lines))
print("\n".join(lines))
# diagnostics table
rows = []
for ds in ["Digits", "Digits-MV", "S3-delta2.0"]:
    for m in ["Shared-MVK", "Indep-LR", "DCLR", "DCLR-J"]:
        cov = vec(ds, m, "coverage").mean(); ov = np.nanmean(vec(ds, m, "overlap").astype(float))
        P = vec(ds, m, "n_params").mean(); t = vec(ds, m, "time").mean(); f = vec(ds, m).mean() * 100
        rows.append(f"{ds} & {names[m]} & {cov:.1f} & {ov:.3f} & {P:,.0f} & {t:.1f} & {f:.2f} \\\\")
open("table4.tex", "w").write("\n".join(rows)); print("\n".join(rows))
# supplementary CSV (acc, f1, ba)
with open("out/supplementary_results_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["dataset", "method", "n_splits", "acc_mean", "acc_sd", "macroF1_mean", "macroF1_sd", "BA_mean", "BA_sd", "n_params", "fit_time_s"])
    for ds in D:
        for m in D[ds]:
            r = [ds, m, len(vec(ds, m))]
            for k in ("acc", "f1", "ba"):
                v = vec(ds, m, k) * 100; r += [round(v.mean(), 2), round(v.std(ddof=1), 2)]
            P = vec(ds, m, "n_params").mean() if "n_params" in D[ds][m][0] else ""
            r += [P, round(vec(ds, m, "time").mean(), 2)]; w.writerow(r)
