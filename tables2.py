import numpy as np, csv, json
from stats import load, f1, REAL, ALL9, S3
D = load("results_real.jsonl", "results_uci.jsonl", "results_synth.jsonl")
from scipy import stats
short = {"RBF-SVC": "RBF-SVC", "AvgMKL-SVC": "Avg-MKL", "AlignMKL-SVC": "Align-MKL", "Shared-MVK": "Shared",
         "Indep-LR": "Indep.", "Random-CLR": "Random", "DCLR": "DCLR", "DCLR-B": "DCLR-B", "DCLR-J": "DCLR-J"}
M = np.array([[f1(D, s, m).mean() for m in ALL9] for s in REAL])
ranks = np.array([stats.rankdata(-r) for r in M]).mean(0)
lines = []
for s, row in zip(REAL, M):
    cells = []
    for m, v in zip(ALL9, row):
        sd = f1(D, s, m).std(ddof=1); c = f"{v:.2f}\\,$\\pm$\\,{sd:.2f}"
        cells.append("\\textbf{" + c + "}" if v == row.max() else c)
    lines.append(f"{s} & " + " & ".join(cells) + " \\\\")
lines.append("\\midrule")
lines.append("Average rank & " + " & ".join(f"{r:.2f}" for r in ranks) + " \\\\")
open("table3.tex", "w").write("\n".join(lines))
open("table3_head.tex", "w").write("Dataset & " + " & ".join(short[m] for m in ALL9) + " \\\\")
rows = []
nm = {"Shared-MVK": "Shared full-rank MVK", "Indep-LR": "Independent LR-MVK", "DCLR": "DCLR", "DCLR-J": "DCLR-J"}
for ds, lab in [("Digits", "Digits"), ("Letter", "Letter"), ("S3-delta2.0", "S3 ($\\delta=2$)")]:
    for k, m in enumerate(["Shared-MVK", "Indep-LR", "DCLR", "DCLR-J"]):
        d = D[ds][m]; g = lambda key: np.nanmean([float(d[s][key]) for s in d])
        rows.append(f"{lab if k == 0 else ''} & {nm[m]} & {g('coverage'):.1f} & {g('overlap'):.3f} & {g('n_params'):,.0f} & {g('time'):.1f} & {g('f1')*100:.2f} \\\\")
    rows.append("\\midrule")
open("table4.tex", "w").write("\n".join(rows[:-1]))
with open("out/supplementary_results_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["dataset", "method", "n_splits", "acc_mean", "acc_sd", "macroF1_mean", "macroF1_sd", "BA_mean", "BA_sd", "n_params", "coverage", "fit_time_s"])
    for ds in D:
        for m in D[ds]:
            d = D[ds][m]; v = lambda k: np.array([d[s][k] for s in sorted(d)]) * 100
            first = next(iter(d.values()))
            r = [ds, m, len(d)]
            for k in ("acc", "f1", "ba"): r += [round(v(k).mean(), 2), round(v(k).std(ddof=1), 2)]
            r += [first.get("n_params", ""), round(np.mean([d[s]["coverage"] for s in d]), 2) if "coverage" in first else "",
                  round(np.mean([d[s]["time"] for s in d]), 2)]
            w.writerow(r)
print(open("table3.tex").read())
