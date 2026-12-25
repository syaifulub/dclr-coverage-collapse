"""Main statistics for the strong-kernel experiments (kernel set MSL: RBF at three bandwidths plus a
Laplacian kernel; Digits-MV keeps its three per-view RBF kernels). Same ten outer splits for all methods.
Writes tabMain2.tex (means, sd, average ranks) and tabOvO.tex (per-dataset comparisons of DCLR-J-OvO)."""
import numpy as np, pandas as pd, json
from scipy import stats
from analyze_imp import table
from analyze_new import ORDER
from stats import corrected_t, tost, bayes_corr_t, holm, friedman_block, bayes_signed_rank

P = table("MSL")
M = ["RBF-SVC", "AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "DCLR-J", "DCLR-AJ", "DCLR-J-OvO"]
LAB = {"RBF-SVC": "RBF-SVC", "AvgMKL-SVC": "Avg-MKL", "AlignMKL-SVC": "Align-MKL", "Shared-MVK": "Shared",
       "DCLR-J": "DCLR-J", "DCLR-AJ": "DCLR-AJ", "DCLR-J-OvO": "DCLR-J-OvO"}
mean = P.groupby("dataset")[M].mean().reindex(ORDER); sd = P.groupby("dataset")[M].std().reindex(ORDER)
fr = friedman_block(mean.values, M)
print("Friedman chi2 %.2f p %.2g  ImanDav F %.2f p %.2g df %s CD %.2f control %s" % (fr["chi2"], fr["p_chi"], fr["FF"], fr["p_ff"], fr["df"], fr["CD"], fr["control"]))
print({k: round(v, 2) for k, v in fr["ranks"].items()})
for x in fr["posthoc"]:
    print("  posthoc", x["method"], round(x["dR"], 2), "p_holm %.3g" % x["p_holm"])

out = {}
for ref in ["AvgMKL-SVC", "RBF-SVC", "AlignMKL-SVC", "DCLR-J"]:
    rows = []
    for ds in ORDER:
        d = (P.loc[ds, "DCLR-J-OvO"] - P.loc[ds, ref]).values
        m, ci, t, p = corrected_t(d); pa, pr, pb = bayes_corr_t(d)
        rows.append(dict(ds=ds, diff=m, lo=ci[0], hi=ci[1], p=p, ptost=tost(d), pA=pa, pR=pr, pB=pb))
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj): r["p_holm"] = a
    dm = np.array([r["diff"] for r in rows])
    w = stats.wilcoxon(dm); bsr = bayes_signed_rank(dm)
    out[ref] = dict(rows=rows, mean=dm.mean(), win=int((dm > 0).sum()), loss=int((dm < 0).sum()), wil=w.pvalue, bsr=bsr,
                    n_sig_loss=int(sum((r["p_holm"] < .05) and r["diff"] < 0 for r in rows)),
                    n_sig_win=int(sum((r["p_holm"] < .05) and r["diff"] > 0 for r in rows)),
                    n_equiv=int(sum(r["ptost"] < .05 for r in rows)))
    o = out[ref]
    print(f"OvO - {ref}: mean {o['mean']:+.2f} W/L {o['win']}/{o['loss']} Wilcoxon p {o['wil']:.3f} BSR(P>,rope,P<) {np.round(o['bsr'],3)} "
          f"Holm sig win {o['n_sig_win']} loss {o['n_sig_loss']} TOST-equiv {o['n_equiv']}/12")

# ---------- tabMain2.tex
lines = []
for ds in ORDER:
    best = mean.loc[ds].max()
    cells = []
    for m in M:
        v, s = mean.loc[ds, m], sd.loc[ds, m]
        txt = f"{v:.2f}\\,({s:.1f})"
        cells.append(f"\\textbf{{{v:.2f}}}\\,({s:.1f})" if abs(v - best) < 5e-3 else txt)
    lines.append(f"{ds} & " + " & ".join(cells) + " \\\\")
lines.append("\\midrule")
lines.append("Mean & " + " & ".join(f"{mean[m].mean():.2f}" for m in M) + " \\\\")
lines.append("Avg.\\ rank & " + " & ".join(f"{fr['ranks'][m]:.2f}" for m in M) + " \\\\")
pchi = fr["p_chi"]
pchi_s = ("%.1f\\times10^{%d}" % (pchi / 10 ** np.floor(np.log10(pchi)), int(np.floor(np.log10(pchi))))) if pchi < 1e-3 else ("%.3f" % pchi)
tab = ("\\begin{table*}[pos=t]\n\\centering\n\\caption{Macro-F1 (\\%) with strong base kernels: mean (standard deviation) over ten outer splits. "
       "Single-view datasets use RBF kernels with $\\gamma\\in\\{0.25,1,4\\}/d$ and a Laplacian kernel with $\\gamma=1/d$; Digits-MV uses one RBF kernel per view. "
       "Bold: best mean per dataset. Average ranks over the twelve datasets (lower is better); Friedman $\\chi^2_F(6)=" + ("%.2f" % fr["chi2"]) + "$, $p=" + pchi_s + "$.}\n"
       "\\label{tab:main2}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
       + "Data & " + " & ".join(LAB[m] for m in M) + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
open("tabMain2.tex", "w").write(tab)

# ---------- tabOvO.tex (per-dataset comparisons)
L = []
for i, ds in enumerate(ORDER):
    a, b = out["AvgMKL-SVC"]["rows"][i], out["RBF-SVC"]["rows"][i]
    f = lambda p: "$<$0.001" if p < 1e-3 else f"{p:.3f}"
    L.append(f"{ds} & ${a['diff']:+.2f}$ & [{a['lo']:.2f}, {a['hi']:.2f}] & {f(a['p_holm'])} & {f(a['ptost'])} & {a['pR']:.2f} & "
             f"${b['diff']:+.2f}$ & {f(b['p_holm'])} & {f(b['ptost'])} & {b['pR']:.2f} \\\\")
tab2 = ("\\begin{table*}[pos=t]\n\\centering\n\\caption{DCLR-J-OvO against Avg-MKL-SVC and RBF-SVC with strong base kernels: mean difference in macro-F1 (points) over ten outer splits, "
        "95\\% corrected confidence interval, Holm-adjusted $p$ of the corrected resampled $t$-test, $p$ of the equivalence test (TOST) with margin $\\pm1$ point, "
        "and posterior probability of practical equivalence $P(\\text{rope})$ from the Bayesian correlated $t$-test.}\n\\label{tab:ovo}\n\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n"
        "& \\multicolumn{5}{c}{vs.\\ Avg-MKL-SVC} & \\multicolumn{4}{c}{vs.\\ RBF-SVC} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}\n"
        "Data & $\\Delta$ & 95\\% CI & $p_{\\text{Holm}}$ & $p_{\\text{TOST}}$ & $P(\\text{rope})$ & $\\Delta$ & $p_{\\text{Holm}}$ & $p_{\\text{TOST}}$ & $P(\\text{rope})$ \\\\\n\\midrule\n"
        + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
open("tabOvO.tex", "w").write(tab2)
json.dump(dict(friedman={k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in fr.items() if k != "posthoc"},
               posthoc=fr["posthoc"], comparisons={k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in out.items()}),
          open("main_stats.json", "w"), default=float, indent=1)
print(mean.round(2).to_string()); print(mean.mean().round(2).to_dict())
