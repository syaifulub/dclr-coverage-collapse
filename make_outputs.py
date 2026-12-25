"""Builds the LaTeX tables and the figure for the new experiments from results_link*.jsonl / results_eff*.jsonl.
Stand-alone: plain matplotlib settings replace the figure-style helpers used when the figure was made."""
import glob, json, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from analyze_new import ORDER, COMP, RAND, nb_p, holm, link_tables, eff_table, load_link

P = link_tables(); E = eff_table(); R = load_link()
ds = ORDER
g = P.groupby("dataset", observed=True)


def sig(pv):
    return r"$^{\ast}$" if pv < 0.05 else ""


# ------------------------------------------------------------------ Table: allocation criterion (E2)
rows = []
cmp_ = {"eg": ("f1_exact", "f1_greedy"), "je": ("f1_joint", "f1_exact"), "er": ("f1_exact", "f1_rand")}
ph = {}
for k, (a, b) in cmp_.items():
    ph[k] = dict(zip(ds, holm([nb_p(100 * (g.get_group(d)[a] - g.get_group(d)[b]))[1] for d in ds])))
lines = []
summ = []
for d in ds:
    x = g.get_group(d)
    rho = x.rho_comp.dropna()
    row = [d, f"{rho.mean():+.2f}" + (f" ({rho.std():.2f})" if len(rho) > 1 else ""),
           100 * ((x.J_exact - x.J_greedy) / x.J_exact).mean(), 100 * (x.f1_exact - x.f1_greedy).mean(),
           100 * ((x.J_joint - x.J_exact) / x.J_exact).mean(), 100 * (x.f1_joint - x.f1_exact).mean(),
           100 * ((x.J_exact - x.J_rand) / x.J_exact).mean(), 100 * (x.f1_exact - x.f1_rand).mean()]
    summ.append(row)
    lines.append(f"{d} & {row[1]} & {row[2]:.2f} & {row[3]:+.2f}{sig(ph['eg'][d])} & {row[4]:.2f} & {row[5]:+.2f}{sig(ph['je'][d])} & {row[6]:.1f} & {row[7]:+.2f}{sig(ph['er'][d])} \\\\")
S = pd.DataFrame(summ, columns=["ds", "rho", "dJ_eg", "dF_eg", "dJ_je", "dF_je", "dJ_er", "dF_er"])
mean_row = f"Mean & {P.groupby('dataset', observed=True).rho_comp.mean().mean():+.2f} & {S.dJ_eg.mean():.2f} & {S.dF_eg.mean():+.2f} & {S.dJ_je.mean():.2f} & {S.dF_je.mean():+.2f} & {S.dJ_er.mean():.1f} & {S.dF_er.mean():+.2f} \\\\"
tab = r"""\begin{table*}[pos=t]
\centering
\caption{Does the discriminative objective $J$ predict accuracy? Per dataset, mean over ten outer splits at equal $C$. $\bar\rho$: Spearman correlation between $J$ and macro-F1 across the twelve complementary allocations of a split (standard deviation over splits in parentheses; Iris has only two distinct allocations, so its value reflects ties). The remaining columns give the mean relative gain in $J$ (\%) and the mean macro-F1 difference (points) of the first-named allocation over the second: exact vs.\ greedy assignment, joint refinement vs.\ exact assignment, exact vs.\ random complementary allocation (mean of eight). $^{\ast}$: corrected resampled $t$-test, Holm-adjusted over the twelve datasets, $p<0.05$.}
\label{tab:link}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcrrrrrr}
\toprule
 & & \multicolumn{2}{c}{Exact vs.\ greedy} & \multicolumn{2}{c}{Joint vs.\ exact} & \multicolumn{2}{c}{Exact vs.\ random} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Dataset & $\bar\rho$ & $\Delta J$ (\%) & $\Delta$F1 & $\Delta J$ (\%) & $\Delta$F1 & $\Delta J$ (\%) & $\Delta$F1 \\
\midrule
""" + "\n".join(lines) + "\n\\midrule\n" + mean_row + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
open("tabE2.tex", "w").write(tab)
S.to_csv("tabE2.csv", index=False)

# ------------------------------------------------------------------ Table: validation-driven allocation (E3)
lines = []
D = []
for d in ds:
    x = g.get_group(d)
    v = [100 * x[c].mean() for c in ("f1_exact", "f1_joint", "f1_rand", "f1_val", "f1_oracle")]
    D.append(v)
    lines.append(f"{d} & " + " & ".join(f"{u:.2f}" for u in v) + r" \\")
D = np.array(D)
mean = " & ".join(f"{u:.2f}" for u in D.mean(0))
tab = r"""\begin{table}[pos=t]
\centering
\caption{Macro-F1 (\%, mean over ten outer splits, equal $C$) of fixed allocation rules, of the validation-driven rule DCLR-V (Section~\ref{subsec:extra_design}) and of an oracle that picks, on each split, the best of the twelve complementary allocations using the test labels (an upper bound, not a method).}
\label{tab:val}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
Dataset & DCLR & DCLR-J & Random & DCLR-V & Oracle \\
\midrule
""" + "\n".join(lines) + "\n\\midrule\nMean & " + mean + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open("tabE3.tex", "w").write(tab)

# ------------------------------------------------------------------ Table: deployment cost (E1)
nte = E.groupby("dataset", observed=True).n_te.first()
G = E.groupby(["dataset", "method"], observed=True)[["t_fit", "t_pred", "n_coef", "n_store", "total", "f1"]].mean()


def k(v):
    return f"{v/1e3:.1f}k" if v < 1e6 else f"{v/1e6:.2f}M"


lines = []
for d in ds:
    r, j, s = G.loc[(d, "RBF-SVC")], G.loc[(d, "DCLR-J")], G.loc[(d, "Shared-MVK")]
    lines.append(f"{d} & {k(r.n_coef)} & {k(j.n_coef)} & {k(s.n_coef)} & {k(r.total)} & {k(j.total)} & {r.t_fit:.3f} & {j.t_fit:.2f} & {1e6*r.t_pred/nte[d]:.0f} & {1e6*j.t_pred/nte[d]:.0f} \\\\")
Gr = G.reset_index()
def gm(m, c, ref):
    a = Gr[Gr.method == m].set_index("dataset")[c]; b = Gr[Gr.method == ref].set_index("dataset")[c]
    return float(np.exp(np.log(a / b).mean()))
ratios = {c: (gm("DCLR-J", c, "RBF-SVC"), gm("DCLR-J", c, "Shared-MVK")) for c in ("n_coef", "total", "t_fit", "t_pred")}
tab = r"""\begin{table*}[pos=t]
\centering
\caption{Deployment cost of the final model (mean over ten outer splits; single thread; hyperparameter selection excluded). Coefficients: dual coefficients of LIBSVM, or the entries of $W_m$ and $\mathbf{b}$. Stored numbers: coefficients plus what a new observation needs for evaluation (support vectors for RBF-SVC; landmarks and projection matrices of the kernel maps for the matrix-valued models; exact kernel maps store the whole training set). Fit time: one fit of the final model including the kernel maps. Predict time: milliseconds per 1000 test observations. The last two rows give the geometric mean over datasets of the ratio of DCLR-J to the reference.}
\label{tab:eff}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lrrrrrrrrr}
\toprule
 & \multicolumn{3}{c}{Coefficients} & \multicolumn{2}{c}{Stored numbers} & \multicolumn{2}{c}{Fit (s)} & \multicolumn{2}{c}{Predict (ms/1000)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Dataset & SVC & DCLR-J & Shared & SVC & DCLR-J & SVC & DCLR-J & SVC & DCLR-J \\
\midrule
""" + "\n".join(lines).replace("{", "{").replace("(ms)", "(ms)") + "\n\\midrule\n"
tab += (f"DCLR-J / RBF-SVC & \\multicolumn{{3}}{{c}}{{{ratios['n_coef'][0]:.2f}$\\times$}} & \\multicolumn{{2}}{{c}}{{{ratios['total'][0]:.1f}$\\times$}} & "
        f"\\multicolumn{{2}}{{c}}{{{ratios['t_fit'][0]:.0f}$\\times$}} & \\multicolumn{{2}}{{c}}{{{ratios['t_pred'][0]:.2f}$\\times$}} \\\\\n")
tab += (f"DCLR-J / Shared & \\multicolumn{{3}}{{c}}{{{ratios['n_coef'][1]:.2f}$\\times$}} & \\multicolumn{{2}}{{c}}{{{ratios['total'][1]:.2f}$\\times$}} & "
        f"\\multicolumn{{2}}{{c}}{{{ratios['t_fit'][1]:.2f}$\\times$}} & \\multicolumn{{2}}{{c}}{{{ratios['t_pred'][1]:.2f}$\\times$}} \\\\\n")
tab += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
open("tabE1.tex", "w").write(tab)
print("ratios (DCLR-J/RBF-SVC, DCLR-J/Shared):", {c: tuple(round(x, 3) for x in v) for c, v in ratios.items()})

# predict time column is ms per test set; convert to ms per 1000 test observations explicitly
nte = E.groupby("dataset", observed=True).n_te.first()
for m in ("RBF-SVC", "DCLR-J"):
    print(m, "predict ms per 1000 obs, geo-mean over datasets:",
          round(float(np.exp(np.mean([np.log(1e3 * G.loc[(d, m)].t_pred / nte[d] * 1e3) for d in ds]))), 2))

# ------------------------------------------------------------------ figure
pts = []
for r in R:
    c = r["cand"]; Jb = c["joint"]["J"]; Fb = c["joint"]["f1"]
    for kd in COMP:
        if kd == "joint":
            continue
        pts.append((r["dataset"], 100 * (c[kd]["J"] / Jb - 1), 100 * (c[kd]["f1"] - Fb)))
Q = pd.DataFrame(pts, columns=["dataset", "dJ", "dF"])
print("pooled points:", len(Q), "; Spearman(dJ,dF)=%.3f p=%.3g" % stats.spearmanr(Q.dJ, Q.dF))
for lo, hi in ((-100, -30), (-30, -10), (-10, 0), (0, 100)):
    z = Q[(Q.dJ > lo) & (Q.dJ <= hi)]
    print(f"relative J gap in ({lo},{hi}]: n={len(z)}, median dF={z.dF.median():+.2f}, mean dF={z.dF.mean():+.2f}")

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "normal",
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.55))
rng = np.random.default_rng(0)
GREY, ACC = "#8C8C8C", "#B2440F"
for i, d in enumerate(ds):
    r_ = g.get_group(d).rho_comp.dropna().values
    ax1.scatter(r_, np.full(len(r_), i) + rng.uniform(-0.18, 0.18, len(r_)), s=7, color=GREY, alpha=0.6, linewidths=0, zorder=2)
    ax1.plot([r_.mean()] * 2, [i - 0.32, i + 0.32], color=ACC, lw=2.0, zorder=3, solid_capstyle="butt")
ax1.axvline(0, color="#444444", lw=0.8, zorder=1)
ax1.set_yticks(range(len(ds))); ax1.set_yticklabels(ds); ax1.invert_yaxis()
ax1.set_xlim(-1.05, 1.05); ax1.set_xlabel(r"Spearman $\rho$ between $J$ and macro-F1")
ax1.set_title("$J$ and F1 barely correlate", loc="left")
panel_letter(ax1, "a", dx=-0.42)
ax2.scatter(Q.dJ, Q.dF, s=4, color=GREY, alpha=0.35, linewidths=0, zorder=2, rasterized=True)
ax2.axhline(0, color="#444444", lw=0.8, zorder=1); ax2.axvline(0, color="#444444", lw=0.8, zorder=1)
edges = [-60, -40, -25, -15, -8, -3, 0.01]
xs, ys = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    z = Q[(Q.dJ > lo) & (Q.dJ <= hi)]
    if len(z) > 5:
        xs.append(z.dJ.median()); ys.append(z.dF.mean())
ax2.plot(xs, ys, color=ACC, lw=1.6, marker="D", ms=3.5, zorder=3)
ax2.set_xlabel(r"Objective $J$ relative to DCLR-J (%)"); ax2.set_ylabel("Macro-F1 relative to DCLR-J (points)")
ax2.set_title("Much lower $J$ costs little F1", loc="left")
ax2.set_xlim(Q.dJ.min() - 2, Q.dJ.max() + 2); ax2.set_ylim(Q.dF.min() - 1, Q.dF.max() + 1)
panel_letter(ax2, "b", dx=-0.2)
# Methods: fig_link.png
# 1. Each outer split of each of the twelve real datasets gives twelve complementary allocations of the same output directions (exact, greedy, adaptive, joint refinement, eight random).
# 2. Every allocation is trained at the same C (the one DCLR-J selected in the main protocol) and scored by test macro-F1; the discriminative objective J is computed on the training split.
# 3. (a) Spearman correlation between J and macro-F1 across the twelve allocations of one split (grey dot per split, red bar = mean over splits).
# 4. (b) Each allocation other than DCLR-J, as J and macro-F1 relative to DCLR-J on the same split; red diamonds = mean macro-F1 within bins of relative J.
# Shows: fig_link.png: Objective vs accuracy: (a) per-dataset Spearman rho between J and macro-F1 across allocations, 12 datasets; (b) relative J vs relative macro-F1 of 1320 allocations. Mean rho over datasets is 0.14; pooled rho in (b) is 0.063.
fig.savefig("fig_link.png")
plt.close(fig)
