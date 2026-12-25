"""Analysis of the strengthened neural study (results_neural2_[AB].jsonl) and of the few-shot neural study
(results_neural_lc_[AB].jsonl): mean macro-F1 and coverage per dataset, paired comparisons (corrected
resampled t-test per dataset with Holm adjustment over datasets; Wilcoxon over dataset means).
Writes tabNeural2.tex, tabNeuralLC_v1.tex (earlier single-seed run; the article uses make_lc_table.py), neural2_summary.csv, neural_lc_summary.csv, neural2_stats.json."""
import glob, json, numpy as np, pandas as pd
from scipy import stats
from analyze_new import ORDER, nb_p, holm

M = ["N-Indep", "N-Joint", "N-IndepB", "N-DCLR", "N-Shared"]
PAIRS = [("N-DCLR", "N-IndepB"), ("N-DCLR", "N-Indep"), ("N-DCLR", "N-Joint"), ("N-DCLR", "N-Shared"), ("N-Shared", "N-Joint")]


def load(pat):
    D = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)])
    D["f1"] *= 100; D["cov_pct"] = 100 * D.coverage / D.R
    return D


def compare(P, a, b, ratio=None):
    ms, ps = [], []
    for ds in ORDER:
        d = (P.loc[ds, a] - P.loc[ds, b]).values
        m, p, _ = nb_p(d) if ratio is None else nb_p(d, n_te_over_n_tr=ratio[ds])
        ms.append(m); ps.append(p)
    ms = np.array(ms); adj = holm(ps)
    return dict(mean=float(ms.mean()), win=int((ms > 0).sum()), loss=int((ms < 0).sum()),
                sigwin=int(((adj < .05) & (ms > 0)).sum()), sigloss=int(((adj < .05) & (ms < 0)).sum()),
                wil=float(stats.wilcoxon(ms).pvalue))


def table(F, C, label, caption):
    L = []
    for ds in ORDER:
        best = F.loc[ds, M].max()
        f = " & ".join((f"\\textbf{{{F.loc[ds, m]:.2f}}}" if abs(F.loc[ds, m] - best) < 5e-3 else f"{F.loc[ds, m]:.2f}") for m in M)
        L.append(f"{ds} & {C.loc[ds, 'N-Indep']:.0f} & {C.loc[ds, 'N-Joint']:.0f} & {C.loc[ds, 'N-IndepB']:.0f} & {f} \\\\")
    L += ["\\midrule", "Mean & " + " & ".join(f"{C[m].mean():.1f}" for m in ["N-Indep", "N-Joint", "N-IndepB"]) + " & "
          + " & ".join(f"{F[m].mean():.2f}" for m in M) + " \\\\"]
    return ("\\begin{table*}[pos=t]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n& \\multicolumn{3}{c}{Coverage (\\%)} & \\multicolumn{5}{c}{Macro-F1 (\\%)} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-9}\nData & N-Indep & N-Joint & N-IndepB & N-Indep & N-Joint & N-IndepB & N-DCLR & N-Shared \\\\\n\\midrule\n"
            + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    out = {}
    # ---------- strengthened study
    D = load("results_neural2_[AB].jsonl")
    assert D.groupby(["dataset", "method"]).size().min() >= 5, D.groupby(["dataset", "method"]).size().min()
    D = D[D.split < 5]
    F = D.pivot_table(index="dataset", columns="method", values="f1").reindex(ORDER)[M]
    C = D.pivot_table(index="dataset", columns="method", values="cov_pct").reindex(ORDER)[M]
    print(F.round(2).to_string()); print("MEAN F1", F.mean().round(2).to_dict()); print("MEAN COV", C.mean().round(1).to_dict())
    print("coverage ranges", {m: (round(C[m].min()), round(C[m].max())) for m in ["N-Indep", "N-Joint", "N-IndepB"]})
    P = D.pivot_table(index=["dataset", "split"], columns="method", values="f1")
    out["strong"] = {f"{a}|{b}": compare(P, a, b) for a, b in PAIRS}
    for k, v in out["strong"].items():
        print(k, {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})
    print("selected configs:\n", D.groupby(["method", "lr", "wd"]).size().unstack([1, 2]).fillna(0).astype(int).to_string())
    open("tabNeural2.tex", "w").write(table(F, C, "tab:neural2",
        "Multi-branch neural networks with two trained hidden layers per branch (64--64 units), learning rate and weight decay selected for each output layer by inner three-fold cross-validation, and three seeds per outer split (first five outer splits). Variants and coverage as in Table~\\ref{tab:neural}. Bold: best macro-F1 per dataset."))
    F.to_csv("neural2_summary.csv")
    # ---------- few-shot study
    L = load("results_neural_lc_[AB].jsonl")
    rows = []
    for k in sorted(L.k.unique()):
        S = L[L.k == k]
        Pk = S.pivot_table(index=["dataset", "split"], columns="method", values="f1")
        ratio = (S.groupby("dataset").apply(lambda g: 1.0)).to_dict()
        Fk = S.pivot_table(index="dataset", columns="method", values="f1").reindex(ORDER)[M]
        Ck = S.pivot_table(index="dataset", columns="method", values="cov_pct").reindex(ORDER)[M]
        r = dict(k=int(k), **{f"F1 {m}": Fk[m].mean() for m in M}, **{f"cov {m}": Ck[m].mean() for m in ["N-Indep", "N-Joint", "N-IndepB"]})
        for a, b in PAIRS:
            n_te = S.groupby("dataset").apply(lambda g: g.n_tr.mean()).to_dict()
            c = compare(Pk, a, b)
            r.update({f"{a}|{b} {kk}": vv for kk, vv in c.items()})
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv("neural_lc_summary.csv", index=False)
    print(T.round(3).T.to_string())
    out["fewshot"] = T.to_dict(orient="records")
    lines = []
    for _, r in T.iterrows():
        cells = " & ".join(f"{r[f'F1 {m}']:.2f}" for m in M)
        cmp_ = lambda a, b: f"${r[f'{a}|{b} mean']:+.2f}$ ({int(r[f'{a}|{b} win'])}/{int(r[f'{a}|{b} loss'])})"
        lines.append(f"{int(r.k)} & {r['cov N-Indep']:.0f} & {r['cov N-Joint']:.0f} & {cells} & {cmp_('N-DCLR', 'N-Joint')} & {cmp_('N-DCLR', 'N-Shared')} \\\\")
    tab = ("\\begin{table*}[pos=t]\n\\centering\n\\caption{Few training observations in multi-branch neural networks: $k$ training observations per class (at most 70\\% of a class), ten repetitions per $k$, twelve datasets; one hidden layer of 64 units per branch and fixed training settings. "
           "Coverage (\\%) of the separately and jointly trained low-rank heads, mean macro-F1 (\\%), and the mean difference of N-DCLR to N-Joint and N-Shared in points with the number of datasets on which N-DCLR was better/worse.}\n"
           "\\label{tab:neural_lc}\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{rrrrrrrrrr}\n\\toprule\n"
           "& \\multicolumn{2}{c}{Coverage} & \\multicolumn{5}{c}{Macro-F1} & \\multicolumn{2}{c}{N-DCLR minus} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}\\cmidrule(lr){9-10}\n"
           "$k$ & N-Indep & N-Joint & N-Indep & N-Joint & N-IndepB & N-DCLR & N-Shared & N-Joint & N-Shared \\\\\n\\midrule\n" + "\n".join(lines)
           + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open("tabNeuralLC_v1.tex", "w").write(tab)
    json.dump(out, open("neural2_stats.json", "w"), default=float, indent=1)
