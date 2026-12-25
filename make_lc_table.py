"""Supplementary Table S16 (tabNeuralLC.tex) from the three-seed runs of run_lc_all.py (uci_all/lc_all_[AB].jsonl):
coverage at threshold 0.5, mean macro-F1, and N-DCLR minus N-Joint / N-Shared with wins, Wilcoxon p across the
twelve datasets (Holm-adjusted over the six tests) and the Bayesian signed-rank probability of the +-1 point ROPE."""
import json, glob
import numpy as np
from scipy.stats import wilcoxon
from stats import holm, bayes_signed_rank

F, SV, R = {}, {}, {}
for f in glob.glob("uci_all/lc_all_[AB].jsonl"):
    for r in map(json.loads, open(f)):
        key = (r["dataset"], r["k"], r["method"]); R[r["dataset"]] = r["R"]
        F.setdefault(key, []).append(100 * r["f1"])
        if r["sv"][0] is not None:
            SV.setdefault(key, []).extend(r["sv"])
DS = sorted({k[0] for k in F}); KS = [5, 10, 20]
assert len(DS) == 12 and all(len(v) == 10 for v in F.values()), (len(DS), {len(v) for v in F.values()})
m = lambda d, k, meth: np.mean(F[(d, k, meth)])
cov = lambda d, k, meth: 100 * np.mean([(np.array(s) > 0.5).sum() for s in SV[(d, k, meth)]]) / R[d]
tests = []
for k in KS:
    for B in ("N-Joint", "N-Shared"):
        d = np.array([m(x, k, "N-DCLR") - m(x, k, B) for x in DS])
        tests.append((k, B, d.mean(), (d > 0).sum(), (d < 0).sum(), wilcoxon(d).pvalue, bayes_signed_rank(d, rope=1.0)))
ph = holm([t[5] for t in tests])
cell = {}
for t, p in zip(tests, ph):
    k, B, mean, w, l, praw, bay = t
    cell[(k, B)] = rf"${mean:+.2f}$ ({w}/{l}; {p:.3f})"
    print(f"k={k} N-DCLR - {B}: {mean:+.2f} {w}/{l} p={praw:.4f} pHolm={p:.4f} P(A>B,rope,B>A)={[round(x, 2) for x in bay]}")
MS = ["N-Indep", "N-Joint", "N-IndepB", "N-DCLR", "N-Shared"]
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Few training observations in multi-branch neural networks: $k$ training observations per class (at most 70\% of a class), ten repetitions per $k$, twelve datasets; one hidden layer of 64 units per branch, fixed training settings and three seeds per repetition, trained by the code of Table~\ref{tab:neural}. Coverage (\%) of the separately and jointly trained low-rank heads, mean macro-F1 (\%), and the mean difference of N-DCLR to N-Joint and N-Shared in points with the number of datasets on which N-DCLR was better/worse and the Holm-adjusted Wilcoxon $p$-value over the six tests.}",
     r"\label{tab:neural_lc}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{rrrrrrrrrr}", r"\toprule",
     r"& \multicolumn{2}{c}{Coverage} & \multicolumn{5}{c}{Macro-F1} & \multicolumn{2}{c}{N-DCLR minus} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-8}\cmidrule(lr){9-10}",
     r"$k$ & N-Indep & N-Joint & N-Indep & N-Joint & N-IndepB & N-DCLR & N-Shared & N-Joint & N-Shared \\", r"\midrule"]
for k in KS:
    c = [np.mean([cov(d, k, x) for d in DS]) for x in ("N-Indep", "N-Joint")]
    f = [np.mean([m(d, k, x) for d in DS]) for x in MS]
    L.append(f"{k} & " + " & ".join(f"{v:.0f}" for v in c) + " & " + " & ".join(f"{v:.2f}" for v in f)
             + f" & {cell[(k, 'N-Joint')]} & {cell[(k, 'N-Shared')]}" + r" \\")
    print(k, "cov", [round(v) for v in c], "F1", dict(zip(MS, [round(v, 2) for v in f])),
          "DCLR-Indep", round(f[3] - f[0], 2))
L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"]
open("tabNeuralLC.tex", "w").write("\n".join(L) + "\n")
