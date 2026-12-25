"""Table 5 (tabNeural.tex), Supplementary Table S20 (tabUciCos.tex) and the coverage-sensitivity numbers of the
networks, all from the same three-seed runs of run_uci_all.py (uci_all/uci_all_[AB].jsonl)."""
import json, glob
import numpy as np

DS = ["Iris", "Wine", "Digits", "Digits-MV", "Glass", "Vehicle", "Vowel", "Yeast", "Segment", "Satimage", "Pendigits", "Letter"]
F, SV, R = {}, {}, {}
for f in glob.glob("uci_all/uci_all_[AB].jsonl") + glob.glob("uci_all/uci_orth.jsonl"):
    for r in map(json.loads, open(f)):
        F.setdefault((r["dataset"], r["method"]), []).append(100 * r["f1"]); R[r["dataset"]] = r["R"]
        if r["sv"][0] is not None:
            SV.setdefault((r["dataset"], r["method"]), []).extend(r["sv"])
f1 = lambda d, m: np.mean(F[(d, m)])
def cov(d, m, t=0.5):
    return 100 * np.mean([(np.array(s) > t).sum() for s in SV[(d, m)]]) / R[d]
def eff(d, m):
    v = []
    for s in SV[(d, m)]:
        lam = np.array(s) ** 2; p = lam[lam > 1e-12] / lam.sum(); v.append(np.exp(-(p * np.log(p)).sum()) / R[d])
    return 100 * np.mean(v)

def bold(vals):
    mx = max(vals); return [rf"\textbf{{{v:.2f}}}" if v >= mx - 0.005 else f"{v:.2f}" for v in vals]

FM = ["N-Indep", "N-Joint", "N-IndepB", "N-DCLR", "N-Shared"]; CM = ["N-Indep", "N-Joint", "N-IndepB"]
L = [r"\begin{table*}[pos=t]", r"\centering",
     r"\caption{Coverage collapse in multi-branch neural networks (ten outer splits, three seeds each). Each branch has a trained hidden layer (64 units) and a low-rank output head with the ranks of the kernel models. N-Indep: branches trained separately; N-Joint: branches trained jointly with free low-rank heads; N-IndepB and N-DCLR: hidden layers initialized from N-Indep and output bases fixed to the independent or the complementary (DCLR-J) bases of the class-mean matrices of the hidden representations; N-Shared: full-rank heads. Coverage: percentage of the $q-1$ contrast directions spanned by the heads (100\% for N-DCLR and N-Shared by construction). Bold: best macro-F1 per dataset.}",
     r"\label{tab:neural}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
     r"& \multicolumn{3}{c}{Coverage (\%)} & \multicolumn{5}{c}{Macro-F1 (\%)} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}",
     r"Data & N-Indep & N-Joint & N-IndepB & N-Indep & N-Joint & N-IndepB & N-DCLR & N-Shared \\", r"\midrule"]
for d in DS:
    L.append(f"{d} & " + " & ".join(f"{cov(d, m):.0f}" for m in CM) + " & " + " & ".join(bold([f1(d, m) for m in FM])) + r" \\")
L += [r"\midrule", "Mean & " + " & ".join(f"{np.mean([cov(d, m) for d in DS]):.1f}" for m in CM) + " & "
      + " & ".join(bold([np.mean([f1(d, m) for d in DS]) for m in FM])) + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open("tabNeural.tex", "w").write("\n".join(L) + "\n")

SM = ["N-Joint", "N-Orth", "N-Rand", "N-COS", "N-DCLR", "N-Shared"]
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Free low-rank heads with a soft-orthogonality penalty (N-Orth), one-stage complementary heads (N-COS) and fixed random complementary bases (N-Rand) on the twelve benchmarks, with the trainer and seeds of Table~\ref{tab:neural}. Mean macro-F1 (\%) over ten splits.}",
     r"\label{tab:uci_cos}", r"\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
     "Data & " + " & ".join(SM) + r" \\", r"\midrule"]
for d in DS:
    L.append(f"{d} & " + " & ".join(f"{f1(d, m):.2f}" for m in SM) + r" \\")
L += [r"\midrule", "Mean & " + " & ".join(f"{np.mean([f1(d, m) for d in DS]):.2f}" for m in SM) + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tabUciCos.tex", "w").write("\n".join(L) + "\n")

print("mean macro-F1:", {m: round(np.mean([f1(d, m) for d in DS]), 2) for m in FM + ["N-Rand", "N-COS"]})
for m in CM:
    c = [cov(d, m) for d in DS]
    print(f"coverage {m}: {min(c):.0f}-{max(c):.0f}% (mean {np.mean(c):.0f}%)",
          " | thresholds 0.3/0.5/0.7 means:", [round(np.mean([cov(d, m, t) for d in DS]), 1) for t in (0.3, 0.5, 0.7)],
          " effective:", round(np.mean([eff(d, m) for d in DS]), 1), f"range {min(eff(d, m) for d in DS):.0f}-{max(eff(d, m) for d in DS):.0f}")
for m in ("N-DCLR", "N-Rand", "N-COS", "N-Orth"):
    print(m, "coverage min over datasets", round(min(cov(d, m) for d in DS), 1), "effective min", round(min(eff(d, m) for d in DS), 1))
