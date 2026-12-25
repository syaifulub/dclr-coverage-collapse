"""Summaries for the one-stage complementary heads (N-COS), random complementary heads (N-Rand) and the
multi-branch training baselines (modality dropout, Gradient Blending).

  python analyze_ext.py        (run from the repository root; writes tabExt.tex and tabUciCos.tex)
"""
import json, glob
import numpy as np
from scipy import stats
from analyze_embeddings import nb_p

DATASETS = ["Iris", "Wine", "Digits", "Digits-MV", "Glass", "Vehicle", "Vowel", "Yeast", "Segment", "Satimage", "Pendigits", "Letter"]


def uci():
    F = {}
    for f in glob.glob("results_neural_[AB].jsonl") + ["emb_ext/uci_cos.jsonl"]:
        for r in map(json.loads, open(f)):
            F.setdefault(r["method"], {}).setdefault(r["dataset"], {})[r["split"]] = 100 * r["f1"]
    mean = {m: {d: np.mean(list(F[m][d].values())) for d in F[m]} for m in F}
    meth = ["N-Joint", "N-Rand", "N-COS", "N-DCLR", "N-Shared"]
    print("== twelve benchmarks (mean macro-F1 over ten splits)")
    for d in DATASETS:
        print(f"  {d:10s}", "  ".join(f"{m} {mean[m][d]:6.2f}" for m in meth))
    print("  mean      ", "  ".join(f"{m} {np.mean([mean[m][d] for d in DATASETS]):6.2f}" for m in meth))
    for a, b in [("N-COS", "N-Joint"), ("N-COS", "N-Rand"), ("N-COS", "N-DCLR"), ("N-COS", "N-Shared"), ("N-DCLR", "N-Rand"), ("N-Rand", "N-Joint")]:
        d = np.array([mean[a][x] - mean[b][x] for x in DATASETS])
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        print(f"  {a:8s} - {b:8s} {d.mean():+6.2f}  {int((d > 0).sum())}/{int((d < 0).sum())}  Wilcoxon p={p:.3g}")
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{One-stage complementary heads on the twelve benchmarks (protocol of Table~\ref{tab:neural}; N-Rand and N-COS: three seeds per split). Mean macro-F1 (\%) over ten splits.}",
         r"\label{tab:uci_cos}", r"\small", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Data & N-Joint & N-Rand & N-COS & N-DCLR & N-Shared \\", r"\midrule"]
    for d in DATASETS:
        L.append(f"{d} & " + " & ".join(f"{mean[m][d]:.2f}" for m in meth) + r" \\")
    L += [r"\midrule", "Mean & " + " & ".join(f"{np.mean([mean[m][d] for d in DATASETS]):.2f}" for m in meth) + r" \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open("tabUciCos.tex", "w").write("\n".join(L) + "\n")


EMB = [("N-Indep", "Separate", "free low-rank"), ("N-DCLR-Sep", "Separate", "compl., two-stage"),
       ("N-SharedSep", "Separate", "full rank"), ("N-Joint", "Joint", "free low-rank"),
       ("N-Orth", "Joint", "free + orth.\\ penalty"), ("N-Rand", "Joint", "random compl."), ("N-COS", "Joint", "compl., one-stage"),
       ("N-DCLR", "Joint", "compl., two-stage"), ("N-Shared", "Joint", "full rank"),
       ("N-ModDrop", "Joint + mod.\\ dropout", "full rank"), ("N-GBlend", "Joint + Grad.\\ Blending", "full rank"),
       ("N-OGM", "Joint + OGM-GE", "full rank")]
PAIRS = [("N-OGM", "N-Shared"), ("N-SharedSep", "N-OGM"), ("N-Orth", "N-Joint"), ("N-DCLR", "N-Orth"), ("N-COS", "N-Joint"), ("N-COS", "N-Rand"), ("N-COS", "N-DCLR"), ("N-COS", "N-Shared"), ("N-DCLR", "N-Rand"),
         ("N-ModDrop", "N-Shared"), ("N-GBlend", "N-Shared"), ("N-SharedSep", "N-ModDrop"), ("N-SharedSep", "N-GBlend"),
         ("N-DCLR-Sep", "N-ModDrop"), ("N-DCLR-Sep", "N-GBlend"), ("N-DCLR-Sep", "N-SharedSep"), ("N-SharedSep", "N-Shared")]


def emb():
    res = {}
    for t in ("fine", "coarse"):
        F, C = {}, {}
        for r in map(json.loads, open(f"emb_ext/ext_{t}.jsonl")):
            F.setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]; C.setdefault(r["method"], []).append(100 * r["coverage"] / r["R"])
        for r in map(json.loads, open(f"emb_ext/orth_{t}.jsonl")):          # N-Orth (run_orth.py): coverage at 0.5 from sv
            F.setdefault("N-Orth", {})[r["split"]] = 100 * r["f1"]
            C.setdefault("N-Orth", []).append(100 * np.mean([(np.array(sv) > 0.5).sum() for sv in r["sv"]]) / r["R"])
        for r in map(json.loads, open(f"ogm/ogm_{t}.jsonl")):            # N-OGM (run_ogm.py): full-rank heads
            F.setdefault("N-OGM", {})[r["split"]] = 100 * r["f1"]; C.setdefault("N-OGM", []).append(100.0)
        res[t] = (F, C)
        print(f"\n== embeddings, {t} ({len(F['N-COS'])} splits)")
        for m, tr, hd in EMB:
            v = np.array(list(F[m].values()))
            print(f"  {m:12s} {v.mean():6.2f} (sd {v.std(ddof=1):4.2f})  cov {np.mean(C[m]):5.1f}")
        for a, b in PAIRS:
            S = sorted(set(F[a]) & set(F[b])); d = np.array([F[a][s] - F[b][s] for s in S]); mm, p = nb_p(d)
            print(f"  {a:12s} - {b:12s} {mm:+6.2f}  {int((d > 0).sum())}/{int((d < 0).sum())}  p={p:.3g}")
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Output heads and training strategies on the CIFAR-100 embeddings, all trained with the same code and settings (one hidden layer of 64 units per branch, learning rate 0.01, weight decay $10^{-4}$, 300 epochs, three seeds, 20 outer splits; N-Orth and N-OGM: penalty weight or modulation strength selected per split on an inner validation split). Mean macro-F1 (\%) with standard deviation over splits and coverage (\%) of the contrast space. compl.: complementary; orth.: orthogonality.}",
         r"\label{tab:ext}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lllrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{100 fine classes} & \multicolumn{2}{c}{20 superclasses} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Variant & Training & Output heads & Macro-F1 & Cov. & Macro-F1 & Cov. \\", r"\midrule"]
    best = {t: max(np.mean(list(res[t][0][m].values())) for m, _, _ in EMB) for t in res}
    for i, (m, tr, hd) in enumerate(EMB):
        if i in (3, 9):
            L.append(r"\midrule")
        cells = []
        for t in ("fine", "coarse"):
            v = np.array(list(res[t][0][m].values())); mu = v.mean()
            cells += [(rf"\textbf{{{mu:.2f}}}" if np.isclose(mu, best[t]) else f"{mu:.2f}") + f" ({v.std(ddof=1):.2f})", f"{np.mean(res[t][1][m]):.0f}"]
        L.append(f"{m} & {tr} & {hd} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open("tabExt.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    emb(); print("\nwrote tabExt.tex (tabUciCos.tex now comes from make_neural_tables.py)")
