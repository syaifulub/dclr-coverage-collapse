"""Summarise the tuned embedding study (run_emb_tuned.py) and write tabEmbTuned.tex.

  python analyze_emb_tuned.py emb_tuned/tuned_fine.jsonl emb_tuned/tuned_coarse.jsonl
Untuned results on the same splits are read from emb_fine/ and emb_coarse/ for comparison.
"""
import sys, json, collections
import numpy as np
from analyze_embeddings import nb_p

LAB = {"fine": "100 fine classes", "coarse": "20 superclasses"}
ORDER = [("N-Indep", "separate", "free low-rank"), ("N-DCLR-Sep", "separate", "complementary"),
         ("N-SharedSep", "separate", "full rank"), ("N-Joint", "joint", "free low-rank"),
         ("N-IndepB", "joint", "independent"), ("N-DCLR", "joint", "complementary"), ("N-Shared", "joint", "full rank")]
PAIRS = [("N-SharedSep", "N-Indep"), ("N-DCLR-Sep", "N-Indep"), ("N-SharedSep", "N-Shared"), ("N-Indep", "N-Shared"),
         ("N-DCLR", "N-Shared"), ("N-DCLR", "N-Joint"), ("N-DCLR", "N-IndepB"), ("N-DCLR-Sep", "N-DCLR")]


def load(path):
    F, C, CFG = {}, {}, collections.defaultdict(list)
    for r in map(json.loads, open(path)):
        F.setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]
        C.setdefault(r["method"], []).append(100 * r["coverage"] / r["R"])
        CFG[r["method"]].append((r["lr"], r["wd"]))
    return F, C, CFG


def untuned(task):
    F = {}
    for r in map(json.loads, open(f"emb_{task}/results_embeddings_neural.jsonl")):
        F.setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]
    return F


def main(paths):
    res = {}
    for p in paths:
        task = "fine" if "fine" in p else "coarse"
        res[task] = load(p)
        F, C, CFG = res[task]; U = untuned(task)
        n = len(F["N-Indep"]); print(f"\n== {LAB[task]} ({n} splits)")
        for m, tr, hd in ORDER:
            v = np.array([F[m][s] for s in sorted(F[m])])
            u = np.array([U[m][s] for s in sorted(F[m])]) if m in U else None
            cf = collections.Counter(CFG[m]).most_common()
            print(f"  {m:12s} {tr:8s} {hd:14s} F1 {v.mean():6.2f} (sd {v.std(ddof=1):4.2f})  cov {np.mean(C[m]):5.1f}%"
                  + (f"  untuned same splits {u.mean():6.2f}" if u is not None else "") + f"  cfg {cf}")
        print("  paired (difference, better/worse splits, corrected p):")
        for a, b in PAIRS:
            s = sorted(set(F[a]) & set(F[b])); d = np.array([F[a][i] - F[b][i] for i in s]); m, pv = nb_p(d)
            print(f"    {a:12s} - {b:12s} {m:+6.2f}  {int((d > 0).sum())}/{int((d < 0).sum())}  p={pv:.3g}")
        sep = np.array([max(F[m][s] for m in ("N-Indep", "N-DCLR-Sep", "N-SharedSep")) for s in sorted(F["N-Indep"])])
        jnt = np.array([max(F[m][s] for m in ("N-Joint", "N-IndepB", "N-DCLR", "N-Shared")) for s in sorted(F["N-Indep"])])
        print(f"  mean over splits of best separate {sep.mean():.2f} vs best joint {jnt.mean():.2f}")
    tasks = [t for t in ("fine", "coarse") if t in res]
    L = [r"\begin{table}[pos=t]", r"\centering",
         r"\caption{Separate versus joint training of the branches on deep embeddings, with tuned training: two hidden "
         r"layers of 64 units per branch, learning rate and weight decay ($\{0.003,0.01\}\times\{10^{-4},10^{-3},10^{-2}\}$) "
         r"selected for each variant by inner three-fold cross-validation, three seeds, the ten outer splits of "
         r"Table~\ref{tab:emb}. Mean macro-F1 (\%) with standard deviation over splits and coverage (\%) of the "
         r"contrast space. Separately trained branches are combined by adding their logits.}",
         r"\label{tab:emb_tuned}", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{llrrrr}", r"\toprule",
         " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{LAB[t]}}}" for t in tasks) + r" \\",
         "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(tasks))),
         r"Branches & Output heads" + " & Macro-F1 & Cov." * len(tasks) + r" \\", r"\midrule"]
    names = {"N-Indep": "N-Indep", "N-DCLR-Sep": "N-DCLR-Sep", "N-SharedSep": "N-SharedSep", "N-Joint": "N-Joint",
             "N-IndepB": "N-IndepB", "N-DCLR": "N-DCLR", "N-Shared": "N-Shared"}
    best = {t: max(np.mean(list(res[t][0][m].values())) for m, _, _ in ORDER) for t in tasks}
    for i, (m, tr, hd) in enumerate(ORDER):
        if i == 3:
            L.append(r"\midrule")
        cells = []
        for t in tasks:
            v = np.array(list(res[t][0][m].values())); mu = v.mean()
            s = (rf"\textbf{{{mu:.2f}}}" if np.isclose(mu, best[t]) else f"{mu:.2f}") + f" ({v.std(ddof=1):.2f})"
            cells += [s, f"{np.mean(res[t][1][m]):.0f}"]
        L.append(f"{tr.capitalize()} & {hd} ({names[m]}) & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open("tabEmbTuned.tex", "w").write("\n".join(L) + "\n")
    print("\nwrote tabEmbTuned.tex")


if __name__ == "__main__":
    main(sys.argv[1:])
