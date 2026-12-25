"""Summarise the deep-embedding experiment (CIFAR-100, 100 fine classes and 20 superclasses).

Reads <run folder>/results_embeddings.jsonl and results_embeddings_neural.jsonl for each folder given,
prints mean macro-F1, coverage and paired comparisons (Nadeau-Bengio corrected t-test over the ten
70/30 splits, which are identical for the kernel and neural runs), and writes tabEmb.tex.

  python analyze_embeddings.py emb_fine emb_coarse
"""
import sys, os, json
import numpy as np
from scipy import stats

LABEL = {"emb_fine": "100 fine classes", "emb_coarse": "20 superclasses"}
KERNEL = [("RBF-SVC", "RBF-SVC"), ("AvgMKL-SVC", "Avg-MKL-SVC"), ("AlignMKL-SVC", "Align-MKL-SVC"),
          ("Shared-MVK", "Shared"), ("Indep-LR", "Indep."), ("DCLR-J", "DCLR-J")]
NEURAL = [("N-Indep", "N-Indep"), ("N-Joint", "N-Joint"), ("N-IndepB", "N-IndepB"),
          ("N-DCLR", "N-DCLR"), ("N-Shared", "N-Shared")]
PAIRS = [("DCLR-J", "Indep-LR"), ("DCLR-J", "Shared-MVK"), ("DCLR-J", "AlignMKL-SVC"), ("DCLR-J", "RBF-SVC"),
         ("Shared-MVK", "AvgMKL-SVC"), ("N-DCLR", "N-Indep"), ("N-DCLR", "N-Joint"), ("N-DCLR", "N-IndepB"),
         ("N-DCLR", "N-Shared"), ("N-Indep", "N-Shared"), ("N-Indep", "N-Joint"), ("N-DCLR", "RBF-SVC"), ("N-DCLR", "Shared-MVK")]


def nb_p(d, ratio=0.3 / 0.7):
    d = np.asarray(d, float); J = len(d); m, v = d.mean(), d.var(ddof=1)
    if v == 0:
        return m, (1.0 if m == 0 else 0.0)
    t = m / np.sqrt((1 / J + ratio) * v)
    return m, 2 * stats.t.sf(abs(t), J - 1)


def load(folder):
    rows = [json.loads(l) for f in ("results_embeddings.jsonl", "results_embeddings_neural.jsonl")
            for l in open(os.path.join(folder, f))]
    F, C = {}, {}
    for r in rows:
        F.setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]
        if r.get("coverage") is not None:
            C.setdefault(r["method"], []).append(r["coverage"])
    R = max(C["Shared-MVK"])            # number of contrast directions, q - 1 (the shared model covers all)
    C = {m: [100.0 * c / R for c in v] for m, v in C.items()}   # coverage as % of the contrast space
    return F, C


def main(folders):
    res = {f: load(f) for f in folders}
    for f, (F, C) in res.items():
        print(f"\n== {LABEL.get(f, f)}")
        for m, name in KERNEL + NEURAL:
            v = np.array(list(F[m].values()))
            cov = f"{np.mean(C[m]):5.1f}% [{min(C[m]):.0f}-{max(C[m]):.0f}]" if m in C else ""
            print(f"  {name:14s} n={len(v):2d}  F1 {v.mean():6.2f} (sd {v.std(ddof=1):4.2f})  cov {cov}")
        print("  paired comparisons (difference in points, splits better/worse, corrected p):")
        for a, b in PAIRS:
            s = sorted(set(F[a]) & set(F[b])); d = np.array([F[a][i] - F[b][i] for i in s])
            m, p = nb_p(d)
            print(f"    {a:12s} - {b:12s} {m:+6.2f}  {int((d > 0).sum())}/{int((d < 0).sum())}  p={p:.3g}")
    # LaTeX table
    hdr = " & ".join(rf"\multicolumn{{2}}{{c}}{{{LABEL.get(f, f)}}}" for f in folders)
    cm = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(folders)))
    L = [r"\begin{table}[pos=t]", r"\centering",
         r"\caption{Kernel models on deep embeddings of natural images: CIFAR-100 images embedded by four ImageNet-pretrained networks "
         r"(ResNet-50, ConvNeXt-Tiny, Swin-T, ViT-B/16; one RBF kernel per network), 2000 images per split (1400 for training), ten splits. "
         r"Mean macro-F1 (\%) with standard deviation over splits and mean coverage (\%) of the contrast space by the low-rank operators. "
         r"The multi-branch networks on the same embeddings are compared in Table~\ref{tab:ext}.}",
         r"\label{tab:emb}", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l" + "rr" * len(folders) + "}", r"\toprule", " & " + hdr + r" \\", cm,
         "Method" + " & Macro-F1 & Cov." * len(folders) + r" \\", r"\midrule"]
    for block in (KERNEL,):   # the networks are reported in Table tab:ext (analyze_ext.py)
        best = {f: max(np.mean(list(res[f][0][m].values())) for m, _ in block) for f in folders}
        for m, name in block:
            cells = []
            for f in folders:
                F, C = res[f]; v = np.array(list(F[m].values()))
                s = f"{v.mean():.2f} ({v.std(ddof=1):.2f})"
                if np.isclose(v.mean(), best[f]):
                    s = rf"\textbf{{{v.mean():.2f}}} ({v.std(ddof=1):.2f})"
                cells += [s, f"{np.mean(C[m]):.0f}" if m in C else "--"]
            L.append(name + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open("tabEmb.tex", "w").write("\n".join(L) + "\n")
    print("\nwrote tabEmb.tex")


if __name__ == "__main__":
    main(sys.argv[1:])
