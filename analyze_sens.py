"""Sensitivity of the main network comparisons to hidden width and training length (run_sens.py).

For each data set and setting: mean macro-F1 of N-DCLR, N-Shared and N-SharedSep, and the paired differences
N-DCLR - N-Joint, N-DCLR - N-Shared and N-SharedSep - N-Shared with 95% corrected resampled t intervals over the
splits. The reference setting (width 64, 300 epochs; mean of three seeds) is read from emb_ext/ and mv_ext/ on the
same splits.

  python analyze_sens.py            (writes tabSens.tex and sens_summary.json)
"""
import glob, json
import numpy as np
from stats import corrected_t

DATA = [("CIFAR-100 (100 classes)", "sens/sens_fine.jsonl", ["emb_ext/ext_fine.jsonl"]),
        ("Caltech101 (102 classes)", "sens/sens_caltech.jsonl", sorted(glob.glob("mv_ext/ext_caltech_[AB].jsonl")))]
SETTINGS = [(32, 300), (64, 150), (64, 300), (64, 600), (128, 300)]
PAIRS = [("N-DCLR", "N-Joint"), ("N-DCLR", "N-Shared"), ("N-SharedSep", "N-Shared")]
SHOW = ["N-DCLR", "N-Shared", "N-SharedSep"]


def load(sens, ref):
    F = {}   # (H, epochs) -> method -> split -> f1 (%)
    for r in map(json.loads, open(sens)):
        F.setdefault((r["H"], r["epochs"]), {}).setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]
    splits = sorted(set.intersection(*[set(d) for s in F.values() for d in s.values()]))
    for f in ref:
        for r in map(json.loads, open(f)):
            if r["split"] in splits:
                F.setdefault((64, 300), {}).setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]
    return F, splits


def main():
    rows, out = [], {}
    for name, sens, ref in DATA:
        F, splits = load(sens, ref)
        out[name] = {"splits": len(splits)}
        rows.append(r"\multicolumn{10}{l}{\emph{%s}, %d splits} \\" % (name, len(splits)))
        for H, ep in SETTINGS:
            m = F[(H, ep)]
            vec = lambda k: np.array([m[k][s] for s in splits])
            cells = [f"{vec(k).mean():.2f}" for k in SHOW]
            res = {}
            for a, b in PAIRS:
                d, (lo, hi), _, p = corrected_t(vec(a) - vec(b))
                res[f"{a}-{b}"] = dict(mean=d, lo=lo, hi=hi, p=p, wins=int((vec(a) > vec(b)).sum()))
                cells.append(f"${d:+.2f}$ [{lo:+.1f}, {hi:+.1f}]")
            out[name][f"H{H}_ep{ep}"] = dict(means={k: float(vec(k).mean()) for k in SHOW}, diffs=res)
            ref_mark = r"$^{\dagger}$" if (H, ep) == (64, 300) else ""
            rows.append(f"{H} & {ep}{ref_mark} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    rows.pop()
    tab = r"""\begin{table*}[t]
\centering
\caption{Sensitivity of the main network comparisons to the hidden width and the training length, on the first ten splits of the CIFAR-100 embeddings and of Caltech101 (one seed per split; $^{\dagger}$reference setting of Table~\ref{tab:net_main}, mean of three seeds). Mean macro-F1 (\%%) and mean paired differences (points) with 95\%% corrected resampled $t$ intervals.}
\label{tab:sens}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{rrrrrrrr}
\toprule
Width & Epochs & N-DCLR & N-Shared & N-SharedSep & DCLR$-$Joint & DCLR$-$Shared & SharedSep$-$Shared \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % "\n".join(rows).replace(r"\multicolumn{10}", r"\multicolumn{8}")
    open("tabSens.tex", "w").write(tab)
    json.dump(out, open("sens_summary.json", "w"), indent=1)
    print(tab)


if __name__ == "__main__":
    main()
