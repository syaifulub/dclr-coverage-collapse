"""Main-text table of all multi-branch networks (tabNetMain.tex): mean macro-F1 (sd over splits) on the twelve
benchmarks (mean over datasets; uci_all/, run_orth.py), the CIFAR-100 embeddings with 100 and 20 classes (emb_ext/,
ogm/; 20 splits), Caltech101 (20 splits) and NUS-WIDE-Object (ten splits) (mv_ext/, ogm/). The detailed tables
(coverage, per-dataset results, statistics) are in the supplement."""
import json, glob
import numpy as np

ORDER = ["N-Indep", "N-IndepB", "N-DCLR-Sep", "N-SharedSep", "N-Joint", "N-Orth", "N-Rand", "N-COS", "N-DCLR", "N-Shared",
         "N-ModDrop", "N-GBlend", "N-OGM"]
SEP = {"N-SharedSep", "N-Shared"}                     # a rule after these rows


def splitwise(files):
    F = {}
    for f in files:
        for r in map(json.loads, open(f)):
            F.setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]
    return F


cols = {}
U = {}
for f in glob.glob("uci_all/uci_all_[AB].jsonl") + ["uci_all/uci_orth.jsonl"]:
    for r in map(json.loads, open(f)):
        U.setdefault(r["method"], {}).setdefault(r["dataset"], []).append(100 * r["f1"])
cols["uci"] = {m: (np.mean([np.mean(v) for v in d.values()]), None) for m, d in U.items() if len(d) == 12}
for t in ("fine", "coarse"):
    F = splitwise([f"emb_ext/ext_{t}.jsonl", f"emb_ext/orth_{t}.jsonl", f"ogm/ogm_{t}.jsonl"])
    cols[t] = {m: (np.mean(list(v.values())), np.std(list(v.values()), ddof=1)) for m, v in F.items()}
for t in ("caltech", "nus"):
    F = splitwise(glob.glob(f"mv_ext/ext_{t}_[AB].jsonl") + glob.glob(f"mv_ext/orth_{t}_[AB].jsonl") + glob.glob(f"ogm/ogm_{t}_[AB].jsonl"))
    cols[t] = {m: (np.mean(list(v.values())), np.std(list(v.values()), ddof=1)) for m, v in F.items()}
C = ["uci", "fine", "coarse", "caltech", "nus"]
best = {c: max(v[0] for v in cols[c].values()) for c in C}
L = [r"\begin{table}[pos=t]", r"\centering",
     r"\caption{Mean macro-F1 (\%) of the multi-branch networks of Table~\ref{tab:variants}, with the standard deviation over splits in parentheses: twelve benchmarks (mean over datasets; ten splits each), CIFAR-100 embeddings with 100 and 20 classes (20 splits), Caltech101 (20 splits) and NUS-WIDE-Object (ten splits). Bold: best network per column; --: not run. Coverage and per-dataset results are given in Supplementary Tables~\ref{tab:neural}, \ref{tab:ext} and~\ref{tab:mv}.}",
     r"\label{tab:net_main}", r"\small", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{lrrrrr}", r"\toprule",
     r" & Benchmarks & \multicolumn{2}{c}{CIFAR-100 embeddings} & Caltech101 & NUS-WIDE \\", r"\cmidrule(lr){3-4}",
     r"Network & (12 datasets) & 100 classes & 20 classes & (102 classes) & (31 classes) \\", r"\midrule"]
for m in ORDER:
    cells = []
    for c in C:
        if m not in cols[c]:
            cells.append("--"); continue
        mu, sd = cols[c][m]; s = f"{mu:.2f}" if sd is None else f"{mu:.2f} ({sd:.2f})"
        cells.append(rf"\textbf{{{mu:.2f}}}" + ("" if sd is None else f" ({sd:.2f})") if np.isclose(mu, best[c]) else s)
    L.append(f"{m} & " + " & ".join(cells) + r" \\")
    if m in ("N-SharedSep", "N-Shared"):
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tabNetMain.tex", "w").write("\n".join(L) + "\n")
for m in ORDER:
    print(f"{m:12s}", "  ".join("--" if m not in cols[c] else f"{cols[c][m][0]:6.2f}" for c in C))
