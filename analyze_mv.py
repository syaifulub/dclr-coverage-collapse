"""Multi-view image benchmarks (Caltech101-all, 102 classes, 20 splits; NUS-WIDE-Object, 31 classes, 10 splits):
the networks of Table 6 on hand-crafted views (run_emb_ext.py, run_orth.py with the same settings).
Writes tabMV.tex (table of the article) and tabMVStats.tex (supplement), and mv_stats.json.
Statistics as for the embeddings: corrected resampled t-test, 95% interval, Holm within the two families of
stats_networks.py (output heads; training strategy), TOST and Bayesian correlated t-test with a +-1 point ROPE."""
import json, glob
import numpy as np
from analyze_ext import EMB
from stats_networks import within, show, fmt_p, HEAD_PAIRS, TRAIN_PAIRS

SETS = [("caltech", "Caltech101 (102 classes, 6 views)", 20), ("nus", "NUS-WIDE-Object (31 classes, 5 views)", 10)]


def load(tag):
    F, C = {}, {}
    for f in glob.glob(f"mv_ext/ext_{tag}_[AB].jsonl"):
        for r in map(json.loads, open(f)):
            F.setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]; C.setdefault(r["method"], []).append(100 * r["coverage"] / r["R"])
    for f in glob.glob(f"mv_ext/orth_{tag}_[AB].jsonl"):
        for r in map(json.loads, open(f)):
            F.setdefault("N-Orth", {})[r["split"]] = 100 * r["f1"]
            C.setdefault("N-Orth", []).append(100 * np.mean([(np.array(sv) > 0.5).sum() for sv in r["sv"]]) / r["R"])
    for f in glob.glob(f"ogm/ogm_{tag}_[AB].jsonl"):
        for r in map(json.loads, open(f)):
            F.setdefault("N-OGM", {})[r["split"]] = 100 * r["f1"]; C.setdefault("N-OGM", []).append(100.0)
    return F, C


res, stats = {}, {}
for tag, title, ns in SETS:
    F, C = load(tag); res[tag] = (F, C)
    n = {m: len(F[m]) for m in F}; print(f"\n== {title}: splits per method {n}")
    for m, _, _ in EMB:
        v = np.array(list(F[m].values())); print(f"  {m:12s} {v.mean():6.2f} (sd {v.std(ddof=1):4.2f})  cov {np.mean(C[m]):5.1f}")
    stats[f"head_{tag}"] = within(F, HEAD_PAIRS); show(f"{title}, output heads", stats[f"head_{tag}"])
    stats[f"train_{tag}"] = within(F, TRAIN_PAIRS); show(f"{title}, training strategy", stats[f"train_{tag}"])
json.dump(stats, open("mv_stats.json", "w"), indent=1)

L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Output heads and training strategies on two multi-view image benchmarks with hand-crafted views, trained with the code and settings of Table~\ref{tab:ext} (2000 images per split, three seeds; Caltech101: 20 splits, NUS-WIDE-Object: ten). Mean macro-F1 (\%) with standard deviation over splits and coverage (\%) of the contrast space; abbreviations as in Table~\ref{tab:ext}.}",
     r"\label{tab:mv}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lllrrrr}", r"\toprule",
     r" & & & \multicolumn{2}{c}{Caltech101 (102)} & \multicolumn{2}{c}{NUS-WIDE-Obj.\ (31)} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r"Variant & Training & Output heads & Macro-F1 & Cov. & Macro-F1 & Cov. \\", r"\midrule"]
best = {t: max(np.mean(list(res[t][0][m].values())) for m, _, _ in EMB) for t in res}
for i, (m, tr, hd) in enumerate(EMB):
    if i in (3, 9):
        L.append(r"\midrule")
    cells = []
    for t, _, _ in SETS:
        v = np.array(list(res[t][0][m].values())); mu = v.mean()
        cells += [(rf"\textbf{{{mu:.2f}}}" if np.isclose(mu, best[t]) else f"{mu:.2f}") + f" ({v.std(ddof=1):.2f})", f"{np.mean(res[t][1][m]):.0f}"]
    L.append(f"{m} & {tr} & {hd} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tabMV.tex", "w").write("\n".join(L) + "\n")

S = [r"\begin{table}[t]", r"\centering",
     r"\caption{Statistics of the network comparisons on the multi-view image benchmarks (Table~\ref{tab:mv}): difference in macro-F1 points (A $-$ B) with 95\% confidence interval of the corrected resampled $t$-test, number of splits on which A was better/worse, Holm-adjusted $p$-value within the family (output heads; training strategy), TOST $p$-value for equivalence within $\pm1$ point and posterior probability of the $\pm1$-point region of practical equivalence.}",
     r"\label{tab:mv_stats}", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r"Comparison (A $-$ B) & Diff. & 95\% CI & Better & $p_{\mathrm{Holm}}$ & $p_{\mathrm{TOST}}$ & $P(\mathrm{ROPE})$ \\", r"\midrule"]
for t, title, _ in SETS:
    for fam, lab in (("head", "output heads"), ("train", "training strategy")):
        S.append(r"\multicolumn{7}{l}{\emph{" + title.split(" (")[0] + ", " + lab + r"}} \\")
        for r in stats[f"{fam}_{t}"]:
            S.append(f"{r['a']} $-$ {r['b']} & {r['mean']:+.2f} & [{r['lo']:+.2f}, {r['hi']:+.2f}] & {r['wins']}/{r['losses']} & {fmt_p(r['p_holm'])} & {fmt_p(r['p_tost'])} & {r['bayes'][1]:.2f} \\\\")
S += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tabMVStats.tex", "w").write("\n".join(S) + "\n")
print("\nwrote tabMV.tex, tabMVStats.tex, mv_stats.json")
