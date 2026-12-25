"""Depth versus tuning on the CIFAR-100 embeddings (first five outer splits): fixed settings at depth 1 and 2
(run_emb_fixed.py) against tuned depth 2 (run_emb_tuned.py). Writes tabDepthTuning.tex.

  python analyze_depth.py      (run from the repository root)
"""
import json
import numpy as np
from analyze_embeddings import nb_p

TASKS = [("fine", "100 fine classes"), ("coarse", "20 superclasses")]
METHODS = ["N-Indep", "N-DCLR-Sep", "N-SharedSep", "N-Joint", "N-IndepB", "N-DCLR", "N-Shared"]
JOINT = ["N-Joint", "N-IndepB", "N-DCLR", "N-Shared"]


def load(path, splits=range(5)):
    F = {}
    for r in map(json.loads, open(path)):
        if r["split"] in splits:
            F.setdefault(r["method"], {})[r["split"]] = 100 * r["f1"]
    return F


def main():
    rows = []
    for t, lab in TASKS:
        d1 = load(f"emb_tuned/fixed_d1_{t}.jsonl"); d2 = load(f"emb_tuned/fixed_d2_{t}.jsonl"); tu = load(f"emb_tuned/tuned_{t}.jsonl")
        S = sorted(set(d1["N-Shared"]) & set(d2["N-Shared"]) & set(tu["N-Shared"]))
        print(f"\n== {lab} ({len(S)} splits)")
        print(f"  {'method':12s} {'fixed d1':>9s} {'fixed d2':>9s} {'tuned d2':>9s}   depth (d2-d1)          tuning (tuned-fixed d2)")
        for m in METHODS:
            a = np.array([d1[m][s] for s in S]); b = np.array([d2[m][s] for s in S]); c = np.array([tu[m][s] for s in S])
            dm, dp = nb_p(b - a); tm, tp = nb_p(c - b)
            print(f"  {m:12s} {a.mean():9.2f} {b.mean():9.2f} {c.mean():9.2f}   {dm:+6.2f} ({int((b > a).sum())}/{int((b < a).sum())}, p={dp:.3f})   {tm:+6.2f} ({int((c > b).sum())}/{int((c < b).sum())}, p={tp:.3f})")
            rows.append((lab, m, a.mean(), b.mean(), c.mean()))
        for name, F in (("fixed d1", d1), ("fixed d2", d2), ("tuned d2", tu)):
            g = np.array([F["N-SharedSep"][s] - F["N-Shared"][s] for s in S]); gm, gp = nb_p(g)
            print(f"  separate minus joint, full-rank heads, {name}: {gm:+.2f} ({int((g > 0).sum())}/{int((g < 0).sum())}, p={gp:.3g})")
        jd = np.mean([np.mean([d2[m][s] - d1[m][s] for s in S]) for m in JOINT]); jt = np.mean([np.mean([tu[m][s] - d2[m][s] for s in S]) for m in JOINT])
        print(f"  joint variants, mean effect of the second layer {jd:+.2f}, of tuning {jt:+.2f}")
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Depth versus tuning on the CIFAR-100 embeddings, first five outer splits, mean macro-F1 (\%). Fixed: learning rate 0.01, weight decay $10^{-4}$, three seeds; tuned: the protocol of Table~\ref{tab:emb_tuned}.}",
         r"\label{tab:depth_tuning}", r"\small", r"\begin{tabular}{llrrr}", r"\toprule",
         r"Task & Variant & Fixed, depth 1 & Fixed, depth 2 & Tuned, depth 2 \\", r"\midrule"]
    for i, (lab, m, a, b, c) in enumerate(rows):
        if i == len(METHODS):
            L.append(r"\midrule")
        L.append(f"{lab if i % len(METHODS) == 0 else ''} & {m} & {a:.2f} & {b:.2f} & {c:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open("tabDepthTuning.tex", "w").write("\n".join(L) + "\n")
    print("\nwrote tabDepthTuning.tex")


if __name__ == "__main__":
    main()
