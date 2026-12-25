"""Writes tabCovSens.tex from uci_all/cov_sens.json (cov_sens.py)."""
import json
R = json.load(open("uci_all/cov_sens.json"))
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Sensitivity of the coverage measure for independently built kernel operators: coverage (\% of the $q-1$ contrast directions) at singular-value thresholds 0.3, 0.5 (used in the paper) and 0.7, and the threshold-free effective coverage $\exp(H(\mathbf{p}))/(q-1)$ with $p_i=s_i^2/\sum_js_j^2$. Means over the ten outer splits. Random complementary, DCLR and DCLR-J bases had 100\% under every measure on every dataset.}",
     r"\label{tab:cov_sens}", r"\small", r"\begin{tabular}{lrrrr}", r"\toprule",
     r"Data & $\tau=0.3$ & $\tau=0.5$ & $\tau=0.7$ & Effective \\", r"\midrule"]
for n, r in R.items():
    lab = {"CIFAR100": "CIFAR-100 (100 classes)", "CIFAR20": "CIFAR-100 (20 superclasses)"}.get(n, n)
    i = r["Indep-LR"]
    L.append(f"{lab} & {100*i['cov0.3']:.1f} & {100*i['cov0.5']:.1f} & {100*i['cov0.7']:.1f} & {100*i['eff']:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tabCovSens.tex", "w").write("\n".join(L) + "\n")
