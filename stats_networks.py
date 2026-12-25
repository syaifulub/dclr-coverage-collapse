"""Statistical analysis of the network comparisons, with the procedures used for the kernel models
(Section 4.5): Holm adjustment within each pre-specified family, 95% confidence intervals, and equivalence
within +/-1 macro-F1 point.

Within a task (embeddings, ten paired splits): corrected resampled t-test, corrected 95% CI, TOST equivalence
(two one-sided corrected t-tests, margin 1 point), Bayesian correlated t-test (P(A better), P(ROPE), P(B better)).
Across the twelve benchmarks (dataset means): Wilcoxon signed-rank with Holm, t-based 95% CI of the mean
difference, Bayesian signed-rank test with ROPE +/-1 point.

  python stats_networks.py            (run from the repository root; writes tabNetStats.tex and net_stats.json)
"""
import json, glob
import numpy as np
from scipy import stats
from stats import corrected_t, tost, bayes_corr_t, holm, bayes_signed_rank

DATASETS = ["Iris", "Wine", "Digits", "Digits-MV", "Glass", "Vehicle", "Vowel", "Yeast", "Segment", "Satimage", "Pendigits", "Letter"]
UCI_PAIRS = [("N-DCLR", "N-Indep"), ("N-DCLR", "N-IndepB"), ("N-DCLR", "N-Joint"), ("N-DCLR", "N-Shared"), ("N-Shared", "N-Joint"),
             ("N-COS", "N-Joint"), ("N-COS", "N-DCLR"), ("N-COS", "N-Shared"), ("N-Rand", "N-DCLR"),
             ("N-Orth", "N-Joint"), ("N-DCLR", "N-Orth")]
# Embeddings: two families, one per research question (Section 4.5): output heads under joint training, and
# training strategy. Holm adjustment within each family.
HEAD_PAIRS = [("N-DCLR", "N-Joint"), ("N-COS", "N-Joint"), ("N-Orth", "N-Joint"), ("N-DCLR", "N-Orth"), ("N-COS", "N-Orth"),
              ("N-COS", "N-Rand"), ("N-DCLR", "N-COS"), ("N-DCLR", "N-Shared")]
TRAIN_PAIRS = [("N-SharedSep", "N-Shared"), ("N-ModDrop", "N-Shared"), ("N-GBlend", "N-Shared"), ("N-SharedSep", "N-ModDrop"),
               ("N-SharedSep", "N-GBlend"), ("N-DCLR-Sep", "N-ModDrop"), ("N-DCLR-Sep", "N-GBlend"), ("N-DCLR-Sep", "N-SharedSep"),
               ("N-OGM", "N-Shared"), ("N-SharedSep", "N-OGM"), ("N-DCLR-Sep", "N-OGM")]
EXT_PAIRS = HEAD_PAIRS + TRAIN_PAIRS
TUNED_PAIRS = [("N-SharedSep", "N-Shared"), ("N-DCLR", "N-Joint"), ("N-DCLR", "N-Shared"), ("N-SharedSep", "N-Indep"),
               ("N-DCLR-Sep", "N-Indep"), ("N-DCLR-Sep", "N-SharedSep"), ("N-SharedSep", "RBF-SVC"), ("N-DCLR-Sep", "RBF-SVC")]


def load_splits(files, key=None):
    F = {}
    for f in files:
        for r in map(json.loads, open(f)):
            k = (r["dataset"], r["method"]) if key == "dataset" else r["method"]
            F.setdefault(k, {})[r["split"]] = 100 * r["f1"]
    return F


def within(F, pairs):
    rows = []
    for a, b in pairs:
        S = sorted(set(F[a]) & set(F[b])); d = np.array([F[a][s] - F[b][s] for s in S])
        m, ci, _, p = corrected_t(d); pb = bayes_corr_t(d)
        rows.append(dict(a=a, b=b, mean=m, lo=ci[0], hi=ci[1], p=p, p_tost=tost(d), bayes=pb,
                         wins=int((d > 0).sum()), losses=int((d < 0).sum()), n=len(d)))
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
    return rows


def across(F, pairs):
    rows = []
    for a, b in pairs:
        z = np.array([np.mean(list(F[(d, a)].values())) - np.mean(list(F[(d, b)].values())) for d in DATASETS])
        W = stats.wilcoxon(z, zero_method="zsplit").pvalue if np.any(z != 0) else 1.0
        h = stats.t.ppf(0.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
        rows.append(dict(a=a, b=b, mean=z.mean(), lo=z.mean() - h, hi=z.mean() + h, p=W, bayes=bayes_signed_rank(z),
                         wins=int((z > 0).sum()), losses=int((z < 0).sum()), n=len(z), p_tost=None))
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
    return rows


def show(title, rows):
    print(f"\n== {title}")
    for r in rows:
        print(f"  {r['a']:12s} - {r['b']:12s} {r['mean']:+6.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]  {r['wins']}/{r['losses']}  "
              f"p={r['p']:.3g}  pHolm={r['p_holm']:.3g}  " + (f"pTOST={r['p_tost']:.3g}  " if r['p_tost'] is not None else "")
              + "P(A>B, rope, B>A)=" + ", ".join(f"{x:.2f}" for x in r["bayes"]))


def fmt_p(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def main():
    out = {}
    U = load_splits(glob.glob("uci_all/uci_all_[AB].jsonl") + ["uci_all/uci_orth.jsonl"], key="dataset")
    out["uci"] = across(U, UCI_PAIRS); show("twelve benchmarks (Table 5 and S20 runs)", out["uci"])
    for t in ("fine", "coarse"):
        E = load_splits([f"emb_ext/ext_{t}.jsonl", f"emb_ext/orth_{t}.jsonl", f"ogm/ogm_{t}.jsonl"])
        out[f"head_{t}"] = within(E, HEAD_PAIRS); show(f"embeddings, {t}, output heads (Table 6)", out[f"head_{t}"])
        out[f"train_{t}"] = within(E, TRAIN_PAIRS); show(f"embeddings, {t}, training strategy (Table 6)", out[f"train_{t}"])
        one = within(E, EXT_PAIRS)                          # sensitivity: one family of 19 per task
        print("  one family of 19: significant after Holm:", [f"{r['a']}-{r['b']}" for r in one if r["p_holm"] < 0.05])
        Tn = load_splits([f"emb_tuned/tuned_{t}.jsonl"])
        for r in map(json.loads, open(f"emb_{t}/results_embeddings.jsonl")):
            if r["method"] == "RBF-SVC":
                Tn.setdefault("RBF-SVC", {})[r["split"]] = 100 * r["f1"]
        out[f"tuned_{t}"] = within(Tn, TUNED_PAIRS); show(f"embeddings, {t}, tuned networks (Table S17)", out[f"tuned_{t}"])
    json.dump(out, open("net_stats.json", "w"), indent=1, default=float)
    L = [r"\begin{longtable}{lrrrrr}",
         r"\caption{Statistical analysis of the network comparisons. Difference in macro-F1 points (A $-$ B) with 95\% confidence interval, Holm-adjusted $p$-value within each family (Wilcoxon signed-rank across the twelve benchmarks; corrected resampled $t$-test over the 20 splits of the embeddings with fixed settings and the ten with tuned training), $p$-value of the equivalence test within $\pm1$ point (TOST; embeddings only), and the posterior probability that the difference lies within $\pm1$ point (Bayesian signed-rank test across benchmarks, Bayesian correlated $t$-test on the embeddings).}\label{tab:net_stats}\\",
         r"\toprule", r"Comparison (A $-$ B) & Diff. & 95\% CI & $p_{\mathrm{Holm}}$ & $p_{\mathrm{TOST}}$ & $P(\mathrm{ROPE})$ \\", r"\midrule\endfirsthead",
         r"\toprule Comparison (A $-$ B) & Diff. & 95\% CI & $p_{\mathrm{Holm}}$ & $p_{\mathrm{TOST}}$ & $P(\mathrm{ROPE})$ \\ \midrule\endhead"]
    titles = [("uci", "Twelve benchmarks (Table~\\ref{tab:neural}, Table~\\ref{tab:uci_cos})"),
              ("head_fine", "Embeddings, 100 classes, output heads (Table~\\ref{tab:ext})"),
              ("train_fine", "Embeddings, 100 classes, training strategy (Table~\\ref{tab:ext})"),
              ("head_coarse", "Embeddings, 20 superclasses, output heads (Table~\\ref{tab:ext})"),
              ("train_coarse", "Embeddings, 20 superclasses, training strategy (Table~\\ref{tab:ext})"),
              ("tuned_fine", "Embeddings, 100 classes, tuned networks (Table~\\ref{tab:emb_tuned})"),
              ("tuned_coarse", "Embeddings, 20 superclasses, tuned networks (Table~\\ref{tab:emb_tuned})")]
    for k, title in titles:
        L.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\")
        for r in out[k]:
            L.append(f"{r['a']} $-$ {r['b']} & {r['mean']:+.2f} & [{r['lo']:+.2f}, {r['hi']:+.2f}] & {fmt_p(r['p_holm'])} & "
                     + ("--" if r["p_tost"] is None else fmt_p(r["p_tost"])) + f" & {r['bayes'][1]:.2f} \\\\")
        L.append(r"\midrule" if k != "tuned_coarse" else r"\bottomrule")
    L.append(r"\end{longtable}")
    open("tabNetStats.tex", "w").write("\n".join(L) + "\n")
    print("\nwrote tabNetStats.tex")


if __name__ == "__main__":
    main()
