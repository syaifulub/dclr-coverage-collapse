"""Analysis of results_lc*.jsonl: mean macro-F1 per setting, paired differences of DCLR-J
against each comparator (per dataset corrected resampled t-test with Holm adjustment over
datasets; Wilcoxon signed-rank over the 12 dataset means)."""
import glob, json, numpy as np, pandas as pd
from scipy import stats
from analyze_new import nb_p, holm, ORDER

R = pd.DataFrame([json.loads(l) for f in sorted(glob.glob("results_lc_[AB].jsonl")) for l in open(f)])
R["f1"] *= 100
SETS = [(5, 0.0), (10, 0.0), (20, 0.0), (50, 0.0), (50, 0.1), (50, 0.3)]
METH = ["RBF-SVC", "AlignMKL-SVC", "Shared-MVK", "Indep-LR", "DCLR-J"]


def table():
    rows = []
    for k, nz in SETS:
        S = R[(R.k == k) & (R.noise == nz)]
        T = S.pivot_table(index="dataset", columns="method", values="f1").reindex(ORDER)
        row = dict(k=k, noise=nz, n_ds=int(T.dropna().shape[0]))
        row.update({m: T[m].mean() for m in METH})
        for comp in ("RBF-SVC", "AlignMKL-SVC", "Shared-MVK"):
            diffs, ps = [], []
            for ds in ORDER:
                P = S[S.dataset == ds].pivot_table(index="split", columns="method", values="f1")
                dd = (P["DCLR-J"] - P[comp]).values
                m, p, _ = nb_p(dd, n_te_over_n_tr=float(S[S.dataset == ds].n_te.mean() / S[S.dataset == ds].n_tr.mean()))
                diffs.append(m); ps.append(p)
            diffs = np.array(diffs); adj = holm(ps)
            row[f"d_{comp}"] = diffs.mean(); row[f"w_{comp}"] = int((diffs > 0).sum())
            row[f"l_{comp}"] = int((diffs < 0).sum())
            row[f"sigwin_{comp}"] = int(((adj < 0.05) & (diffs > 0)).sum())
            row[f"sigloss_{comp}"] = int(((adj < 0.05) & (diffs < 0)).sum())
            row[f"wil_{comp}"] = stats.wilcoxon(diffs).pvalue
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    T = table(); print(T.round(3).to_string())
    T.to_csv("lc_summary.csv", index=False)
    for k, nz in SETS:
        S = R[(R.k == k) & (R.noise == nz)]
        P = S.pivot_table(index="dataset", columns="method", values="f1").reindex(ORDER)[METH]
        print(f"\nk={k} noise={nz}"); print(P.round(2).to_string())
