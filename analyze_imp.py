"""Analysis of the improvement study: macro-F1 per dataset and method, for the MS and MSL kernel sets,
with RBF-SVC (main results) and the MS baselines from results_ks_MS.jsonl on the same splits.
Paired comparisons: corrected resampled t-test per dataset, Holm over datasets, Wilcoxon over datasets."""
import glob, json, numpy as np, pandas as pd
from scipy import stats
from analyze_new import nb_p, holm, ORDER

def load(pat):
    return pd.DataFrame([json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)])

O = load("results_uci.jsonl"); O = pd.concat([O, load("results_real.jsonl")]); O = O[O.split < 10]
rbf = O[O.method == "RBF-SVC"][["dataset", "split", "method", "f1"]]
orig = O[O.method.isin(["AvgMKL-SVC", "DCLR-J"])][["dataset", "split", "method", "f1"]].copy()
orig["method"] = orig.method + " (orig)"
KS = load("results_ks_MS.jsonl")
dmv = O[(O.dataset == "Digits-MV") & O.method.isin(["AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "DCLR-J"])]
KS = pd.concat([KS, dmv])[["dataset", "split", "method", "f1"]]
I = load("results_imp_*_[AB].jsonl")


def table(kset):
    if kset == "MS":
        D = pd.concat([KS, I[I.kset == "MS"][["dataset", "split", "method", "f1"]]])
    else:
        new = I[I.kset == "MSL"][["dataset", "split", "method", "f1"]]
        dmv_new = I[(I.kset == "MS") & (I.dataset == "Digits-MV")][["dataset", "split", "method", "f1"]]
        D = pd.concat([new, dmv_new, dmv[["dataset", "split", "method", "f1"]]])
    D = pd.concat([D, rbf, orig])
    P = D.pivot_table(index=["dataset", "split"], columns="method", values="f1") * 100
    return P


def comp(P, a, b):
    ms, ps = [], []
    for ds in ORDER:
        m, p, _ = nb_p((P.loc[ds, a] - P.loc[ds, b]).values); ms.append(m); ps.append(p)
    ms = np.array(ms); adj = holm(ps)
    return ms.mean(), int((ms > 0).sum()), int((ms < 0).sum()), int(((adj < .05) & (ms > 0)).sum()), int(((adj < .05) & (ms < 0)).sum()), stats.wilcoxon(ms).pvalue


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    cols = ["RBF-SVC", "AvgMKL-SVC (orig)", "AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "DCLR-J (orig)", "DCLR-J", "DCLR-AJ", "DCLR-J-OvO"]
    for k in ("MS", "MSL"):
        P = table(k)
        print(f"\n===== {k}  splits/dataset {P.groupby('dataset').size().reindex(ORDER).tolist()}")
        T = P.groupby("dataset")[cols].mean().reindex(ORDER)
        print(T.round(2).to_string()); print("MEAN", T.mean().round(2).to_dict())
        for a, b in [("DCLR-J-OvO", "RBF-SVC"), ("DCLR-J-OvO", "AvgMKL-SVC"), ("DCLR-J-OvO", "AvgMKL-SVC (orig)"), ("DCLR-J-OvO", "AlignMKL-SVC"),
                     ("DCLR-J-OvO", "DCLR-J"), ("DCLR-J-OvO", "DCLR-J (orig)"), ("DCLR-AJ", "DCLR-J"), ("DCLR-J", "DCLR-J (orig)"), ("AvgMKL-SVC", "RBF-SVC")]:
            m, w, l, sw, sl, pw = comp(P, a, b)
            print(f"  {a:12s} - {b:18s}: {m:+.2f}  W/L {w}/{l}  Holm sig +{sw} -{sl}  Wilcoxon p {pw:.3f}")
        T.to_csv(f"imp_summary_{k}.csv")
