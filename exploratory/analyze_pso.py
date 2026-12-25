"""Analysis of results_pso_[AB].jsonl: test macro-F1 and inner-CV objective per search method;
PSO-MKL against each comparator (corrected resampled t-test per dataset, Holm over datasets,
Wilcoxon over the twelve dataset means); RBF-SVC from the main results on the same splits."""
import glob, json, numpy as np, pandas as pd
from scipy import stats
from analyze_new import nb_p, holm, ORDER

rows = []
for f in sorted(glob.glob("results_pso_[AB].jsonl")) + sorted(glob.glob("results_ba_[AB].jsonl")):
    for l in open(f):
        r = json.loads(l)
        for m, v in r["res"].items():
            rows.append(dict(dataset=r["dataset"], split=r["split"], method=m, f1=100 * v["f1"], cv=100 * v["cv"],
                             b_rbf=v["beta"][0], b_lin=v["beta"][1], b_poly=v["beta"][2]))
R = pd.DataFrame(rows)
O = pd.DataFrame([json.loads(l) for f in ("results_uci.jsonl", "results_real.jsonl") for l in open(f)])
O = O[(O.split < 10) & (O.method == "RBF-SVC")][["dataset", "split", "method", "f1"]]; O["f1"] *= 100
A = pd.concat([R[["dataset", "split", "method", "f1"]], O])
P = A.pivot_table(index=["dataset", "split"], columns="method", values="f1")
M = ["RBF-SVC", "Avg-MKL", "Grid-MKL", "RS-MKL", "PSO-MKL", "BA-MKL"]

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print("splits:", P.groupby("dataset").size().reindex(ORDER).tolist())
    T = P.groupby("dataset")[M].mean().reindex(ORDER)
    print(T.round(2).to_string()); print("MEAN", T.mean().round(2).to_dict())
    CV = R.pivot_table(index="dataset", columns="method", values="cv").reindex(ORDER)[M[1:]]
    print("\ninner-CV objective (macro-F1 %)\n", CV.round(2).to_string()); print("MEAN", CV.mean().round(2).to_dict())
    print("\noptimism (CV - test):", (CV - T[M[1:]]).mean().round(2).to_dict())
    for a, b in [("BA-MKL", x) for x in M[:-1]] + [("PSO-MKL", x) for x in M[:-2]]:
        ms, ps = [], []
        for ds in ORDER:
            m, p, _ = nb_p((P.loc[ds, a] - P.loc[ds, b]).values); ms.append(m); ps.append(p)
        ms = np.array(ms); adj = holm(ps)
        print(f"{a} - {b}: {ms.mean():+.2f}  W/L {(ms>0).sum()}/{(ms<0).sum()}  Holm sig +{((adj<.05)&(ms>0)).sum()} -{((adj<.05)&(ms<0)).sum()}  Wilcoxon p {stats.wilcoxon(ms).pvalue:.3f}")
    W = R[R.method == "BA-MKL"].groupby("dataset")[["b_rbf", "b_lin", "b_poly"]].mean().reindex(ORDER)
    print("\nBA kernel weights\n", W.round(2).to_string())
    T.to_csv("pso_summary.csv")
