"""Analysis of results_ks_{MS,FG}.jsonl against the original kernel set (results_uci/real, first ten
splits) and RBF-SVC (kernel-independent, same splits). Digits-MV keeps its original results."""
import json, numpy as np, pandas as pd
from scipy import stats
from analyze_new import nb_p, holm, ORDER

O = pd.DataFrame([json.loads(l) for f in ("results_uci.jsonl", "results_real.jsonl") for l in open(f)])
O = O[O.split < 10]
METH = ["AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "Indep-LR", "DCLR-J"]


def frame(opt):
    if opt == "orig":
        D = O[O.method.isin(METH + ["RBF-SVC"])]
    else:
        N = pd.DataFrame([json.loads(l) for l in open(f"results_ks_{opt}.jsonl")])
        keep = O[(O.dataset == "Digits-MV") & O.method.isin(METH)]
        D = pd.concat([N, keep, O[O.method == "RBF-SVC"]])
    P = D.pivot_table(index=["dataset", "split"], columns="method", values="f1") * 100
    return P, D


def compare(P, a, b):
    ms, ps = [], []
    for ds in ORDER:
        m, p, _ = nb_p((P.loc[ds, a] - P.loc[ds, b]).values); ms.append(m); ps.append(p)
    ms = np.array(ms); adj = holm(ps)
    return dict(diff=ms.mean(), win=int((ms > 0).sum()), loss=int((ms < 0).sum()),
                sigwin=int(((adj < .05) & (ms > 0)).sum()), sigloss=int(((adj < .05) & (ms < 0)).sum()),
                wil=stats.wilcoxon(ms).pvalue if np.any(ms != 0) else 1.0, per=dict(zip(ORDER, ms)))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    out = {}
    for opt in ("orig", "MS", "FG"):
        P, D = frame(opt)
        T = P.groupby("dataset")[["RBF-SVC"] + METH].mean().reindex(ORDER)
        out[opt] = T
        print(f"\n== {opt}  (splits per dataset: {P.groupby('dataset').size().reindex(ORDER).tolist()})")
        print(T.round(2).to_string()); print("MEAN", T.mean().round(2).to_dict())
        for a, b in [("DCLR-J", "RBF-SVC"), ("DCLR-J", "AlignMKL-SVC"), ("DCLR-J", "Shared-MVK"), ("DCLR-J", "Indep-LR"),
                     ("Shared-MVK", "AlignMKL-SVC")]:
            c = compare(P, a, b)
            print(f"  {a} - {b}: {c['diff']:+.2f}  W/L {c['win']}/{c['loss']}  Holm sig +{c['sigwin']} -{c['sigloss']}  Wilcoxon p {c['wil']:.3f}")
        if opt != "orig":
            cov = D[D.method.isin(["Indep-LR", "DCLR-J"])].groupby("method").coverage.mean() if "coverage" in D else None
            print("  mean coverage", None if cov is None else cov.round(2).to_dict())
    for m in METH:
        for opt in ("MS", "FG"):
            d = (out[opt][m] - out["orig"][m])
            print(f"{m}: {opt} - orig mean {d.mean():+.2f}, up on {int((d > 0).sum())}/12")
    pd.concat(out, axis=1).to_csv("ks_summary.csv")
