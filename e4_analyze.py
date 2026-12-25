import glob, json, numpy as np, pandas as pd
from analyze_new import eff_table

rows = []
for fn in sorted(glob.glob("results_e4_*.jsonl")):
    rows += [json.loads(l) for l in open(fn)]
D = pd.DataFrame(rows); D["total"] = D.n_store + D.n_coef
E = eff_table(); svc = E[E.method == "RBF-SVC"].groupby("dataset", observed=True)[["f1", "total", "t_fit", "t_pred", "n_coef"]].mean()
full = E[E.method == "DCLR-J"].groupby("dataset", observed=True)[["f1", "total"]].mean()   # original (400 landmarks per kernel, unshared)
G = D.groupby(["dataset", "method", "L"])[["f1", "total", "n_coef", "t_fit", "t_pred", "n_te"]].mean().reset_index()
G["f1_svc"] = G.dataset.map(svc.f1); G["tot_svc"] = G.dataset.map(svc.total)
G["gap"] = 100 * (G.f1 - G.f1_svc); G["size_ratio"] = G.total / G.tot_svc
G["fit_ratio"] = G.t_fit / G.dataset.map(svc.t_fit)
G.to_csv("e4_summary.csv", index=False)
J = G[G.method == "DCLR-J"]; S = G[G.method == "Shared-MVK"]
pd.set_option("display.width", 200)
print("DCLR-J: per-L means over datasets that have that L")
agg = J.groupby("L").agg(n_ds=("dataset", "nunique"), gap=("gap", "mean"), size_gm=("size_ratio", lambda x: np.exp(np.log(x).mean())),
                         fit_gm=("fit_ratio", lambda x: np.exp(np.log(x).mean())))
print(agg.round(2))
print("\nsize ratio (total stored / RBF-SVC) and F1 gap (points) per dataset, DCLR-J:")
print(J.pivot(index="dataset", columns="L", values="size_ratio").round(2))
print(J.pivot(index="dataset", columns="L", values="gap").round(2))
print("\nF1 of DCLR-J at each L minus DCLR-J at L=400 (same shared landmarks):")
p = J.pivot(index="dataset", columns="L", values="f1") * 100
print((p.sub(p[400], axis=0)).round(2))
print("\nDCLR-J minus Shared at each L (points), mean over datasets:")
ps = S.pivot(index="dataset", columns="L", values="f1") * 100
print((p - ps).mean().round(2))
# datasets where some L gives smaller or equal total storage than RBF-SVC and gap > -1
for L in sorted(J.L.unique()):
    z = J[J.L == L]
    print(L, "datasets with size<=1x SVC:", list(z[z.size_ratio <= 1].dataset), "; of these gap>-1:", list(z[(z.size_ratio <= 1) & (z.gap > -1)].dataset))
print("\noriginal DCLR-J (unshared, L=400) total ratio vs SVC geo-mean:", round(float(np.exp(np.log(full.total / svc.total).mean())), 1))
