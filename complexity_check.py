"""Monte Carlo check of Theorem (complexity is set by the ranks): empirical multi-output Rademacher
complexity of the shared, independent and DCLR-J output bases on the training set of the first outer
split of nine real datasets (Gram matrices scaled to mean diagonal one, beta_m = 1/M, 300 draws).
Reports E||S|| / Gamma_U for each basis and the ratios DCLR-J/shared and independent/DCLR-J.
Writes complexity_check.csv."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from dclr import discriminative_matrices, output_bases, ranks_even
from run_imp import bases
from run import make_feats
from run_new import get_data, splits

rng = np.random.default_rng(0)
out = []
for name in ["Wine", "Glass", "Vehicle", "Vowel", "Segment", "Satimage", "Pendigits", "Letter", "Digits-MV"]:
    X, y, spec, max_n, nyst = get_data(name, "uci_8_datasets")
    q = int(y.max() + 1); tr, te = next(iter(splits(y, max_n)))
    Xtr = StandardScaler().fit_transform(X[tr]); ytr = y[tr]; n = len(ytr)
    Z = [f.transform(Xtr) for f in make_feats(spec, Xtr, nyst, 0)]
    G = [z @ z.T for z in Z]; G = [g / np.mean(np.diag(g)) for g in G]
    M = len(G); beta = np.full(M, 1 / M)
    Cs = discriminative_matrices(Z, ytr, q); r = ranks_even(q, M)
    B = {"shared": output_bases(Cs, q, "shared", r)[0], "independent": output_bases(Cs, q, "independent", r)[0],
         "DCLR-J": bases(Z, ytr, q, "joint")}
    row = dict(dataset=name, M=M, n=n)
    for k, Us in B.items():
        vals = [np.sqrt(sum(b * np.trace(U.T @ E.T @ g @ E @ U) for b, g, U in zip(beta, G, Us) if U.shape[1]))
                for E in (rng.choice([-1.0, 1.0], size=(n, q)) for _ in range(300))]
        gam = np.sqrt(sum(b * U.shape[1] * np.trace(g) for b, g, U in zip(beta, G, Us)))
        row[f"ES_{k}"] = np.mean(vals); row[f"Gamma_{k}"] = gam; row[f"ratio_to_Gamma_{k}"] = np.mean(vals) / gam
    row["DCLRJ_over_shared"] = row["ES_DCLR-J"] / row["ES_shared"]; row["indep_over_DCLRJ"] = row["ES_independent"] / row["ES_DCLR-J"]
    out.append(row)
D = pd.DataFrame(out); D.to_csv("complexity_check.csv", index=False)
print(D[["dataset", "DCLRJ_over_shared", "indep_over_DCLRJ", "ratio_to_Gamma_shared", "ratio_to_Gamma_independent", "ratio_to_Gamma_DCLR-J"]].round(4).to_string())
