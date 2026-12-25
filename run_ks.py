"""Base-kernel study: the main protocol (run.run: same splits, inner CV and C grids) with two new
kernel sets for the eleven single-view datasets (Digits-MV keeps its three per-view RBF kernels).

  MS : multi-scale RBF, gamma in {0.25, 1, 4} / d   (the gamma grid of RBF-SVC)
  FG : one RBF per feature group (gamma = 1 / group size); three groups from average-linkage
       hierarchical clustering of the features on 1 - |correlation| (label-free, all observations)

  python run_ks.py <MS|FG> <uci_root> <dataset> ...      (SUF env var sets the output suffix)
"""
import sys, os
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from run import run
from run_new import get_data

METHODS = ["AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "Indep-LR", "DCLR-J"]


def spec_ms(X):
    d = X.shape[1]
    return [("rbf", g / d, None) for g in (0.25, 1.0, 4.0)]


def groups(X, G=3):
    R = np.corrcoef(X, rowvar=False)
    D = np.clip(1 - np.abs(np.nan_to_num(R)), 0, None); np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), G, "maxclust")
    return [np.flatnonzero(lab == g) for g in np.unique(lab)]


def spec_fg(X):
    return [("rbf", 1.0 / len(v), v) for v in groups(X)]


if __name__ == "__main__":
    opt, root = sys.argv[1], sys.argv[2]
    for nm in sys.argv[3:]:
        X, y, spec, max_n, nyst = get_data(nm, root)
        if nm == "Digits-MV":
            continue
        sp = spec_ms(X) if opt == "MS" else spec_fg(X)
        if opt == "FG":
            print(nm, "groups", [len(s[2]) for s in sp], flush=True)
        run(nm, X, y, sp, n_splits=10, nyst=nyst, methods=METHODS,
            out=f"results_ks_{opt}{os.environ.get('SUF', '')}.jsonl", seed0=0, max_n=max_n)
