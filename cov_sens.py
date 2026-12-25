"""Sensitivity of the coverage measure: for the kernel models, coverage of the union of the output bases at
singular-value thresholds 0.3, 0.5 (the paper's) and 0.7, and a threshold-free effective coverage
    exp(H(p)) / (q - 1),  p_i = s_i^2 / sum_j s_j^2,
the entropy-based effective rank of [Q_1 ... Q_M] relative to the dimension of the contrast space (1 for
complementary bases of total rank q - 1; about 1/M when M bases coincide). Same splits, standardization,
kernels and Nystroem rule as the main protocol; only the bases are computed, no classifier is trained.

  python cov_sens.py <uci_root> <out.json> <dataset> ...     (dataset 'CIFAR100' / 'CIFAR20' for the embeddings)
"""
import os, sys, json
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from dclr import discriminative_matrices, output_bases, ranks_even
from run import make_feats
from run_new import get_data
from run_embeddings import load

MODES = {"Indep-LR": "independent", "Random-CLR": "random", "DCLR": "dclr", "DCLR-J": "joint"}


def measures(Us, q):
    P = np.eye(q) - 1.0 / q
    Q = [np.linalg.qr(P @ U)[0][:, :U.shape[1]] for U in Us if U.shape[1]]
    s = np.linalg.svd(np.hstack(Q), compute_uv=False)
    lam = s ** 2; p = lam[lam > 1e-12] / lam.sum()
    out = {f"cov{t}": float((s > t).sum() / (q - 1)) for t in (0.3, 0.5, 0.7)}
    out["eff"] = float(np.exp(-(p * np.log(p)).sum()) / (q - 1))
    return out


def data(name, root):
    if name in ("CIFAR100", "CIFAR20"):
        X, y, cols, _ = load(f"{os.environ.get('EMB_DIR', '.')}/{'cifar100_emb' if name == 'CIFAR100' else 'cifar20_emb'}")
        return X, y, [("rbf", 1.0 / len(c), c) for c in cols], 2000, 400
    X, y, spec, max_n, nyst = get_data(name, root)
    return X, y, spec, max_n, nyst


def main(root, outp, names):
    res = {}
    for name in names:
        X, y, spec, max_n, nyst = data(name, root); q = int(y.max() + 1)
        if max_n is not None and len(y) > max_n:
            n_tr = int(round(0.7 * max_n))
            sss = StratifiedShuffleSplit(n_splits=10, train_size=n_tr, test_size=max_n - n_tr, random_state=0)
        else:
            sss = StratifiedShuffleSplit(n_splits=10, test_size=0.3, random_state=0)
        rows = {m: [] for m in MODES}
        for s, (tr, te) in enumerate(sss.split(X, y)):
            Xtr = StandardScaler().fit(X[tr]).transform(X[tr])
            feats = make_feats(spec, Xtr, nyst, 100 * s)
            Z = [f.transform(Xtr) for f in feats]
            Cs = discriminative_matrices(Z, y[tr], q)
            for m, mode in MODES.items():
                Us, _ = output_bases(Cs, q, mode, ranks_even(q, len(feats)), seed=s)
                rows[m].append(measures(Us, q))
        res[name] = {m: {k: float(np.mean([r[k] for r in v])) for k in v[0]} for m, v in rows.items()}
        print(name, {m: {k: round(100 * x, 1) for k, x in d.items()} for m, d in res[name].items()}, flush=True)
    json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
