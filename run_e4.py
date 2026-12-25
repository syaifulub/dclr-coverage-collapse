"""E4: can the stored size of the complementary model be reduced?
All M kernel maps share ONE set of L Nystroem landmarks (stored once, L x d), and L is varied.
Models: Shared-MVK and DCLR-J, trained at the C that DCLR-J selected in the main protocol.
Stored numbers = L*d (landmarks, once) + sum_m size(projection_m) + coefficients.
  python run_e4.py <uci_root> <dataset> ...      (SUF env var sets the output suffix)"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from dclr import KernelFeatures, discriminative_matrices, output_bases, ranks_even, MVKClassifier
from run_new import get_data, splits, stored_C, bases

LS = [25, 50, 100, 200, 400]


def shared_feats(spec, Xtr, L, seed):
    # same seed for every kernel -> same rng.choice -> identical landmark rows
    return [KernelFeatures(k, g, view=v, n_landmarks=L, seed=seed).fit(Xtr) for (k, g, v) in spec]


def main(name, root, out):
    X, y, spec, max_n, _ = get_data(name, root)
    q = int(y.max() + 1); Cs_ = stored_C(name); d = X.shape[1]
    fh = open(out, "a")
    for s, (tr, te) in enumerate(splits(y, max_n)):
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]; C = Cs_[s]
        for L in LS:
            if L >= len(ytr):
                continue
            for meth in ("Shared-MVK", "DCLR-J"):
                t = time.time()
                feats = shared_feats(spec, Xtr, L, 100 * s)
                Z = [f.transform(Xtr) for f in feats]
                Cm = discriminative_matrices(Z, ytr, q)
                ranks = ranks_even(q, len(feats))
                Us = output_bases(Cm, q, "shared")[0] if meth == "Shared-MVK" else bases(Cm, q, "joint", ranks, s)
                clf = MVKClassifier(C=C).fit(Z, Us, ytr, q)
                tf = time.time() - t
                t = time.time(); p = clf.predict([f.transform(Xte) for f in feats]); tp = time.time() - t
                n_store = int(L * d + sum(f.proj.size for f in feats))
                fh.write(json.dumps(dict(dataset=name, split=s, L=L, method=meth, f1=f1_score(yte, p, average="macro"),
                                         n_coef=int(clf.n_params), n_store=n_store, t_fit=tf, t_pred=tp, n_te=len(yte))) + "\n")
        fh.flush(); print(name, s, flush=True)
    fh.close()


if __name__ == "__main__":
    suf = os.environ.get("SUF", "")
    for nm in sys.argv[2:]:
        main(nm, sys.argv[1], f"results_e4{suf}.jsonl")
