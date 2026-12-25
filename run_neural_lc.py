"""Few training observations in multi-branch neural networks.

k training observations per class (k in 5, 10, 20; at most 70% of a class), test set the remaining
observations capped at a stratified 2000, ten repetitions per k (the splits of run_lc.py). Branches, output
layers and training settings of run_neural.py (one hidden layer of 64 units, Adam, lr 0.01, 300 epochs,
weight decay 1e-4, no tuning), so that the comparison isolates the output layer.

  python run_neural_lc.py <uci_root> <dataset> ...    (SUF env var sets the output suffix)
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from dclr import discriminative_matrices, output_bases, ranks_even, coverage
import run_neural as RN
from run_lc import split as lc_split, data as lc_data

KS = [5, 10, 20]


def run_ds(name, root, out):
    X, y, spec = lc_data(name, root)
    q = int(y.max() + 1)
    if all(sp[2] is not None for sp in spec):
        views = [sp[2] for sp in spec]; acts = ["relu"] * len(views)
    else:
        views = [np.arange(X.shape[1])] * 3; acts = ["relu", "tanh", "linear"]
    M = len(views); ranks = ranks_even(q, M)
    done = set()
    if os.path.exists(out):
        done = {(r["dataset"], r["k"], r["split"]) for r in map(json.loads, open(out))}
    fh = open(out, "a")
    for k in KS:
        for s in range(10):
            if (name, k, s) in done:
                continue
            t0 = time.time()
            rng = np.random.default_rng(1000 * k + s)      # same splits as run_lc.py (noise = 0)
            tr, te = lc_split(y, k, rng)
            sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            ytr, yte = y[tr], y[te]
            Xs_tr = [Xtr[:, v] for v in views]; Xs_te = [Xte[:, v] for v in views]
            trng = np.random.default_rng(500 + s)
            res = {}
            singles = [RN.train([Xs_tr[b]], ytr, q, [acts[b]], [ranks[b]], trng) for b in range(M)]
            F = sum(RN.predict(m, [Xs_te[b]]) for b, m in enumerate(singles))
            res["N-Indep"] = (F.argmax(1), RN.contrast_cov([m[0]["V0"] for m in singles], q))
            mj = RN.train(Xs_tr, ytr, q, acts, ranks, trng)
            res["N-Joint"] = (RN.predict(mj, Xs_te).argmax(1), RN.contrast_cov([mj[0][f"V{b}"] for b in range(M)], q))
            Hs = [RN.ACT[acts[b]][0](Xs_tr[b] @ m[0]["A0"] + m[0]["a0"]) for b, m in enumerate(singles)]
            Cs = discriminative_matrices(Hs, ytr, q)
            for lab, mode in (("N-IndepB", "independent"), ("N-DCLR", "joint")):
                Us = output_bases(Cs, q, mode, ranks, seed=s)[0]
                p0 = {"c": np.zeros(q)}
                for b, m in enumerate(singles):
                    p0[f"A{b}"] = m[0]["A0"].copy(); p0[f"a{b}"] = m[0]["a0"].copy()
                    p0[f"W{b}"] = trng.normal(0, 1 / np.sqrt(RN.H), (RN.H, Us[b].shape[1]))
                mb = RN.train(Xs_tr, ytr, q, acts, ranks, trng, Vfix=Us, p=p0)
                res[lab] = (RN.predict(mb, Xs_te).argmax(1), coverage(Us))
            ms = RN.train(Xs_tr, ytr, q, acts, [q] * M, trng, Vfix=[np.eye(q)] * M)
            res["N-Shared"] = (RN.predict(ms, Xs_te).argmax(1), q - 1)
            for m, (pred, cov) in res.items():
                fh.write(json.dumps(dict(dataset=name, k=k, split=s, method=m, n_tr=len(tr),
                                         f1=f1_score(yte, pred, average="macro"), acc=accuracy_score(yte, pred),
                                         coverage=int(cov), R=q - 1)) + "\n")
            fh.flush()
            print(name, k, s, round(time.time() - t0, 1), flush=True)
    fh.close()


if __name__ == "__main__":
    root = sys.argv[1]
    for nm in sys.argv[2:]:
        run_ds(nm, root, f"results_neural_lc{os.environ.get('SUF', '')}.jsonl")
