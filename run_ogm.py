"""OGM-GE baseline (N-OGM): the jointly trained full-rank multi-branch network (N-Shared) trained with on-the-fly
gradient modulation and generalization enhancement (Peng et al., CVPR 2022; mb_train.ogm_modulate), applied
during the first half of training (150 of 300 epochs, as the authors' default modulates the first half), with
alpha chosen per outer split from {0.1, 0.5, 1.0} by macro-F1 on an inner 80/20 split, then three seeds on the
whole training set. Same architecture and settings as the other networks (run_emb_ext.py).

  python run_ogm.py <data folder (labels.npy, view_*.npy)> <out.jsonl> <nsplit>     (SPLIT_LO/SPLIT_HI select splits)
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import mb_train as T
from run_new import splits
from run_embeddings import load

ALPHAS = (0.1, 0.5, 1.0)
SEEDS, EPOCHS = 3, 300


def fit_ogm(Ztr, ytr, Zte, q, acts, rng):
    M = len(Ztr); full = [q] * M; I = [np.eye(q)] * M
    n = len(ytr); idx = rng.permutation(n); cut = int(0.8 * n); a, b = idx[:cut], idx[cut:]
    best, score = None, -1.0
    for al in ALPHAS:
        p = T.train([Z[a] for Z in Ztr], ytr[a], q, acts, full, head="fixed", Vfix=I, rng=np.random.default_rng(rng.integers(1 << 31)),
                    ogm=(al, EPOCHS // 2))
        f = f1_score(ytr[b], T.logits(p, [Z[b] for Z in Ztr], acts, full, "fixed", I, 1).argmax(1), average="macro")
        if f > score:
            best, score = al, f
    F = [T.logits(T.train(Ztr, ytr, q, acts, full, head="fixed", Vfix=I, rng=np.random.default_rng(rng.integers(1 << 31)),
                          ogm=(best, EPOCHS // 2)), Zte, acts, full, "fixed", I, 1) for _ in range(SEEDS)]
    return best, F


def main(folder, outp, nsplit):
    X, y, cols, names = load(folder); q = int(y.max() + 1); acts = ["relu"] * len(cols)
    done = {r["split"] for r in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    lo, hi = int(os.environ.get("SPLIT_LO", 0)), int(os.environ.get("SPLIT_HI", 10 ** 6))
    fh = open(outp, "a")
    for s, (tr, te) in enumerate(splits(y, 2000, nsplit)):
        if s in done or not (lo <= s < hi):
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        best, F = fit_ogm([Xtr[:, v] for v in cols], y[tr], [Xte[:, v] for v in cols], q, acts, np.random.default_rng(80000 * s + 11))
        f1s = [f1_score(y[te], Fi.argmax(1), average="macro") for Fi in F]
        fh.write(json.dumps(dict(split=s, method="N-OGM", alpha=best, f1=float(np.mean(f1s)), f1_seeds=f1s, R=q - 1)) + "\n"); fh.flush()
        print(f"split {s} ({time.time() - t0:.0f} s): alpha {best}, F1 {100 * np.mean(f1s):.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
