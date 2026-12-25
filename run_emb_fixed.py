"""Depth versus tuning: the variants of run_emb_tuned.py trained with the fixed settings of the untuned study
(learning rate 0.01, weight decay 1e-4, 300 epochs, full-batch Adam), at a given depth, without inner
cross-validation, three seeds, on the first NSPLIT outer splits. Comparing depth 1 with depth 2 isolates the
second hidden layer; comparing depth 2 here with run_emb_tuned.py isolates the tuning.

  python run_emb_fixed.py <embedding folder> <depth> <output.jsonl>
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
import run_neural2 as N2
import run_emb_tuned as T
from run_new import splits
from dclr import ranks_even
from run_embeddings import load

CFG, SEEDS = (0.01, 1e-4), 3


def main(folder, depth, out):
    N2.DEPTH = depth; T.DEPTH = depth
    X, y, cols, names = load(folder); q = int(y.max() + 1); acts = ["relu"] * len(cols); ranks = ranks_even(q, len(cols))
    done = {r["split"] for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    fh = open(out, "a")
    for s, (tr, te) in enumerate(splits(y, 2000)):
        if s >= int(os.environ.get("NSPLIT", 5)):
            break
        if s in done:
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        Ztr = [Xtr[:, v] for v in cols]; Zte = [Xte[:, v] for v in cols]; ytr, yte = y[tr], y[te]
        res = {m: [] for m in T.METHODS}
        for seed in range(SEEDS):
            fits = T.fit_all(Ztr, ytr, q, acts, ranks, CFG, np.random.default_rng(20000 * s + seed), T.METHODS)
            for m, (pf, _) in fits.items():
                res[m].append(f1_score(yte, pf(Zte).argmax(1), average="macro"))
        for m in T.METHODS:
            fh.write(json.dumps(dict(split=s, method=m, depth=depth, f1=float(np.mean(res[m])), f1_seeds=res[m])) + "\n")
        fh.flush()
        print(f"depth {depth} split {s} ({time.time() - t0:.0f} s):", {m: round(100 * np.mean(v), 2) for m, v in res.items()}, flush=True)
    fh.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
