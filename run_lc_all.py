"""Few training observations in multi-branch networks, with the trainer and the three seeds of run_uci_all.py
(replaces the single-seed run of run_neural_lc.py for Supplementary Table S16).

k training observations per class (k in 5, 10, 20; at most 70% of a class), test set the remaining observations
capped at a stratified 2000, ten repetitions per k (the splits of run_lc.py). Variants and settings of
run_uci_all.fit_all.

  python run_lc_all.py <uci_root> <out.jsonl> <dataset> ...
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from dclr import ranks_even
from run_lc import split as lc_split, data as lc_data
from run_uci_all import fit_all, METHODS, SEEDS

KS = [5, 10, 20]


def main(root, outp, names):
    done = {(r["dataset"], r["k"], r["split"]) for r in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    fh = open(outp, "a")
    for name in names:
        X, y, spec = lc_data(name, root); q = int(y.max() + 1)
        if all(sp[2] is not None for sp in spec):
            views = [sp[2] for sp in spec]; acts = ["relu"] * len(views)
        else:
            views = [np.arange(X.shape[1])] * 3; acts = ["relu", "tanh", "linear"]
        ranks = ranks_even(q, len(views)); t0 = time.time()
        for k in KS:
            for s in range(10):
                if (name, k, s) in done:
                    continue
                tr, te = lc_split(y, k, np.random.default_rng(1000 * k + s))   # same splits as run_lc.py
                sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
                Ztr = [Xtr[:, v] for v in views]; Zte = [Xte[:, v] for v in views]
                res = {m: ([], []) for m in METHODS}
                for seed in range(SEEDS):
                    out = fit_all(Ztr, y[tr], Zte, q, acts, ranks, np.random.default_rng(70000 * k + 100 * s + seed))
                    for m, (F, sv) in out.items():
                        res[m][0].append(f1_score(y[te], F.argmax(1), average="macro"))
                        res[m][1].append(None if sv is None else [float(v) for v in sv])
                for m in METHODS:
                    fh.write(json.dumps(dict(dataset=name, k=k, split=s, method=m, n_tr=len(tr), f1=float(np.mean(res[m][0])),
                                             f1_seeds=res[m][0], sv=res[m][1], R=q - 1)) + "\n")
                fh.flush()
        print(name, f"{time.time() - t0:.0f} s", flush=True)
    fh.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
