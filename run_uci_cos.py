"""One-stage complementary heads (N-COS) and fixed random complementary heads (N-Rand) on the twelve benchmark
datasets, under the protocol of run_neural.py (Table 5): one hidden layer of 64 units per branch, full-batch Adam,
learning rate 0.01, weight decay 1e-4, 300 epochs, the same ten outer splits, branches as in run_neural.py
(one ReLU branch per view on Digits-MV; ReLU, tanh and linear branches on the same input otherwise), ranks of
the kernel models. Three seeds per split. Compared with N-Joint, N-DCLR and N-Shared of results_neural_*.jsonl.

  python run_uci_cos.py <uci_root> <out.jsonl> <dataset> ...
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import mb_train as T
from dclr import ranks_even, coverage
from run_new import get_data, splits

SEEDS = 3


def main(root, outp, names):
    done = {(r["dataset"], r["split"]) for r in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    fh = open(outp, "a")
    for name in names:
        X, y, spec, max_n, _ = get_data(name, root); q = int(y.max() + 1)
        if all(sp[2] is not None for sp in spec):
            views = [sp[2] for sp in spec]; acts = ["relu"] * len(views)
        else:
            views = [np.arange(X.shape[1])] * 3; acts = ["relu", "tanh", "linear"]
        ranks = ranks_even(q, len(views)); t0 = time.time()
        for s, (tr, te) in enumerate(splits(y, max_n)):
            if (name, s) in done:
                continue
            sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            Ztr = [Xtr[:, v] for v in views]; Zte = [Xte[:, v] for v in views]
            res = {"N-COS": [], "N-Rand": []}
            for seed in range(SEEDS):
                rng = np.random.default_rng(40000 * s + seed)
                pc = T.train(Ztr, y[tr], q, acts, ranks, head="cos", rng=rng)
                res["N-COS"].append(f1_score(y[te], T.logits(pc, Zte, acts, ranks, "cos", None, 1).argmax(1), average="macro"))
                Qr = T.contrast_orth(rng.normal(size=(q, sum(ranks))), q); off = np.cumsum([0] + list(ranks))
                Ur = [Qr[:, off[b]:off[b + 1]] for b in range(len(ranks))]
                pr = T.train(Ztr, y[tr], q, acts, ranks, head="fixed", Vfix=Ur, rng=rng)
                res["N-Rand"].append(f1_score(y[te], T.logits(pr, Zte, acts, ranks, "fixed", Ur, 1).argmax(1), average="macro"))
            for m, v in res.items():
                fh.write(json.dumps(dict(dataset=name, split=s, method=m, f1=float(np.mean(v)), f1_seeds=v)) + "\n")
            fh.flush()
        print(name, f"{time.time() - t0:.0f} s", flush=True)
    fh.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
