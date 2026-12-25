"""Multi-branch networks on the twelve benchmarks with one trainer and three seeds (replaces the single-seed
run of run_neural.py for Table 5 and gives Supplementary Table S20 on the same runs).

Protocol of Q8: one hidden layer of 64 units per branch, full-batch Adam, learning rate 0.01, weight decay 1e-4,
300 epochs, the ten outer splits of the main protocol, branches as in run_neural.py (one ReLU branch per view on
Digits-MV; ReLU, tanh and linear branches on the same input otherwise), ranks of the kernel models.
Variants: N-Indep, N-Joint, N-IndepB, N-DCLR (two-stage, DCLR-J bases), N-Rand, N-COS, N-Shared.
For every low-rank variant the singular values of [Q_1 ... Q_M] are stored (Q_b an orthonormal basis of the
contrast-space projection of head b), so coverage can be computed at any threshold afterwards.

  python run_uci_all.py <uci_root> <out.jsonl> <dataset> ...
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import mb_train as T
from dclr import discriminative_matrices, output_bases, ranks_even
from run_new import get_data, splits

SEEDS = 3
METHODS = ["N-Indep", "N-Joint", "N-IndepB", "N-DCLR", "N-Rand", "N-COS", "N-Shared"]


def contrast_sv(Vs, q):
    P = np.eye(q) - 1.0 / q
    Q = [np.linalg.qr(P @ V)[0][:, :V.shape[1]] for V in Vs if V.shape[1]]
    return np.linalg.svd(np.hstack(Q), compute_uv=False)


def fit_all(Ztr, ytr, Zte, q, acts, ranks, rng):
    M = len(Ztr); out = {}
    L = lambda p, Zs, head, Vfix=None, rk=ranks, ac=acts: T.logits(p, Zs, ac, rk, head, Vfix, 1)
    singles = [T.train([Ztr[b]], ytr, q, [acts[b]], [ranks[b]], head="free", rng=rng) for b in range(M)]
    out["N-Indep"] = (sum(L(s, [Zte[b]], "free", None, [ranks[b]], [acts[b]]) for b, s in enumerate(singles)),
                      contrast_sv([s["V0"] for s in singles], q))
    pj = T.train(Ztr, ytr, q, acts, ranks, head="free", rng=rng)
    out["N-Joint"] = (L(pj, Zte, "free"), contrast_sv([pj[f"V{b}"] for b in range(M)], q))
    Hs = [T.branch(s, 0, Ztr[b], acts[b], 1)[0] for b, s in enumerate(singles)]
    Cs = discriminative_matrices(Hs, ytr, q)
    for lab, mode in (("N-IndepB", "independent"), ("N-DCLR", "joint")):
        Us = output_bases(Cs, q, mode, ranks, seed=0)[0]
        p0 = {"c": np.zeros(q)}
        for b, s in enumerate(singles):
            p0[f"A{b}_0"] = s["A0_0"].copy(); p0[f"a{b}_0"] = s["a0_0"].copy()
            p0[f"W{b}"] = rng.normal(0, 1 / np.sqrt(T.H), (T.H, Us[b].shape[1]))
        pb = T.train(Ztr, ytr, q, acts, ranks, head="fixed", Vfix=Us, rng=rng, p=p0)
        out[lab] = (L(pb, Zte, "fixed", Us), contrast_sv(Us, q))
    Qr = T.contrast_orth(rng.normal(size=(q, sum(ranks))), q); off = np.cumsum([0] + list(ranks))
    Ur = [Qr[:, off[b]:off[b + 1]] for b in range(M)]
    pr = T.train(Ztr, ytr, q, acts, ranks, head="fixed", Vfix=Ur, rng=rng)
    out["N-Rand"] = (L(pr, Zte, "fixed", Ur), contrast_sv(Ur, q))
    pc = T.train(Ztr, ytr, q, acts, ranks, head="cos", rng=rng)
    out["N-COS"] = (L(pc, Zte, "cos"), contrast_sv(T.bases(pc, "cos", ranks, None), q))
    I = np.eye(q)
    ps = T.train(Ztr, ytr, q, acts, [q] * M, head="fixed", Vfix=[I] * M, rng=rng)
    out["N-Shared"] = (L(ps, Zte, "fixed", [I] * M, [q] * M), None)
    return out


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
            res = {m: ([], []) for m in METHODS}
            for seed in range(SEEDS):
                out = fit_all(Ztr, y[tr], Zte, q, acts, ranks, np.random.default_rng(50000 * s + seed))
                for m, (F, sv) in out.items():
                    res[m][0].append(f1_score(y[te], F.argmax(1), average="macro"))
                    res[m][1].append(None if sv is None else [float(v) for v in sv])
            for m in METHODS:
                fh.write(json.dumps(dict(dataset=name, split=s, method=m, f1=float(np.mean(res[m][0])), f1_seeds=res[m][0],
                                         sv=res[m][1], R=q - 1)) + "\n")
            fh.flush()
        print(name, f"{time.time() - t0:.0f} s", flush=True)
    fh.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
