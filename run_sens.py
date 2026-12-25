"""Sensitivity of the main network comparisons to the hidden width and the training length.

On the first ten splits of the CIFAR-100 embeddings (100 classes) and of Caltech101, the networks N-Indep, N-Joint,
N-DCLR, N-Shared and N-SharedSep are trained with the code of run_emb_ext.py at hidden widths 32 and 128 (300
epochs) and at 150 and 600 epochs (width 64), with one seed per split (the reference setting, width 64 and 300
epochs with three seeds, is in emb_ext/ and mv_ext/).

  python run_sens.py <data folder> <out.jsonl>          (SPLIT_LO/SPLIT_HI select splits)
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import mb_train as T
from dclr import discriminative_matrices, output_bases, ranks_even
from run_new import splits
from run_embeddings import load

LR, WD, DEPTH = 0.01, 1e-4, 1
SETTINGS = [(32, 300), (128, 300), (64, 150), (64, 600)]


def fit(Ztr, ytr, Zte, q, acts, ranks, rng, epochs):
    M = len(Ztr); I = np.eye(q); kw = dict(lr=LR, wd=WD, epochs=epochs, depth=DEPTH); full = [q] * M
    L = lambda p, Zs, head, Vfix=None, rk=ranks, ac=acts: T.logits(p, Zs, ac, rk, head, Vfix, DEPTH)
    out = {}
    singles = [T.train([Ztr[b]], ytr, q, [acts[b]], [ranks[b]], head="free", rng=rng, **kw) for b in range(M)]
    out["N-Indep"] = sum(L(s, [Zte[b]], "free", None, [ranks[b]], [acts[b]]) for b, s in enumerate(singles))
    pj = T.train(Ztr, ytr, q, acts, ranks, head="free", rng=rng, **kw); out["N-Joint"] = L(pj, Zte, "free")
    Hs = [T.branch(s, 0, Ztr[b], acts[b], DEPTH)[0] for b, s in enumerate(singles)]
    Ud = output_bases(discriminative_matrices(Hs, ytr, q), q, "joint", ranks, seed=0)[0]
    p0 = {"c": np.zeros(q)}
    for b, s in enumerate(singles):
        p0[f"A{b}_0"] = s["A0_0"].copy(); p0[f"a{b}_0"] = s["a0_0"].copy()
        p0[f"W{b}"] = rng.normal(0, 1 / np.sqrt(T.H), (T.H, Ud[b].shape[1]))
    pd = T.train(Ztr, ytr, q, acts, ranks, head="fixed", Vfix=Ud, rng=rng, p=p0, **kw); out["N-DCLR"] = L(pd, Zte, "fixed", Ud)
    ps = T.train(Ztr, ytr, q, acts, full, head="fixed", Vfix=[I] * M, rng=rng, **kw); out["N-Shared"] = L(ps, Zte, "fixed", [I] * M, full)
    ss = [T.train([Ztr[b]], ytr, q, [acts[b]], [q], head="fixed", Vfix=[I], rng=rng, **kw) for b in range(M)]
    out["N-SharedSep"] = sum(L(s, [Zte[b]], "fixed", [I], [q], [acts[b]]) for b, s in enumerate(ss))
    return out


def main(folder, outp):
    X, y, cols, _ = load(folder); q = int(y.max() + 1); acts = ["relu"] * len(cols); ranks = ranks_even(q, len(cols))
    done = {(r["split"], r["H"], r["epochs"]) for r in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    lo, hi = int(os.environ.get("SPLIT_LO", 0)), int(os.environ.get("SPLIT_HI", 10))
    fh = open(outp, "a")
    for s, (tr, te) in enumerate(splits(y, 2000, 10)):
        if not (lo <= s < hi):
            continue
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        Ztr = [Xtr[:, v] for v in cols]; Zte = [Xte[:, v] for v in cols]
        for H, ep in SETTINGS:
            if (s, H, ep) in done:
                continue
            T.H = H; t0 = time.time()
            out = fit(Ztr, y[tr], Zte, q, acts, ranks, np.random.default_rng(60000 * s + H + ep), ep)
            for m, F in out.items():
                fh.write(json.dumps(dict(split=s, H=H, epochs=ep, method=m, f1=float(f1_score(y[te], F.argmax(1), average="macro")))) + "\n")
            fh.flush()
            print(f"split {s} H={H} epochs={ep} ({time.time() - t0:.0f} s)", flush=True)
    T.H = 64


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
