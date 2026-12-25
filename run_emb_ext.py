"""One-stage complementary heads and multi-branch training baselines on the CIFAR-100 embeddings.

All variants with the same trainer (mb_train.py): one hidden layer of 64 units per branch, full-batch Adam,
learning rate 0.01, weight decay 1e-4, 300 epochs (the settings of Table 7), three seeds, ten outer splits (NSPLIT=20 adds splits 10-19; the first ten are unchanged).
  N-Indep      branches trained separately, free low-rank heads, logits summed
  N-Joint      joint training, free low-rank heads
  N-Rand       joint training, fixed random complementary bases (an orthonormal basis of 1^perp split among branches)
  N-COS        joint training, complementary bases learned end to end (orthogonal retraction, mb_train 'cos')
  N-DCLR       two-stage complementary bases from the N-Indep representations, then joint training
  N-Shared     joint training, full-rank heads
  N-SharedSep  branches trained separately, full-rank heads, logits summed
  N-DCLR-Sep   branches trained separately with their complementary bases, logits summed
  N-ModDrop    N-Shared with modality dropout (each branch dropped with probability 0.25 per observation)
  N-GBlend     N-Shared with auxiliary unimodal heads weighted by offline Gradient-Blending weights

  python run_emb_ext.py <embedding folder> <out.jsonl>       (NSPLIT, default 10)
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import mb_train as T
from dclr import discriminative_matrices, output_bases, ranks_even, coverage
from run_new import splits
from run_embeddings import load

LR, WD, EPOCHS, DEPTH, SEEDS, DROP = 0.01, 1e-4, 300, 1, 3, 0.25
METHODS = ["N-Indep", "N-Joint", "N-Rand", "N-COS", "N-DCLR", "N-Shared", "N-SharedSep", "N-DCLR-Sep", "N-ModDrop", "N-GBlend"]


def contrast_cov(Vs, q):
    P = np.eye(q) - 1.0 / q
    return coverage([np.linalg.qr(P @ V)[0][:, :V.shape[1]] for V in Vs if V.shape[1]])


def fit_predict(Ztr, ytr, Zte, q, acts, ranks, rng):
    M = len(Ztr); I = np.eye(q); kw = dict(lr=LR, wd=WD, epochs=EPOCHS, depth=DEPTH)
    out = {}
    L = lambda p, Zs, head, Vfix=None, rk=ranks, ac=acts: T.logits(p, Zs, ac, rk, head, Vfix, DEPTH)
    singles = [T.train([Ztr[b]], ytr, q, [acts[b]], [ranks[b]], head="free", rng=rng, **kw) for b in range(M)]
    out["N-Indep"] = (sum(L(s, [Zte[b]], "free", None, [ranks[b]], [acts[b]]) for b, s in enumerate(singles)),
                      contrast_cov([s["V0"] for s in singles], q))
    pj = T.train(Ztr, ytr, q, acts, ranks, head="free", rng=rng, **kw)
    out["N-Joint"] = (L(pj, Zte, "free"), contrast_cov([pj[f"V{b}"] for b in range(M)], q))
    Qr = T.contrast_orth(rng.normal(size=(q, sum(ranks))), q); off = np.cumsum([0] + list(ranks))
    Ur = [Qr[:, off[b]:off[b + 1]] for b in range(M)]
    pr = T.train(Ztr, ytr, q, acts, ranks, head="fixed", Vfix=Ur, rng=rng, **kw)
    out["N-Rand"] = (L(pr, Zte, "fixed", Ur), coverage(Ur))
    pc = T.train(Ztr, ytr, q, acts, ranks, head="cos", rng=rng, **kw)
    out["N-COS"] = (L(pc, Zte, "cos"), contrast_cov(T.bases(pc, "cos", ranks, None), q))
    Hs = [T.branch(s, 0, Ztr[b], acts[b], DEPTH)[0] for b, s in enumerate(singles)]
    Ud = output_bases(discriminative_matrices(Hs, ytr, q), q, "joint", ranks, seed=0)[0]
    p0 = {"c": np.zeros(q)}
    for b, s in enumerate(singles):
        for l in range(DEPTH):
            p0[f"A{b}_{l}"] = s[f"A0_{l}"].copy(); p0[f"a{b}_{l}"] = s[f"a0_{l}"].copy()
        p0[f"W{b}"] = rng.normal(0, 1 / np.sqrt(T.H), (T.H, Ud[b].shape[1]))
    pd = T.train(Ztr, ytr, q, acts, ranks, head="fixed", Vfix=Ud, rng=rng, p=p0, **kw)
    out["N-DCLR"] = (L(pd, Zte, "fixed", Ud), coverage(Ud))
    seps = []
    for b, s in enumerate(singles):
        p1 = {"c": np.zeros(q)}
        for l in range(DEPTH):
            p1[f"A0_{l}"] = s[f"A0_{l}"].copy(); p1[f"a0_{l}"] = s[f"a0_{l}"].copy()
        p1["W0"] = rng.normal(0, 1 / np.sqrt(T.H), (T.H, Ud[b].shape[1]))
        seps.append(T.train([Ztr[b]], ytr, q, [acts[b]], [ranks[b]], head="fixed", Vfix=[Ud[b]], rng=rng, p=p1, **kw))
    out["N-DCLR-Sep"] = (sum(L(s, [Zte[b]], "fixed", [Ud[b]], [ranks[b]], [acts[b]]) for b, s in enumerate(seps)), coverage(Ud))
    full = [q] * M
    ps = T.train(Ztr, ytr, q, acts, full, head="fixed", Vfix=[I] * M, rng=rng, **kw)
    out["N-Shared"] = (L(ps, Zte, "fixed", [I] * M, full), q - 1)
    ss = [T.train([Ztr[b]], ytr, q, [acts[b]], [q], head="fixed", Vfix=[I], rng=rng, **kw) for b in range(M)]
    out["N-SharedSep"] = (sum(L(s, [Zte[b]], "fixed", [I], [q], [acts[b]]) for b, s in enumerate(ss)), q - 1)
    pm = T.train(Ztr, ytr, q, acts, full, head="fixed", Vfix=[I] * M, rng=rng, drop=DROP, **kw)
    out["N-ModDrop"] = (L(pm, Zte, "fixed", [I] * M, full), q - 1)
    w = T.gblend_weights(Ztr, ytr, q, acts, ranks, LR, WD, EPOCHS, DEPTH, rng)
    pg = T.train(Ztr, ytr, q, acts, full, head="fixed", Vfix=[I] * M, rng=rng, aux_w=w, **kw)
    out["N-GBlend"] = (L(pg, Zte, "fixed", [I] * M, full), q - 1)
    return out, w


def main(folder, outp):
    X, y, cols, names = load(folder); q = int(y.max() + 1); acts = ["relu"] * len(cols); ranks = ranks_even(q, len(cols))
    done = {r["split"] for r in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    fh = open(outp, "a")
    for s, (tr, te) in enumerate(splits(y, 2000, max(10, int(os.environ.get("NSPLIT", 10))))):
        if s >= int(os.environ.get("NSPLIT", 10)):
            break
        if not (int(os.environ.get("SPLIT_LO", 0)) <= s < int(os.environ.get("SPLIT_HI", 10 ** 6))):
            continue
        if s in done:
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        Ztr = [Xtr[:, v] for v in cols]; Zte = [Xte[:, v] for v in cols]
        res = {m: ([], []) for m in METHODS}; ws = []
        for seed in range(SEEDS):
            out, w = fit_predict(Ztr, y[tr], Zte, q, acts, ranks, np.random.default_rng(30000 * s + seed)); ws.append(w)
            for m, (F, cov) in out.items():
                res[m][0].append(f1_score(y[te], F.argmax(1), average="macro")); res[m][1].append(cov)
        for m in METHODS:
            fh.write(json.dumps(dict(split=s, method=m, f1=float(np.mean(res[m][0])), f1_seeds=res[m][0],
                                     coverage=float(np.mean(res[m][1])), R=q - 1,
                                     gblend_w=(ws if m == "N-GBlend" else None))) + "\n")
        fh.flush()
        print(f"split {s} ({time.time() - t0:.0f} s):", {m: round(100 * np.mean(v[0]), 2) for m, v in res.items()}, flush=True)
    fh.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
