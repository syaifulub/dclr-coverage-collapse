"""Soft-orthogonality baseline (N-Orth): free low-rank heads trained jointly with the penalty
lam * ||G^T G - I||_F^2, G = P [V_1 ... V_M] (mb_train.orth_penalty), a standard way of making heads orthogonal
without allocating a basis. lam is chosen per outer split from {0.01, 0.1, 1} by macro-F1 on an inner 80/20
split of the training set (one training per value), then the final model is trained on the whole training set
with three seeds. Same architecture and training settings as the other networks of each experiment.

  python run_orth.py uci <uci_root> <out.jsonl> <dataset> ...          (twelve benchmarks, ten splits)
  python run_orth.py emb <embedding folder> <out.jsonl> [NSPLIT=20]    (CIFAR-100 embeddings)
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import mb_train as T
from dclr import ranks_even
from run_new import get_data, splits
from run_uci_all import contrast_sv

LAMS = (0.01, 0.1, 1.0)
SEEDS = 3


def fit_orth(Ztr, ytr, Zte, q, acts, ranks, rng):
    n = len(ytr); idx = rng.permutation(n); cut = int(0.8 * n); a, b = idx[:cut], idx[cut:]
    if len(np.unique(ytr[a])) < q:                     # keep every class in the inner training part
        a = np.concatenate([a, [np.where(ytr == c)[0][0] for c in range(q) if c not in set(ytr[a])]])
    best, score = None, -1.0
    for lam in LAMS:
        p = T.train([Z[a] for Z in Ztr], ytr[a], q, acts, ranks, head="free", rng=np.random.default_rng(rng.integers(1 << 31)), orth=lam)
        f = f1_score(ytr[b], T.logits(p, [Z[b] for Z in Ztr], acts, ranks, "free", None, 1).argmax(1), average="macro")
        if f > score:
            best, score = lam, f
    out = []
    for seed in range(SEEDS):
        p = T.train(Ztr, ytr, q, acts, ranks, head="free", rng=np.random.default_rng(rng.integers(1 << 31)), orth=best)
        out.append((T.logits(p, Zte, acts, ranks, "free", None, 1), contrast_sv([p[f"V{k}"] for k in range(len(ranks))], q)))
    return best, out


def write(fh, rec, yte, best, out):
    f1s = [f1_score(yte, F.argmax(1), average="macro") for F, _ in out]
    rec.update(method="N-Orth", lam=best, f1=float(np.mean(f1s)), f1_seeds=f1s, sv=[[float(v) for v in sv] for _, sv in out])
    fh.write(json.dumps(rec) + "\n"); fh.flush()


def main_uci(root, outp, names):
    done = {(r["dataset"], r["split"]) for r in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    fh = open(outp, "a")
    for name in names:
        X, y, spec, max_n, _ = get_data(name, root); q = int(y.max() + 1); t0 = time.time()
        if all(sp[2] is not None for sp in spec):
            views = [sp[2] for sp in spec]; acts = ["relu"] * len(views)
        else:
            views = [np.arange(X.shape[1])] * 3; acts = ["relu", "tanh", "linear"]
        ranks = ranks_even(q, len(views))
        for s, (tr, te) in enumerate(splits(y, max_n)):
            if (name, s) in done:
                continue
            sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            best, out = fit_orth([Xtr[:, v] for v in views], y[tr], [Xte[:, v] for v in views], q, acts, ranks,
                                 np.random.default_rng(90000 * s + 7))
            write(fh, dict(dataset=name, split=s, R=q - 1), y[te], best, out)
        print(name, f"{time.time() - t0:.0f} s", flush=True)


def main_emb(folder, outp, nsplit):
    from run_embeddings import load
    X, y, cols, names = load(folder); q = int(y.max() + 1); acts = ["relu"] * len(cols); ranks = ranks_even(q, len(cols))
    done = {r["split"] for r in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    fh = open(outp, "a")
    for s, (tr, te) in enumerate(splits(y, 2000, nsplit)):
        if s in done or not (int(os.environ.get("SPLIT_LO", 0)) <= s < int(os.environ.get("SPLIT_HI", 10 ** 6))):
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        best, out = fit_orth([Xtr[:, v] for v in cols], y[tr], [Xte[:, v] for v in cols], q, acts, ranks,
                             np.random.default_rng(90000 * s + 7))
        write(fh, dict(split=s, R=q - 1), y[te], best, out)
        print(f"split {s} ({time.time() - t0:.0f} s): lam {best}, F1 {100 * np.mean([f1_score(y[te], F.argmax(1), average='macro') for F, _ in out]):.2f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "uci":
        main_uci(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        main_emb(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 20)
