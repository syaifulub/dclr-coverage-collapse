"""Strengthened neural study: two trained hidden layers per branch (64-64), learning rate and weight decay
selected per variant by inner stratified three-fold cross-validation (macro-F1), and three seeds for the final
model on each outer split (mean macro-F1 and coverage over seeds). Variants, branches, ranks, coverage measure
and outer splits as in run_neural.py.

Grid: learning rate {0.003, 0.01} x weight decay {1e-4, 1e-3}; Adam, full batch, 300 epochs, cross-entropy.
For the two-stage variants (N-IndepB, N-DCLR) the first stage (N-Indep) uses the same configuration.

  python run_neural2.py <uci_root> <dataset> ...    (SUF env var sets the output suffix)
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from dclr import discriminative_matrices, output_bases, ranks_even, coverage
from run_new import get_data, splits

H, DEPTH, EPOCHS, SEEDS = 64, 2, 300, 3
NSPLIT = int(os.environ.get("NSPLIT", 10))
GRID = [(lr, wd) for lr in (0.003, 0.01) for wd in (1e-4, 1e-3)]
METHODS = ["N-Indep", "N-Joint", "N-IndepB", "N-DCLR", "N-Shared"]
ACT = {"relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
       "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
       "linear": (lambda z: z, lambda z: np.ones_like(z))}


def adam_step(p, g, st, lr):
    st["t"] += 1; t = st["t"]
    for k in g:
        st["m"][k] = 0.9 * st["m"][k] + 0.1 * g[k]; st["v"][k] = 0.999 * st["v"][k] + 0.001 * g[k] ** 2
        p[k] -= lr * (st["m"][k] / (1 - 0.9 ** t)) / (np.sqrt(st["v"][k] / (1 - 0.999 ** t)) + 1e-8)


def new_params(dims, q, ranks, rng, free_V):
    p = {"c": np.zeros(q)}
    for b, (d, r) in enumerate(zip(dims, ranks)):
        din = d
        for l in range(DEPTH):
            p[f"A{b}_{l}"] = rng.normal(0, np.sqrt(2.0 / din), (din, H)); p[f"a{b}_{l}"] = np.zeros(H); din = H
        p[f"W{b}"] = rng.normal(0, 1 / np.sqrt(H), (H, r))
        if free_V:
            p[f"V{b}"] = rng.normal(0, 1 / np.sqrt(r), (q, r))
    return p


def branch_forward(p, b, X, act):
    cache, Hc = [], X
    for l in range(DEPTH):
        Z = Hc @ p[f"A{b}_{l}"] + p[f"a{b}_{l}"]; cache.append((Hc, Z)); Hc = ACT[act][0](Z)
    return Hc, cache


def logits(p, Xs, acts, Vfix):
    F = np.tile(p["c"], (Xs[0].shape[0], 1)); outs = []
    for b, (X, act) in enumerate(zip(Xs, acts)):
        Hb, cache = branch_forward(p, b, X, act)
        V = Vfix[b] if Vfix is not None else p[f"V{b}"]
        F = F + Hb @ p[f"W{b}"] @ V.T; outs.append((Hb, cache))
    return F, outs


def train(Xs, y, q, acts, ranks, cfg, rng, Vfix=None, p=None):
    lr, wd = cfg
    if p is None:
        p = new_params([X.shape[1] for X in Xs], q, ranks, rng, Vfix is None)
    st = {"t": 0, "m": {k: np.zeros_like(v) for k, v in p.items()}, "v": {k: np.zeros_like(v) for k, v in p.items()}}
    Y = np.eye(q)[y]; n = len(y)
    for _ in range(EPOCHS):
        F, outs = logits(p, Xs, acts, Vfix)
        F = F - F.max(1, keepdims=True); P = np.exp(F); P /= P.sum(1, keepdims=True); dF = (P - Y) / n
        g = {"c": dF.sum(0)}
        for b, (Hb, cache) in enumerate(outs):
            V = Vfix[b] if Vfix is not None else p[f"V{b}"]; W = p[f"W{b}"]
            g[f"W{b}"] = Hb.T @ (dF @ V) + wd * W
            if Vfix is None:
                g[f"V{b}"] = dF.T @ (Hb @ W) + wd * p[f"V{b}"]
            dH = dF @ V @ W.T
            for l in reversed(range(DEPTH)):
                Hin, Z = cache[l]; dZ = dH * ACT[acts[b]][1](Z)
                g[f"A{b}_{l}"] = Hin.T @ dZ + wd * p[f"A{b}_{l}"]; g[f"a{b}_{l}"] = dZ.sum(0)
                dH = dZ @ p[f"A{b}_{l}"].T
        adam_step(p, g, st, lr)
    return p


def contrast_cov(Vs, q):
    P = np.eye(q) - 1.0 / q
    return coverage([np.linalg.qr(P @ V)[0][:, :V.shape[1]] for V in Vs if V.shape[1]])


def fit_all(Xs, y, q, acts, ranks, cfg, rng, which):
    """Train the requested variants with one configuration; return {method: (predict_fn, coverage)}."""
    M = len(Xs); out = {}
    need_single = any(m in which for m in ("N-Indep", "N-IndepB", "N-DCLR"))
    if need_single:
        singles = [train([Xs[b]], y, q, [acts[b]], [ranks[b]], cfg, rng) for b in range(M)]
        if "N-Indep" in which:
            def pred_ind(Zs, singles=singles):
                return sum(logits(s, [Zs[b]], [acts[b]], None)[0] for b, s in enumerate(singles))
            out["N-Indep"] = (pred_ind, contrast_cov([s["V0"] for s in singles], q))
        Hs = [branch_forward(s, 0, Xs[b], acts[b])[0] for b, s in enumerate(singles)]
        Cs = discriminative_matrices(Hs, y, q)
        for lab, mode in (("N-IndepB", "independent"), ("N-DCLR", "joint")):
            if lab not in which:
                continue
            Us = output_bases(Cs, q, mode, ranks, seed=0)[0]
            p0 = {"c": np.zeros(q)}
            for b, s in enumerate(singles):
                for l in range(DEPTH):
                    p0[f"A{b}_{l}"] = s[f"A0_{l}"].copy(); p0[f"a{b}_{l}"] = s[f"a0_{l}"].copy()
                p0[f"W{b}"] = rng.normal(0, 1 / np.sqrt(H), (H, Us[b].shape[1]))
            pb = train(Xs, y, q, acts, ranks, cfg, rng, Vfix=Us, p=p0)
            out[lab] = ((lambda Zs, pb=pb, Us=Us: logits(pb, Zs, acts, Us)[0]), coverage(Us))
    if "N-Joint" in which:
        pj = train(Xs, y, q, acts, ranks, cfg, rng)
        out["N-Joint"] = ((lambda Zs, pj=pj: logits(pj, Zs, acts, None)[0]), contrast_cov([pj[f"V{b}"] for b in range(M)], q))
    if "N-Shared" in which:
        I = [np.eye(q)] * M
        ps = train(Xs, y, q, acts, [q] * M, cfg, rng, Vfix=I)
        out["N-Shared"] = ((lambda Zs, ps=ps: logits(ps, Zs, acts, I)[0]), q - 1)
    return out


def run_ds(name, root, out):
    X, y, spec, max_n, nyst = get_data(name, root)
    q = int(y.max() + 1)
    if all(sp[2] is not None for sp in spec):
        views = [sp[2] for sp in spec]; acts = ["relu"] * len(views)
    else:
        views = [np.arange(X.shape[1])] * 3; acts = ["relu", "tanh", "linear"]
    ranks = ranks_even(q, len(views))
    done = set()
    if os.path.exists(out):
        done = {(r["dataset"], r["split"]) for r in map(json.loads, open(out))}
    fh = open(out, "a")
    for s, (tr, te) in enumerate(splits(y, max_n)):
        if s >= NSPLIT:
            break
        if (name, s) in done:
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]
        Xs_tr = [Xtr[:, v] for v in views]; Xs_te = [Xte[:, v] for v in views]
        # inner CV
        score = {}
        for f, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=s).split(Xtr, ytr)):
            sca = StandardScaler().fit(Xtr[a]); Xa, Xb = sca.transform(Xtr[a]), sca.transform(Xtr[b])
            Za = [Xa[:, v] for v in views]; Zb = [Xb[:, v] for v in views]
            for cfg in GRID:
                fits = fit_all(Za, ytr[a], q, acts, ranks, cfg, np.random.default_rng(1000 * s + f), METHODS)
                for m, (pf, _) in fits.items():
                    score.setdefault((m, cfg), []).append(f1_score(ytr[b], pf(Zb).argmax(1), average="macro"))
        for m in METHODS:
            cfg = max(GRID, key=lambda c: np.mean(score[(m, c)]))
            f1s, accs, covs = [], [], []
            for seed in range(SEEDS):
                pf, cov = fit_all(Xs_tr, ytr, q, acts, ranks, cfg, np.random.default_rng(10000 * s + seed), [m])[m]
                pred = pf(Xs_te).argmax(1)
                f1s.append(f1_score(yte, pred, average="macro")); accs.append(accuracy_score(yte, pred)); covs.append(cov)
            fh.write(json.dumps(dict(dataset=name, split=s, method=m, lr=cfg[0], wd=cfg[1], f1=float(np.mean(f1s)),
                                     f1_seeds=f1s, acc=float(np.mean(accs)), coverage=float(np.mean(covs)), R=q - 1)) + "\n")
        fh.flush()
        print(name, s, round(time.time() - t0, 1), flush=True)
    fh.close()


if __name__ == "__main__":
    root = sys.argv[1]
    for nm in sys.argv[2:]:
        run_ds(nm, root, f"results_neural2{os.environ.get('SUF', '')}.jsonl")
