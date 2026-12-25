"""DCLR-2 study: least-squares loss, learned kernel weights and a residual scalar-kernel component.

  python run_ls.py <uci_root> <dataset> ...      (SUF env var sets the output suffix)

Model for one split (explicit centred kernel features, kernel ridge in the dual):
  complementary column j owned by kernel m (U_m^T-rotated output basis) uses the scalar kernel
        k_j = beta_m * k_m + gamma * kbar ,          kbar = sum_l beta_l k_l
  columns not owned by any kernel use gamma * kbar (zero function when gamma = 0).
Because [U_1 ... U_M] is orthonormal the matrix-valued kernel
        K = sum_m beta_m k_m U_m U_m^T + gamma kbar I
is block diagonal in the rotated output basis, so the ridge problem separates exactly per column.
gamma = 0 gives the complementary model with a squared loss; gamma -> infinity gives scalar MKL
kernel ridge regression with the kernel kbar (Align-MKL when beta = alignment weights).
Same splits, kernels, Nystroem settings and 3-fold inner CV as run.py / run_new.py.
"""
import sys, json, time, os
import numpy as np
from scipy.linalg import eigh as seigh, null_space
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from dclr import discriminative_matrices, output_bases, ranks_even, coverage
from run import make_feats
from run_new import get_data, splits

CGRID = [1, 10, 100, 1000, 10000]     # lambda = n / (2 C), as in the WW objective with squared loss
GAMMAS = [0.0, 0.1, 0.3, 1.0]
RBFG = [0.25, 1.0, 4.0]


def lam_of(C, n):
    return n / (2.0 * C)


def grams(Ztr, Zte):
    """Centred train Gram G_m, test cross-Gram X_m and training means for each kernel feature map."""
    G, X = [], []
    for Z, Zt in zip(Ztr, Zte):
        mu = Z.mean(0)
        Zc, Ztc = Z - mu, Zt - mu
        G.append(Zc @ Zc.T); X.append(Ztc @ Zc.T)
    return G, X


def align_beta(G, y, q):
    """Centred kernel-target alignment weights (Cortes et al. 2012), normalised to sum one."""
    Y = np.eye(q)[y]; L = Y @ Y.T
    n = len(y); H = np.eye(n) - 1.0 / n
    HLH = H @ L @ H; nl = np.linalg.norm(HLH)
    al = np.array([max((Gm * L).sum() / (np.linalg.norm(Gm) * nl), 0.0) for Gm in G])  # G_m already centred
    if al.sum() <= 0:
        return np.full(len(G), 1.0 / len(G))
    return al / al.sum()


def ridge_group(Kt, Xt, Yg, n, Cs):
    """Kernel ridge (centred Gram Kt, cross-Gram Xt) for targets Yg at several C; returns {C: F_test}."""
    w, V = seigh(Kt)
    w = np.maximum(w, 0.0)
    A = V.T @ Yg
    out = {}
    for C in Cs:
        coef = V @ (A / (w + lam_of(C, n))[:, None])
        out[C] = Xt @ coef
    return out


def predict_ls(G, X, beta, gamma, Us, y, q, Cs):
    """Decision values for every C in Cs (dict C -> n_te x q), Us=None: scalar kernel ridge (all columns)."""
    n = len(y)
    Y = np.eye(q)[y]; ybar = Y.mean(0); Yc = Y - ybar
    Gbar = sum(b * g for b, g in zip(beta, G)); Xbar = sum(b * x for b, x in zip(beta, X))
    nte = X[0].shape[0]
    F = {C: np.tile(ybar, (nte, 1)) for C in Cs}
    if Us is None:                                 # scalar MKL ridge on kbar, all q columns
        res = ridge_group(Gbar, Xbar, Yc, n, Cs)
        for C in Cs:
            F[C] += res[C]
        return F
    Ucat = np.hstack([U for U in Us if U.shape[1]])
    rest = null_space(Ucat.T)
    for m, U in enumerate(Us):
        if U.shape[1] == 0 or (beta[m] <= 0 and gamma <= 0):
            continue
        res = ridge_group(beta[m] * G[m] + gamma * Gbar, beta[m] * X[m] + gamma * Xbar, Yc @ U, n, Cs)
        for C in Cs:
            F[C] += res[C] @ U.T
    if gamma > 0 and rest.shape[1]:
        res = ridge_group(gamma * Gbar, gamma * Xbar, Yc @ rest, n, Cs)
        for C in Cs:
            F[C] += res[C] @ rest.T
    return F


def bases_for(kind, Zs, y, q, beta, ranks, seed):
    M = len(Zs)
    Cm = discriminative_matrices(Zs, y, q)
    Cw = [M * b * C for b, C in zip(beta, Cm)]     # beta-weighted discriminative matrices (uniform beta: unchanged)
    mode = dict(joint="joint", indep="independent")[kind]
    return output_bases(Cw, q, mode, ranks, seed=seed)[0]


def f1(y, p):
    return f1_score(y, p, average="macro")


# method -> (basis kind or None for scalar, beta rule, gamma grid)
VARIANTS = {
    "LS-J":        ("joint", "unif",  [0.0]),
    "LS-J-align":  ("joint", "align", [0.0]),
    "LS-Indep":    ("indep", "unif",  [0.0]),
    "DCLR-2":      ("joint", "align", GAMMAS),
}
SCALAR = {"KRR-Avg": "unif", "KRR-Align": "align"}


def eval_variants(Zs, y, q, G, X, Xte_y, ranks, seed, variants, cache=None):
    """Return {(method, gamma, C): (predictions)} for given train/test features (cross-Grams X)."""
    out = {}
    betas = {"unif": np.full(len(Zs), 1.0 / len(Zs)), "align": align_beta(G, y, q)}
    for meth in variants:
        kind, brule, gs = VARIANTS[meth]
        beta = betas[brule]
        Us = bases_for(kind, Zs, y, q, beta, ranks, seed)
        for g in gs:
            F = predict_ls(G, X, beta, g, Us, y, q, CGRID)
            for C in CGRID:
                out[(meth, g, C)] = F[C].argmax(1)
    for meth, brule in SCALAR.items():
        if meth in variants or variants == "all":
            pass
    return out, betas


def run_ds(name, root, outfile):
    X, y, spec, max_n, nyst = get_data(name, root)
    q = int(y.max() + 1); d = X.shape[1]
    done = set()
    if os.path.exists(outfile):
        done = {(json.loads(l)["dataset"], json.loads(l)["split"]) for l in open(outfile)}
    fh = open(outfile, "a")
    for s, (tr, te) in enumerate(splits(y, max_n)):
        if (name, s) in done:
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]
        ranks = ranks_even(q, len(spec))
        feats = make_feats(spec, Xtr, nyst, 100 * s)
        Ztr = [f.transform(Xtr) for f in feats]; Zte = [f.transform(Xte) for f in feats]
        inner = list(StratifiedKFold(3, shuffle=True, random_state=s).split(Xtr, ytr))
        inner_feats = [make_feats(spec, Xtr[a], nyst, 100 * s + 7) for a, b in inner]

        # ---------- inner CV scores: {(method, gamma, C or (gk, C)) : [fold f1]}
        sc_in = {}
        for (a, b), ff in zip(inner, inner_feats):
            Za = [f.transform(Xtr[a]) for f in ff]; Zb = [f.transform(Xtr[b]) for f in ff]
            G, Xc = grams(Za, Zb)
            res, betas = eval_variants(Za, ytr[a], q, G, Xc, None, ranks, s, list(VARIANTS))
            for k, p in res.items():
                sc_in.setdefault(k, []).append(f1(ytr[b], p))
            for meth, brule in SCALAR.items():
                F = predict_ls(G, Xc, betas[brule], 0.0, None, ytr[a], q, CGRID)
                for C in CGRID:
                    sc_in.setdefault((meth, 0.0, C), []).append(f1(ytr[b], F[C].argmax(1)))
            # scalar RBF kernel ridge on the raw inputs
            for gk in RBFG:
                Ka = _rbf(Xtr[a], Xtr[a], gk / d); Kb = _rbf(Xtr[b], Xtr[a], gk / d)
                mu = Ka.mean(0); n_a = len(a)
                Kc = Ka - mu[None] - Ka.mean(1)[:, None] + Ka.mean()
                Xk = Kb - Kb.mean(1)[:, None] - mu[None] + Ka.mean()
                Y = np.eye(q)[ytr[a]]; Yc = Y - Y.mean(0)
                res = ridge_group(Kc, Xk, Yc, n_a, CGRID)
                for C in CGRID:
                    sc_in.setdefault(("KRR-RBF", gk, C), []).append(f1(ytr[b], (res[C] + Y.mean(0)).argmax(1)))

        # ---------- refit on the full training set with the CV-selected hyper-parameters
        G, Xc = grams(Ztr, Zte)
        full, betas = eval_variants(Ztr, ytr, q, G, Xc, None, ranks, s, list(VARIANTS))
        recs = []
        methods = list(VARIANTS) + list(SCALAR) + ["KRR-RBF"]
        for meth in methods:
            keys = [k for k in sc_in if k[0] == meth]
            best = max(keys, key=lambda k: (np.mean(sc_in[k]), -keys.index(k) * 1e-9))
            _, g, C = best
            if meth in VARIANTS:
                pred = full[(meth, g, C)]
                kind, brule, _ = VARIANTS[meth]
                Us = bases_for(kind, Ztr, ytr, q, betas[brule], ranks, s)
                extra = dict(gamma=g, C=C, coverage=coverage(Us), beta=betas[brule].tolist(),
                             n_coef=int(sum(Z.shape[1] * U.shape[1] for Z, U in zip(Ztr, Us)) + q
                                        + (sum(Z.shape[1] for Z in Ztr) * q if g > 0 else 0)))
            elif meth in SCALAR:
                F = predict_ls(G, Xc, betas[SCALAR[meth]], 0.0, None, ytr, q, [C])
                pred = F[C].argmax(1); extra = dict(C=C, n_coef=int(len(ytr) * q + q))
            else:
                Ka = _rbf(Xtr, Xtr, g / d); Kb = _rbf(Xte, Xtr, g / d); mu = Ka.mean(0)
                Kc = Ka - mu[None] - Ka.mean(1)[:, None] + Ka.mean()
                Xk = Kb - Kb.mean(1)[:, None] - mu[None] + Ka.mean()
                Y = np.eye(q)[ytr]; Yc = Y - Y.mean(0)
                res = ridge_group(Kc, Xk, Yc, len(ytr), [C])
                pred = (res[C] + Y.mean(0)).argmax(1); extra = dict(C=C, gk=g, n_coef=int(len(ytr) * q + q))
            r = dict(dataset=name, split=s, method=meth, f1=f1(yte, pred), acc=accuracy_score(yte, pred))
            r.update(extra); recs.append(r)
        for r in recs:
            fh.write(json.dumps(r) + "\n")
        fh.flush()
        print(name, s, {r["method"]: round(r["f1"], 3) for r in recs}, round(time.time() - t0, 1), flush=True)
    fh.close()


def _rbf(A, B, g):
    a2 = (A * A).sum(1)[:, None]; b2 = (B * B).sum(1)[None]
    return np.exp(-g * np.maximum(a2 + b2 - 2 * A @ B.T, 0.0))


if __name__ == "__main__":
    root = sys.argv[1]
    for nm in sys.argv[2:]:
        run_ds(nm, root, f"results_ls{os.environ.get('SUF','')}.jsonl")
