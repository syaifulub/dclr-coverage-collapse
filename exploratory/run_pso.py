"""PSO-tuned multiple-kernel SVC versus random search and grid search at equal budgets.

  python run_pso.py <uci_root> <dataset> ...      (SUF env var sets the output suffix)

Base model: SVC (LIBSVM, one-vs-one, hinge) on K = sum_m beta_m k_m / s_m with the three base kernels
of the main experiments (RBF, linear, quadratic polynomial), each scaled by its mean training diagonal.
Search space (6 dimensions): log10 C in [-2, 3]; log2 of the RBF and polynomial gamma multipliers in
[-3, 3] (gamma = 2^a / d); raw weights w in [0, 1]^3, beta = w / sum(w).
Objective: inner stratified 3-fold macro-F1 (folds of the main protocol).
Methods (evaluations of the objective):
  Avg-MKL      : beta = 1/3, gammas = 1/d, C in {0.1, 1, 10, 100}                       (4)
  Grid-MKL     : beta = 1/3, C in 10^{-1..3} x common gamma multiplier 2^{-2,-1,0,1,2}   (25)
  RS-MKL       : uniform random search over the 6-dim box                                (64)
  PSO-MKL      : global-best PSO, 8 particles x 8 iterations, w=0.7, c1=c2=1.5           (64)
Same outer splits, subsampling and standardisation as run_new.py. Exact kernels (no Nystroem).
"""
import sys, json, time, os
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score
from run_new import get_data, splits

LO = np.array([-2.0, -3.0, -3.0, 0.0, 0.0, 0.0]); HI = np.array([3.0, 3.0, 3.0, 1.0, 1.0, 1.0])
N_PART, N_IT, N_RS = 8, 8, 64


class Kern:
    """Base matrices on the full (outer) training set and the test set; kernels for any parameters."""
    def __init__(self, Xtr, Xte):
        self.d = Xtr.shape[1]
        sq = (Xtr * Xtr).sum(1)
        self.D = np.maximum(sq[:, None] + sq[None] - 2 * Xtr @ Xtr.T, 0)
        self.L = Xtr @ Xtr.T
        sqt = (Xte * Xte).sum(1)
        self.Dt = np.maximum(sqt[:, None] + sq[None] - 2 * Xte @ Xtr.T, 0)
        self.Lt = Xte @ Xtr.T

    def mats(self, p, rows, cols, test=False):
        """Combined kernel between `rows` (index set of train, or test) and train `cols`."""
        logC, ar, ap, *w = p
        gr, gp = 2.0 ** ar / self.d, 2.0 ** ap / self.d
        w = np.asarray(w); beta = w / w.sum() if w.sum() > 1e-12 else np.full(3, 1 / 3)
        Lcc = self.L[np.ix_(cols, cols)]
        s = [1.0, np.mean(np.diag(Lcc)), np.mean((gp * np.diag(Lcc) + 1) ** 2)]   # mean-diagonal scales
        if test:
            D, L = self.Dt[:, cols], self.Lt[:, cols]
        else:
            D, L = self.D[np.ix_(rows, cols)], self.L[np.ix_(rows, cols)]
        return (beta[0] * np.exp(-gr * D) / s[0] + beta[1] * L / s[1] + beta[2] * (gp * L + 1) ** 2 / s[2]), 10.0 ** logC, beta


def cv_score(K, p, ytr, folds):
    f = []
    for a, b in folds:
        Ka, C, _ = K.mats(p, a, a); Kb, _, _ = K.mats(p, b, a)
        clf = SVC(kernel="precomputed", C=C).fit(Ka, ytr[a])
        f.append(f1_score(ytr[b], clf.predict(Kb), average="macro"))
    return float(np.mean(f))


def pso(obj, rng):
    x = rng.uniform(LO, HI, (N_PART, 6)); v = rng.uniform(-(HI - LO), HI - LO, (N_PART, 6)) * 0.1
    fx = np.array([obj(xi) for xi in x]); pb, pf = x.copy(), fx.copy()
    g = pb[pf.argmax()].copy(); gf = pf.max(); hist = [gf]
    for _ in range(N_IT - 1):
        r1, r2 = rng.random((N_PART, 6)), rng.random((N_PART, 6))
        v = 0.7 * v + 1.5 * r1 * (pb - x) + 1.5 * r2 * (g - x)
        v = np.clip(v, -(HI - LO) * 0.5, (HI - LO) * 0.5)
        x = np.clip(x + v, LO, HI)
        fx = np.array([obj(xi) for xi in x])
        imp = fx > pf; pb[imp], pf[imp] = x[imp], fx[imp]
        if pf.max() > gf:
            gf = pf.max(); g = pb[pf.argmax()].copy()
        hist.append(gf)
    return g, gf, hist


def run_ds(name, root, out):
    X, y, spec, max_n, nyst = get_data(name, root)
    done = set()
    if os.path.exists(out):
        done = {(r["dataset"], r["split"]) for r in map(json.loads, open(out))}
    fh = open(out, "a")
    for s, (tr, te) in enumerate(splits(y, max_n)):
        if (name, s) in done:
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]
        K = Kern(Xtr, Xte)
        folds = list(StratifiedKFold(3, shuffle=True, random_state=s).split(Xtr, ytr))
        obj = lambda p: cv_score(K, p, ytr, folds)
        rng = np.random.default_rng(1000 + s)
        cand = {}
        cand["Avg-MKL"] = max(([np.log10(C), 0, 0, 1, 1, 1] for C in (0.1, 1, 10, 100)), key=obj)
        cand["Grid-MKL"] = max(([lc, a, a, 1, 1, 1] for lc in (-1, 0, 1, 2, 3) for a in (-2, -1, 0, 1, 2)), key=obj)
        rs = rng.uniform(LO, HI, (N_RS, 6)); rsf = [obj(p) for p in rs]
        cand["RS-MKL"] = list(rs[int(np.argmax(rsf))])
        g, gf, hist = pso(obj, rng)
        cand["PSO-MKL"] = list(g)
        allidx = np.arange(len(ytr))
        rec = dict(dataset=name, split=s, pso_hist=hist, res={})
        for m, p in cand.items():
            Ka, C, beta = K.mats(p, allidx, allidx); Kt, _, _ = K.mats(p, None, allidx, test=True)
            pred = SVC(kernel="precomputed", C=C).fit(Ka, ytr).predict(Kt)
            rec["res"][m] = dict(f1=f1_score(yte, pred, average="macro"), acc=accuracy_score(yte, pred),
                                 cv=obj(p), params=[float(v) for v in p], beta=[float(b) for b in beta])
        rec["time"] = time.time() - t0
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(name, s, {m: round(r["f1"], 3) for m, r in rec["res"].items()}, round(rec["time"], 1), flush=True)
    fh.close()


if __name__ == "__main__":
    root = sys.argv[1]
    for nm in sys.argv[2:]:
        run_ds(nm, root, f"results_pso{os.environ.get('SUF', '')}.jsonl")
