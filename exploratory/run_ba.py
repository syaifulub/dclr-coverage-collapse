"""Bat Algorithm (Yang 2010) for the multiple-kernel SVC of run_pso.py, same search space, objective,
splits and budget (8 bats x 8 iterations = 64 evaluations).
Settings: frequency in [0, 2], loudness A0 = 0.9 (alpha = 0.9), pulse rate r0 = 0.5 (gamma = 0.9),
local walk x_best + 0.1 * (HI - LO) * eps * mean(A), eps ~ U(-1, 1); a move is accepted if it improves
the bat's fitness and U(0,1) < A_i.

  python run_ba.py <uci_root> <dataset> ...      (SUF env var sets the output suffix)
"""
import sys, json, time, os
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score
from run_pso import Kern, cv_score, LO, HI
from run_new import get_data, splits

N_BAT, N_IT = 8, 8


def bat(obj, rng):
    x = rng.uniform(LO, HI, (N_BAT, 6)); v = np.zeros_like(x)
    fx = np.array([obj(xi) for xi in x])
    A = np.full(N_BAT, 0.9); r0 = 0.5; r = np.zeros(N_BAT)
    b = int(fx.argmax()); g, gf = x[b].copy(), fx[b]; hist = [gf]
    for t in range(1, N_IT):
        for i in range(N_BAT):
            f = 2.0 * rng.random()
            v[i] = v[i] + (x[i] - g) * f
            xn = np.clip(x[i] + v[i], LO, HI)
            if rng.random() > r[i]:
                xn = np.clip(g + 0.1 * (HI - LO) * rng.uniform(-1, 1, 6) * A.mean(), LO, HI)
            fn = obj(xn)
            if fn > fx[i] and rng.random() < A[i]:
                x[i], fx[i] = xn, fn
                A[i] *= 0.9; r[i] = r0 * (1 - np.exp(-0.9 * t))
            if fn > gf:
                g, gf = xn.copy(), fn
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
        g, gf, hist = bat(obj, np.random.default_rng(2000 + s))
        idx = np.arange(len(ytr))
        Ka, C, beta = K.mats(g, idx, idx); Kt, _, _ = K.mats(g, None, idx, test=True)
        pred = SVC(kernel="precomputed", C=C).fit(Ka, ytr).predict(Kt)
        rec = dict(dataset=name, split=s, hist=hist, res={"BA-MKL": dict(
            f1=f1_score(yte, pred, average="macro"), acc=accuracy_score(yte, pred), cv=gf,
            params=[float(v) for v in g], beta=[float(b) for b in beta])}, time=time.time() - t0)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(name, s, round(rec["res"]["BA-MKL"]["f1"], 3), round(rec["time"], 1), flush=True)
    fh.close()


if __name__ == "__main__":
    root = sys.argv[1]
    for nm in sys.argv[2:]:
        run_ds(nm, root, f"results_ba{os.environ.get('SUF', '')}.jsonl")
