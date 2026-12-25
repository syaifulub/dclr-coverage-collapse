"""Learning-curve and label-noise study.

  python run_lc.py <uci_root> <dataset> ...      (SUF env var sets the output suffix)

Settings: k training observations per class (k in 5, 10, 20, 50; clean labels) and k = 50 with
10% or 30% of the training labels replaced by a uniformly drawn other class (test labels clean).
A class with fewer observations contributes floor(0.7 n_c) to training. Test set: the remaining
observations, capped at a stratified 2000. Ten repetitions per setting. Kernels, Nystroem rule
(400 landmarks when n_train > 800), C grids and inner stratified 3-fold selection as in run.py.
"""
import sys, json, time, os
import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score
from dclr import discriminative_matrices, output_bases, ranks_even, MVKClassifier, coverage
from run import make_feats, fit_mvk, C_MVK, C_SVC
from datasets import REAL
from uci8 import load as load_uci

SETTINGS = [(5, 0.0), (10, 0.0), (20, 0.0), (50, 0.0), (50, 0.1), (50, 0.3)]
MVK = {"Shared-MVK": "shared", "Indep-LR": "independent", "DCLR-J": "joint"}
EXACT_MAX, N_LANDMARKS, TEST_MAX = 800, 400, 2000


def data(name, root):
    return REAL[name]() if name in REAL else load_uci(name, root)


def split(y, k, rng):
    tr = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        tr.extend(rng.choice(idx, min(k, int(np.floor(0.7 * len(idx)))), replace=False))
    tr = np.array(sorted(tr)); te = np.setdiff1d(np.arange(len(y)), tr)
    if len(te) > TEST_MAX:
        te, _ = train_test_split(te, train_size=TEST_MAX, stratify=y[te], random_state=int(rng.integers(1 << 30)))
    return tr, np.sort(te)


def corrupt(y, q, rate, rng):
    y = y.copy(); flip = rng.random(len(y)) < rate
    y[flip] = (y[flip] + rng.integers(1, q, flip.sum())) % q
    return y, int(flip.sum())


def run_ds(name, root, out):
    X, y, spec = data(name, root)
    q = int(y.max() + 1); d = X.shape[1]
    done = set()
    if os.path.exists(out):
        done = {(r["dataset"], r["k"], r["noise"], r["split"]) for r in map(json.loads, open(out))}
    fh = open(out, "a")
    for k, noise in SETTINGS:
        for s in range(10):
            if (name, k, noise, s) in done:
                continue
            t0 = time.time()
            rng = np.random.default_rng(1000 * k + int(100 * noise) * 7 + s)
            tr, te = split(y, k, rng)
            ytr, yte = y[tr], y[te]
            if noise > 0:
                ytr, nflip = corrupt(ytr, q, noise, rng)
            sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            nyst = None if len(tr) <= EXACT_MAX else N_LANDMARKS
            cv = StratifiedKFold(3, shuffle=True, random_state=s)
            inner = list(cv.split(Xtr, ytr))
            feats = make_feats(spec, Xtr, nyst, 100 * s)
            Ztr = [f.transform(Xtr) for f in feats]; Zte = [f.transform(Xte) for f in feats]
            inner_feats = [make_feats(spec, Xtr[a], nyst, 100 * s + 7) for a, b in inner]
            recs = []
            # scalar baselines
            gs = GridSearchCV(SVC(kernel="rbf"), dict(C=C_SVC, gamma=[g / d for g in (0.25, 1, 4)]),
                              cv=cv, scoring="f1_macro").fit(Xtr, ytr)
            recs.append(("RBF-SVC", gs.predict(Xte), {}))
            Y = np.eye(q)[ytr]; L = Y @ Y.T; n = len(ytr); H = np.eye(n) - 1 / n; HLH = H @ L @ H
            al = []
            for Z in Ztr:
                Kc = H @ (Z @ Z.T) @ H
                al.append(max((Kc * L).sum() / (np.linalg.norm(Kc) * np.linalg.norm(HLH)), 0))
            beta = np.array(al) / sum(al) if sum(al) > 0 else np.full(len(Ztr), 1 / len(Ztr))
            Gtr = sum(b * Z @ Z.T for b, Z in zip(beta, Ztr)); Gte = sum(b * Zt @ Z.T for b, Z, Zt in zip(beta, Ztr, Zte))
            gs = GridSearchCV(SVC(kernel="precomputed"), dict(C=C_SVC), cv=cv, scoring="f1_macro").fit(Gtr, ytr)
            recs.append(("AlignMKL-SVC", gs.predict(Gte), {}))
            # matrix-valued models
            for meth, mode in MVK.items():
                scores = []
                for C in C_MVK:
                    f1s = []
                    for (a, b), ff in zip(inner, inner_feats):
                        clf, _, _ = fit_mvk(ff, Xtr[a], ytr[a], q, mode, False, C, s)
                        f1s.append(f1_score(ytr[b], clf.predict([f.transform(Xtr[b]) for f in ff]), average="macro"))
                    scores.append(np.mean(f1s))
                Cb = C_MVK[int(np.argmax(scores))]
                Us, _ = output_bases(discriminative_matrices(Ztr, ytr, q), q, mode, ranks_even(q, len(feats)), seed=s)
                clf = MVKClassifier(C=Cb).fit(Ztr, Us, ytr, q)
                recs.append((meth, clf.predict(Zte), dict(C=Cb, coverage=coverage(Us), n_coef=int(clf.n_params))))
            for meth, p, extra in recs:
                r = dict(dataset=name, k=k, noise=noise, split=s, method=meth, n_tr=len(tr), n_te=len(te),
                         f1=f1_score(yte, p, average="macro"), acc=accuracy_score(yte, p))
                r.update(extra); fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(name, k, noise, s, {m: round(f1_score(yte, p, average="macro"), 3) for m, p, _ in recs},
                  round(time.time() - t0, 1), flush=True)
    fh.close()


if __name__ == "__main__":
    root = sys.argv[1]
    for nm in sys.argv[2:]:
        run_ds(nm, root, f"results_lc{os.environ.get('SUF', '')}.jsonl")
