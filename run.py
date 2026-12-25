"""Experiment runner: repeated stratified outer splits, inner 3-fold CV,
identical splits for all methods. Writes one JSON line per (split, method)."""
import json, sys, time, numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from dclr import (KernelFeatures, discriminative_matrices, output_bases, ranks_even,
                  MVKClassifier, mean_overlap, coverage)

MVK_MODES = {  # name: (basis mode, balanced)
    "Shared-MVK": ("shared", False), "Indep-LR": ("independent", False),
    "Random-CLR": ("random", False), "DCLR": ("dclr", False),
    "DCLR-A": ("dclr_a", False), "DCLR-J": ("joint", False), "DCLR-B": ("dclr", True), "DCLR-AB": ("dclr_a", True)}
C_MVK = [1, 10, 100, 1000]
C_SVC = [0.1, 1, 10, 100]
TAUS = [0.0, 1.0, 4.0, np.inf]


def make_feats(spec, Xtr, nyst, seed):
    return [KernelFeatures(k, g, view=v, n_landmarks=nyst, seed=seed + i).fit(Xtr)
            for i, (k, g, v) in enumerate(spec)]


def fit_mvk(feats, Xtr, ytr, q, mode, bal, C, seed):
    Z = [f.transform(Xtr) for f in feats]
    Cs = discriminative_matrices(Z, ytr, q, balanced=bal)
    Us, info = output_bases(Cs, q, mode, ranks_even(q, len(feats)), seed=seed)
    clf = MVKClassifier(C=C).fit(Z, Us, ytr, q)
    return clf, Us, info


def metrics(y, p):
    return dict(acc=accuracy_score(y, p), f1=f1_score(y, p, average="macro"),
                ba=balanced_accuracy_score(y, p))


def run(name, X, y, spec, n_splits=10, nyst=None, methods=None, out=None, seed0=0, max_n=None):
    q = int(y.max() + 1)
    methods = methods or (["RBF-SVC", "AvgMKL-SVC", "AlignMKL-SVC"] + list(MVK_MODES) + ["DCLR-S"])
    if max_n is not None and len(y) > max_n:   # size-capped protocol: fresh stratified subsample per split
        n_tr = int(round(0.7 * max_n))
        sss = StratifiedShuffleSplit(n_splits=n_splits, train_size=n_tr, test_size=max_n - n_tr, random_state=seed0)
    else:
        sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.3, random_state=seed0)
    done = set()
    if out:
        import os
        if os.path.exists(out):
            for l in open(out):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                done.add((r["dataset"], r["split"], r["method"]))
    fh = open(out, "a") if out else None
    for s, (tr, te) in enumerate(sss.split(X, y)):
        todo = [m for m in methods if (name, s, m) not in done]
        if not todo:
            continue
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]
        d = X.shape[1]
        feats = make_feats(spec, Xtr, nyst, 100 * s)
        Ztr = [f.transform(Xtr) for f in feats]; Zte = [f.transform(Xte) for f in feats]
        inner = list(StratifiedKFold(3, shuffle=True, random_state=s).split(Xtr, ytr))
        inner_feats = [make_feats(spec, Xtr[a], nyst, 100 * s + 7) for a, b in inner]
        for meth in todo:
            t0 = time.time(); rec = dict(dataset=name, split=s, method=meth)
            if meth == "RBF-SVC":
                gs = GridSearchCV(SVC(kernel="rbf"), dict(C=C_SVC, gamma=[g / d for g in (0.25, 1, 4)]),
                                  cv=StratifiedKFold(3, shuffle=True, random_state=s), scoring="f1_macro")
                gs.fit(Xtr, ytr); pred = gs.predict(Xte); rec["C"] = gs.best_params_["C"]
            elif meth in ("AvgMKL-SVC", "AlignMKL-SVC"):
                if meth == "AvgMKL-SVC":
                    beta = np.full(len(Ztr), 1 / len(Ztr))
                else:  # centered kernel-target alignment weights (Cortes et al., 2012, 'align')
                    Y = np.eye(q)[ytr]; L = Y @ Y.T; H = np.eye(len(ytr)) - 1 / len(ytr)
                    al = []
                    for Z in Ztr:
                        Kc = H @ (Z @ Z.T) @ H
                        al.append(max((Kc * L).sum() / (np.linalg.norm(Kc) * np.linalg.norm(H @ L @ H)), 0))
                    beta = np.array(al) / sum(al); rec["beta"] = beta.tolist()
                Gtr = sum(b * Z @ Z.T for b, Z in zip(beta, Ztr))
                Gte = sum(b * Zt @ Z.T for b, Z, Zt in zip(beta, Ztr, Zte))
                gs = GridSearchCV(SVC(kernel="precomputed"), dict(C=C_SVC),
                                  cv=StratifiedKFold(3, shuffle=True, random_state=s), scoring="f1_macro")
                gs.fit(Gtr, ytr); pred = gs.predict(Gte); rec["C"] = gs.best_params_["C"]
            elif meth == "DCLR-S":
                ones = np.ones(len(spec))
                best = (-1, None, None)
                for tau in TAUS:
                    for C in C_MVK:
                        f1s = []
                        for (a, b), ff in zip(inner, inner_feats):
                            Z = [f.transform(Xtr[a]) for f in ff]
                            Us, _ = output_bases(discriminative_matrices(Z, ytr[a], q), q, "soft", tau=tau)
                            clf = MVKClassifier(C=C).fit(Z, Us, ytr[a], q, beta=ones)
                            f1s.append(f1_score(ytr[b], clf.predict([f.transform(Xtr[b]) for f in ff]), average="macro"))
                        if np.mean(f1s) > best[0] + 1e-12:
                            best = (np.mean(f1s), tau, C)
                _, tau, Cb = best
                Us, info = output_bases(discriminative_matrices(Ztr, ytr, q), q, "soft", tau=tau)
                clf = MVKClassifier(C=Cb).fit(Ztr, Us, ytr, q, beta=ones)
                pred = clf.predict(Zte)
                rec.update(C=Cb, tau=float(tau), n_params=int(clf.n_params), coverage=coverage(Us),
                           overlap=float("nan"), ranks=[int(U.shape[1]) for U in Us],
                           alpha=info["A"].tolist(), share=(info["S"] / info["lam"][:, None]).tolist())
            else:
                mode, bal = MVK_MODES[meth]
                scores = []
                for C in C_MVK:
                    f1s = []
                    for (a, b), ff in zip(inner, inner_feats):
                        clf, _, _ = fit_mvk(ff, Xtr[a], ytr[a], q, mode, bal, C, s)
                        f1s.append(f1_score(ytr[b], clf.predict([f.transform(Xtr[b]) for f in ff]), average="macro"))
                    scores.append(np.mean(f1s))
                Cb = C_MVK[int(np.argmax(scores))]
                Cs = discriminative_matrices(Ztr, ytr, q, balanced=bal)
                Us, info = output_bases(Cs, q, mode, ranks_even(q, len(feats)), seed=s)
                clf = MVKClassifier(C=Cb).fit(Ztr, Us, ytr, q)
                pred = clf.predict(Zte)
                rec.update(C=Cb, overlap=mean_overlap(Us), coverage=coverage(Us),
                           ranks=[int(U.shape[1]) for U in Us], n_params=int(clf.n_params))
                if info is not None and "J_hist" in info:
                    rec["J0"], rec["J"], rec["sweeps"] = info["J_hist"][0], info["J_hist"][-1], len(info["J_hist"]) - 1
                if info is not None:
                    rec["share"] = (info["S"] / info["lam"][:, None]).tolist()
                    rec["owner"] = info["owner"].tolist()
            rec.update(metrics(yte, pred)); rec["time"] = time.time() - t0
            line = json.dumps(rec)
            if fh: fh.write(line + "\n"); fh.flush()
            print(name, s, meth, round(rec["f1"], 4), round(rec["time"], 1), flush=True)
    if fh: fh.close()
