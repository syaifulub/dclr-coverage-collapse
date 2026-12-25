"""New experiments for the revision (answers to reviewer points 1-3).

  python run_new.py link  <uci_root> <dataset> ...   # E2/E3: objective vs macro-F1 over allocations, validation-driven selection
  python run_new.py eff   <uci_root> <dataset> ...   # E1: size / time of deployed models vs RBF-SVC

Splits, kernels and Nystroem settings are identical to run.py / run_uci.py (10 stratified 70/30
outer splits; datasets with more than 2000 samples use a fresh 2000-sample stratified subsample).
The regularisation constant C of each (dataset, split) is the one that DCLR-J selected in the
original protocol (results_uci.jsonl / results_real.jsonl), so that allocations are compared at
equal C and the only thing that varies is the output basis.
"""
import sys, json, time, os
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score
from dclr import (KernelFeatures, discriminative_matrices, output_bases, ranks_even,
                  MVKClassifier, joint_ascent, coverage)
from run import make_feats, C_SVC
from datasets import REAL
from uci8 import load as load_uci

MAX_N, EXACT_MAX, N_LANDMARKS = 2000, 800, 400
N_RAND = 8


def get_data(name, root):
    if name in REAL:
        X, y, spec = REAL[name]()
        return X, y, spec, None, None
    X, y, spec = load_uci(name, root)
    n_tr = 0.7 * min(len(y), MAX_N)
    return X, y, spec, MAX_N, (None if n_tr <= EXACT_MAX else N_LANDMARKS)


def splits(y, max_n, n_splits=10):
    """Outer splits; the first ten are the same for any n_splits >= 10 (same random stream)."""
    if max_n is not None and len(y) > max_n:
        n_tr = int(round(0.7 * max_n))
        sss = StratifiedShuffleSplit(n_splits=n_splits, train_size=n_tr, test_size=max_n - n_tr, random_state=0)
    else:
        sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.3, random_state=0)
    return sss.split(np.zeros(len(y)), y)


def stored_C(name):
    out = {}
    for fn in ("results_uci.jsonl", "results_real.jsonl"):
        if os.path.exists(fn):
            for l in open(fn):
                r = json.loads(l)
                if r["dataset"] == name and r["method"] == "DCLR-J":
                    out[r["split"]] = r["C"]
    return out


def greedy_owner(S, ranks):
    """Greedy allocation: repeatedly take the largest remaining score s_jm among free slots."""
    R, M = S.shape
    cap = list(ranks); owner = -np.ones(R, int); order = np.dstack(np.unravel_index(np.argsort(-S, axis=None), S.shape))[0]
    for j, m in order:
        if owner[j] < 0 and cap[m] > 0:
            owner[j] = m; cap[m] -= 1
    return owner


def bases(Cs, q, kind, ranks, seed):
    """Candidate output bases. kinds: dclr (exact), greedy, dclr_a, joint, indep, randK"""
    if kind == "greedy":
        _, info = output_bases(Cs, q, "dclr", ranks)
        Q, S = info["Q"], info["S"]
        ow = greedy_owner(S, ranks)
        return [Q[:, ow == m] for m in range(len(Cs))]
    if kind.startswith("rand"):
        return output_bases(Cs, q, "random", ranks, seed=int(kind[4:]))[0]
    mode = dict(dclr="dclr", dclr_a="dclr_a", joint="joint", indep="independent")[kind]
    return output_bases(Cs, q, mode, ranks, seed=0)[0]


def J_of(Us, Cs):
    return float(sum(np.trace(U.T @ C @ U) for U, C in zip(Us, Cs) if U.shape[1]))


KINDS = ["dclr", "greedy", "dclr_a", "joint", "indep"] + [f"rand{k}" for k in range(N_RAND)]


def mvk_f1(Z, y, Us, q, C, Zt, yt):
    clf = MVKClassifier(C=C).fit(Z, Us, y, q)
    p = clf.predict(Zt)
    return f1_score(yt, p, average="macro"), accuracy_score(yt, p)


def link(name, root, out):
    X, y, spec, max_n, nyst = get_data(name, root)
    q = int(y.max() + 1); Cstore = stored_C(name)
    done = set()
    if os.path.exists(out):
        done = {(json.loads(l)["dataset"], json.loads(l)["split"]) for l in open(out)}
    fh = open(out, "a")
    for s, (tr, te) in enumerate(splits(y, max_n)):
        if (name, s) in done:
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]; C = Cstore[s]
        feats = make_feats(spec, Xtr, nyst, 100 * s)
        Z = [f.transform(Xtr) for f in feats]; Zt = [f.transform(Xte) for f in feats]
        ranks = ranks_even(q, len(feats))
        Cs = discriminative_matrices(Z, ytr, q)
        rec = dict(dataset=name, split=s, C=C, cand={})
        for kind in KINDS:
            Us = bases(Cs, q, kind, ranks, s)
            f1, acc = mvk_f1(Z, ytr, Us, q, C, Zt, yte)
            rec["cand"][kind] = dict(J=J_of(Us, Cs), f1=f1, acc=acc, cov=coverage(Us))
        # validation-driven selection of the allocation (single stratified 70/30 hold-out inside the training set)
        sub = StratifiedShuffleSplit(1, test_size=0.3, random_state=s).split(Xtr, ytr)
        a, b = next(iter(sub))
        Za, Zb = [z[a] for z in Z], [z[b] for z in Z]
        Ca = discriminative_matrices(Za, ytr[a], q)
        vf = {}
        for kind in KINDS:
            Us = bases(Ca, q, kind, ranks, s)
            vf[kind] = mvk_f1(Za, ytr[a], Us, q, C, Zb, ytr[b])[0]
        best = max(vf, key=vf.get)
        rec["val_f1"] = vf; rec["val_pick"] = best
        rec["time"] = time.time() - t0
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(name, s, best, round(rec["time"], 1), flush=True)
    fh.close()


def nbytes_map(feats):
    return int(sum(f.L.size + f.proj.size for f in feats))


def eff(name, root, out):
    X, y, spec, max_n, nyst = get_data(name, root)
    q = int(y.max() + 1); Cstore = stored_C(name); d = X.shape[1]
    fh = open(out, "a")
    for s, (tr, te) in enumerate(splits(y, max_n)):
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]; C = Cstore[s]
        gs = GridSearchCV(SVC(kernel="rbf"), dict(C=C_SVC, gamma=[g / d for g in (0.25, 1, 4)]),
                          cv=StratifiedKFold(3, shuffle=True, random_state=s), scoring="f1_macro").fit(Xtr, ytr)
        bp = gs.best_params_
        t = time.time(); svc = SVC(kernel="rbf", **bp).fit(Xtr, ytr); tf = time.time() - t
        t = time.time(); p = svc.predict(Xte); tp = time.time() - t
        rows = [dict(method="RBF-SVC", f1=f1_score(yte, p, average="macro"), t_fit=tf, t_pred=tp,
                     n_coef=int(svc.dual_coef_.size + svc.intercept_.size), n_store=int(svc.support_vectors_.size),
                     n_sv=int(len(svc.support_))) ]
        for meth, kind in (("Shared-MVK", "shared"), ("Indep-LR", "indep"), ("DCLR-J", "joint")):
            t = time.time()
            feats = make_feats(spec, Xtr, nyst, 100 * s)
            Z = [f.transform(Xtr) for f in feats]
            ranks = ranks_even(q, len(feats))
            Cs = discriminative_matrices(Z, ytr, q)
            if kind == "shared":
                Us = output_bases(Cs, q, "shared")[0]
            else:
                Us = bases(Cs, q, kind, ranks, s)
            clf = MVKClassifier(C=C).fit(Z, Us, ytr, q)
            tf = time.time() - t
            t = time.time(); pr = clf.predict([f.transform(Xte) for f in feats]); tp = time.time() - t
            rows.append(dict(method=meth, f1=f1_score(yte, pr, average="macro"), t_fit=tf, t_pred=tp,
                             n_coef=int(clf.n_params), n_store=nbytes_map(feats), n_sv=0))
        for r in rows:
            r.update(dataset=name, split=s, q=q, d=d, n_tr=len(ytr), n_te=len(yte))
            fh.write(json.dumps(r) + "\n")
        fh.flush(); print(name, s, flush=True)
    fh.close()


if __name__ == "__main__":
    mode, root = sys.argv[1], sys.argv[2]
    for nm in sys.argv[3:]:
        {"link": lambda n: link(n, root, f"results_link{os.environ.get('SUF','')}.jsonl"),
         "eff": lambda n: eff(n, root, f"results_eff{os.environ.get('SUF','')}.jsonl")}[mode](nm)
