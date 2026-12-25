"""Improvement study: stronger base kernels, adaptive ranks refined by joint ascent, and a one-vs-one
hinge-loss version of the complementary model. Main protocol (same outer splits, standardisation,
Nystroem rule, inner stratified 3-fold selection of C).

Kernel sets for the eleven single-view datasets (Digits-MV keeps its three per-view RBF kernels):
  MS  : RBF with gamma in {0.25, 1, 4} / d                          (methods: DCLR-AJ, DCLR-J-OvO)
  MSL : MS plus a Laplacian kernel exp(-||x-z||_1 / d)               (all methods below)
Methods:
  AvgMKL-SVC, AlignMKL-SVC : LIBSVM (one-vs-one, hinge) on the equal / alignment-weighted kernel sum
  Shared-MVK, DCLR-J       : Weston-Watkins squared hinge, as in the main experiments
  DCLR-AJ                  : each leading direction of sum_m C_m assigned to the kernel with the largest
                             discriminative share (adaptive ranks), then refined by joint ascent
  DCLR-J-OvO               : DCLR-J bases; for each class pair (i, j) a binary LIBSVM classifier with the
                             scalar kernel that the matrix-valued kernel induces along e_i - e_j,
                             k_ij = sum_m w_m k_m,  w_m = ||U_m^T (e_i - e_j)||^2 / sum_l ||U_l^T (e_i - e_j)||^2;
                             majority vote (ties: summed decision values)

  python run_imp.py <MS|MSL> <uci_root> <dataset> ...    (SUF env var sets the output suffix)
"""
import sys, os, json, time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score
from dclr import discriminative_matrices, output_bases, joint_ascent, ranks_even, MVKClassifier, coverage
from run import make_feats, C_MVK, C_SVC
from run_new import get_data, splits


def spec_for(opt, X):
    d = X.shape[1]
    s = [("rbf", g / d, None) for g in (0.25, 1.0, 4.0)]
    return s + [("lap", 1.0 / d, None)] if opt == "MSL" else s


def bases(Z, y, q, kind):
    Cs = discriminative_matrices(Z, y, q); r = ranks_even(q, len(Z))
    if kind == "shared":
        return output_bases(Cs, q, "shared", r)[0]
    if kind == "joint":
        return output_bases(Cs, q, "joint", r)[0]
    if kind == "random":
        return output_bases(Cs, q, "random", r, seed=0)[0]
    if kind == "indep":
        return output_bases(Cs, q, "independent", r)[0]
    if kind == "aj":
        U0 = output_bases(Cs, q, "dclr_a", r)[0]
        return joint_ascent(Cs, U0, q)[0]
    raise ValueError(kind)


OVO = {"DCLR-J-OvO": "joint", "Random-OvO": "random", "Indep-OvO": "indep"}


def grams(Za, Zb):
    return [A @ A.T for A in Za], [B @ A.T for A, B in zip(Za, Zb)]


def align_beta(G, y, q):
    Y = np.eye(q)[y]; L = Y @ Y.T; n = len(y); H = np.eye(n) - 1.0 / n; HLH = H @ L @ H
    al = []
    for K in G:
        Kc = H @ K @ H
        al.append(max((Kc * L).sum() / (np.linalg.norm(Kc) * np.linalg.norm(HLH) + 1e-300), 0.0))
    al = np.array(al)
    return al / al.sum() if al.sum() > 0 else np.full(len(G), 1.0 / len(G))


def ovo_predict(G, Gx, Us, y, q, Cs):
    """Return {C: predictions} for the pairwise model with induced kernels."""
    E = np.eye(q); M = len(G)
    nte = Gx[0].shape[0]
    votes = {C: np.zeros((nte, q)) for C in Cs}; score = {C: np.zeros((nte, q)) for C in Cs}
    for i in range(q):
        for j in range(i + 1, q):
            d = E[i] - E[j]
            w = np.array([np.sum((U.T @ d) ** 2) if U.shape[1] else 0.0 for U in Us])
            w = w / w.sum() if w.sum() > 1e-12 else np.full(M, 1.0 / M)
            idx = np.flatnonzero((y == i) | (y == j)); yy = (y[idx] == i).astype(int)
            Kp = sum(wm * g[np.ix_(idx, idx)] for wm, g in zip(w, G) if wm > 0)
            Kx = sum(wm * g[:, idx] for wm, g in zip(w, Gx) if wm > 0)
            for C in Cs:
                f = SVC(kernel="precomputed", C=C).fit(Kp, yy).decision_function(Kx)
                win_i = f > 0
                votes[C][win_i, i] += 1; votes[C][~win_i, j] += 1
                score[C][:, i] += f; score[C][:, j] -= f
    return {C: (votes[C] + 1e-6 * score[C]).argmax(1) for C in Cs}


def run_ds(opt, name, root, out):
    X, y, spec0, max_n, nyst = get_data(name, root)
    q = int(y.max() + 1)
    spec = spec0 if name == "Digits-MV" else spec_for(opt, X)
    methods = ["DCLR-AJ", "DCLR-J-OvO"]
    if os.environ.get("CTRL"):
        methods = ["Random-OvO", "Indep-OvO"]
    elif opt == "MSL":
        methods = ["AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "DCLR-J"] + methods
    if name == "Digits-MV" and opt == "MSL" and not os.environ.get("CTRL"):
        return                                   # kernels unchanged: MS run covers Digits-MV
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
        feats = make_feats(spec, Xtr, nyst, 100 * s)
        Ztr = [f.transform(Xtr) for f in feats]; Zte = [f.transform(Xte) for f in feats]
        inner = list(StratifiedKFold(3, shuffle=True, random_state=s).split(Xtr, ytr))
        scores = {}
        for a, b in inner:
            ff = make_feats(spec, Xtr[a], nyst, 100 * s + 7)
            Za = [f.transform(Xtr[a]) for f in ff]; Zb = [f.transform(Xtr[b]) for f in ff]
            G, Gx = grams(Za, Zb); ya, yb = ytr[a], ytr[b]
            for m in methods:
                if m in ("AvgMKL-SVC", "AlignMKL-SVC"):
                    beta = np.full(len(G), 1 / len(G)) if m == "AvgMKL-SVC" else align_beta(G, ya, q)
                    K = sum(bm * g for bm, g in zip(beta, G)); Kx = sum(bm * g for bm, g in zip(beta, Gx))
                    for C in C_SVC:
                        scores.setdefault((m, C), []).append(f1_score(yb, SVC(kernel="precomputed", C=C).fit(K, ya).predict(Kx), average="macro"))
                elif m.endswith("-OvO"):
                    Us = bases(Za, ya, q, OVO[m])
                    for C, p in ovo_predict(G, Gx, Us, ya, q, C_SVC).items():
                        scores.setdefault((m, C), []).append(f1_score(yb, p, average="macro"))
                else:
                    Us = bases(Za, ya, q, {"Shared-MVK": "shared", "DCLR-J": "joint", "DCLR-AJ": "aj"}[m])
                    for C in C_MVK:
                        p = MVKClassifier(C=C).fit(Za, Us, ya, q).predict(Zb)
                        scores.setdefault((m, C), []).append(f1_score(yb, p, average="macro"))
        G, Gx = grams(Ztr, Zte)
        recs = []
        for m in methods:
            Cb = max((k for k in scores if k[0] == m), key=lambda k: np.mean(scores[k]))[1]
            extra = {}
            if m in ("AvgMKL-SVC", "AlignMKL-SVC"):
                beta = np.full(len(G), 1 / len(G)) if m == "AvgMKL-SVC" else align_beta(G, ytr, q)
                K = sum(bm * g for bm, g in zip(beta, G)); Kx = sum(bm * g for bm, g in zip(beta, Gx))
                pred = SVC(kernel="precomputed", C=Cb).fit(K, ytr).predict(Kx); extra["beta"] = beta.tolist()
            elif m.endswith("-OvO"):
                Us = bases(Ztr, ytr, q, OVO[m])
                pred = ovo_predict(G, Gx, Us, ytr, q, [Cb])[Cb]
            else:
                Us = bases(Ztr, ytr, q, {"Shared-MVK": "shared", "DCLR-J": "joint", "DCLR-AJ": "aj"}[m])
                pred = MVKClassifier(C=Cb).fit(Ztr, Us, ytr, q).predict(Zte)
                extra.update(coverage=coverage(Us), ranks=[int(U.shape[1]) for U in Us])
            r = dict(dataset=name, split=s, kset=opt, method=m, C=Cb, f1=f1_score(yte, pred, average="macro"),
                     acc=accuracy_score(yte, pred)); r.update(extra); recs.append(r)
        for r in recs:
            fh.write(json.dumps(r) + "\n")
        fh.flush()
        print(opt, name, s, {r["method"]: round(r["f1"], 3) for r in recs}, round(time.time() - t0, 1), flush=True)
    fh.close()


if __name__ == "__main__":
    opt, root = sys.argv[1], sys.argv[2]
    for nm in sys.argv[3:]:
        run_ds(opt, nm, root, f"results_imp_{opt}{os.environ.get('SUF', '')}.jsonl")
