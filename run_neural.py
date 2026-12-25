"""Coverage collapse in multi-branch neural networks.

Each branch b has a trained hidden layer h_b(x) = act_b(x_b A_b + a_b) (width 64) and a low-rank output head
V_b W_b^T of rank r_b (ranks as in the kernel models, sum_b r_b = q - 1); logits = sum_b h_b(x) W_b V_b^T + c.
Branches: Digits-MV, one ReLU branch per view; single-view datasets, three branches on the same input with
ReLU, tanh and linear activations (the analogue of three different kernels).
Variants (softmax cross-entropy, full-batch Adam, lr 0.01, 300 epochs, L2 1e-4; no tuning):
  N-Indep    each branch trained alone with its own free low-rank head; logits summed at test time
  N-Joint    all branches trained jointly, free low-rank heads
  N-IndepB   stage 2 of a two-stage scheme: output bases V_b fixed to the independent bases of the
             class-mean matrices C_b = Y_c^T H_b H_b^T Y_c of the N-Indep hidden representations
             (each branch its own top-r_b eigenvectors); hidden layers initialised from N-Indep, all trained
  N-DCLR     the same, with V_b fixed to the complementary DCLR-J bases of the C_b
  N-Shared   joint training with full-rank heads (V_b = I_q): a standard multi-branch network
Coverage: number of singular values > 0.5 of [Q_1 ... Q_M], Q_b an orthonormal basis of the contrast-space
projection of V_b (the measure of the kernel experiments). First five outer splits of the main protocol.

  python run_neural.py <uci_root> <dataset> ...    (SUF env var sets the output suffix)
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from dclr import discriminative_matrices, output_bases, ranks_even, coverage
from run_new import get_data, splits

H, LR, EPOCHS, L2, NSPLIT = 64, 0.01, 300, 1e-4, 5
ACT = {"relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
       "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
       "linear": (lambda z: z, lambda z: np.ones_like(z))}


class Adam:
    def __init__(self, params):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}; self.v = {k: np.zeros_like(v) for k, v in params.items()}; self.t = 0

    def step(self, params, grads, lr):
        self.t += 1
        for k in grads:
            self.m[k] = 0.9 * self.m[k] + 0.1 * grads[k]; self.v[k] = 0.999 * self.v[k] + 0.001 * grads[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t); vh = self.v[k] / (1 - 0.999 ** self.t)
            params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)


def init(branches, dims, q, ranks, rng, Vfix=None):
    p = {"c": np.zeros(q)}
    for b, (d, r) in enumerate(zip(dims, ranks)):
        p[f"A{b}"] = rng.normal(0, 1 / np.sqrt(d), (d, H)); p[f"a{b}"] = np.zeros(H)
        p[f"W{b}"] = rng.normal(0, 1 / np.sqrt(H), (H, r))
        if Vfix is None:
            p[f"V{b}"] = rng.normal(0, 1 / np.sqrt(r), (q, r))
    return p


def forward(p, Xs, acts, Vs):
    hid, pre = [], []
    F = np.tile(p["c"], (Xs[0].shape[0], 1))
    for b, (X, act) in enumerate(zip(Xs, acts)):
        Z = X @ p[f"A{b}"] + p[f"a{b}"]; Hb = ACT[act][0](Z)
        F = F + Hb @ p[f"W{b}"] @ Vs(p, b).T
        hid.append(Hb); pre.append(Z)
    return F, hid, pre


def train(Xs, y, q, acts, ranks, rng, Vfix=None, p=None, branches=None):
    """Joint training of the branches in `branches` (default all). Vfix: list of fixed q x r_b bases or None."""
    branches = list(range(len(Xs))) if branches is None else branches
    Xs_b = [Xs[b] for b in branches]; acts_b = [acts[b] for b in branches]; ranks_b = [ranks[b] for b in branches]
    if p is None:
        p = init(branches, [X.shape[1] for X in Xs_b], q, ranks_b, rng, Vfix)
    Vs = (lambda p, b: Vfix[b]) if Vfix is not None else (lambda p, b: p[f"V{b}"])
    Y = np.eye(q)[y]; n = len(y); opt = Adam(p)
    for _ in range(EPOCHS):
        F, hid, pre = forward(p, Xs_b, acts_b, Vs)
        F = F - F.max(1, keepdims=True); P = np.exp(F); P /= P.sum(1, keepdims=True)
        dF = (P - Y) / n
        g = {"c": dF.sum(0)}
        for b in range(len(Xs_b)):
            V = Vs(p, b); W = p[f"W{b}"]; Hb = hid[b]
            g[f"W{b}"] = Hb.T @ (dF @ V) + L2 * W
            if Vfix is None:
                g[f"V{b}"] = dF.T @ (Hb @ W) + L2 * p[f"V{b}"]
            dZ = (dF @ V @ W.T) * ACT[acts_b[b]][1](pre[b])
            g[f"A{b}"] = Xs_b[b].T @ dZ + L2 * p[f"A{b}"]; g[f"a{b}"] = dZ.sum(0)
        opt.step(p, g, LR)
    return p, Vs, acts_b


def predict(model, Xs):
    p, Vs, acts = model
    return forward(p, Xs, acts, Vs)[0]


def contrast_cov(Vlist, q):
    P = np.eye(q) - 1.0 / q
    Q = [np.linalg.qr(P @ V)[0][:, :V.shape[1]] for V in Vlist if V.shape[1]]
    return coverage(Q)


def run_ds(name, root, out):
    X, y, spec, max_n, nyst = get_data(name, root)
    q = int(y.max() + 1)
    if all(sp[2] is not None for sp in spec):          # real views (Digits-MV, deep embeddings)
        views = [sp[2] for sp in spec]; acts = ["relu"] * len(views)
    else:
        views = [np.arange(X.shape[1])] * 3; acts = ["relu", "tanh", "linear"]
    M = len(views); ranks = ranks_even(q, M)
    done = set()
    if os.path.exists(out):
        done = {(r["dataset"], r["split"]) for r in map(json.loads, open(out))}
    fh = open(out, "a")
    for s, (tr, te) in enumerate(splits(y, max_n)):
        if s >= NSPLIT:
            break
        if (name, s) in done:
            continue
        t0 = time.time(); rng = np.random.default_rng(100 + s)
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        Xs_tr = [Xtr[:, v] for v in views]; Xs_te = [Xte[:, v] for v in views]
        ytr, yte = y[tr], y[te]
        res = {}
        # N-Indep: each branch alone
        singles = [train([Xs_tr[b]], ytr, q, [acts[b]], [ranks[b]], rng) for b in range(M)]
        F = sum(predict(m, [Xs_te[b]]) for b, m in enumerate(singles))
        res["N-Indep"] = dict(pred=F.argmax(1), cov=contrast_cov([m[0]["V0"] for m in singles], q))
        # N-Joint: free low-rank heads
        mj = train(Xs_tr, ytr, q, acts, ranks, rng)
        res["N-Joint"] = dict(pred=predict(mj, Xs_te).argmax(1), cov=contrast_cov([mj[0][f"V{b}"] for b in range(M)], q))
        # two-stage fixed bases from the N-Indep hidden representations
        Hs = [ACT[acts[b]][0](Xs_tr[b] @ m[0]["A0"] + m[0]["a0"]) for b, m in enumerate(singles)]
        Cs = discriminative_matrices(Hs, ytr, q)
        for lab, mode in (("N-IndepB", "independent"), ("N-DCLR", "joint")):
            Us = output_bases(Cs, q, mode, ranks, seed=s)[0]
            p0 = {"c": np.zeros(q)}
            for b, m in enumerate(singles):
                p0[f"A{b}"] = m[0]["A0"].copy(); p0[f"a{b}"] = m[0]["a0"].copy()
                p0[f"W{b}"] = rng.normal(0, 1 / np.sqrt(H), (H, Us[b].shape[1]))
            mb = train(Xs_tr, ytr, q, acts, ranks, rng, Vfix=Us, p=p0)
            res[lab] = dict(pred=predict(mb, Xs_te).argmax(1), cov=coverage(Us))
        # N-Shared: full-rank heads
        ms = train(Xs_tr, ytr, q, acts, [q] * M, rng, Vfix=[np.eye(q)] * M)
        res["N-Shared"] = dict(pred=predict(ms, Xs_te).argmax(1), cov=q - 1)
        for k, v in res.items():
            fh.write(json.dumps(dict(dataset=name, split=s, method=k, f1=f1_score(yte, v["pred"], average="macro"),
                                     acc=accuracy_score(yte, v["pred"]), coverage=int(v["cov"]), R=q - 1)) + "\n")
        fh.flush()
        print(name, s, {k: (round(f1_score(yte, v["pred"], average="macro"), 3), int(v["cov"])) for k, v in res.items()},
              round(time.time() - t0, 1), flush=True)
    fh.close()


if __name__ == "__main__":
    root = sys.argv[1]
    for nm in sys.argv[2:]:
        run_ds(nm, root, f"results_neural{os.environ.get('SUF', '')}.jsonl")
