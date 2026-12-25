"""Does joint training under-use some branches? (greedy learning, Wang et al. 2020; Wu et al. 2022)

For each embedding task and the first NSPLIT outer splits, train with the tuned-protocol architecture (two hidden
layers of 64 units, lr 0.003, weight decay 1e-3, the configuration most often selected for the joint variants):
  - the jointly trained full-rank network (N-Shared) and complementary network (N-DCLR),
  - each branch alone with a full-rank head (the members of N-SharedSep).
Then score each branch's own logits h_b W_b V_b^T + c on the test set (macro-F1), i.e. how much each branch
learned to classify by itself, inside the joint network and when trained alone.

  python branch_utilisation.py <embedding folder> <out.json>
"""
import sys, os, json
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from dclr import discriminative_matrices, output_bases, ranks_even
from run_new import splits
from run_neural2 import train, branch_forward, H, DEPTH
from run_embeddings import load

NSPLIT = int(os.environ.get("NSPLIT", 5)); CFG = (0.003, 1e-3)


def branch_scores(p, Xs, acts, Vs):
    out = []
    for b, X in enumerate(Xs):
        Hb = branch_forward(p, b, X, acts[b])[0]
        out.append(Hb @ p[f"W{b}"] @ Vs[b].T + p["c"])
    return out


def main(folder, outp):
    X, y, cols, names = load(folder); q = int(y.max() + 1); M = len(cols); acts = ["relu"] * M
    ranks = ranks_even(q, M); I = np.eye(q); rows = []
    for s, (tr, te) in enumerate(splits(y, 2000)):
        if s >= NSPLIT:
            break
        rng = np.random.default_rng(500 + s)
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        Ztr = [Xtr[:, v] for v in cols]; Zte = [Xte[:, v] for v in cols]; ytr, yte = y[tr], y[te]
        f1 = lambda F: 100 * f1_score(yte, F.argmax(1), average="macro")
        alone = [train([Ztr[b]], ytr, q, [acts[b]], [q], CFG, rng, Vfix=[I]) for b in range(M)]
        alone_sc = [branch_scores(a, [Zte[b]], [acts[b]], [I])[0] for b, a in enumerate(alone)]
        ps = train(Ztr, ytr, q, acts, [q] * M, CFG, rng, Vfix=[I] * M)
        sh_sc = branch_scores(ps, Zte, acts, [I] * M)
        singles = [train([Ztr[b]], ytr, q, [acts[b]], [ranks[b]], CFG, rng) for b in range(M)]
        Hs = [branch_forward(sg, 0, Ztr[b], acts[b])[0] for b, sg in enumerate(singles)]
        Us = output_bases(discriminative_matrices(Hs, ytr, q), q, "joint", ranks, seed=0)[0]
        p0 = {"c": np.zeros(q)}
        for b, sg in enumerate(singles):
            for l in range(DEPTH):
                p0[f"A{b}_{l}"] = sg[f"A0_{l}"].copy(); p0[f"a{b}_{l}"] = sg[f"a0_{l}"].copy()
            p0[f"W{b}"] = rng.normal(0, 1 / np.sqrt(H), (H, Us[b].shape[1]))
        pd_ = train(Ztr, ytr, q, acts, ranks, CFG, rng, Vfix=Us, p=p0)
        # a branch of N-DCLR only spans its own contrasts, so score its hidden layer by a refitted full-rank readout
        def readout(Hb_tr, Hb_te):
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(Hb_tr, ytr)
            return 100 * f1_score(yte, clf.predict(Hb_te), average="macro")
        r = dict(split=s, names=names,
                 alone=[f1(F) for F in alone_sc], ensemble_alone=f1(sum(alone_sc)),
                 shared_branch=[f1(F) for F in sh_sc], shared=f1(sum(sh_sc) - (M - 1) * ps["c"]),
                 shared_readout=[readout(branch_forward(ps, b, Ztr[b], acts[b])[0], branch_forward(ps, b, Zte[b], acts[b])[0]) for b in range(M)],
                 dclr_readout=[readout(branch_forward(pd_, b, Ztr[b], acts[b])[0], branch_forward(pd_, b, Zte[b], acts[b])[0]) for b in range(M)],
                 alone_readout=[readout(branch_forward(a, 0, Ztr[b], acts[b])[0], branch_forward(a, 0, Zte[b], acts[b])[0]) for b, a in enumerate(alone)])
        rows.append(r); print(json.dumps({k: (np.round(v, 1).tolist() if isinstance(v, list) and k != "names" else v) for k, v in r.items()}), flush=True)
    json.dump(rows, open(outp, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
