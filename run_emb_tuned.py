"""Why are separately trained branches the most accurate networks on deep embeddings?

Tuned neural protocol of run_neural2.py (two hidden layers of 64 units per branch, learning rate and weight decay
selected per variant by inner stratified three-fold cross-validation on macro-F1, three seeds for the final model)
applied to the CIFAR-100 embeddings, one ReLU branch per pretrained network, on the first NSPLIT outer splits of
the main protocol (2000 images per split, 1400 for training; the splits of the untuned experiment).

The weight-decay grid is widened to 1e-2, so that under-regularised joint training can be ruled in or out.
Grid: learning rate {0.003, 0.01} x weight decay {1e-4, 1e-3, 1e-2}.

Variants
  N-Indep      branches trained separately, free low-rank heads (ranks r_b, sum = q - 1); logits summed
  N-Joint      joint training, free low-rank heads
  N-IndepB     joint training, heads fixed to the independent bases of the N-Indep hidden representations
  N-DCLR       joint training, heads fixed to the complementary (DCLR-J) bases
  N-Shared     joint training, full-rank heads
  N-SharedSep  branches trained separately, full-rank heads; logits summed (ensemble of full classifiers)
  N-DCLR-Sep   branches trained separately, each head fixed to its complementary basis, hidden layers
               initialised from N-Indep; logits summed (separate training with full coverage)

  python run_emb_tuned.py <embedding folder> <output.jsonl>     (NSPLIT env var, default 5)
"""
import sys, os, json, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from dclr import discriminative_matrices, output_bases, ranks_even, coverage
from run_new import splits
import run_neural2 as N2
from run_neural2 import train, logits, branch_forward, contrast_cov, H, DEPTH
from run_embeddings import load

NSPLIT = int(os.environ.get("NSPLIT", 5))
SEEDS = 3
GRID = [(lr, wd) for lr in (0.003, 0.01) for wd in (1e-4, 1e-3, 1e-2)]
METHODS = ["N-Indep", "N-Joint", "N-IndepB", "N-DCLR", "N-Shared", "N-SharedSep", "N-DCLR-Sep"]


def fit_all(Xs, y, q, acts, ranks, cfg, rng, which):
    """Train the requested variants with one configuration; return {method: (predict_fn, coverage)}."""
    M = len(Xs); out = {}
    if any(m in which for m in ("N-Indep", "N-IndepB", "N-DCLR", "N-DCLR-Sep")):
        singles = [train([Xs[b]], y, q, [acts[b]], [ranks[b]], cfg, rng) for b in range(M)]
        if "N-Indep" in which:
            out["N-Indep"] = ((lambda Zs, S=singles: sum(logits(s, [Zs[b]], [acts[b]], None)[0] for b, s in enumerate(S))),
                              contrast_cov([s["V0"] for s in singles], q))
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
        if "N-DCLR-Sep" in which:
            Us = output_bases(Cs, q, "joint", ranks, seed=0)[0]
            seps = []
            for b, s in enumerate(singles):
                p0 = {"c": np.zeros(q)}
                for l in range(DEPTH):
                    p0[f"A0_{l}"] = s[f"A0_{l}"].copy(); p0[f"a0_{l}"] = s[f"a0_{l}"].copy()
                p0["W0"] = rng.normal(0, 1 / np.sqrt(H), (H, Us[b].shape[1]))
                seps.append(train([Xs[b]], y, q, [acts[b]], [ranks[b]], cfg, rng, Vfix=[Us[b]], p=p0))
            out["N-DCLR-Sep"] = ((lambda Zs, S=seps, Us=Us: sum(logits(s, [Zs[b]], [acts[b]], [Us[b]])[0] for b, s in enumerate(S))),
                                 coverage(Us))
    if "N-Joint" in which:
        pj = train(Xs, y, q, acts, ranks, cfg, rng)
        out["N-Joint"] = ((lambda Zs, pj=pj: logits(pj, Zs, acts, None)[0]), contrast_cov([pj[f"V{b}"] for b in range(M)], q))
    I = np.eye(q)
    if "N-Shared" in which:
        ps = train(Xs, y, q, acts, [q] * M, cfg, rng, Vfix=[I] * M)
        out["N-Shared"] = ((lambda Zs, ps=ps: logits(ps, Zs, acts, [I] * M)[0]), q - 1)
    if "N-SharedSep" in which:
        ss = [train([Xs[b]], y, q, [acts[b]], [q], cfg, rng, Vfix=[I]) for b in range(M)]
        out["N-SharedSep"] = ((lambda Zs, S=ss: sum(logits(s, [Zs[b]], [acts[b]], [I])[0] for b, s in enumerate(S))), q - 1)
    return out


def main(folder, out):
    X, y, cols, names = load(folder)
    q = int(y.max() + 1); views = cols; acts = ["relu"] * len(views); ranks = ranks_even(q, len(views))
    print(f"{len(y)} images, {q} classes, branches: {', '.join(names)}, ranks {ranks}", flush=True)
    done = set()
    if os.path.exists(out):
        done = {r["split"] for r in map(json.loads, open(out))}
    fh = open(out, "a")
    for s, (tr, te) in enumerate(splits(y, 2000)):
        if s >= NSPLIT:
            break
        if s in done:
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]
        Xs_tr = [Xtr[:, v] for v in views]; Xs_te = [Xte[:, v] for v in views]
        score = {}
        for f, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=s).split(Xtr, ytr)):
            sca = StandardScaler().fit(Xtr[a]); Xa, Xb = sca.transform(Xtr[a]), sca.transform(Xtr[b])
            Za = [Xa[:, v] for v in views]; Zb = [Xb[:, v] for v in views]
            for cfg in GRID:
                fits = fit_all(Za, ytr[a], q, acts, ranks, cfg, np.random.default_rng(1000 * s + f), METHODS)
                for m, (pf, _) in fits.items():
                    score.setdefault((m, cfg), []).append(f1_score(ytr[b], pf(Zb).argmax(1), average="macro"))
        best = {m: max(GRID, key=lambda c: np.mean(score[(m, c)])) for m in METHODS}
        res = {m: dict(f1=[], acc=[], cov=[]) for m in METHODS}
        for seed in range(SEEDS):
            for cfg in sorted(set(best.values())):
                which = [m for m in METHODS if best[m] == cfg]
                fits = fit_all(Xs_tr, ytr, q, acts, ranks, cfg, np.random.default_rng(10000 * s + seed), which)
                for m in which:
                    pf, cov = fits[m]; pred = pf(Xs_te).argmax(1)
                    res[m]["f1"].append(f1_score(yte, pred, average="macro")); res[m]["acc"].append(accuracy_score(yte, pred))
                    res[m]["cov"].append(cov)
        for m in METHODS:
            fh.write(json.dumps(dict(split=s, method=m, lr=best[m][0], wd=best[m][1], f1=float(np.mean(res[m]["f1"])),
                                     f1_seeds=res[m]["f1"], acc=float(np.mean(res[m]["acc"])),
                                     coverage=float(np.mean(res[m]["cov"])), R=q - 1,
                                     cv_f1={f"{c[0]}_{c[1]}": float(np.mean(score[(m, c)])) for c in GRID})) + "\n")
        fh.flush()
        print(f"split {s} ({time.time() - t0:.0f} s):",
              {m: (round(100 * np.mean(res[m]['f1']), 2), best[m]) for m in METHODS}, flush=True)
    fh.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
