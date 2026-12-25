"""Statistical analysis (Section 4.4 and Appendix C).

Per setting  : Nadeau-Bengio corrected resampled t-test (two-sided) with 95% CI,
               Holm adjustment over the prespecified hypotheses of that setting,
               Bayesian correlated t-test (Corani & Benavoli, 2015) with ROPE.
Across settings: Friedman test, Iman-Davenport correction, Nemenyi critical difference,
               Holm post-hoc against the best-ranked method, Wilcoxon signed-rank with Holm,
               Bayesian signed-rank test (Benavoli et al., 2017) with ROPE.
"""
import json, numpy as np, collections
from scipy import stats

ROPE = 1.0            # region of practical equivalence, macro-F1 percentage points
RHO = 0.3             # test fraction of the outer splits (correlation heuristic)
HYP = collections.OrderedDict([
    ("H1", ("DCLR", "Indep-LR", "coverage")),
    ("H2", ("DCLR", "Random-CLR", "allocation")),
    ("H3", ("DCLR-J", "DCLR", "joint refinement")),
    ("H4", ("DCLR-J", "Shared-MVK", "cost of parsimony")),
    ("H5", ("Shared-MVK", "AvgMKL-SVC", "solver equivalence")),
    ("H6", ("DCLR-J", "AvgMKL-SVC", "vs. scalar MKL")),
    ("H7", ("DCLR-B", "DCLR", "class balance")),
])

def load(*files):
    D = collections.defaultdict(lambda: collections.defaultdict(dict))
    for f in files:
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            D[r["dataset"]][r["method"]][r["split"]] = r
    return D

def f1(D, ds, m):
    d = D[ds][m]; return np.array([d[s]["f1"] for s in sorted(d)]) * 100

def corrected_t(d, rho=RHO):
    """Nadeau & Bengio (2003): var inflated by (1/J + n_test/n_train)."""
    J = len(d); m = d.mean(); s2 = d.var(ddof=1)
    if s2 == 0:
        return m, (m, m), 0.0, (1.0 if m == 0 else 0.0)
    se = np.sqrt((1 / J + rho / (1 - rho)) * s2)
    t = m / se; p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return m, (m - h, m + h), t, p

def tost(d, margin=ROPE, rho=RHO):
    """Equivalence test: two one-sided corrected t-tests against +/- margin.
    Equivalence at level 0.05 iff p_tost < 0.05 (90% corrected CI inside the margin)."""
    J = len(d); m = d.mean(); s2 = d.var(ddof=1)
    if s2 == 0:
        return 0.0 if abs(m) < margin else 1.0
    se = np.sqrt((1 / J + rho / (1 - rho)) * s2)
    p_low = stats.t.sf((m + margin) / se, J - 1)
    p_up = stats.t.cdf((m - margin) / se, J - 1)
    return max(p_low, p_up)

def bayes_corr_t(d, rope=ROPE, rho=RHO):
    """Posterior of the mean difference: Student t(J-1, mean, sqrt((1/J + rho/(1-rho)) s^2))."""
    J = len(d); m = d.mean(); s2 = d.var(ddof=1)
    if s2 == 0:
        return (float(m > rope), float(abs(m) <= rope), float(m < -rope))
    sc = np.sqrt((1 / J + rho / (1 - rho)) * s2)
    cdf = lambda x: stats.t.cdf((x - m) / sc, J - 1)
    return 1 - cdf(rope), cdf(rope) - cdf(-rope), cdf(-rope)   # P(A better), P(rope), P(B better)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); k = len(p)
    adj = np.empty(k); run = 0.0
    for i, idx in enumerate(o):
        run = max(run, min(1.0, (k - i) * p[idx])); adj[idx] = run
    return adj

def per_setting(D, ds, hyps=None):
    rows = []
    for h, (a, b, _) in HYP.items():
        if hyps and h not in hyps: continue
        if a in D[ds] and b in D[ds]:
            d = f1(D, ds, a) - f1(D, ds, b)
            m, ci, t, p = corrected_t(d)
            pa, pr, pb = bayes_corr_t(d)
            rows.append(dict(ds=ds, h=h, a=a, b=b, diff=m, lo=ci[0], hi=ci[1], p=p, p_tost=tost(d),
                             pA=pa, pR=pr, pB=pb, J=len(d), wins=int((d > 1e-9).sum()), losses=int((d < -1e-9).sum())))
    if rows:
        for r, pa in zip(rows, holm([r["p"] for r in rows])): r["p_holm"] = pa
    return rows

# ---------------- across settings ----------------
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}

def friedman_block(M, names):
    """M: N settings x k methods (higher is better)."""
    N, k = M.shape
    R = np.array([stats.rankdata(-row) for row in M]); Rbar = R.mean(0)
    chi2, p_chi = stats.friedmanchisquare(*M.T)          # includes the correction for ties
    FF = (N - 1) * chi2 / (N * (k - 1) - chi2)
    p_ff = stats.f.sf(FF, k - 1, (k - 1) * (N - 1))
    se = np.sqrt(k * (k + 1) / (6 * N)); CD = NEMENYI_Q05[k] * se
    c = int(np.argmin(Rbar))
    post = []
    for j in range(k):
        if j == c: continue
        z = (Rbar[j] - Rbar[c]) / se; post.append((names[j], Rbar[j] - Rbar[c], z, 2 * stats.norm.sf(abs(z))))
    adj = holm([x[3] for x in post])
    post = [dict(method=x[0], dR=x[1], z=x[2], p=x[3], p_holm=a) for x, a in zip(post, adj)]
    return dict(N=N, k=k, ranks=dict(zip(names, Rbar)), chi2=chi2, p_chi=p_chi, FF=FF, p_ff=p_ff,
                df=(k - 1, (k - 1) * (N - 1)), CD=CD, control=names[c], posthoc=post)

def bayes_signed_rank(z, rope=ROPE, s=0.5, z0=0.0, nsamples=20000, seed=0):
    """Benavoli et al. (2017) Bayesian signed-rank test; returns P(A>B), P(rope), P(B>A)."""
    rng = np.random.default_rng(seed)
    z = np.concatenate([[z0], np.asarray(z, float)]); n = len(z)
    W = rng.dirichlet(np.r_[s, np.ones(n - 1)], nsamples)
    S = z[:, None] + z[None, :]
    right, left = (S > 2 * rope), (S < -2 * rope)
    rope_m = ~(right | left)
    pr = np.einsum("si,ij,sj->s", W, right.astype(float), W)
    pl = np.einsum("si,ij,sj->s", W, left.astype(float), W)
    pm = np.einsum("si,ij,sj->s", W, rope_m.astype(float), W)
    winner = np.argmax(np.stack([pr, pm, pl]), 0)
    return tuple(np.mean(winner == i) for i in range(3))

def across(D, settings, pairs):
    out = []
    for a, b in pairs:
        z = np.array([f1(D, s, a).mean() - f1(D, s, b).mean() for s in settings])
        W = stats.wilcoxon(z, zero_method="zsplit") if np.any(z != 0) else None
        out.append(dict(a=a, b=b, mean=z.mean(), wins=int((z > 0).sum()), losses=int((z < 0).sum()),
                        p=W.pvalue if W else 1.0, bayes=bayes_signed_rank(z)))
    for r, pa in zip(out, holm([r["p"] for r in out])): r["p_holm"] = pa
    return out

UCI = ["Glass", "Vehicle", "Vowel", "Yeast", "Segment", "Satimage", "Pendigits", "Letter"]
REAL = ["Iris", "Wine", "Digits", "Digits-MV"] + UCI
S1 = [f"S1-q{q}" for q in (4, 8, 12, 16, 20)]
S2 = [f"S2-rho{r}" for r in (1, 4, 16)]
S3 = [f"S3-delta{d}" for d in (1.5, 2.0, 3.0)]
CORE = ["Shared-MVK", "Indep-LR", "Random-CLR", "DCLR", "DCLR-J"]
ALL9 = ["RBF-SVC", "AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "Indep-LR", "Random-CLR", "DCLR", "DCLR-B", "DCLR-J"]
PAIRS = [("DCLR", "Indep-LR"), ("DCLR", "Random-CLR"), ("DCLR-J", "DCLR"), ("DCLR-J", "Shared-MVK"),
         ("DCLR-J", "Indep-LR"), ("Shared-MVK", "AvgMKL-SVC"), ("DCLR-J", "AvgMKL-SVC"), ("DCLR-B", "DCLR")]

if __name__ == "__main__":
    D = load("results_real.jsonl", "results_uci.jsonl", "results_synth.jsonl")
    allrows = []
    for ds in REAL + S1 + S2 + S3:
        allrows += per_setting(D, ds)
    json.dump(allrows, open("stats_per_setting.json", "w"), indent=1, default=float)
    res = {}
    # primary: 12 real datasets x 9 methods
    M = np.array([[f1(D, s, m).mean() for m in ALL9] for s in REAL])
    res["real"] = dict(friedman=friedman_block(M, ALL9), across=across(D, REAL, PAIRS))
    # secondary: controlled studies, 5 core models
    SYN = S1 + S3
    M2 = np.array([[f1(D, s, m).mean() for m in CORE] for s in SYN])
    res["synth"] = dict(friedman=friedman_block(M2, CORE), across=across(D, SYN, PAIRS[:5]))
    json.dump(res, open("stats_across.json", "w"), indent=1, default=float)
    for k, v in res.items():
        F = v["friedman"]
        print(k, "N", F["N"], "k", F["k"], "chi2 %.2f p %.2g FF %.2f p %.2g CD %.2f" % (F["chi2"], F["p_chi"], F["FF"], F["p_ff"], F["CD"]))
        print("  ranks", {a: round(b, 2) for a, b in sorted(F["ranks"].items(), key=lambda x: x[1])})
        for p in F["posthoc"]: print("  post", p["method"], round(p["dR"], 2), "pHolm %.3g" % p["p_holm"])
        for a in v["across"]: print("  pair", a["a"], a["b"], "%+.2f" % a["mean"], f"{a['wins']}/{a['losses']}", "pH %.3g" % a["p_holm"], np.round(a["bayes"], 3))
