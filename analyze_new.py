"""Analysis of the new experiments: results_link*.jsonl (E2, E3) and results_eff*.jsonl (E1).
Writes CSV/TeX tables and prints the numbers quoted in the manuscript."""
import glob, json, numpy as np, pandas as pd
from scipy import stats

ORDER = ["Iris", "Wine", "Digits", "Digits-MV", "Glass", "Vehicle", "Vowel", "Yeast", "Segment", "Satimage", "Pendigits", "Letter"]
COMP = ["dclr", "greedy", "dclr_a", "joint"] + [f"rand{k}" for k in range(8)]   # complementary allocations
RAND = [f"rand{k}" for k in range(8)]


def nb_p(d, n_te_over_n_tr=0.3 / 0.7):
    """Corrected resampled t-test (Nadeau-Bengio) for a vector of paired differences."""
    d = np.asarray(d, float); J = len(d)
    m, v = d.mean(), d.var(ddof=1)
    if v == 0:
        return m, 1.0 if m == 0 else 0.0, (m, m)
    se = np.sqrt((1 / J + n_te_over_n_tr) * v)
    t = m / se; p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return m, p, (m - h, m + h)


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for rank, i in enumerate(o):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def load_link():
    rows = []
    for fn in sorted(glob.glob("results_link*.jsonl")):
        for l in open(fn):
            rows.append(json.loads(l))
    return rows


def link_tables():
    R = load_link()
    per = []  # one row per dataset/split
    for r in R:
        c = r["cand"]
        kinds = list(c)
        def rho(ks):
            J = [c[k]["J"] for k in ks]; F = [c[k]["f1"] for k in ks]
            return stats.spearmanr(J, F)[0] if np.std(J) > 0 and np.std(F) > 0 else np.nan
        # relative objective spread among complementary candidates
        Jc = np.array([c[k]["J"] for k in COMP]); Jbest = c["joint"]["J"]
        per.append(dict(dataset=r["dataset"], split=r["split"],
                        rho_comp=rho(COMP), rho_all=rho(kinds),
                        rho_rand_only=rho(RAND + ["dclr", "joint"]),
                        Jspread=(Jc.max() - Jc.min()) / Jbest,
                        J_exact=c["dclr"]["J"], J_greedy=c["greedy"]["J"], J_joint=c["joint"]["J"],
                        J_rand=np.mean([c[k]["J"] for k in RAND]), J_indep=c["indep"]["J"],
                        f1_exact=c["dclr"]["f1"], f1_greedy=c["greedy"]["f1"], f1_joint=c["joint"]["f1"],
                        f1_rand=np.mean([c[k]["f1"] for k in RAND]), f1_indep=c["indep"]["f1"],
                        f1_rand_best=max(c[k]["f1"] for k in RAND),
                        f1_oracle=max(c[k]["f1"] for k in COMP),
                        f1_val=c[r["val_pick"]]["f1"], pick=r["val_pick"],
                        f1_shared_ref=np.nan))
    P = pd.DataFrame(per)
    P["dataset"] = pd.Categorical(P["dataset"], ORDER, ordered=True)
    return P.sort_values(["dataset", "split"]).reset_index(drop=True)


def eff_table():
    rows = []
    for fn in sorted(glob.glob("results_eff*.jsonl")):
        rows += [json.loads(l) for l in open(fn)]
    E = pd.DataFrame(rows)
    E["total"] = E["n_coef"] + E["n_store"]
    E["dataset"] = pd.Categorical(E["dataset"], ORDER, ordered=True)
    return E


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    P = link_tables()
    print("splits per dataset:", P.groupby("dataset", observed=True).size().to_dict())
    P.to_csv("link_per_split.csv", index=False)

    # ---------- E2: objective vs macro-F1 ----------
    g = P.groupby("dataset", observed=True)
    T = g.agg(rho_comp=("rho_comp", "mean"), rho_comp_sd=("rho_comp", "std"), rho_all=("rho_all", "mean"),
              Jspread=("Jspread", "mean"),
              dJ_exact_greedy=("J_exact", "mean"))
    T["dJ_exact_greedy"] = g.apply(lambda d: 100 * ((d.J_exact - d.J_greedy) / d.J_exact).mean(), include_groups=False)
    T["dJ_joint_exact"] = g.apply(lambda d: 100 * ((d.J_joint - d.J_exact) / d.J_exact).mean(), include_groups=False)
    T["dJ_exact_rand"] = g.apply(lambda d: 100 * ((d.J_exact - d.J_rand) / d.J_exact).mean(), include_groups=False)
    T["dF1_exact_greedy"] = g.apply(lambda d: 100 * (d.f1_exact - d.f1_greedy).mean(), include_groups=False)
    T["dF1_exact_rand"] = g.apply(lambda d: 100 * (d.f1_exact - d.f1_rand).mean(), include_groups=False)
    T["dF1_joint_exact"] = g.apply(lambda d: 100 * (d.f1_joint - d.f1_exact).mean(), include_groups=False)
    print(T.round(3).to_string()); T.to_csv("link_summary.csv")
    print("\nSpearman rho(J,F1) among complementary candidates: mean over datasets %.3f; datasets with mean rho>0: %d/%d"
          % (T.rho_comp.mean(), (T.rho_comp > 0).sum(), len(T)))
    # test: dataset-level mean rho > 0 (Wilcoxon over datasets)
    w = stats.wilcoxon(T.rho_comp.dropna())
    print("Wilcoxon on dataset-mean rho vs 0: stat=%.1f p=%.4g" % (w.statistic, w.pvalue))
    # exact vs greedy and joint vs exact (F1), per dataset with corrected t-test + Holm
    for a, b, lab in (("f1_exact", "f1_greedy", "exact-greedy"), ("f1_joint", "f1_exact", "joint-exact"),
                      ("f1_exact", "f1_rand", "exact-random")):
        ps, ms = [], []
        for ds, d in g:
            m, p, _ = nb_p(100 * (d[a] - d[b])); ps.append(p); ms.append(m)
        ph = holm(ps)
        print(f"F1 {lab}: mean over datasets {np.mean(ms):+.2f}; datasets significant after Holm: {(ph < 0.05).sum()}/12; min p_holm={ph.min():.3f}")

    # ---------- E3: validation-driven allocation ----------
    D = pd.DataFrame({k: g.apply(lambda d, k=k: 100 * d[k].mean(), include_groups=False)
                      for k in ("f1_exact", "f1_joint", "f1_rand", "f1_val", "f1_oracle", "f1_indep")})
    print("\nmacro-F1 (%) by allocation rule at the C chosen in the original protocol:"); print(D.round(2).to_string())
    print("mean over datasets:", D.mean().round(2).to_dict())
    for a, b in (("f1_val", "f1_joint"), ("f1_val", "f1_exact"), ("f1_val", "f1_rand")):
        ps, ms = [], []
        for ds, d in g:
            m, p, _ = nb_p(100 * (d[a] - d[b])); ps.append(p); ms.append(m)
        w = stats.wilcoxon(np.array(ms))
        print(f"{a} - {b}: mean {np.mean(ms):+.2f}, wins {(np.array(ms)>0).sum()}/12, Wilcoxon p={w.pvalue:.4f}; "
              f"datasets sig after Holm: {(holm(ps)<0.05).sum()}")
    print("picks:", P.pick.value_counts().to_dict())

    # ---------- E1: efficiency ----------
    E = eff_table()
    G = E.groupby(["dataset", "method"], observed=True)[["f1", "t_fit", "t_pred", "n_coef", "n_store", "total", "n_sv"]].mean()
    print("\nEfficiency per dataset:"); print(G.round(3).to_string()); G.to_csv("eff_summary.csv")
    M = E.groupby("method")[["f1", "t_fit", "t_pred", "n_coef", "n_store", "total"]].mean()
    print(M.round(3))
    # ratios to RBF-SVC per dataset then geometric mean
    Gr = G.reset_index()
    base = Gr[Gr.method == "RBF-SVC"].set_index("dataset")
    for m in ("Shared-MVK", "Indep-LR", "DCLR-J"):
        x = Gr[Gr.method == m].set_index("dataset")
        print(m, {c: round(float(np.exp(np.log(x[c] / base[c]).mean())), 3) for c in ("n_coef", "total", "t_fit", "t_pred")})
    sh = Gr[Gr.method == "Shared-MVK"].set_index("dataset"); dj = Gr[Gr.method == "DCLR-J"].set_index("dataset")
    print("DCLR-J / Shared geo-mean:", {c: round(float(np.exp(np.log(dj[c] / sh[c]).mean())), 3) for c in ("n_coef", "total", "t_fit", "t_pred")})
