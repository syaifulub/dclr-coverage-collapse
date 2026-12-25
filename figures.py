import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import vec, D
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
COL = {"Shared-MVK": "#4d4d4d", "Indep-LR": "#d95f02", "Random-CLR": "#7570b3", "DCLR": "#1b9e77",
       "DCLR-J": "#1f78b4", "DCLR-B": "#e7298a", "AvgMKL-SVC": "#a6761d"}
MK = {"Shared-MVK": "s", "Indep-LR": "v", "Random-CLR": "x", "DCLR": "o", "DCLR-J": "D", "DCLR-B": "^", "AvgMKL-SVC": "P"}
LAB = {"Shared-MVK": "Shared full-rank MVK", "Indep-LR": "Independent LR-MVK", "Random-CLR": "Random complementary",
       "DCLR": "DCLR (assignment)", "DCLR-J": "DCLR-J (joint)", "DCLR-B": "DCLR (balanced)", "AvgMKL-SVC": "Avg-MKL-SVC"}

def line(ax, xs, sets, meths, key="f1", scale=100, norm=None):
    for m in meths:
        mu, se = [], []
        for s, x in zip(sets, xs):
            v = vec(s, m, key).astype(float)
            if norm is not None: v = v / norm[s]
            v = v * scale; mu.append(v.mean()); se.append(v.std(ddof=1) / np.sqrt(len(v)))
        ax.errorbar(xs, mu, yerr=se, color=COL[m], marker=MK[m], ms=4, lw=1.3, capsize=2, label=LAB[m])

fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
qs = [4, 8, 12, 16, 20]; S1 = [f"S1-q{q}" for q in qs]
line(ax[0, 0], qs, S1, ["Shared-MVK", "Indep-LR", "DCLR", "DCLR-J"])
ax[0, 0].set(xlabel="Number of classes $q$", ylabel="Macro-F1 (%)", title="(a) Class count", xticks=qs)
line(ax[0, 1], qs, S1, ["Indep-LR", "DCLR"], key="coverage", scale=100, norm={s: int(s.split('q')[1]) - 1 for s in S1})
ax[0, 1].set(xlabel="Number of classes $q$", ylabel="Covered contrast directions (% of $q-1$)",
             title="(b) Coverage of the contrast space", xticks=qs, ylim=(0, 105))
ds = [1.5, 2.0, 3.0]; S3 = [f"S3-delta{d}" for d in ds]
line(ax[1, 0], ds, S3, ["Shared-MVK", "Indep-LR", "DCLR", "DCLR-J", "AvgMKL-SVC"])
ax[1, 0].set(xlabel=r"View-specific class separation $\delta$", ylabel="Macro-F1 (%)",
             title="(c) Heterogeneous kernels", xticks=ds)
rh = [1, 4, 16]; S2 = [f"S2-rho{r}" for r in rh]
line(ax[1, 1], [0, 1, 2], S2, ["Shared-MVK", "DCLR", "DCLR-B", "AvgMKL-SVC"])
ax[1, 1].set(xlabel=r"Imbalance ratio $\rho=n_{\max}/n_{\min}$", ylabel="Macro-F1 (%)",
             title="(d) Class imbalance", xticks=[0, 1, 2], xticklabels=rh)
h, l = [], []
for a in ax.ravel():
    for hh, ll in zip(*a.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("out/Figure_S4_mechanisms.pdf"); plt.close(fig)

# ---- Figure 4: interpretability on Digits-MV (DCLR-J on the full data) ----
from datasets import digits_views
from dclr import KernelFeatures, discriminative_matrices, output_bases, ranks_even
from sklearn.preprocessing import StandardScaler
X, y, spec = digits_views(); X = StandardScaler().fit_transform(X)
Z = [KernelFeatures(k, g, view=v).fit(X).transform(X) for k, g, v in spec]
Cs = discriminative_matrices(Z, y, 10)
Us, info = output_bases(Cs, 10, "joint", ranks_even(10, 3))
names = ["Pixels", "Gradient histograms", "Intensity profiles"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8))
vmax = max(np.abs(U).max() for U in Us)
for m, (U, a) in enumerate(zip(Us, ax)):
    # sign convention: largest-magnitude loading positive
    U = U * np.sign(U[np.abs(U).argmax(0), range(U.shape[1])])
    im = a.imshow(U, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    e = [U[:, j] @ Cs[m] @ U[:, j] for j in range(U.shape[1])]
    a.set_title(f"{names[m]}\n$J_m$ = {np.trace(U.T @ Cs[m] @ U) / info['J_hist'][-1] * 100:.0f}% of total", fontsize=8.5)
    a.set_xticks(range(U.shape[1])); a.set_xticklabels([f"$u_{{{m+1},{j+1}}}$" for j in range(U.shape[1])])
    a.set_yticks(range(10)); a.set_yticklabels([f"digit {c}" for c in range(10)] if m == 0 else [])
fig.colorbar(im, ax=ax, shrink=0.85, label="Class loading")
fig.savefig("out/Figure_3_digitsmv_bases.pdf", bbox_inches="tight"); plt.close(fig)
print("J0 J", info["J_hist"][0], info["J_hist"][-1], len(info["J_hist"]) - 1)
for m, U in enumerate(Us):
    print(names[m], np.round(U, 2).T)
