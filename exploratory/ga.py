import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import vec
from figures import COL, MK, LAB
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
fig = plt.figure(figsize=(13.28 / 2.54 * 2.5, 5.31 / 2.54 * 2.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.2], wspace=0.35)
# panel 1: coverage
a = fig.add_subplot(gs[0]); qs = [4, 8, 12, 16, 20]
ind = [vec(f"S1-q{q}", "Indep-LR", "coverage").mean() / (q - 1) * 100 for q in qs]
a.bar(np.arange(5) - 0.2, ind, 0.4, color=COL["Indep-LR"], label="Independent low rank")
a.bar(np.arange(5) + 0.2, [100] * 5, 0.4, color=COL["DCLR"], label="Complementary")
a.set(xticks=range(5), xticklabels=qs, xlabel="Number of classes", ylabel="Contrast directions covered (%)",
      title="Problem: independent operators\ncollapse onto the same directions", ylim=(0, 118))
a.legend(frameon=False, fontsize=8, loc="upper left", ncol=1); a.spines[["top", "right"]].set_visible(False)
# panel 2: method text
b = fig.add_subplot(gs[1]); b.axis("off")
steps = [r"$C_m=Y_c^{\top}G_mY_c$ per kernel" + "\n(class-mean embedding Gram)",
         r"shared basis of $q-1$ contrasts" + "\n" + r"eigenvectors of $\sum_m C_m$",
         "exact assignment to kernels\n+ monotone joint refinement",
         r"$K=\sum_m \beta_m k_m U_mU_m^{\top}$" + "\n" + r"$U_m^{\top}U_\ell=0$, rank exactly additive"]
for i, s in enumerate(steps):
    y = 0.9 - i * 0.26
    b.text(0.5, y, s, ha="center", va="center", fontsize=9.5,
           bbox=dict(boxstyle="round,pad=0.45", fc=["#e8f0fb", "#e8f0fb", "#fdf0e3", "#e6f5ec"][i], ec="#888"))
    if i < 3: b.annotate("", (0.5, y - 0.16), (0.5, y - 0.1), arrowprops=dict(arrowstyle="-|>", color="#555"))
b.set_title("Method: complementary low-rank\nmatrix-valued kernels", fontsize=10)
# panel 3: accuracy vs parameters
c = fig.add_subplot(gs[2])
for ds, mk in [("Digits", "o"), ("Digits-MV", "s"), ("S3-delta2.0", "^")]:
    P0 = vec(ds, "Shared-MVK", "n_params").mean(); F0 = vec(ds, "Shared-MVK").mean() * 100
    for m in ["Indep-LR", "DCLR", "DCLR-J"]:
        c.scatter(vec(ds, m, "n_params").mean() / P0 * 100, vec(ds, m).mean() * 100 - F0, marker=mk,
                  color=COL[m], s=45, edgecolor="k", lw=0.4)
c.axhline(0, color=COL["Shared-MVK"], ls="--", lw=1); c.text(96, -0.9, "shared full-rank", fontsize=8, ha="right", va="top")
c.scatter([100], [0], color=COL["Shared-MVK"], marker="*", s=90)
for m in ["Indep-LR", "DCLR", "DCLR-J"]: c.scatter([], [], color=COL[m], label=LAB[m], s=40)
for ds, mk in [("Digits", "o"), ("Digits-MV", "s"), ("Synthetic, heterogeneous", "^")]:
    c.scatter([], [], marker=mk, color="w", edgecolor="k", label=ds)
c.set(xlabel="Classifier coefficients (% of shared)", ylabel=r"$\Delta$ macro-F1 vs. shared (points)", xlim=(20, 105),
      title="Finding: shared-level accuracy\nwith about one third of the coefficients")
c.legend(fontsize=7.5, frameon=False, loc="lower right"); c.spines[["top", "right"]].set_visible(False)
fig.savefig("Graphical_Abstract.pdf", bbox_inches="tight")
fig.savefig("Graphical_Abstract.png", dpi=300, bbox_inches="tight")
