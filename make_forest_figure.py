"""Figure 4 of the article (figs/Figure_forest.pdf): forest plot of the main network comparisons.

Reads net_stats.json (stats_networks.py) and mv_stats.json (analyze_mv.py) from the folder given as the first
argument (default: the folder of this script) and writes Figure_forest.pdf to the second (default: same folder).
Filled markers: Holm-adjusted p < 0.05 within the family of comparisons; grey band: +-1 point.
"""
import sys, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent
ns = json.load(open(src / "net_stats.json")); mv = json.load(open(src / "mv_stats.json"))


def row(fam, a, b):
    for r in (mv if fam.endswith(("caltech", "nus")) else ns)[fam]:
        if (r["a"], r["b"]) == (a, b):
            return r
    raise KeyError((fam, a, b))


SETS = ["uci", "fine", "coarse", "caltech", "nus"]
SHORT = {"uci": "Benchmarks (12)", "fine": "CIFAR-100, 100 cl.", "coarse": "CIFAR-100, 20 cl.", "caltech": "Caltech101", "nus": "NUS-WIDE-Object"}
COL = {"uci": "#6B6B6B", "fine": "#1f5fa8", "coarse": "#6fa8dc", "caltech": "#b35806", "nus": "#e08214"}
MRK = {"uci": "D", "fine": "o", "coarse": "o", "caltech": "s", "nus": "s"}
A = [("Complementary vs free low-rank", "N-DCLR", "N-Joint"), ("Complementary vs orthogonality penalty", "N-DCLR", "N-Orth"),
     ("Complementary vs full-rank", "N-DCLR", "N-Shared")]
B = [("Separate vs joint training", "N-SharedSep", "N-Shared"), ("Separate vs modality dropout", "N-SharedSep", "N-ModDrop"),
     ("Separate vs Gradient Blending", "N-SharedSep", "N-GBlend"), ("Separate vs OGM-GE", "N-SharedSep", "N-OGM")]


def collect(groups, kind, sets):
    return [(t, [(s, row("uci" if s == "uci" else f"{kind}_{s}", a, b)) for s in sets]) for t, a, b in groups]


PA, PB = collect(A, "head", SETS), collect(B, "train", SETS[1:])
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.4), layout="constrained")
for ax, P, letter in ((axes[0], PA, "a"), (axes[1], PB, "b")):
    y, ticks, labs, heads = 0, [], [], []
    for title, rows in P:
        heads.append((y, title)); y -= 1
        for s, r in rows:
            ax.plot([r["lo"], r["hi"]], [y, y], color=COL[s], lw=1.3, solid_capstyle="butt")
            ax.plot(r["mean"], y, MRK[s], ms=5.5, mec=COL[s], mfc=COL[s] if r["p_holm"] < 0.05 else "white", mew=1.3, zorder=3)
            ticks.append(y); labs.append(SHORT[s]); y -= 1
        y -= 0.6
    ax.axvspan(-1, 1, color="#ececec", zorder=0, lw=0); ax.axvline(0, color="#6B6B6B", lw=0.8, zorder=1)
    ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.tick_params(axis="y", length=0)
    lo = min(min(r["lo"] for _, rr in P for _, r in rr), -1.5); hi = max(max(r["hi"] for _, rr in P for _, r in rr), 1.5)
    ax.set_xlim(lo - 0.6, hi + 0.6); ax.set_ylim(y + 0.3, 0.6)
    for yy, t in heads:
        ax.text(ax.get_xlim()[0], yy, t, fontsize=8, fontweight="bold", va="center", ha="left", zorder=5,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.set_xlabel("Difference in macro-F1 (points)"); ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#dddddd", lw=0.5, zorder=0); ax.set_axisbelow(True)
    ax.text(-0.42, 1.0, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
axes[0].set_title("Output heads, joint training"); axes[1].set_title("Training strategy, full-rank heads")
handles = [Line2D([], [], marker="o", ls="", mec="k", mfc="k", ms=5, label="$p_{\\mathrm{Holm}}<0.05$"),
           Line2D([], [], marker="o", ls="", mec="k", mfc="white", ms=5, label="$p_{\\mathrm{Holm}}\\geq0.05$"),
           Line2D([], [], marker="s", ls="", mec="#ececec", mfc="#ececec", ms=8, label="$\\pm1$ point")]
fig.legend(handles=handles, loc="outside lower center", ncols=3)
fig.savefig(dst / "Figure_forest.pdf")
