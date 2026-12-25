import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from stats import HYP
R = json.load(open("stats_per_setting.json")); A = json.load(open("stats_across.json"))
NM = {"Shared-MVK": "Shared", "Indep-LR": "Indep.", "Random-CLR": "Random", "DCLR": "DCLR", "DCLR-J": "DCLR-J",
      "AvgMKL-SVC": "Avg-MKL", "DCLR-B": "DCLR-B", "RBF-SVC": "RBF-SVC", "AlignMKL-SVC": "Align-MKL"}
DSN = lambda s: (s.replace("S1-q", "S1, $q=").replace("S2-rho", "S2, $\\rho=").replace("S3-delta", "S3, $\\delta=") + "$") if s[:2] in ("S1", "S2", "S3") else s
def fp(p):
    if p >= 0.995: return "1.00"
    if p >= 0.001: return f"{p:.3f}"
    if p < 1e-6: return "<10^{-6}"
    m, e = f"{p:.1e}".split("e"); return f"{m}\\times10^{{{int(e)}}}"
def fmt(p): 
    s = fp(p); return f"$\\mathbf{{{s}}}$" if p < 0.05 else f"${s}$"
def row(r, first):
    return (f"{DSN(r['ds']) if first else ''} & {r['h']}: {NM[r['a']]} vs.\\ {NM[r['b']]} & "
            f"${r['diff']:+.2f}$ & $[{r['lo']:+.2f},{r['hi']:+.2f}]$ & {fmt(r['p_holm'])} & {fmt(r['p_tost'])} & "
            f"{r['pA']:.2f}/{r['pR']:.2f}/{r['pB']:.2f} \\\\")
def block(sel):
    out = []; last = None
    for r in sel:
        if last is not None and r["ds"] != last: out.append("\\midrule")
        out.append(row(r, r["ds"] != last)); last = r["ds"]
    return "\n".join(out)
G1 = ["Iris", "Wine", "Digits", "Digits-MV", "Glass", "Vehicle"]
G2 = ["Vowel", "Yeast", "Segment", "Satimage", "Pendigits", "Letter"]
open("tabC1.tex", "w").write(block([r for r in R if r["ds"] in G1]))
open("tabC2.tex", "w").write(block([r for r in R if r["ds"] in G2]))
syn = [r for r in R if (r["ds"].startswith("S1") and r["h"] in ("H1", "H4")) or
       (r["ds"].startswith("S3") and r["h"] in ("H1", "H2", "H3", "H4")) or (r["ds"].startswith("S2") and r["h"] == "H7")]
open("tabC3.tex", "w").write(block(syn))

def across_block(F, AC, title):
    ctrl = F["control"]
    peq = lambda p: fp(p) if fp(p).startswith("<") else "=" + fp(p)
    L = [f"\\multicolumn{{6}}{{l}}{{\\textbf{{{title}}} ($N={F['N']}$, $k={F['k']}$): Friedman $\\chi^2_F({F['k']-1})={F['chi2']:.2f}$, $p{peq(F['p_chi'])}$;}} \\\\",
         f"\\multicolumn{{6}}{{l}}{{Iman--Davenport $F_F({F['df'][0]},{F['df'][1]})={F['FF']:.2f}$, $p{peq(F['p_ff'])}$; Nemenyi $\\mathrm{{CD}}_{{0.05}}={F['CD']:.2f}$}} \\\\",
         f"\\multicolumn{{6}}{{l}}{{\\emph{{Holm post hoc against the best-ranked method ({NM[ctrl]}, average rank {F['ranks'][ctrl]:.2f})}}}} \\\\",
         "Method & Avg.\\ rank & $\\Delta R$ & $z$ & $p$ & $p_{\\mathrm{Holm}}$ \\\\"]
    for p in sorted(F["posthoc"], key=lambda x: x["dR"]):
        L.append(f"{NM[p['method']]} & {F['ranks'][p['method']]:.2f} & {p['dR']:.2f} & {p['z']:.2f} & ${fp(p['p'])}$ & {fmt(p['p_holm'])} \\\\")
    L += ["\\multicolumn{6}{l}{\\emph{Pairwise: Wilcoxon signed-rank (Holm) and Bayesian signed-rank test, ROPE $\\pm1$ point}} \\\\",
          "Comparison & Mean $\\Delta$ & W/L & $p_{\\mathrm{Holm}}$ & \\multicolumn{2}{c}{$P(A{>}B)/P(\\mathrm{rope})/P(B{>}A)$} \\\\"]
    for a in AC:
        b = a["bayes"]
        L.append(f"{NM[a['a']]} vs.\\ {NM[a['b']]} & ${a['mean']:+.2f}$ & {a['wins']}/{a['losses']} & {fmt(a['p_holm'])} & \\multicolumn{{2}}{{c}}{{{b[0]:.2f}/{b[1]:.2f}/{b[2]:.2f}}} \\\\")
    return "\n".join(L)
open("tabC4.tex", "w").write(across_block(A["real"]["friedman"], A["real"]["across"], "Twelve real datasets") + "\n\\midrule\n" +
                            across_block(A["synth"]["friedman"], A["synth"]["across"], "Eight controlled settings (S1, S3)"))

def cd_plot(F, fname):
    ranks = F["ranks"]; CD = F["CD"]; k = F["k"]
    names = sorted(ranks, key=ranks.get)
    fig, ax = plt.subplots(figsize=(6.8, 0.9 + 0.2 * k)); ax.set_xlim(0.2, k + 0.8); ax.set_ylim(0, 1); ax.axis("off")
    top = 0.85
    ax.hlines(top, 1, k, color="k", lw=1)
    for x in range(1, k + 1):
        ax.vlines(x, top, top + 0.03, color="k", lw=1); ax.text(x, top + 0.05, str(x), ha="center", fontsize=8)
    ax.hlines(0.99, 1, 1 + CD, color="k", lw=1.5); ax.vlines([1, 1 + CD], 0.97, 1.01, color="k")
    ax.text(1 + CD / 2, 1.02, f"CD = {CD:.2f}", ha="center", va="bottom", fontsize=8)
    half = (len(names) + 1) // 2; step = 0.62 / half
    for i, n in enumerate(names):
        r = ranks[n]
        if i < half:
            y = 0.62 - step * i; ax.plot([r, r, 0.95], [top, y, y], color="k", lw=0.8)
            ax.text(0.9, y, f"{NM[n]} ({r:.2f})", ha="right", va="center", fontsize=8)
        else:
            y = 0.62 - step * (len(names) - 1 - i); ax.plot([r, r, k + 0.05], [top, y, y], color="k", lw=0.8)
            ax.text(k + 0.1, y, f"({r:.2f}) {NM[n]}", ha="left", va="center", fontsize=8)
    srt = [ranks[n] for n in names]; cl = []
    for i in range(len(srt)):
        j = max(jj for jj in range(i, len(srt)) if srt[jj] - srt[i] < CD)
        if j > i and not any(a <= i and j <= b for a, b in cl): cl.append((i, j))
    for c, (i, j) in enumerate(cl):
        y = top - 0.07 - 0.045 * c; ax.hlines(y, srt[i] - 0.03, srt[j] + 0.03, color="k", lw=3)
    fig.savefig(fname, bbox_inches="tight"); plt.close(fig); return cl
print(cd_plot(A["real"]["friedman"], "out/Figure_S1.pdf"), cd_plot(A["synth"]["friedman"], "out/Figure_S2.pdf"))
