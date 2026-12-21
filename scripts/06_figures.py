"""Draws the six figures of the paper from results/ and data/."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import FIG, FS, RES, V, disc, fit, load_panels, skel

plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "lines.markersize": 5, "lines.linewidth": 1.3})
BLUE, RED, GREEN, YELLOW, PINK = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"
PAN, _ = load_panels()
IU, x = np.triu_indices(9, 1), np.arange(14)
W = [f"{y}–{str(y + 3)[2:]}" for y in range(2006, 2020)]
NET = {f: np.array([skel(fit(disc(PAN[f])[:, t])[2]) for t in x]) for f in FS}
CONF = np.load(RES / "edge_confidence.npz")["All_university"]
P, B, C = (pd.read_csv(RES / f"{n}.csv") for n in ("permutation_tests", "publication_noise", "analyst_choices"))


def windows(ax, at):
    ax.set_xticks(at, [W[i] for i in at], rotation=45, ha="right", rotation_mode="anchor"); ax.set_xlabel("Publication window")


def letters(axs, dx=-.14):
    for a, l in zip(axs, "ab"):
        a.text(dx, 1.04, l, transform=a.transAxes, fontweight="bold", fontsize=10)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight"); plt.close(fig); print(name)


def rho(f, j):
    return np.array([spearmanr(PAN[f][:, t, j], PAN[f][:, t, 8]).statistic for t in x])


def dots(ax, y, on, col, ms=5):
    ax.plot(x, y, "-", color=col, lw=1.2); ax.plot(x[on], y[on], "o", color=col, ms=ms); ax.plot(x[~on], y[~on], "o", mfc="white", mec=col, ms=ms)


# Fig. 1
N, c = NET["All"][:, IU[0], IU[1]], CONF[:, IU[0], IU[1]]
k = np.where(N.any(0))[0]; k = k[np.argsort(-(N[:, k].sum(0) + c[:, k].mean(0) * .5))]
fig, ax = plt.subplots(figsize=(7.2, .2 * len(k) + 1.1))
im = ax.imshow(c[:, k].T, cmap="Blues", vmin=0, vmax=1, aspect="auto")
yy, xx = np.where(N[:, k].T)
ax.scatter(xx, yy, s=16, c=["white" if q > .55 else "black" for q in c[:, k].T[yy, xx]], edgecolors="none")
windows(ax, x); ax.set_yticks(range(len(k)), [f"{V[IU[0][q]]} – {V[IU[1][q]]}" for q in k]); ax.tick_params(length=0); ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, pad=.015, fraction=.03); cb.set_label("Edge confidence"); cb.outline.set_visible(False)
save(fig, "fig1_edges_all.png")

# Fig. 2
g = P.groupby(["unit", "lag"]); m = g[["adj", "adj0"]].mean(); r = g.agg(edge=("p_adj", lambda p: 100 * (p <= .05).mean()), lr=("p_lr", lambda p: 100 * (p <= .05).mean()))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
a.plot(range(4), m.loc["university"].adj, "o-", color="black", label="Observed")
a.plot(range(4), m.loc["university"].adj0, "s--", color=BLUE, label="Expected, universities swapped")
a.plot(range(4), m.loc["country"].adj0, "^--", color=RED, label="Expected, countries swapped")
a.set_ylim(0, 9); a.set_ylabel("Edges that differ (mean)"); a.legend(loc="upper left")
for u, mk, col in (("university", "o", BLUE), ("country", "^", RED)):
    b.plot(range(4), r.loc[u].lr, mk + "-", color=col, label=f"Strength, {u} swap")
    b.plot(range(4), r.loc[u].edge, mk + ":", color=col, mfc="white", label=f"Edges, {u} swap")
b.axhline(5, color=".6", lw=.8, zorder=0); b.text(3.25, 6.5, "5%", color=".35", fontsize=7, ha="right")
b.set_ylim(-3, 150); b.set_yticks(range(0, 101, 25)); b.set_ylabel("Pairs with p ≤ 0.05 (%)"); b.legend(loc="upper left", ncols=2, columnspacing=.8, fontsize=7)
for q in (a, b):
    q.set_xticks(range(4), ["1", "4", "8", "13"]); q.set_xlabel("Windows apart")
letters((a, b)); fig.tight_layout(); save(fig, "fig2_change_vs_swap.png")

# Fig. 3
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3))
for j, col in ((3, BLUE), (6, RED)):
    dots(a, CONF[:, j, 8], NET["All"][:, j, 8], col); b.plot(x, rho("All", j), "o-", color=col, ms=4, lw=1.2)
for q in (a, b):
    windows(q, x[::2])
a.set_ylabel("Edge confidence"); a.set_ylim(-.03, 1.05); b.set_ylabel("Rank correlation with Impact"); b.set_ylim(0, .8)
a.text(4.6, .99, "International – Impact", color=BLUE, va="center"); a.text(-.1, .3, "Distant – Impact", color=RED)
b.text(9.6, .62, "Distant", color=RED); b.text(9, .33, "International", color=BLUE, ha="right")
letters((a, b)); fig.tight_layout(); save(fig, "fig3_alternating_edge.png")

# Fig. 4
q = P[P.unit == "university"]
src = [("Other publications,\nsame window", B.groupby("f").vs_pub.mean()), ("Next window", q[q.lag == 1].groupby("f").adj.mean()),
       ("Other score,\nsame window", C[C.kind == "score"].groupby("f").adj.mean()), ("Four windows\nlater", q[q.lag == 4].groupby("f").adj.mean()),
       ("Other number of\nclasses, same window", C[C.kind == "classes"].groupby("f").adj.mean())]
fig, ax = plt.subplots(figsize=(5.2, 2.9))
for i, (_, s) in enumerate(src):
    for j, (f, mk, col) in enumerate(zip(FS, "osD^vP", ("black", BLUE, GREEN, YELLOW, PINK, RED))):
        ax.plot(s[f], i + (j - 2.5) * .07, mk, color=col, ms=4.5, label=f if i == 0 else None)
    ax.plot([s.mean()] * 2, [i - .3, i + .3], color=".25", lw=1.6)
ax.set_yticks(range(5), [l for l, _ in src]); ax.invert_yaxis(); ax.set_xlim(0, 10.5); ax.set_xlabel("Edges that differ between two networks (mean)")
ax.legend(loc="upper right", title="Field", ncols=2); fig.tight_layout(); save(fig, "fig4_sources.png")

# Fig. 5
E, S = pd.read_csv(RES / "simulation_empirical_truth.csv"), pd.read_csv(RES / "simulation_constant_network.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, d, title, at in ((axs[0], E[E.f == "All"], "Real dependence", [250, 1000, 4000, 16000]), (axs[1], S, "Sparse dependence (10 edges)", [250, 1000, 4000])):
    for (p, s), mk, col in zip(d.groupby("rho"), "os^", (BLUE, GREEN, YELLOW)):
        s = s.groupby("n").interm.mean(); ax.plot(s.index, s.values, mk + "-", color=col, ms=4.5, label=f"{p:g}")
    ax.set_xscale("log", base=2); ax.set_xticks(at, [f"{v:,}" for v in at]); ax.minorticks_off(); ax.set_xlabel("Universities"); ax.set_title(title); ax.set_ylim(-.3, 12)
axs[0].set_ylabel("Pairs that come and go\nin six yearly networks"); axs[1].legend(title="Share kept from\nyear to year (ρ)", loc="upper right")
letters(axs, -.1); fig.tight_layout(); save(fig, "fig5_false_changes.png")

# Fig. 6
names = ("All sciences", "Biomedical and health", "Life and earth", "Mathematics and computing", "Physical and engineering", "Social and humanities")
fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.7), sharex=True, sharey=True)
for ax, f, nm in zip(axs.flat, FS, names):
    y = rho(f, 0); dots(ax, y, NET[f][:, 0, 8], BLUE, 4.5); ax.set_title(nm); ax.set_ylim(0, .8); ax.set_xlim(-.9, 13.9)
    ax.text(-.3, y[0] - .07, f"{y[0]:.2f}", fontsize=7, va="top"); ax.text(13.3, y[-1] - .06 if y[-1] > .2 else y[-1] + .16, f"{y[-1]:.2f}", fontsize=7, ha="right", va="top")
for ax in axs[1]:
    windows(ax, [0, 4, 8, 13])
fig.supylabel("Rank correlation, GDP per capita – Impact", fontsize=9); fig.tight_layout(); save(fig, "fig6_gdp_impact.png")
