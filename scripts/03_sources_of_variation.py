"""Bootstrap edge confidence, publication noise, edge direction and analyst choices."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from common import DATA, FS, RES, THREADS, bootstrap, disc, fit, hamming, load_panels, ranks, skel

PAN, CTY = load_panels()
IU = np.triu_indices(9, 1)
NET = {(f, t): fit(disc(PAN[f])[:, t])[2] for f in FS for t in range(14)}

# Edge confidence: resample universities (or countries), the same draw in every window
conf, summary = {}, []
for f in FS:
    R = ranks(PAN[f])
    for unit, cl, nb in (("university", np.arange(len(R)), 1000), ("country", CTY[f], 500)):
        o = bootstrap(R, cl, nb)
        conf[f"{f}_{unit}"] = (o | o.transpose(0, 1, 3, 2)).mean(0)
    N = np.array([skel(NET[f, t])[IU] for t in range(14)])
    c, s = conf[f + "_university"][:, IU[0], IU[1]], N.sum(0)
    summary.append(dict(f=f, pairs_ever=(s > 0).sum(), always=(s == 14).sum(), intermittent=((s > 0) & (s < 14)).sum(), changes=(N[1:] != N[:-1]).sum(),
                        **{f"changes_conf{th}": ((c[1:] >= th) != (c[:-1] >= th)).sum() for th in (.5, .85)}))
np.savez_compressed(RES / "edge_confidence.npz", **conf)
S = pd.DataFrame(summary); S.to_csv(RES / "edge_stability_summary.csv", index=False)
print(S.to_string(), "\n", S.drop(columns="f").sum().to_dict(), flush=True)

# Publication noise: redraw the shares within their published stability intervals
SD = np.load(DATA / "stability_sd.npz"); SD = {f: SD[f] for f in FS}

def redraw(a):
    f, t, s = a
    rng = np.random.default_rng([5, FS.index(f), t, s])
    return fit(disc(PAN[f][:, t] + rng.normal(size=(len(PAN[f]), 9)) * SD[f][:, t]))[2]

rows = []
with ThreadPoolExecutor(THREADS) as ex:
    for f in FS:
        for t in range(14):
            gs = list(ex.map(redraw, [(f, t, s) for s in range(200)]))
            h, p = [hamming(NET[f, t], g) for g in gs], [hamming(gs[2 * i], gs[2 * i + 1]) for i in range(100)]
            rows.append(dict(f=f, t=t, **dict(zip(("vs_pub", "vs_pub_shd"), np.mean(h, 0))), **dict(zip(("pairs", "pairs_shd"), np.mean(p, 0)))))
B = pd.DataFrame(rows); B.to_csv(RES / "publication_noise.csv", index=False)
print("publication noise", round(B.vs_pub.mean(), 2), flush=True)

# Direction: reversible edges, and tabu search under 100 column orders
rows = []
for f in FS:
    X = disc(PAN[f])
    for t in range(14):
        rng = np.random.default_rng([3, t])
        runs = [fit(X[:, t], algo="tabu", order=rng.permutation(9)) for _ in range(100)]
        best, _, g = fit(X[:, t])
        A = np.array([r[1] for r in runs]); fwd = A.mean(0); either = (A | A.transpose(0, 2, 1)).mean(0)
        minority = [min(fwd[i, j], fwd[j, i]) / either[i, j] for i, j in zip(*IU) if either[i, j] >= .5]
        rows.append(dict(f=f, t=t, edges=skel(g).sum(), reversible=(g[IU] & g.T[IU]).sum(), dags=len({r[1].tobytes() for r in runs}),
                         cpdags=len({r[2].tobytes() for r in runs}), hit=np.mean([r[0] > best - 1e-6 for r in runs]),
                         minority=np.mean(minority), flip=np.mean(np.array(minority) > .1)))
O = pd.DataFrame(rows); O.to_csv(RES / "orientation.csv", index=False)
print("edges", O.edges.sum(), "without direction", O.reversible.sum(), "\n", O[["dags", "cpdags", "hit", "flip"]].mean().round(2).to_dict(), flush=True)

# Analyst choices: number of classes x score
specs = [(k, s, e) for k in (2, 3, 4, 5) for s, e in (("bic", 1.), ("bdeu", 1.), ("bdeu", 10.))]
rows, size = [], {sp: [] for sp in specs}
for f in FS:
    G = {(sp, t): fit(disc(PAN[f], sp[0])[:, t], k=sp[0], score=sp[1], ess=sp[2])[2] for sp in specs for t in range(14)}
    for sp in specs:
        size[sp] += [skel(G[sp, t]).sum() for t in range(14)]
    for t in range(14):
        for a in range(len(specs)):
            for b in range(a + 1, len(specs)):
                x, y = specs[a], specs[b]
                kind = "classes" if x[1:] == y[1:] else "score" if x[0] == y[0] else "both"
                rows.append((f, kind, 0, *hamming(G[x, t], G[y, t])))
    for sp in specs:
        for l, kind in ((1, "consecutive window"), (4, "four years apart")):
            rows += [(f, kind, l, *hamming(G[sp, t], G[sp, t + l])) for t in range(14 - l)]
C = pd.DataFrame(rows, columns=["f", "kind", "lag", "adj", "shd"]); C.to_csv(RES / "analyst_choices.csv", index=False)
print(C.groupby("kind").adj.mean().round(2).to_dict(), "\nedges by specification", {str(k): round(np.mean(v), 1) for k, v in size.items()})
