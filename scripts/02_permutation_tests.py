"""Paired label-swap tests between windows: networks, single edges and all pairs of indicators."""
import numpy as np, pandas as pd
from common import FS, RES, V, load_panels, pairtest, ptest, ranks, skel

PAN, CTY = load_panels()
rows, edges, pairs = [], [], []
for f in FS:
    R, n = ranks(PAN[f]), len(PAN[f])
    units = (("university", np.arange(n)), ("country", CTY[f]))
    for i, j in [(i, i + l) for l in (1, 4, 8) for i in range(14 - l)] + [(0, 13)]:
        for unit, cl in units:
            o, g1, g2, p, _ = ptest(R[:, i], R[:, j], cl, seed=100 + i * 20 + j)
            rows.append(dict(f=f, n=n, i=i, j=j, lag=j - i, unit=unit, adj=o[0, 0], shd=o[0, 1], lr=o[0, 2], adj0=o[1:, 0].mean(),
                             shd0=o[1:, 1].mean(), lr0=o[1:, 2].mean(), adj95=np.quantile(o[1:, 0], .95), p_adj=p[0], p_shd=p[1], p_lr=p[2]))
            s, m, q = pairtest(R[:, i], R[:, j], cl, seed=700 + i)
            pairs.append(dict(f=f, i=i, j=j, lag=j - i, unit=unit, stat=s, expected=m, p=q))
    for i, j in [(i, i + l) for l in (1, 4) for i in range(14 - l)] + [(0, 13)]:
        o, g1, g2, p, cnt = ptest(R[:, i], R[:, j], np.arange(n), seed=500 + 20 * i + j)
        s1, s2 = skel(g1), skel(g2)
        for a, b in zip(*np.where(s1 != s2)):
            edges.append(dict(f=f, i=i, j=j, lag=j - i, a=V[a], b=V[b], appears=bool(s2[a, b]), p=(1 + cnt[a, b]) / 1000, p_adj_global=p[0]))
    print(f, flush=True)
P, E, Q = map(pd.DataFrame, (rows, edges, pairs))
P.to_csv(RES / "permutation_tests.csv", index=False)
E.to_csv(RES / "edge_level_changes.csv", index=False)
Q.to_csv(RES / "permutation_tests_all_pairs.csv", index=False)

rej = lambda p: (p <= .05).sum()
print("\nTable 3\n", P.groupby(["unit", "lag"]).agg(pairs=("adj", "size"), observed=("adj", "mean"), expected=("adj0", "mean"),
                                                   edge_test=("p_adj", rej), strength_test=("p_lr", rej)).round(2))
print("\nAll-pairs test\n", Q.groupby(["unit", "lag"]).p.agg(["size", rej]))
for lag, g in E.groupby("lag"):
    p, m = np.sort(g.p.values), len(g)
    ok = np.where(p <= .05 * np.arange(1, m + 1) / m)[0]
    print(f"single edges, lag {lag}: {m} changes, {rej(g.p)} with p <= .05, {ok.max() + 1 if len(ok) else 0} after Benjamini-Hochberg")
