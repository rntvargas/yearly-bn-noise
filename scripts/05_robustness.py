"""Robustness: European universities only, and other numbers of classes and scores."""
import numpy as np, pandas as pd
from common import FS, RES, load_panels, ptest, ranks

EU = ["Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia", "Finland", "France", "Germany",
      "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal",
      "Romania", "Slovakia", "Slovenia", "Spain", "Sweden", "United Kingdom"]
PAN, CTY = load_panels()
rows = []


def run(lab, A, specs, lags, swaps):
    R, n = ranks(A), len(A)
    for k, s, e in specs:
        for l in lags:
            for i in range(14 - l):
                o, _, _, p, _ = ptest(R[:, i], R[:, i + l], np.arange(n), k=k, score=s, ess=e, swaps=swaps, seed=i + 1)
                rows.append(dict(lab=lab, k=k, score=s, ess=e, lag=l, n=n, adj=o[0, 0], adj0=o[1:, 0].mean(), p_adj=p[0], p_lr=p[2]))


for f in FS:
    run("Europe " + f, PAN[f][np.isin(CTY[f], EU)], ((4, "bic", 1.),), (1, 4), 499)
for f in ("BHS", "PSE"):
    run("spec " + f, PAN[f], ((3, "bic", 1.), (5, "bic", 1.), (4, "bdeu", 1.), (4, "bdeu", 10.)), (1,), 199)
Q = pd.DataFrame(rows); Q.to_csv(RES / "robustness.csv", index=False)
rej = lambda p: (p <= .05).sum()
print(Q.assign(kind=Q.lab.str.split().str[0]).groupby(["kind", "k", "score", "ess", "lag"]).agg(
    pairs=("adj", "size"), nmin=("n", "min"), nmax=("n", "max"), observed=("adj", "mean"), expected=("adj0", "mean"), edge=("p_adj", rej), strength=("p_lr", rej)).round(2).to_string())
