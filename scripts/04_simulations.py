"""Simulations: changes when nothing changes, false alarms and power. The slowest script.

--reps N runs only the first N repetitions of every setting and writes to results/quick/.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from common import FS, RES, THREADS, V, fit, hamming, load_panels, pairtest, pooled, ptest, ranks, skel

ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int)
reps = ap.parse_args().reps
OUT = RES / "quick" if reps else RES
OUT.mkdir(exist_ok=True)
runs = lambda n: range(min(n, reps) if reps else n)

PAN, _ = load_panels()
POOL = {f: pooled(PAN[f])[1] for f in FS}
(_, DAG, G), XP = pooled(PAN["All"])
TRUTH = skel(G)


def cpts(A, X, k=4, a=.5):
    """Cumulative conditional probabilities of graph A, in topological order."""
    out, left = {}, set(range(9))
    while left:
        v = next(v for v in sorted(left) if not any(A[u, v] and u in left for u in range(9)))
        left.remove(v)
        ps = [u for u in range(9) if A[u, v]]
        code = np.zeros(len(X), int)
        for u in ps:
            code = code * k + X[:, u]
        c = np.bincount(code * k + X[:, v], minlength=k ** (len(ps) + 1)).reshape(-1, k) / 14 + a / k
        out[v] = ps, np.cumsum(c / c.sum(1, keepdims=True), 1)
    return out


def sample(cp, U, k=4):
    X = np.zeros(U.shape, np.uint8)
    for v, (ps, c) in cp.items():
        code = np.zeros(len(U), int)
        for u in ps:
            code = code * k + X[:, u]
        X[:, v] = np.minimum((U[:, v, None] > c[code]).sum(1), k - 1)
    return X


def draws(rng, n, T, rho):
    """Latent uniforms; a university keeps its draw with probability rho."""
    U = [rng.random((n, 9))]
    for _ in range(1, T):
        U.append(np.where(rng.random((n, 1)) < rho, U[-1], rng.random((n, 9))))
    return U


def records(rng, n, T, rho, N):
    """Row numbers of the pooled panel; a university keeps its record with probability rho."""
    I = [rng.integers(0, N, n)]
    for _ in range(1, T):
        I.append(np.where(rng.random(n) < rho, I[-1], rng.integers(0, N, n)))
    return I


CP = cpts(DAG, XP)


def unstable(gs):
    sk = np.array([skel(g) for g in gs]); s = sk.sum(0); ch = [hamming(a, b) for a, b in zip(gs, gs[1:])]
    return sk, dict(always=(s == 6).sum(), interm=((s > 0) & (s < 6)).sum(), adj=np.mean([c[0] for c in ch]), shd=np.mean([c[1] for c in ch]), edges=sk.sum((1, 2)).mean())


def sparse(a):
    n, rho, s = a; rng = np.random.default_rng([11, n, int(rho * 100), s])
    sk, r = unstable([fit(sample(CP, U))[2] for U in draws(rng, n, 6, rho)])
    return dict(n=n, rho=rho, **r, recall=(sk & TRUTH).sum((1, 2)).mean() / TRUTH.sum(), false=(sk & ~TRUTH).sum((1, 2)).mean())


def real(a):
    f, n, rho, s = a; X = POOL[f]; rng = np.random.default_rng([12, FS.index(f), n, int(rho * 100), s])
    return dict(f=f, n=n, rho=rho, **unstable([fit(X[I])[2] for I in records(rng, n, 6, rho, len(X))])[1])


with ThreadPoolExecutor(THREADS) as ex:
    S = pd.DataFrame(ex.map(sparse, [(n, r, s) for n in (250, 500, 1000, 2000, 4000, 8000) for r in (0, .75, .95) for s in runs(200)]))
    S.to_csv(OUT / "simulation_constant_network.csv", index=False)
    print("sparse dependence\n", S.groupby(["rho", "n"]).interm.mean().unstack().round(2), flush=True)
    E = pd.DataFrame(ex.map(real, [(f, n, r, s) for f in FS for n in (250, 500, 1000, 2000, 4000, 8000, 16000)
                                   for r in ((0, .75, .95) if f == "All" else (0,)) for s in runs(200 if n < 8000 else 60)]))
    E.to_csv(OUT / "simulation_empirical_truth.csv", index=False)
    print("real dependence\n", E.groupby(["f", "rho", "n"]).interm.mean().unstack().round(2), flush=True)


def loglik(A, v):
    ps = [q for q in range(9) if A[q, v]]; code = np.zeros(len(XP), int)
    for q in ps:
        code = code * 4 + XP[:, q]
    c = np.bincount(code * 4 + XP[:, v], minlength=4 ** (len(ps) + 1)).reshape(-1, 4) / 14; t = c.sum(1, keepdims=True)
    return (c * np.log(np.where(c > 0, c / np.where(t > 0, t, 1), 1))).sum() - .5 * np.log(len(PAN["All"])) * 3 * 4 ** len(ps)


def without(e):
    A = DAG.copy(); A[e] = 0
    return A


loss = sorted((loglik(DAG, v) - loglik(without((u, v)), v), int(u), int(v)) for u, v in zip(*np.where(DAG)))
print("BIC lost without each edge", [(round(l), V[u], V[v]) for l, u, v in loss])
alts = {"weakest": loss[0][1:], "median": loss[len(loss) // 2][1:], "strongest": loss[-1][1:]}
rows, pairs = [], []


def add(alt, n, rho, a, b, s):
    o, _, _, p, _ = ptest(a.astype(float), b.astype(float), np.arange(n), swaps=199, seed=s + 1)
    rows.append(dict(alt=alt, n=n, rho=rho, adj=o[0, 0], adj0=o[1:, 0].mean(), p_adj=p[0], p_shd=p[1], p_lr=p[2]))


# False alarms: both windows from the pooled panel. Power: the second one from the network without an edge.
RALL = ranks(PAN["All"]).reshape(-1, 9)
for n in (500, 1000):
    for rho in (0, .75, .95):
        for s in runs(200):
            I = records(np.random.default_rng([31, n, int(rho * 100), s]), n, 2, rho, len(XP)); add("none", n, rho, XP[I[0]], XP[I[1]], s)
            rng = np.random.default_rng([31, n, int(rho * 100), s, 0])
            i1 = rng.integers(len(RALL), size=n); keep = rng.random(n) < rho; i2 = np.where(keep, i1, rng.integers(len(RALL), size=n))
            pairs.append(dict(alt="none", n=n, rho=rho, p=pairtest(RALL[i1], RALL[i2], np.arange(n), 199, s + 1)[2]))
    print("false alarms", n, flush=True)
for a, (nm, e) in enumerate(alts.items()):
    c2 = cpts(without(e), XP)
    for n in (500, 1000):
        for s in runs(100):
            U = draws(np.random.default_rng([41, n, s, a]), n, 2, .75); add(nm, n, .75, sample(CP, U[0]), sample(c2, U[1]), s)
            U = draws(np.random.default_rng([31, n, 75, s, {"weakest": 0, "median": len(loss) // 2, "strongest": 49}[nm]]), n, 2, .75)
            pairs.append(dict(alt=nm, n=n, rho=.75, p=pairtest(sample(CP, U[0]), sample(c2, U[1]), np.arange(n), 199, s + 1)[2]))
    print("power", nm, flush=True)
Z, Q = pd.DataFrame(rows), pd.DataFrame(pairs)
Z.to_csv(OUT / "simulation_test_size_power.csv", index=False)
Q.to_csv(OUT / "simulation_all_pairs_test.csv", index=False)
r = Z.assign(edge=Z.p_adj <= .05, likelihood_ratio=Z.p_lr <= .05).groupby(["alt", "n", "rho"])[["edge", "likelihood_ratio"]].mean()
print("\nTable 4, share rejected\n", r.assign(all_pairs=Q.assign(r=Q.p <= .05).groupby(["alt", "n", "rho"]).r.mean()).round(3))
