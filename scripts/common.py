"""Shared code: compiles the C learner, wraps it, and loads the panels."""
import ctypes, os, subprocess, sys
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG, SRC, BUILD = (ROOT / p for p in ("data", "results", "figures", "src", "build"))
for p in (DATA, RES, FIG, BUILD):
    p.mkdir(exist_ok=True)

V = ["GDP", "Size", "Collab", "IntCollab", "Industry", "Local", "Distant", "OA", "Impact"]
FIELDS = {"All sciences": "All", "Biomedical and health sciences": "BHS", "Life and earth sciences": "LES",
          "Mathematics and computer science": "MCS", "Physical sciences and engineering": "PSE",
          "Social sciences and humanities": "SSH"}
FS = list(FIELDS.values())
T, D, K = 14, 9, 3          # windows, indicators, maximum number of parents
THREADS = os.cpu_count() or 1
TYPES = {"bic": 0, "bdeu": 1, "aic": 2}


def _build(name):
    src, lib = SRC / f"{name}.c", BUILD / f"{name}.so"
    if not lib.exists() or lib.stat().st_mtime < max(f.stat().st_mtime for f in SRC.glob("*.c")):
        cc = os.environ.get("CC", "gcc")
        subprocess.run([cc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(lib), "-lm"], check=True)
    return ctypes.CDLL(str(lib))


_f8, _i4, _u1 = (ndpointer(t, flags="C") for t in (np.float64, np.int32, np.uint8))
_i, _d, _u64 = ctypes.c_int, ctypes.c_double, ctypes.c_ulonglong
_L = _build("bnexact")
_L.learn.restype = _d
_L.learn.argtypes = [_u1, _i, _i, _i4, _f8, _i, _i, _d, _i, _i4, _i4, _i4, _u1]
_L.permtest.restype = None
_L.permtest.argtypes = [_f8, _f8, _i, _i, _i4, _i, _i, _i, _i, _d, _i, _u64, _f8, _u1, _u1, _f8]
_L.boot.restype = None
_L.boot.argtypes = [_f8, _i, _i, _i, _i4, _i4, _i, _i, _i, _i, _d, _i, _u64, _u1]
_P = _build("pairtest")
_P.pairtest.restype = None
_P.pairtest.argtypes = [_f8, _f8, _i, _i, _i4, _i, _i, _i, _u64, _f8]


def fit(X, k=4, w=None, score="bic", ess=1.0, algo="exact", order=None, black=None):
    """Learn a network from X (n x d classes 0..k-1).

    Returns the score, the parent matrix (A[i, j] = 1 for i -> j) and the CPDAG
    (g[i, j] = g[j, i] = 1 when the direction is not determined by the data).
    """
    n, d = X.shape
    w = np.ones(n) if w is None else np.ascontiguousarray(w, float)
    o = np.arange(d, dtype=np.int32) if order is None else np.asarray(order, np.int32)
    b = np.zeros(d, np.int32) if black is None else np.asarray(black, np.int32)
    pa, g = np.zeros(d, np.int32), np.zeros((d, d), np.uint8)
    r = _L.learn(np.ascontiguousarray(X.T.astype(np.uint8)), n, d, np.full(d, k, np.int32), w, K, TYPES[score], ess,
                 0 if algo == "exact" else 1, o, b, pa, g)
    A = np.array([[pa[j] >> i & 1 for j in range(d)] for i in range(d)], np.uint8)
    return r, A, g


def skel(g):
    """Upper-triangular adjacency of a CPDAG."""
    return np.triu((g | g.T), 1).astype(bool)


def hamming(g1, g2):
    """(adjacency distance, structural Hamming distance) between two CPDAGs."""
    iu = np.triu_indices(len(g1), 1)
    return int((skel(g1) != skel(g2)).sum()), int(((g1[iu] != g2[iu]) | (g1.T[iu] != g2.T[iu])).sum())


def ranks(A):
    """Within-window ranks scaled to (0, 1); universities on the first axis."""
    return rankdata(A, axis=0, method="average") / (A.shape[0] + 1)


def disc(A, k=4):
    """Within-window quantile classes; tied values share a class."""
    return np.minimum((ranks(A) * k).astype(int), k - 1).astype(np.uint8)


def _clusters(cl):
    c = np.unique(cl, return_inverse=True)[1].astype(np.int32)
    return c, int(c.max()) + 1


def ptest(R1, R2, cl, k=4, score="bic", ess=1.0, swaps=999, seed=1):
    """Paired label-swap test between two windows; cl gives the unit that is swapped.

    Returns distances (row 0 observed; columns adjacency, SHD, likelihood ratio),
    both CPDAGs, the three p values, and how often each edge differed across swaps.
    """
    n, d = R1.shape
    c, nc = _clusters(cl)
    out, cnt = np.zeros((swaps + 1, 3)), np.zeros((d, d))
    g1, g2 = np.zeros((d, d), np.uint8), np.zeros((d, d), np.uint8)
    _L.permtest(np.ascontiguousarray(R1.T), np.ascontiguousarray(R2.T), n, d, c, nc, k, K, TYPES[score], ess, swaps, seed, out, g1, g2, cnt)
    return out, g1, g2, (1 + (out[1:] >= out[0] - 1e-9).sum(0)) / (swaps + 1), cnt


def pairtest(R1, R2, cl, swaps=999, seed=1):
    """All-pairs test: G statistics of all pairwise tables, no network. Returns observed, expected, p."""
    n, d = R1.shape
    c, nc = _clusters(cl)
    out = np.zeros(swaps + 1)
    _P.pairtest(np.ascontiguousarray(R1.T).astype(float), np.ascontiguousarray(R2.T).astype(float), n, d, c, nc, 4, swaps, seed, out)
    return out[0], out[1:].mean(), (1 + (out[1:] >= out[0] - 1e-9).sum()) / (swaps + 1)


def bootstrap(R, cl, nb, seed=7):
    """CPDAGs of nb cluster bootstrap samples, the same draw in every window: nb x T x d x d."""
    n, t, d = R.shape
    c, _ = _clusters(cl)
    o = np.argsort(c, kind="stable")
    ln = np.bincount(c)
    st = np.searchsorted(c[o], np.arange(len(ln)))
    out = np.zeros((nb, t, d, d), np.uint8)
    _L.boot(np.ascontiguousarray(R[o].transpose(1, 2, 0)), n, t, d, st.astype(np.int32), ln.astype(np.int32), len(st), 4, K, 0, 1.0, nb, seed, out)
    return out


def load_panels():
    """{field: universities x 14 windows x 9 indicators} and {field: country of each university}."""
    f = DATA / "panels.npz"
    if not f.exists():
        sys.exit("data/panels.npz not found: run scripts/01_prepare_data.py first")
    z = np.load(f)
    return {x: z[x] for x in FS}, {x: z[x + "_c"] for x in FS}


def pooled(A):
    """Network learned on all windows together (each record weighs 1/14), and the pooled classes."""
    X = disc(A).reshape(-1, D)
    return fit(X, w=np.full(len(X), 1 / T)), X
