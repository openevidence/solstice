"""
How many domains? A count that depends on the tissue, not on how much of it was measured.

Leaves. A smooth field says which cells belong together: it is cut into 32 to 64 small leaves. Behind the last domain a drop can only be seen if there are
leaves left, so where half of them are taken there are twice as many, and again, as long as this shows more domains. The unsmoothed values say how different the
leaves are: a leaf gets the mean unsmoothed profile of its cells. Smoothing turns a sharp border into a ramp; the
unsmoothed cells on either side of it still have the profile of their own side, so a ramp does not count as a domain of its own.
Gains. An exact mass-weighted Ward tree over the leaves gives g_K, the drop of the variance within domains, per cell, when K-1
domains become K. How wide to smooth and where to cut are arbitrary, so gains are geometric means over the scales of the maps and several cuts each.
Noise. The first gain of structureless twins of the same tissue: same cells, positions, depths and smoothing, but the values
are what smoothing removed, with a random sign per cell. That much of every gain is noise. Twins are drawn until the count no longer depends on which
ones were drawn.
Flat or graded. Behind the last of a number of flat domains the gain drops. It drops on a slope as well: an even one cut in two leaves halves with half
the mass and a quarter of the variance, and the next gain is an eighth of the last; the more parts, the less it drops. So the drops are compared with
those of SLOPES even slopes that are cut into leaves in the same way: by how many spreads is a drop larger than on a slope? If one is more unusual than
anything on any of the slopes, behind a domain that stands above the noise, the tissue is made of flat domains, as many as up to its most unusual drop.
Graded tissue has no number of domains of its own, only a resolution. The one taken here: every way in which the tissue varies is cut once. An evenly
spread quantity cut in the middle keeps a quarter of its variance within the halves, and so do two or three of them that are each cut once. The count is the
least number of domains that leaves a quarter of the variation between places inside them.

Everything is an average per cell, so copies of a tissue change nothing.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster
from ._cpu import linkage, native, nearest
from scipy.stats import t as student_t

from .solver import share_out

SLOPES = 64
WITHIN = 0.25
MAX_TWINS = 64
CELLS = 65_536
FOREST = ((32, False), (40, True), (56, False), (64, True))


def noise_metric(E: np.ndarray) -> np.ndarray:
    """Inverse square root of the covariance of what smoothing removed: distances become multiples of cell-to-cell variation."""
    S = np.atleast_2d(np.cov(E, rowvar=False))
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    return (V / np.sqrt(np.maximum(w, 1e-9 * max(float(w[-1]), 1e-300)))) @ V.T


def value_order(Y: np.ndarray) -> np.ndarray:
    """Cells sorted along the leading axis of the field."""
    v = np.linalg.eigh(np.atleast_2d(np.cov(Y, rowvar=False)))[1][:, -1]
    p = Y @ (v * np.sign(v[int(np.argmax(np.abs(v)))]))
    return np.argsort(np.round(p, 6), kind="stable")


def _landmarks(Y: np.ndarray, by_value: bool = False, n_land: int = 8192, n_tree: int = 1500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells taken evenly, as they are sorted or along the leading axis of the field, some of them, and the Ward tree of these."""
    at = np.linspace(0, len(Y) - 1, min(len(Y), n_land)).astype(np.int64)
    P = Y[value_order(Y)[at] if by_value else at]
    sub = P[np.linspace(0, len(P) - 1, min(len(P), n_tree)).astype(np.int64)]
    return P, sub, linkage(sub, method="ward")


def cut_leaves(Y: np.ndarray, n_leaf: int, start: tuple[np.ndarray, np.ndarray, np.ndarray], n_iter: int = 60) -> np.ndarray:
    """Deterministic k-means cut of the field into small leaves, from a cut through the tree of its landmarks."""
    n, (P, sub, tree) = len(Y), start
    t = fcluster(tree, n_leaf, criterion="maxclust") - 1
    C = np.stack([sub[t == q].mean(axis=0) for q in range(int(t.max()) + 1)])
    tolerance = 1e-3
    result = nearest(P, C, n_iter, False, tolerance)
    if result is not None:
        _, C = result
    else:
        last = None
        for _ in range(n_iter):
            lab = np.argmin(np.sum(C * C, axis=1)[None, :] - 2.0 * (P @ C.T), axis=1)
            if last is not None and np.count_nonzero(lab != last) <= tolerance * len(lab):
                break
            last = lab
            m = np.bincount(lab, minlength=len(C)).astype(np.float64)
            S = sp.csr_matrix((np.ones(len(P)), (lab, np.arange(len(P)))), shape=(len(C), len(P))) @ P
            C = np.where(m[:, None] > 0, S / np.maximum(m, 1.0)[:, None], C)
    result = nearest(Y, C, 1, False, 0.)
    if result is not None:
        return result[0]
    # Store the final distances in the output of the same blocked matrix multiplication.
    out = np.empty(n, dtype=np.int64)
    mass = np.sum(C * C, axis=1)
    step = 65_536
    for a in range(0, n, step):
        z = Y[a : a + step] @ C.T
        z *= 2.
        np.subtract(mass, z, out=z)
        out[a : a + step] = np.argmin(z, axis=1)
    return out


def ward_gains(M: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact Ward agglomeration of points M with masses w; entry K-2 is the drop of within-group variance from K-1 to K groups."""
    if native is not None and M.flags.c_contiguous and np.all(w > 0.):
        return native.gains(np.asarray(M, dtype=float), np.asarray(w, dtype=float))
    M, w = np.array(M, dtype=np.float64), np.array(w, dtype=np.float64)
    n = len(w)
    alive = np.ones(n, dtype=bool)
    C = w[:, None] * w[None, :] / (w[:, None] + w[None, :]) * np.sum((M[:, None, :] - M[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(C, np.inf)
    out = np.empty(n - 1)
    for s in range(n - 1):
        i, j = np.unravel_index(int(np.argmin(C)), C.shape)
        out[n - 2 - s] = C[i, j]
        M[i] = (w[i] * M[i] + w[j] * M[j]) / (w[i] + w[j])
        w[i] += w[j]
        alive[j] = False
        C[j, :] = C[:, j] = np.inf
        c = np.where(alive, w * w[i] / (w + w[i]) * np.sum((M - M[i]) ** 2, axis=1), np.inf)
        c[i] = np.inf
        C[i, :] = C[:, i] = c
    return out


def _cuts(n: int, finer: int = 1) -> list[tuple[int, bool]]:
    """The leaf cuts for n cells, so many times finer than usual: (number of leaves, whether landmarks follow the leading axis of the field)."""
    return list(dict.fromkeys((int(min(finer * s, max(4, n // 25))), v) for s, v in FOREST))


def cut_gains(U: np.ndarray, Z: np.ndarray, T: np.ndarray, cuts: list[tuple[int, bool]], finer: int = 1) -> list[np.ndarray]:
    """Gains for each leaf cut: U decides which cells belong together, the unsmoothed Z how different they are."""
    Y, X = (U - U.mean(axis=0)) @ T, (Z - Z.mean(axis=0)) @ T
    start = {v: _landmarks(Y, v, 8192 * finer, 1500 * finer) for v in {v for _, v in cuts}}

    def gains(cut: tuple[int, bool]) -> np.ndarray:
        lab = cut_leaves(Y, cut[0], start[cut[1]])
        m = np.bincount(lab).astype(np.float64)
        M = np.stack([np.bincount(lab, weights=X[:, j]) for j in range(X.shape[1])], axis=1)[m > 0] / m[m > 0, None]
        return ward_gains(M, m[m > 0] / len(U))

    return share_out(gains, cuts)


def _gains_on_a_line(x: np.ndarray, n_leaf: int, start: np.ndarray) -> np.ndarray:
    """ward_gains() of the leaves of a k-means cut of the sorted values x; on a line only neighbours are merged."""
    n, total = len(x), np.concatenate([[0.0], np.cumsum(x)])
    at = np.unique(np.concatenate([[0], start, [n]]))
    turns = 60
    if native is not None:
        at = native.line(x, at, turns)
    else:
        for _ in range(turns):
            m = np.diff(total[at]) / np.diff(at)
            new = np.unique(np.concatenate([[0], np.searchsorted(x, 0.5 * (m[1:] + m[:-1])), [n]]))
            if np.array_equal(new, at):
                break
            at = new
    w, m = (np.diff(at) / n).tolist(), (np.diff(total[at]) / np.diff(at)).tolist()
    cost = [w[i] * w[i + 1] / (w[i] + w[i + 1]) * (m[i] - m[i + 1]) ** 2 for i in range(len(w) - 1)]
    out = np.empty(len(cost))
    for s in range(len(out) - 1, -1, -1):
        i = min(range(len(cost)), key=cost.__getitem__)
        out[s] = cost.pop(i)
        both = w[i] + w[i + 1]
        m[i] = (w[i] * m[i] + w[i + 1] * m.pop(i + 1)) / both
        w[i] = both
        w.pop(i + 1)
        for j in (i - 1, i):
            if 0 <= j < len(cost):
                cost[j] = w[j] * w[j + 1] / (w[j] + w[j + 1]) * (m[j] - m[j + 1]) ** 2
    return out


@lru_cache(maxsize=16)
def slope_drops(leaves: tuple[int, ...], cells: int = 4096) -> tuple[np.ndarray, np.ndarray, float]:
    """Drops (in logarithms) of the gain behind 2, 3, ... parts of even slopes: mean, spread, and by how many spreads the most unusual one of all exceeds its mean."""
    drops = []
    for a in range(SLOPES):
        rng = np.random.default_rng([7, 717, a])
        x = np.sort(rng.random(cells))
        g = [np.log(_gains_on_a_line(x, k, rng.choice(cells - 1, k - 1, replace=False) + 1)) for k in leaves]
        g = np.mean([v[: min(map(len, g))] for v in g], axis=0)
        drops.append(g[:-1] - g[1:])
    drops = np.array([d[: min(map(len, drops))] for d in drops])
    mean, spread = drops.mean(axis=0), drops.std(axis=0, ddof=1)
    return mean, spread, float(np.max((drops - mean) / spread))


def _unusual(gains: np.ndarray, slope: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    """By how many spreads the gain drops more behind 2, 3, ... domains than it does on a slope."""
    mean, spread, _ = slope
    n = min(len(gains) - 1, len(mean))
    return (gains[:n] - gains[1 : n + 1] - mean[:n]) / spread[:n]


def count_from_gains(gains: np.ndarray, floor: float, slope: tuple[np.ndarray, np.ndarray, float]) -> tuple[int, bool]:
    """(count, whether the tissue is made of that many flat domains) from the logarithms of the gains, of their noise and of the drops on a slope: see above."""
    drops = _unusual(gains, slope)
    unusual = np.where(gains[: len(drops)] > floor, drops, -np.inf)
    if len(drops) > 0 and unusual.max() > slope[2]:
        return 2 + int(unusual.argmax()), True
    real = np.cumsum(np.maximum(np.exp(gains) - np.exp(floor), 0.0))
    return 2 if real[-1] <= 0.0 else 2 + int(np.argmax(real >= (1.0 - WITHIN) * real[-1])), False


def domain_count(smooth, Z: np.ndarray, removed: np.ndarray, stream: int = 5, only_flat: bool = False, finer: int = 1, above: int = 0) -> tuple[int, dict]:
    """
    smooth: gives the fields of all scales, one after another, for unsmoothed values of the cells; Z: these values; removed: Z minus its field of the
    finest scale; only_flat: the count is needed only if the tissue is flat, so the noise is not measured where no gain drops as it does behind flat domains;
    finer: leaves to begin with, in units of FOREST; above: with only_flat, the count is needed only if it is larger than that.
    """
    at = np.linspace(0, len(Z) - 1, min(len(Z), CELLS)).astype(np.int64)
    T, fields = noise_metric(removed), [U[at] for U in smooth(Z)]
    of = lambda finer, only_flat, above=0: _count(smooth, fields, Z[at], at, T, removed, _cuts(len(at), finer), finer, stream, only_flat, above)  # noqa: E731
    k, info = found = of(finer, only_flat, above)
    while 2 * k >= FOREST[0][0] * finer and _cuts(len(at), 2 * finer) != _cuts(len(at), finer):
        finer *= 2
        k, info = of(finer, True)
        if not info["exact"]:                   # no more domains than were seen before: a resolution does not become a number by being looked at closely
            break
        found = k, info
    return found


def _count(
    smooth, fields: list[np.ndarray], Z: np.ndarray, at: np.ndarray, T: np.ndarray, removed: np.ndarray, cuts: list[tuple[int, bool]], finer: int, stream: int, only_flat: bool, above: int = 0,
) -> tuple[int, dict]:
    """domain_count() from fields that are cut in one way. at: the cells that fields and Z consist of."""
    all_cuts = share_out(lambda U: cut_gains(U, Z, T, cuts, finer), fields)
    logs = [np.log(np.maximum(g, 1e-12 * max(float(g[0]), 1e-300))) for gains in all_cuts for g in gains]
    gains = np.mean([x[: min(map(len, logs))] for x in logs], axis=0)
    E, floors, slope = removed - removed.mean(axis=0), [], slope_drops(tuple(k for k, _ in cuts), 4096 * finer)
    if only_flat and not np.any(_unusual(gains, slope)[max(above - 1, 0) :] > slope[2]):      # then there are no more flat domains than that, whatever the noise is
        return 0, {"gains": np.exp(gains), "floor": 0.0, "exact": False, "twins": 0, "counts": []}
    while True:                                 # twins: 2, 4, 8, ... until every floor inside the 99.7 % Student interval gives the same count
        for a in range(len(floors), max(2, 2 * len(floors))):
            twin = (2.0 * np.random.default_rng([stream, a]).integers(0, 2, (len(E), 1)) - 1.0) * E
            first = share_out(lambda f: cut_gains(f[1], twin[at], T, [cuts[(a + f[0]) % len(cuts)]], finer)[0][0], list(enumerate(U[at] for U in smooth(twin))))
            floors.append(float(np.mean(np.log(np.maximum(first, 1e-300)))))
        m, half = float(np.mean(floors)), float(student_t.ppf(0.9985, len(floors) - 1) * np.std(floors, ddof=1) / np.sqrt(len(floors)))
        counts = sorted({count_from_gains(gains, m + x * half, slope)[0] for x in np.linspace(-1.0, 1.0, 65)})
        if len(counts) == 1 or len(floors) >= MAX_TWINS:
            break
    k, flat = count_from_gains(gains, m, slope)
    return k, {"gains": np.exp(gains), "floor": float(np.exp(m)), "exact": flat, "twins": len(floors), "counts": counts}
