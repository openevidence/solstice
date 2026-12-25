"""
How many domains? A count that depends on the tissue, not on how much of it was measured.

Leaves. The smooth field says which cells belong together: it is cut into 32 to 64 small leaves. The unsmoothed values say how
different the leaves are: a leaf gets the mean unsmoothed profile of its cells. Smoothing turns a sharp border into a ramp; the
unsmoothed cells on either side of it still have the profile of their own side, so a ramp does not count as a domain of its own.
Gains. An exact mass-weighted Ward tree over the leaves gives g_K, the drop of the variance within domains, per cell, when K-1
domains become K. One cut into leaves is one arbitrary choice out of many, so gains are geometric means over FOREST cuts.
Noise floor. The first gain of structureless twins of the same tissue: same cells, positions, depths and smoothing, but the values
are what smoothing removed, with a random sign per cell. A price per domain below the floor would split pure noise. Twins are drawn
until the count no longer depends on which ones were drawn.
Flat or graded. An even slope cut in two leaves halves with half the mass and a quarter of the variance: the next gain is an eighth of the
last. No slope makes gains drop faster than that. So where the gain drops more behind a domain that stands above the floor, the tissue is made
of flat domains.
Count. Of a flat tissue: up to the last such drop. Of a graded one: a domain can cost anything between the gain of the first cut, above which
there is one domain, and the noise floor. No price between them is privileged, so the count is the one at the price half way (in logarithms):
half of the admissible prices ask for fewer domains, half for more.

Everything is an average per cell, so copies of a tissue change nothing.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import t as student_t

from .solver import share_out

SLOPE = 8.0
MAX_TWINS = 64
FOREST = tuple((n, by_value) for by_value in (False, True) for n in range(32, 65, 4))


def noise_metric(E: np.ndarray) -> np.ndarray:
    """Inverse square root of the covariance of what smoothing removed: distances become multiples of cell-to-cell variation."""
    S = np.atleast_2d(np.cov(E, rowvar=False))
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    return (V / np.sqrt(np.maximum(w, 1e-9 * max(float(w[-1]), 1e-300)))) @ V.T


def value_order(Y: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Cells sorted along the leading axis of the field (ties in canonical order)."""
    v = np.linalg.eigh(np.atleast_2d(np.cov(Y, rowvar=False)))[1][:, -1]
    p = Y @ (v * np.sign(v[int(np.argmax(np.abs(v)))]))
    return order[np.argsort(np.round(p[order], 6), kind="stable")]


def _landmarks(Y: np.ndarray, order: np.ndarray, n_land: int = 8192, n_tree: int = 1500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells taken evenly along an order, some of them, and the Ward tree of these."""
    P = Y[order[np.linspace(0, len(Y) - 1, min(len(Y), n_land)).astype(np.int64)]]
    sub = P[np.linspace(0, len(P) - 1, min(len(P), n_tree)).astype(np.int64)]
    return P, sub, linkage(sub, method="ward")


def cut_leaves(Y: np.ndarray, n_leaf: int, start: tuple[np.ndarray, np.ndarray, np.ndarray], n_iter: int = 60) -> np.ndarray:
    """Deterministic k-means cut of the field into small leaves, from a cut through the tree of its landmarks."""
    n, (P, sub, tree) = len(Y), start
    t = fcluster(tree, n_leaf, criterion="maxclust") - 1
    C = np.stack([sub[t == q].mean(axis=0) for q in range(int(t.max()) + 1)])
    last = None
    for _ in range(n_iter):
        lab = np.argmin(np.sum(C * C, axis=1)[None, :] - 2.0 * (P @ C.T), axis=1)
        if last is not None and np.array_equal(lab, last):
            break
        last = lab
        m = np.bincount(lab, minlength=len(C)).astype(np.float64)
        S = np.stack([np.bincount(lab, weights=P[:, j], minlength=len(C)) for j in range(P.shape[1])], axis=1)
        C = np.where(m[:, None] > 0, S / np.maximum(m, 1.0)[:, None], C)
    out = np.empty(n, dtype=np.int64)
    for a in range(0, n, 65536):
        out[a : a + 65536] = np.argmin(np.sum(C * C, axis=1)[None, :] - 2.0 * (Y[a : a + 65536] @ C.T), axis=1)
    return out


def ward_gains(M: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact Ward agglomeration of points M with masses w; entry K-2 is the drop of within-group variance from K-1 to K groups."""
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


def _cuts(n: int) -> list[tuple[int, bool]]:
    """The forest's leaf cuts for n cells: (number of leaves, whether landmarks follow the leading axis of the field)."""
    return list(dict.fromkeys((int(min(s, max(4, n // 25))), v) for s, v in FOREST))


def cut_gains(U: np.ndarray, Z: np.ndarray, T: np.ndarray, order: np.ndarray, cuts: list[tuple[int, bool]]) -> list[np.ndarray]:
    """Gains for each leaf cut: U decides which cells belong together, the unsmoothed Z how different they are."""
    Y, X = (U - U.mean(axis=0)) @ T, (Z - Z.mean(axis=0)) @ T
    start = {v: _landmarks(Y, value_order(Y, order) if v else order) for v in {v for _, v in cuts}}

    def gains(cut: tuple[int, bool]) -> np.ndarray:
        lab = cut_leaves(Y, cut[0], start[cut[1]])
        m = np.bincount(lab).astype(np.float64)
        M = np.stack([np.bincount(lab, weights=X[:, j]) for j in range(X.shape[1])], axis=1)[m > 0] / m[m > 0, None]
        return ward_gains(M, m[m > 0] / len(U))

    return share_out(gains, cuts)


def count_from_gains(g: np.ndarray, floor: float) -> tuple[int, bool]:
    """(count, whether the tissue is made of that many flat domains): see "Flat or graded" and "Count" above."""
    drops = np.flatnonzero((g[:-1] > floor) & (g[:-1] > SLOPE * g[1:]))
    if len(drops):
        return int(drops[-1]) + 2, True
    return max(2, 1 + int(np.sum(g > np.sqrt(max(float(g[0]), floor) * floor)))), False


def noise_floor(g: np.ndarray, removed: np.ndarray, T: np.ndarray, order: np.ndarray, smooth, stream: int = 5) -> tuple[float, int, list[int]]:
    """
    Mean log first gain of structureless twins, one leaf cut each, going round the forest. Twins are drawn 2, 4, 8, ... until every
    floor inside the 99.7 % Student interval gives the same count. Returns the floor, the number of twins and the counts in the interval.
    """
    n, r = removed.shape
    E = removed - removed.mean(axis=0)
    cuts = _cuts(n)
    logs: list[float] = []
    while True:
        todo = range(len(logs), max(2, 2 * len(logs)))
        step = max(1, int(32_000_000 // (n * r)))
        for a in range(todo.start, todo.stop, step):
            sign = np.empty((n, min(step, todo.stop - a)))
            sign[order] = np.stack([2.0 * np.random.default_rng([stream, a + b]).integers(0, 2, n) - 1.0 for b in range(sign.shape[1])], axis=1)
            smoothed = smooth(np.hstack([sign[:, [b]] * E for b in range(sign.shape[1])]))

            def first_gain(b: int) -> float:
                return cut_gains(smoothed[:, b * r : (b + 1) * r], sign[:, [b]] * E, T, order, [cuts[(7 * (a + b)) % len(cuts)]])[0][0]

            logs += [float(np.log(max(g, 1e-300))) for g in share_out(first_gain, list(range(sign.shape[1])))]
        m, half = float(np.mean(logs)), float(student_t.ppf(0.9985, len(logs) - 1) * np.std(logs, ddof=1) / np.sqrt(len(logs)))
        counts = sorted({count_from_gains(g, float(np.exp(x)))[0] for x in np.linspace(m - half, m + half, 65)})
        if len(counts) == 1 or len(logs) >= MAX_TWINS:
            return float(np.exp(m)), len(logs), counts


def domain_count(U: np.ndarray, Z: np.ndarray, removed: np.ndarray, order: np.ndarray, smooth, stream: int = 5) -> tuple[int, dict]:
    """U smooth field, Z unsmoothed values, removed = Z minus its lightly smoothed version, smooth = the operator that made U from Z."""
    T = noise_metric(removed)
    logs = [np.log(np.maximum(g, 1e-12 * max(float(g[0]), 1e-300))) for g in cut_gains(U, Z, T, order, _cuts(len(U)))]
    g = np.exp(np.mean([x[: min(map(len, logs))] for x in logs], axis=0))
    floor, twins, counts = noise_floor(g, removed, T, order, smooth, stream)
    k, flat = count_from_gains(g, floor)
    return k, {"gains": g, "floor": floor, "exact": flat, "twins": twins, "counts": counts}
