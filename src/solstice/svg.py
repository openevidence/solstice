"""
Spatially variable genes in 2D, 3D and across samples: a calibrated test with three parts, joined by the Cauchy combination.

  broad     one p-value per length: the energy of a gene after a random walk of that length over the cells, as a quadratic form without what single
            cells put into it, against a chi-square law with its first three cumulants (_Band).
  focal     the best place of the tissue, judged by the exact law of cells that trade places with cells like them (focal.py).
  periodic  the largest peak of the periodogram against its law on uneven tissue (tilenull.py).

Counts are compared with what the depth of a cell and the composition of its surroundings predict; the differences are not divided by an expected
deviation, so that no mixture of cell types of different RNA content looks like a pattern.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.special import ndtri

from .arrays import Arrays, Level
from .canonical import (
    acat_combine,
    bh_fdr,
    canonical_cell_order,
    compact_groups,
    fit_binary_cloglog_newton,
    gcv_ridge_residual,
    is_binary_count_matrix,
    is_raw_integer_counts,
    liu_tang_zhang_chi2_pvalues,
)
from .depth import DepthCurves
from .focal import HotSpots, like_cells
from .geometry import NyquistGrid, SpatialComplex
from .solver import share_out
from .tilenull import TileNull

NEAR = 4                 # steps of the walk on every level; four times as many are as long as this on the next one
SPOTS = (2, 8)           # steps of the walks around a place: worth about 14 and 50 equal cells in the plane, 25 and 100 in space


@dataclass
class SVGResult:
    table: pd.DataFrame
    pvals: np.ndarray
    qvals: np.ndarray
    scores: np.ndarray
    categories: np.ndarray
    exposure_mode: str = "off"
    exposure_max_log: float = 0.0
    exposure_rms_log: float = 0.0


def _dense(X, a: int, b: int) -> np.ndarray:
    return X[:, a:b].toarray().astype(np.float64) if sp.issparse(X) else np.asarray(X[:, a:b], dtype=np.float64)


def _varies(X, xp=np):
    """Columns in which at least two values are above the smallest and two below the largest."""
    return ((X > xp.amin(X, 0)).sum(0) >= 2) & ((X < xp.amax(X, 0)).sum(0) >= 2) & (len(X) >= 4)


def _normal_scores(X) -> np.ndarray:
    """Blom's normal scores of every column, ties together, centred, in O(nnz log nnz)."""
    C = X.tocsc() if sp.issparse(X) else sp.csc_matrix(X)
    n, column = C.shape[0], np.repeat(np.arange(C.shape[1]), np.diff(C.indptr))
    o = np.lexsort((C.data, column))
    x, first = C.data[o], np.flatnonzero(np.r_[True, (np.diff(C.data[o]) != 0) | (np.diff(column) != 0)][: C.nnz])
    size = np.diff(np.r_[first, C.nnz])
    rank = np.repeat(first + 0.5 * (size + 1), size) - C.indptr[column]                      # among the entries of the column that are not 0
    n_zero = n - np.diff(C.indptr)
    below = np.bincount(column[x < 0.0], minlength=C.shape[1])
    blom = lambda r: ndtri((r - 0.375) / (n + 0.25))  # noqa: E731
    out = np.repeat(blom(np.maximum(below + 0.5 * (n_zero + 1.0), 1.0))[None], n, axis=0)
    out[C.indices[o], column] = blom(np.where(x > 0.0, rank + n_zero[column], rank))
    out -= out.mean(axis=0)
    return out / np.maximum(out.std(axis=0), 1.0)


def _tree_basis(coords: np.ndarray, codes: np.ndarray, order: np.ndarray, rng: np.random.Generator, columns: int) -> sp.csc_matrix:
    """
    An orthonormal basis of the cells (Haar functions of a median-split tree), many functions to a column: cells x columns.

    Summed over the columns, products of (B z) and (C z) give the diagonal of B C^T: exactly, but for functions that share a column. Those are of one
    size, carry random signs, and stand 2^(apart / dimensions) of their sizes apart, at least four: at every scale an operator that reaches about as
    far as it smooths keeps them from meeting. They stand as far apart as the given number of columns allows; in small tissue every function has a
    column of its own. The first column holds the means of the samples.
    """
    largest = int(np.bincount(codes).max())
    levels = int(np.ceil(np.log2(largest)))
    functions = [min(2 ** level, largest - 2 ** level) for level in range(levels)]          # of one size
    apart = 2 * coords.shape[1]
    while apart < levels and 1 + sum(min(f, 2 ** (apart + 1)) for f in functions) <= columns:
        apart += 1
    n = len(coords)
    o = order[np.argsort(codes[order], kind="stable")]
    c, part = coords[o], np.unique(codes[o], return_inverse=True)[1].ravel().astype(np.int64)
    path = np.zeros(n, dtype=np.int64)
    first = np.flatnonzero(np.r_[True, np.diff(part) != 0])
    size = np.diff(np.r_[first, n])
    rows, cols, vals, n_col = [o], [np.zeros(n, dtype=np.int64)], [np.repeat(1.0 / np.sqrt(size), size)], 1
    while size.max() > 1:
        longest = int(np.argmax([
            np.average(np.maximum.reduceat(c[:, a], first) - np.minimum.reduceat(c[:, a], first), weights=size) for a in range(c.shape[1])
        ]))
        p = np.lexsort((c[:, longest], part))
        c, path, o = c[p], path[p], o[p]
        n_left = (size + 1) // 2
        right = np.arange(n) - np.repeat(first, size) >= np.repeat(n_left, size)
        a, b, sign = n_left.astype(np.float64), (size - n_left).astype(np.float64), rng.choice([-1.0, 1.0], size=len(size))
        value = np.where(right, np.repeat(-sign * np.sqrt(a / (np.maximum(b, 1.0) * size)), size), np.repeat(sign * np.sqrt(b / (a * size)), size))
        cells = np.flatnonzero(np.repeat(size > 1, size))
        used, col = np.unique(path[cells] & ((1 << apart) - 1), return_inverse=True)
        rows.append(o[cells])
        cols.append(n_col + col.ravel())
        vals.append(value[cells])
        n_col += len(used)
        path = 2 * path + right
        part = np.cumsum(np.r_[0, np.diff(2 * part + right) != 0])
        first = np.flatnonzero(np.r_[True, np.diff(part) != 0])
        size = np.diff(np.r_[first, n])
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n_col))


def _by_columns(basis: sp.csc_matrix, arrays: Arrays, task) -> list[np.ndarray]:
    """Sums over the columns of the basis of what task(Z) returns."""
    parts = arrays.by_blocks(lambda a, b: [arrays.get(v.sum(1)) for v in task(arrays.put(basis[:, a:b].toarray()))], *basis.shape)
    return [sum(part[i] for part in parts) for i in range(len(parts[0]))]


class _Band:
    """
    The energy that is left of a gene after a walk of some steps, less the mean of the piece of tissue: everything broader than the walk. It is a quadratic
    form y'Ay in the groups of a level. What single cells put into it is taken out; so it is a sum over pairs of different cells i, j with weights a_ij,
    whose first cumulants without a pattern are 0, 2 sum a_ij^2 s_i s_j and 8 sum a_ij a_jk a_ki s_i s_j s_k + 4 sum a_ij^3 t_i t_j (s, t: second and
    third moments of the cells).

    The sums of weights are read off an orthonormal basis Z of the groups: diag A as the squares of B'Z (A = B'B), which is small where Z is rough, diag A^2
    and diag A^3 as products of images of Z. The sum of the cubes in a row is a multiple of a_ii (A^2)_ii, the same for all rows: it is read off 64 of them.
    """

    def __init__(self, arrays: Arrays, level: Level, basis: sp.csc_matrix, steps: int):
        self.a, self.level, self.steps = arrays, level, steps
        back = lambda Y: level.walk(level.centre(Y), steps, transposed=True)  # noqa: E731

        def task(Z):
            BtZ, AZ = back(Z), back(self.broad(Z))
            return BtZ * BtZ, AZ * AZ, AZ * back(self.broad(AZ)), Z * AZ, Z * level.walk(Z, 4 * steps)

        a1, a2, a3, diagonal, own = _by_columns(basis, arrays, task)
        n = level.size
        pairs = np.maximum(a2 - diagonal ** 2, 0.0) + (1.0 - 1.0 / n) * a1 ** 2
        triples = np.maximum(a3 - 3.0 * a2 * a1 / n + 2.0 * a1 ** 3 / n ** 2, 0.0)
        self._weights = arrays.double(arrays.put(np.stack([a1, 2.0 * pairs, 8.0 * triples])))
        seen = np.unique(np.linspace(0, level.n - 1, int(np.clip(2 ** 22 // level.n, 4, 64))).astype(np.int64))
        rows = arrays.get(back(self.broad(arrays.put(np.arange(level.n)[:, None] == seen))))
        cubes = np.sum(rows ** 3 / np.sqrt(n)[:, None], axis=0) / np.sqrt(n[seen]) - rows[seen, np.arange(len(seen))] ** 3 / n[seen] ** 2
        self._cubes = 4.0 * np.bincount(level.codes, a1 * a2 / n) * (cubes.sum() / max(float(np.sum(a1[seen] * a2[seen] / n[seen])), 1e-300))
        own = np.where(own < 0.999, own, 0.0)
        self._own, self._others = arrays.put(own[:, None]), arrays.put(1.0 / (1.0 - own[:, None]))

    def broad(self, Y):
        return self.level.centre(self.level.walk(Y, self.steps))

    def pvalues(self, Y, squares, third: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """
        Y: means of the groups; squares: mean squares of their cells; third: third moments (samples x genes). The variance around a group is that of the
        others a walk of twice the length away. Only squares of different cells are multiplied: such products have the right mean however noisy they are.
        """
        a, w = self.a, self._weights
        around = ((self.level.spread(squares, 4 * self.steps) - self._own * squares) * self._others).clip(0.0)
        singles, mean, variance, triples = (a.get(w[i] @ a.double(v)) for i, v in ((0, squares), (0, around), (1, squares * around), (2, squares * around ** 2)))
        Q = a.sums(self.broad(Y) ** 2) - singles + mean
        return liu_tang_zhang_chi2_pvalues(np.maximum(Q, 0.0), mean, variance, triples + self._cubes @ third ** 2, valid_mask=valid)


def _capture(arrays: Arrays, dec: SpatialComplex, sections: list[slice], levels: list[Level], bases: list, X: sp.csc_matrix, total: np.ndarray, width) -> np.ndarray:
    """
    A factor on the totals of the cells for how much every place really captured: where a few strong genes are on, the total is high and every other gene
    seems low. Per section, from walks four spacings long.

    Every gene votes for the factor of a place, observed / expected from the totals, with weight 1 / (1 + z^2) / (1 + overdispersion): z is the excess of
    its variance over the places above what counting gives, in units of two standard errors, so genes with a pattern of their own do not count. Weights
    and factors follow from each other; of two starts (all 1, the median gene of every place) the one on which more genes agree is taken. The factors are
    shrunk towards 1 by their own noise. The weights are learned at up to 4,096 places spread over the section, the factors follow for all cells.
    """
    m = min(2, len(levels) - 1)
    level, steps, G = levels[m], NEAR * 4 ** (2 - m), X.shape[1]
    worth, = _by_columns(bases[m], arrays, lambda Z: (level.walk(Z, steps) ** 2,))
    equal_cells, root = level.size / np.maximum(worth, 1e-12), np.sqrt(level.size)                  # so many cells a place is worth
    places, start = [], [0]
    for i in range(len(sections)):
        here = np.flatnonzero(level.codes == i)
        if (most := -(-len(here) // 4096)) > 1:
            o, group, _ = compact_groups(level.coords[here], np.zeros(len(here), dtype=np.int64), np.arange(len(here)), most)
            here = np.sort(here[o[np.unique(group, return_index=True)[1]]])
        places.append(here)
        start.append(start[-1] + len(here))
    seen = np.concatenate(places)
    smooth = lambda F: np.maximum(arrays.get(level.walk(level.means(F), steps))[seen] / root[seen, None], 0.0)              # noqa: E731
    total_ = arrays.put(total[:, None])
    of_total = np.maximum(smooth(total_).ravel(), 1e-12)
    at_places, share, extra = np.zeros((len(seen), G), dtype=np.float32), np.zeros((len(sections), G)), np.zeros((len(sections), G))

    def read(a: int, b: int) -> None:
        Xb = arrays.put(_dense(X, a, b))
        at_places[:, a:b] = smooth(Xb)
        for i, cells in enumerate(sections):
            t = total[cells]
            if len(t) >= 4 and t.sum() > 0.0:
                p = arrays.sums(Xb[cells]) / t.sum()
                excess = arrays.sums((Xb[cells] - total_[cells] * arrays.put(p[None])) ** 2) - t.sum() * p * (1.0 - p)
                share[i, a:b], extra[i, a:b] = p, np.maximum(0.0, excess / np.maximum((t ** 2).sum() * p ** 2, 1e-12))

    arrays.by_blocks(read, dec.N, G, width)
    weights, spreads = np.zeros((len(sections), G)), np.zeros(len(sections))
    for i, cells in enumerate(sections):
        genes, n_cells = np.flatnonzero(share[i] > 0.0), cells.stop - cells.start
        if len(genes) < 2 or n_cells < 4:
            continue
        p, a, T, Y = share[i, genes], extra[i, genes], of_total[start[i] : start[i + 1]], at_places[start[i] : start[i + 1]][:, genes]
        n, tame = np.maximum(equal_cells[places[i]], 1.0), 1.0 / (1.0 + a * total[cells].mean() * p)
        unit = max(2.0 * np.sqrt(2.0 / max(n_cells / equal_cells[level.codes == i].mean(), 2.0)), 1e-6)
        T_, n_, p_, a_ = arrays.put(T[:, None]), arrays.put(n[:, None]), arrays.put(p[None]), arrays.put(a[None])

        def votes(f: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """New weights of the genes at the factors f, and what they add up to at every place."""
            of_all, F = arrays.put((w * tame * p / np.sum(w * tame * p))[None]), arrays.put(f[:, None]) * T_

            def block(j: int, k: int):
                y, mean = arrays.put(Y[:, j:k]), F * p_[:, j:k]
                law = (mean * ((1.0 - of_all[:, j:k]).clip(0.0) + a_[:, j:k] * mean) / n_).clip(1e-12)
                w = 1.0 / (1.0 + ((((y - mean) ** 2 / law).mean(0) - 1.0).clip(0.0) / unit) ** 2)
                return arrays.get(w), arrays.get(arrays.double(y) @ arrays.double(w * arrays.put(tame[j:k])))          # whatever the order of the genes

            w, by_place = zip(*arrays.by_blocks(block, len(T), len(genes), 1024))
            return np.concatenate(w), np.sum(by_place, axis=0)

        middle = np.concatenate(share_out(
            lambda j: np.exp(np.median(np.log(np.maximum(Y[j : j + 256], 1e-12)) - np.log(T[j : j + 256])[:, None] - np.log(p)[None], axis=1)),
            list(range(0, len(T), 256)),
        ))
        best = -1.0
        for f in (np.ones(len(T)), np.clip(middle, 0.05, 20.0)):
            w = np.ones(len(genes))
            for _ in range(8):
                f = f * (np.sum(T) / np.sum(T * f))
                w, v = votes(f, w)
                f, spread = _shrunk(v, w * tame, p, a, T, n, None)
            if w.sum() > best + 1e-9:
                best, weights[i, genes], spreads[i] = w.sum(), w * tame, spread
    # The last step once more, for all cells
    of_all_genes = np.asarray(X @ weights.T)[np.arange(dec.N), dec.sample_codes]
    at_cells = arrays.get(levels[0].walk(arrays.put(np.column_stack([of_all_genes, total])), NEAR * 4 ** 2))
    factor = np.ones(dec.N)
    for i, cells in enumerate(sections):
        if weights[i].any():
            v, T = np.maximum(at_cells[cells, 0], 0.0), np.maximum(at_cells[cells, 1], 1e-12)
            f, _ = _shrunk(v, weights[i], share[i], extra[i], T, np.maximum(equal_cells[level.group[cells]], 1.0), spreads[i])
            factor[cells] = f * (total[cells].sum() / np.sum(total[cells] * f))
    return factor


def _shrunk(votes, u, p, a, T, n, spread: float | None) -> tuple[np.ndarray, float]:
    """Factors from the votes of genes with weights u, shrunk towards 1 by their noise, and the variance of the true ones (estimated if not given)."""
    all_ = float(np.sum(u * p))
    f = votes / (T * all_)
    noise = (float(np.sum(u * u * p)) / T + float(np.sum(u * u * a * p * p))) / (n * all_ ** 2)
    spread = max(0.0, float(np.var(f)) - float(np.mean(noise))) if spread is None else spread
    f = 1.0 + spread / np.maximum(spread + noise, 1e-300) * (f - 1.0)
    return np.where(np.isfinite(f) & (f > 1e-6), f, 1.0), spread


def _depth_curves(dec: SpatialComplex, sections: list[slice], X: sp.csc_matrix) -> list[DepthCurves]:
    """0/1 data: the response of every gene to the depth of a cell, learned between places (see depth.py), for every sample."""
    hops = (dec.G0 @ dec.G0 + dec.G0).tocsr()
    hops.setdiag(0.0)
    hops.eliminate_zeros()
    rows, curves = X.tocsr(), []
    for cells in sections:
        B = rows[cells]
        curve = DepthCurves(fit_binary_cloglog_newton(B)[0], np.asarray(B.mean(axis=0)).ravel())
        curves.append(curve.fit(B, hops[cells][:, cells]) if B.shape[0] >= 2 else curve)
    return curves


def _two_shares(first: np.ndarray, second: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares on two non-negative profiles with coefficients >= 0, for many right-hand sides (r1, r2: their products with the profiles)."""
    s11, s12, s22 = max(float(first @ first), 1e-300), float(first @ second), max(float(second @ second), 1e-300)
    det = s11 * s22 - s12 * s12
    a, b = ((s22 * r1 - s12 * r2) / det, (s11 * r2 - s12 * r1) / det) if det > 1e-12 * s11 * s22 else (r1 / s11, 0.0 * r2)
    return np.where(b < 0.0, np.maximum(r1 / s11, 0.0), np.maximum(a, 0.0)), np.where(a < 0.0, np.maximum(r2 / s22, 0.0), np.maximum(b, 0.0))


def _residuals_of_counts(arrays: Arrays, finest: Level, sections: list[slice], X, depth: np.ndarray):
    """
    U = (X - depth p) / rms, with mean 0 whatever a place captures and under any mixture of cell types of different RNA content; what can be tested
    (samples x genes); and how the variance of a gene is shared between a part that grows with the depth and one that grows with its square, from
    differences between neighbours, which cancel a pattern (Rice 1984), and never less than counting gives (samples x genes x 2).
    """
    U, xp = arrays.xp.zeros_like(X), arrays.xp
    measured, share, counting = np.zeros((len(sections), X.shape[1])), np.zeros((len(sections), X.shape[1], 2)), []
    for i, cells in enumerate(sections):
        Xs, d = X[cells], depth[cells]
        x = arrays.sums(Xs)
        p = x / max(float(d.sum()), 1e-300)
        R = Xs - arrays.put(d[:, None]) * arrays.put(p[None])
        rms = np.sqrt(arrays.sums(R * R) / len(d))
        measured[i] = arrays.get(_varies(Xs, xp)) * (x > 0.0) * (rms > 1e-8)
        U[cells] = R * arrays.put((measured[i] / np.maximum(rms, 1e-8))[None])
        counting.append(p * d.mean() / np.maximum(rms, 1e-8) ** 2)
    U2, links = U * U, finest.touched / np.maximum(finest.touched - 1.0, 1.0)
    half = xp.where(arrays.put(finest.touched[:, None]) > 1.0, 0.5 * arrays.put(links[:, None]) * (U2 + finest.walk(U2, 1) - 2.0 * U * finest.walk(U, 1)), U2)
    for i, cells in enumerate(sections):
        L = depth[cells] / max(float(depth[cells].mean()), 1e-300)
        r1, r2 = (arrays.get(arrays.put(v[None]) @ half[cells]).ravel() - counting[i] * float(L @ v) for v in (L, L * L))
        a, b = _two_shares(L, L * L, r1, r2)
        share[i] = np.stack([a + counting[i], b * float(np.mean(L * L))], axis=1)
    return U, measured, share


def _residuals_of_01(sections: list[slice], X: np.ndarray, a: int, curves: list[DepthCurves], total: np.ndarray):
    """The same for 0/1 data: residuals around the response of the genes to depth; the variance is shared between a constant and the depth."""
    U, measured, share = np.zeros(X.shape), np.zeros((len(sections), X.shape[1])), np.zeros((len(sections), X.shape[1], 2))
    genes = np.arange(a, a + X.shape[1])
    for i, cells in enumerate(sections):
        Xs, at = X[cells], np.arange(cells.stop - cells.start)
        p, R = curves[i].predicted(at, genes), curves[i].residual(Xs, at, genes)
        R -= R.mean(axis=0)
        rms = np.sqrt(np.mean(R * R, axis=0))
        measured[i] = _varies(Xs) & (rms > 1e-8)
        U[cells] = R * (measured[i] / np.maximum(rms, 1e-8))
        v, t, one = np.maximum(p * (1.0 - p), 1e-8), total[cells] / max(float(total[cells].mean()), 1e-300), np.ones(len(at))
        share[i] = np.stack(_two_shares(one, t, one @ v, t @ v), axis=1)
    return U, measured, share


def _standard(dec: SpatialComplex, sections: list[slice], X: np.ndarray, state_basis: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Values in units of their deviation, and what can be tested (samples x genes)."""
    R = X.copy() if state_basis is None else gcv_ridge_residual(state_basis, X, device=dec.device)[0]
    finite, measured = np.isfinite(R).all(axis=0), np.zeros((len(sections), X.shape[1]))
    for i, cells in enumerate(sections):
        r = R[cells] - R[cells].mean(axis=0)
        sd = r.std(axis=0)
        measured[i] = finite & _varies(X[cells]) & (sd > 1e-8)
        R[cells] = np.where(measured[i] > 0.0, r / np.maximum(sd, 1e-8), 0.0)
    return R, measured


def _balanced(arrays: Arrays, X, root: np.ndarray):
    """
    X / r - p r with r = sqrt(depth), in units of its deviation: 0 on average at every place without a pattern, whatever mixture of cell sizes stands there
    and however much the place captures (it enters every cell size by the same factor; so it does for powers of the depth, and for nothing else), and
    equally noisy at every depth. No value counts for more than the 4th largest: what fewer than 4 cells have is no property of a place.
    """
    root_ = arrays.put(root[:, None])
    S = X / root_.clip(1e-30)
    S = S - root_ * arrays.put((arrays.sums(S) / max(float(root.sum()), 1e-300))[None])
    if len(S) >= 4:
        S = arrays.xp.minimum(S, arrays.from_top(S, 4))
    sd = np.sqrt(np.maximum(arrays.sums(S * S) / len(S) - (arrays.sums(S) / len(S)) ** 2, 0.0))
    return S * arrays.put((1.0 / np.maximum(sd, 1e-12))[None])


def find_svgs(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    gene_names: list[str] | np.ndarray | None = None,
    state_basis: np.ndarray | None = None,
    edge_integrity: np.ndarray | None = None,
    n_probes: int = 192,
    batch_genes: int | None = None,
    seed: int = 0,
    _allow_count_model: bool = True,
) -> SVGResult:
    """
    Discover calibrated SVGs in native 2D, 3D, or multi-sample tissues across broad, focal, and periodic patterns.

    n_probes has no effect: it is accepted because older versions, which drew random probes, had it.
    """
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")
    gene_names = np.array([f"gene_{g}" for g in range(G)]) if gene_names is None else np.asarray(gene_names)

    # What kind of numbers these are
    if sp.issparse(X):
        X = X.tocsc(copy=True)
        X.sum_duplicates()
        X.eliminate_zeros()
    else:
        X = np.asarray(X)
    counts = bool(_allow_count_model and state_basis is None and is_raw_integer_counts(X))
    zero_one = bool(_allow_count_model and state_basis is None and not counts and is_binary_count_matrix(X))
    undivided = counts or zero_one
    if undivided and not sp.issparse(X):
        X = sp.csc_matrix(X)

    # All cells in spatial order, sample by sample (cells at one place by their counts): the order of the input cannot matter, and neighbours are close
    # in memory.
    squares = np.zeros(N)
    if sp.issparse(X):
        for j in range(0, X.nnz, 2 ** 22):
            squares += np.bincount(X.indices[j : j + 2 ** 22], X.data[j : j + 2 ** 22].astype(np.float64) ** 2, N)
    else:
        squares += np.einsum("ij,ij->i", X, X, dtype=np.float64)
    total = np.asarray(X.sum(axis=1, dtype=np.float64)).ravel()
    order = canonical_cell_order(dec.coords, dec.sample_codes, tie_key=np.round(total, 8) + 1e-3 * np.round(np.sqrt(np.maximum(squares, 0.0)), 8))
    if sp.issparse(X):
        rank = np.empty(N, dtype=X.indices.dtype)
        rank[order] = np.arange(N)
        X.indices = rank[X.indices]
        X.has_sorted_indices = False
    else:
        X = X[order]
    dec, total = dec.taken_in(order), total[order]
    state_basis = None if state_basis is None else np.asarray(state_basis)[order]
    sections = [slice(int(cells[0]), int(cells[-1]) + 1) for cells in dec.sample_indices]
    arrays = Arrays(dec.device == "cuda")

    # Walks between ever larger groups of cells, as long as 64 groups are left
    piece, levels = connected_components(dec.G0, directed=False)[1], []
    n_levels = 1
    while N >= 64 * dec.n_samples * 2 ** (dec.ndim * n_levels):
        n_levels += 1
    for m in reversed(range(n_levels)):
        levels.insert(0, Level(arrays, dec, piece, levels[0].group if levels else piece, 2 ** (dec.ndim * m)))
    rng = np.random.default_rng(seed + 303)
    bases = [_tree_basis(level.coords, level.codes, np.arange(level.n), rng, columns=2 ** 23 // level.n) for level in levels]
    if dec.n_samples > 1:
        bases = [basis[:, 1:] for basis in bases]                    # without the means of the samples: the data are centred there
    bands = [_Band(arrays, level, basis, steps) for level, basis, steps in (*((*pair, NEAR) for pair in zip(levels, bases)), (levels[-1], bases[-1], 4 * NEAR))]
    finest = levels[0]

    # The weight of a cell in its own neighbourhood, and the sum of the squares of the others
    lengths = {}
    for steps in SPOTS:
        own, square = _by_columns(bases[0], arrays, lambda Z, steps=steps: (Z * (W := finest.walk(Z, steps)), W * W))
        lengths[steps] = own, np.maximum(square - own ** 2, 0.0)

    # Totals of the cells, corrected for what a few strong genes do to them
    depth, mode, worst, spread = total, "binary_cloglog" if zero_one else "off", 0.0, 0.0
    if counts:
        depth, mode = np.maximum(total, 0.0), "raw"
        if G >= 2 and N >= 4:
            factor, seen = _capture(arrays, dec, sections, levels, bases, X, depth, batch_genes), depth > 0.0
            change, mode, depth = np.log(np.maximum(factor, 1e-12)) * seen, "eb_ivw", depth * factor
            worst = float(np.abs(change).max())
            spread = max(float(np.sqrt(np.sum(change[cells] ** 2) / max(int(seen[cells].sum()), 1))) for cells in sections)

    # Hot spots: cells of like depth, or cells in surroundings of like depth, trade places (all cells of a sample, if the values are neither counts nor 0/1)
    around = arrays.get(finest.walk(arrays.put(depth[:, None]), SPOTS[-1])).ravel() if undivided else np.zeros(N)
    among_like_cells = HotSpots(arrays, finest, lengths, sections, like_cells(depth, sections)) if counts else None
    in_like_places = HotSpots(arrays, finest, lengths, sections, like_cells(around, sections))

    # Periodograms and their laws, sample by sample
    curves, spectra = _depth_curves(dec, sections, X) if zero_one else None, []
    for i, cells in enumerate(sections):
        grid = NyquistGrid(dec.coords[cells], float(dec.h0_per_sample[i]), float(dec.L_omega_per_sample[i]))
        k = np.sqrt(grid.k2)
        waves = (k > 1.0 / (grid.L_omega + 1e-8)) & (k <= min(0.45 / grid.h0, 0.45 / grid.dx)) & grid.unique_mask & (~grid.real_mask)
        d = depth[cells] if undivided else np.ones(cells.stop - cells.start)
        profiles = [d, d * d] if counts else [np.ones(len(d)), d] if zero_one else [d]
        law = TileNull(grid, waves, profiles, device=dec.device)
        spectra.append((grid, waves, profiles[0], law, arrays.put(law.products) if law.M else None))

    def score(a: int, b: int) -> np.ndarray:
        """p-values of the genes a..b in every part of the test: broad (one per length), focal (one per length), periodic."""
        P, Xb, shares = np.ones((len(bands) + len(SPOTS) + 1, b - a)), _dense(X, a, b), None
        P[len(bands) : -1] = 0.95
        if counts:
            X_ = arrays.put(Xb)
            U, measured, shares = _residuals_of_counts(arrays, finest, sections, X_, depth)
        elif zero_one:
            U, measured, shares = _residuals_of_01(sections, Xb, a, curves, total)
            U = arrays.put(U)
        else:
            Xb, measured = _standard(dec, sections, Xb, state_basis)
            U = arrays.put(Xb)
        testable = measured.any(axis=0)
        if not testable.any():
            return P

        U2, level = U * U, None
        third = np.stack([arrays.sums(U2[cells] * U[cells]) / (cells.stop - cells.start) for cells in sections])
        for m, band in enumerate(bands):
            if band.level is not level:
                level, Y, squares = band.level, band.level.means(U), band.level.squares(U2)
            P[m] = band.pvalues(Y, squares, third, testable)

        if zero_one:
            # Intersection-union test (Berger 1982): a binary hotspot must exceed both its exact depth-curve
            # expectation U (blocking localized depth hot-patches) and raw binary neighbours B (blocking 1 - mu_hat(d) peaks near det -> 1).
            B_m = np.empty(Xb.shape, dtype=np.float32)
            for i, cells in enumerate(sections):
                B_m[cells] = measured[i] * Xb[cells]
            spots = np.maximum(
                in_like_places(U, measured, balanced=False),
                in_like_places(arrays.put(B_m), measured, balanced=False),
            )
        else:
            S = np.empty(Xb.shape, dtype=np.float32)
            for i, cells in enumerate(sections):
                S[cells] = measured[i] * _normal_scores(Xb[cells] / np.maximum(depth[cells], 1e-300)[:, None] if counts else Xb[cells])
            S = arrays.put(S)
            spots = in_like_places(S, measured, balanced=False)
            if counts:
                for i, cells in enumerate(sections):
                    S[cells] = arrays.put(measured[i][None]) * _balanced(arrays, X_[cells], np.sqrt(depth[cells]))
                spots = np.minimum(0.95, 2.0 * np.minimum(spots, among_like_cells(S, measured, balanced=True)))          # the better of two
        P[len(bands) : -1] = spots

        marks, parts, there = U if undivided else S, np.ones((len(sections), b - a)), np.zeros((len(sections), b - a), dtype=bool)
        for i, (grid, waves, mean, law, products) in enumerate(spectra):
            j = np.flatnonzero(measured[i])
            if law.M and len(j):
                f = marks[sections[i]][:, arrays.index(j)]
                share = shares[i, j] / shares[i, j].sum(axis=1, keepdims=True) if undivided else np.ones((len(j), 1))
                power = grid.power_spectrum_batch(f, device=dec.device, mean=mean)[:, waves]
                parts[i, j], there[i, j] = np.clip(law.min_pvalues(power, share, arrays.get(products @ (f * f)).T), 1e-300, 1.0), True
        for j in np.flatnonzero(there.any(axis=0)):
            P[-1, j] = parts[there[:, j], j][0] if there[:, j].sum() == 1 else float(acat_combine(parts[there[:, j], j]))
        return P

    P = np.hstack(arrays.by_blocks(score, N, G, batch_genes))
    broad, focal, periodic = P[: len(bands)].min(axis=0), P[len(bands) : -1].min(axis=0), P[-1]
    pvals = acat_combine(np.minimum(P, 0.95), axis=0)
    qvals = bh_fdr(pvals)
    scores = -np.log10(np.clip(pvals, 1e-300, 1.0))
    names = np.array(["domain_gradient", "focal_hotspot", "periodic_striated"], dtype=object)
    categories = np.where(qvals < 0.05, names[np.argmin(np.stack([broad, focal, periodic]), axis=0)], "non_svg").astype(object)
    table = pd.DataFrame({
        "gene": gene_names, "score": scores, "p_val": pvals, "q_val": qvals,
        "p_global": broad, "p_focal_gkf": focal, "p_periodic_whittle": periodic, "category": categories,
    })
    return SVGResult(
        table=table, pvals=pvals, qvals=qvals, scores=scores, categories=categories,
        exposure_mode=mode, exposure_max_log=worst, exposure_rms_log=spread,
    )
