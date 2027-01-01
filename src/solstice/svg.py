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

import os

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.special import ndtri

from .arrays import Arrays, Level
from .canonical import (
    maybe_recover_counts,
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
from .units import OfTotals, in_one_form, row_sums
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


def _normal_scores(X, cls: np.ndarray | None = None) -> np.ndarray:
    """
    Blom's normal scores of every column among the cells of each class, ties together, centred, in units of their deviation, in O(nnz log nnz). Whatever a class does to the
    distribution of a column (its mean, its spread, how many values are 0), the scores have mean 0 in it.
    """
    C = X.tocsc() if sp.issparse(X) else sp.csc_matrix(X)
    n, G = C.shape
    cls = np.zeros(n, dtype=np.int64) if cls is None else cls
    size = np.bincount(cls)
    K, column = len(size), np.repeat(np.arange(G), np.diff(C.indptr))
    group = column * K + cls[C.indices]
    o = np.lexsort((C.data, group))
    x, g = C.data[o], group[o]
    first = np.flatnonzero(np.r_[True, (np.diff(x) != 0) | (np.diff(g) != 0)][: C.nnz])
    tied, seen, of = np.diff(np.r_[first, C.nnz]), np.bincount(g, minlength=G * K), np.tile(size, G)
    rank = np.repeat(first + 0.5 * (tied + 1), tied) - (np.cumsum(seen) - seen)[g]           # among the entries of the group that are not 0
    n_zero, below = of - seen, np.bincount(g[x < 0.0], minlength=G * K)
    blom = lambda r, m: ndtri((r - 0.375) / (m + 0.25))  # noqa: E731
    out = blom(np.maximum(below + 0.5 * (n_zero + 1.0), 1.0), of).reshape(G, K).T[cls]
    out[C.indices[o], column[o]] = blom(np.where(x > 0.0, rank + n_zero[g], rank), of[g])
    of_class = sp.csr_matrix((np.ones(n), (cls, np.arange(n))), shape=(K, n))
    out -= (of_class @ out / size[:, None])[cls]
    return out / np.maximum(out.std(axis=0), 1e-12)


def _above_least(X: np.ndarray | sp.spmatrix) -> np.ndarray | None:
    """Values from which the mean of the gene was taken: 0 became the least value of the gene, which then many cells share. If most genes have such a value: how far others are above it."""
    X = (X.toarray() if sp.issparse(X) else np.asarray(X)).astype(np.float64)
    least = X.min(axis=0)
    shared = np.sum(X == least, axis=0) > 1
    return X - least if np.isfinite(least).all() and np.mean(shared) > 0.5 else None


def _seen_equally(X: sp.csr_matrix, bend: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Values may be divided by the total of a cell, or be logarithms: they still tell how much was seen of it, by their total, by how many genes are there, and by how many equal ones would
    share as much. Of these three that mixture is taken which goes best with the genes as a whole: with their values, and with whether they are there at all, for a value divided by the total
    may be right on average however little was seen. Cells that are alike in it make a class, about as many as there are classes. For a gene it is told by the other half of the genes, for a
    class must not know the gene; but for the total, which is that of all: of a share the rest is told by the others. Returns the classes (cells x halves) and the half of every gene.
    """
    n, G = X.shape
    row, y = np.repeat(np.arange(n), np.diff(X.indptr)), np.expm1(bend * X.data) if bend else X.data
    total, squares = (np.bincount(X.indices, v, G) for v in (X.data, X.data**2))
    varies = np.maximum(squares - total**2 / n, 0.0)
    unit = np.where(varies > 1e-12 * squares, 1.0 / np.sqrt(np.where(varies > 0.0, varies, 1.0)), 0.0)
    there = sp.csr_matrix(((X.data > 0.0).astype(np.float64), X.indices, X.indptr), shape=X.shape)
    often = np.bincount(X.indices, there.data, G)
    unit_there = np.where((often > 0.0) & (often < n), 1.0 / np.sqrt(np.maximum(often * (1.0 - often / n), 0.5)), 0.0)
    whole, genes, cls = row_sums(X, y), X.T.tocsr(), np.empty((n, 2), dtype=np.int64)
    of_cell = whole[genes.indices] / max(float(whole.max()), 1e-300)
    known = np.column_stack([row_sums(genes, v) for v in (genes.data, genes.data**2, genes.data * of_cell, genes.data * of_cell**2)])
    half = np.unique(known, axis=0, return_inverse=True)[1].ravel() % 2                  # every second one of them in order; those that are told apart by nothing stay together
    for h in range(2):
        other = half[X.indices] != h
        much, many, even = (np.bincount(row[other], v[other], n) for v in (y, (y > 0.0).astype(np.float64), y * y))
        F = np.column_stack([whole, many, much**2 / np.where(even > 0.0, even, 1.0)])
        F = F / np.maximum(np.abs(F).max(axis=0), 1e-300)
        F -= F.mean(axis=0)
        Q, s, _ = np.linalg.svd(F, full_matrices=False)
        Q = Q[:, s > 1e-6 * max(float(s[0]), 1e-300)] if s[0] > 1e-9 else Q[:, :0]
        goes = np.vstack([(X.T @ Q) * unit[:, None], (there.T @ Q) * unit_there[:, None]])
        told = Q @ np.linalg.eigh(goes.T @ goes)[1][:, -1] if Q.shape[1] else np.zeros(n)
        way = F.T @ told
        told *= -1.0 if way[np.argmax(np.abs(way))] < 0.0 else 1.0                           # more is more
        told = np.round(told / max(float(np.abs(told).max()), 1e-300), 9)                    # what differs by rounding only is the same
        edges = np.unique(np.sort(told)[:: max(1, int(np.sqrt(n)))])
        cls[:, h] = np.unique(np.searchsorted(edges, told, side="right"), return_inverse=True)[1].ravel()
    return cls, half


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
            return BtZ * BtZ, AZ * AZ, AZ * back(self.broad(AZ)), Z * AZ, Z * level.walk(Z, 2 * steps)

        a1, a2, a3, diagonal, own = _by_columns(basis, arrays, task)
        n = level.size
        between = np.maximum(a2 - diagonal ** 2, 0.0)
        pairs = between + (1.0 - 1.0 / n) * a1 ** 2
        triples = np.maximum(a3 - 3.0 * a2 * a1 / n + 2.0 * a1 ** 3 / n ** 2, 0.0)
        self._weights = arrays.double(arrays.put(np.stack([a1, 2.0 * pairs, 8.0 * triples])))
        self._between = arrays.double(arrays.put(2.0 * between))
        self._within = arrays.double(arrays.put(2.0 * (a1 ** 2)))
        self._inv_n = arrays.put((1.0 / n)[:, None])
        seen = np.unique(np.linspace(0, level.n - 1, int(np.clip(2 ** 22 // level.n, 4, 64))).astype(np.int64))
        rows = arrays.get(back(self.broad(arrays.put(np.arange(level.n)[:, None] == seen))))
        cubes = np.sum(rows ** 3 / np.sqrt(n)[:, None], axis=0) / np.sqrt(n[seen]) - rows[seen, np.arange(len(seen))] ** 3 / n[seen] ** 2
        self._cubes = 4.0 * np.bincount(level.codes, a1 * a2 / n) * (cubes.sum() / max(float(np.sum(a1[seen] * a2[seen] / n[seen])), 1e-300))
        self._isolated = own >= 0.999
        own_safe = np.where(self._isolated, 0.0, own)
        self._own, self._others = arrays.put(own_safe[:, None]), arrays.put(1.0 / (1.0 - own_safe[:, None]))
        if np.any(self._isolated):
            self._iso_mask = arrays.put(self._isolated[:, None].astype(np.float32))
            n_s = int(level.codes.max()) + 1
            s_cnt = np.maximum(np.bincount(level.codes, minlength=n_s).astype(np.float64), 1.0)
            self._iso_mean = arrays.put(sp.csr_matrix((1.0 / s_cnt[level.codes], (level.codes, np.arange(level.n))), shape=(n_s, level.n)))
            self._iso_codes = arrays.index(level.codes)
        else:
            self._iso_mask = None

    def broad(self, Y):
        return self.level.centre(self.level.walk(Y, self.steps))

    def pvalues(self, Y, squares, third: np.ndarray, valid: np.ndarray, fourths=None) -> np.ndarray:
        """
        Y: means of the groups; squares: mean squares of their cells; fourths: mean fourth powers of their cells; third: third moments (samples x genes).
        The variance around a group is that of the others a walk of twice the length away; within-group pairs use the exact unbiased (squares^2 - fourths / n)
        identity so coarse groups containing two heavy-tailed cells never collapse their own pair variance when neighbouring groups are empty.
        """
        a, w = self.a, self._weights
        around = ((self.level.spread(squares, 2 * self.steps) - self._own * squares) * self._others).clip(0.0)
        if self._iso_mask is not None:
            # Isolated groups have no external walk neighbours: use the sample-wide mean variance rather than self-squares.
            s_mean = self._iso_mean @ squares
            around = around * (1.0 - self._iso_mask) + s_mean[self._iso_codes] * self._iso_mask
        singles, mean, triples = (a.get(w[i] @ a.double(v)) for i, v in ((0, squares), (0, around), (2, squares * around ** 2)))
        if fourths is not None:
            within_pair = (a.double(squares) ** 2 - a.double(fourths) * a.double(self._inv_n)).clip(0.0)
            variance = a.get(self._between @ a.double(squares * around)) + a.get(self._within @ within_pair)
        else:
            variance = a.get(w[1] @ a.double(squares * around))
        Q = a.sums(self.broad(Y) ** 2) - singles + mean
        return liu_tang_zhang_chi2_pvalues(np.maximum(Q, 0.0), mean, variance, triples + self._cubes @ third ** 2, valid_mask=valid)


def _capture(arrays: Arrays, dec: SpatialComplex, sections: list[slice], levels: list[Level], bases: list, X: sp.csc_matrix, total: np.ndarray, width, edge_integrity: np.ndarray | None = None) -> np.ndarray:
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
    weights = np.zeros((len(sections), G))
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
                best, weights[i, genes] = w.sum(), w * tame
    # Cell-level boundary-respecting bilateral EB factor (zero 64-step isotropic cross-border dipole!):
    # Each edge weight is gated by exact analytical per-cell counting variance exp(-0.5*(r_u - r_v)^2 / (v_u + v_v))
    # (and domain edge_integrity when supplied), so sharp domain borders NEVER bleed into depth while smooth
    # regions denoise cleanly; 1-hop spatial covariance collapses factor -> 1.0 on any spatial permutation null.
    of_all_genes = np.asarray(X @ weights.T)[np.arange(dec.N), dec.sample_codes]
    edge_int_mat = None
    if edge_integrity is not None and dec.E > 0:
        ei_w = np.clip(np.asarray(edge_integrity, dtype=np.float64), 0.0, 1.0)
        eu, ev = dec.edges[:, 0], dec.edges[:, 1]
        edge_int_mat = sp.csr_matrix(
            (np.concatenate([ei_w, ei_w]), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))),
            shape=(dec.N, dec.N),
        )
    factor = np.ones(dec.N)
    for i, cells in enumerate(sections):
        if weights[i].any():
            all_ = float(np.sum(weights[i] * share[i]))
            if all_ <= 1e-300:
                continue
            Ti = total[cells]
            pos_c = Ti > 0.0
            n_s = len(Ti)
            if int(pos_c.sum()) < 4:
                continue
            r_c = np.where(pos_c, of_all_genes[cells] / np.maximum(Ti * all_, 1e-300), 1.0)
            w2p = float(np.sum(weights[i] ** 2 * share[i])) / (all_ ** 2)
            w2ap2 = float(np.sum(weights[i] ** 2 * extra[i] * share[i] ** 2)) / (all_ ** 2)
            var_count = np.where(pos_c, w2p / np.maximum(Ti, 1.0) + w2ap2, 1e6)

            # 1-hop spatial covariance on section i: strictly <= 0 under any spatial permutation null!
            G_s = dec.G0[cells, cells].tocoo()
            ok_e = (G_s.row != G_s.col) & pos_c[G_s.row] & pos_c[G_s.col]
            if not np.any(ok_e):
                continue
            ru, rv, gw = G_s.row[ok_e], G_s.col[ok_e], G_s.data[ok_e]
            r_mu = float(np.mean(r_c[pos_c]))
            cov_spatial = float(np.sum(gw * (r_c[ru] - r_mu) * (r_c[rv] - r_mu)) / max(float(np.sum(gw)), 1e-300))
            if cov_spatial <= 0.0:
                continue

            # Exact bilateral boundary-respecting affinity (scale = analytical counting variance v_u + v_v)
            aff = np.exp(-0.5 * ((r_c[ru] - r_c[rv]) ** 2) / np.maximum(var_count[ru] + var_count[rv], 1e-12))
            if edge_int_mat is not None:
                ei_s = np.asarray(edge_int_mat[cells, cells][ru, rv]).ravel()
                aff = aff * ei_s
            w_e = gw * aff
            W_b = sp.csr_matrix((w_e, (ru, rv)), shape=(n_s, n_s))
            # 1-hop bilateral estimate combining self + compatible neighbors (exact inverse-variance weighting)
            inv_v = np.where(pos_c, 1.0 / np.maximum(var_count, 1e-12), 0.0)
            num_r = inv_v * r_c + np.asarray(W_b @ (inv_v * r_c)).ravel()
            den_r = inv_v + np.asarray(W_b @ inv_v).ravel()
            f_raw = np.where(den_r > 1e-30, num_r / np.maximum(den_r, 1e-30), 1.0)
            # Effective bilateral variance of f_raw (includes both counting noise and empirical cell-level dispersion)
            w_self = inv_v / np.maximum(den_r, 1e-30)
            w_nbr2 = np.asarray(W_b.multiply(W_b) @ (inv_v * inv_v)).ravel() / np.maximum(den_r * den_r, 1e-30)
            n_eff_b = 1.0 / np.maximum(w_self * w_self + w_nbr2, 1e-30)
            # Compatible-edge Rice dispersion (captures correlated cell-type variance within domains, ignoring sharp borders)
            emp_var = 0.5 * float(np.sum(w_e * (r_c[ru] - r_c[rv]) ** 2) / max(float(np.sum(w_e)), 1e-30)) if float(np.sum(w_e)) > 1e-12 else 0.0
            noise_tot = np.maximum(1.0 / np.maximum(den_r, 1e-30), emp_var / np.maximum(n_eff_b, 1.0))
            f = 1.0 + cov_spatial / np.maximum(cov_spatial + noise_tot, 1e-300) * (f_raw - 1.0)
            f = np.where(np.isfinite(f) & (f > 1e-6), f, 1.0)
            factor[cells] = f * (Ti.sum() / np.sum(Ti * f))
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


def _three_shares(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, r0: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact column-independent non-negative least squares onto 3 profiles (v0, v1, v2) via closed-form 7-face KKT enumeration."""
    vs = (v0, v1, v2)
    G3 = np.array([[float(vs[a] @ vs[b]) for b in range(3)] for a in range(3)], dtype=np.float64)
    G3 += 1e-12 * max(float(np.trace(G3)), 1e-300) * np.eye(3)
    R = (r0, r1, r2)
    n_g = len(r0)
    best_obj = np.full(n_g, np.inf, dtype=np.float64)
    best_c = [np.zeros(n_g, dtype=np.float64) for _ in range(3)]
    # Enumerate all 8 active subsets S subset {0, 1, 2} strictly elementwise across genes (0-ULP column-order invariant!)
    for mask_bits in range(8):
        idx = [k for k in range(3) if (mask_bits >> k) & 1]
        c_cand = [np.zeros(n_g, dtype=np.float64) for _ in range(3)]
        if len(idx) == 1:
            k0 = idx[0]
            c_cand[k0] = R[k0] / max(G3[k0, k0], 1e-300)
        elif len(idx) == 2:
            k0, k1 = idx
            inv2 = np.linalg.inv(G3[np.ix_(idx, idx)])
            c_cand[k0] = inv2[0, 0] * R[k0] + inv2[0, 1] * R[k1]
            c_cand[k1] = inv2[1, 0] * R[k0] + inv2[1, 1] * R[k1]
        elif len(idx) == 3:
            inv3 = np.linalg.inv(G3)
            for a in range(3):
                c_cand[a] = inv3[a, 0] * R[0] + inv3[a, 1] * R[1] + inv3[a, 2] * R[2]
        feas = (c_cand[0] >= -1e-15) & (c_cand[1] >= -1e-15) & (c_cand[2] >= -1e-15)
        if not np.any(feas):
            continue
        c0c, c1c, c2c = (np.maximum(c_cand[a], 0.0) for a in range(3))
        # Quadratic objective 0.5 * c^T G3 c - r^T c:
        quad = (
            0.5 * (G3[0, 0] * c0c * c0c + G3[1, 1] * c1c * c1c + G3[2, 2] * c2c * c2c)
            + G3[0, 1] * c0c * c1c + G3[0, 2] * c0c * c2c + G3[1, 2] * c1c * c2c
            - (R[0] * c0c + R[1] * c1c + R[2] * c2c)
        )
        imp = feas & (quad < best_obj)
        if np.any(imp):
            best_obj = np.where(imp, quad, best_obj)
            best_c[0] = np.where(imp, c0c, best_c[0])
            best_c[1] = np.where(imp, c1c, best_c[1])
            best_c[2] = np.where(imp, c2c, best_c[2])
    return best_c[0], best_c[1], best_c[2]


def _residuals_of_counts(arrays: Arrays, finest: Level, sections: list[slice], X, depth: np.ndarray):
    """
    Derived NB-score Berkson-invariant count residual U_ig = d_i^(gamma_g) * (X_ig - p_gamma * d_i) / rms:
    1. Pilot Rice 1-hop differences measure biological overdispersion share eta_g = v_quad / (v_lin + v_quad) in [0, 1].
    2. Requiring bounded shallow-cell variance as d_i -> 0+ (1 + 2*gamma_g >= 0 <=> gamma_g >= -1/2) while interpolating
       from pure Poisson Fisher score (eta_g = 0 -> gamma_g = 0) to overdispersed Anscombe/NB stabilization (eta_g = 1 -> gamma_g = -1/2)
       uniquely yields gamma_g = -0.5 * eta_g in [-0.5, 0], with exact Berkson zero-mean homogeneity c(x)^(1 + gamma_g)
       and variance exponents {1 - eta_g, 2 - eta_g} subset [0, 2] spanned by [1, L, L^2].
    """
    U0, xp = arrays.xp.zeros_like(X), arrays.xp
    measured, share, counting0 = np.zeros((len(sections), X.shape[1])), np.zeros((len(sections), X.shape[1], 3)), []
    for i, cells in enumerate(sections):
        Xs, d = X[cells], depth[cells]
        x = arrays.sums(Xs)
        p = x / max(float(d.sum()), 1e-300)
        R = Xs - arrays.put(d[:, None]) * arrays.put(p[None])
        rms = np.sqrt(arrays.sums(R * R) / len(d))
        measured[i] = arrays.get(_varies(Xs, xp)) * (x > 0.0) * (rms > 1e-8)
        U0[cells] = R * arrays.put((measured[i] / np.maximum(rms, 1e-8))[None])
        counting0.append(p * d.mean() / np.maximum(rms, 1e-8) ** 2)
    U0_2, links = U0 * U0, finest.touched / np.maximum(finest.touched - 1.0, 1.0)
    half0 = xp.where(arrays.put(finest.touched[:, None]) > 1.0, 0.5 * arrays.put(links[:, None]) * (U0_2 + finest.walk(U0_2, 1) - 2.0 * U0 * finest.walk(U0, 1)), U0_2)

    # What two neighbours differ by is the variance of both: so it is held against what both have of the depth
    of_all = [np.ones(len(depth)), np.zeros(len(depth)), np.zeros(len(depth))]
    for cells in sections:
        L = depth[cells] / max(float(depth[cells].mean()), 1e-300)
        of_all[0][cells], of_all[1][cells], of_all[2][cells] = L > 0.0, L, L * L
    of_all = np.column_stack(of_all)
    both = np.where(finest.touched[:, None] > 1.0, 0.5 * links[:, None] * (of_all + arrays.get(finest.walk(arrays.put(of_all), 1))), of_all).astype(np.float64)

    U = arrays.xp.zeros_like(X)
    counting_c0, counting_c1 = [], []
    for i, cells in enumerate(sections):
        Xs, d = X[cells], depth[cells]
        L = d / max(float(depth[cells].mean()), 1e-300)
        h0_s, (_, b1, b2) = half0[cells], both[cells].T
        r1_0 = arrays.sums(arrays.put(b1[:, None]) * h0_s) - counting0[i] * float(b1 @ b1)
        r2_0 = arrays.sums(arrays.put(b2[:, None]) * h0_s) - counting0[i] * float(b1 @ b2)
        a0, b0 = _two_shares(b1, b2, r1_0, r2_0)
        v_lin = a0 + counting0[i]
        v_quad = b0 * float(np.mean(L * L))
        eta = np.clip(v_quad / np.maximum(v_lin + v_quad, 1e-12), 0.0, 1.0)
        gamma = -0.5 * eta

        pos = d > 0.0
        log_L = np.where(pos, np.log(np.maximum(L, 1e-30)), 0.0)
        W_gam = np.where(pos[:, None], np.exp(log_L[:, None] * gamma[None, :]), 0.0)
        D_1pg = W_gam * L[:, None]
        XW = Xs * arrays.put(W_gam)
        p_gam = arrays.sums(XW) / np.maximum(np.sum(D_1pg, axis=0), 1e-300)
        R_g = XW - arrays.put(D_1pg) * arrays.put(p_gam[None, :])
        rms_g = np.sqrt(arrays.sums(R_g * R_g) / len(d))
        ok = measured[i] * (rms_g > 1e-8)
        measured[i] = ok
        U[cells] = R_g * arrays.put((ok / np.maximum(rms_g, 1e-8))[None, :])

        p_raw = arrays.sums(Xs) / max(float(d.sum()), 1e-300)
        c_tot = p_raw * max(float(d.mean()), 1e-300) / np.maximum(rms_g, 1e-8) ** 2
        counting_c0.append(eta * c_tot)
        counting_c1.append((1.0 - eta) * c_tot)

    del U0, U0_2, half0
    U2 = U * U
    half = xp.where(arrays.put(finest.touched[:, None]) > 1.0, 0.5 * arrays.put(links[:, None]) * (U2 + finest.walk(U2, 1) - 2.0 * U * finest.walk(U, 1)), U2)
    for i, cells in enumerate(sections):
        d = depth[cells]
        one = (d > 0.0).astype(np.float64)
        L = d / max(float(d.mean()), 1e-300)
        L2 = L * L
        c0_i, c1_i = counting_c0[i], counting_c1[i]
        hs, B = half[cells], both[cells].T
        rhs = [arrays.sums(arrays.put(b[:, None]) * hs) - c0_i * float(B[0] @ b) - c1_i * float(B[1] @ b) for b in B]
        e0, e1, e2 = _three_shares(*B, *rhs)
        share[i] = np.stack([
            (e0 + c0_i) * float(np.mean(one)),
            (e1 + c1_i) * float(np.mean(L)),
            e2 * float(np.mean(L2)),
        ], axis=1)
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
    d_ = (root_ * root_).clip(1e-30)
    Xw = arrays.xp.minimum(X, arrays.from_top(X / d_, 4) * d_) if len(X) >= 4 else X
    S = Xw / root_.clip(1e-30)
    S = S - root_ * arrays.put((arrays.sums(S) / max(float(root.sum()), 1e-300))[None])
    if len(S) >= 4:
        S = arrays.xp.minimum(S, arrays.from_top(S, 4))
    sd = np.sqrt(np.maximum(arrays.sums(S * S) / len(S) - (arrays.sums(S) / len(S)) ** 2, 0.0))
    return S * arrays.put((1.0 / np.maximum(sd, 1e-12))[None])


def find_svgs(
    dec: SpatialComplex | str | os.PathLike,
    X: np.ndarray | sp.spmatrix | None = None,
    gene_names: list[str] | np.ndarray | None = None,
    state_basis: np.ndarray | None = None,
    edge_integrity: np.ndarray | None = None,
    n_probes: int = 192,
    batch_genes: int | None = None,
    seed: int = 0,
    _allow_count_model: bool = True,
    n_threads: int | None = None,
) -> SVGResult:
    """
    Discover calibrated SVGs in native 2D, 3D, or multi-sample tissues across broad, focal, and periodic patterns.

    Accepts either `(dec: SpatialComplex, X)` or a `.pbx` file path / HTTP(S) URL / `PbxReader` as the first argument.
    n_probes has no effect: it is accepted because older versions, which drew random probes, had it.
    """
    from .solver import use_threads
    with use_threads(n_threads):
        return _find_svgs_impl(
            dec, X=X, gene_names=gene_names, state_basis=state_basis,
            edge_integrity=edge_integrity, n_probes=n_probes,
            batch_genes=batch_genes, seed=seed, _allow_count_model=_allow_count_model,
        )


def _find_svgs_impl(
    dec: SpatialComplex | str | os.PathLike,
    X: np.ndarray | sp.spmatrix | None = None,
    gene_names: list[str] | np.ndarray | None = None,
    state_basis: np.ndarray | None = None,
    edge_integrity: np.ndarray | None = None,
    n_probes: int = 192,
    batch_genes: int | None = None,
    seed: int = 0,
    _allow_count_model: bool = True,
) -> SVGResult:
    from ._pbx import is_pbx_source, load_pbx

    if is_pbx_source(dec):
        X_p, c_p, s_p, g_p = load_pbx(dec, require_spatial=True)
        dec = SpatialComplex(c_p, samples=s_p, seed=seed)
        if X is None:
            X = X_p
        if gene_names is None:
            gene_names = g_p
    elif X is None:
        raise ValueError("X is required unless the first argument is a .pbx spatial source.")
    X = X if sp.issparse(X) else np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be a matrix, cells x genes, not of shape {X.shape}.")
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")
    if not np.isfinite(np.sum(X.data if sp.issparse(X) else X, dtype=np.float64)) and not np.all(np.isfinite(X.data if sp.issparse(X) else X)):
        raise ValueError("Expression matrix X contains NaN or Inf values.")
    gene_names = np.array([f"gene_{g}" for g in range(G)]) if gene_names is None else np.asarray(gene_names)

    # What kind of numbers these are
    classes, half = np.zeros((N, 1), dtype=np.int64), np.zeros(G, dtype=np.int64)
    if sp.issparse(X):
        X = X.tocsc(copy=True)
        X.sum_duplicates()
        X.eliminate_zeros()
    else:
        X = np.asarray(X)
    counts = bool(_allow_count_model and state_basis is None and is_raw_integer_counts(X))
    zero_one = bool(_allow_count_model and state_basis is None and not counts and is_binary_count_matrix(X))
    if _allow_count_model and state_basis is None and (not counts) and (not zero_one):
        X, counts = maybe_recover_counts(X)
        if not counts:                                                   # how much was seen of a cell is not what it expresses
            Y = in_one_form(X)
            if (totals := OfTotals.of(Y)) is not None:
                X, (classes, half) = totals(Y), _seen_equally(Y, totals.bend)
            elif (above := _above_least(X)) is not None:
                classes, half = _seen_equally(in_one_form(above), 0.0)
        if sp.issparse(X):
            X = X.tocsc()
    undivided = counts or zero_one
    if undivided and not sp.issparse(X):
        X = sp.csc_matrix(X)

    dec = dec.facing(X)
    # All cells in spatial order, sample by sample (cells at one place by their counts): the order of the input cannot matter, and neighbours are close
    # in memory.
    squares = np.zeros(N)
    if sp.issparse(X):
        for j in range(0, X.nnz, 2 ** 22):
            squares += np.bincount(X.indices[j : j + 2 ** 22], X.data[j : j + 2 ** 22].astype(np.float64) ** 2, N)
    else:
        squares += np.einsum("ij,ij->i", X, X, dtype=np.float64)
    total = np.asarray(X.sum(axis=1, dtype=np.float64)).ravel()
    key = np.column_stack([np.round(total, 8) + 1e-3 * np.round(np.sqrt(np.maximum(squares, 0.0)), 8), classes])           # two cells at one place may differ in nothing but how much was seen
    order = canonical_cell_order(dec.place, dec.sample_codes, tie_key=np.unique(key, axis=0, return_inverse=True)[1].ravel() if classes.any() else key[:, 0])
    if sp.issparse(X):
        rank = np.empty(N, dtype=X.indices.dtype)
        rank[order] = np.arange(N)
        X.indices = rank[X.indices]
        X.has_sorted_indices = False
    else:
        X = X[order]
    if edge_integrity is not None and dec.E > 0:
        rank_e = np.empty(N, dtype=np.int64)
        rank_e[order] = np.arange(N)
        ends_e = np.sort(rank_e[dec.edges], axis=1)
        edge_integrity = np.asarray(edge_integrity, dtype=np.float64)[np.lexsort((ends_e[:, 1], ends_e[:, 0]))]
    dec, total, classes = dec.taken_in(order), total[order], classes[order]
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
            factor, seen = _capture(arrays, dec, sections, levels, bases, X, depth, batch_genes, edge_integrity=edge_integrity), depth > 0.0
            change, mode, depth = np.log(np.maximum(factor, 1e-12)) * seen, "eb_ivw", depth * factor
            worst = float(np.abs(change).max())
            spread = max(float(np.sqrt(np.sum(change[cells] ** 2) / max(int(seen[cells].sum()), 1))) for cells in sections)

    # Hot spots: stratify counts/binary by depth and continuous matrices by conditional oscillatory dispersion:
    # under any zero-mean spatially independent symmetric noise, sign((G_lso @ Z)_i) is independent of |Z_i| with
    # P(Z_i * (G_lso @ Z)_i <= 0 | |Z_i|) = 1/2, so E[Z_i^2 | Z_i * (G_lso @ Z)_i <= 0] == sigma(x_i)^2 exactly
    # (0 constants, 0 median clamp, exact sign-flip/+shift/*scale/colperm/batch_genes invariance) while excluding
    # spatially coherent up-regulated AND down-regulated compact niches (Z_i * (G_lso @ Z)_i > 0).
    if undivided:
        around = arrays.get(finest.walk(arrays.put(depth[:, None]), SPOTS[-1])).ravel()
    else:
        G_lso = dec.G0.copy().tocsr()
        G_lso.setdiag(0.0)
        G_lso.eliminate_zeros()
        d_lso = np.asarray(G_lso.sum(axis=1)).ravel()
        G_lso = sp.diags(np.where(d_lso > 0.0, 1.0 / np.maximum(d_lso, 1e-300), 0.0)) @ G_lso
        osc_sum = np.zeros(N, dtype=np.float64)
        osc_cnt = np.zeros(N, dtype=np.float64)
        any_act = False
        blk_r = int(batch_genes) if batch_genes else max(1, min(G, (2 ** 21) // max(N, 1)))
        for g0 in range(0, G, blk_r):
            Xb_r = _dense(X, g0, min(g0 + blk_r, G)).astype(np.float64, copy=False)
            Z_blk = np.zeros_like(Xb_r)
            blk_act = False
            for cells in sections:
                Xs = Xb_r[cells]
                Xc = Xs - np.mean(Xs, axis=0, keepdims=True)
                sd = np.sqrt(np.mean(Xc * Xc, axis=0))
                act = sd > 1e-12
                if np.any(act):
                    Z_blk[cells, act] = Xc[:, act] / sd[act][None, :]
                    blk_act = True
                    any_act = True
            if blk_act:
                nb = G_lso @ Z_blk
                mask = (Z_blk != 0.0) & ((Z_blk * nb) <= 0.0)
                osc_sum += np.sum(np.where(mask, Z_blk * Z_blk, 0.0), axis=1)
                osc_cnt += np.sum(mask, axis=1)
        if any_act:
            osc_sd = np.zeros(N, dtype=np.float64)
            for cells in sections:
                cnt_s = osc_cnt[cells]
                has_c = cnt_s > 0.0
                if np.any(has_c):
                    vals = np.sqrt(osc_sum[cells][has_c] / cnt_s[has_c])
                    med_s = float(np.median(vals))
                    osc_sd[cells] = np.where(has_c, np.sqrt(np.where(has_c, osc_sum[cells] / np.maximum(cnt_s, 1.0), 0.0)), med_s)
            around = arrays.get(finest.walk(arrays.put(osc_sd[:, None]), SPOTS[-1])).ravel()
        else:
            around = np.zeros(N)
    among_like_cells = HotSpots(arrays, finest, lengths, sections, like_cells(depth, sections)) if counts else None
    in_like_places = HotSpots(arrays, finest, lengths, sections, like_cells(around, sections))

    # Periodograms and their laws, sample by sample
    curves, spectra = _depth_curves(dec, sections, X) if zero_one else None, []
    for i, cells in enumerate(sections):
        grid = NyquistGrid(dec.place[cells], float(dec.own_h0[i]), float(dec.own_extent[i]))
        k = np.sqrt(grid.k2)
        waves = (k > 1.0 / (grid.L_omega + 1e-8)) & (k <= min(0.45 / grid.h0, 0.45 / grid.dx)) & grid.unique_mask & (~grid.real_mask)
        d = depth[cells] if undivided else np.ones(cells.stop - cells.start)
        profiles = [(d > 0.0).astype(np.float64), d, d * d] if counts else [np.ones(len(d)), d] if zero_one else [d]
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
            S = np.zeros(Xb.shape, dtype=np.float32)
            for h in np.unique(half[a:b]):
                genes = half[a:b] == h
                for i, cells in enumerate(sections):
                    S[np.ix_(np.arange(cells.start, cells.stop), genes)] = measured[i, genes] * _normal_scores(Xb[cells][:, genes], np.unique(classes[cells, h], return_inverse=True)[1].ravel())
            U = arrays.put(S)
        testable = measured.any(axis=0)
        if not testable.any():
            return P

        U2, level = U * U, None
        U4 = U2 * U2
        third = np.stack([arrays.sums(U2[cells] * U[cells]) / (cells.stop - cells.start) for cells in sections])
        for m, band in enumerate(bands):
            if band.level is not level:
                level, Y, squares, fourths = band.level, band.level.means(U), band.level.squares(U2), band.level.squares(U4)
            P[m] = band.pvalues(Y, squares, third, testable, fourths=fourths)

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
        elif counts:
            S = arrays.xp.empty_like(X_)
            for i, cells in enumerate(sections):
                S[cells] = arrays.put(measured[i][None]) * _balanced(arrays, X_[cells], np.sqrt(depth[cells]))
            spots = among_like_cells(S, measured, balanced=True)
        else:
            spots = in_like_places(U, measured, balanced=False)
        P[len(bands) : -1] = spots

        parts, there = np.ones((len(sections), b - a)), np.zeros((len(sections), b - a), dtype=bool)
        for i, (grid, waves, mean, law, products) in enumerate(spectra):
            j = np.flatnonzero(measured[i])
            if law.M and len(j):
                f = U[sections[i]][:, arrays.index(j)]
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
