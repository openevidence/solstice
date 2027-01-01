"""
Does a ligand that the cells around a cell make change what the cell does, through a receptor that it bears?

Where a ligand is made is no accident: other kinds of cells sit there, in other states, read to another depth. So cells are compared that are alike in
    state (principal components that stand above noise),
    depth, domain and section,
    surroundings (states and depth of the cells that a walk of 1, 4 and 16 steps from cell to cell leads to), place, and how crowded it is there,
    ligand and receptor of their own, and their product.
None of this is known from the genes that a question is about: they are left out of the states. And all others know it with errors. If the same errors were left in the ligand and in the
response they would go together, the more surely the more cells there are. So one half of the genes says what is accident in the ligand, and the other half what is left of the response:
their errors have nothing in common. What is left of the ligand made around a cell is accident, and it is asked
    whether more of it is made around cells that bear more of the receptor (co-localization),
    whether a response goes with it, whatever receptor a cell bears: with what the others make beyond what is expected of cells like them,
    whether it does so the more, the more of the receptor a cell bears: this is what a receptor is for,
    whether the response varies more from cell to cell there: where some cells switch the one way and some the other, their mean need not change.
A response may go with the receptor for other reasons than the ligand, and more steeply in some kinds of cells than in others: then it goes with the receptor times whatever such
cells have around them. So what a cell bears of the receptor by accident is held against two parts of the ligand around it. Against what is there by accident, a response tells what
it shows. Against what is expected there, it tells as much less as its slope on this very receptor is seen to change with all else that is known of the cells, or from place to place
(_Steep), once the answer to the ligand itself is taken out.
If the ligand does nothing, every term of the sum
    S = sum over cells of (response that is left) x (exposure that is left)
is as likely positive as negative. How far S strays by chance follows from the terms themselves (_law), from how much neighbours share, for accidents that are
smooth over the tissue are fewer than cells (_Waves), and from how far sums stray for genes that do not answer to each other (_Judges).
The ligand may spread by a walk of 1, 2, 4, ... 512 steps from cell to cell, that is, by up to a dozen cells; the chances of the reaches are combined, and the one that fits best
tells how far it spreads. The response is that of given targets, or of every gene on its own.
"""
from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import pairwise, product
from math import gcd

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.fft import irfftn, next_fast_len, rfftn
from scipy.optimize import brentq, nnls
from scipy.spatial import cKDTree
from scipy.stats import binom, chi2, norm
from scipy.stats import t as student

import re
from .canonical import bh_fdr, canonical_cell_order, compact_groups, in_one_order, is_raw_integer_counts, maybe_recover_counts
from .domains import _block_krylov_svd
from ._lr_resources import get_lr_resource
from ._pbx import is_pbx_source, load_pbx
from .geometry import SpatialComplex
from .solver import blocks_of, cores, share_out, trim_heap, use_threads

REACHES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)                                           # steps from cell to cell by which a ligand may spread
FARTHER = (1024, 2048)                                                                      # and by which it may beyond these, when its range is told
AROUND = (1, 4, 16)                                                                         # steps from cell to cell to a cell's surroundings
NEAREST = (4, 16, 64)                                                                       # how crowded it is: how far away these nearest cells are
KINDS = 2.0                                                                                 # groups of alike cells, against the square root of the number of cells
OTHERS = 256                                                                                # genes that show what genes in general are like
JUDGES = 8                                                                                  # one gene of so many judges how far sums stray, and says nothing about the states
REHEARSED = 32                                                                              # pairs of judges
SHELLS = 2                                                                                  # tiles of waves to an octave
PROBES = 16                                                                                 # random waves with which every tile is measured
TREES = 4                                                                                   # ways to cut cells into groups, over which every sum is averaged
LEAF = 32                                                                                   # cells alike in everything that are compared with each other alone
SHADES = 16                                                                                 # directions in which a tree sees the cells


@dataclass
class CCCResult:
    """
    table: one row for every pair, with the evidence that cells respond to the ligand around them through the receptor that they bear. responses: top responding genes. by_cell_type: for every
    pair, sender type and receiver type, whether ligand and receptor are enriched where cells of the two types touch, beyond what depth makes of it; this says nothing about a response.
    """
    table: pd.DataFrame
    responses: pd.DataFrame | None = None
    by_cell_type: pd.DataFrame | None = None
    n_skipped_pairs: int = 0


def _per(a, b: np.ndarray) -> np.ndarray:
    """a / b, and nothing where b is nothing."""
    some = b > 0.0
    return np.where(some, a / np.where(some, b, 1), 0)


# ---------------------------------------------------------------- cells that are alike


def halves(X: np.ndarray, levels: int, tree: int) -> np.ndarray:
    """
    Groups of cells that are near each other: all cells are cut into halves again and again, each time across a direction in which the cells of a part differ much. It is one at
    random, another one for every tree, turned towards those in which they differ most.
    """
    n, d = X.shape
    X, order, levels = np.array(X, dtype=np.float32), np.arange(n), min(levels, int(np.log2(max(n, 1))))
    some, top = np.random.default_rng([8, 31, tree]).standard_normal((levels, d, 1)).astype(np.float32), min(levels, 4)

    def cut(level: int, part: int, parts: int):
        """So many parts of this level, from this one on, are cut into halves."""
        ends = (np.arange(2 * part, 2 * (part + parts) + 1) * n) // (2 << level)            # of the halves; ends[::2]: of the parts
        here = slice(ends[0], ends[-1])
        ends = ends - ends[0]
        first, size = ends[:-1:2], np.diff(ends[::2])
        m = int(size.max())
        # parts may differ by a cell: in a shorter one the last stands twice, without weight
        at, short, x = np.minimum(first[:, None] + np.arange(m), ends[2::2, None] - 1), size < m, X[here]
        P = x[at]
        P[short, -1] = 0.0
        P -= (P.sum(axis=1) / size[:, None].astype(np.float32))[:, None]
        P[short, -1] = 0.0
        along = (P @ (P.transpose(0, 2, 1) @ (P @ some[level])))[..., 0]
        along[short, -1] = np.inf
        half = int(np.min(ends[1::2] - first))                                              # so many cells of every part, or one more, make its first half
        by = np.argpartition(along, [half - 1, half], axis=1)
        by = at[np.arange(parts)[:, None], by][~(short[:, None] & (by == m - 1))]
        X[here], order[here] = x[by], order[here][by]

    for level in range(top):
        cut(level, 0, 1 << level)
    for part in range(1 << top):                                                            # each of them by itself: it stays in the cache
        for level in range(top, levels):
            cut(level, part << (level - top), 1 << (level - top))
    group, k = np.empty(n, dtype=np.int64), 1 << levels
    group[order] = np.repeat(np.arange(k), np.diff((np.arange(k + 1) * n) // k))
    return group


def _dot(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A' B, summed in double precision."""
    return sum((A[b].T @ B[b]).astype(np.float64) for b in blocks_of(len(A), 1 << 15))


def _inverse(products: np.ndarray, before: np.ndarray | None = None) -> np.ndarray:
    """
    Of the products of columns, some of which may be made of others. before: these products before something was taken out of the columns. What is left of one may be small, and
    counts as much, but not what is only rounding, of numbers in single precision.
    """
    size, whole = (np.sqrt(np.maximum(np.diag(p), 0.0)) for p in (products, products if before is None else before))
    size = np.where(size > 1e-3 * np.maximum(whole, 1e-150), 1.0 / np.maximum(size, 1e-300), 0.0)
    s, U = np.linalg.eigh(products * np.outer(size, size))
    on = s > 1e-6                                                                           # directions in which columns hardly differ are made of rounding
    return ((U[:, on] / s[on]) @ U[:, on].T) * np.outer(size, size)


class _Known:
    """
    What is known of the cells from what one half of the genes tells: columns, all of one size. They are the same for every pair but for what goes with the genes that are left out. A
    gene adds its share to a state of its cell and of the cells around it, so that is made of few columns: known are Z - W C. products: of the columns with each other.
    """

    def __init__(self, Z: np.ndarray, products: np.ndarray, W: np.ndarray, C: np.ndarray):
        self.Z, self.whole, self.W, self.C = Z, products, W, C
        cross = C.T @ _dot(W, Z)
        self.products = products - cross - cross.T + C.T @ _dot(W, W) @ C

    def times(self, slopes: np.ndarray, b: slice = slice(None)) -> np.ndarray:
        """These columns, added up with these slopes, for these cells."""
        return self.Z[b] @ slopes.astype(np.float32) - self.W[b] @ (self.C @ slopes).astype(np.float32)

    def dot(self, F: np.ndarray) -> np.ndarray:
        return _dot(self.Z, F) - self.C.T @ _dot(self.W, F)

    def turned(self, M: np.ndarray) -> _Known:
        """Columns that are made of these, of size one again."""
        size = np.sqrt(np.maximum(np.diag(M.T @ self.whole @ M), 0.0) / len(self.Z))
        M = M * np.where(size > 1e-6 * np.linalg.norm(M, axis=0), 1.0 / np.maximum(size, 1e-300), 0.0)      # if parts of a size cancel, what is left is rounding
        return _Known(self.Z @ M.astype(np.float32), M.T @ self.whole @ M, self.W, self.C @ M)

    def squares(self) -> np.ndarray:
        """Of every cell, summed over the columns."""
        less = np.einsum("ij,ij->i", self.W @ (self.C @ self.C.T).astype(np.float32) - 2.0 * (self.Z @ self.C.T.astype(np.float32)), self.W)
        return np.maximum(np.einsum("ij,ij->i", self.Z, self.Z) + less, 0.0)


class _Alike:
    """
    What cells that are alike have in common, in one way of cutting them into groups. group: cells alike in everything that is known of them; tree: larger groups, of which these are
    parts. x: directions by which cells were cut; within every part, larger groups again, columns may follow them along straight lines of their own. known: columns that say what a cell
    and its surroundings are, the same for every way of cutting; what the groups and lines leave of them is never written down. whole: all states stand.
    """

    def __init__(self, group: np.ndarray, known: _Known, tree: np.ndarray, part: np.ndarray, x: np.ndarray, whole: bool = True):
        self.whole = whole
        self.of, self.known, self.tree, self.size = sp.csr_matrix((np.ones(len(group), dtype=np.float32), (group, np.arange(len(group))))), known, tree, np.bincount(group)[:, None]
        self.group, self.order = group, np.argsort(part, kind="stable")
        self.parts = [slice(a, b) for a, b in pairwise(np.append(0, np.cumsum(np.bincount(part))))]
        self.x = (x - ((self.of @ x) / self.size).astype(np.float32)[group])[self.order]    # part after part
        self.steep, self.lines = np.stack([_inverse(_dot(self.x[p], self.x[p])) for p in self.parts]), self._lines(known.Z) - self._lines(known.W) @ known.C
        self.steep_Z = self.steep @ self.lines
        self.sums = sum(self.of[:, b] @ known.Z[b].astype(np.float64) for b in blocks_of(len(group))) - (self.of @ known.W).astype(np.float64) @ known.C
        self.inverse = _inverse(known.products - self.sums.T @ (self.sums / self.size) - np.einsum("pxk,pxl->kl", self.lines, self.steep_Z, optimize=True), known.whole)

    def _lines(self, F: np.ndarray) -> np.ndarray:
        """Products of columns with the directions, in every part."""
        return np.stack([self.x[p].T @ F[self.order[p]] for p in self.parts]).astype(np.float64)

    def _along(self, products: np.ndarray, sums: np.ndarray, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How columns go along with those known, and what their groups and their lines have in common beyond that; from their products with all of these."""
        slopes = self.steep @ lines
        along = self.inverse @ (products - self.sums.T @ (sums / self.size) - np.einsum("pxk,pxm->km", self.lines, slopes, optimize=True))
        return along, (sums - self.sums @ along) / self.size, slopes - self.steep_Z @ along

    def out(self, F: np.ndarray) -> np.ndarray:
        """F without what cells that are alike have in common."""
        F = np.ascontiguousarray(F, dtype=np.float32)
        along, shared, slopes = self._along(self.known.dot(F), self.of @ F, self._lines(F))
        E, shared = np.empty_like(F), shared.astype(np.float32)
        for b in blocks_of(len(F), 1 << 14):                                                # where cells are many, room is dear
            E[b] = F[b] - self.known.times(along, b) - shared[self.group[b]]
        for p, s in zip(self.parts, slopes.astype(np.float32)):
            E[self.order[p]] -= self.x[p] @ s
        E[:, np.einsum("ij,ij->j", E, E) <= 1e-8 * np.einsum("ij,ij->j", F, F)] = 0.0       # what is left of a column that is all in common is only rounding
        return E

    def explained(self, X: sp.csc_matrix) -> np.ndarray:
        """Of columns the sum of squares of what cells that are alike have in common. For cells of which no gene was left out."""
        rows = X.tocsr()
        products, sums, lines = (X.T @ self.known.Z).T, (self.of @ X).toarray(), np.stack([(rows[self.order[p]].T @ self.x[p]).T for p in self.parts])
        along, shared, slopes = self._along(products, sums, lines)
        return np.einsum("ij,ij->j", products, along) + np.einsum("ij,ij->j", sums, shared) + np.einsum("pxj,pxj->j", lines, slopes)

    def left(self) -> np.ndarray:
        """Share of the variance of a cell's own accident that the comparison leaves."""
        left, means = 1.0 - 1.0 / self.size[self.group, 0], self.sums / self.size
        for p, steep, steep_Z in zip(self.parts, self.steep, self.steep_Z):
            at, x = self.order[p], self.x[p]
            z = self.known.Z[at] - (self.known.W[at] @ self.known.C.astype(np.float32)) - means[self.group[at]] - x @ steep_Z
            left[at] -= np.einsum("ij,ij->i", z @ self.inverse, z) + np.einsum("ij,ij->i", x @ steep, x)
        return np.maximum(left, 1e-3)


def _shades(many: int, random: np.random.Generator) -> np.ndarray:
    """
    So many states seen from fewer sides, states x sides: the first ones, in which cells differ most, and random sides of all others. Distances between cells stay much as they are.
    """
    half = SHADES // 2
    if many <= SHADES:
        return np.eye(many)
    out = np.zeros((many, SHADES))
    out[:half, :half], out[half:, half:] = np.eye(half), random.standard_normal((many - half, half)) / np.sqrt(half)
    return out


def _noise(cells: int, genes: int) -> float:
    """The largest singular value of noise of size one: one time in twenty it is as large (Johnstone 2001)."""
    a, b = np.sqrt(cells), np.sqrt(max(genes, 1))
    return float(np.sqrt((a + b) ** 2 + (a + b) * (1.0 / a + 1.0 / b) ** (1.0 / 3.0)))


class _Cells:
    """What is known of the cells: depth, domain, section, state, surroundings and place."""

    def __init__(self, dec: SpatialComplex, X: sp.csc_matrix, domains: np.ndarray):
        contacts = dec.G0.tocsr().astype(bool).astype(np.float64)
        contacts.setdiag(0.0)
        contacts.eliminate_zeros()
        n, number = len(domains), np.asarray(contacts.sum(axis=1)).ravel()
        self.of_contacts = (sp.diags(1.0 / np.maximum(number, 1.0)) @ contacts).tocsr()     # means over the cells in contact
        self.of_place = (sp.diags(1.0 / (number + 1.0)) @ (contacts + sp.eye(n, format="csr"))).tocsr()      # and with the cell itself: one step of a walk
        self.genes, self.levels = X, max(1, int(round(np.log2(KINDS * np.sqrt(n)))))
        self.deep = max(self.levels, int(round(np.log2(n / LEAF))))
        self.fixed = np.column_stack([np.ones(n), *(codes == k for codes in (domains, dec.sample_codes) for k in range(1, int(codes.max()) + 1))])
        x = dec.place.copy()
        x[:, 0] += dec.sample_codes * 2.0 * np.ptp(x[:, 0])                                 # sections lie side by side: the more there are, the less place says against states
        self.coords = _per(x - x.mean(axis=0), np.sqrt(np.var(x, axis=0).sum())).astype(np.float32)
        crowded = np.column_stack([np.empty((n, len(NEAREST))), dec.weight ** (1.0 / dec.ndim)])      # and how much room it has itself
        for c in dec.sample_indices:
            crowded[c, :-1] = cKDTree(dec.place[c]).query(dec.place[c], [min(k + 1, len(c)) for k in NEAREST], workers=cores())[0]
        crowded = np.log(np.maximum(crowded, 1e-3 * (np.median(dec.own_h0) or 1.0)))
        self.fixed = np.hstack([self.fixed, crowded, crowded**2])                           # what depends on how crowded it is need not do so in proportion
        self.halves = []                                                                    # what one half of the genes tells of the states of the cells, and what the other
        self._find_states()
        self.halves = [self._told(half, *told) for half, told in enumerate(self.halves)]
        self.whole, self.other = self.alike([], 2)
        self.left = self.whole.left()

    def _find_states(self):
        """
        Cells and genes are brought to equal noise. The largest singular value of noise is known then, sqrt(cells) + sqrt(genes), and what stands above it is a state.
        Depth is one more state, to which every gene adds what it is.
        """
        X, back = self.genes, self.genes.T
        n, m, squares = X.shape[0], np.asarray(X.mean(axis=0)).ravel(), sp.csr_matrix((X.data**2, X.indices, X.indptr), shape=back.shape)
        times = lambda M, V: np.hstack(share_out(lambda b: M @ V[:, b], blocks_of(V.shape[1], 8)))

        def of_genes(w: np.ndarray) -> np.ndarray:
            """One over the squared differences of a gene from its mean, added up over the cells with these weights; nothing for a gene that is the same everywhere."""
            v = squares @ w - 2.0 * m * (back @ w) + m**2 * w.sum()
            return np.where(v > 1e-12 * m**2 * w.sum(), 1.0 / np.maximum(v, 1e-300), 0.0)

        gene = of_genes(np.ones(n))                                                         # genes come in units of their own
        self.units = np.sqrt(gene)
        cell = squares.T @ gene - 2.0 * (X @ (m * gene)) + np.sum(m**2 * gene)
        cell = 1.0 / np.maximum(cell, max(1e-3 * cell.mean(), 1e-300))                      # one that is like the mean in everything has no direction
        cell, gene = np.sqrt(cell), np.sqrt(n * of_genes(cell))
        noise, many = _noise(n, int(np.sum(gene > 0.0))), min(32, *X.shape)
        while True:                                                                         # as many as there are
            U, s, Vt = _block_krylov_svd(
                lambda V: cell[:, None] * (times(X, gene[:, None] * V) - (m * gene) @ V),
                lambda W: gene[:, None] * (times(back, cell[:, None] * W) - np.outer(m, cell @ W)),
                *X.shape, many, n_steps=int(np.clip(min(X.shape) // (many + 10), 1, 8)),
            )
            now = int(np.sum(s > noise))
            if now < len(s) or many == min(X.shape):
                break
            many = min(2 * many, *X.shape)
        turn = np.where(np.sum(Vt[:now] ** 3, axis=1) < 0.0, -1.0, 1.0)                     # a state has no sign of its own: it gets one, or fewer cells would make other groups
        self.mean, V = m, Vt[:now].T * turn
        self.strong = V * s[:now]                                                           # genes x states: what each gives to the singular value of a state
        seen = np.diff(X.indptr)
        order = np.lexsort((m * self.units, seen))
        total = np.cumsum(seen[order])
        self.others = order[np.unique(np.searchsorted(total, (np.arange(OTHERS) + 0.5) * total[-1] / OTHERS))]      # most of what is read is of such genes
        judges = self.others[np.unique(np.linspace(0, len(self.others) - 1, min(len(self.others), -(-len(m) // JUDGES))).astype(np.int64))]
        self.half, more, tells = np.zeros(len(m), dtype=np.int64), np.zeros((now + 1, now + 1)), np.column_stack([V, _per(self.units, np.linalg.norm(self.units))])
        self.half[judges] = 2
        for g in np.argsort(-np.sum(tells**2, axis=1), kind="stable"):                      # every other gene goes to the half that knows less so far of what it tells
            if self.half[g] < 2:
                self.half[g] = tells[g] @ more @ tells[g] > 0.0
                more += np.outer(tells[g], tells[g]) * (1 - 2 * self.half[g])
        # as all genes say what the states are, the accidents of one half come into the other through the noise of its genes: so much of all is taken off
        noisy = np.where(gene > 0.0, np.maximum(1.0 - np.sum(self.strong**2, axis=1) / n, 0.0), 0.0)
        for half in range(2):
            all_shares, units = gene[:, None] * V, self.units * (self.half == half)
            share = all_shares * (self.half == half)[:, None]
            own = share - all_shares * (noisy[self.half == half].sum() / s[:now] ** 2)
            self.halves.append((np.column_stack([X @ own - m @ own, X @ units]), share, units))

    def out(self, F: np.ndarray, half: np.ndarray) -> np.ndarray:
        """Genes without what cells that are alike have in common, as the half of the genes tells it of which none of them is a part."""
        return np.where(half[None, :] == 0, self.other.out(F), self.whole.out(F))

    def around(self, F: np.ndarray, reaches: tuple) -> list[np.ndarray]:
        """
        Means of the values around every cell, its own left out, over longer and longer reaches. A walk of s steps to and fro along a line ends at most a few times sqrt(s) from where it
        began; so many Chebyshev polynomials of one step, each weighted by the chance to end there, make s steps.
        """
        steps, before, now = np.array(reaches) - 1, None, self.of_contacts @ F
        far = [np.arange(s % 2, min(s, int(6.0 * np.sqrt(s)) + 2) + 1, 2) for s in steps]
        chance = [dict(zip(j.tolist(), binom.pmf((s - j) // 2, s, 0.5) * np.where(j > 0, 2.0, 1.0))) for s, j in zip(steps, far)]
        out = [np.zeros_like(now) for _ in reaches]
        for j in range(max(int(f[-1]) for f in far) + 1):
            if j:
                before, now = now, (2.0 * (self.of_place @ now) - before if j > 1 else self.of_place @ now)
            for a, of in zip(out, chance):
                if j in of:
                    a += of[j] * now
        return out

    def _told(self, half: int, states: np.ndarray, share: np.ndarray, units: np.ndarray) -> tuple:
        """What this half of the genes tells: states of the cells and of those around them, all in columns of one size; and the sides from which its trees see the cells."""
        n, first, many, size = len(states), self.fixed.shape[1], states.shape[1], []
        Z = np.empty((n, first + (1 + len(AROUND)) * many), dtype=np.float32)
        for columns in (self.fixed, states, *self.around(states, AROUND)):
            at, whole, columns = sum(map(len, size)), np.sqrt(np.mean(columns**2, axis=0)), columns - columns.mean(axis=0)
            size.append(np.sqrt(np.mean(columns**2, axis=0)))
            size[-1][size[-1] <= 1e-9 * whole] = 0.0                                        # the same everywhere, but for rounding
            Z[:, at : at + len(whole)] = _per(columns, size[-1])
        known, views = _Known(Z, _dot(Z, Z), np.zeros((n, 0), np.float32), np.zeros((0, Z.shape[1]))), {}
        weight = _per(1.0, np.sqrt(np.sum(np.stack(size[1:])[:, :-1] ** 2, axis=1)))        # without depth; all states together are of size one, in every surrounding
        weight[1:] /= np.sqrt(len(AROUND))
        for t in range(half, TREES, 2):
            own, around = (_shades(m, np.random.default_rng([8, 47, t, q])) for q, m in enumerate((many - 1, (many - 1) * len(AROUND))))
            sides = np.zeros((1 + len(AROUND), many, own.shape[1] + around.shape[1]))
            sides[0, :-1, : own.shape[1]], sides[1:, :-1, own.shape[1] :] = own, around.reshape(many - 1, len(AROUND), around.shape[1]).transpose(1, 0, 2)
            views[t] = np.vstack([np.zeros((first, sides.shape[2])), *(sides * weight[:, None, None])])
        return known, share, units, np.concatenate(size), views

    def _standing(self, without: list[int]) -> np.ndarray:
        """
        A state that these genes make by themselves is none without them: what the others say of it is chance, and goes with the very accidents of these genes. Which combinations of
        states stand above noise without them? As a projection.
        """
        strong, genes = np.sqrt(np.sum(self.strong**2, axis=0)), np.setdiff1d(np.flatnonzero(self.units), without)
        s2, Q = np.linalg.eigh(np.diag(strong**2) - self.strong[without].T @ self.strong[without])
        Q = Q[:, s2 > _noise(len(self.fixed), len(genes)) ** 2]
        return (Q @ Q.T) * strong / strong[:, None] if Q.shape[1] < len(strong) else np.eye(len(strong))

    def alike(self, without: list[int], trees: int = TREES):
        """Cells that are alike in what is known of them without these genes, for one tree after another: a state that held the response of a cell would hold it equal."""
        standing = self._standing(without)
        stand = np.array_equal(standing, np.eye(len(standing)))
        for half, (known, share, units, size, views) in enumerate(self.halves):
            mine, turn = [g for g in without if self.half[g] == half], np.diag(size)
            if mine:
                own, share = self.genes[:, mine].toarray(), np.pad(share[mine], ((0, 1), (0, 1)))
                own, share[-1, -1] = np.column_stack([own - self.mean[mine], own @ units[mine]]), 1.0
                if len(share) > share.shape[1]:
                    own, share = own @ share, np.eye(share.shape[1])
                W, C, (m, many) = np.hstack([own, *self.around(own, AROUND)]), np.zeros((len(share) * (1 + len(AROUND)), len(size))), share.shape
                for b in range(1 + len(AROUND)):
                    C[b * m : (b + 1) * m, self.fixed.shape[1] + b * many :][:, :many] = share
                known = _Known(known.Z, known.products, (W - W.mean(axis=0)).astype(np.float32), _per(C, size))
            for b in range(self.fixed.shape[1], len(size), len(standing) + 1):
                turn[b:, b:][: len(standing), : len(standing)] = size[b : b + len(standing), None] * standing
            told, known = known, known if np.array_equal(turn, np.diag(size)) else known.turned(turn)
            for t, sides in list(views.items())[: trees // 2]:
                view = np.hstack([self.coords, told.times(turn @ sides)])
                group = halves(view, self.deep, t)
                yield _Alike(group, known, group >> (self.deep - self.levels), group >> int(np.log2(LEAF)), view, stand)


# ---------------------------------------------------------------- how far a sum strays by chance


def _mirrored(shape: tuple) -> np.ndarray:
    """Waves on a grid, of which the last axis is halved: where the mirror image of each stands along all other axes. Where the last one does not vary, that is the same wave."""
    half = (*shape[:-1], shape[-1] // 2 + 1)
    *at, last = np.indices(half).reshape(len(shape), -1)
    return np.ravel_multi_index((*(-k % m for k, m in zip(at, shape)), last), half)


def _tiles(shape: tuple, ways: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Waves on a grid, of which the last axis is halved: tiles of waves of about one length and, if ways, direction; how many of a wave fit into the longest side; and which of them stand
    for one wave, not for two that are the same.
    """
    d, side = len(shape), max(shape)
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(m) * side for m in shape[:-1]], np.fft.rfftfreq(shape[-1]) * side, indexing="ij"), axis=-1).reshape(-1, d)
    long, once = np.linalg.norm(k, axis=1), (k[:, -1] == 0) | (2 * k[:, -1] == side)
    if not ways:                                                                            # and the longest ones all together, for they are few
        return np.unique(np.rint(SHELLS * np.log2(np.maximum(long, 1.5))), return_inverse=True)[1].ravel(), long, once
    to = np.array([w for w in product(range(d - 4, 5 - d), repeat=d) if w > (0,) * d and gcd(*w) == 1], dtype=np.float64)
    way = np.abs(k @ (to / np.linalg.norm(to, axis=1, keepdims=True)).T).argmax(axis=1)
    way = np.where(once, np.minimum(way, way[_mirrored(shape)]), way)                       # the shortest waves along an axis have no direction along it
    return np.unique(np.where(long < 0.5, -1, len(to) * np.rint(SHELLS * np.log2(np.maximum(long, 1.0))) + way), return_inverse=True)[1].ravel(), long, once


class _Waves:
    """
    How much more a sum over cells varies because neighbours share accidents. An accident is a field over the tissue: independent waves, as strong as its spectrum says.
    The comparison of alike cells has taken much of the long waves out and mixed the rest, so the spectrum that a field had before is solved for: energies of the
    field in tiles, waves of about one length and direction, = (what the comparison makes of waves of every tile, measured on random ones) x spectrum. If c is the spectrum of
    the response, the variance of its sum with an exposure is the sum over the waves of c times the power of the exposure.
    Cells lie on a grid wide enough that opposite borders do not touch; where the tissue is longer it is wound up.
    """

    def __init__(self, place: np.ndarray, spacing: float, codes: np.ndarray, among: _Alike, left: np.ndarray):
        n, d = place.shape
        side = next_fast_len(int(np.ceil(2.0 * n ** (1.0 / d))), real=True)
        place = np.rint(place / spacing).astype(np.int64) + np.rint(side * np.outer(codes, (np.sqrt(5.0) - 1.0) / 2.0 + np.arange(d) / d)).astype(np.int64)
        self.shape, self.over = (side,) * d, tuple(range(d))
        self.at = sp.csr_matrix((np.ones(n, dtype=np.float32), (np.ravel_multi_index(tuple((place % side).T), self.shape), np.arange(n))), shape=(side**d, n))
        self.tile, long, once = _tiles(self.shape)
        self.tiles = int(self.tile.max()) + 1
        self.octave = np.empty(self.tiles, dtype=np.int64)
        self.octave[self.tile] = np.where(long < 0.5, -1, np.rint(SHELLS * np.log2(np.maximum(long, 1.0))) // SHELLS)
        self.twice = np.where(once, 1.0, 2.0)[:, None] / side**d                            # of two waves that are the same one is kept
        self.order = np.argsort(self.tile, kind="stable")                                   # tile after tile
        self.once, self.mirrored = once, _mirrored(self.shape)                              # where the last axis is not halved, a wave stands twice
        self.first, self.mixed = self._made_by(among, left, PROBES)
        self._settle(left)

    def _made_by(self, among: _Alike, left: np.ndarray, many: int) -> list[np.ndarray]:
        """
        What this comparison makes of waves of every tile, all as strong, with random phases, and, in the last column, of accidents that every cell has for itself: energies in every
        tile. As the first few random waves tell it, and as many do.
        """
        n, d, member = self.at.shape[1], len(self.shape), np.split(self.order, np.cumsum(np.bincount(self.tile))[:-1])

        def made_of(b: int) -> tuple[np.ndarray, np.ndarray]:
            random, energy = np.random.default_rng([8, 23, b]), []
            while 4 * len(energy) < (many if b == self.tiles or len(member[b]) < 16 * PROBES else 4):
                if b == self.tiles:
                    f = among.out(2.0 * random.integers(0, 2, (n, 4)) - 1.0)
                    energy.append(self.energy(f).sum(axis=1) * float(np.sum(left)) / max(float(np.sum(f**2)), 1e-300))
                    continue
                f, twice = np.zeros((len(self.tile), 4), dtype=np.complex64), member[b][self.once[member[b]]]
                f[member[b]] = np.exp(2j * np.pi * random.random((len(member[b]), 4)))
                turn = f[twice] + np.conj(f[self.mirrored[twice]])
                f[twice] = turn / np.abs(turn)
                f *= self.shape[0] ** (d / 2)
                f = self.at.T @ irfftn(f.reshape(*self.shape[:-1], -1, 4), s=self.shape, axes=self.over).reshape(-1, 4)
                energy.append(self.energy(among.out(f)).mean(axis=1))
            return energy[0], np.mean(energy, axis=0)

        return [np.stack(part, axis=1) for part in zip(*share_out(made_of, range(self.tiles + 1)))]

    def _settle(self, left: np.ndarray):
        self.own = float(np.sum(left))
        some = self.mixed.sum(axis=0) / np.append(np.bincount(self.tile), len(self.tile))
        self.mixed[:, some < 1e-9 * self.own / len(self.tile)] = 0.0                        # waves of which nothing is left: how strong they were cannot be known, nor matters it
        self.use = self.mixed[:, -1] > 1e-6 * self.own

    def again(self, among: _Alike, left: np.ndarray) -> _Waves:
        """
        The same waves after another comparison, which takes more of some of them, or less: a few random waves tell it, and by how much these few miss, they told after the first one. How
        strong waves are in genes in general is told as before any comparison.
        """
        other = copy(self)
        other.mixed = self._made_by(among, left, 4)[0] * np.where(self.first > 0.0, _per(self.mixed, self.first), 1.0)
        other._settle(left)
        other._expect()
        return other

    def _waves(self, F: np.ndarray) -> np.ndarray:
        return rfftn((self.at @ F).astype(np.float32).reshape(*self.shape, -1), axes=self.over).reshape(len(self.tile), -1)

    def energy(self, F: np.ndarray) -> np.ndarray:
        """Of the columns of F in the waves of every tile."""
        energy = []
        for b in blocks_of(F.shape[1], 8):
            f = self._waves(F[:, b])
            energy += [np.bincount(self.tile, p, self.tiles) for p in (self.twice * (f.real**2 + f.imag**2)).T]
        return np.stack(energy, axis=1)

    def in_step(self, F: np.ndarray) -> np.ndarray:
        """How much the waves of every tile go together in any two of the columns of F, as correlations."""
        weight, ends = np.sqrt(self.twice[self.order]).astype(np.float32), np.append(0, np.cumsum(np.bincount(self.tile)))
        f = np.hstack([self._waves(F[:, b])[self.order] * weight for b in blocks_of(F.shape[1], 8)])
        out = np.stack([sum((part[b].conj().T @ part[b]).real.astype(np.float64) for b in blocks_of(len(part), 1 << 14)) for part in (f[a:b] for a, b in pairwise(ends))])
        size = np.sqrt(np.einsum("taa->ta", out))
        return _per(out, size[:, :, None] * size[:, None])

    def seen(self, F: np.ndarray) -> np.ndarray:
        """Energies of columns that are left after the comparison, in units of accidents of the same size that every cell has for itself."""
        return _per(self.energy(F), np.sum(F**2, axis=0)) * self.own

    def learn(self, F: np.ndarray):
        """The spectrum that genes in general have, and how much genes differ in it beyond what the few waves of a tile make of one."""
        M, a = self.mixed[self.use], self.seen(F)[self.use]
        self.typical = self._parted(M, np.mean(a, axis=1), 1.0 / np.sqrt(M[:, -1]))
        self._expect()
        spread = np.mean((a - self.expected[:, None]) ** 2, axis=1)
        sure = np.maximum(spread, self.noise)
        self.differ = self._parted(M**2, np.maximum(spread - self.noise, 0.0), np.where(sure > 0.0, 1.0 / np.maximum(sure, 1e-300), 0.0))

    def _expect(self):
        """What genes in general have in every tile, and how far one strays from that by chance."""
        M = self.mixed[self.use]
        self.expected = np.maximum(M @ self.typical, 1e-9 * M[:, -1])
        self.noise = 2.0 * self.expected**2 / np.maximum(M[:, -1], 2.0)                     # so many accidents are left in a tile; one wave holds two, a sine and a cosine
        self.doubt = np.append(np.zeros(self.tiles), 2.0 * self.typical[-1] ** 2 / max(np.sum(M[:, -1]), 1.0))      # how far a gene seen for itself would miss its strength in a tile
        self.doubt[np.flatnonzero(self.use)] = _per(self.noise, np.diag(self.mixed)[self.use] ** 2)

    def _parted(self, M: np.ndarray, energy: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """
        A spectrum with these energies: accidents that every cell has for itself explain as much as they can, waves the rest. Waves of all lengths together would look like such
        accidents, but cells that share a point of the grid would share them.
        """
        by_octave = [np.bincount(self.octave[self.use] + 1, x) for x in (energy, M[:, -1])]
        alone = float(np.min(np.divide(*by_octave, out=np.ones(len(by_octave[0])), where=by_octave[1] > 0.0), initial=1.0))
        return np.append(nnls(M[:, :-1] * weight[:, None], (energy - alone * M[:, -1]) * weight)[0] if len(M) else np.zeros(self.tiles), alone)

    def spectra(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Of the columns of F before the comparison, against accidents of the same size that every cell has for itself; and what is not known of them, as covariances. What the energies of
        a column say, and what is known of genes in general, each counts for as much as it is certain; the less the latter, the farther a column is from genes in general in an octave.
        """
        M, found = self.mixed[self.use], []
        alike = (self.octave[self.use, None] == self.octave).astype(np.float64)
        for e in self.seen(F)[self.use].T - self.expected:
            z2 = e * e / (M**2 @ self.differ + self.noise)
            far = np.maximum(np.append(_per(z2 @ alike, alike.sum(axis=0)), np.sum(z2) / max(len(z2), 1)), 1.0)
            D = far * self.differ + (far - 1.0) * self.doubt
            K = np.linalg.solve((M * D) @ M.T + np.diag(self.noise), M * D).T
            c, missed = np.maximum(self.typical + K @ e, 0.0), np.eye(len(D)) - K @ M
            noise = self.noise * np.maximum(_per(M @ c, self.expected), 1.0) ** 2           # the stronger the waves of this column are, the more so few of them stray
            found.append((c, (missed * D) @ missed.T + (K * noise) @ K.T))
        return tuple(np.stack(part) for part in zip(*found))


class _Apart:
    """
    How alike a field is in cells that are so far apart, as the mean over all pairs of cells of a section tells it: whatever the shape of the tissue, and wherever its cells sit. They lie
    on a grid, a layer of it for every section, that is twice as wide as the tissue, so none are near each other that are not. It has as many points in the tissue as there are cells.
    """

    def __init__(self, place: np.ndarray, codes: np.ndarray):
        n, d = place.shape
        self.place, self.codes = place, codes
        x = place - np.stack([place[codes == s].min(axis=0) for s in range(int(codes.max()) + 1)])[codes]
        layers, wide = int(codes.max()) + 1, x.max(axis=0)
        spacing = float(np.max((np.cumprod(np.sort(wide)[::-1]) * layers / n) ** (1.0 / np.arange(1, d + 1)))) or 1.0      # a direction in which it is flat needs no points
        self.shape = (layers, *(next_fast_len(2 * int(np.rint(w / spacing)) + 1, real=True) for w in wide))
        self.over, self.points = tuple(range(1, d + 1)), int(np.prod(self.shape[1:]))
        self.at = sp.csr_matrix((np.ones(n, dtype=np.float32), (np.ravel_multi_index((codes, *np.rint(x / spacing).astype(np.int64).T), self.shape), np.arange(n))), shape=(layers * self.points, n))
        ring, _, once = _tiles(self.shape[1:], ways=False)
        self.order = np.argsort(ring, kind="stable")                                        # ring after ring
        self.first, self.twice = np.flatnonzero(np.diff(ring[self.order], prepend=-1)), (np.where(once, 1.0, 2.0)[self.order, None] / self.points).astype(np.float32)
        self.many = self._in_rings(np.ones((len(ring), 1)))                                 # which share of all waves a ring has
        steps = [np.minimum(np.arange(m), m - np.arange(m)) for m in self.shape[1:]]
        near = reduce(np.multiply.outer, [np.maximum(1.0 - s * spacing / (w + spacing), 0.0) for s, w in zip(steps, wide)])      # the farther apart, the fewer pairs: they count less
        self.near, self.close = near.reshape(-1, 1).astype(np.float32), reduce(np.logical_and.outer, [s <= 2 for s in steps]).ravel()
        self.pairs, self.cut = self._pairs(self._waves(np.ones((n, 1)), np.float64), np.array([n])), {}

    def _waves(self, F: np.ndarray, kind=np.float32) -> np.ndarray:
        """Layers x waves x columns."""
        return rfftn((self.at @ F).astype(kind).reshape(*self.shape, -1), axes=self.over).reshape(self.shape[0], len(self.order), -1)

    def _pairs(self, f: np.ndarray, own: np.ndarray) -> np.ndarray:
        """Products of all pairs of cells, by how far these are apart; but for a cell with itself."""
        *shape, last = self.shape[1:]
        out = irfftn(np.sum(f.real**2 + f.imag**2, axis=0).reshape(*shape, last // 2 + 1, -1), s=(*shape, last), axes=range(len(shape) + 1)).reshape(self.points, -1)
        out[0] -= own
        return out

    def _in_rings(self, power: np.ndarray) -> np.ndarray:
        """Of waves that are sorted: added up in every ring."""
        return np.add.reduceat(self.twice * power, self.first, axis=0, dtype=np.float64)

    def turns(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        A receptor that hears a ligand makes a response rise wherever it is, or fall wherever it is. If the terms T of a response with it add up to much in some places and to much of the
        other sign in others, the slope is a field that changes its sign: how many times as far as by chance strays a sum with it then? As told by the smaller of the two, in places of the
        size at which this stands out most, beyond two standard errors; 0 if it does not. And how uncertain is it, as a relative variance.
        """
        most, few = np.ones(T.shape[1]), np.ones(T.shape[1])
        size, chance = LEAF, np.maximum(np.sum(T**2, axis=0, dtype=np.float64), 1e-300)
        while len(T) >= 8 * size:
            if size not in self.cut:                                                        # the places are the same for every pair
                o, part, _ = compact_groups(self.place, self.codes, np.arange(len(T)), size)
                first = np.flatnonzero(np.r_[True, (np.diff(self.codes[o]) != 0) | (np.diff(part) != 0), True])
                self.cut[size] = sp.csr_matrix((np.ones(len(T), dtype=np.float32), o, first), shape=(len(first) - 1, len(T)))
            sums = self.cut[size] @ T
            many = len(sums)
            up, down = np.sum(np.maximum(sums, 0.0) ** 2, axis=0, dtype=np.float64), np.sum(np.minimum(sums, 0.0) ** 2, axis=0, dtype=np.float64)
            more = 2.0 * np.minimum(up, down) / chance - 2.0 * np.sqrt(2.0 / many)
            few, most = np.where(more > most, 2.0 / many, few), np.maximum(more, most)
            size *= 2
        return np.where(most > 1.0, most, 0.0), few                                         # nothing is told where it does not turn

    def strays(self, F, r: np.ndarray, G: np.ndarray, answer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Responses may go with r more steeply in some places than in others. How many times as far as by chance strays the sum of one with r times a field, then, that is as smooth as a
        column of G where r varies? F: responses, a few at a time, without all answers, that is without what goes with the columns of answer. And how uncertain is it, as a relative
        variance: how strong waves are is known but from those of every ring, which may be few, and fewer without the answers.
        """
        n, r2, waves = len(G), (r * r).astype(np.float64), lambda F: np.concatenate([self._waves(F[:, b])[:, self.order] for b in blocks_of(F.shape[1], 8)], axis=2)
        total = max(float(r2.sum()), 1e-300)
        large, c, G = np.sum(r2 * G**2, axis=0) / total, [], G - (np.sum(r2 * G, axis=0) / total).astype(np.float32)      # if hardly more than nothing varies, that is rounding
        pairs = self._pairs(self._waves(r2, np.float64), np.sum(r2**2, axis=0))             # of cells in which r varies
        there = np.where((self.pairs > 0.5) & (pairs > 1e-3 * self.pairs * (total / n) ** 2), self.near / np.maximum(pairs, 1e-300), 0.0)
        cells = total**2 / n / max(float(pairs[self.close].sum() / max(self.pairs[self.close].sum(), 1.0)), 1e-300)      # in so many of them it does so, as neighbours tell it
        single = float(np.sum((r2 / total) ** 2))                                           # and one over how many, as each tells it by itself
        for a in blocks_of(G.shape[1], 4):
            g = (r2 * G[:, a]).astype(np.float32)
            size = np.sum(r2 * G[:, a] ** 2, axis=0) / total
            alike = self._pairs(self._waves(g), np.sum(g**2, axis=0)) * (there * _per(1.0, np.where(size > 1e-12 * large[a], size, 0.0))).astype(np.float32)
            np.clip(alike, -1.0, 1.0, out=alike)                                            # as few as two cells may be so far apart, and nothing is more alike than itself
            some = self.close & (there[:, 0] > 0.0)
            alike[0] = alike[some].mean(axis=0) if some.any() else 0.0                      # in the same place: as nearly as the nearest ones tell
            g = rfftn(alike.reshape(*self.shape[1:], -1), axes=range(len(self.over))).reshape(len(self.order), -1).real
            c.append(np.maximum(self._in_rings(g[self.order]), 0.0))                        # how strong the waves of every ring are in a field that is as smooth
        c, h, all_waves = np.hstack(c), waves(r * _basis(answer)), self.many[:, 0] * total
        taken = np.sum(h.real**2 + h.imag**2, axis=(0, 2))
        left = np.maximum(all_waves - self._in_rings(taken[:, None])[:, 0], 0.0)            # of accidents that every cell has for itself, without the answers
        few = lambda share: np.minimum(2.0 * single + 2.0 / np.maximum(min(cells, n) * share, 0.5), 4.0)
        unsure, out = few(left / total) + few(self.many[:, 0]), []                          # by so few waves of the response, and of the ligand
        for y in F:
            f = waves(r * y)
            rest = self._in_rings(np.sum(f.real**2 + f.imag**2, axis=0))                    # rings x responses
            each = _per(rest / np.maximum(left, 1e-3 * all_waves)[:, None], np.sum(rest, axis=0) / max(left.sum(), 1e-300))      # energy of a wave, against the mean of all
            part = c[:, None] * each[:, :, None]
            told = np.maximum(1.0 - c.sum(axis=0), 0.0) + part.sum(axis=0)
            out.append(np.stack([told, _per(np.sum(part**2 * unsure[:, None, None], axis=0), told**2)]))
        return np.concatenate(out, axis=1)


def _law(S: np.ndarray, V: np.ndarray, count: np.ndarray, size: np.ndarray, clump: np.ndarray | float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """
    How often a sum of terms whose signs are coins is as large as S on either side, and how rare it can be at most, when all fall alike. count, size (first axis, the largest first): so
    many terms there are, and how large they are; clump: so many neighbours fall alike; V: the variance of such sums. If that is more than these terms make, they are taken for so much
    larger; if it is less, large ones are here by accident, and are taken to be there only so often that none adds more than others may. So a sum that is mostly one cell's is no rarer
    than that cell. The tail by the saddlepoint (Lugannani and Rice 1980), which holds if nothing large is there less than once in a hundred times: what one has beyond that is taken off
    the sum. Or by Chernoff's bound, which is exact where all fall alike.
    """
    coins, a, s, V = count / clump, size * clump, np.abs(S), np.where(np.sum(count * size, axis=0) > 0.0, V, 0.0)
    least = np.minimum(2.0 ** np.maximum(1.0 - np.sum(coins * (size > 0.0), axis=0), -1000.0), 1.0)
    a = a * np.sqrt(np.maximum(_per(V, np.sum(coins * a**2, axis=0)), 1.0))
    part = coins * a**2
    most = np.max(_per(V - np.sum(part, axis=0) + np.cumsum(part, axis=0), np.cumsum(coins, axis=0)), axis=0)      # that one of them may add to the variance, for all together to make V
    beyond = np.maximum(a - 10.0 * np.sqrt(np.maximum(most, 0.0)), 0.0)
    s, a = np.maximum(s - np.sum(coins * beyond, axis=0), 0.0), a - beyond
    often = np.where(a > 0.0, np.minimum(most / np.where(a > 0.0, a**2, 1.0), 1.0), 1.0)
    s = np.minimum(s, np.sum(coins * a, axis=0) * (1.0 - 1e-9))
    low = np.log(_per(s, V) + 1e-300) - 3.0
    high = low + 43.0
    parts = lambda x: (e := np.exp(-x * a), often * (1.0 + e * e) + 2.0 * (1.0 - often) * e)      # twice the mean of exp(x of a term), against that of the largest
    for _ in range(50):                                                                     # until the slope of the logarithm of the mean of exp(x S) is s
        middle = (low + high) / 2.0
        e, mean = parts(np.exp(middle))
        below = np.sum(coins * a * often * (1.0 - e * e) / mean, axis=0) < s
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    x = np.exp(low)
    e, mean = parts(x)
    w2 = 2.0 * np.maximum(x * s - np.sum(coins * (x * a + np.log(mean / 2.0)), axis=0), 0.0)
    w, u = np.sqrt(w2), x * np.sqrt(np.sum(coins * a**2 * 2.0 * often * e * ((1.0 - often) * (1.0 + e * e) + 2.0 * often * e) / mean**2, axis=0))
    tail = norm.sf(w) + np.where(w > 1e-2, norm.pdf(w) * (1.0 / np.maximum(u, 1e-300) - 1.0 / np.maximum(w, 1e-300)), 0.0)
    p = np.clip(2.0 * np.minimum(tail, np.exp(-w2 / 2.0)), least, 1.0)
    return np.where(V > 0.0, p, 1.0), np.where(V > 0.0, least, 1.0)


def _heavy(p: np.ndarray, few: np.ndarray) -> np.ndarray:
    """How often a sum is as large as one that has this chance if its variance is known; but it is told by few accidents, with this relative variance: Student's law."""
    return 2.0 * student.sf(norm.isf(p / 2.0), 2.0 / np.maximum(few, 1e-12))


def _unsure(x: np.ndarray, told: np.ndarray, few: np.ndarray, most: float) -> np.ndarray:
    """
    The square of a normal accident that is as rare as a sum whose square is x times what chance makes of it, where sums may stray farther than by chance: by a factor that is told, with
    this relative variance. Before it is told, the factor is 1 as likely as not, or else anything from 1 to most, on the scale of its logarithm.
    """
    factor = np.exp(np.linspace(0.0, np.log(most), 65))
    waves = 2.0 / np.maximum(few, 2e-6)[..., None]                                          # as many of one strength would tell it as surely
    likely = -0.5 * waves * (np.log(factor) + told[..., None] / factor) - np.log(2.0) - np.where(factor > 1.0, np.log(64.0), 0.0)
    likely -= np.logaddexp.reduce(likely, axis=-1, keepdims=True)
    return _square(np.logaddexp.reduce(likely + np.log(2.0) + norm.logsf(np.sqrt(np.minimum(x, 1e12)[..., None] / factor)), axis=-1))


def _square(log_p: np.ndarray) -> np.ndarray:
    """The square of a normal accident that is as rare as this, on either side."""
    z = np.where(log_p > -500.0, norm.isf(np.exp(np.maximum(log_p, -500.0)) / 2.0), np.sqrt(-2.0 * np.minimum(log_p, -500.0)))
    for _ in range(4):                                                                      # Newton's steps, where p itself is too small a number
        z = np.where(log_p > -500.0, z, z + (norm.logsf(z) + np.log(2.0) - log_p) / np.maximum(z, 1.0))
    return z**2


def _of_squares(q: float, size: np.ndarray) -> float:
    """How often a sum of squares of normal accidents with variances size is as large as q (saddlepoint, Kuonen 1999)."""
    q, size = q / size.max(), size[size > 1e-9 * size.max()] / size.max()
    mean = float(size.sum())
    q = max(q, 1e-6 * mean) if abs(q - mean) > 1e-3 * mean else mean * (1.0 + 1e-3)
    slope = lambda z: float(np.sum(size / (1.0 - 2.0 * z * size))) - q
    z = brentq(slope, -len(size) / q, 0.0, xtol=1e-14) if q < mean else brentq(slope, 0.0, 0.5 - 0.25 / q, xtol=1e-14)
    w = np.sign(z) * np.sqrt(2.0 * (z * q + 0.5 * float(np.sum(np.log1p(-2.0 * z * size)))))
    v = z * np.sqrt(2.0 * float(np.sum((size / (1.0 - 2.0 * z * size)) ** 2)))
    return float(norm.sf(w + np.log(v / w) / w))


def _best(p: np.ndarray, alike: np.ndarray, least: np.ndarray | float = 0.0, sides: int = 2) -> np.ndarray:
    """
    How often chance makes any reach (last axis) as rare as the rarest: at the first of them, or at one if it does not at the one before, with which it goes by this correlation
    (Glaz and Johnson 1984). Reaches whose terms are too few to be so rare at all do not count (Tarone 1990). sides: on which a sum may be large.
    """
    shape, p = p.shape[:-1], p.reshape(-1, p.shape[-1])
    best, out, alike = np.min(p, axis=1), np.ones(len(p)), np.broadcast_to(alike, (len(p), p.shape[1] - 1))
    ways, which = np.unique(np.broadcast_to(least, p.shape) <= best[:, None], axis=0, return_inverse=True)
    x, w = np.polynomial.legendre.leggauss(64)
    for k, able in enumerate(ways):
        here, at = np.flatnonzero((which.ravel() == k) & (best < 1.0)), np.flatnonzero(able)
        for b in blocks_of(len(here), 1 << 12) if len(at) else ():
            far = norm.isf(np.clip(best[here[b]] / sides, 1e-300, 0.5 if sides == 2 else 1.0))[:, None]
            low = -far if sides == 2 else np.minimum(-6.0, far - 6.0)
            z = low + (far - low) * (x + 1.0) / 2.0
            within, passed = norm.pdf(z) * (far - low) * w / 2.0, sides * norm.sf(far[:, 0])
            never = np.log1p(-passed)
            for c, d in zip(at, at[1:]):
                r = np.prod(alike[here[b], c:d], axis=1)[:, None]
                s = np.sqrt(np.maximum(1.0 - r * r, 1e-12))
                here_first = np.sum(within * (norm.sf((far - r * z) / s) + (norm.sf((far + r * z) / s) if sides == 2 else 0.0)), axis=1)
                never = never + np.log1p(-np.minimum(here_first / np.maximum(1.0 - passed, 1e-300), 1.0 - 1e-15))
            out[here[b]] = -np.expm1(never)
    return np.minimum(np.maximum(out, best), 1.0).reshape(shape)


def _any(*p: float) -> float:
    """
    A few looks at one question, together: their Cauchy combination, in which a look that finds nothing takes nothing away. The others add to the largest what they are on average up to
    its size, where they have nothing to do with it: so much is taken off.
    """
    x = float(np.sum(1.0 / np.tan(np.pi * np.clip(p, 1e-300, 0.5))))
    x -= (len(p) - 1) * float(np.log(np.hypot(1.0, x))) / np.pi
    return float(np.arctan(len(p) / x) / np.pi) if x > 1e-9 else float(min(p))


def _basis(own: np.ndarray) -> np.ndarray:
    """Columns that make the same as these, at right angles, each of size one."""
    blocks = blocks_of(len(own), 1 << 14)
    products = sum(some.T @ some for some in (own[b].astype(np.float64) for b in blocks))
    size = np.sqrt(np.diag(products))
    size = np.where(size > 0.0, 1.0 / np.maximum(size, 1e-300), 0.0)
    s, U = np.linalg.eigh(products * np.outer(size, size))
    make, out = size[:, None] * U[:, s > 1e-6] / np.sqrt(s[s > 1e-6]), np.empty((len(own), int(np.sum(s > 1e-6))), dtype=np.float32)
    for b in blocks:
        out[b] = own[b] @ make
    return out


def _apart(own: np.ndarray):
    """Takes these columns out of others."""
    own = _basis(own)

    def rest(F: np.ndarray) -> np.ndarray:
        E, slopes = np.empty_like(F), own.T @ F
        for b in blocks_of(len(F), 1 << 14):
            E[b] = F[b] - own[b] @ slopes
        E[:, np.einsum("ij,ij->j", E, E) <= 1e-6 * np.einsum("ij,ij->j", F, F)] = 0.0       # less is only rounding
        return E

    return rest


class _Steep:
    """
    A response goes with a receptor more steeply in some cells than in others, for whatever reason: in some states and surroundings, or in some places. So its sum with the receptor's
    accident times the ligand around strays by more than chance. By how much, is seen when all else that is known of the cells is in the place of the ligand, or fields that are as smooth.
    """

    def __init__(self, receptor: np.ndarray, ligand: np.ndarray, answer: np.ndarray, among: _Alike, left: np.ndarray, apart: _Apart, given: np.ndarray):
        self.receptor, self.ligand, self.answer, self.known, self.left, self.apart, self.given = receptor, ligand, answer, among.known, left, apart, given
        some = receptor * among.known.times(np.random.default_rng([8, 53]).choice([-1.0, 1.0], (among.known.Z.shape[1], PROBES)))
        self.some, self.size = among.out(some), np.sum(some**2, dtype=np.float64)

    def beside(self, own: np.ndarray):
        """own: what is held equal. Nor counts what goes with the ligand around at any reach: that is the answer itself."""
        self.own = _basis(np.hstack([own, self.answer]))
        self.rest = _apart(self.own)
        within = np.sum(self.rest(self.some) ** 2, dtype=np.float64) / max(self.size, 1e-300)      # the share of such products that is left as well
        left = np.maximum(self.left - np.sum(self.own**2, axis=1), 1e-3)
        self.size = (self.receptor**2 * self.known.squares()[:, None]) * np.float32(max(within, 1e-3)) / left[:, None].astype(np.float32)

    def _rest(self, F: np.ndarray):
        """A few responses at a time, without all of that."""
        return (self.rest(F[:, b]) for b in blocks_of(F.shape[1], 8))

    def in_kind(self, F: np.ndarray) -> np.ndarray:
        """How many times as far as by chance, for every response, for the slope goes with what is known of the cells."""
        return np.concatenate([_per(np.sum(self.known.dot(self.receptor * y) ** 2, axis=0)[:, None], _dot(y * y, self.size)) for y in self._rest(F)])

    def in_place(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How many times as far as by chance, for every response with every exposure, for the slope is a field over the tissue; and how uncertain that is."""
        times, few = self.apart.strays(self._rest(F), self.receptor, self.ligand, self.answer)
        more = F.shape[1] - self.given.shape[1]                                             # how far responses stray is one more response, of which no turning is known
        turns, of_few = (np.concatenate([v, np.full(more, none)])[:, None] for v, none in zip(self.apart.turns(self.receptor * self.given), (0.0, 1.0)))
        turns = turns * (np.arange(times.shape[1]) > 0)                                     # but not for what a cell meets at its contacts, which is no smoother than cells are
        return np.maximum(times, turns), np.where(turns > times, of_few, few)


class _Exposure:
    """
    Columns against which responses are held, and how far a sum with them strays by chance. How cells are cut into groups is a choice, and what depends on it says nothing about the
    tissue: exposures are averaged over trees. What is accident in them is so as one half of the genes tells it, and they come without what cells have in common that are alike as the
    other half tells it. before: the same as the other half alone would leave them. given: responses.
    """

    def __init__(self, waves: _Waves, given: np.ndarray):
        self.waves, self.given, self.steep, self.E, self.before, self.fit, self.simple, self.large = waves, given, None, [0.0, 0.0], [0.0, 0.0], 0.0, 0.0, np.float32(0.0)

    def judged(self, among: _Alike, left: np.ndarray, own: np.ndarray, given: np.ndarray, steep: _Steep | None = None):
        """
        How responses stray over the tissue is seen by one tree; how far they do, by all (large: the mean of the squares). left: share of the variance of a cell that is left by it; own:
        what is held equal as well; given: the responses without all that; steep, if given: the second half of the columns goes with what is expected of a cell, and is as much worse as
        this says.
        """
        self.left, self.own, self.rest, self.steep = np.maximum(left - np.sum(_basis(own) ** 2, axis=1), 1e-3), own, given, steep
        self.kinds = among.tree if steep is None else 2 * among.tree + (steep.receptor[:, 0] > 0.0)      # a response that goes with the receptor strays more where that is

    def add(self, half: int, columns: np.ndarray, before: np.ndarray | None = None):
        """One more tree. half: of the genes, that tells what is accident in these columns."""
        self.E[half] = self.E[half] + columns / np.float32(TREES // 2)
        if before is not None:
            self.before[half] = self.before[half] + before / np.float32(TREES // 2)

    def fitted(self, simply: np.ndarray, rest: np.ndarray):
        """The columns to which a response is fitted, in one more tree, and what the tree leaves of the responses."""
        self.fit, self.simple = self.fit + self.given.T @ simply, self.simple + TREES * _dot(simply, simply)
        self.large = self.large + rest**2 / np.float32(TREES)

    def closed(self) -> _Exposure:
        """All trees are there. What differs from tree to tree is averaged away, from the sums and from what chance makes of them."""
        self.of_half, self.E, self.before = self.E, (self.E[0] + self.E[1]) / np.float32(2.0), [b - E for b, E in zip(self.before, self.E)] if np.ndim(self.before[0]) else None
        self.taken = 0.0 if self.before is None else self.given.T @ np.mean(self.before, axis=0)
        if self.steep is not None:
            q = len(REACHES)
            self.steep.beside(self.own)
            self.kind, (self.place, self.few) = (np.maximum(self.steep.in_kind(self.rest), 1.0), self.steep.in_place(self.rest)) if self.rest.shape[1] else (np.ones((0, 1)), np.ones((2, 0, 2 * q)))
            self.worth = 1.0 / np.maximum(self.kind, self.place[:, q:])                     # of the second half of the columns, for every response
        return self.measured()

    def sure(self) -> _Exposure:
        """The first half of the columns alone, which needs no knowledge of a response."""
        if self.steep is not None:
            self.E, self.of_half, self.steep = self.E[:, : len(REACHES)], [E[:, : len(REACHES)] for E in self.of_half], None
            self.measured()
        return self

    def measured(self) -> _Exposure:
        parts = [self.E] if self.steep is None else [self.E[:, : len(REACHES)], self.E[:, len(REACHES) :]]
        whole, self.S, q = sum(parts), self.given.T @ self.E, len(REACHES)
        worth = [np.ones((1, q)), None if self.steep is None else self.worth * np.ones((1, q))]
        along = lambda c, d: sum(v[:, c] * w[:, d] * np.sum(e[:, c] * f[:, d], axis=0) for (v, e), (w, f) in product(zip(worth, parts), repeat=2))
        size = np.maximum(along(slice(q), slice(q)), 0.0)
        self.alike = np.clip(_per(along(slice(q - 1), slice(1, q)), np.sqrt(size[:, :-1] * size[:, 1:])), 0.0, 1.0)      # neighbouring reaches, as a correlation, for every response
        strength = lambda E: np.vstack([self.waves.energy(E), np.sum(E**2, axis=0, dtype=np.float64)])
        self.strength, self.squares = [strength(e) for e in parts], [e**2 for e in parts]
        if self.steep is not None:
            self.strength.insert(1, (strength(whole) - self.strength[0] - self.strength[1]) / 2.0)
            self.squares.insert(1, parts[0] * parts[1])
        self.of_kinds = sp.csr_matrix((np.ones(len(self.kinds), dtype=np.float32), (self.kinds, np.arange(len(self.kinds)))), shape=(int(self.kinds.max()) + 1, len(self.kinds)))
        self.sizes, self.many = [self.of_kinds @ p for p in self.squares], np.maximum(np.bincount(self.kinds), 1.0)[:, None]
        return self

    def typical(self, squares) -> np.ndarray:
        """Responses x kinds of cells: how large these squares are, a few responses at a time."""
        return (np.hstack([self.of_kinds @ some for some in squares]) / self.many).T

    def sums(self) -> tuple[np.ndarray, ...]:
        """
        For every response with every exposure the sum over the cells, and its variance; how much of that is due to what neighbours share; how uncertain it is, as a relative variance; and
        which share of it is due to an uneven slope. A sum in units of the terms seen is skewed the one way, for large ones are missing by accident when it is small; in units of what is
        expected of cells of one kind it is skewed half as much the other way. So the variance is a third of the one and two thirds of the other. If the slope on the receptor is uneven,
        a sum has to be rare in both ways: for the slope goes with what is known of the cells, or for it is a field over the tissue, which few waves tell.
        """
        S, q, of = self.S, len(REACHES), [1.0]
        if self.steep is not None:
            w = self.worth
            S, of = S[:, :q] + w * S[:, q:], [1.0, 2.0 * w, w**2]
        f2, (spectrum, doubt) = self.large / self.left[:, None].astype(np.float32), self.waves.spectra(self.rest)      # the square of a cell's own accident
        typical = self.typical([f2])
        strength = sum(np.multiply(m, s[:, None]) for m, s in zip(of, self.strength)) * np.ones((len(S), 1))      # tiles x responses x exposures
        self.spectrum, level = spectrum[:, :-1] + spectrum[:, -1:], np.einsum("rt,trq->rq", spectrum, strength)
        few = _per(np.einsum("trq,rtu,urq->rq", strength, doubt, strength, optimize=True), level**2)
        self.growth = growth = _per(level, strength[-1])
        V = [m * (_dot(f2, p) + 2.0 * typical @ s) / 3.0 for m, p, s in zip(of, self.squares, self.sizes)]
        if self.steep is None:
            return S, np.maximum(V[0], 0.0) * growth, growth, few, 0.0
        known, plain = np.maximum(V[0] + V[1] + V[2] * self.kind, 0.0) * growth, np.maximum(sum(V), 0.0)
        far = [np.sqrt(_per(place, growth)) for place in (self.place[:, :q], self.place[:, q:])]      # a field strays as far as its own waves say, whatever neighbours share of the response
        parts = [V[0] * far[0] ** 2, np.maximum(V[1], 0.0) * far[0] * far[1], V[2] * far[1] ** 2]      # that one part makes up for the other is seen from cell to cell, not of the field
        field = sum(parts)
        few_waves = _per(((parts[0] + parts[1] / 2.0) * np.sqrt(self.few[:, :q]) + (parts[2] + parts[1] / 2.0) * np.sqrt(self.few[:, q:])) ** 2, field**2)      # the same waves tell all of it
        z2 = _unsure(_per(S**2, plain * growth), _per(field, plain), few_waves, float(len(self.rest)))
        said = np.where(S != 0.0, np.minimum(_per(z2 * known, S**2), 1.0), 1.0)
        return S * np.sqrt(said), known, growth, few, np.maximum(1.0 - said * _per(plain * growth, known), 0.0)

    def coins(self, growth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The terms of every sum by their size (bins x responses x exposures), the largest first: how many there are, and how large; and how many neighbours fall alike. That is so many
        as leave as many cells that matter for the exposure as there are if neighbours share that much; but where few terms are large by themselves, neighbours do not make them fewer.
        """
        q, m, blocks = len(REACHES), self.rest.shape[1], blocks_of(len(self.rest), 1 << 14)     # where cells are many, room is dear
        # a part of a cell's own accident went into what is held equal; if that is most of it, who knows
        less = (self.left * np.maximum(self.left, 0.5))[:, None].astype(np.float32)
        (count, squares), (top, even) = np.zeros((2, 256, m, q)), np.empty((2, m, q))

        def terms_of(b: slice, r: int) -> tuple[np.ndarray, np.ndarray]:
            e2 = (self.E[b][:, [r]] if self.steep is None else self.E[b][:, [r]] + self.E[b][:, [q + r]] * self.worth[:, r].astype(np.float32)) ** 2
            return e2, self.large[b] / less[b] * e2

        for r in range(q):
            sums = [(np.sum(e2, axis=0, dtype=np.float64), np.sum(e2**2, axis=0, dtype=np.float64), t.max(axis=0)) for e2, t in (terms_of(b, r) for b in blocks)]
            one, two, high = (np.stack(part) for part in zip(*sums))
            even[:, r], top[:, r] = _per(two.sum(axis=0), one.sum(axis=0) ** 2), high.max(axis=0)
            for b in blocks:
                t = _per(terms_of(b, r)[1], top[:, r])
                at = np.clip(-4.0 * np.log2(np.maximum(t, 1e-30)), 0.0, 255.0).astype(np.int64) + 256 * np.arange(m)      # 8 to an octave of a term
                for out, weight in ((count, (t > 0.0).ravel()), (squares, t.ravel())):
                    out[:, :, r] += np.bincount(at.ravel(), weight, 256 * m).reshape(m, 256).T
        terms = _per(np.sum(squares, axis=0) ** 2, np.sum(_per(squares**2, count), axis=0))
        return count, np.sqrt(_per(squares, count) * top), 1.0 + np.maximum(growth - 1.0, 0.0) * np.minimum(even * terms, 1.0)

    def chance(self, law: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        For every response with every exposure: how often chance makes the sum as large, how rare it could be at most, the sum in units of what chance makes of it, and how well the
        exposure fits, as a correlation of what is left of both, for walks and then for what diffuses (_diffusion). law: how much more sums stray, all of them, and those from which much was taken (_Judges).
        """
        S, V, growth, few, uneven = self.sums()
        if np.sum(self.left) < 1.0:                                                         # not one accident is left of so few cells: what is there is rounding
            S, V, self.fit = 0.0 * S, 0.0 * V, 0.0 * self.fit
        shared = self.taken * np.sqrt(law[1])                                               # what differs between cells unseen makes all responses stray together
        V = V * law[0] + shared**2
        self.shared = np.minimum(np.hypot(_per(shared, np.sqrt(V)), np.sqrt(uneven)), 1.0)    # so does a slope that is uneven: what it does to one it may do to all
        p, least = _law(S, V, *self.coins(growth))
        p = _heavy(p, few)
        walks = np.vstack([np.eye(self.fit.shape[1])[: len(REACHES)], _diffusion((REACHES + FARTHER)[: self.fit.shape[1]])])
        size = np.outer(np.sum(self.large, axis=0), np.einsum("ij,jk,ik->i", walks, self.simple, walks))
        return p, least, _per(S, np.sqrt(V)), _per(self.fit @ walks.T, np.sqrt(np.maximum(size, 0.0)))

    def together(self, which: slice, p: np.ndarray, least: np.ndarray) -> float:
        """
        How often chance makes all these responses together stray as far, whatever their directions: the squares of the normal accidents that are as rare as p, each weighted by what it
        can say (one coin says nothing, whatever it shows). They go together as much as the terms of their sums do, as the waves do of which neighbours share the accidents, and what
        all of them share.
        """
        F, squares, out = self.rest[:, which].astype(np.float64), (1.0 - least) * chi2.isf(np.maximum(p, 1e-300), 1), np.ones(p.shape[1])
        of_size, in_step = lambda C: C * np.outer(*[_per(1.0, np.sqrt(np.maximum(np.diag(C), 0.0)))] * 2), self.waves.in_step(F)
        strong = in_step * np.sqrt(self.spectrum[which].T[:, :, None] * self.spectrum[which].T[:, None])      # tiles x responses x responses
        plain = of_size(F.T @ F)
        for q in np.flatnonzero(np.any(squares > 0.0, axis=0)):
            w = np.zeros((F.shape[1], 1)) if self.steep is None else self.worth[which][:, [q]]
            terms = F * (self.E[:, [q]] if self.steep is None else self.E[:, [q]] + self.E[:, [q + p.shape[1]]] * w.T)
            waves = sum(np.einsum("t,tab->ab", s[:-1, q], strong) * of for s, of in zip(self.strength, (1.0, w + w.T, w * w.T)))
            say, shared, single = np.sqrt(1.0 - least[:, q]), self.shared[which][:, q], 1.0 / np.sqrt(np.maximum(self.growth[which][:, q], 1.0))
            alone = np.sqrt(1.0 - shared**2)
            alike = np.clip(of_size(waves) + (of_size(terms.T @ terms) - plain) * np.outer(single, single), -1.0, 1.0) * np.outer(alone, alone) + np.outer(shared, shared)
            np.fill_diagonal(alike, 1.0)
            out[q] = _of_squares(float(np.sum(squares[:, q])), np.linalg.eigvalsh(alike * np.outer(say, say)))
        return float(_best(out, np.mean(np.broadcast_to(self.alike, (self.rest.shape[1], len(out) - 1))[which], axis=0) ** 2, sides=1))


class _Genes:
    """Many genes against exposures that have nothing left in common with cells that are alike: a first look, in which neighbours are taken to share nothing."""

    def __init__(self, cells: _Cells):
        X = cells.genes
        self.genes, self.half, self.mean = X, cells.half, np.asarray(X.mean(axis=0)).ravel()
        self.spread = np.maximum(np.asarray(X.power(2).mean(axis=0)).ravel() - self.mean**2, 0.0)
        common = [np.concatenate([of.explained(X[:, b]) for b in blocks_of(X.shape[1], 1024)]) for of in (cells.whole, cells.other)]      # what alike cells have in common
        common = np.where(self.half == 1, *common[::-1]) / X.shape[0] - self.mean**2
        self.left = np.clip(1.0 - common / np.maximum(self.spread, 1e-300), 1e-3, 1.0)

    def fit(self, E: np.ndarray) -> np.ndarray:
        """How well every gene goes with the exposure that it goes with best: the square of a sum, in units of what it is by chance."""
        S = self.genes.T @ E - np.outer(self.mean, E.sum(axis=0))
        return np.where(self.spread > 1e-12 * self.mean**2, np.max(_per(S**2, np.outer(self.spread * self.left, np.sum(E**2, axis=0))), axis=1), 0.0)

    def look(self, exposure: _Exposure, law: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """How often chance makes the sums as large, and how rare they could be at most: every gene against accidents that its half of the genes has nothing to do with."""
        out = np.empty((2, len(self.mean), exposure.E.shape[1]))
        for half in range(2):
            at = np.flatnonzero(self.half == half if half else self.half != 1)
            if not len(at):
                continue
            out[:, at] = self._look(at, exposure.of_half[1 - half], None if exposure.before is None else exposure.before[1 - half], exposure.left, law)
        return out[0], out[1]

    def _look(self, at: np.ndarray, E: np.ndarray, before: np.ndarray | None, left: np.ndarray, law: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        m, spread, own, e2 = self.mean[at, None], self.spread[at], self.left[at], E * E / left[:, None]
        e4, X = e2 * e2, self.genes[:, at]

        def of_powers(b: slice) -> list[np.ndarray]:
            """Sums over the cells of the powers of these genes with the terms that they go with."""
            of, at = slice(X.indptr[b.start], X.indptr[b.stop]), X.indptr[b.start : b.stop + 1] - X.indptr[b.start]
            x = [sp.csr_matrix((X.data[of] ** k, X.indices[of], at), shape=(b.stop - b.start, len(E))) for k in (1, 2, 3, 4)]
            return [x[0] @ E, x[0] @ e2, x[1] @ e2, *(p @ e4 for p in x)]

        first, *a, b0, b1, b2, b3 = (np.vstack(parts) for parts in zip(*map(of_powers, blocks_of(X.shape[1], 256))))
        S, b = first - m * E.sum(axis=0), (b0, b1, b2, b3)
        V = np.maximum(a[1] - 2.0 * m * a[0] + m**2 * e2.sum(axis=0), 0.0) * own[:, None]
        Q = np.maximum(b[3] - 4.0 * m * b[2] + 6.0 * m**2 * b[1] - 4.0 * m**3 * b[0] + m**4 * e4.sum(axis=0), 0.0) * own[:, None] ** 2
        n = V**2 / np.maximum(Q, 1e-300) * own[:, None]                                     # as if what is left of a gene were whole in so many of its cells, and nothing in the others
        V = np.maximum(np.outer(spread * own, np.sum(E**2, axis=0)) * len(E) / np.sum(left), V) * law[0]
        if before is not None:
            V = V + (X.T @ before - m * before.sum(axis=0)) ** 2 * law[1]
        V = np.where(spread[:, None] > 1e-12 * m**2, V, 0.0)
        return _law(S, V, n[None], np.sqrt(_per(V, n))[None])                                # n terms of one size


class _Judges:
    """
    Genes that are part of neither half that tells the states of the cells. They are held against each other as if they were ligands, receptors and responses. Few of them are, so they
    show how far sums stray when nothing answers: more than by chance where cells differ in what nobody sees. How much of that is left in a response shows in what the second half of the
    genes still takes out of its sum after the first has done so: what was known tells of what is not (Altonji 2005). S^2 = (V + more x taken^2) x chance: two numbers for every reach.
    """

    def __init__(self, cells: _Cells, waves: _Waves):
        X, pick, half = cells.genes, cells.others, cells.half[cells.others]
        rest = np.hstack(share_out(lambda b: cells.out(X[:, pick[b]].toarray(), half[b]), blocks_of(len(pick), 16)))
        size = np.sqrt(np.mean(rest**2, axis=0, dtype=np.float64))
        varies = size > 1e-6 * np.sqrt(np.asarray(X.power(2).mean(axis=0)).ravel()[pick])
        waves.learn(rest[:, varies] / size[varies].astype(np.float32) if varies.any() else np.sign(np.random.default_rng([8, 83]).random((len(rest), 4), np.float32) - 0.5))
        here = varies & (half == 2)
        self.pick, self.rest = pick[here], rest[:, here] / size[here].astype(np.float32)
        self.left = cells.left[:, None].astype(np.float32)
        self.values, self.mean = (X[:, self.pick] @ sp.diags(1.0 / size[here])).T.tocsr(), cells.mean[self.pick] / size[here]
        self.spectra, self.doubt = waves.spectra(self.rest) if here.any() else (None, None)
        k, i = len(self.pick), np.arange(REHEARSED)
        one, golden = i * k // REHEARSED, i * (np.sqrt(5.0) - 1.0) / 2.0 % 1.0
        other = (one + 1 + (golden * (k - 1)).astype(np.int64)) % max(k, 1)
        self.pairs = sorted(set(zip(one.tolist(), other.tolist()))) if k > 2 else []        # from rare judges to common ones, each with one that is as rare or common as any

    def rehearse(self, exposures, many: int):
        """exposures: of a ligand and a receptor; so many at once."""

        def strayed(E: _Exposure, *before: np.ndarray) -> list[np.ndarray]:
            """
            The squares of normal accidents that are as rare as the sums with the judges, whose variance is known as well as the waves tell it (chance); and how large the squares of sums
            with other columns are, against the same variance.
            """
            level, strength = self.spectra @ E.strength[0], E.strength[0]
            V = E.typical(self.rest[:, b] ** 2 / self.left for b in blocks_of(len(self.pick), 16)) @ E.sizes[0] * _per(level, strength[-1])
            few = _per(np.einsum("tq,gtu,uq->gq", strength, self.doubt, strength, optimize=True), level**2)
            whatever, *others = (_per((self.values @ F - np.outer(self.mean, F.sum(axis=0, dtype=np.float64))) ** 2, V) for F in (E.E[:, : len(REACHES)], *before))
            return [chi2.isf(np.maximum(_heavy(2.0 * norm.sf(np.sqrt(whatever)), few), 1e-300), 1), *others]

        def one(pair: tuple[int, int]) -> list[np.ndarray]:
            use = ~np.isin(np.arange(len(self.pick)), pair)
            whatever, through = exposures(*self.pick[list(pair)])
            return [squares[use] for squares in (*strayed(whatever, np.mean(whatever.before, axis=0)), *strayed(through))]

        whatever, taken, sure = (np.concatenate(part) for part in zip((np.empty((0, len(REACHES))),) * 3, *share_out(one, self.pairs, many)))
        self.laws = [_strays(whatever, taken), (_strays(sure, 0.0 * sure)[0], np.zeros(len(REACHES)))]


def _strays(squares: np.ndarray, taken: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Squares that are 1 by chance (columns: reaches) are how much larger on average, a + b x taken? a: at least 1; b: all from nothing to 1 is as likely before the judges are heard, and
    the mean of what they leave likely is taken: where they are too few to tell, a sum from which much was taken is not trusted. No square counts for more than chance makes of as many.
    """
    b, most = np.logspace(-5.0, 0.0, 64), chi2.isf(1.0 / max(len(squares), 2), 1)
    usual = chi2.cdf(most, 3) + most / max(len(squares), 2)                                 # the mean of squares by chance, if none counts for more
    a, likely = np.ones((64, squares.shape[1])), np.empty((64, squares.shape[1]))
    for k in range(64):
        for _ in range(20):
            v = a[k] + b[k] * taken
            y = np.minimum(squares / v, most) / usual
            a[k] = np.maximum(a[k] * np.sqrt(_per(np.sum(y / v, axis=0), np.sum(1.0 / v, axis=0))), 1.0)
        likely[k] = np.log(b[k]) - 0.5 * np.sum(np.log(v) + y, axis=0)
    likely = np.exp(likely - likely.max(axis=0))
    likely /= likely.sum(axis=0)
    return np.sum(likely * a, axis=0), np.sum(likely * b[:, None], axis=0)


# ---------------------------------------------------------------- pairs


_COMPLEX_SPLIT = re.compile(r"[_+:&]")


def _parsed(
    lr_pairs: list,
    names: np.ndarray,
    skip_missing: bool = True,
) -> tuple[list[tuple[tuple[int, ...], tuple[int, ...], list[int] | None, str, str, str]], int]:
    """Parse single-gene and heteromeric complex ('A_B', 'A+B', 'A:B', 'A&B') L-R pairs, skipping absent genes when skip_missing=True."""
    at: dict[str, list[int]] = {}
    for i, g in enumerate(names):
        at.setdefault(str(g), []).append(i)

    def resolve_one(v) -> int | None:
        if isinstance(v, (int, np.integer)):
            if not 0 <= v < len(names):
                raise IndexError(f"there is no gene {v}: X has {len(names)} genes")
            return int(v)
        of = at.get(str(v), [])
        if len(of) > 1:
            raise KeyError(f"{len(of)} genes are named {v!r}")
        if not of:
            if skip_missing:
                return None
            raise KeyError(f"no gene is named {v!r}")
        return of[0]

    def resolve_entity(v) -> tuple[tuple[int, ...] | None, str]:
        if isinstance(v, (int, np.integer)):
            idx = resolve_one(v)
            return (idx,), str(names[idx])
        if isinstance(v, (list, tuple)):
            parts = [resolve_one(p) for p in v]
            if not parts or any(p is None for p in parts):
                return None, "_".join(map(str, v))
            return tuple(dict.fromkeys(parts)), "_".join(str(names[p]) for p in dict.fromkeys(parts))
        s = str(v)
        # Always check literal symbol first so real gene names with underscores are never mis-split.
        if s in at:
            idx = resolve_one(s)
            return (idx,), s
        if _COMPLEX_SPLIT.search(s):
            sub_names = [tok for tok in _COMPLEX_SPLIT.split(s) if tok]
            if len(sub_names) >= 2:
                parts = [resolve_one(tok) for tok in sub_names]
                if any(p is None for p in parts):
                    return None, s
                uniq = tuple(dict.fromkeys(parts))
                return uniq, s
        idx = resolve_one(s)
        return (None, s) if idx is None else ((idx,), s)

    out, n_skipped = [], 0
    for item in lr_pairs:
        if isinstance(item, dict):
            item = (item["L"], item["R"], item.get("targets"), item.get("label"))
        l_idx, l_name = resolve_entity(item[0])
        r_idx, r_name = resolve_entity(item[1])
        if l_idx is None or r_idx is None:
            n_skipped += 1
            continue
        targets = item[2] if len(item) > 2 else None
        if targets is not None:
            raw_t = [targets] if np.isscalar(targets) else list(targets)
            if not raw_t:
                raise ValueError(f"no target is named for {l_name}->{r_name}: leave targets out to ask every gene")
            t_resolved = [resolve_one(t) for t in raw_t]
            t_present = list(dict.fromkeys(t for t in t_resolved if t is not None))
            if not t_present:
                n_skipped += 1
                continue
            targets = t_present
        label = item[3] if len(item) > 3 and item[3] is not None else f"{l_name}->{r_name}"
        out.append((l_idx, r_idx, targets, label, l_name, r_name))
    return out, n_skipped


def _peak(fit: np.ndarray, lengths: np.ndarray) -> float:
    """The length that fits best: the top of the parabola through the best one and its neighbours, over the logarithm of the length."""
    q, x = int(np.argmax(fit)), np.log(lengths)
    near = slice(max(q - 1, 0), q + 2)
    step = np.diff(x[near])
    if len(step) < 2 or step.min() < 1e-6:
        return float(lengths[q])
    rise, fall = np.diff(fit[near]) / step
    return float(np.exp((x[q - 1] + x[q]) / 2.0 + rise / max(rise - fall, 1e-300) * (x[q + 1] - x[q - 1]) / 2.0))


def _diffusion(reaches: tuple) -> np.ndarray:
    """
    What spreads from a cell and is lost on the way has been under way for t steps with chance exp(-t / s) / s. As a mixture of walks of these lengths, for s of every one of them (mixtures x
    walks): a walk stands for all that are nearer to it than to another one, on the scale of the logarithm.
    """
    s = np.asarray(reaches, dtype=np.float64)
    ends = np.r_[0.0, np.sqrt(s[:-1] * s[1:]), np.inf]
    return np.exp(-ends[:-1] / s[:, None]) - np.exp(-ends[1:] / s[:, None])


def _capture_classes(dec: SpatialComplex, v: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Cells in classes (number of every cell, number of classes) in which v has the same expectation, as far as that follows from how much of a cell was captured: from what was measured of
    its other genes (columns of rest) and of those of the cells around it, which share the place and tell its capture with less noise. As many classes as there are cells in each.
    """
    rest = rest - rest.mean(axis=0)
    rest = _per(rest, np.sqrt(np.mean(rest**2, axis=0)))
    near = dec.G0 @ rest
    F = np.column_stack([np.ones(dec.N), rest, rest**2, near, near**2, dec.G0 @ near])
    F = F / np.maximum(np.sqrt(np.mean(F**2, axis=0)), 1e-300)
    told = F @ np.linalg.lstsq(F, v, rcond=1e-9)[0]
    told = np.round(told / max(float(np.abs(told).max()), 1e-300), 9)                       # what differs by rounding only is the same
    edges = np.unique(np.sort(told)[:: max(1, int(np.sqrt(dec.N)))])
    return np.searchsorted(edges, told, side="right") - 1, len(edges)


def _by_cell_type_table(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    order: np.ndarray,
    pairs: list,
    groups: np.ndarray,
) -> pd.DataFrame:
    """
    Which cell types bear a ligand and its receptor where they touch: for every sender and receiver type the mean product of the two over their contacts (score), and the chance (one-sided) of
    a sum so large if cells that were captured equally well traded what they express of the ligand among each other, and of the receptor, wherever they are and of whatever type. So neither a slope in depth
    across the tissue nor deep cells side by side are evidence; that a sender expresses the ligand, and a receiver the receptor, more than equally deep cells of other types is.

    This is local enrichment at contacts and no more. Whether receptor-bearing cells respond to the ligand is what CCCResult.table says.
    """
    ct_cols = ["source", "target", "pair", "ligand", "receptor", "score", "p_val", "q_val"]
    uniq, code = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    G = dec.G0.tocsr().copy()
    G.setdiag(0.0)
    G.eliminate_zeros()
    N, K = dec.N, len(uniq)
    if K < 2 or not pairs or N < 3 or G.nnz == 0:
        return pd.DataFrame(columns=ct_cols)
    code = code.ravel()
    back, squares, mutual = G.T.tocsr(), G.multiply(G).tocsr(), G.multiply(G.T).tocsr()
    kind = sp.csr_matrix((np.ones(N), (np.arange(N), code)), shape=(N, K))
    of = lambda W, v: np.asarray((W @ kind.multiply(v[:, None]).tocsr()).todense())  # noqa: E731     at every cell what the cells of each type around it have of v
    weight = kind.T @ of(G, np.ones(N))                                                     # receivers x senders
    counts, found = maybe_recover_counts(X)                                                 # values on one common depth still tell the depth that they were measured at
    X = sp.csc_matrix(X)                                                                    # cells as they were given; those of dec are these in this order
    counts = (sp.csc_matrix(counts) if found else X).maximum(0.0)
    captured = lambda A: np.column_stack([np.asarray(A.sum(axis=1)).ravel(), np.asarray((A > 0).sum(axis=1)).ravel()]).astype(np.float64)  # noqa: E731     how much, and how many genes
    whole = captured(counts)[order]

    @lru_cache(maxsize=8)
    def entity(genes: tuple[int, ...]) -> tuple[np.ndarray, ...]:
        """A gene, or the geometric mean of the parts of a complex; its mean and variance among cells captured equally well, and these classes of cells."""
        own = list(genes)
        parts = np.maximum(X[:, own].toarray()[order].astype(np.float64), 0.0)
        v = parts[:, 0] if len(genes) == 1 else np.prod(parts, axis=1) ** (1.0 / len(genes))
        c, n = _capture_classes(dec, v, whole - captured(counts[:, sorted(set(own))])[order])
        size = np.bincount(c, minlength=n)
        mean = np.bincount(c, v, n) / np.maximum(size, 1)
        var = np.bincount(c, (v - mean[c]) ** 2, n) / np.maximum(size - 1.0, 1.0)
        return v, mean[c], np.where(var > 1e-12 * mean**2, var, 0.0)[c], c, size

    def traded(A: np.ndarray, var: np.ndarray, c: np.ndarray, size: np.ndarray, types: np.ndarray) -> np.ndarray:
        """Variance of the sums over the cells of each type of A (cells x columns) times a value that is traded within the classes c: types x columns."""
        in_class = sp.csr_matrix((np.ones(N), (types * len(size) + c, np.arange(N))), shape=(K * len(size), N))
        each = np.asarray(in_class @ (var[:, None] * A**2)).reshape(K, len(size), -1)
        both = np.asarray(in_class @ (np.sqrt(var)[:, None] * A)).reshape(K, len(size), -1)
        return np.sum(each - both**2 / np.maximum(size, 1)[None, :, None], axis=1)

    @lru_cache(maxsize=None)
    def borne(genes: tuple[int, ...]) -> np.ndarray:
        """The chance, for every type, that its cells have so much more of a gene than others that were captured equally well."""
        v, mean, var, c, size = entity(genes)
        by_chance = traded(np.ones((N, 1)), var, c, size, code)[:, 0]
        return np.where(by_chance > 0.0, norm.sf((kind.T @ (v - mean)) / np.sqrt(np.where(by_chance > 0.0, by_chance, 1.0))), 1.0)

    rows: list[list[tuple]] = [[] for _ in pairs]
    for at in sorted(range(len(pairs)), key=lambda i: pairs[i][0]):                         # a ligand is looked up once for all its receptors
        l_idx, r_idx, _, label, l_name, r_name = pairs[at]
        lig, l_mean, l_var, l_class, l_size = entity(l_idx)
        rec, r_mean, r_var, r_class, r_size = entity(r_idx)
        around, about = of(G, l_mean), of(back, r_mean)                                     # what is expected around a receiver, and around a sender
        found, usual = kind.T @ (rec[:, None] * of(G, lig)), kind.T @ (r_mean[:, None] * around)
        if l_idx == r_idx:                                                                  # one gene at both ends of a contact: it is traded once
            var = np.stack([traded(np.where(code[:, None] == b, around, 0.0) + np.where(code[:, None] == np.arange(K), about[:, [b]], 0.0), l_var, l_class, l_size, np.zeros(N, dtype=np.int64))[0] for b in range(K)])
            var = var + kind.T @ (l_var[:, None] * of(squares, l_var)) + np.diag(np.diag(kind.T @ (l_var[:, None] * of(mutual, l_var))))
        else:
            var = traded(around, r_var, r_class, r_size, code) + traded(about, l_var, l_class, l_size, code).T + kind.T @ (r_var[:, None] * of(squares, l_var))
        some = (weight > 0.0) & (found > 0.0) & (var > 1e-18 * usual**2) & (var > 0.0)
        p = np.where(some, norm.sf((found - usual) / np.sqrt(np.where(some, var, 1.0))), 1.0)
        # of a gene that is very high in one type any other is a partner: so the types have to bear what is said of them as well, each by itself (an intersection of tests, Berger 1982)
        p = np.maximum(p, np.maximum(borne(r_idx)[:, None], borne(l_idx)[None, :]))
        score = np.where(weight > 0.0, found / np.where(weight > 0.0, weight, 1.0), 0.0)
        rows[at] = [(uniq[a], uniq[b], label, l_name, r_name, float(score[b, a]), float(p[b, a]), np.nan) for a in range(K) for b in range(K)]
    df = pd.DataFrame([row for of_pair in rows for row in of_pair], columns=ct_cols)
    df["q_val"] = bh_fdr(df["p_val"].to_numpy(dtype=np.float64))
    return df


def find_signaling(
    dec: SpatialComplex | str | os.PathLike,
    X: np.ndarray | sp.spmatrix | None = None,
    domains: np.ndarray | None = None,
    lr_pairs: list | str | None = None,
    gene_names: list[str] | np.ndarray | None = None,
    samples: np.ndarray | None = None,
    device: str = "cpu",
    *,
    resource: str | None = None,
    skip_missing: bool = True,
    cell_types: np.ndarray | None = None,
    n_threads: int | None = None,
) -> CCCResult:
    """
    For every (ligand, receptor) or (ligand, receptor, targets) the evidence that cells which bear more of the receptor respond more to the ligand made around them. X: cells x
    genes, normalized to the same depth and on a logarithmic scale; domains: of the cells. Genes are given by number or, with gene_names, by name; without targets, any gene may respond.
    In the table
        p_val, q_val, t_stat, effect_r, length_scale: the response goes with receptor x ligand around; how strongly, as a correlation; and the length over which the ligand falls off,
        in units of the coordinates, both where the fit is best,
        ligand_p_val, ligand_q_val: the response goes with the ligand around, as far as others make more of it than is expected of cells like them, whatever receptor a cell bears,
        spread_p_val, spread_q_val: given targets vary more (or less) from cell to cell with receptor x ligand around, as where cells switch, some the one way and some the other,
        coloc_p_val, coloc_q_val: more of the ligand is made around cells that bear more of the receptor.
    """
    with use_threads(n_threads):
        return _find_signaling_impl(
            dec, X=X, domains=domains, lr_pairs=lr_pairs, gene_names=gene_names,
            samples=samples, device=device, resource=resource,
            skip_missing=skip_missing, cell_types=cell_types,
        )


def _find_signaling_impl(
    dec: SpatialComplex | str | os.PathLike,
    X: np.ndarray | sp.spmatrix | None = None,
    domains: np.ndarray | None = None,
    lr_pairs: list | str | None = None,
    gene_names: list[str] | np.ndarray | None = None,
    samples: np.ndarray | None = None,
    device: str = "cpu",
    resource: str | None = None,
    skip_missing: bool = True,
    cell_types: np.ndarray | None = None,
) -> CCCResult:
    from_pbx = is_pbx_source(dec)
    if from_pbx:
        X_p, coords_p, samp_p, gnames_p = load_pbx(dec)
        if lr_pairs is None and X is not None and not sp.issparse(X) and not isinstance(X, np.ndarray):
            lr_pairs, X = X, X_p
        elif X is None:
            X = X_p
        if samples is None:
            samples = samp_p
        if gene_names is None:
            gene_names = gnames_p
        dec = SpatialComplex(coords_p, samples=samples, device=device)
        if domains is None:
            from .domains import DomainModel
            domains = DomainModel(seed=0).fit(dec, X).domains
        if X is X_p and is_raw_integer_counts(X):
            from .anndata_io import _normalize_cp10k_log1p
            X = _normalize_cp10k_log1p(X)                                                   # such files hold counts
    elif X is None:
        raise ValueError("Provide X, or pass a .pbx source as the first argument.")
    if domains is None:
        domains = np.zeros(X.shape[0], dtype=int)
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")
    if np.shape(domains) != (N,):
        raise ValueError(f"domains must name one domain for each of {N} cells, not be of shape {np.shape(domains)}.")
    if cell_types is not None and np.shape(cell_types) != (N,):
        raise ValueError(f"cell_types must name one label for each of {N} cells, not be of shape {np.shape(cell_types)}.")
    names = np.arange(G) if gene_names is None else np.asarray(gene_names)
    if len(names) != G:
        raise ValueError(f"gene_names names {len(names)} genes, but X has {G}.")
    if isinstance(lr_pairs, str):
        lr_list = get_lr_resource(lr_pairs)
    elif lr_pairs is None and resource is not None:
        lr_list = get_lr_resource(resource)
    else:
        lr_list = list(lr_pairs or [])
        if resource is not None:
            lr_list = lr_list + get_lr_resource(resource)
    pairs, n_skipped = _parsed(lr_list, names, skip_missing=skip_missing)
    columns = ["pair", "ligand", "receptor", "p_val", "q_val", "t_stat", "effect_r", "length_scale", *(f"{kind}_{v}_val" for kind in ("ligand", "spread", "coloc") for v in "pq")]
    ct_cols = ["source", "target", "pair", "ligand", "receptor", "score", "p_val", "q_val"]
    if not pairs:
        return CCCResult(pd.DataFrame(columns=columns), pd.DataFrame(), pd.DataFrame(columns=ct_cols), n_skipped_pairs=n_skipped)
    per_size = lambda X: _per(1.0, np.sqrt(np.asarray((X.astype(np.float64).power(2) if sp.issparse(X) else np.square(X, dtype=np.float64)).sum(axis=0)).ravel()))
    holds, dec = np.asarray(X @ per_size(X)).ravel(), copy(dec.facing(X))                             # sections, and cells at one place, by what they hold, in whatever units and of whatever name
    dec.sample_codes = np.argsort(np.argsort(np.bincount(dec.sample_codes, holds)))[dec.sample_codes]
    order = canonical_cell_order(dec.place, dec.sample_codes, tie_key=holds)
    given, X = X, in_one_order(X, order, np.arange(G), np.float64)[0]
    X = sp.csr_matrix(X)
    X.eliminate_zeros()
    if not np.isfinite(X.data.sum()):
        raise ValueError("X holds values that are not finite.")
    X.data *= per_size(X.tocsc())[X.indices]
    X, genes = in_one_order(X, None)                                                        # whatever order and units cells and genes come in, the result is the same
    dec, place, X = dec.taken_in(order), np.argsort(genes), sp.csc_matrix(X)
    cells = _Cells(dec, X, pd.factorize(np.asarray(domains)[order])[0] + 1)
    waves, far_apart = _Waves(dec.place, float(np.median(dec.own_h0)), dec.sample_codes, cells.whole, cells.left), _Apart(dec.place, dec.sample_codes)
    judges, every = _Judges(cells, waves), _Genes(cells) if any(t is None for _, _, t, *_ in pairs) else None
    trim_heap()
    square = np.sum(dec.place**2, axis=1)                                                   # a ligand that diffuses, and is lost over a length, comes from as far
    steps = [float(np.mean(a[:, -1] - 2.0 * np.sum(a[:, :-1] * dec.place, axis=1) + square)) for a in cells.around(np.column_stack([dec.place, square]), REACHES + FARTHER)]
    lengths = dec.unit * np.sqrt(np.maximum(_diffusion(REACHES + FARTHER) @ steps, 1e-300) / (2.0 * dec.ndim))

    def of_given(exposure: _Exposure, law: tuple, targets: list[int]) -> tuple:
        """
        Three looks: at the mean of the targets, each in units of its spread; at all of them together, whatever their directions; and at the best. And, by itself, at how far the
        targets stray from what is expected of a cell, up or down: farther where cells switch, some the one way and some the other.
        """
        p, least, t, fit = exposure.chance(law)
        (mean, *each), at = _best(p, exposure.alike, least), slice(1, 1 + len(targets))
        together, spread, each = exposure.together(at, p[at], least[at]), each[-1] if len(each) > len(targets) else np.nan, np.array(each[: len(targets)])
        q = bh_fdr(each)
        return _any(mean, together, np.min(q)), spread, t[0], fit[0], np.asarray(targets), each, q, t[at], fit[at]

    def of_any(first: list[_Exposure], exposed, asked: list[int]) -> list[tuple]:
        """
        The best of all genes. The first look at them needs no knowledge of a gene; those that respond most are looked at again, with all there is, among cells that are alike without
        them, until these are the ones. Of all others nothing is said, but that they were asked.
        """
        sure, many, found = np.isin(np.arange(G), asked), int(np.ceil(np.sqrt(G))), []
        again = np.zeros(0, dtype=np.int64)
        for law in judges.laws:                                                             # one exposure of all cells at a time
            E = first.pop(0)
            if E.steep is not None and len(judges.pick):                                    # with both halves of the columns, the doubtful one worth as much as for most genes
                worth = np.float32(np.median(1.0 / np.maximum(E.steep.in_kind(judges.rest), 1.0)))
                again = np.argsort(-every.fit(E.E[:, : len(REACHES)] + E.E[:, len(REACHES) :] * worth), kind="stable")[:many]
            E = E.sure()
            p, least = every.look(E, law)
            p[asked] = 1.0
            found.append((p, least, np.zeros((G, len(REACHES))), np.zeros((G, len(REACHES) + E.fit.shape[1])), np.repeat(E.alike, G, axis=0)))
            del E
        while True:
            each = [_best(p, alike, least) for p, least, _, _, alike in found]
            tops = [np.argsort(p, kind="stable")[:many] for p in each]
            new = [int(g) for g in np.unique(np.concatenate([*tops, again])) if not sure[g]]
            if not new:
                break
            for seen, law, E in zip(found, judges.laws, exposed(sorted({*asked, *new}), of_one_size(new))):
                for known, now in zip(seen, (*E.chance(law), E.alike)):
                    known[new] = now
            sure[new] = True
        out, free = [], np.setdiff1d(np.arange(G), asked)
        for p, (_, _, t, fit, _), top in zip(each, found, tops):
            q, top = np.ones(G), top[~np.isin(top, asked)]
            q[free], g = bh_fdr(np.where(sure, p, 1.0)[free]), top[0] if len(top) else asked[0]
            out.append((np.min(q), np.nan, t[g], fit[g], top, p[top], q[top], t[top], fit[top]))
        return out

    of_one_size = lambda g: (cells.genes[:, g].toarray() - cells.mean[g]) * (cells.units[g] * np.sqrt(N))      # a gene in units of its spread; one that is the same everywhere is nothing

    def near_of(ligand: np.ndarray) -> np.ndarray:
        near = np.hstack(cells.around(ligand, REACHES + FARTHER))
        return (near - near.mean(axis=0)).astype(np.float32)

    def exposures(ligand: np.ndarray, receptor: np.ndarray, near: np.ndarray, trees, given: np.ndarray, strays: bool = False, beside: _Exposure | None = None) -> list[_Exposure]:
        """
        The ligand around, beyond what is expected of the cells that make it: how much that is bends with the state of each of them, and of the surroundings only the mean state is known.
        And its product with the receptor, at equal ligand around, for a response may go with that whatever receptor a cell bears. What is left of both goes together, in some states more
        than in others: so a product goes through trees of both halves of the genes. If strays, one more response is how far the given ones stray from what is expected of a cell.
        Trees are let go one after another, for where cells are many, room is dear.
        """
        trees, mine, apart, products, responses, far, q, many = list(trees), [], [], [0.0, 0.0], [], 0.0, len(REACHES), TREES // 2
        spared = cells.left if trees[0].whole else trees[0].left()
        here = waves if trees[0].whole else waves.again(trees[0], spared)                   # without a state that these genes make, cells are compared in another way
        near, farther = np.split(near, [q], axis=1)
        whatever, through, own = _Exposure(here, given), _Exposure(here, given), joined(ligand, receptor, receptor * (ligand - ligand.mean()), near)
        if beside is not None:
            beside.waves = here
        for t, among in enumerate(trees):
            mine.append(among.out(own))
            apart.append(_apart(mine[t]))
            of_receptor, of_near = mine[t][:, 1:2], mine[t][:, 3:]
            left = among.out(joined(of_receptor * of_near, of_receptor * (near - of_near), receptor * near, receptor * farther, given))
            both, simply, Y = np.split(apart[t](left), [2 * q, 3 * q + len(FARTHER)], axis=1)
            products[t // many] = products[t // many] + both / np.float32(many)
            through.fitted(simply, Y)
            responses.append(left[:, 3 * q + len(FARTHER) :].copy())
            if strays:
                far = far + np.mean(_per(Y[:, 1:] ** 2, np.mean(Y[:, 1:] ** 2, axis=0)), axis=1, keepdims=True) / np.float32(TREES)
            if not t:
                through.judged(among, spared, mine[0], Y.copy(), _Steep(of_receptor, joined(of_near, near - of_near), simply[:, :q].copy(), among, spared, far_apart, responses[0]))
        far = far if strays else np.zeros((N, 0), dtype=np.float32)
        accidents = [np.mean([m[:, :2] for m in mine[half * many :][:many]], axis=0) for half in range(2)]
        squares = np.float32(0.0)
        del left, both, simply, Y
        for t, among in enumerate(trees):                                                   # now what the other half tells
            half = 1 - t // many
            if not t % many:
                columns = joined(*cells.around(accidents[half][:, :1].astype(np.float64), REACHES), products[half], accidents[half], own[:, 2:3], far)
            beyond, both, equal, strayed = (part.copy() for part in np.split(among.out(columns), [q, 3 * q, 3 * q + 3], axis=1))
            rest, of_near = _apart(equal), mine[t][:, 3:]
            beyond_, before = np.split(rest(np.hstack([beyond, of_near])), 2, axis=1)
            whatever.add(half, beyond_, before)
            answers, strayed = rest(responses[t]), apart[t](strayed)
            squares = squares + strayed**2 / np.float32(TREES)
            whatever.fitted(beyond_, answers)
            through.add(half, apart[t](both))
            if beside is not None:                                                          # at equal ligand of its own: what a cell makes itself is not made around it
                beyond_, before, borne = np.split(_apart(equal[:, :1])(np.hstack([beyond, of_near, mine[t][:, 1:2]])), [q, 2 * q], axis=1)
                beside.add(half, beyond_, before)
                beside.fitted(beyond_, borne)
            if not t:
                whatever.judged(among, spared, equal, answers)
                if far.shape[1]:
                    through.given, through.rest = np.hstack([given, far]), np.hstack([through.rest, strayed])
                through.fit = np.vstack([through.fit, np.zeros((far.shape[1], through.fit.shape[1]))])
                if beside is not None:
                    beside.judged(among, spared, equal[:, :1], borne)
            trees[t] = mine[t] = apart[t] = responses[t] = None
        through.large = np.hstack([through.large, squares]) if far.shape[1] else through.large
        return [whatever, through, *([] if beside is None else [beside])]

    joined = lambda *parts: np.concatenate(parts, axis=1, dtype=np.float32)
    closed = lambda *asked: [E.closed() for E in exposures(*asked)]                         # when the trees and all that was made of them are gone: a closed one needs room itself
    rehearsal = lambda l, r, trees=list(cells.alike([])) if judges.pairs else []: closed(ligand := of_one_size([l]), of_one_size([r]), near_of(ligand), trees, np.zeros((N, 0)))
    crew = max(3, 2**21 // N)                                                               # each holds columns of its own: many cells, few at once
    judges.rehearse(rehearsal, crew)
    del rehearsal                                                                           # and with it its trees
    trim_heap()

    def of_entity(idx_tup: tuple[int, ...]) -> np.ndarray:
        if len(idx_tup) == 1:
            return of_one_size([int(place[idx_tup[0]])])
        # Exact geometric mean of subunit expression for heteromeric complexes (CellChat / LIANA+ / CellPhoneDB).
        prod_v = np.ones(N, dtype=np.float64)
        for g_i in idx_tup:
            prod_v *= np.maximum(X[:, int(place[g_i])].toarray().ravel(), 0.0)              # in units of their own: that changes the mean by a factor only
        geom = np.power(prod_v, 1.0 / len(idx_tup))
        mu_g = float(np.mean(geom))
        centered = geom - mu_g
        rms = float(np.sqrt(np.mean(centered * centered)))
        return (centered / rms if (rms > 1e-6 * abs(mu_g) and rms > 1e-300) else np.zeros(N, dtype=np.float64))[:, None]

    def of_ligand(l_tup: tuple[int, ...]) -> list[tuple[int, dict, pd.DataFrame]]:
        ligand = of_entity(l_tup)
        near = near_of(ligand)
        return [(i, *of_pair(ligand, near, *pairs[i])) for i in range(len(pairs)) if pairs[i][0] == l_tup]

    def of_pair(
        ligand: np.ndarray,
        near: np.ndarray,
        l_tup: tuple[int, ...],
        r_tup: tuple[int, ...],
        targets: list[int] | None,
        label: str,
        l_name: str,
        r_name: str,
    ) -> tuple[dict, pd.DataFrame]:
        targets = None if targets is None else [int(place[t]) for t in targets]
        l_places = [int(place[g_i]) for g_i in l_tup]
        r_places = [int(place[g_i]) for g_i in r_tup]
        receptor = of_entity(r_tup)
        asked = sorted({*l_places, *r_places, *(targets or [])})
        row = dict(pair=label, ligand=names[l_tup[0]] if len(l_tup) == 1 else l_name, receptor=names[r_tup[0]] if len(r_tup) == 1 else r_name, coloc_p_val=np.nan)
        exposed = lambda without, given, *more: closed(ligand, receptor, near, cells.alike(without), given, *more)
        beside = _Exposure(waves, receptor) if set(l_places).isdisjoint(r_places) else None
        if targets is None:
            whatever, through = of_any(exposed(asked, np.zeros((N, 0)), False, beside)[:2], exposed, asked)
        else:
            Y = of_one_size(targets) * ~np.isin(targets, l_places + r_places)                 # what is held equal does not respond
            whatever, through = [of_given(E, law, targets) for law, E in zip(judges.laws, exposed(asked, np.column_stack([np.mean(Y, axis=1), Y]), True, beside)[:2])]
        if beside is not None:
            p, least, t, _ = beside.chance(judges.laws[0])
            row["coloc_p_val"] = _best(np.where(t > 0.0, p / 2.0, 1.0 - p / 2.0), beside.alike, np.where(least < 1.0, least / 2.0, 1.0), sides=1)[0]
        row["ligand_p_val"], (row["p_val"], row["spread_p_val"], t, fit, which, each, tests, T, fits) = whatever[0], through
        (fit, spread), (fits, spreads) = (np.split(f, [len(REACHES)], axis=-1) for f in (fit, fits))
        q, best = int(np.argmax(fit**2)), (np.arange(len(fits)), np.argmax(fits**2, axis=1))
        row.update(t_stat=float(t[q]), effect_r=float(fit[q]), length_scale=_peak(spread**2, lengths))
        found = dict(pair=label, gene=names[genes[which]], p_val=each, q_val=tests, t_stat=T[best], effect_r=fits[best])
        trim_heap()
        return row, pd.DataFrame(dict(**found, length_scale=[_peak(f**2, lengths) for f in spreads]))

    done = share_out(of_ligand, sorted({p[0] for p in pairs}), crew)
    done = sorted((o for part in done for o in part), key=lambda o: o[0])
    table = pd.DataFrame([row for _, row, _ in done])
    for kind in ("", "ligand_", "spread_", "coloc_"):
        asked = table[f"{kind}p_val"].notna()
        table.loc[asked, f"{kind}q_val"] = bh_fdr(table.loc[asked, f"{kind}p_val"].to_numpy())
    groups_ord = np.asarray(cell_types if cell_types is not None else domains)[order]
    del X, cells, waves, far_apart, judges, every
    trim_heap()
    by_ct = _by_cell_type_table(dec, given, order, pairs, groups_ord)
    return CCCResult(table[columns], pd.concat([r for _, _, r in done], ignore_index=True), by_cell_type=by_ct, n_skipped_pairs=n_skipped)
