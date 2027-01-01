"""
Counts of molecules, found again in values whose genes were brought to a common spread.

Values are often handed in as x = (log(1 + k s) - m) / d: k molecules of a gene in a cell, s for the depth of the cell, m and d the mean and the deviation of the gene, or only d. What was
done to the cells shows in every value by itself (canonical.py), what was done to the genes does not. But where a cell has as many molecules of one gene as of another, the ratio of the two
values is that of their deviations, whatever the depth: of all ratios of two genes this one comes back in cell after cell, to the last digit. So genes are weighed against each other, then
the depth of the cells follows, and from it what one molecule is worth in every gene. In the end every single value has to be a whole number of molecules, or nothing is said at all.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import gammainc

from .canonical import recover_exact_counts
from .solver import blocks_of, share_out

_EPS = float(np.finfo(np.float32).eps)
_SURE = 4.0                                                                                 # times what rounding makes of a number is as far off as it can be
_CHANCE = 1e-3                                                                              # what chance makes less often than that is told by the values
_ODD = -float(np.log(np.finfo(np.float64).eps))                                             # logarithm of the largest number that can be told from the next one
_FIRST = 8192                                                                               # cells looked at before all are
_MOST = 4096                                                                                # molecules of a gene that never has few in any cell


def _agreeing(value: np.ndarray, group: np.ndarray, groups: int, near: float) -> tuple[np.ndarray, np.ndarray]:
    """In every group the value that comes back most often, up to this relative difference, and how often it does."""
    out, count = np.zeros(groups), np.zeros(groups, dtype=np.int64)
    if not len(value):
        return out, count
    at = np.log(value)
    low, wide = float(at.min()), float(np.ptp(at)) + 1.0
    at = at - low + group * wide                                                            # one group after another on one axis
    o = np.argsort(at, kind="stable")
    at, group = at[o], group[o]
    many = np.searchsorted(at, at + near, side="right") - np.arange(len(at))
    best = np.lexsort((-many, group))
    first = best[np.diff(group[best], prepend=-1) != 0]
    total, g = np.r_[0.0, np.cumsum(at - group * wide)], group[first]
    count[g], out[g] = many[first], np.exp((total[first + many[first]] - total[first]) / many[first] + low)
    return out, count


def _by_depths(value: np.ndarray, base: np.ndarray, gene: np.ndarray, genes: int, near: float) -> tuple[np.ndarray, np.ndarray]:
    """
    For every gene the ratio value / base that comes back at most depths, and whether it does more often than by chance. One molecule of either gene gives one ratio at any depth. Cells
    of the same depth repeat any other ratio as well: they count once. And where so many ratios fall anywhere, some fall together.
    """
    ratio = value / base
    by_gene = sp.csr_matrix((np.arange(len(gene)), gene, [0, len(gene)]), shape=(1, genes)).tocsc()

    def first(b: slice) -> np.ndarray:
        """Of these genes, in order, one of the ratios that are the same at one depth."""
        o = by_gene.data[by_gene.indptr[b.start] : by_gene.indptr[b.stop]]
        o = o[np.lexsort((ratio[o], base[o], gene[o]))]
        new = (np.diff(gene[o], prepend=-1) != 0) | (np.diff(np.log(base[o]), prepend=-np.inf) > near) | (np.abs(np.diff(np.log(ratio[o]), prepend=-np.inf)) > near)
        return o[new]

    some = np.concatenate(share_out(first, blocks_of(genes, 512)))
    ratio, gene = ratio[some], gene[some]
    out, many = _agreeing(ratio, gene, genes, near)
    different = np.bincount(gene, minlength=genes)
    return out, (many > 1) & (genes * different * gammainc(np.maximum(many - 1, 1), different * near) < _CHANCE)


def _bend(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    """b with exp(b two) - 1 = 2 (exp(b one) - 1): values of one and of two molecules in the same cell say how the logarithm was taken. nan if none does."""
    ratio, low, high = np.minimum(two / one, 2.0), np.zeros(len(one)), np.full(len(one), 40.0)
    may = (ratio > 1.0) & (two < 2.0 * one)
    for _ in range(50):                                                                     # t = b one
        t = 0.5 * (low + high)
        above = np.expm1(ratio * t) > 2.0 * np.expm1(t)
        low, high = np.where(above, low, t), np.where(above, t, high)
    return np.where(may & (low > 1e-3) & (high < 39.0), 0.5 * (low + high) / one, np.nan)


@np.errstate(over="ignore", invalid="ignore")                                               # what is too large to be a number fits nothing
def _unit(v: np.ndarray, e: np.ndarray, s: np.ndarray, es: np.ndarray, bend: float, moved: bool = False) -> tuple[float, float] | None:
    """
    Values v of one gene in cells of depths s, from the least to the largest, e and es (relative) how far off they may be: zero and unit with which all of them are whole numbers of
    molecules, as few as can be, if so many would not be by chance. moved: there is no cell without any, so that zero is not known either; then two cells are taken to have any two numbers.
    """
    if moved:
        v, first = np.unique(v, return_index=True)                                          # another cell with the same value tells nothing more
        e, s, es = e[first], s[first], es[first]
        if len(v) < 3:
            return None
    far, start, back = len(v) // 2, 0, lambda y: np.log1p(y) / bend
    for stop in (16, 64, 256, _MOST // 4) if moved else (64, _MOST):
        one = np.arange(1, stop + 1)
        if moved:
            one, two = (q.ravel() for q in np.meshgrid(one, one, indexing="ij"))
            new = np.maximum(one, two) > start
            one, two = one[new], two[new]
            a, b = back(one * s[0]), back(two * s[far])
            rises = bend * (b - a) > _SURE * (es[0] + es[far])                              # more than for what is unsure of their depths, or they would tell no unit
            one, two, a, b = one[rises], two[rises], a[rises], b[rises]
            u = (v[far] - v[0]) / (b - a)
            z = v[0] - u * a
        else:
            one = one[start:]
            u = v[0] / back(one * s[0])
            z = np.zeros(len(u))
        chance = np.maximum(one, two).astype(np.float64) ** 2 if moved else one.astype(np.float64)      # so many are as simple
        for j in range(len(v) - 1, 0, -1):
            if not len(u) or moved and j == far:
                continue
            x = bend * (v[j] - z) / u
            told = x - np.log(s[j]) <= _ODD                                                 # so many molecules can be told from one more
            k = np.expm1(np.where(told, x, 0.0)) / s[j]
            off = e[j] + (e[0] + (e[0] + e[far]) * (v[j] - v[0]) / (v[far] - v[0]) if moved else e[0] * v[j] / v[0])
            of_two = abs(v[far] - v[j]) / (v[far] - v[0]) * es[0] + (v[j] - v[0]) / (v[far] - v[0]) * es[far] if moved else es[0]
            slack = _SURE * ((k + 1.0 / s[j]) * bend * off / u + k * es[j] + (k + 1.0 / s[j]) * of_two)
            fits = told & (np.abs(k - np.rint(k)) <= slack) & (np.rint(k) >= 1.0)
            one, u, z, chance = one[fits], u[fits], z[fits], chance[fits] * np.minimum(2.0 * slack[fits], 1.0)      # so often is any number as near to a whole one
        told = chance < _CHANCE
        if told.any():
            i = int(np.argmin(np.where(told, one, np.inf)))
            a = back(np.rint(np.expm1(bend * (v - z[i]) / u[i]) / s) * s)
            if not moved:
                z, u = 0.0, float(a @ v / (a @ a))
            else:
                a0, v0 = a.mean(), v.mean()
                u = float((a - a0) @ (v - v0) / ((a - a0) @ (a - a0)))
                z = float(v0 - u * a0)
            return (z, u) if np.isfinite(z) and 0.0 < u < np.inf else None
        start = stop
    return None


def _numbers(X: np.ndarray | sp.spmatrix) -> bool:
    """Whether all are finite, also in single precision."""
    values = X.data if sp.issparse(X) else np.asarray(X)
    return not values.size or max(-float(values.min()), float(values.max())) <= float(np.finfo(np.float32).max)


class GeneUnits:
    """
    What was done to the genes: x = zero + unit log(1 + k s) / bend; least, most: where values were cut off; unsure: how far off zero and unit are, relative to values of the gene. The unit
    of a gene that was never seen, or in one cell only, is not known, and infinite: any value of it is one molecule.
    """

    def __init__(self, zero: np.ndarray, unit: np.ndarray, bend: float, least: float, most: float, unsure: np.ndarray):
        self.zero, self.unit, self.bend, self.least, self.most, self.unsure = zero, unit, bend, least, most, unsure

    def counts(self, X: np.ndarray | sp.spmatrix) -> sp.csr_matrix | None:
        """The molecules in these cells, or None if they are not all whole numbers."""
        if not _numbers(X):
            return None
        A, cut, off = _above_zero(X, self.zero, self.least, self.most, np.isfinite(self.unit))
        if A is None:
            return None
        error = off / A.data + self.unsure[A.indices]
        A.data /= self.unit[A.indices]
        C = recover_exact_counts(A, log_base=float(np.exp(self.bend)), error=error)[0]
        return None if C is None else self._with_cut(A, C, cut)

    def _depth(self, A: sp.csr_matrix, C: sp.csr_matrix) -> np.ndarray:
        """s of every cell, 0 where nothing was seen."""
        y, row = np.expm1(A.data * self.bend), np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
        return np.bincount(row, y, A.shape[0]) / np.maximum(np.bincount(row, C.data, A.shape[0]), 1.0)

    def _with_cut(self, A: sp.csr_matrix, C: sp.csr_matrix, cut: tuple[np.ndarray, np.ndarray, np.ndarray]) -> sp.csr_matrix | None:
        """
        A value that was cut off above was at least so large: it stands for as few molecules as that takes. One that was cut off below was at most so large: it stands for as many as that
        allows. None if these are more than can be told from one more.
        """
        row, gene, value = cut
        if not len(row):
            return C
        s = self._depth(A, C)[row]
        some = s > 0.0
        y, s = np.where(some, (value - self.zero[gene]) / self.unit[gene], 0.0), np.where(some, s, 1.0)
        if not float(np.max(y * self.bend - np.log(s))) <= _ODD:
            return None
        k = np.expm1(y * self.bend) / s
        near = _SURE * k * np.maximum(y * self.bend, 1.0) * (_EPS * (np.abs(value) + np.abs(self.zero[gene])) / (value - self.zero[gene]) + self.unsure[gene])
        k = np.where(value == self.least, np.floor(k + near), np.maximum(np.ceil(k - near), 1.0))      # of a value that was not cut off, only the largest or the least, this is what it is
        k = np.where(some, k, 1.0)                                                          # where nothing else was seen: any number would have the same share of the cell
        C = (C + sp.csr_matrix((k.astype(C.dtype), (row, gene)), shape=C.shape)).tocsr()
        C.eliminate_zeros()
        return C


def _above_zero(X: np.ndarray | sp.spmatrix, zero: np.ndarray, least: float, most: float, known: np.ndarray | None = None) -> tuple[sp.csr_matrix | None, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """
    X less what a gene has where none of it is, without values that were cut off and without genes that are not known; where these are, and how large; and how far rounding may put every
    value off. Whatever they are stored in, values are taken to be as good as single precision: they may have been that before, and several steps were rounded.
    """
    if sp.issparse(X) and not zero.any():
        A = X.tocsr().astype(np.float64)
        A.sum_duplicates()
        A.eliminate_zeros()
        whole = A.data.copy()
    else:
        D = X.toarray() if sp.issparse(X) else np.asarray(X)
        row, gene = np.nonzero(D != zero.astype(D.dtype))
        whole = D[row, gene].astype(np.float64)
        some = np.abs(whole - zero[gene]) > _SURE * _EPS * (np.abs(whole) + np.abs(zero[gene]))      # a zero that was not seen in the fit is only told as well as this
        row, gene, whole = row[some], gene[some], whole[some]
        A = sp.csr_matrix((whole - zero[gene], gene, np.r_[0, np.cumsum(np.bincount(row, minlength=len(D)))]), shape=D.shape)
    if not A.nnz or float(A.data.min()) <= 0.0:
        return None, (A.indices[:0], A.indices[:0], whole[:0]), whole[:0]
    gone = (whole == most) | (whole == least)                                               # a gene that has its zero there is not here
    if known is not None:
        gone |= ~known[A.indices]
    row = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    cut = row[gone], A.indices[gone].astype(np.int64), whole[gone]
    if gone.any():
        A = sp.csr_matrix((A.data[~gone], A.indices[~gone], np.r_[0, np.cumsum(np.bincount(row[~gone], minlength=A.shape[0]))]), shape=A.shape)
        whole = whole[~gone]
    off = _EPS * (np.abs(whole) + np.abs(zero[A.indices]))
    return (A if A.nnz and float(A.data.min()) > 0.0 else None), cut, off


def find_gene_units(X: np.ndarray | sp.spmatrix) -> tuple[sp.csr_matrix, GeneUnits] | None:
    """The molecules behind X, and what was done to their genes; None if X is anything else."""
    n, genes = X.shape
    values = X.data if sp.issparse(X) else np.asarray(X)
    if n < 3 or genes < 3 or not values.size or not np.issubdtype(values.dtype, np.floating) or not _numbers(X):
        return None
    least, zero, most = float(values.min()), np.zeros(genes), float(values.max())
    if least < 0.0:                                                                         # the mean was taken off: what most cells have none of is lowest where there is none
        zero = np.asarray(X.min(axis=0).todense() if sp.issparse(X) else X.min(axis=0), dtype=np.float64).ravel()
    else:
        least = -np.inf                                                                     # and nothing was cut off below
    if n > 2 * _FIRST and _units_of((X.tocsr() if sp.issparse(X) else X)[np.linspace(0, n - 1, _FIRST).astype(np.int64)], zero, least, most) is None:
        return None                                                                         # most of what is no counts is seen not to be on a few cells
    return _units_of(X, zero, least, most)


def _units_of(X: np.ndarray | sp.spmatrix, zero: np.ndarray, least: float, most: float) -> tuple[sp.csr_matrix, GeneUnits] | None:
    """The same, if it is known what a gene has at least, and what any has at least and at most. Genes are missing in some cell, or there are cells enough to do without."""
    (n, genes), centred, zero = X.shape, bool(zero.any()), zero.copy()
    A, cut, off = _above_zero(X, zero, least, most)
    if A is None:
        return None
    seen, row = np.bincount(A.indices, minlength=genes), np.repeat(np.arange(n), np.diff(A.indptr))
    unsure = np.maximum(_medians(off / A.data, A.indices, genes), _EPS)
    # the genes against one that many cells have one molecule of: of a gene with one on average, 1 - 1/e of the cells have some
    of = int(np.argmin(np.abs(seen / n - (1.0 - np.exp(-1.0)))))
    base = np.bincount(row[A.indices == of], A.data[A.indices == of], n)
    on = base[row] > 0.0
    near = _SURE * (float(np.median((off / A.data)[on])) + unsure[of]) if on.any() else 0.0
    unit, known = _by_depths(A.data[on], base[row[on]], A.indices[on], genes, near)
    if centred:                                                                             # one cell alone is lowest where none is without the gene, and all are cut off alike
        known &= (n - seen - np.bincount(cut[1], minlength=genes) > 1) & (zero != least)
    if np.count_nonzero(known) < 2:
        return None
    single = (seen == 1) & (np.bincount(cut[1], minlength=genes) == 0)
    unit[~known] = np.where((seen > 0) & ~single, 1.0, np.inf)[~known]                      # of a gene that was cut off wherever it is seen, or is seen once, any value is one molecule
    # how the logarithm was taken: from the least value of a cell and the next one, if these are one molecule and two
    ours = known[A.indices]
    b, row, error = A.data[ours] / unit[A.indices[ours]], row[ours], (off / A.data + unsure[A.indices])[ours]
    one, loose = np.full(n, np.inf), np.zeros(n)
    np.minimum.at(one, row, b)
    np.maximum.at(loose, row[b == one[row]], error[b == one[row]])
    more, two = b > one[row] * (1.0 + _SURE * (error + loose[row])), np.full(n, np.inf)
    np.minimum.at(two, row[more], b[more])
    there = np.flatnonzero(np.isfinite(two))
    told = _bend(one[there], two[there])
    told = told[np.isfinite(told)]
    bend, many = (float(q[0]) for q in _agreeing(told, np.zeros(len(told), dtype=np.int64), 1, 1e-3))
    if many < 3:
        return None
    for _ in range(8):                                                                      # and from all values of few molecules
        y, y1 = np.expm1(np.minimum(bend * b, 700.0)), np.expm1(np.minimum(bend * one, 700.0))[row]
        k = np.rint(y / y1)
        use = more & (np.abs(y / y1 - k) < 0.05) & (k > 1) & (k < 32)
        if not use.any():
            break
        slope = (b * (y + 1.0) - (y / y1) * one[row] * (y1 + 1.0)) / y1                     # of y / y1 in bend
        step = float(np.sum((slope * (k - y / y1))[use]) / max(float(np.sum(slope[use] ** 2)), 1e-300))
        bend += step
        if abs(step) < 1e-12 * bend:
            break
    if not (0.0 < bend < 700.0 and np.exp(bend) > 1.0):                                     # the base of no logarithm
        return None
    # cells whose values are whole multiples of the least one tell their depth, and with it what a molecule of every other gene is worth
    grows = lambda x: bend * x / -np.expm1(-bend * x)  # noqa: E731     relative change of exp(bend x) - 1 with that of x
    s = np.where(np.isfinite(one), np.expm1(np.minimum(bend * np.where(np.isfinite(one), one, 1.0), 700.0)), 0.0)
    unsure_s = np.where(s > 0.0, grows(np.where(s > 0.0, one, 1.0)) * loose, 0.0)
    k = np.expm1(np.minimum(bend * b, 700.0)) / s[row]
    odd = np.bincount(row, np.abs(k - np.rint(k)) > _SURE * k * (grows(b) * error + unsure_s[row]), n)
    # that the least is one molecule and not two is the surer, the more genes have as many: all would have to have two, and none of the others an odd number
    tells = np.where((odd == 0) & np.isfinite(two), np.bincount(row, ~more, n), 0.0)
    of_gene, off_gene = A.tocsc(), sp.csr_matrix((off, A.indices, A.indptr), shape=A.shape).tocsc()
    for g in np.flatnonzero(~known & np.isfinite(unit)):
        at = slice(of_gene.indptr[g], of_gene.indptr[g + 1])
        cells, v, e = of_gene.indices[at], of_gene.data[at], off_gene.data[at]
        told = tells[cells] > 0
        if not told.any():                                                                  # one molecule in a cell of which nothing else is known: any unit will do
            unit[g] = v.min() * bend / np.log1p(np.median(s[tells > 0])) if tells.any() else 1.0
            continue
        surest, found = np.flatnonzero(told)[np.argsort(-tells[cells[told]], kind="stable")], None
        for some in (8, 16, 32, 64):                                                        # as few of the surest cells as will do
            few = surest[:some]
            few = few[np.argsort(v[few], kind="stable")]
            given = v[few], e[few], s[cells[few]], unsure_s[cells[few]], bend
            found = found or _unit(*given) or (_unit(*given, moved=True) if centred and len(few) > 2 else None)
            if found or some >= len(surest):
                break
        if found is None and len(surest) == 1:
            found = 0.0, float(v[surest[0]] * bend / np.log1p(s[cells[surest[0]]]))         # nothing says how many it has
        if found is None:
            return None
        zero[g], unit[g] = zero[g] + found[0], found[1]
    A, cut, off = _above_zero(X, zero, least, most, np.isfinite(unit))
    if A is None:
        return None
    units = GeneUnits(zero, unit, bend, least, most, unsure)
    error = off / A.data + unsure[A.indices]
    A.data /= unit[A.indices]
    C = recover_exact_counts(A, log_base=float(np.exp(bend)), error=error)[0]
    C = None if C is None else units._with_cut(A, C, cut)
    return None if C is None else (C, units)


def _medians(value: np.ndarray, group: np.ndarray, groups: int) -> np.ndarray:
    """0 for a group without values."""
    o, size = np.lexsort((value, group)), np.bincount(group, minlength=groups)
    return np.where(size > 0, value[o[np.minimum(np.cumsum(size) - size + size // 2, len(value) - 1)]], 0.0)


def in_one_form(X: np.ndarray | sp.spmatrix) -> sp.csr_matrix:
    """In double precision, without zeros, genes in order: so the same values give the same sums to the last digit, however they come."""
    X = X.tocsr().astype(np.float64) if sp.issparse(X) else sp.csr_matrix(np.asarray(X, dtype=np.float64))
    X.sum_duplicates()
    X.eliminate_zeros()
    return X


def row_sums(X: sp.csr_matrix, values: np.ndarray) -> np.ndarray:
    """
    Of these values of the entries of X, none negative. They are added as whole multiples of a power of 2 that is so small for every row that nothing is lost but the last digit, and so large
    that every sum is exact: so it does not hang on the order of the genes.
    """
    def of(b: slice) -> np.ndarray:
        at, size = X.indptr[b.start : b.stop + 1], np.diff(X.indptr[b.start : b.stop + 1])
        v, row, some, unit = values[at[0] : at[-1]], np.repeat(np.arange(len(size)), size), size > 0, np.ones(len(size))
        unit[some] = np.ldexp(1.0, np.maximum(np.frexp(np.maximum.reduceat(v, (at[:-1] - at[0])[some]))[1] + np.frexp(size[some])[1] - 52, -1022)) if len(v) else 1.0
        return np.bincount(row, np.rint(v / unit[row]), len(size)) * unit

    return np.concatenate(share_out(of, blocks_of(X.shape[0], max(1, X.shape[0] * 2**20 // max(len(values), 1)))))


class OfTotals:
    """
    Values that are no counts and not negative, in proportion to what a cell expresses, for a cell of the usual total: how much of a cell was seen, or how well, then changes no mean. If
    they are logarithms, they are taken back first. Of no logarithm and the usual ones that one is right after which the totals of the cells differ least, since values are divided by the
    total before a logarithm is taken; measured against how much they would differ by chance, which is the more, the fewer genes make up a total. If the totals differ less as the values are, these are taken as they are.
    """

    def __init__(self, bend: float = 0.0, typical: float = 1.0):
        self.bend, self.typical = bend, typical

    @staticmethod
    def _taken_back(x: np.ndarray, bend: float) -> np.ndarray:
        return np.expm1(bend * x) if bend else x

    @classmethod
    def of(cls, X: sp.csr_matrix) -> OfTotals | None:
        """None if values are negative, not finite or all nothing. X: in_one_form()."""
        values = X.data
        if not values.size or not np.isfinite(values).all() or float(values.min()) < 0.0 or not float(values.max()) > 0.0:
            return None
        best, before = (np.inf, None), np.inf
        for bend in (0.0, 1.0, np.log(2.0), np.log(10.0)):
            if float(bend) * float(values.max()) > 300.0:
                continue
            y = cls._taken_back(values, bend)
            size = float(np.ldexp(1.0, np.frexp(float(y.max()))[1] - 1))                    # so that squares of any numbers are numbers; a power of 2 changes no digit
            total, squares = row_sums(X, y / size), row_sums(X, (y / size) ** 2)
            total, genes = np.sort(total[total > 0.0]), np.sort((total**2 / np.where(squares > 0.0, squares, 1.0))[total > 0.0])      # as many equal ones would share as much
            typical = float(np.median(total)) * size
            if not np.isfinite([typical, float(total[-1]) * size]).all():
                continue
            differ = float(np.var(total) / np.mean(total) ** 2)
            before = differ if not bend else before
            if differ > before:                                                             # then no total was divided by before the logarithm
                continue
            differ *= float(np.mean(genes))
            if differ < best[0] * (1.0 - 1e-9):                                             # by more than rounding: next to nothing is the same as its logarithm
                best = differ, cls(float(bend), typical)
        return best[1]

    def __call__(self, X: np.ndarray | sp.csr_matrix) -> sp.csr_matrix:
        """Sparse, however X comes: so the same values give the same result to the last digit."""
        X = in_one_form(X)
        if not np.isfinite(X.data).all() or float(X.data.min(initial=0.0)) < 0.0 or self.bend * float(X.data.max(initial=0.0)) > 300.0:
            raise ValueError("X holds values that are negative, not finite, or far too large to be logarithms, and those of fit() were none of this.")
        Y = sp.csr_matrix((self._taken_back(X.data, self.bend), X.indices, X.indptr), shape=X.shape)
        with np.errstate(over="ignore"):
            total = row_sums(Y, Y.data)
        if not np.isfinite(total).all():
            raise ValueError("X holds values that are too large to be added up.")
        Y.data *= np.repeat(np.where(total > 0.0, self.typical / np.where(total > 0.0, total, 1.0), 0.0), np.diff(Y.indptr))
        return Y
