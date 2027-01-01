"""
Mathematical canonicalization primitives for SOLSTICE (native 2D & 3D, zero tuning knobs).
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
import scipy.sparse as sp

from .solver import blocks_of, share_out


def canonical_cell_order(
    coords: np.ndarray,
    samples: np.ndarray | None = None,
    tie_key: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic row-permutation-invariant ordering of spatial cells by (sample, coordinates, tie_key)."""
    c = np.asarray(coords, dtype=np.float64)
    if c.shape[0] <= 1:
        return np.arange(c.shape[0], dtype=np.int64)
    keys: list[np.ndarray] = []
    if tie_key is not None:
        keys.append(np.asarray(tie_key, dtype=np.float64))
    for d in range(c.shape[1] - 1, -1, -1):
        keys.append(c[:, d])
    if samples is not None:
        keys.append(np.asarray(samples))
    return np.lexsort(tuple(keys)).astype(np.int64)


def in_one_order(
    X: np.ndarray | sp.spmatrix,
    cells: np.ndarray | None,
    genes: np.ndarray | None = None,
    dtype=None,
) -> tuple[np.ndarray | sp.csr_matrix, np.ndarray]:
    """
    The matrix with its rows in the order `cells` (None: as they are) and its columns in the order `genes`, and this order. If none is given, genes are sorted by
    their sums over the cells, plain and with weights of chance. These sums run over the cells as they are sorted now: whatever order rows and columns have
    in the input, the result is the same to the last bit.
    """
    n, X = X.shape[0], X.tocsr() if sp.issparse(X) else np.asarray(X)
    cells = np.arange(n) if cells is None else np.asarray(cells, dtype=np.int64)
    if genes is None:
        W = np.column_stack([np.ones(n), np.random.default_rng([9, 717]).random(n)])
        plain, chance = sum(share_out(lambda b: np.asarray(X[cells[b]].T @ W[b], dtype=np.float64), blocks_of(n))).T
        genes = np.lexsort((chance, plain))
    if not sp.issparse(X):
        out_arr = X[np.ix_(cells, genes)]
        return (out_arr.astype(dtype, copy=False) if dtype is not None else out_arr), genes
    place = np.empty(len(genes), dtype=X.indices.dtype)
    place[genes] = np.arange(len(genes), dtype=X.indices.dtype)
    out_dtype = X.dtype if dtype is None else np.dtype(dtype)
    # Single-buffer pre-allocated CSR reordering when X has unique entries per row (zero vstack duplicate copy!)
    if X.has_canonical_format and len(cells) == n:
        src_indptr = X.indptr
        row_nnz = np.diff(src_indptr)[cells]
        out_indptr = np.empty(n + 1, dtype=np.int64 if int(row_nnz.sum()) >= 2**31 else np.int32)
        out_indptr[0] = 0
        np.cumsum(row_nnz, out=out_indptr[1:])
        tot_nnz = int(out_indptr[-1])
        out_indices = np.empty(tot_nnz, dtype=X.indices.dtype)
        out_data = np.empty(tot_nnz, dtype=out_dtype)
        # Fill in bounded row chunks to avoid any large intermediate copy
        chunk = max(1, min(4096, 2_000_000 // max(int(tot_nnz // max(n, 1)), 1)))
        for lo in range(0, n, chunk):
            hi = min(n, lo + chunk)
            P = X[cells[lo:hi]]
            P = sp.csr_matrix((P.data, place[P.indices], P.indptr), shape=P.shape)
            P.sort_indices()
            s0, s1 = int(out_indptr[lo]), int(out_indptr[hi])
            out_indices[s0:s1] = P.indices
            out_data[s0:s1] = P.data
        out = sp.csr_matrix((out_data, out_indices, out_indptr), shape=X.shape)
        out.has_sorted_indices = True
        out.has_canonical_format = True
        return out, genes

    def part(b: slice) -> sp.csr_matrix:
        P = X[cells[b]]
        P = sp.csr_matrix((P.data.astype(out_dtype, copy=False), place[P.indices], P.indptr), shape=P.shape)
        P.sum_duplicates()
        return P

    return sp.vstack(share_out(part, blocks_of(n)), format="csr"), genes


def compact_groups(coords: np.ndarray, part: np.ndarray, order: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Groups of at most so many cells next to each other: every part is halved across its longest side until it is small enough. Returns the cells
    sorted by group, and for each of them the number of its group inside its part and its place in the group. Parts that are copies of each other
    are divided alike.
    """
    n = len(coords)
    o = order[np.argsort(part[order], kind="stable")]
    whole = np.unique(part[o], return_inverse=True)[1].ravel()
    c, g = coords[o], whole
    while True:
        first = np.flatnonzero(np.r_[True, np.diff(g) != 0])
        size = np.diff(np.r_[first, n])
        if size.max() <= most:
            return o, g - g[np.searchsorted(whole, whole)], np.arange(n) - np.repeat(first, size)
        axis = np.argmax(np.maximum.reduceat(c, first) - np.minimum.reduceat(c, first), axis=1)
        p = np.lexsort((c[np.arange(n), np.repeat(axis, size)], g))
        c, o = c[p], o[p]
        right = (np.arange(n) - np.repeat(first, size) >= np.repeat((size + 1) // 2, size)) & np.repeat(size > most, size)
        g = np.cumsum(np.r_[0, np.diff(2 * g + right) != 0])


def is_raw_integer_counts(X: np.ndarray | sp.spmatrix) -> bool:
    """Detect non-negative integer raw counts across all entries (no prefix bias, no max > 30 assay failure)."""
    if sp.issparse(X):
        if not getattr(X, "has_canonical_format", True):
            X = X.copy()
            X.sum_duplicates()
        vals = X.data
    else:
        vals = np.asarray(X).ravel()
    if len(vals) == 0 or not np.all(np.isfinite(vals)):
        return False
    min_val = float(np.min(vals))
    if min_val < 0.0:
        return False
    max_val = float(np.max(vals))
    if max_val < 2.0:
        return False
    if np.issubdtype(vals.dtype, np.integer):
        return True
    return bool(np.all(np.abs(vals - np.rint(vals)) <= 1e-6))





def is_binary_count_matrix(X: np.ndarray | sp.spmatrix) -> bool:
    """Detect non-constant binary {0, 1} incidence matrices (strictly disjoint from is_raw_integer_counts)."""
    n_rows, n_cols = X.shape
    if n_rows == 0 or n_cols == 0:
        return False
    if sp.issparse(X):
        if not getattr(X, "has_canonical_format", True):
            X = X.copy()
            X.sum_duplicates()
        vals = X.data
        if len(vals) == 0:
            return False
        if not np.all(np.isfinite(vals)):
            return False
        if not np.issubdtype(vals.dtype, np.bool_):
            if float(np.min(vals)) < 0.0:
                return False
            if np.issubdtype(vals.dtype, np.integer):
                if not np.all((vals == 0) | (vals == 1)):
                    return False
            else:
                if not np.all((np.abs(vals) <= 1e-6) | (np.abs(vals - 1.0) <= 1e-6)):
                    return False
        n_ones = int(np.sum(vals > 0.5))
        return 0 < n_ones < int(n_rows) * int(n_cols)
    arr = np.asarray(X)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return False
    if arr.dtype == np.bool_:
        n_ones = int(np.sum(arr))
        return 0 < n_ones < arr.size
    if float(np.min(arr)) < 0.0 or float(np.max(arr)) > 1.0 + 1e-6:
        return False
    if np.issubdtype(arr.dtype, np.integer):
        if not np.all((arr == 0) | (arr == 1)):
            return False
    else:
        if not np.all((np.abs(arr) <= 1e-6) | (np.abs(arr - 1.0) <= 1e-6)):
            return False
    n_ones = int(np.sum(arr > 0.5))
    return 0 < n_ones < arr.size


def fit_binary_cloglog_newton(
    B: np.ndarray | sp.spmatrix,
    max_iter: int = 35,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(nnz) alternating 1D Newton MLE for P(B_ij = 1) = 1 - exp(-lam_i * p_j), sum_j p_j = 1.

    Uses the identity d ell / d alpha_i = sum_{B_ij=1} eta/(1 - exp(-eta)) - lam_i (strictly O(nnz)),
    exact Taylor expansion for eta < 1e-4 (reducing identically to linear Poisson when lam_i * p_j << 1),
    and iterative peeling of empty/saturated rows and columns (saturated entries receive +inf -> q = 1).
    """
    N, G = B.shape
    if sp.issparse(B):
        Bc = B.tocsr(copy=False)
        nz = Bc.data > 0.5
        rows_all = np.repeat(np.arange(N, dtype=np.int64), np.diff(Bc.indptr))
        if np.all(nz):
            rows, cols = rows_all, Bc.indices.astype(np.int64, copy=False)
        else:
            rows, cols = rows_all[nz], Bc.indices[nz].astype(np.int64, copy=False)
    else:
        rows, cols = np.nonzero(np.asarray(B) > 0.5)
        rows = rows.astype(np.int64, copy=False)
        cols = cols.astype(np.int64, copy=False)

    lam = np.zeros(N, dtype=np.float64)
    p = np.zeros(G, dtype=np.float64)
    if len(rows) == 0:
        return lam, p

    D0 = np.bincount(rows, minlength=N)
    C0 = np.bincount(cols, minlength=G)
    in_r = D0 > 0
    in_c = C0 > 0
    for _ in range(16):
        nr = int(np.sum(in_r))
        nc = int(np.sum(in_c))
        if nr == 0 or nc == 0:
            break
        m_nz = in_r[rows] & in_c[cols]
        Di = np.bincount(rows[m_nz], minlength=N)
        Ci = np.bincount(cols[m_nz], minlength=G)
        new_r = in_r & (Di > 0) & (Di < nc)
        new_c = in_c & (Ci > 0) & (Ci < nr)
        if np.array_equal(new_r, in_r) and np.array_equal(new_c, in_c):
            break
        in_r, in_c = new_r, new_c

    sat_r = (D0 > 0) & (~in_r)
    sat_c = (C0 > 0) & (~in_c)
    lam[sat_r] = np.inf
    p[sat_c] = np.inf
    m_nz = in_r[rows] & in_c[cols]
    rr, cc = rows[m_nz], cols[m_nz]
    if len(rr) == 0:
        return lam, p

    ir = np.flatnonzero(in_r)
    ic = np.flatnonzero(in_c)
    Di = np.bincount(rr, minlength=N).astype(np.float64)
    Ci = np.bincount(cc, minlength=G).astype(np.float64)
    tot = max(float(np.sum(Di)), 1.0)
    a = np.zeros(N, dtype=np.float64)
    b = np.zeros(G, dtype=np.float64)
    a[ir] = np.log(Di[ir])
    b[ic] = np.log(Ci[ic] / tot)

    def _w_ewp(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sm = eta < 1e-4
        es = np.where(sm, eta, 0.0)
        el = np.where(sm, 1.0, eta)
        em = np.exp(-np.minimum(el, 700.0))
        q = -np.expm1(-np.minimum(el, 700.0))
        w = np.where(sm, 1.0 + 0.5 * es + (es * es) / 12.0, np.where(el > 40.0, el, el / np.maximum(q, 1e-30)))
        wp = np.where(el > 40.0, 1.0, (q - el * em) / np.maximum(q * q, 1e-30))
        ewp = np.where(sm, es * (0.5 + es / 6.0), el * wp)
        return w, ewp

    for _ in range(max_iter):
        lse_b = float(np.log(np.sum(np.exp(np.clip(b[ic], -40.0, 30.0)))))
        b[ic] -= lse_b
        a[ir] += lse_b

        eta = np.exp(np.clip(a[rr] + b[cc], -40.0, 30.0))
        w, ewp = _w_ewp(eta)
        lv = np.exp(np.clip(a[ir], -40.0, 30.0))
        ga = np.bincount(rr, weights=w, minlength=N)[ir] - lv
        ha = np.maximum(lv - np.bincount(rr, weights=ewp, minlength=N)[ir], 1e-12)
        da = np.clip(ga / ha, -2.0, 2.0)
        a[ir] += da

        sum_l = float(np.sum(np.exp(np.clip(a[ir], -40.0, 30.0))))
        eta = np.exp(np.clip(a[rr] + b[cc], -40.0, 30.0))
        w, ewp = _w_ewp(eta)
        pv = np.exp(np.clip(b[ic], -40.0, 30.0))
        psl = pv * sum_l
        gb = np.bincount(cc, weights=w, minlength=G)[ic] - psl
        hb = np.maximum(psl - np.bincount(cc, weights=ewp, minlength=G)[ic], 1e-12)
        db = np.clip(gb / hb, -2.0, 2.0)
        b[ic] += db
        if max(float(np.max(np.abs(da))), float(np.max(np.abs(db)))) < tol:
            break

    lse_b = float(np.log(np.sum(np.exp(np.clip(b[ic], -40.0, 30.0)))))
    b[ic] -= lse_b
    a[ir] += lse_b
    lam[ir] = np.exp(np.clip(a[ir], -40.0, 30.0))
    p[ic] = np.exp(np.clip(b[ic], -40.0, 30.0))
    return lam, p


def solve_binary_cloglog_rows(
    B: np.ndarray | sp.spmatrix,
    p_fixed: np.ndarray,
    max_iter: int = 20,
    tol: float = 1e-7,
) -> np.ndarray:
    """Zero-drift out-of-sample 1D Newton MLE for per-cell lambda_i given fixed gene rates p_fixed."""
    N = B.shape[0]
    pf = np.asarray(p_fixed, dtype=np.float64)
    in_c = np.isfinite(pf) & (pf > 0.0)
    sum_p = float(np.sum(pf[in_c]))
    lam = np.zeros(N, dtype=np.float64)
    if sum_p <= 1e-18 or N == 0:
        return lam
    nc = int(np.sum(in_c))
    if sp.issparse(B):
        Bc = B.tocsr(copy=False)
        nz = Bc.data > 0.5
        rows_all = np.repeat(np.arange(N, dtype=np.int64), np.diff(Bc.indptr))
        rows, cols = (rows_all, Bc.indices) if np.all(nz) else (rows_all[nz], Bc.indices[nz])
    else:
        rows, cols = np.nonzero(np.asarray(B) > 0.5)
    m_nz = in_c[cols]
    rr = rows[m_nz].astype(np.int64, copy=False)
    cc = cols[m_nz].astype(np.int64, copy=False)
    Di = np.bincount(rr, minlength=N)
    lam[Di >= nc] = np.inf
    in_r = (Di > 0) & (Di < nc)
    ir = np.flatnonzero(in_r)
    if len(ir) == 0:
        return lam
    mr = in_r[rr]
    rr, cc = rr[mr], cc[mr]
    a = np.zeros(N, dtype=np.float64)
    a[ir] = np.log(Di[ir].astype(np.float64) / sum_p)
    p_nz = pf[cc]
    for _ in range(max_iter):
        eta = np.exp(np.clip(a[rr], -40.0, 30.0)) * p_nz
        sm = eta < 1e-4
        es = np.where(sm, eta, 0.0)
        el = np.where(sm, 1.0, eta)
        em = np.exp(-np.minimum(el, 700.0))
        q = -np.expm1(-np.minimum(el, 700.0))
        w = np.where(sm, 1.0 + 0.5 * es + (es * es) / 12.0, np.where(el > 40.0, el, el / np.maximum(q, 1e-30)))
        wp = np.where(el > 40.0, 1.0, (q - el * em) / np.maximum(q * q, 1e-30))
        ewp = np.where(sm, es * (0.5 + es / 6.0), el * wp)
        lv = np.exp(np.clip(a[ir], -40.0, 30.0)) * sum_p
        ga = np.bincount(rr, weights=w, minlength=N)[ir] - lv
        ha = np.maximum(lv - np.bincount(rr, weights=ewp, minlength=N)[ir], 1e-12)
        da = np.clip(ga / ha, -2.0, 2.0)
        a[ir] += da
        if float(np.max(np.abs(da))) < tol:
            break
    lam[ir] = np.exp(np.clip(a[ir], -40.0, 30.0))
    return lam


def _fraction_in_box(residual: np.ndarray, denominator: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Test residual <= denominator * radius, including exact closed endpoints."""
    bound = denominator * radius
    hit = residual < bound
    for i in np.flatnonzero(residual == bound):
        r, d = float(residual[i]).as_integer_ratio()
        s, t = float(radius[i]).as_integer_ratio()
        hit[i] = r * t <= int(denominator[i]) * s * d
    return hit


def _count_multipliers(x: np.ndarray, b: np.ndarray, rows: np.ndarray, n: int) -> np.ndarray:
    """Minimum row multipliers certified by the ratios x +/- b (x >= 1; non-integer entries only).

    A reduced p/q inside [x - b, x + b] rules out every competing fraction a/m with m * e < 1,
    where e = |q*x - p| + q*b: the integer |q*a - m*p| is at most m * e < 1, so q divides every
    such m. Useful witnesses have q * e < 1 and hence |x - p/q| < 1/(2*q^2) (continued-fraction
    convergents). Accumulate strongest witnesses first; caller re-verifies every entry.
    """
    unit = 1 << np.finfo(np.float64).nmant
    hi = np.full(len(x), unit, dtype=np.int64)
    lo = ((x - np.floor(x)) * unit).astype(np.int64)
    old, q = np.zeros_like(lo), np.ones_like(lo)
    charge = np.full(len(x), np.inf)
    idx = np.flatnonzero(lo)
    while len(idx):
        a, rem = np.divmod(hi[idx], lo[idx])
        hi[idx], lo[idx] = lo[idx], rem
        old[idx], q[idx] = q[idx], old[idx] + a * q[idx]
        r, w, d = rem / unit, b[idx], q[idx]
        hit = _fraction_in_box(r, d, w)
        e = np.nextafter(r + np.nextafter(d * w, np.inf), np.inf)
        use = hit & (d * e < 1.0)
        charge[idx[use]] = e[use]
        idx = idx[(~hit) & ((d * w) * d < 1.0)]

    use = np.flatnonzero(np.isfinite(charge))
    use = use[np.lexsort((charge[use], rows[use]))]
    start = np.r_[0, np.cumsum(np.bincount(rows[use], minlength=n))]
    m = np.ones(n, dtype=np.int64)
    pos, stop = start[:-1].copy(), start[1:]
    active = np.flatnonzero(pos < stop)
    while len(active):
        j = use[pos[active]]
        seq = q[j] // np.gcd(m[active], q[j])
        keep = (m[active].astype(np.float64) * seq) * charge[j] < 1.0
        active = active[keep]
        m[active] *= seq[keep]
        pos[active] += 1
        active = active[pos[active] < stop[active]]
    return m


def _verify_count_ray(x: np.ndarray, b: np.ndarray, rows: np.ndarray, m: np.ndarray) -> np.ndarray | None:
    """Return all rounded counts only for a common primitive denominator and unambiguous integers."""
    scale = m[rows]
    if np.any(scale * b >= 0.5):
        return None
    unit = 1 << np.finfo(np.float64).nmant
    frac = ((x - np.floor(x)) * unit).astype(np.uint64)
    frac = ((frac * scale.astype(np.uint64)) & (unit - 1)) / unit
    if not np.all(_fraction_in_box(np.minimum(frac, 1.0 - frac), scale, b)):
        return None
    return np.rint(x * scale - frac) + (frac > 0.5)


def recover_exact_counts(
    X: np.ndarray | sp.spmatrix,
    log_base: float | None = None,
    error: np.ndarray | None = None,
) -> tuple[sp.csr_matrix | None, dict]:
    """Recover exact integer counts from log1p(scale_i * C_ij) or linear (scale_i * C_ij).

    Verifies every non-zero entry against a rounding bound derived directly from X.dtype's
    machine epsilon (4 * eps first-order error propagation through normalization, log1p, and cast).
    Rational reconstruction uses the first informative continued-fraction convergent of each ratio
    to the row's smallest nonzero entry, accepting a common row multiplier only when an integer
    determinant certifies it is minimal and every entry verifies. When log_base is omitted, tries
    natural log1p followed by linear per-cell scaling (maybe_recover_counts additionally checks log2 and log10).
    error: of every stored value how far off it may be, relative to it, if more was done to them than storing them.
    """

    Xc = X.tocsr(copy=True) if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
    if error is not None:                                                  # in the order of the values, whatever happens to that
        error = np.full(Xc.data.shape, float(error)) if np.ndim(error) == 0 else np.array(error, dtype=np.float64)      # a copy, for it is sorted
        if error.shape != Xc.data.shape:
            raise ValueError(f"error has shape {error.shape}, expected one number for each of {Xc.nnz} stored values.")
        off = sp.csr_matrix((error, Xc.indices.copy(), Xc.indptr.copy()), shape=Xc.shape)
        off.sort_indices()
        Xc.sort_indices()
        if not Xc.has_canonical_format:
            raise ValueError("X holds more than one value for a cell and a gene: with error given, sum them up first.")
        error = off.data[Xc.data != 0]
    Xc.sum_duplicates()
    Xc.eliminate_zeros()
    dt = Xc.dtype
    data = Xc.data.astype(np.float64, copy=False)
    if data.size == 0 or not np.all(np.isfinite(data)) or float(np.min(data)) < 0.0:
        return None, {"verified": False, "reason": "non_finite_or_negative"}
    if dt == np.float64 and float(np.max(data)) <= float(np.finfo(np.float32).max) and np.array_equal(data, data.astype(np.float32).astype(np.float64)):
        dt = np.dtype(np.float32)
    eps = float(np.finfo(dt).eps) if np.issubdtype(dt, np.floating) else float(np.finfo(np.float64).eps)

    times = 1.0 if error is None else np.maximum(np.asarray(error, dtype=np.float64) / eps, 1.0)

    N = Xc.shape[0]
    indptr = Xc.indptr
    row_nnz = np.diff(indptr)
    rows_of_nz = np.repeat(np.arange(N, dtype=np.int64), row_nnz)

    def _whole(y_arr: np.ndarray, rel_err_y: np.ndarray, rows: np.ndarray, n: int) -> tuple[np.ndarray | None, dict]:
        """Every value as a whole multiple, in the first n cells."""
        if float(np.min(y_arr)) <= 0.0 or not np.all(np.isfinite(y_arr)):
            return None, {"reason": "non_positive"}
        y_min_row = np.full(n, np.inf, dtype=np.float64)
        np.minimum.at(y_min_row, rows, y_arr)
        re_min_row = np.zeros(n, dtype=np.float64)
        is_min = y_arr <= y_min_row[rows] * (1.0 + 1e-12)
        np.maximum.at(re_min_row, rows[is_min], rel_err_y[is_min])
        c_est = y_arr / y_min_row[rows]
        if float(np.max(c_est)) > 1e7:
            return None, {"reason": "ratio_overflow"}
        bound_1 = 4.0 * eps * c_est * (rel_err_y + re_min_row[rows] + 2.0)
        if error is not None and np.any(bound_1 >= 0.5):                   # any number is as near to a whole one
            return None, {"reason": "ambiguous_bound"}
        c_rnd = np.rint(c_est)
        ok = (c_rnd >= 1.0) & (np.abs(c_est - c_rnd) <= np.maximum(bound_1, 4.0 * eps))
        if np.all(ok):
            return c_rnd, {"n_gcd_rows": 0}
        bad = ~ok
        bad_rows = np.unique(rows[bad])
        m = _count_multipliers(c_est[bad], np.maximum(bound_1[bad], 4.0 * eps), rows[bad], n)
        c_rnd = None if np.any(m[bad_rows] == 1) else _verify_count_ray(c_est, np.maximum(bound_1, 4.0 * eps), rows, m)
        return c_rnd, {"n_fail": int(np.sum(bad))} if c_rnd is None else {"n_gcd_rows": len(bad_rows)}

    def _try_y(y_arr: np.ndarray, rel_err_y: np.ndarray, mode_tag: str):
        few = min(64, N)                                                   # every cell is judged by itself, so values that are no counts are seen to be none on the first cells
        c_rnd = y_arr
        for n in dict.fromkeys((few, N)):
            some = slice(0, int(indptr[n]))
            if some.stop:
                c_rnd, found = _whole(y_arr[some], rel_err_y[some], rows_of_nz[some], n)
            if c_rnd is None:
                return None, {"verified": False, "mode": mode_tag, **found}
        n_gcd_rows = found["n_gcd_rows"]
        if float(np.max(c_rnd)) < 2.0:
            return None, {"verified": False, "mode": mode_tag, "reason": "binary_or_constant"}
        c_min_row = np.full(N, np.inf, dtype=np.float64)
        c_max_row = np.zeros(N, dtype=np.float64)
        np.minimum.at(c_min_row, rows_of_nz, c_rnd)
        np.maximum.at(c_max_row, rows_of_nz, c_rnd)
        n_ambig = int(np.sum((row_nnz > 0) & (c_min_row == c_max_row)))
        out_dtype = np.float32 if float(np.max(c_rnd)) <= float(1 << (np.finfo(np.float32).nmant + 1)) else np.float64
        C_rec = sp.csr_matrix((c_rnd.astype(out_dtype, copy=False), Xc.indices.copy(), Xc.indptr.copy()), shape=Xc.shape)
        return C_rec, {
            "verified": True,
            "mode": mode_tag,
            "n_gcd_rows": int(n_gcd_rows),
            "n_rows_scale_ambiguous": n_ambig,
        }

    def _try_base(tag: str, ln_b: float):
        if ln_b == 0.0:
            return _try_y(data, np.ones_like(data) * times, tag)
        xs = data * ln_b
        if float(np.max(xs)) > 50.0:
            return None, {"verified": False, "mode": tag, "reason": "overflow"}
        y1 = np.expm1(xs)
        re1 = (xs * np.exp(xs)) / np.maximum(y1, 1e-30)
        return _try_y(y1, re1 * times, tag)

    if log_base is not None:
        lb = float(log_base)
        if lb == 0.0:
            return _try_base("linear", 0.0)
        if lb < 0.0 or lb == 1.0 or not np.isfinite(lb):
            raise ValueError(f"log_base must be 0.0 (linear) or a finite base > 0 and != 1, got {log_base!r}")
        return _try_base("log1p", float(np.log(lb)))

    # Default log_base=None: natural log1p first, then linear per-cell scaling.
    C1, inf1 = _try_base("log1p", 1.0)
    if C1 is not None:
        return C1, inf1
    C2, inf2 = _try_base("linear", 0.0)
    if C2 is not None:
        return C2, inf2
    return None, {"verified": False, "log1p": inf1, "linear": inf2}


from scipy.special import gammaincc

try:
    import torch as _torch
    _HAS_TORCH = True
except Exception:
    _torch = None
    _HAS_TORCH = False


def _site_scales(coords: np.ndarray):
    """Physical spacing and void support using every distinct spatial site."""
    c = np.unique(np.asarray(coords, dtype=np.float64), axis=0)
    n, dim = c.shape
    if n > 1:
        # Order statistics only; no dense n-by-n distance matrix. The first
        # result is the point itself. 2d is the size of the axial stencil.
        ranks = (2, min(2 * dim + 1, n))
        from .solver import cores
        d = cKDTree(c).query(c, k=ranks, workers=cores())[0]
        h0 = max(float(np.median(d[:, 0])), 1e-12)
        r_char = max(float(np.percentile(d[:, 1], 95)), h0)
    else:
        # No physical length is identified on a one-site observation.
        h0 = r_char = 1.0
    L_omega = float(np.linalg.norm(np.ptp(c, axis=0)))
    max_m = max(2, int(np.floor(np.log2(max(L_omega / (4.0 * h0), 2.0)))))
    lams = h0 * np.exp2(np.arange(max_m + 1, dtype=np.float64))
    return h0, L_omega, lams, r_char


def canonical_spatial_scales(coords: np.ndarray, sample_for_h0: int | None = None, seed: int = 0):
    """Exact site-median nearest spacing, extent and dyadic scales.

    The two historical sampling arguments are accepted for compatibility.
    All distinct sites contribute, independently of ordering or seed.
    """
    del sample_for_h0, seed
    return _site_scales(coords)[:3]


def gcv_ridge_residual(W: np.ndarray, Y: np.ndarray, device: str = "cpu"):
    """Generalized Cross-Validation (GCV) ridge regression Y ~ [1, W] B via p x p Gram eigh."""
    N = W.shape[0]
    Y2 = Y[:, None].astype(np.float64) if Y.ndim == 1 else np.asarray(Y, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    col_sc = np.sqrt(np.mean(W_arr ** 2, axis=0))
    keep_c = col_sc > 1e-12
    if np.any(keep_c):
        Ws = W_arr[:, keep_c] / col_sc[keep_c][None, :]
        Wa = np.hstack([np.ones((N, 1), dtype=np.float64), Ws])
    else:
        Wa = np.ones((N, 1), dtype=np.float64)

    use_gpu = (
        device == "cuda"
        and N >= 30_000
        and _HAS_TORCH
        and _torch.cuda.is_available()
        and (N * Wa.shape[1] * 4 <= 1_000_000_000)
    )
    if use_gpu:
        Wa_t = _torch.from_numpy(np.ascontiguousarray(Wa, dtype=np.float32)).cuda()
        G_mat = (Wa_t.T @ Wa_t).to(_torch.float64).cpu().numpy()
        c_blk = max(16, min(Y2.shape[1], int(150_000_000 // max(N, 1))))
        WtY = np.empty((Wa.shape[1], Y2.shape[1]), dtype=np.float64)
        y_norm2 = np.empty(Y2.shape[1], dtype=np.float64)
        for j0 in range(0, Y2.shape[1], c_blk):
            j1 = min(Y2.shape[1], j0 + c_blk)
            Yb_t = _torch.from_numpy(np.ascontiguousarray(Y2[:, j0:j1], dtype=np.float32)).cuda()
            WtY[:, j0:j1] = (Wa_t.T @ Yb_t).to(_torch.float64).cpu().numpy()
            y_norm2[j0:j1] = _torch.sum(Yb_t * Yb_t, dim=0).to(_torch.float64).cpu().numpy()
            del Yb_t
    else:
        G_mat = Wa.T @ Wa
        WtY = Wa.T @ Y2
        y_norm2 = np.sum(Y2 ** 2, axis=0)

    s2, V = np.linalg.eigh(G_mat)
    s2_max = max(float(s2[-1]), 1e-12)
    pos = s2 > (s2_max * 1e-12)
    s2 = s2[pos]
    V = V[:, pos]
    s = np.sqrt(s2)

    VtWtY = V.T @ WtY
    UtY = VtWtY / s[:, None]
    UtY2 = UtY ** 2
    perp_norm2 = np.maximum(0.0, y_norm2 - np.sum(UtY2, axis=0))

    alphas = s2_max * np.logspace(-8, 1, 25)
    gcv_vals = np.empty((len(alphas), Y2.shape[1]), dtype=np.float64)
    for ai, a in enumerate(alphas):
        shrink = s2 / (s2 + a)
        df = float(np.sum(shrink))
        denom = max(1.0 - df / N, 1e-3) ** 2
        rss = perp_norm2 + np.sum(((1.0 - shrink)[:, None] ** 2) * UtY2, axis=0)
        gcv_vals[ai] = rss / denom

    best_idx = np.argmin(gcv_vals, axis=0)
    Beta = np.empty((Wa.shape[1], Y2.shape[1]), dtype=np.float64)
    for j in range(Y2.shape[1]):
        a = alphas[best_idx[j]]
        Beta[:, j] = V @ (VtWtY[:, j] / (s2 + a))

    if use_gpu:
        Y_hat = np.empty_like(Y2, dtype=np.float64)
        for j0 in range(0, Y2.shape[1], c_blk):
            j1 = min(Y2.shape[1], j0 + c_blk)
            Y_hat[:, j0:j1] = (Wa_t @ _torch.from_numpy(Beta[:, j0:j1].astype(np.float32)).cuda()).cpu().numpy().astype(np.float64)
        del Wa_t
    else:
        Y_hat = Wa @ Beta
    R = Y2 - Y_hat
    if Y.ndim == 1:
        return R[:, 0], Y_hat[:, 0]
    return R, Y_hat




def acat_combine(pvals: np.ndarray, weights: np.ndarray | None = None, axis: int = -1) -> np.ndarray:
    """Liu & Xie (2020) weighted Cauchy Combination Test with asymptotic small-p branch."""
    p = np.asarray(pvals, dtype=np.float64)
    p = np.clip(p, 1e-300, 1.0 - 1e-4)
    t_elem = np.where(p < 1e-15, 1.0 / (np.pi * p), np.tan((0.5 - p) * np.pi))
    if weights is None:
        t = np.mean(t_elem, axis=axis)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-15:
            return np.ones_like(np.mean(p, axis=axis))
        t = np.sum(w * t_elem, axis=axis) / w_sum
    out = np.where(t > 1e14, 1.0 / (np.pi * t), 0.5 - np.arctan(t) / np.pi)
    return np.clip(out, 1e-300, 1.0)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def fit_binary_iv_cloglog_chunk(
    B_blk: np.ndarray,
    lam: np.ndarray,
    p_blk: np.ndarray,
    z_sm: np.ndarray | None,
    tau_mult: float = 1.0,
    n_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Instrumental-Variable (2SLS) Monotone-Concave Cloglog depth-response curve:
      q_ij = 1 - exp(-exp(a_j + b_j * log(lam_i))),  with b_j in [0, 1].
    Uses razor-sharp cell-level lam_i as predictor and spatially smoothed z_sm as instrument
    (orthogonal to cell-level biological library size L_orig under depth nulls).
    Includes exact saturation guard for all-zero / all-one rows and columns (zero -inf / NaN).
    """
    N, gb = B_blk.shape
    Q_out = np.zeros((N, gb), dtype=np.float64)
    a_out = np.full(gb, -30.0, dtype=np.float64)
    b_out = np.ones(gb, dtype=np.float64)

    sat_r = ~np.isfinite(lam)
    sat_c = ~np.isfinite(p_blk)
    if np.any(sat_r):
        Q_out[sat_r, :] = 1.0
    if np.any(sat_c):
        Q_out[:, sat_c] = 1.0
        a_out[sat_c] = 6.0

    fin_r = np.isfinite(lam) & (lam > 0.0)
    fin_c = np.isfinite(p_blk) & (p_blk > 0.0)
    ir = np.flatnonzero(fin_r)
    ic = np.flatnonzero(fin_c)
    if len(ir) < 4 or len(ic) == 0:
        return Q_out, a_out, b_out

    lam_r = lam[ir]
    Br = (B_blk[np.ix_(ir, ic)] > 0.5).astype(np.float64)
    nr, nc = len(ir), len(ic)
    p_obs = np.mean(Br, axis=0)
    Q_act = np.where(p_obs[None, :] >= 1.0 - 1e-12, 1.0, 0.0) * np.ones((nr, nc), dtype=np.float64)
    ok_c = (p_obs > 1e-12) & (p_obs < 1.0 - 1e-12)
    if not np.any(ok_c):
        Q_out[np.ix_(ir, ic)] = Q_act
        a_out[ic[p_obs >= 1.0 - 1e-12]] = 6.0
        return Q_out, a_out, b_out

    idx_ok = np.flatnonzero(ok_c)
    Bo = Br[:, idx_ok]
    n_ok = len(idx_ok)

    lx = np.log(np.maximum(lam_r, 1e-12))
    lx_mean = float(np.mean(lx))
    lx_c = lx - lx_mean
    a = np.log(np.maximum(p_blk[ic[idx_ok]], 1e-12)) + lx_mean
    b = np.ones(n_ok, dtype=np.float64)

    if z_sm is not None:
        z_r = np.maximum(z_sm[ir], 1e-12)
        lz = np.log(z_r)
        lz_c = lz - float(np.mean(lz))
        cov_xz = float(np.mean(lx_c * lz_c))
        var_z = float(np.mean(lz_c * lz_c))
        if cov_xz > 1e-4 and var_z > 1e-4:
            tau_b = float(tau_mult) * max(float(np.var(lx_c)), 1e-4)
            for _ in range(n_iter):
                lin = np.clip(a[None, :] + lx_c[:, None] * b[None, :], -30.0, 6.0)
                e_lin = np.exp(lin)
                q = np.clip(-np.expm1(-e_lin), 1e-12, 1.0 - 1e-12)
                res = Bo - q
                dq = e_lin * (1.0 - q)
                f1 = np.sum(res, axis=0)
                f2 = np.sum(res * lz_c[:, None], axis=0) - tau_b * (b - 1.0)
                J11 = np.sum(dq, axis=0) + 1e-8
                J12 = np.sum(dq * lx_c[:, None], axis=0)
                J21 = np.sum(dq * lz_c[:, None], axis=0)
                J22 = np.sum(dq * (lx_c * lz_c)[:, None], axis=0) + tau_b
                det = J11 * J22 - J12 * J21
                safe_det = np.where(np.abs(det) > 1e-12, det, np.where(det >= 0.0, 1e-12, -1e-12))
                da = np.clip((J22 * f1 - J12 * f2) / safe_det, -1.5, 1.5)
                db = np.clip((-J21 * f1 + J11 * f2) / safe_det, -0.5, 0.5)
                a = np.clip(a + da, -30.0, 6.0)
                b = np.clip(b + db, 0.0, 1.0)
                if max(float(np.max(np.abs(da))), float(np.max(np.abs(db)))) < 1e-7:
                    break
            # Exact full-N mean matching on a_j with b_j frozen
            for _ in range(5):
                lin = np.clip(a[None, :] + lx_c[:, None] * b[None, :], -30.0, 6.0)
                e_lin = np.exp(lin)
                q = np.clip(-np.expm1(-e_lin), 1e-12, 1.0 - 1e-12)
                f1 = np.sum(Bo - q, axis=0)
                J11 = np.sum(e_lin * (1.0 - q), axis=0) + 1e-8
                a = np.clip(a + np.clip(f1 / J11, -1.5, 1.5), -30.0, 6.0)

    lin = np.clip(a[None, :] + lx_c[:, None] * b[None, :], -30.0, 6.0)
    Q_act[:, idx_ok] = np.clip(-np.expm1(-np.exp(lin)), 0.0, 1.0)
    Q_out[np.ix_(ir, ic)] = Q_act
    a_out[ic[idx_ok]] = a - b * lx_mean
    b_out[ic[idx_ok]] = b
    a_out[ic[p_obs >= 1.0 - 1e-12]] = 6.0
    return Q_out, a_out, b_out


def liu_tang_zhang_chi2_pvalues(
    Q: np.ndarray, mean: np.ndarray, variance: np.ndarray, third: np.ndarray, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """
    Tail of a quadratic form by a gamma law with its mean, variance and third cumulant (Liu, Tang & Zhang 2009): shape 4 / skewness^2, scale skewness x
    deviation / 2, moved to the mean. A shape under 1/2 (one square) means that a few pairs of cells decide: then the shape is 1/2 and the scale is kept, so that
    the tail falls as it should and the rest errs on the safe side.
    """
    Q, mean, variance, third = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (Q, mean, variance, third)))
    ok = (mean > 1e-15) & (variance > 1e-15) & (True if valid_mask is None else np.asarray(valid_mask, dtype=bool))
    out = np.ones(Q.shape)
    q, m, sd = np.maximum(Q[ok], 0.0), mean[ok], np.sqrt(variance[ok])
    skewness = np.maximum(third[ok] / sd ** 3, 2.0 * sd / m)                  # of a sum of squares at least 2 deviations / mean
    shape = np.maximum(4.0 / skewness ** 2, 0.5)
    out[ok] = np.clip(gammaincc(shape, np.maximum((q - m) / (0.5 * skewness * sd) + shape, 0.0)), 1e-300, 1.0)
    return out


def maybe_recover_counts(X: np.ndarray | sp.spmatrix) -> tuple[np.ndarray | sp.spmatrix, bool]:
    """Recover verified exact integer counts from log1p/log2/log10/linear normalized matrices.

    Mathematically equivalent to recover_exact_counts(X) across every row/column order and
    dense/sparse layout: validates finiteness/non-negativity on all values and uses a 512-row
    densest-row probe solely to fast-exit genuinely non-integer continuous inputs (never skipping
    on empty or binary_or_constant subsets). Returns (C_csr, True) only on verified recovery.
    """
    return recovered_counts(X)[:2]


def recovered_counts(X: np.ndarray | sp.spmatrix) -> tuple[np.ndarray | sp.spmatrix, bool, object | None]:
    """maybe_recover_counts(), also from values whose genes were scaled, centred or not (units.py); and what was done to the genes, None if nothing."""
    N = X.shape[0]
    if N == 0 or X.shape[1] == 0:
        return X, False, None
    vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return X, False, None
    if float(np.min(vals)) >= 0.0:
        C = _counts_of_cells(X)
        if C is not None:
            return C, True, None
    from .units import find_gene_units

    found = find_gene_units(X)
    return (X, False, None) if found is None else (found[0], True, found[1])


def _counts_of_cells(X: np.ndarray | sp.spmatrix) -> sp.csr_matrix | None:
    """Exact counts behind values that were divided by something for every cell, and of which a logarithm may have been taken."""
    N = X.shape[0]
    Xp = None
    if N > 512:
        if sp.issparse(X):
            Xc = X.tocsr(copy=True)
            Xc.sum_duplicates()
            Xc.eliminate_zeros()
            nnz_r = np.diff(Xc.indptr)
            nz = np.flatnonzero(nnz_r > 0)
            if len(nz) > 512:
                rsum = np.asarray(Xc[nz].sum(axis=1)).ravel()
                Xp = Xc[nz[np.lexsort((-rsum, -nnz_r[nz]))[:512]]]
        else:
            Xd = np.asarray(X)
            nnz_r = np.count_nonzero(Xd, axis=1)
            nz = np.flatnonzero(nnz_r > 0)
            if len(nz) > 512:
                rsum = Xd[nz].sum(axis=1)
                Xp = Xd[nz[np.lexsort((-rsum, -nnz_r[nz]))[:512]]]
    X = X.tocsr() if sp.issparse(X) else X
    for lb in (None, 2.0, 10.0):
        if Xp is not None:
            cp_r, p_info = recover_exact_counts(Xp, log_base=lb)
            ambig = (
                p_info.get("reason") in ("binary_or_constant", "non_finite_or_negative")
                or (isinstance(p_info.get("log1p"), dict) and p_info["log1p"].get("reason") == "binary_or_constant")
                or (lb is None and isinstance(p_info.get("linear"), dict) and p_info["linear"].get("reason") == "binary_or_constant")
            )
            if cp_r is None and not ambig:
                continue
        # a cell says by itself how it was scaled, so a few at a time will do, unless these are too few to say anything
        parts = [recover_exact_counts(X[b], log_base=lb) for b in blocks_of(N, 1 << 16)] if N > 1 << 16 else []
        if parts and all(part is not None for part, _ in parts) and len({info["mode"] for _, info in parts}) == 1:
            return sp.vstack([part for part, _ in parts], format="csr")
        c_rec, info = recover_exact_counts(X, log_base=lb)
        if c_rec is not None and info.get("verified", False):
            return c_rec
    return None
