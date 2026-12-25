"""
Mathematical canonicalization primitives for SOLSTICE (native 2D & 3D, zero tuning knobs).
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
import scipy.sparse as sp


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


def recover_exact_counts(
    X: np.ndarray | sp.spmatrix,
    log_base: float | None = None,
) -> tuple[sp.csr_matrix | None, dict]:
    """Recover exact integer counts from log1p(scale_i * C_ij) or linear (scale_i * C_ij).

    Verifies every non-zero entry against a rounding bound derived directly from X.dtype's
    machine epsilon (4 * eps first-order error propagation through normalization, log1p, and cast).
    For rows whose smallest count exceeds 1, searches small-integer multipliers up to the exact
    dtype discrimination ceiling (where the rounding bound on the row's largest entry reaches 0.5)
    using exact continued-fraction denominators in O(log m_max) time. Returns (C_csr, info) only
    when the entire matrix verifies and contains multi-level counts (max >= 2); otherwise (None, info).
    """
    from fractions import Fraction
    import math

    Xc = X.tocsr(copy=True) if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
    Xc.eliminate_zeros()
    dt = Xc.dtype
    eps = float(np.finfo(dt).eps) if np.issubdtype(dt, np.floating) else float(np.finfo(np.float64).eps)
    data = Xc.data.astype(np.float64, copy=False)
    if data.size == 0 or not np.all(np.isfinite(data)) or float(np.min(data)) < 0.0:
        return None, {"verified": False, "reason": "non_finite_or_negative"}

    N = Xc.shape[0]
    indptr = Xc.indptr
    row_nnz = np.diff(indptr)
    rows_of_nz = np.repeat(np.arange(N, dtype=np.int64), row_nnz)

    def _try_y(y_arr: np.ndarray, rel_err_y: np.ndarray, mode_tag: str):
        if float(np.min(y_arr)) <= 0.0 or not np.all(np.isfinite(y_arr)):
            return None, {"verified": False, "mode": mode_tag, "reason": "non_positive"}
        y_min_row = np.full(N, np.inf, dtype=np.float64)
        np.minimum.at(y_min_row, rows_of_nz, y_arr)
        re_min_row = np.zeros(N, dtype=np.float64)
        is_min = y_arr <= y_min_row[rows_of_nz] * (1.0 + 1e-12)
        np.maximum.at(re_min_row, rows_of_nz[is_min], rel_err_y[is_min])
        c_est = y_arr / y_min_row[rows_of_nz]
        if float(np.max(c_est)) > 1e7:
            return None, {"verified": False, "mode": mode_tag, "reason": "ratio_overflow"}
        bound_1 = 4.0 * eps * c_est * (rel_err_y + re_min_row[rows_of_nz] + 2.0)
        c_rnd = np.rint(c_est)
        ok = (c_rnd >= 1.0) & (np.abs(c_est - c_rnd) <= np.maximum(bound_1, 4.0 * eps))
        n_gcd_rows = 0
        if not np.all(ok):
            bad_rows = np.unique(rows_of_nz[~ok])
            for r_i in bad_rows:
                s0, s1 = int(indptr[r_i]), int(indptr[r_i + 1])
                ce_r = c_est[s0:s1]
                b1_r = bound_1[s0:s1]
                max_b1 = max(float(np.max(b1_r)), 4.0 * eps)
                # Exact dtype-derived discrimination ceiling: largest m where rounding bound stays < 0.5
                m_max = int(np.floor(0.5 / max_b1))
                if m_max < 2:
                    return None, {"verified": False, "mode": mode_tag, "reason": "exceeds_dtype_bound"}
                # Find minimal common integer multiplier <= m_max via exact continued-fraction denominators
                bad_loc = np.flatnonzero(~ok[s0:s1])
                m_cand = 1
                ok_row = True
                for j_loc in bad_loc:
                    d_j = Fraction(float(ce_r[j_loc])).limit_denominator(m_max).denominator
                    m_cand = math.lcm(m_cand, d_j)
                    if m_cand > m_max:
                        ok_row = False
                        break
                if (not ok_row) or m_cand < 2:
                    return None, {"verified": False, "mode": mode_tag, "n_fail": int(np.sum(~ok))}
                cm = ce_r * float(m_cand)
                cm_r = np.rint(cm)
                bm = np.maximum(float(m_cand) * b1_r, 4.0 * eps * float(m_cand))
                if not np.all((cm_r >= 1.0) & (bm < 0.5) & (np.abs(cm - cm_r) <= bm)):
                    return None, {"verified": False, "mode": mode_tag, "n_fail": int(np.sum(~ok))}
                c_rnd[s0:s1] = cm_r
                ok[s0:s1] = True
                n_gcd_rows += 1
        if float(np.max(c_rnd)) < 2.0:
            return None, {"verified": False, "mode": mode_tag, "reason": "binary_or_constant"}
        # Count rows whose positive counts are all identical (e.g., single-gene rows or [k, k, ...]),
        # where a shared per-row integer factor cannot be identified from row-normalized values alone.
        c_min_row = np.full(N, np.inf, dtype=np.float64)
        c_max_row = np.zeros(N, dtype=np.float64)
        np.minimum.at(c_min_row, rows_of_nz, c_rnd)
        np.maximum.at(c_max_row, rows_of_nz, c_rnd)
        n_ambig = int(np.sum((row_nnz > 0) & (c_min_row == c_max_row)))
        C_rec = sp.csr_matrix((c_rnd.astype(np.float32), Xc.indices.copy(), Xc.indptr.copy()), shape=Xc.shape)
        return C_rec, {
            "verified": True,
            "mode": mode_tag,
            "n_gcd_rows": int(n_gcd_rows),
            "n_rows_scale_ambiguous": n_ambig,
        }

    # Try 1: log1p(scale_i * C_ij) with declared base (default natural log e)
    ln_b = float(np.log(log_base)) if (log_base is not None and float(log_base) > 0.0) else 1.0
    xs = data * ln_b
    inf1: dict = {"verified": False, "mode": "log1p", "reason": "overflow"}
    if float(np.max(xs)) <= 50.0:
        y1 = np.expm1(xs)
        re1 = (xs * np.exp(xs)) / np.maximum(y1, 1e-30)
        C1, inf1 = _try_y(y1, re1, "log1p")
        if C1 is not None:
            return C1, inf1

    # Try 2: linear per-cell scaling (e.g., linear CP10k or size-factor normalized counts without log)
    C2, inf2 = _try_y(data, np.ones_like(data), "linear")
    if C2 is not None:
        return C2, inf2
    return None, {"verified": False, "log1p": inf1, "linear": inf2}


def eb_library_size(lib: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Exact zero-constant Poisson-Gamma Empirical-Bayes posterior mean library size.
    Under L_i | L_i* ~ Poisson(L_i*), excess variance tau^2 = max(0, Var(L) - E[L]) gives
    exact Bayes shrinkage weight w_L = tau^2 / Var(L). Returns (lib_eb, w_L, L_bar).
    """
    L = np.maximum(np.asarray(lib, dtype=np.float64), 0.0)
    L_bar = float(np.mean(L))
    if L_bar <= 1e-12:
        return np.ones_like(L), 0.0, 1.0
    v_L = float(np.var(L))
    w_L = max(0.0, v_L - L_bar) / max(v_L, 1e-12)
    return w_L * L + (1.0 - w_L) * L_bar, float(w_L), L_bar


from scipy.special import gammaincc, ndtr
from scipy.stats import chi2, norm, qmc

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
        d = cKDTree(c).query(c, k=ranks, workers=-1)[0]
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


def fit_kme_rff_lift(Z: np.ndarray, seed: int = 0, order: np.ndarray | None = None) -> dict:
    """Deterministic Characteristic Kernel Mean Embedding (Sobol QMC Fourier features) with median-distance bandwidth."""
    del seed
    N, r = Z.shape
    sub_n = min(N, 1024)
    if N > sub_n:
        pos = np.linspace(0, N - 1, sub_n, dtype=np.int64)
        idx = order[pos] if order is not None else pos
    else:
        idx = order if order is not None else np.arange(N)
    Zs = Z[idx]
    d2 = np.sum((Zs[:, None, :] - Zs[None, :, :]) ** 2, axis=2)
    triu = d2[np.triu_indices(sub_n, k=1)]
    sigma_Z = float(np.sqrt(max(float(np.median(triu)), 1e-8)))

    K_sub = np.exp(-0.5 * d2 / (sigma_Z ** 2))
    eig = np.maximum(np.linalg.eigvalsh(K_sub)[::-1], 0.0)
    eff_rank = int(np.searchsorted(np.cumsum(eig) / (np.sum(eig) + 1e-12), 0.95)) + 1
    M_pairs = int(np.clip(eff_rank, 16, 48))

    # Deterministic power-of-2 Sobol quasi-Monte Carlo sequence (zero RNG, zero seed drift, zero balance warnings)
    m_pow = int(np.ceil(np.log2(M_pairs + 1)))
    eng = qmc.Sobol(d=r + 1, scramble=False)
    pts = np.clip(eng.random_base2(m=m_pow)[1 : M_pairs + 1], 1e-6, 1.0 - 1e-6)
    W = (norm.ppf(pts[:, :r]).T) / sigma_Z
    b = pts[:, r] * (2.0 * np.pi)
    phi = transform_kme_rff(Z, {"W": W, "b": b, "sigma_Z": sigma_Z})
    return {"phi": phi, "W": W, "b": b, "sigma_Z": sigma_Z, "M": phi.shape[1]}


def transform_kme_rff(Z: np.ndarray, rff: dict) -> np.ndarray:
    W, b = rff["W"], rff["b"]
    proj = Z @ W + b[None, :]
    M_pairs = W.shape[1]
    return np.hstack([np.cos(proj), np.sin(proj)]) / np.sqrt(M_pairs)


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




def ols_orth_residual(W: np.ndarray, Y: np.ndarray, device: str = "cpu"):
    """Exact alpha=0 OLS orthogonal projection Y - W Beta via p x p Gram eigendecomposition (exact FWL)."""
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
        for j0 in range(0, Y2.shape[1], c_blk):
            j1 = min(Y2.shape[1], j0 + c_blk)
            Yb_t = _torch.from_numpy(np.ascontiguousarray(Y2[:, j0:j1], dtype=np.float32)).cuda()
            WtY[:, j0:j1] = (Wa_t.T @ Yb_t).to(_torch.float64).cpu().numpy()
            del Yb_t
    else:
        G_mat = Wa.T @ Wa
        WtY = Wa.T @ Y2

    s2, V = np.linalg.eigh(G_mat)
    s2_max = max(float(s2[-1]), 1e-12)
    pos = s2 > (s2_max * 1e-12)
    s2 = s2[pos]
    V = V[:, pos]
    Beta = V @ ((V.T @ WtY) / s2[:, None])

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


def satterthwaite_chi2_pvalue(Q: float, tr1: float, tr2_eff: float) -> float:
    """Satterthwaite-Welch generalized chi^2 tail probability (Var = 2 * tr2_eff)."""
    if tr1 <= 1e-15 or tr2_eff <= 1e-15:
        return 1.0
    a = tr2_eff / tr1
    df = (tr1 ** 2) / tr2_eff
    return float(chi2.sf(max(Q, 0.0) / max(a, 1e-15), df=max(df, 1e-3)))


def gkf_exact_metric_pvalue(
    z_max: float, L_top: float, measure: float, boundary_measure: float, ndim: int = 2, two_sided: bool = True
) -> float:
    """Smooth Expected-Euler-Characteristic (Adler-Taylor GKF) excursion probability in native 2D or 3D."""
    u = abs(float(z_max))
    L0 = 1.0
    if ndim == 3:
        L3 = max(float(L_top), 1.0)
        scale = (L3 / max(measure, 1e-12)) ** (1.0 / 3.0)
        L2 = 0.5 * boundary_measure * (scale ** 2)
        L1 = 2.0 * (L3 ** (1.0 / 3.0))
        p1 = (
            L0 * float(norm.sf(u))
            + (L1 / (2.0 * np.pi)) * np.exp(-0.5 * u * u)
            + (L2 / ((2.0 * np.pi) ** 1.5)) * u * np.exp(-0.5 * u * u)
            + (L3 / ((2.0 * np.pi) ** 2.0)) * max(u * u - 1.0, 0.0) * np.exp(-0.5 * u * u)
        )
    else:
        L2 = max(float(L_top), 1.0)
        L1 = 0.5 * boundary_measure * np.sqrt(L2 / max(measure, 1e-12))
        p1 = (
            L0 * float(norm.sf(u))
            + (L1 / (2.0 * np.pi)) * np.exp(-0.5 * u * u)
            + (L2 / ((2.0 * np.pi) ** 1.5)) * u * np.exp(-0.5 * u * u)
        )
    p = 2.0 * p1 if two_sided else p1
    return float(np.clip(p, 1e-300, 1.0 - 1e-4))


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


def gkf_exact_metric_pvalues_vec(
    z_max_arr: np.ndarray,
    L_top: float,
    measure: float,
    boundary_measure: float,
    ndim: int = 2,
    two_sided: bool = True,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized Expected-Euler-Characteristic (Adler-Taylor GKF) excursion probabilities in 2D or 3D."""
    u = np.abs(np.asarray(z_max_arr, dtype=np.float64))
    e_u = np.exp(-0.5 * u * u)
    sf_u = ndtr(-u)
    if ndim == 3:
        L3 = max(float(L_top), 1.0)
        scale = (L3 / max(measure, 1e-12)) ** (1.0 / 3.0)
        L2 = 0.5 * boundary_measure * (scale ** 2)
        L1 = 2.0 * (L3 ** (1.0 / 3.0))
        p1 = (
            sf_u
            + (L1 / (2.0 * np.pi)) * e_u
            + (L2 / ((2.0 * np.pi) ** 1.5)) * u * e_u
            + (L3 / ((2.0 * np.pi) ** 2.0)) * np.maximum(u * u - 1.0, 0.0) * e_u
        )
    else:
        L2 = max(float(L_top), 1.0)
        L1 = 0.5 * boundary_measure * np.sqrt(L2 / max(measure, 1e-12))
        p1 = (
            sf_u
            + (L1 / (2.0 * np.pi)) * e_u
            + (L2 / ((2.0 * np.pi) ** 1.5)) * u * e_u
        )
    p = 2.0 * p1 if two_sided else p1
    out = np.clip(p, 1e-300, 1.0 - 1e-4)
    if valid_mask is not None:
        out = np.where(np.asarray(valid_mask, dtype=bool), out, 1.0)
    return out

