"""
Mathematical canonicalization primitives for SOLSTICE v0.7.0 (native 2D & 3D, zero tuning knobs).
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


def is_raw_integer_counts(X: np.ndarray | sp.spmatrix) -> bool:
    """Detect non-negative integer raw counts across all entries (no prefix bias, no max > 30 assay failure)."""
    vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
    if len(vals) == 0:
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


from scipy.special import ndtr
from scipy.stats import chi2, norm, qmc

try:
    import torch as _torch
    _HAS_TORCH = True
except Exception:
    _torch = None
    _HAS_TORCH = False


def canonical_spatial_scales(coords: np.ndarray, sample_for_h0: int = 100_000, seed: int = 0):
    """Unit-invariant intrinsic d-D spacing h0, tissue diameter L_omega, and uncapped dyadic ladder l_m = 2^m h0.

    Computes exact median 1-NN spacing using full cKDTree queried on min(N, 100_000) uniform cells
    (eliminating heterogeneous-density patch variance above 200k cells).
    """
    c = np.asarray(coords, dtype=np.float64)
    N = c.shape[0]
    tree = cKDTree(c)
    if N > sample_for_h0:
        rng = np.random.default_rng(seed)
        ord_c = canonical_cell_order(c)
        sub = c[ord_c[rng.choice(N, sample_for_h0, replace=False)]]
        d1, _ = tree.query(sub, k=2, workers=-1)
    else:
        d1, _ = tree.query(c, k=2, workers=-1)
    h0 = max(float(np.median(d1[:, 1])), 1e-8)
    mins = c.min(axis=0)
    maxs = c.max(axis=0)
    L_omega = float(np.linalg.norm(maxs - mins))
    # Uncapped dyadic octave ladder up to natural tissue diameter L_omega / 4
    max_m = max(2, int(np.floor(np.log2(max(L_omega / (4.0 * h0), 2.0)))))
    lams = np.array([h0 * (2.0 ** m) for m in range(max_m + 1)], dtype=np.float64)
    return h0, L_omega, lams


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


def satterthwaite_chi2_pvalue(
    Q: float | np.ndarray, tr1: float | np.ndarray, tr2_eff: float | np.ndarray,
) -> float | np.ndarray:
    """Satterthwaite-Welch generalized chi^2 tail probability (Var = 2 * tr2_eff)."""
    if np.ndim(Q) == np.ndim(tr1) == np.ndim(tr2_eff) == 0:
        if tr1 <= 1e-15 or tr2_eff <= 1e-15:
            return 1.0
        a = tr2_eff / tr1
        df = (tr1 ** 2) / tr2_eff
        return float(chi2.sf(max(Q, 0.0) / max(a, 1e-15), df=max(df, 1e-3)))
    q, mean, variance = np.broadcast_arrays(
        np.asarray(Q, dtype=np.float64), np.asarray(tr1, dtype=np.float64),
        np.asarray(tr2_eff, dtype=np.float64),
    )
    result = np.ones(q.shape, dtype=np.float64)
    valid = ~((mean <= 1e-15) | (variance <= 1e-15))
    a = variance[valid] / mean[valid]
    df = (mean[valid] ** 2) / variance[valid]
    result[valid] = chi2.sf(np.maximum(q[valid], 0.0) / np.maximum(a, 1e-15),
                            df=np.maximum(df, 1e-3))
    return result


def gkf_exact_metric_pvalue(
    z_max: float | np.ndarray, L_top: float, measure: float, boundary_measure: float,
    ndim: int = 2, two_sided: bool = True,
) -> float | np.ndarray:
    """Smooth Expected-Euler-Characteristic (Adler-Taylor GKF) excursion probability in native 2D or 3D."""
    u = np.abs(np.asarray(z_max, dtype=np.float64))
    tail = ndtr(-u)
    envelope = np.exp(-0.5 * u * u)
    if ndim == 3:
        L3 = max(float(L_top), 1.0)
        scale = (L3 / max(measure, 1e-12)) ** (1.0 / 3.0)
        L2 = 0.5 * boundary_measure * (scale ** 2)
        L1 = 2.0 * (L3 ** (1.0 / 3.0))
        p1 = (
            tail
            + (L1 / (2.0 * np.pi)) * envelope
            + (L2 / ((2.0 * np.pi) ** 1.5)) * u * envelope
            + (L3 / ((2.0 * np.pi) ** 2.0)) * np.maximum(u * u - 1.0, 0.0) * envelope
        )
    else:
        L2 = max(float(L_top), 1.0)
        L1 = 0.5 * boundary_measure * np.sqrt(L2 / max(measure, 1e-12))
        p1 = (
            tail + (L1 / (2.0 * np.pi)) * envelope + (L2 / ((2.0 * np.pi) ** 1.5)) * u * envelope
        )
    p = 2.0 * p1 if two_sided else p1
    clipped = np.clip(p, 1e-300, 1.0 - 1e-4)
    return float(clipped) if clipped.ndim == 0 else clipped
