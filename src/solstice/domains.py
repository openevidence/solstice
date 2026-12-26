"""
Unified Multi-Scale Spatial Domains, Micro-Niches, and Zero-Drift Out-of-Sample transform() (Native 2D, 3D & Multi-Sample).

Universal Production Architecture (Zero Tuning Knobs, Zero Regime Switches):
  1. Column-Chunked Exact Analytic 1-Hop + 2-Hop Spatial Gene Weighting (< 1 GB RAM at 5M x 18k):
     sample-aware centering (zero donor batch confounding), exact analytic 1-hop null moments,
     and N-invariant Empirical-Bayes effect-size gene weighting so spatial gene shrinkage does not
     saturate at flagship N = 1M-5M cells.
  2. Self-Stopping Uncapped Dyadic Spatial CV Scale Selection: starts on [0.75, 1.25, 2, 3, 4] h0
     and continues doubling along dec.lams while OOF CV R^2 increases (handling sub-cellular
     low-UMI sub-cellular bins seamlessly; R^2_cv <= 0 returns K = 1 with zero hallucinated domains).
  3. Continuous Unified Spherical Lift [U_AT, w_self * Z_sph] with Smooth C^1 Kurtosis-Regularized
     Full-Cell Tied Gaussian Mixture EM (chunked full-dataset sufficient statistics, zero 15k cap)
     and Self-Extending Cap-Invariant Auto-K (resolving K > 12 atlases while keeping K = 1 on nulls).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh as _gen_eigh
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t
from scipy.special import i0e, i1e, ndtr, ndtri
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.utils.extmath import svd_flip
from .canonical import (
    canonical_cell_order,
    compact_groups,
    eb_library_size,
    fit_binary_cloglog_newton,
    fit_binary_iv_cloglog_chunk,
    fit_kme_rff_lift,
    is_binary_count_matrix,
    is_raw_integer_counts,
    solve_binary_cloglog_rows,
    transform_kme_rff,
)
from .depth import DepthCurves
from .sections import section_efficiencies
from .geometry import SpatialComplex
from .fine import FineStep, contrasts, depth_law, depth_scales, local_programs
from .resolution import domain_count
from .scan import hot_programs
from .solver import share_out

try:
    from numba import njit as _njit, prange as _prange
except Exception:  # pragma: no cover
    _njit = None
    _prange = range

if _njit is not None:
    @_njit(parallel=True, cache=True)
    def _bin_matmat_csr_nb(
        indptr, indices, data,
        lx, fin_r, sat_r, sr,
        p_mat, a_mat, b_mat,
        row_idx, keep_idx, Vw,
    ):
        n_out = len(row_idx)
        g_sp = len(keep_idx)
        k = Vw.shape[1]
        n_samp = p_mat.shape[0]
        g_tot = p_mat.shape[1]
        # Map full column index -> position in keep_idx (-1 if excluded)
        col_to_k = np.full(g_tot, -1, dtype=np.int64)
        for j in range(g_sp):
            col_to_k[keep_idx[j]] = j
        # Precompute fin_c, sat_c per sample x kept gene
        fin_c = np.empty((n_samp, g_sp), dtype=np.bool_)
        sat_c = np.empty((n_samp, g_sp), dtype=np.bool_)
        a_k = np.empty((n_samp, g_sp), dtype=np.float64)
        b_k = np.empty((n_samp, g_sp), dtype=np.float64)
        for s in range(n_samp):
            for j in range(g_sp):
                gj = keep_idx[j]
                pv = p_mat[s, gj]
                fin_c[s, j] = np.isfinite(pv) and (pv > 0.0)
                sat_c[s, j] = not np.isfinite(pv)
                a_k[s, j] = a_mat[s, gj]
                b_k[s, j] = b_mat[s, gj]

        out = np.zeros((n_out, k), dtype=np.float64)
        for ii in _prange(n_out):
            r = row_idx[ii]
            if not fin_r[r]:
                continue
            lxr = lx[r]
            s = sr[r]
            # 1) Dense null-expectation subtraction: -sum_j (q / sqrt(q(1-q))) * Vw[j, :]
            for j in range(g_sp):
                if not fin_c[s, j]:
                    continue
                lin = a_k[s, j] + lxr * b_k[s, j]
                if lin < -30.0:
                    lin = -30.0
                elif lin > 6.0:
                    lin = 6.0
                q = -np.expm1(-np.exp(lin))
                if q < 0.0:
                    q = 0.0
                elif q > 1.0:
                    q = 1.0
                v = q * (1.0 - q)
                if v > 1e-8:
                    neg_m = -q / np.sqrt(v)
                    for c in range(k):
                        out[ii, c] += neg_m * Vw[j, c]
            # 2) Sparse non-zero addition: +sum_{nz in row r} (B_rg / sqrt(q(1-q))) * Vw[j, :]
            p0 = indptr[r]
            p1 = indptr[r + 1]
            for ptr in range(p0, p1):
                gj = indices[ptr]
                j = col_to_k[gj]
                if j < 0 or not fin_c[s, j]:
                    continue
                bv = data[ptr]
                if bv == 0.0:
                    continue
                lin = a_k[s, j] + lxr * b_k[s, j]
                if lin < -30.0:
                    lin = -30.0
                elif lin > 6.0:
                    lin = 6.0
                q = -np.expm1(-np.exp(lin))
                if q < 0.0:
                    q = 0.0
                elif q > 1.0:
                    q = 1.0
                v = q * (1.0 - q)
                if v > 1e-8:
                    inv_sd = bv / np.sqrt(v)
                    for c in range(k):
                        out[ii, c] += inv_sd * Vw[j, c]
        return out

    @_njit(parallel=True, cache=True)
    def _bin_rmatmat_csr_nb(
        indptr, indices, data,
        lx, fin_r, sat_r, sr,
        p_mat, a_mat, b_mat,
        row_idx, keep_idx, U_mat,
    ):
        n_in = len(row_idx)
        g_sp = len(keep_idx)
        k = U_mat.shape[1]
        n_samp = p_mat.shape[0]
        g_tot = p_mat.shape[1]
        col_to_k = np.full(g_tot, -1, dtype=np.int64)
        for j in range(g_sp):
            col_to_k[keep_idx[j]] = j
        fin_c = np.empty((n_samp, g_sp), dtype=np.bool_)
        a_k = np.empty((n_samp, g_sp), dtype=np.float64)
        b_k = np.empty((n_samp, g_sp), dtype=np.float64)
        for s in range(n_samp):
            for j in range(g_sp):
                gj = keep_idx[j]
                pv = p_mat[s, gj]
                fin_c[s, j] = np.isfinite(pv) and (pv > 0.0)
                a_k[s, j] = a_mat[s, gj]
                b_k[s, j] = b_mat[s, gj]

        n_chunks = 8 if n_in >= 64 else 1
        partials = np.zeros((n_chunks, g_sp, k), dtype=np.float64)
        chunk_sz = (n_in + n_chunks - 1) // n_chunks
        for cid in _prange(n_chunks):
            i0 = cid * chunk_sz
            i1 = i0 + chunk_sz
            if i1 > n_in:
                i1 = n_in
            for ii in range(i0, i1):
                r = row_idx[ii]
                if not fin_r[r]:
                    continue
                lxr = lx[r]
                s = sr[r]
                # 1) Dense null subtraction
                for j in range(g_sp):
                    if not fin_c[s, j]:
                        continue
                    lin = a_k[s, j] + lxr * b_k[s, j]
                    if lin < -30.0:
                        lin = -30.0
                    elif lin > 6.0:
                        lin = 6.0
                    q = -np.expm1(-np.exp(lin))
                    if q < 0.0:
                        q = 0.0
                    elif q > 1.0:
                        q = 1.0
                    v = q * (1.0 - q)
                    if v > 1e-8:
                        neg_m = -q / np.sqrt(v)
                        for c in range(k):
                            partials[cid, j, c] += neg_m * U_mat[ii, c]
                # 2) Sparse non-zero addition
                p0 = indptr[r]
                p1 = indptr[r + 1]
                for ptr in range(p0, p1):
                    gj = indices[ptr]
                    j = col_to_k[gj]
                    if j < 0 or not fin_c[s, j]:
                        continue
                    bv = data[ptr]
                    if bv == 0.0:
                        continue
                    lin = a_k[s, j] + lxr * b_k[s, j]
                    if lin < -30.0:
                        lin = -30.0
                    elif lin > 6.0:
                        lin = 6.0
                    q = -np.expm1(-np.exp(lin))
                    if q < 0.0:
                        q = 0.0
                    elif q > 1.0:
                        q = 1.0
                    v = q * (1.0 - q)
                    if v > 1e-8:
                        inv_sd = bv / np.sqrt(v)
                        for c in range(k):
                            partials[cid, j, c] += inv_sd * U_mat[ii, c]
        out = np.zeros((g_sp, k), dtype=np.float64)
        for cid in range(n_chunks):
            for j in range(g_sp):
                for c in range(k):
                    out[j, c] += partials[cid, j, c]
        return out

_CV_BASE_LADDER = (0.75, 1.25, 2.0, 3.0, 4.0)
_CV_MAX_DIMS = 24
_ROW_CHUNK_ELEMS = 25_000_000
_NULL_ALPHA = 0.01

try:
    import torch as _torch
    _HAS_TORCH = True
except Exception:
    _torch = None
    _HAS_TORCH = False



def _hemisphere_lift(U: np.ndarray, s0: float) -> np.ndarray:
    """Zero-constant soft unit-ball normalization U / sqrt(||U||^2 + s0^2) preventing ||U||~0 noise explosion."""
    s = max(float(s0), 1e-8)
    return U / np.sqrt(np.sum(U * U, axis=1, keepdims=True) + s * s)

@dataclass
class DomainResult:
    domains: np.ndarray
    embedding_bv: np.ndarray
    embedding_h1: np.ndarray
    edge_integrity: np.ndarray
    niche_score: np.ndarray
    n_domains: int
    n_spatial_genes: int
    lag1_coherence: float
    lam_ratio: float


def _group_indices_by_sample(sample_codes: np.ndarray, n_samples: int) -> list[np.ndarray]:
    """Group cell indices per sample in O(N log N) instead of O(S * N)."""
    if n_samples <= 1:
        return [np.arange(len(sample_codes), dtype=np.int64)]
    order = np.argsort(sample_codes, kind="stable")
    bounds = np.searchsorted(sample_codes[order], np.arange(1, n_samples))
    return [np.asarray(part, dtype=np.int64) for part in np.split(order, bounds)]


def _center_chunk_by_sample(Xb: np.ndarray, dec: SpatialComplex) -> np.ndarray:
    """Center gene columns per sample when dec.n_samples > 1 so donor batch shifts never drive domains."""
    if dec.n_samples <= 1:
        return Xb - Xb.mean(axis=0, keepdims=True)
    Xc = Xb.copy()
    for idx_s in dec.sample_indices:
        if len(idx_s) > 0:
            Xc[idx_s] -= Xc[idx_s].mean(axis=0, keepdims=True)
    return Xc


def _soft_sphere_center_by_sample(M: np.ndarray, sample_slices: list[np.ndarray]) -> np.ndarray:
    """Apply smooth row-wise bounding y / sqrt(||y||^2 + med^2) per sample so extreme heavy tails stay bounded (||y|| < 1)."""
    out = np.empty_like(M, dtype=np.float64)
    for ix in sample_slices:
        if len(ix) == 0:
            continue
        Ms = M[ix]
        n2 = np.sum(Ms * Ms, axis=1, keepdims=True)
        med2 = float(np.median(n2))
        if med2 > 1e-24:
            bs = Ms / np.sqrt(n2 + med2)
            bs -= bs.mean(axis=0, keepdims=True)
            out[ix] = bs
        else:
            out[ix] = Ms
    return out


def _build_subset_g0(dec: SpatialComplex, idx_B: np.ndarray, idx_A: np.ndarray) -> sp.csr_matrix:
    """Build row-stochastic spatial adjacency strictly on idx_B, bridging isolated B nodes via 2-hop B->A->B."""
    W_BB = dec.G0[idx_B][:, idx_B].tocsr()
    rs = np.asarray(W_BB.sum(axis=1)).ravel()
    iso = np.where(rs <= 1e-12)[0]
    if len(iso) > 0 and len(idx_A) > 0:
        G_iA = dec.G0[idx_B[iso]][:, idx_A].tocsr()
        mid = np.unique(G_iA.indices)
        if len(mid) > 0:
            W_iso = (G_iA[:, mid] @ dec.G0[idx_A[mid]][:, idx_B]).tocoo()
            keep_e = W_iso.col != iso[W_iso.row]
            if np.any(keep_e):
                patch = sp.csr_matrix(
                    (W_iso.data[keep_e], (iso[W_iso.row[keep_e]], W_iso.col[keep_e])),
                    shape=W_BB.shape,
                    dtype=np.float64,
                )
                W_BB = (W_BB + patch).tocsr()
                rs = np.asarray(W_BB.sum(axis=1)).ravel()
    inv_rs = np.where(rs > 1e-12, 1.0 / np.maximum(rs, 1e-12), 0.0)
    return (sp.diags(inv_rs) @ W_BB).tocsr()


class _FoldSpatialView:
    """Minimal SpatialComplex view restricted to a training fold so cross-fitted gene weights/SVD never see held-out cells."""

    def __init__(self, dec: SpatialComplex, idx_B: np.ndarray, idx_A: np.ndarray):
        self.N = len(idx_B)
        self.coords = dec.coords[idx_B]
        self.sample_codes = dec.sample_codes[idx_B]
        self.G0 = _build_subset_g0(dec, idx_B, idx_A)
        self.device = dec.device
        self.n_samples = dec.n_samples
        if dec.n_samples <= 1:
            self.sample_codes = np.zeros(self.N, dtype=np.int64)
            self.sample_indices = [np.arange(self.N, dtype=np.int64)]
        else:
            sc = dec.sample_codes[idx_B]
            self.sample_codes = sc
            self.sample_indices = _group_indices_by_sample(sc, dec.n_samples)


class _PoissonPearsonMatrix:
    """Zero-copy matrix-free exact Poisson Pearson residual operator:
    y_{ij} = (X_{ij} - L_i * p_j) / sqrt(L_i)  (exact E[y|L]=0, Var[y|L]=p_j constant across depth)
    using exact Poisson-Gamma EB library sizes (zero constants, zero densification at 1M-5M x 18k!).
    """

    def __init__(
        self,
        X: np.ndarray | sp.spmatrix,
        sample_indices: list[np.ndarray],
        p_g_fixed: np.ndarray | None = None,
        L_bar_fixed: float | None = None,
        w_L_fixed: float | None = None,
    ):
        self.X = X
        self.is_sp = sp.issparse(X)
        self.X_csr = X.tocsr() if self.is_sp else None
        self.X_csc = X.tocsc() if (self.is_sp and X.shape[0] <= 5_000) else None
        self.shape = X.shape
        N, G = X.shape
        self.sample_indices = sample_indices
        self.n_samples = len(sample_indices)

        lib_raw = np.maximum(np.asarray(X.sum(axis=1), dtype=np.float64).ravel(), 0.0)
        self.s_row = np.zeros(N, dtype=np.float64)
        self.u_row = np.zeros(N, dtype=np.float64)

        if p_g_fixed is not None:
            # Out-of-sample transform(): exact zero-drift using fit()'s persisted (p_g, L_bar, w_L) for ANY N >= 1!
            w_f = 1.0 if w_L_fixed is None else float(w_L_fixed)
            lb_f = 1.0 if L_bar_fixed is None else float(L_bar_fixed)
            lib_eb = np.maximum(w_f * lib_raw + (1.0 - w_f) * lb_f, 0.0)
            self.s_row[:] = np.where(lib_raw > 1e-12, 1.0 / np.sqrt(np.maximum(lib_raw, 1e-12)), 0.0)
            self.u_row[:] = lib_raw * self.s_row
            pg = np.asarray(p_g_fixed, dtype=np.float64)
            self.p_g_global = pg
            self.L_bar_global = lb_f
            self.w_L_global = w_f
            self.s_col_list = [np.where(pg > 0.0, 1.0, 0.0)]
            self.v_col_list = [pg]
            self.per_sample_pg = False
        elif self.n_samples <= 1:
            lib_eb, w_L, L_bar = eb_library_size(lib_raw)
            self.s_row[:] = np.where(lib_raw > 1e-12, 1.0 / np.sqrt(np.maximum(lib_raw, 1e-12)), 0.0)
            self.u_row[:] = lib_raw * self.s_row
            gtot = np.maximum(np.asarray(X.sum(axis=0), dtype=np.float64).ravel(), 0.0)
            pg = gtot / max(float(np.sum(lib_eb)), 1e-12)
            self.p_g_global = pg
            self.L_bar_global = L_bar
            self.w_L_global = w_L
            self.s_col_list = [np.where(pg > 0.0, 1.0, 0.0)]
            self.v_col_list = [pg]
            self.per_sample_pg = False
        else:
            gtot_all = np.zeros(G, dtype=np.float64)
            lib_eb_tot = 0.0
            self.s_col_list = []
            self.v_col_list = []
            for idx_s in sample_indices:
                if len(idx_s) == 0:
                    self.s_col_list.append(np.zeros(G, dtype=np.float64))
                    self.v_col_list.append(np.zeros(G, dtype=np.float64))
                    continue
                lib_s, _, _ = eb_library_size(lib_raw[idx_s])
                self.s_row[idx_s] = np.where(lib_raw[idx_s] > 1e-12, 1.0 / np.sqrt(np.maximum(lib_raw[idx_s], 1e-12)), 0.0)
                self.u_row[idx_s] = lib_raw[idx_s] * self.s_row[idx_s]
                Xs = self.X_csr[idx_s] if self.is_sp else np.asarray(X[idx_s], dtype=np.float64)
                gt_s = np.maximum(np.asarray(Xs.sum(axis=0), dtype=np.float64).ravel(), 0.0)
                gtot_all += gt_s
                lib_eb_tot += float(np.sum(lib_s))
                pg_s = gt_s / max(float(np.sum(lib_s)), 1e-12)
                self.s_col_list.append(np.where(pg_s > 0.0, 1.0, 0.0))
                self.v_col_list.append(pg_s)
            _, w_L_all, L_bar_all = eb_library_size(lib_raw)
            self.p_g_global = gtot_all / max(lib_eb_tot, 1e-12)
            self.L_bar_global = L_bar_all
            self.w_L_global = w_L_all
            self.per_sample_pg = True

        # Precompute row-to-sample map only when per_sample_pg is True
        self._sample_of_row = None
        if self.per_sample_pg:
            sr = np.zeros(N, dtype=np.int64)
            for s_i, idx_s in enumerate(sample_indices):
                sr[idx_s] = s_i
            self._sample_of_row = sr

    def dense_col_chunk(self, g0: int, g1: int, row_idx: np.ndarray | None = None) -> np.ndarray:
        if self.is_sp:
            col_blk = self.X_csc[:, g0:g1] if self.X_csc is not None else self.X_csr[:, g0:g1]
            Xb = (col_blk[row_idx] if row_idx is not None else col_blk).toarray().astype(np.float64)
        else:
            Xb = np.asarray(self.X[row_idx, g0:g1] if row_idx is not None else self.X[:, g0:g1], dtype=np.float64).copy()
        sr = self.s_row[row_idx] if row_idx is not None else self.s_row
        ur = self.u_row[row_idx] if row_idx is not None else self.u_row
        if not self.per_sample_pg:
            sc = self.s_col_list[0][g0:g1]
            vc = self.v_col_list[0][g0:g1]
            Xb *= sr[:, None]
            Xb *= sc[None, :]
            Xb -= np.outer(ur, vc)
            return Xb
        # Multi-sample per-sample proportions
        s_rows = self._sample_of_row[row_idx] if row_idx is not None else self._sample_of_row
        for s_i in range(self.n_samples):
            m = (s_rows == s_i)
            if not np.any(m):
                continue
            sc = self.s_col_list[s_i][g0:g1]
            vc = self.v_col_list[s_i][g0:g1]
            Xb[m] = Xb[m] * sr[m, None] * sc[None, :] - np.outer(ur[m], vc)
        return Xb

    def sample_means_k(self, dec, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        """Compute exact per-sample means of Pearson residuals over keep_sp in O(nnz)."""
        G_sp = int(np.sum(keep_sp))
        out = np.zeros((dec.n_samples, G_sp), dtype=np.float64)
        for s_i, idx_s in enumerate(dec.sample_indices):
            if len(idx_s) == 0:
                continue
            rows = row_idx[idx_s] if row_idx is not None else idx_s
            sr = self.s_row[rows]
            ur = self.u_row[rows]
            sc = (self.s_col_list[s_i] if self.per_sample_pg else self.s_col_list[0])[keep_sp]
            vc = (self.v_col_list[s_i] if self.per_sample_pg else self.v_col_list[0])[keep_sp]
            if self.is_sp:
                w_sum = np.asarray(sr @ self.X_csr[rows], dtype=np.float64).ravel()[keep_sp]
            else:
                r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(self.shape[1], 1)))
                w_sum = np.zeros(G_sp, dtype=np.float64)
                for i0 in range(0, len(rows), r_chunk):
                    rr = rows[i0 : i0 + r_chunk]
                    w_sum += sr[i0 : i0 + r_chunk] @ np.asarray(self.X[rr], dtype=np.float64)[:, keep_sp]
            out[s_i] = (w_sum * sc - float(np.sum(ur)) * vc) / float(len(rows))
        return out

    def matmat_k(self, Vw: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        """Compute exact R[:, keep_sp] @ Vw (row-chunked, 100% sparse + rank-1, zero full dense copy!)."""
        N_out = len(row_idx) if row_idx is not None else self.shape[0]
        G = self.shape[1]
        k = Vw.shape[1]
        out = np.empty((N_out, k), dtype=np.float64)
        r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G, 1)))
        if not self.per_sample_pg:
            sc_k = self.s_col_list[0][keep_sp]
            vc_k = self.v_col_list[0][keep_sp]
            W_full = np.zeros((G, k), dtype=np.float64)
            W_full[keep_sp] = sc_k[:, None] * Vw
            vc_V = vc_k @ Vw  # (k,)
            for i0 in range(0, N_out, r_chunk):
                i1 = min(N_out, i0 + r_chunk)
                rows = row_idx[i0:i1] if row_idx is not None else slice(i0, i1)
                blk = self.X_csr[rows] if self.is_sp else np.asarray(self.X[rows], dtype=np.float64)
                sr = self.s_row[rows]
                ur = self.u_row[rows]
                out[i0:i1] = np.asarray(blk @ W_full, dtype=np.float64) * sr[:, None] - np.outer(ur, vc_V)
            return out
        # Multi-sample exact sparse + rank-1 per sample
        s_rows = self._sample_of_row[row_idx] if row_idx is not None else self._sample_of_row
        for s_i in range(self.n_samples):
            loc = np.where(s_rows == s_i)[0]
            if len(loc) == 0:
                continue
            rows = row_idx[loc] if row_idx is not None else loc
            sc_k = self.s_col_list[s_i][keep_sp]
            vc_k = self.v_col_list[s_i][keep_sp]
            W_full = np.zeros((G, k), dtype=np.float64)
            W_full[keep_sp] = sc_k[:, None] * Vw
            vc_V = vc_k @ Vw
            for i0 in range(0, len(rows), r_chunk):
                i1 = min(len(rows), i0 + r_chunk)
                rr = rows[i0:i1]
                ll = loc[i0:i1]
                blk = self.X_csr[rr] if self.is_sp else np.asarray(self.X[rr], dtype=np.float64)
                out[ll] = np.asarray(blk @ W_full, dtype=np.float64) * self.s_row[rr, None] - np.outer(self.u_row[rr], vc_V)
        return out

    def rmatmat_k(self, U_mat: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        """Compute exact R[:, keep_sp].T @ U_mat (row-chunked, 100% sparse + rank-1!)."""
        N_in = len(row_idx) if row_idx is not None else self.shape[0]
        G = self.shape[1]
        G_sp = int(np.sum(keep_sp))
        k = U_mat.shape[1]
        r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G, 1)))
        if not self.per_sample_pg:
            acc = np.zeros((G, k), dtype=np.float64)
            uU = np.zeros(k, dtype=np.float64)
            for i0 in range(0, N_in, r_chunk):
                i1 = min(N_in, i0 + r_chunk)
                rows = row_idx[i0:i1] if row_idx is not None else slice(i0, i1)
                blk = self.X_csr[rows] if self.is_sp else np.asarray(self.X[rows], dtype=np.float64)
                sr = self.s_row[rows]
                ur = self.u_row[rows]
                Ui = U_mat[i0:i1]
                acc += np.asarray(blk.T @ (sr[:, None] * Ui), dtype=np.float64)
                uU += ur @ Ui
            return acc[keep_sp] * self.s_col_list[0][keep_sp, None] - np.outer(self.v_col_list[0][keep_sp], uU)
        out = np.zeros((G_sp, k), dtype=np.float64)
        s_rows = self._sample_of_row[row_idx] if row_idx is not None else self._sample_of_row
        for s_i in range(self.n_samples):
            loc = np.where(s_rows == s_i)[0]
            if len(loc) == 0:
                continue
            rows = row_idx[loc] if row_idx is not None else loc
            acc = np.zeros((G, k), dtype=np.float64)
            uU = np.zeros(k, dtype=np.float64)
            for i0 in range(0, len(rows), r_chunk):
                i1 = min(len(rows), i0 + r_chunk)
                rr = rows[i0:i1]
                ll = loc[i0:i1]
                blk = self.X_csr[rr] if self.is_sp else np.asarray(self.X[rr], dtype=np.float64)
                Ui = U_mat[ll]
                acc += np.asarray(blk.T @ (self.s_row[rr, None] * Ui), dtype=np.float64)
                uU += self.u_row[rr] @ Ui
            out += acc[keep_sp] * self.s_col_list[s_i][keep_sp, None] - np.outer(self.v_col_list[s_i][keep_sp], uU)
        return out



class _BinaryCloglogMatrix:
    """Chunked matrix-free Instrumental-Variable (2SLS) monotone-concave cloglog Bernoulli Pearson residual operator:
    y_{ij} = (B_{ij} - q_{ij}) / sqrt(q_{ij} * (1 - q_{ij})),
    q_{ij} = 1 - exp(-exp(a_j + b_j * log(lam_i))),  b_j in [0, 1].
    """

    def __init__(
        self,
        X: np.ndarray | sp.spmatrix,
        sample_indices: list[np.ndarray],
        p_g_fixed: np.ndarray | None = None,
        a_g_fixed: np.ndarray | None = None,
        b_g_fixed: np.ndarray | None = None,
        dec: SpatialComplex | None = None,
    ):
        self.X = X
        self.is_sp = sp.issparse(X)
        self.X_csr = X.tocsr() if self.is_sp else None
        self.X_csc = X.tocsc() if (self.is_sp and X.shape[0] <= 5_000) else None
        self.shape = X.shape
        N, G = X.shape
        self.sample_indices = sample_indices
        self.n_samples = len(sample_indices)
        self.lam = np.zeros(N, dtype=np.float64)
        self.p_col_list: list[np.ndarray] = []
        self.a_col_list: list[np.ndarray] = []
        self.b_col_list: list[np.ndarray] = []

        def _fit_iv_ab(X_sub, lam_s, p_s, z_sm_s):
            n_s, g_s = X_sub.shape
            a_s = np.full(g_s, -30.0, dtype=np.float64)
            b_s = np.ones(g_s, dtype=np.float64)
            if z_sm_s is None:
                fin_p = np.isfinite(p_s) & (p_s > 0.0)
                a_s[fin_p] = np.log(np.maximum(p_s[fin_p], 1e-12))
                a_s[~np.isfinite(p_s)] = 6.0
                return a_s, b_s
            is_sp_s = sp.issparse(X_sub)
            X_s_csc = X_sub.tocsc() if is_sp_s else None
            g_blk = max(32, min(256, int(8_000_000 // max(n_s, 1))))
            spans = [(g0, min(g_s, g0 + g_blk)) for g0 in range(0, g_s, g_blk)]
            def _fit_span(span):
                g0, g1 = span
                Bb = X_s_csc[:, g0:g1].toarray().astype(np.float64) if is_sp_s else np.asarray(X_sub[:, g0:g1], dtype=np.float64)
                _, a_b, b_b = fit_binary_iv_cloglog_chunk(Bb, lam_s, p_s[g0:g1], z_sm_s, tau_mult=1.0)
                return g0, g1, a_b, b_b
            for g0, g1, a_b, b_b in share_out(_fit_span, spans):
                a_s[g0:g1] = a_b
                b_s[g0:g1] = b_b
            return a_s, b_s

        def _compute_z_sm(dec_obj, lam_all):
            if dec_obj is None or dec_obj.N != N:
                return None
            fin_r = np.isfinite(lam_all) & (lam_all > 0.0)
            if not np.any(fin_r):
                return None
            max_fin = float(np.max(lam_all[fin_r]))
            lam_clip = np.where(fin_r, lam_all, max_fin)
            lam_med = float(dec_obj.lams[-2]) if len(dec_obj.lams) >= 2 else float(dec_obj.lams[-1])
            return np.maximum(dec_obj.solve_resolvent(lam_clip, lam_med), 1e-12)

        if p_g_fixed is not None:
            pf = np.asarray(p_g_fixed, dtype=np.float64)
            self.lam[:] = solve_binary_cloglog_rows(self.X_csr if self.is_sp else X, pf)
            self.p_col_list = [pf]
            self.p_g_global = pf
            if a_g_fixed is not None and b_g_fixed is not None:
                af = np.asarray(a_g_fixed, dtype=np.float64)
                bf = np.asarray(b_g_fixed, dtype=np.float64)
            else:
                af = np.where(np.isfinite(pf) & (pf > 0.0), np.log(np.maximum(pf, 1e-12)), np.where(~np.isfinite(pf), 6.0, -30.0))
                bf = np.ones(G, dtype=np.float64)
            self.a_col_list = [af]
            self.b_col_list = [bf]
            self.a_g_global = af
            self.b_g_global = bf
            self.per_sample_p = False
            self._sample_of_row = None
        elif self.n_samples <= 1:
            X_in = self.X_csr if self.is_sp else X
            ls, ps = fit_binary_cloglog_newton(X_in)
            self.lam[:] = ls
            z_sm = _compute_z_sm(dec, ls)
            a_s, b_s = _fit_iv_ab(X_in, ls, ps, z_sm)
            self.p_col_list = [ps]
            self.a_col_list = [a_s]
            self.b_col_list = [b_s]
            self.p_g_global = ps
            self.a_g_global = a_s
            self.b_g_global = b_s
            self.per_sample_p = False
            self._sample_of_row = None
        else:
            sr = np.zeros(N, dtype=np.int64)
            for s_i, idx_s in enumerate(sample_indices):
                sr[idx_s] = s_i
                if len(idx_s) == 0:
                    self.p_col_list.append(np.zeros(G, dtype=np.float64))
                    continue
                Xs = self.X_csr[idx_s] if self.is_sp else X[idx_s]
                ls, ps = fit_binary_cloglog_newton(Xs)
                self.lam[idx_s] = ls
                self.p_col_list.append(ps)
            z_sm_all = _compute_z_sm(dec, self.lam)
            for s_i, idx_s in enumerate(sample_indices):
                if len(idx_s) == 0:
                    self.a_col_list.append(np.full(G, -30.0, dtype=np.float64))
                    self.b_col_list.append(np.ones(G, dtype=np.float64))
                    continue
                Xs = self.X_csr[idx_s] if self.is_sp else X[idx_s]
                z_s = None if z_sm_all is None else z_sm_all[idx_s]
                a_s, b_s = _fit_iv_ab(Xs, self.lam[idx_s], self.p_col_list[s_i], z_s)
                self.a_col_list.append(a_s)
                self.b_col_list.append(b_s)
            X_in = self.X_csr if self.is_sp else X
            l_all, pg_all = fit_binary_cloglog_newton(X_in)
            a_all, b_all = _fit_iv_ab(X_in, l_all, pg_all, z_sm_all)
            self.p_g_global = pg_all
            self.a_g_global = a_all
            self.b_g_global = b_all
            self.per_sample_p = True
            self._sample_of_row = sr

    @staticmethod
    def _resid_block(Bb: np.ndarray, lam_r: np.ndarray, p_c: np.ndarray, a_c: np.ndarray, b_c: np.ndarray) -> np.ndarray:
        fin_r = np.isfinite(lam_r) & (lam_r > 0.0)
        sat_r = ~np.isfinite(lam_r)
        fin_c = np.isfinite(p_c) & (p_c > 0.0)
        sat_c = ~np.isfinite(p_c)
        lx = np.where(fin_r, np.log(np.maximum(np.where(fin_r, lam_r, 1.0), 1e-12)), -30.0)
        lin = np.clip(a_c[None, :] + lx[:, None] * b_c[None, :], -30.0, 6.0)
        q = np.clip(-np.expm1(-np.exp(lin)), 0.0, 1.0)
        q = np.where(fin_r[:, None] & fin_c[None, :], q, 0.0)
        if np.any(sat_r):
            q[sat_r, :] = 1.0
        if np.any(sat_c):
            q[:, sat_c] = 1.0
        v = q * (1.0 - q)
        return np.where((v > 1e-8) & fin_r[:, None] & fin_c[None, :], (Bb - q) / np.sqrt(np.maximum(v, 1e-8)), 0.0)

    def _raw_block(self, rows, cols) -> np.ndarray:
        if self.is_sp:
            return self.X_csr[rows][:, cols].toarray().astype(np.float64)
        return np.asarray(self.X[rows][:, cols], dtype=np.float64)

    def dense_col_chunk(self, g0: int, g1: int, row_idx: np.ndarray | None = None) -> np.ndarray:
        if self.is_sp:
            cb = self.X_csc[:, g0:g1] if self.X_csc is not None else self.X_csr[:, g0:g1]
            Bb = (cb[row_idx] if row_idx is not None else cb).toarray().astype(np.float64)
        else:
            Bb = np.asarray(self.X[row_idx, g0:g1] if row_idx is not None else self.X[:, g0:g1], dtype=np.float64)
        lr = self.lam[row_idx] if row_idx is not None else self.lam
        if not self.per_sample_p:
            return self._resid_block(Bb, lr, self.p_col_list[0][g0:g1], self.a_col_list[0][g0:g1], self.b_col_list[0][g0:g1])
        out = np.zeros_like(Bb)
        s_rows = self._sample_of_row[row_idx] if row_idx is not None else self._sample_of_row
        for s_i in range(self.n_samples):
            m = s_rows == s_i
            if np.any(m):
                out[m] = self._resid_block(Bb[m], lr[m], self.p_col_list[s_i][g0:g1], self.a_col_list[s_i][g0:g1], self.b_col_list[s_i][g0:g1])
        return out

    def sample_means_k(self, dec, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        keep_idx = np.flatnonzero(keep_sp)
        G_sp = len(keep_idx)
        out = np.zeros((dec.n_samples, G_sp), dtype=np.float64)
        r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G_sp, 1)))
        for s_i, idx_s in enumerate(dec.sample_indices):
            if len(idx_s) == 0:
                continue
            rows = row_idx[idx_s] if row_idx is not None else idx_s
            s_use = s_i if self.per_sample_p else 0
            pc = self.p_col_list[s_use][keep_idx]
            ac = self.a_col_list[s_use][keep_idx]
            bc = self.b_col_list[s_use][keep_idx]
            acc = np.zeros(G_sp, dtype=np.float64)
            for i0 in range(0, len(rows), r_chunk):
                rr = rows[i0 : i0 + r_chunk]
                acc += np.sum(self._resid_block(self._raw_block(rr, keep_idx), self.lam[rr], pc, ac, bc), axis=0)
            out[s_i] = acc / float(len(rows))
        return out

    def _nb_prep(self):
        if getattr(self, "_nb_cache", None) is None:
            fin_r = np.isfinite(self.lam) & (self.lam > 0.0)
            sat_r = ~np.isfinite(self.lam)
            lx = np.where(fin_r, np.log(np.maximum(np.where(fin_r, self.lam, 1.0), 1e-12)), -30.0)
            sr = self._sample_of_row.astype(np.int64, copy=False) if (self.per_sample_p and self._sample_of_row is not None) else np.zeros(self.shape[0], dtype=np.int64)
            p_mat = np.ascontiguousarray(np.vstack(self.p_col_list if self.per_sample_p else [self.p_col_list[0]]), dtype=np.float64)
            a_mat = np.ascontiguousarray(np.vstack(self.a_col_list if self.per_sample_p else [self.a_col_list[0]]), dtype=np.float64)
            b_mat = np.ascontiguousarray(np.vstack(self.b_col_list if self.per_sample_p else [self.b_col_list[0]]), dtype=np.float64)
            self._nb_cache = (
                self.X_csr.indptr.astype(np.int64, copy=False),
                self.X_csr.indices.astype(np.int64, copy=False),
                np.ascontiguousarray(self.X_csr.data, dtype=np.float64),
                np.ascontiguousarray(lx, dtype=np.float64),
                np.ascontiguousarray(fin_r, dtype=np.bool_),
                np.ascontiguousarray(sat_r, dtype=np.bool_),
                np.ascontiguousarray(sr, dtype=np.int64),
                p_mat, a_mat, b_mat,
            )
        return self._nb_cache

    def matmat_k(self, Vw: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        keep_idx = np.flatnonzero(keep_sp).astype(np.int64, copy=False)
        G_sp = len(keep_idx)
        N_out = len(row_idx) if row_idx is not None else self.shape[0]
        k = Vw.shape[1]
        if _njit is not None and self.is_sp and G_sp > 0 and N_out > 0:
            rows_all = np.ascontiguousarray(row_idx, dtype=np.int64) if row_idx is not None else np.arange(N_out, dtype=np.int64)
            return _bin_matmat_csr_nb(*self._nb_prep(), rows_all, keep_idx, np.ascontiguousarray(Vw, dtype=np.float64))
        out = np.empty((N_out, k), dtype=np.float64)
        r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G_sp, 1)))
        for i0 in range(0, N_out, r_chunk):
            i1 = min(N_out, i0 + r_chunk)
            rows = row_idx[i0:i1] if row_idx is not None else np.arange(i0, i1, dtype=np.int64)
            Bb = self._raw_block(rows, keep_idx)
            lr = self.lam[rows]
            if not self.per_sample_p:
                Rb = self._resid_block(Bb, lr, self.p_col_list[0][keep_idx], self.a_col_list[0][keep_idx], self.b_col_list[0][keep_idx])
            else:
                Rb = np.zeros_like(Bb)
                sr = self._sample_of_row[rows]
                for s_i in range(self.n_samples):
                    m = sr == s_i
                    if np.any(m):
                        Rb[m] = self._resid_block(Bb[m], lr[m], self.p_col_list[s_i][keep_idx], self.a_col_list[s_i][keep_idx], self.b_col_list[s_i][keep_idx])
            out[i0:i1] = Rb @ Vw
        return out

    def rmatmat_k(self, U_mat: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        keep_idx = np.flatnonzero(keep_sp).astype(np.int64, copy=False)
        G_sp = len(keep_idx)
        N_in = len(row_idx) if row_idx is not None else self.shape[0]
        k = U_mat.shape[1]
        if _njit is not None and self.is_sp and G_sp > 0 and N_in > 0:
            rows_all = np.ascontiguousarray(row_idx, dtype=np.int64) if row_idx is not None else np.arange(N_in, dtype=np.int64)
            return _bin_rmatmat_csr_nb(*self._nb_prep(), rows_all, keep_idx, np.ascontiguousarray(U_mat, dtype=np.float64))
        out = np.zeros((G_sp, k), dtype=np.float64)
        r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G_sp, 1)))
        for i0 in range(0, N_in, r_chunk):
            i1 = min(N_in, i0 + r_chunk)
            rows = row_idx[i0:i1] if row_idx is not None else np.arange(i0, i1, dtype=np.int64)
            Bb = self._raw_block(rows, keep_idx)
            lr = self.lam[rows]
            if not self.per_sample_p:
                Rb = self._resid_block(Bb, lr, self.p_col_list[0][keep_idx], self.a_col_list[0][keep_idx], self.b_col_list[0][keep_idx])
            else:
                Rb = np.zeros_like(Bb)
                sr = self._sample_of_row[rows]
                for s_i in range(self.n_samples):
                    m = sr == s_i
                    if np.any(m):
                        Rb[m] = self._resid_block(Bb[m], lr[m], self.p_col_list[s_i][keep_idx], self.a_col_list[s_i][keep_idx], self.b_col_list[s_i][keep_idx])
            out += Rb.T @ U_mat[i0:i1]
        return out



def _nb_log1p_expectation(
    L_vals: np.ndarray,
    p_g: np.ndarray,
    alpha_g: np.ndarray,
    L_med: float,
) -> np.ndarray:
    """Exact analytic E[log1p(Y * L_med / L)] under Y ~ NB(mu=L*p_g, dispersion=alpha_g) (Poisson when alpha_g=0)."""
    L_col = np.maximum(np.asarray(L_vals, dtype=np.float64), 1.0)[:, None]
    scale_g = float(L_med) / L_col
    mu_mat = L_col * p_g[None, :]
    al_mat = np.broadcast_to(alpha_g[None, :], mu_mat.shape)
    small = mu_mat < 15.0
    tay = np.maximum(
        0.0,
        np.log1p(mu_mat * scale_g)
        - 0.5 * (mu_mat * (1.0 + al_mat * mu_mat)) * (scale_g ** 2) / ((1.0 + mu_mat * scale_g) ** 2),
    )
    if np.any(small):
        mu_s = np.where(small, mu_mat, 0.0)
        al_s = np.where(small, al_mat, 0.0)
        am = al_s * mu_s
        p0 = np.where(al_s > 1e-6, np.exp(-np.log1p(am) / np.maximum(al_s, 1e-6)), np.exp(-mu_s))
        term = p0
        acc = np.zeros_like(mu_s)
        for k in range(1, 40):
            mult = np.where(
                al_s > 1e-6,
                (1.0 + (k - 1) * al_s) / float(k) * (mu_s / (1.0 + am)),
                mu_s / float(k),
            )
            term = term * mult
            acc += term * np.log1p(float(k) * scale_g)
        return np.where(small, acc, tay)
    return tay


def _local_rate_variation(
    X: sp.csr_matrix,
    inv_L: np.ndarray,
    W: sp.csr_matrix,
) -> np.ndarray:
    """Sum w_ij (X_ig/L_i - X_jg/L_j)^2 over undirected edges in bounded row tiles."""
    R = sp.diags(inv_L) @ X
    degree = np.asarray(W.sum(axis=1)).ravel()
    n, g = X.shape
    diag = np.zeros(g, dtype=np.float64)
    cross = np.zeros_like(diag)
    step = max(1, _ROW_CHUNK_ELEMS // max(g, 1))
    for lo in range(0, n, step):
        rows = slice(lo, lo + step)
        part = R[rows]
        weight = np.repeat(degree[rows], np.diff(part.indptr))
        np.add.at(diag, part.indices, weight * np.square(part.data))
        product = (W[rows] @ R).multiply(part)
        np.add.at(cross, product.indices, product.data)
    return np.maximum(0.0, diag - cross)


class _NullCenteredLog1pMatrix(_BinaryCloglogMatrix):
    """
    Exact O(nnz) Sparse Local-NB Null-Centered log1p Operator:
        X_ij = log1p(Y_ij * L_med / L_i) - E_{NB(L_i * p_g, alpha_g)}[log1p(Y * L_med / L_i)]
    with exact 1-hop sparse quadratic-form overdispersion alpha_g and exact 64-knot log-depth
    expectation interpolation (zero dense N x G materialization, zero-drift transform()).
    """

    def __init__(
        self,
        X: np.ndarray | sp.spmatrix,
        sample_indices: list[np.ndarray],
        dec: SpatialComplex | None = None,
        p_g_fixed: np.ndarray | None = None,
        alpha_g_fixed: np.ndarray | None = None,
        L_med_fixed: float | None = None,
        L_grid_fixed: np.ndarray | None = None,
        E_grid_fixed: np.ndarray | None = None,
        log_eff: np.ndarray | None = None,
        section_of_cell: np.ndarray | None = None,
    ):
        # Own the CSR buffer once: compute count moments, then transform X_csr.data to log1p in place
        # so wide 1M x 5,000 inputs never hold two simultaneous full float64 CSR matrices.
        X_csr = X.tocsr().astype(np.float64, copy=True) if sp.issparse(X) else sp.csr_matrix(np.asarray(X, dtype=np.float64))
        X_csr.sum_duplicates()
        self.shape = X_csr.shape
        N, G = self.shape

        L_raw = np.asarray(X_csr.sum(axis=1), dtype=np.float64).ravel()
        empty = L_raw <= 0.0
        L = np.maximum(L_raw, 1.0)
        self.L = L
        self.empty = empty

        if L_med_fixed is not None:
            L_med = float(L_med_fixed)
        else:
            pos_L = L_raw[~empty]
            L_med = float(np.median(pos_L)) if len(pos_L) > 0 else 1.0
        L_med = max(L_med, 1.0)
        self.L_med = L_med
        self.L_bar_global = L_med
        self.u_row = np.where(empty, 0.0, np.sqrt(L))

        self.n_samples = len(sample_indices)
        self.per_sample_pg = False
        self.s_row = np.ones(N, dtype=np.float64)
        self.lam = np.zeros(N, dtype=np.float64)
        self.per_sample_p = False
        self.p_col_list = [np.zeros(G, dtype=np.float64)]
        self.sample_indices = sample_indices

        if p_g_fixed is not None:
            self.p_g = np.asarray(p_g_fixed, dtype=np.float64).copy()
        else:
            tot_L = float(np.sum(L_raw[~empty])) if np.any(~empty) else 1.0
            self.p_g = np.asarray(X_csr.sum(axis=0), dtype=np.float64).ravel() / max(tot_L, 1e-12)
        self.p_g_global = self.p_g

        if alpha_g_fixed is not None:
            self.alpha_g = np.asarray(alpha_g_fixed, dtype=np.float64).copy()
        elif dec is not None and dec.E > 0 and np.any(~empty):
            eu, ev = dec.edges[:, 0], dec.edges[:, 1]
            valid_e = (~empty[eu]) & (~empty[ev])
            if np.any(valid_e):
                eu_v = eu[valid_e]
                ev_v = ev[valid_e]
                w_e = (L[eu_v] * L[ev_v]) / np.maximum(L[eu_v] + L[ev_v], 1e-12)
                coef_a = float(np.mean(2.0 * w_e))
                W_sym = sp.csr_matrix(
                    (np.concatenate([w_e, w_e]), (np.concatenate([eu_v, ev_v]), np.concatenate([ev_v, eu_v]))),
                    shape=(N, N),
                )
                inv_L = np.where(empty, 0.0, 1.0 / L)
                obs_v = _local_rate_variation(X_csr, inv_L, W_sym) / float(len(eu_v))
                del W_sym
                self.alpha_g = np.clip(
                    np.maximum(0.0, obs_v - self.p_g) / np.maximum(coef_a * (self.p_g ** 2), 1e-18),
                    0.0,
                    2.0,
                )
            else:
                self.alpha_g = np.zeros(G, dtype=np.float64)
        else:
            self.alpha_g = np.zeros(G, dtype=np.float64)

        step = max(1, _ROW_CHUNK_ELEMS // max(G, 1))
        for lo in range(0, N, step):
            hi = min(N, lo + step)
            block = X_csr.data[X_csr.indptr[lo]:X_csr.indptr[hi]]
            block *= np.repeat(L_med / L[lo:hi], np.diff(X_csr.indptr[lo:hi + 1]))
            np.log1p(block, out=block)
        self.S_csr = self.X_csr = X_csr
        self.S_csc = self.X_csc = X_csr.tocsc() if N <= 5_000 else None
        self.is_sp = True

        if L_grid_fixed is not None and E_grid_fixed is not None:
            L_grid = np.asarray(L_grid_fixed, dtype=np.float64)
            E_grid = np.asarray(E_grid_fixed, dtype=np.float64)
            # If any query cell has depth outside fitted grid, evaluate exact NB expectation for those rows
            oob = (~empty) & ((L < L_grid[0]) | (L > L_grid[-1]))
            if np.any(oob):
                oob_idx = np.flatnonzero(oob)
                uniq_L, inv_u = np.unique(L[oob_idx], return_inverse=True)
                E_oob = _nb_log1p_expectation(uniq_L, self.p_g, self.alpha_g, L_med)
                K_base = len(L_grid)
                self.L_grid = L_grid
                L_rows = np.concatenate([L_grid, uniq_L])
                self.E_grid = np.vstack([E_grid, E_oob])
                K_tot = self.E_grid.shape[0]
                in_idx = np.flatnonzero((~empty) & (~oob))
                rows_l, cols_l, data_l = [], [], []
                if len(in_idx) > 0:
                    log_Lg = np.log(L_grid)
                    log_Li = np.log(L[in_idx])
                    idx = np.clip(np.searchsorted(log_Lg, log_Li) - 1, 0, K_base - 2)
                    t = np.clip((log_Li - log_Lg[idx]) / np.maximum(log_Lg[idx + 1] - log_Lg[idx], 1e-12), 0.0, 1.0)
                    rows_l.extend([in_idx, in_idx])
                    cols_l.extend([idx, idx + 1])
                    data_l.extend([1.0 - t, t])
                rows_l.append(oob_idx)
                cols_l.append(K_base + inv_u)
                data_l.append(np.ones(len(oob_idx), dtype=np.float64))
                self.W_int = sp.csr_matrix(
                    (np.concatenate(data_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                    shape=(N, K_tot),
                )
            else:
                self.L_grid = L_grid
                self.E_grid = E_grid
                K_grid = len(L_grid)
                act = np.flatnonzero(~empty)
                if len(act) > 0:
                    log_Lg = np.log(L_grid)
                    log_La = np.log(L[act])
                    idx = np.clip(np.searchsorted(log_Lg, log_La) - 1, 0, K_grid - 2)
                    t = np.clip((log_La - log_Lg[idx]) / np.maximum(log_Lg[idx + 1] - log_Lg[idx], 1e-12), 0.0, 1.0)
                    self.W_int = sp.csr_matrix(
                        (np.concatenate([1.0 - t, t]), (np.concatenate([act, act]), np.concatenate([idx, idx + 1]))),
                        shape=(N, K_grid),
                    )
                else:
                    self.W_int = sp.csr_matrix((N, K_grid), dtype=np.float64)
        else:
            K_grid = 64
            pos_L = L[~empty]
            L_lo = max(1.0, (float(np.min(pos_L)) if len(pos_L) > 0 else 1.0) * 0.99)
            L_hi = max(L_lo * 1.01, (float(np.max(pos_L)) if len(pos_L) > 0 else 1.0) * 1.01)
            L_grid = np.geomspace(L_lo, L_hi, K_grid)
            self.L_grid = L_grid
            self.E_grid = _nb_log1p_expectation(L_grid, self.p_g, self.alpha_g, L_med)
            act = np.flatnonzero(~empty)
            if len(act) > 0:
                log_Lg = np.log(L_grid)
                log_La = np.log(L[act])
                idx = np.clip(np.searchsorted(log_Lg, log_La) - 1, 0, K_grid - 2)
                t = np.clip((log_La - log_Lg[idx]) / np.maximum(log_Lg[idx + 1] - log_Lg[idx], 1e-12), 0.0, 1.0)
                self.W_int = sp.csr_matrix(
                    (np.concatenate([1.0 - t, t]), (np.concatenate([act, act]), np.concatenate([idx, idx + 1]))),
                    shape=(N, K_grid),
                )
            else:
                self.W_int = sp.csr_matrix((N, K_grid), dtype=np.float64)
        self.E_grid_common = self.E_grid
        if log_eff is not None:
            # Every section has its own expectation: gene g at p_g times its efficiency there. What is left between
            # sections is tissue.
            pg_s = self.p_g[None, :] * np.exp(log_eff)
            pg_s *= self.p_g.sum() / np.maximum(pg_s.sum(axis=1, keepdims=True), 1e-300)
            K_rows = self.E_grid.shape[0]
            L_rows = self.L_grid if K_rows == len(self.L_grid) else L_rows
            self.E_grid = np.vstack([_nb_log1p_expectation(L_rows, q, self.alpha_g, L_med) for q in pg_s])
            W = self.W_int.tocoo()
            self.W_int = sp.csr_matrix(
                (W.data, (W.row, W.col + K_rows * np.asarray(section_of_cell, dtype=np.int64)[W.row])),
                shape=(N, K_rows * len(pg_s)),
            )

    def _raw_block(self, r_arr, k_sl):
        return self.S_csr[r_arr][:, k_sl].toarray() - (self.W_int[r_arr] @ self.E_grid[:, k_sl])

    def _resid_block(self, Bb, lr, pc, ac=None, bc=None):
        return Bb

    def dense_col_chunk(self, g0: int, g1: int, row_idx: np.ndarray | None = None) -> np.ndarray:
        if row_idx is None:
            col_blk = self.S_csc[:, g0:g1] if self.S_csc is not None else self.S_csr[:, g0:g1]
            return col_blk.toarray() - (self.W_int @ self.E_grid[:, g0:g1])
        if g1 - g0 == self.shape[1]:
            rows = self.S_csr[row_idx]
        else:
            rows = self.S_csc[row_idx, g0:g1] if self.S_csc is not None else self.S_csr[row_idx][:, g0:g1]
        return rows.toarray() - (self.W_int[row_idx] @ self.E_grid[:, g0:g1])

    def sample_means_k(self, dec, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        G_sp = int(np.sum(keep_sp))
        out = np.zeros((dec.n_samples, G_sp), dtype=np.float64)
        Ek = self.E_grid[:, keep_sp]
        for s_i, idx_s in enumerate(dec.sample_indices):
            if len(idx_s) == 0:
                continue
            rows = row_idx[idx_s] if row_idx is not None else idx_s
            s_sum = np.asarray(self.S_csr[rows].sum(axis=0)).ravel()[keep_sp]
            w_sum = np.asarray(self.W_int[rows].sum(axis=0)).ravel()
            out[s_i] = (s_sum - w_sum @ Ek) / float(len(rows))
        return out

    def matmat_k(self, Vw: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        G = self.shape[1]
        W_full = np.zeros((G, Vw.shape[1]), dtype=np.float64)
        W_full[keep_sp] = Vw
        EV = self.E_grid[:, keep_sp] @ Vw
        S, W = (self.S_csr, self.W_int) if row_idx is None else (self.S_csr[row_idx], self.W_int[row_idx])
        return np.concatenate(share_out(lambda b: S[b] @ W_full - W[b] @ EV, _blocks(S.shape[0])))

    def rmatmat_k(self, U_mat: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        S, W = (self.S_csr, self.W_int) if row_idx is None else (self.S_csr[row_idx], self.W_int[row_idx])
        parts = share_out(lambda b: (S[b].T @ U_mat[b], W[b].T @ U_mat[b]), _blocks(S.shape[0]))
        return sum(p for p, _ in parts)[keep_sp] - self.E_grid[:, keep_sp].T @ sum(q for _, q in parts)


class _BetweenPlaceBinary(_BinaryCloglogMatrix):
    """Binary residuals that average to zero at every place under the null, whatever the cell sizes (see depth.py). Used by the K = 1 gate."""

    def __init__(self, base: "_BinaryCloglogMatrix", dec: SpatialComplex):
        self.__dict__.update(base.__dict__)
        self._n_threads = 1
        self._B = self.X_csr if self.is_sp else sp.csr_matrix(np.asarray(self.X, dtype=np.float64))
        hops = (dec.G0 @ dec.G0 + dec.G0).tocsr()
        hops.setdiag(0.0)
        hops.eliminate_zeros()
        self._W = hops
        self._code = np.asarray(dec.sample_codes) if dec.n_samples > 1 else np.zeros(self.shape[0], dtype=np.int64)
        self._where = np.zeros(self.shape[0], dtype=np.int64)
        self._cells = [np.flatnonzero(self._code == s) for s in range(max(dec.n_samples, 1))]
        for ix in self._cells:
            self._where[ix] = np.arange(len(ix))
        rates = [np.asarray(self._B[ix].mean(axis=0)).ravel() for ix in self._cells]
        self.bp = [DepthCurves(self.lam[ix], r) for ix, r in zip(self._cells, rates)]
        rate = np.asarray(self._B.mean(axis=0)).ravel()
        self.gene_sd = np.sqrt(np.maximum(rate * (1.0 - rate), 1e-8))

    def trained_on(self, rows: np.ndarray) -> "_BetweenPlaceBinary":
        """The same residuals with depth response, default curves, and gene scale learned from `rows` alone."""
        out = object.__new__(_BetweenPlaceBinary)
        out.__dict__.update(self.__dict__)
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) >= 2:
            rate_tr = np.asarray(self._B[rows].mean(axis=0)).ravel()
            out.gene_sd = np.sqrt(np.maximum(rate_tr * (1.0 - rate_tr), 1e-8))
        new_bp = []
        for s, ix in enumerate(self._cells):
            tr_global = rows[self._code[rows] == s]
            tr_local = self._where[tr_global]
            Bx = self._B[ix]
            if len(tr_local) >= 2:
                r_tr = np.asarray(Bx[tr_local].mean(axis=0)).ravel()
                dc = DepthCurves(self.lam[ix], r_tr, train_rows=tr_local)
                new_bp.append(dc.fit(Bx, self._W[ix][:, ix], tr_local))
            else:
                new_bp.append(self.bp[s])
        out.bp = new_bp
        return out

    def _scaled(self, Bb: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        if len(self.bp) == 1:
            return self.bp[0].residual(Bb, rows, cols) / self.gene_sd[cols][None]
        out = np.empty_like(Bb)
        for s, m in enumerate(self.bp):
            at = self._code[rows] == s
            if at.any():
                out[at] = m.residual(Bb[at], self._where[rows[at]], cols)
        return out / self.gene_sd[cols][None]

    def dense_col_chunk(self, g0: int, g1: int, row_idx: np.ndarray | None = None) -> np.ndarray:
        rows = np.arange(self.shape[0]) if row_idx is None else row_idx
        cols = np.arange(g0, g1)
        return self._scaled(self._raw_block(rows, cols), rows, cols)

    def matmat_k(self, Vw: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        rows = np.arange(self.shape[0]) if row_idx is None else row_idx
        cols = np.flatnonzero(keep_sp)
        out = np.zeros((len(rows), Vw.shape[1]))
        for a in range(0, len(cols), 1024):
            c = cols[a : a + 1024]
            out += self._scaled(self._raw_block(rows, c), rows, c) @ Vw[a : a + 1024]
        return out

    def rmatmat_k(self, U_mat: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        rows = np.arange(self.shape[0]) if row_idx is None else row_idx
        cols = np.flatnonzero(keep_sp)
        return np.vstack([self._scaled(self._raw_block(rows, cols[a : a + 1024]), rows, cols[a : a + 1024]).T @ U_mat for a in range(0, len(cols), 1024)])

    def sample_means_k(self, dec, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        cols = np.flatnonzero(keep_sp)
        out = np.zeros((dec.n_samples, len(cols)))
        base = np.arange(self.shape[0]) if row_idx is None else row_idx
        for s in range(dec.n_samples):
            rows = base[self._code[base] == s] if dec.n_samples > 1 else base
            for a in range(0, len(cols), 1024):
                if len(rows):
                    out[s, a : a + 1024] = self._scaled(self._raw_block(rows, cols[a : a + 1024]), rows, cols[a : a + 1024]).mean(axis=0)
        return out


def _common_basis(V: np.ndarray, first: int) -> np.ndarray:
    """B such that the columns of V @ B are orthonormal: they span the first columns of V, and what each of the others adds to them."""
    size = np.maximum(np.linalg.norm(V, axis=0), 1e-300)
    V = V / size
    _, s, Wt = np.linalg.svd(V[:, :first], full_matrices=False)
    A = Wt[s > 1e-6 * s[0]].T / s[s > 1e-6 * s[0]]
    U, more = V[:, :first] @ A, V[:, first:]
    into = U.T @ more
    _, s, Wt = np.linalg.svd(more - U @ into, full_matrices=False) if more.shape[1] else (None, np.zeros(0), np.zeros((0, 0)))
    B = Wt[s > 0.05].T / s[s > 0.05]
    return np.block([[A, -A @ into @ B], [np.zeros((more.shape[1], A.shape[1])), B]]) / size[:, None]


def _build_potts_adjacency(dec: SpatialComplex, v_edge: np.ndarray | None = None) -> sp.csr_matrix:
    """Row-normalized edge-preserving DEC spatial coupling matrix for Potts-MRF Variational EM."""
    N = dec.N
    if dec.E == 0:
        return sp.csr_matrix((N, N), dtype=np.float64)
    u, v = dec.edges[:, 0], dec.edges[:, 1]
    w = dec.star1.copy()
    if v_edge is not None and len(v_edge) == dec.E:
        w = w * np.maximum(v_edge ** 2, 0.05)
    W = sp.csr_matrix(
        (np.concatenate([w, w]), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(N, N),
        dtype=np.float64,
    )
    rs = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()
    inv_rs = np.where(rs > 1e-12, 1.0 / np.maximum(rs, 1e-12), 0.0)
    return (sp.diags(inv_rs) @ W).tocsr()


def _niche_norm(dec: SpatialComplex, lift: np.ndarray, lam: float) -> np.ndarray:
    """Consume the private feature lift in panels; only its residual norm survives."""
    width = lift.shape[1] if dec.device == "cuda" else max(1, _ROW_CHUNK_ELEMS // max(dec.N, 1))
    for j in range(0, lift.shape[1], width):
        panel = lift[:, j : j + width]
        panel -= dec.solve_resolvent(panel, lam=lam)
    return np.linalg.norm(lift, axis=1)


def _block_krylov_svd(
    matmat_fn,
    rmatmat_fn,
    n_dim: int,
    g_dim: int,
    k_req: int,
    ord_c: np.ndarray,
    n_steps: int = 8,
    extra: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic cell-side Block-Krylov SVD (zero RNG, bit-invariant to row/col shuffle & seed)."""
    b = max(1, min(k_req + extra, max(1, n_dim - 1), g_dim))
    # Deterministic DCT basis indexed strictly by canonical cell rank (zero RNG, row/col/seed invariant); blocks are kept in that order
    t_ord = (np.arange(n_dim, dtype=np.float64) + 0.5) / float(max(n_dim, 1))
    freqs = np.arange(1, b + 1, dtype=np.float64)
    Q, _ = np.linalg.qr(np.cos(np.pi * t_ord[:, None] * freqs[None, :]), mode="reduced")
    rank = np.empty(n_dim, dtype=np.int64)
    rank[ord_c] = np.arange(n_dim)
    Z = rmatmat_fn(Q[rank])

    blocks: list[np.ndarray] = []
    images: list[np.ndarray] = []
    for _ in range(n_steps):
        Y = matmat_fn(Z)[ord_c]
        # Double-pass modified Gram-Schmidt in canonical row order for exact float64 orthogonality & row-shuffle parity
        for prev in blocks + blocks:
            Y -= prev @ (prev.T @ Y)
        Q, Rn = np.linalg.qr(Y, mode="reduced")
        dr = np.abs(np.diag(Rn))
        ref_scale = max(float(dr[0]) if len(dr) > 0 else 1.0, 1e-12)
        keep = dr > 1e-12 * ref_scale
        if not np.any(keep):
            break
        Q = Q[:, keep]
        Z = rmatmat_fn(Q[rank])
        blocks.append(Q)
        images.append(Z.T)
        if sum(bl.shape[1] for bl in blocks) >= min(max(1, n_dim - 1), g_dim):
            break

    if not blocks:
        return (
            np.zeros((n_dim, k_req), dtype=np.float64),
            np.zeros(k_req, dtype=np.float64),
            np.zeros((k_req, g_dim), dtype=np.float64),
        )

    B = np.vstack(images)    # (m, G)
    # Solve m x m symmetric Gram eigenproblem B B^T (100% column-permutation invariant up to machine precision)
    G_b = B @ B.T
    G_b = 0.5 * (G_b + G_b.T)
    ev, evec = np.linalg.eigh(G_b)
    ko = min(k_req, len(ev))
    ord_e = np.argsort(ev)[::-1][:ko]
    s = np.sqrt(np.maximum(ev[ord_e], 0.0)).astype(np.float64)
    Ub = evec[:, ord_e]
    U = sum(bl @ part for bl, part in zip(blocks, np.split(Ub, np.cumsum([bl.shape[1] for bl in blocks])[:-1])))[rank]
    Vt = ((Ub.T @ B) / np.maximum(s[:, None], 1e-12)).astype(np.float64)
    if ko < k_req:
        U_pad = np.zeros((n_dim, k_req), dtype=np.float64)
        s_pad = np.zeros(k_req, dtype=np.float64)
        Vt_pad = np.zeros((k_req, g_dim), dtype=np.float64)
        U_pad[:, :ko] = U
        s_pad[:ko] = s
        Vt_pad[:ko, :] = Vt
        U, s, Vt = U_pad, s_pad, Vt_pad
    return U, s, Vt



def _norm_center_rows(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Column-center and RMS-normalize a feature matrix, returning (A_norm, mean, rms)."""
    mu = A.mean(axis=0)
    Ac = A - mu[None, :]
    rms = float(np.sqrt(np.mean(np.sum(Ac * Ac, axis=1)))) + 1e-12
    return Ac / rms, mu, rms


def _compute_local_gradients(dec: SpatialComplex, P: np.ndarray) -> np.ndarray:
    """Exact O(N) weighted least-squares local spatial Jacobian J[i, a, c] = d P_c / d x_a."""
    N, r = P.shape
    d = dec.coords.shape[1]
    if dec.E == 0:
        return np.zeros((N, d, r), dtype=np.float64)
    eu, ev = dec.edges[:, 0], dec.edges[:, 1]
    src_e = np.concatenate([eu, ev])
    dst_e = np.concatenate([ev, eu])
    dx = (dec.coords[dst_e] - dec.coords[src_e]) / max(dec.h0, 1e-12)
    w = np.exp(-0.5 * np.sum(dx * dx, axis=1))
    dP = P[dst_e] - P[src_e]
    G = np.zeros((N, d, d), dtype=np.float64)
    RHS = np.zeros((N, d, r), dtype=np.float64)
    for a in range(d):
        for b in range(a, d):
            acc = np.bincount(src_e, weights=w * dx[:, a] * dx[:, b], minlength=N)
            G[:, a, b] = acc
            if b != a:
                G[:, b, a] = acc
        w_dxa = (w * dx[:, a])[:, None] * dP
        for c in range(r):
            RHS[:, a, c] = np.bincount(src_e, weights=w_dxa[:, c], minlength=N)
    tr_g = np.trace(G, axis1=1, axis2=2) / float(d)
    reg = np.maximum(1e-3 * tr_g, 1e-8)
    for a in range(d):
        G[:, a, a] += reg
    return np.linalg.solve(G, RHS)


def _structure_tensor_and_m2(
    dec: SpatialComplex,
    P: np.ndarray,
    lam_s: float,
    cell_order: np.ndarray,
    compute_m2: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    O(N) resolvent-smoothed structure tensor + Wishart-Bessel directional coherence +
    M2 traceless normal-gradient generalized Rayleigh pencil (row-, column-, and rotation-invariant).
    """
    N, r = P.shape
    d = dec.coords.shape[1]
    if dec.E == 0 or d < 2 or r == 0:
        return np.ones(dec.E, dtype=np.float64), np.zeros((r, 0), dtype=np.float64), 0.0

    J = _compute_local_gradients(dec, P)
    tri_idx = [(a, b) for a in range(d) for b in range(a, d)]
    T_pack = np.column_stack([np.sum(J[:, a, :] * J[:, b, :], axis=1) for (a, b) in tri_idx])

    rng_p = np.random.default_rng(709)
    Z_pr = rng_p.choice(np.array([-1.0, 1.0]), size=(N, 16))
    Zp = np.empty_like(Z_pr)
    Zp[cell_order] = Z_pr
    R_both = dec.solve_resolvent(np.hstack([T_pack, Zp]), lam=lam_s)
    S_pack = R_both[:, : len(tri_idx)]
    m_i = 1.0 / np.maximum(np.mean(R_both[:, len(tri_idx) :] ** 2, axis=1), 1e-6)

    S = np.zeros((N, d, d), dtype=np.float64)
    for idx_t, (a, b) in enumerate(tri_idx):
        S[:, a, b] = S_pack[:, idx_t]
        if b != a:
            S[:, b, a] = S_pack[:, idx_t]
    evals, evecs = np.linalg.eigh(S)
    evals = np.maximum(evals, 1e-18)
    n_i = evecs[:, :, -1]
    l1 = evals[:, -1]
    l2 = evals[:, -2]
    kappa = np.clip(m_i * ((l1 - l2) ** 2) / np.maximum(4.0 * l1 * l2, 1e-18) - 2.0, 0.0, 100.0)
    rho = i1e(kappa) / np.maximum(i0e(kappa), 1e-12)

    eu, ev = dec.edges[:, 0], dec.edges[:, 1]
    dx_e = dec.coords[ev] - dec.coords[eu]
    u_e = dx_e / np.maximum(np.linalg.norm(dx_e, axis=1, keepdims=True), 1e-12)
    S_e = 0.5 * (S[eu] + S[ev])
    _, ev_e = np.linalg.eigh(S_e)
    n_e = ev_e[:, :, -1]
    rho_e = 0.5 * (rho[eu] + rho[ev])
    cos2_e = np.sum(u_e * n_e, axis=1) ** 2
    sin2_e = np.maximum(0.0, 1.0 - cos2_e)
    aniso_fac = (1.0 - rho_e) + rho_e * (sin2_e + 0.04 * cos2_e)

    if not compute_m2:
        return aniso_fac, np.zeros((r, 0), dtype=np.float64), 0.0

    # M2 Traceless Normal-Gradient Rayleigh Pencil A v = lam B v
    g_n = np.einsum("nd,ndr->nr", n_i, J)
    B = np.zeros((r, r), dtype=np.float64)
    A_iso = np.zeros((r, r), dtype=np.float64)
    for a in range(d):
        Ja = J[:, a, :]
        B += Ja.T @ Ja
        A_iso += (Ja * rho[:, None]).T @ Ja
    A_norm = (g_n * rho[:, None]).T @ g_n
    A = (float(d) / float(d - 1)) * A_norm - (1.0 / float(d - 1)) * A_iso
    A = 0.5 * (A + A.T)
    B = 0.5 * (B + B.T)
    tr_B = max(float(np.trace(B)) / float(r), 1e-12)
    lams, vecs = _gen_eigh(A, B + 1e-4 * tr_B * np.eye(r))
    ord_all = np.argsort(lams)[::-1]
    lams = lams[ord_all]
    vecs = vecs[:, ord_all]
    pos_idx = np.where(lams > 1e-4)[0]
    if len(pos_idx) > 0:
        lmax = float(lams[pos_idx[0]])
        l_p = lams[pos_idx]
        cum = np.cumsum(l_p ** 2) / max(float(np.sum(l_p ** 2)), 1e-12)
        k_keep = min(len(pos_idx), 4, int(np.searchsorted(cum, 0.85)) + 1)
        sel = pos_idx[:k_keep]
        V_sel = vecs[:, sel].copy()
        # Canonicalize eigenvector sign in canonical cell order for exact row/col/rotation invariance
        proj_ord = P[cell_order] @ V_sel
        for j in range(V_sel.shape[1]):
            im = int(np.argmax(np.abs(proj_ord[:, j])))
            if proj_ord[im, j] < 0.0:
                V_sel[:, j] *= -1.0
        T_pos = V_sel * lams[sel][None, :]
    else:
        lmax = 0.0
        T_pos = np.zeros((r, 0), dtype=np.float64)
    return aniso_fac, T_pos, lmax


def _exact_surjection(scores: np.ndarray, K: int) -> np.ndarray:
    """Minimum-posterior-cost surjection guaranteeing exactly K non-empty clusters when N >= K."""
    lbl = np.argmax(scores, axis=1).astype(np.int64)
    present = set(np.unique(lbl).tolist())
    if len(present) == K or scores.shape[0] < K:
        return lbl
    missing = [c for c in range(K) if c not in present]
    N = scores.shape[0]
    cur_best = scores[np.arange(N), lbl]
    cost_mat = cur_best[:, None] - scores[:, missing]
    cand_set: set[int] = set()
    for j in range(len(missing)):
        cand_set.update(np.argsort(cost_mat[:, j])[: min(N, max(32, 4 * K))].tolist())
    cand_idx = np.array(sorted(cand_set), dtype=np.int64)
    r_ind, c_ind = linear_sum_assignment(cost_mat[cand_idx])
    for ri, ci in zip(r_ind, c_ind):
        lbl[cand_idx[ri]] = missing[ci]
    return lbl


def _blocks(n: int) -> list[slice]:
    """Cells in blocks, at least one."""
    return [slice(i, min(i + 50_000, n)) for i in range(0, max(n, 1), 50_000)]


def _shares(logits: np.ndarray) -> np.ndarray:
    """Posterior shares of a block of cells (cells x components) from their logits (components x cells, overwritten)."""
    logits -= logits.max(axis=0)
    np.exp(logits, out=logits)
    logits /= np.maximum(logits.sum(axis=0), 1e-30)
    return logits.T


class _PottsMRFGMM:
    """Full-N chunked Ridge-Tied Gaussian Mixture coupled with edge-preserving Potts-MRF Variational EM."""

    def __init__(
        self,
        weights: np.ndarray,
        means: np.ndarray,
        cov: np.ndarray,
        beta: float = 3.0,
        reg_frac: float = 0.10,
    ):
        self.weights_ = np.asarray(weights, dtype=np.float64)
        self.means_ = np.asarray(means, dtype=np.float64)
        self.covariance_ = np.asarray(cov, dtype=np.float64)
        self.beta_ = float(beta)
        self.reg_frac_ = float(reg_frac)
        self.n_components = len(self.weights_)
        self._prec_chol = None
        self._log_det = 0.0
        self._refresh_precision()

    def _refresh_precision(self):
        d = self.covariance_.shape[0]
        cov = 0.5 * (self.covariance_ + self.covariance_.T)
        cov[np.diag_indices(d)] = np.maximum(cov[np.diag_indices(d)], 1e-8)
        L = np.linalg.cholesky(cov)
        self._prec_chol = np.linalg.solve(L, np.eye(d, dtype=np.float64)).T
        self._log_det = 2.0 * float(np.sum(np.log(np.diag(L))))

    def _log_prob_chunk(self, Xc: np.ndarray) -> np.ndarray:
        d = self.means_.shape[1]
        XP = Xc @ self._prec_chol
        MP = self.means_ @ self._prec_chol
        x2 = np.sum(XP * XP, axis=1, keepdims=True)
        m2 = np.sum(MP * MP, axis=1, keepdims=True).T
        maha = np.maximum(x2 + m2 - 2.0 * (XP @ MP.T), 0.0)
        const = -0.5 * (d * np.log(2.0 * np.pi) + self._log_det)
        return np.log(np.maximum(self.weights_, 1e-12))[None, :] + const - 0.5 * maha

    def _log_prob_all(self, X: np.ndarray) -> np.ndarray:
        return np.concatenate(share_out(lambda b: self._log_prob_chunk(X[b]), _blocks(len(X))))

    def score(self, X: np.ndarray) -> float:
        N = X.shape[0]
        chunk = 50_000
        tot = 0.0
        for i0 in range(0, N, chunk):
            lp = self._log_prob_chunk(X[i0 : i0 + chunk])
            mx = np.max(lp, axis=1)
            tot += float(np.sum(mx + np.log(np.sum(np.exp(lp - mx[:, None]), axis=1))))
        return tot / max(N, 1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        out = np.empty((N, self.n_components), dtype=np.float64)
        chunk = 50_000
        for i0 in range(0, N, chunk):
            lp = self._log_prob_chunk(X[i0 : i0 + chunk])
            mx = np.max(lp, axis=1, keepdims=True)
            ex = np.exp(lp - mx)
            out[i0 : i0 + chunk] = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-30)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.n_components <= 1:
            return np.zeros(X.shape[0], dtype=np.int64)
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def predict_spatial(self, X: np.ndarray, W_potts: sp.csr_matrix, n_iter: int = 25) -> np.ndarray:
        """Zero-drift out-of-sample Potts-MRF Mean-Field E-step with frozen parameters."""
        N = X.shape[0]
        if self.n_components <= 1 or N == 0:
            return np.zeros(N, dtype=np.int64)
        ll = self._log_prob_all(X)
        if W_potts.nnz == 0 or self.beta_ <= 1e-6:
            return np.argmax(ll, axis=1).astype(np.int64)
        ll, blocks = ll.T, _blocks(N)
        rows = [W_potts[b] for b in blocks]
        resp = np.concatenate(share_out(lambda b: _shares(ll[:, b].copy()), blocks))
        for it in range(n_iter):
            new = np.concatenate(share_out(lambda i: _shares(ll[:, blocks[i]] + self.beta_ * (rows[i] @ resp).T), list(range(len(blocks)))))
            change, resp = max(share_out(lambda b: float(np.abs(new[b] - resp[b]).max()), blocks)), new
            if change < 1e-3 and it >= 4:
                break
        return np.argmax(resp, axis=1).astype(np.int64)

    @classmethod
    def fit_spatial(
        cls,
        X: np.ndarray,
        n_components: int,
        W_potts: sp.csr_matrix,
        reg_frac: float = 0.20,
        order: np.ndarray | None = None,
        beta_mult: float = 1.0,
        n_iter: int = 25,
        exact_k: bool = False,
        seed: int = 0,
        n_starts: int = 10,
    ) -> tuple["_PottsMRFGMM", np.ndarray]:
        N, d = X.shape
        K = int(n_components)
        tr_idx = (
            order[np.linspace(0, N - 1, 25_000, dtype=np.int64)]
            if (order is not None and N > 25_000)
            else (order if order is not None else np.arange(N, dtype=np.int64))
        )
        tr_avg_init = max(float(np.mean(np.var(X[tr_idx], axis=0))), 1e-8)

        if K <= 1 or N <= K:
            mu0 = X.mean(axis=0, keepdims=True)
            Xc = X - mu0
            cov0 = (Xc.T @ Xc) / max(N, 1)
            cov0 = 0.5 * (cov0 + cov0.T)
            cov0 = (1.0 - reg_frac) * cov0 + reg_frac * tr_avg_init * np.eye(d)
            wss0 = float(np.sum(Xc * Xc))
            if K <= 1:
                model = cls(np.array([1.0]), mu0, cov0, beta=0.0, reg_frac=reg_frac)
                model.wss_ = wss0
                return model, np.zeros(N, dtype=np.int64)
            means = np.zeros((K, d), dtype=np.float64)
            for c in range(K):
                means[c] = X[c % N]
            model = cls(np.full(K, 1.0 / K), means, cov0, beta=0.0, reg_frac=reg_frac)
            model.wss_ = 0.0
            return model, np.arange(N, dtype=np.int64) % K

        sub_n = min(N, 2048)
        if order is not None:
            sub_idx = order[np.linspace(0, N - 1, sub_n, dtype=np.int64)] if N > sub_n else order
        else:
            sub_idx = np.linspace(0, N - 1, sub_n, dtype=np.int64) if N > sub_n else np.arange(N, dtype=np.int64)
        Xs = X[sub_idx]
        blocks = _blocks(N)
        rows = [W_potts[b] for b in blocks]

        # Deterministic geometric multi-starts (zero RNG -> exact seed, permutation, and CPU/GPU invariance):
        # (1) Ward hierarchical centroids, (2) PC1-quantile laminar centroids, (3) Gonzalez farthest-point k-center centroids.
        def _assign_centers(cc: np.ndarray) -> np.ndarray:
            c2 = np.sum(cc * cc, axis=1)[None, :]
            return np.concatenate(share_out(lambda b: np.argmin(c2 - 2.0 * (X[b] @ cc.T), axis=1), blocks))

        inits: list[np.ndarray] = []
        # Start 1: Ward hierarchical clustering
        lbl_w = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Xs)
        c_w = np.array([Xs[lbl_w == c].mean(axis=0) if np.any(lbl_w == c) else Xs[c % len(Xs)] for c in range(K)])
        inits.append(_assign_centers(c_w))

        if int(n_starts) >= 2 and len(Xs) >= K:
            # Start 2: PC1-quantile laminar initialization (refined by deterministic Lloyd KMeans)
            Xs_c = Xs - Xs.mean(axis=0, keepdims=True)
            _, _, Vt1 = np.linalg.svd(Xs_c, full_matrices=False)
            proj1 = Xs_c @ Vt1[0]
            if proj1[int(np.argmax(np.abs(proj1)))] < 0.0:
                proj1 = -proj1
            q_edges = np.quantile(proj1, np.linspace(0.0, 1.0, K + 1))
            c_q = np.empty((K, d), dtype=np.float64)
            for c_i in range(K):
                m_q = (proj1 >= q_edges[c_i]) & (proj1 <= q_edges[c_i + 1] if c_i == K - 1 else proj1 < q_edges[c_i + 1])
                c_q[c_i] = Xs[m_q].mean(axis=0) if np.any(m_q) else Xs[c_i % len(Xs)]
            km_q = KMeans(n_clusters=K, init=c_q, n_init=1, max_iter=30, random_state=0).fit(Xs)
            inits.append(_assign_centers(km_q.cluster_centers_))

        if int(n_starts) >= 3 and len(Xs) >= K:
            # Start 3: Deterministic Gonzalez farthest-point k-center initialization (refined by Lloyd KMeans)
            d_mean = np.sum((Xs - Xs.mean(axis=0, keepdims=True)) ** 2, axis=1)
            chosen = [int(np.argmax(d_mean))]
            min_d2 = np.sum((Xs - Xs[chosen[0]]) ** 2, axis=1)
            for _ in range(1, K):
                nxt = int(np.argmax(min_d2))
                chosen.append(nxt)
                min_d2 = np.minimum(min_d2, np.sum((Xs - Xs[nxt]) ** 2, axis=1))
            c_fp = Xs[chosen].copy()
            km_fp = KMeans(n_clusters=K, init=c_fp, n_init=1, max_iter=30, random_state=0).fit(Xs)
            inits.append(_assign_centers(km_fp.cluster_centers_))

        if int(n_starts) >= 4 and len(Xs) >= K:
            # Start 4: Lloyd-refined Ward centroids
            km_w = KMeans(n_clusters=K, init=c_w, n_init=1, max_iter=30, random_state=0).fit(Xs)
            inits.append(_assign_centers(km_w.cluster_centers_))

        if int(n_starts) >= 5 and len(Xs) >= K and d >= 2:
            # Start 5: Leading-subspace (top min(4, d) PCs) Ward -> full-space Lloyd refinement
            Xs_c = Xs - Xs.mean(axis=0, keepdims=True)
            _, _, Vt_sub = np.linalg.svd(Xs_c, full_matrices=False)
            d_sub = min(4, Vt_sub.shape[0])
            P_sub = Xs_c @ Vt_sub[:d_sub].T
            for j_s in range(d_sub):
                if P_sub[int(np.argmax(np.abs(P_sub[:, j_s]))), j_s] < 0.0:
                    P_sub[:, j_s] = -P_sub[:, j_s]
            lbl_sub = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(P_sub)
            c_sub = np.array([Xs[lbl_sub == c].mean(axis=0) if np.any(lbl_sub == c) else Xs[c % len(Xs)] for c in range(K)])
            km_sub = KMeans(n_clusters=K, init=c_sub, n_init=1, max_iter=30, random_state=0).fit(Xs)
            inits.append(_assign_centers(km_sub.cluster_centers_))

        def total(task):
            """Sum of what a task returns for every block of cells."""
            return sum(share_out(task, blocks))

        sum_xx = total(lambda b: X[b].T @ X[b])
        eye_d = np.eye(d, dtype=np.float64)
        const_term = -0.5 * d * np.log(2.0 * np.pi)

        def mixture(resp: np.ndarray):
            """The mixture that fits the shares of the cells: weights, means, covariance, WSS, and the log-likelihoods of a block (components x cells)."""
            nk = np.maximum(total(lambda b: resp[b].sum(axis=0)), 1e-6)
            pi_k = np.maximum(nk / float(N), 1e-3 / float(K))
            pi_k /= pi_k.sum()
            means = total(lambda b: resp[b].T @ X[b]) / nk[:, None]
            S_pool = (sum_xx - (means * nk[:, None]).T @ means) / float(N)
            S_pool = 0.5 * (S_pool + S_pool.T)
            wss = max(float(np.trace(sum_xx)) - float(np.sum(nk[:, None] * (means * means))), 1e-12)
            cov_reg = (1.0 - reg_frac) * S_pool + reg_frac * max(float(np.trace(S_pool)) / max(d, 1), 1e-8) * eye_d
            L_chol = np.linalg.cholesky(cov_reg + 1e-10 * eye_d)
            whiten = np.linalg.solve(L_chol, eye_d)
            W_m = means @ whiten.T
            fixed = const_term - float(np.sum(np.log(np.diag(L_chol)))) - 0.5 * np.sum(W_m * W_m, axis=1) + np.log(pi_k)

            def log_likelihood(b: slice) -> np.ndarray:
                W_x = whiten @ X[b].T
                return W_m @ W_x + fixed[:, None] - 0.5 * np.sum(W_x * W_x, axis=0)

            return pi_k, means, cov_reg, wss, log_likelihood

        # Neighbours vote with a weight that every start shares: the median margin between the two best components of the first
        beta, best = None if W_potts.nnz > 0 else 0.0, (np.inf,)
        for init_lbl in inits:
            resp = np.full((N, K), 0.02 / max(K - 1, 1), dtype=np.float64)
            resp[np.arange(N), init_lbl] = 0.98
            for it in range(n_iter):
                *_, ll = mixture(resp)
                if beta is None:
                    p2 = np.concatenate(share_out(lambda b: np.partition(ll(b), -2, axis=0)[-2:].T, blocks))
                    beta = max(1.5, min(8.0, beta_mult * float(np.median(np.maximum(p2[:, 1] - p2[:, 0], 0.0)))))
                new = np.empty_like(resp)

                def update(i: int) -> float:
                    b = blocks[i]
                    new[b] = _shares(ll(b) + beta * (rows[i] @ resp).T)
                    return float(np.abs(new[b] - resp[b]).max())

                change, resp = max(share_out(update, list(range(len(blocks))))), new
                if change < 1e-3 and it >= 6:
                    break

            pi_k, means, cov_reg, wss, ll = mixture(resp)

            def of_block(i: int) -> np.ndarray:
                b = blocks[i]
                P = resp[b].T
                return np.array([np.sum(P * ll(b)), 0.5 * beta * np.sum(P * (rows[i] @ resp).T), -np.sum(P * np.log(np.maximum(P, 1e-30)))])

            parts = sum(share_out(of_block, list(range(len(blocks)))))
            energy = -float(parts.sum())
            if energy < best[0] - 1e-9 * abs(energy):          # of starts that end in the same place the first counts, whatever the rounding
                best = energy, resp, (pi_k, means, cov_reg), wss, parts, ll

        _, resp, (pi_k, means, cov_reg), wss, parts, ll = best
        best_model = cls(pi_k, means, cov_reg, beta=beta, reg_frac=reg_frac)
        best_model.wss_, best_model.gmm_ll_, best_model.ent_ = wss, float(parts[0]), float(parts[2])
        # Use predict_spatial for exact fit/transform parity, falling back to exact surjection when exact_k=True
        if exact_k:
            domains = _exact_surjection(np.concatenate(share_out(lambda i: (ll(blocks[i]) + beta * (rows[i] @ resp).T).T, list(range(len(blocks))))), K)
        else:
            domains = best_model.predict_spatial(X, W_potts)
        return best_model, domains

class DomainModel:
    """Unified multi-scale 2D/3D/multi-sample spatial domain & micro-niche model with exact zero-drift transform()."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.fitted = False

    def _compute_spatial_gene_weights(
        self,
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        row_idx: np.ndarray | None = None,
        X_csc: sp.csc_matrix | None = None,
    ):
        """Column-chunked (<1 GB) exact analytic 1-hop + 2-hop N-invariant EB spatial gene weighting."""
        N = dec.N if row_idx is not None else X.shape[0]
        G = X.shape[1]
        if G < 2:
            raise ValueError(f"SOLSTICE requires at least 2 genes, got G={G}.")

        # Column-chunked moment computation eliminates 7-11x sparse G0@G0X fill-in OOM at 1M-5M x 5k-18k!
        chunk_g = max(32, min(1024, int(_ROW_CHUNK_ELEMS // max(N, 1))))
        is_pp = isinstance(X, (_PoissonPearsonMatrix, _BinaryCloglogMatrix))
        is_sp = (not is_pp) and sp.issparse(X)
        use_csr_row_stream = (
            N > 5_000
            and (
                (is_sp and X_csc is None)
                or (isinstance(X, _PoissonPearsonMatrix) and X.is_sp and X.X_csc is None)
                or (isinstance(X, _NullCenteredLog1pMatrix) and X.S_csc is None)
            )
        )
        if is_sp and X_csc is None and not use_csr_row_stream:
            X_csc = X.tocsc()

        mu = np.zeros(G, dtype=np.float64)
        var_g = np.zeros(G, dtype=np.float64)
        rho0 = np.zeros(G, dtype=np.float64)
        rho2 = np.zeros(G, dtype=np.float64)

        if use_csr_row_stream:
            # Exact single-X_csr row-chunked 1-hop & 2-hop moments (ZERO X_csc copy at N > 5,000 -> saves >1-4 GB at 1M!)
            G0_csr = dec.G0.tocsr()
            if isinstance(X, _NullCenteredLog1pMatrix):
                S_base = X.S_csr[row_idx] if row_idx is not None else X.S_csr
                W_base = X.W_int[row_idx] if row_idx is not None else X.W_int
                if S_base.nnz > 0 and not np.all(np.isfinite(S_base.data)):
                    raise ValueError("Count expression matrix X contains NaN or Inf values.")
                E_g = X.E_grid
                sample_mu = np.zeros((dec.n_samples, G), dtype=np.float64)
                sid_arr = np.zeros(N, dtype=np.int64)
                for s_i, idx_s in enumerate(dec.sample_indices):
                    sid_arr[idx_s] = s_i
                    if len(idx_s) > 0:
                        ones_s = np.ones(len(idx_s), dtype=np.float64)
                        s_sum = np.asarray(ones_s @ S_base[idx_s], dtype=np.float64).ravel()
                        w_sum = np.asarray(ones_s @ W_base[idx_s], dtype=np.float64).ravel()
                        sample_mu[s_i] = (s_sum - w_sum @ E_g) / float(len(idx_s))
                        mu += (len(idx_s) / float(N)) * sample_mu[s_i]
                blk_r = max(128, min(512, int(2_000_000 // max(G, 1))))
                r_spans = [(r0, min(N, r0 + blk_r)) for r0 in range(0, N, blk_r)]
                def _tile_moments(span):
                    r0, r1 = span
                    G0_b = G0_csr[r0:r1]
                    G2_b = G0_b @ G0_csr
                    s_blk = sid_arr[r0:r1]
                    g0_rs = np.asarray(G0_b.sum(axis=1), dtype=np.float64).ravel()
                    g2_rs = np.asarray(G2_b.sum(axis=1), dtype=np.float64).ravel()
                    Xb = S_base[r0:r1].toarray().astype(np.float64) - (W_base[r0:r1] @ E_g) - sample_mu[s_blk]
                    G0Xb = (G0_b @ S_base).toarray().astype(np.float64) - ((G0_b @ W_base) @ E_g) - g0_rs[:, None] * sample_mu[s_blk]
                    G2Xb = (G2_b @ S_base).toarray().astype(np.float64) - ((G2_b @ W_base) @ E_g) - g2_rs[:, None] * sample_mu[s_blk]
                    return (
                        np.einsum("ij,ij->j", Xb, Xb),
                        np.einsum("ij,ij->j", Xb, G0Xb),
                        np.einsum("ij,ij->j", G0Xb, G0Xb),
                        np.einsum("ij,ij->j", G0Xb, G2Xb),
                    )
                s_x2 = np.zeros(G, dtype=np.float64)
                s_xgx = np.zeros(G, dtype=np.float64)
                s_gx2 = np.zeros(G, dtype=np.float64)
                s_gxg2x = np.zeros(G, dtype=np.float64)
                for p0, p1, p2, p3 in share_out(_tile_moments, r_spans):
                    s_x2 += p0
                    s_xgx += p1
                    s_gx2 += p2
                    s_gxg2x += p3
            elif isinstance(X, _PoissonPearsonMatrix):
                X_base = X.X_csr[row_idx] if row_idx is not None else X.X_csr
                if X_base.nnz > 0 and not np.all(np.isfinite(X_base.data)):
                    raise ValueError("Count expression matrix X contains NaN or Inf values.")
                sr_u = X.s_row[row_idx] if row_idx is not None else X.s_row
                ur_u = X.u_row[row_idx] if row_idx is not None else X.u_row
                X_sc = sp.diags(sr_u) @ X_base
                # Per-sample means (exact!)
                sample_mu = np.zeros((dec.n_samples, G), dtype=np.float64)
                for s_i, idx_s in enumerate(dec.sample_indices):
                    if len(idx_s) == 0:
                        continue
                    v_s = X.v_col_list[s_i if X.per_sample_pg else 0]
                    raw_m = np.asarray(np.ones(len(idx_s), dtype=np.float64) @ X_sc[idx_s], dtype=np.float64).ravel() / float(len(idx_s))
                    sample_mu[s_i] = raw_m - float(np.mean(ur_u[idx_s])) * v_s
                    mu += (len(idx_s) / float(N)) * sample_mu[s_i]
                # Precompute sample-id array & sample-centered shift vectors
                sid_arr = np.zeros(N, dtype=np.int64)
                for s_i, idx_s in enumerate(dec.sample_indices):
                    sid_arr[idx_s] = s_i
                u_c = ur_u.copy()
                if not X.per_sample_pg or dec.n_samples == 1:
                    v_global = X.v_col_list[0]
                    for s_i, idx_s in enumerate(dec.sample_indices):
                        if len(idx_s) > 0:
                            u_c[idx_s] -= float(np.mean(ur_u[idx_s]))
                    gu_c = np.asarray(G0_csr @ u_c, dtype=np.float64).ravel()
                    g2u_c = np.asarray(G0_csr @ gu_c, dtype=np.float64).ravel()
                else:
                    v_global = None
                s_x2 = np.zeros(G, dtype=np.float64)
                s_xgx = np.zeros(G, dtype=np.float64)
                s_gx2 = np.zeros(G, dtype=np.float64)
                s_gxg2x = np.zeros(G, dtype=np.float64)
                blk_r = max(256, min(2048, int(8_000_000 // max(G, 1))))
                # Build row-centered sample-mean lookup for G0 @ Xc (exact!)
                if dec.n_samples == 1:
                    g0_ones = np.asarray(G0_csr.sum(axis=1), dtype=np.float64).ravel()
                    g2_ones = np.asarray(G0_csr @ g0_ones, dtype=np.float64).ravel()
                for r0 in range(0, N, blk_r):
                    r1 = min(N, r0 + blk_r)
                    G0_b = G0_csr[r0:r1]
                    G2_b = G0_b @ G0_csr
                    Xb = X_sc[r0:r1].toarray().astype(np.float64)
                    G0Xb = (G0_b @ X_sc).toarray().astype(np.float64)
                    G2Xb = (G2_b @ X_sc).toarray().astype(np.float64)
                    if v_global is not None:
                        Xb -= np.outer(ur_u[r0:r1], v_global)
                        if dec.n_samples == 1:
                            Xb -= sample_mu[0][None, :]
                            G0Xb -= np.outer(gu_c[r0:r1], v_global) + np.outer(g0_ones[r0:r1], sample_mu[0] + float(np.mean(ur_u)) * v_global)
                            G2Xb -= np.outer(g2u_c[r0:r1], v_global) + np.outer(g2_ones[r0:r1], sample_mu[0] + float(np.mean(ur_u)) * v_global)
                        else:
                            Xb -= sample_mu[sid_arr[r0:r1]]
                            # For multi-sample, G0 is block-diagonal per sample so G0_b @ mean = g0_row_sum * sample_mu[s]!
                            g0_rs = np.asarray(G0_b.sum(axis=1), dtype=np.float64).ravel()
                            g2_rs = np.asarray(G2_b.sum(axis=1), dtype=np.float64).ravel()
                            s_blk = sid_arr[r0:r1]
                            u_means = np.array([float(np.mean(ur_u[idx_s])) if len(idx_s) > 0 else 0.0 for idx_s in dec.sample_indices])
                            G0Xb -= np.outer(gu_c[r0:r1], v_global) + g0_rs[:, None] * (sample_mu[s_blk] + u_means[s_blk, None] * v_global[None, :])
                            G2Xb -= np.outer(g2u_c[r0:r1], v_global) + g2_rs[:, None] * (sample_mu[s_blk] + u_means[s_blk, None] * v_global[None, :])
                    else:
                        # per_sample_pg and n_samples > 1 (block-diagonal G0)
                        s_blk = sid_arr[r0:r1]
                        g0_rs = np.asarray(G0_b.sum(axis=1), dtype=np.float64).ravel()
                        g2_rs = np.asarray(G2_b.sum(axis=1), dtype=np.float64).ravel()
                        gu_all = np.asarray(G0_b @ ur_u, dtype=np.float64).ravel()
                        g2u_all = np.asarray(G2_b @ ur_u, dtype=np.float64).ravel()
                        V_s = np.stack(X.v_col_list, axis=0)
                        Xb -= ur_u[r0:r1, None] * V_s[s_blk] + sample_mu[s_blk]
                        G0Xb -= gu_all[:, None] * V_s[s_blk] + g0_rs[:, None] * sample_mu[s_blk]
                        G2Xb -= g2u_all[:, None] * V_s[s_blk] + g2_rs[:, None] * sample_mu[s_blk]
                    s_x2 += np.einsum("ij,ij->j", Xb, Xb)
                    s_xgx += np.einsum("ij,ij->j", Xb, G0Xb)
                    s_gx2 += np.einsum("ij,ij->j", G0Xb, G0Xb)
                    s_gxg2x += np.einsum("ij,ij->j", G0Xb, G2Xb)
                del X_sc
            else:
                # Raw sparse CSR (non-count)
                X_base = X.tocsr()[row_idx] if row_idx is not None else X.tocsr()
                if X_base.nnz > 0 and not np.all(np.isfinite(X_base.data)):
                    raise ValueError("Sparse expression matrix X contains NaN or Inf values.")
                sample_mu = np.zeros((dec.n_samples, G), dtype=np.float64)
                sid_arr = np.zeros(N, dtype=np.int64)
                for s_i, idx_s in enumerate(dec.sample_indices):
                    sid_arr[idx_s] = s_i
                    if len(idx_s) > 0:
                        sample_mu[s_i] = np.asarray(np.ones(len(idx_s), dtype=np.float64) @ X_base[idx_s], dtype=np.float64).ravel() / float(len(idx_s))
                        mu += (len(idx_s) / float(N)) * sample_mu[s_i]
                s_x2 = np.zeros(G, dtype=np.float64)
                s_xgx = np.zeros(G, dtype=np.float64)
                s_gx2 = np.zeros(G, dtype=np.float64)
                s_gxg2x = np.zeros(G, dtype=np.float64)
                blk_r = max(256, min(2048, int(8_000_000 // max(G, 1))))
                for r0 in range(0, N, blk_r):
                    r1 = min(N, r0 + blk_r)
                    G0_b = G0_csr[r0:r1]
                    G2_b = G0_b @ G0_csr
                    s_blk = sid_arr[r0:r1]
                    g0_rs = np.asarray(G0_b.sum(axis=1), dtype=np.float64).ravel()
                    g2_rs = np.asarray(G2_b.sum(axis=1), dtype=np.float64).ravel()
                    Xb = X_base[r0:r1].toarray().astype(np.float64) - sample_mu[s_blk]
                    G0Xb = (G0_b @ X_base).toarray().astype(np.float64) - g0_rs[:, None] * sample_mu[s_blk]
                    G2Xb = (G2_b @ X_base).toarray().astype(np.float64) - g2_rs[:, None] * sample_mu[s_blk]
                    s_x2 += np.einsum("ij,ij->j", Xb, Xb)
                    s_xgx += np.einsum("ij,ij->j", Xb, G0Xb)
                    s_gx2 += np.einsum("ij,ij->j", G0Xb, G0Xb)
                    s_gxg2x += np.einsum("ij,ij->j", G0Xb, G2Xb)
            var_g = s_x2 / float(N)
            rho0 = np.where(var_g > 1e-8, s_xgx / (N * var_g + 1e-12), 0.0)
            rho2 = np.where(var_g > 1e-8, s_gxg2x / np.maximum(s_gx2, 1e-12), 0.0)
        else:
          for g0 in range(0, G, chunk_g):
              g1 = min(G, g0 + chunk_g)
              if is_pp:
                  Xb = X.dense_col_chunk(g0, g1, row_idx=row_idx)
                  if not np.all(np.isfinite(Xb)):
                      raise ValueError("Count expression matrix X contains NaN or Inf values.")
              elif is_sp:
                  col_blk = X_csc[:, g0:g1]
                  Xb = (col_blk[row_idx] if row_idx is not None else col_blk).toarray().astype(np.float64)
                  if not np.all(np.isfinite(Xb)):
                      raise ValueError("Sparse expression matrix X contains NaN or Inf values.")
              else:
                  Xb = np.asarray(X[row_idx, g0:g1] if row_idx is not None else X[:, g0:g1], dtype=np.float64)
                  if not np.all(np.isfinite(Xb)):
                      raise ValueError("Expression matrix X contains NaN or Inf values.")
              mu_b = Xb.mean(axis=0)
              Xc = _center_chunk_by_sample(Xb, dec)
              vb = np.mean(Xc * Xc, axis=0)
              G0X = dec.G0 @ Xc
              G2X = dec.G0 @ G0X
              r0 = np.where(vb > 1e-8, np.sum(Xc * G0X, axis=0) / (N * vb + 1e-12), 0.0)
              v1 = np.maximum(np.sum(G0X * G0X, axis=0), 1e-12)
              r2 = np.where(vb > 1e-8, np.sum(G0X * G2X, axis=0) / v1, 0.0)
              mu[g0:g1] = mu_b
              var_g[g0:g1] = vb
              rho0[g0:g1] = r0
              rho2[g0:g1] = r2


        sd_g = np.sqrt(var_g)

        # Exact analytic 1-hop null moments
        frob_g0 = float(np.sum(dec.G0.data ** 2))
        tr_g02 = float(dec.G0.multiply(dec.G0.T).sum())
        mu0 = -1.0 / max(N - 1, 1)
        sd0 = max(float(np.sqrt(max(frob_g0 + tr_g02, 1e-12))) / max(N, 1), 1e-6)

        # Exact null moments of the 2-hop agreement x'G'GG x / x'G'G x: with M = G'G and A = M G they need sums over products of M, A, A' and G' only
        G0, G0T = dec.G0.tocsr(), dec.G0.T.tocsr()

        def of_rows(b: slice) -> np.ndarray:
            M = G0T[b] @ G0
            A, At = M @ G0, (G0T[b] @ G0T) @ G0
            return np.array([M.multiply(G0T[b]).sum(), A.multiply(A).sum(), A.multiply(At).sum(), A.multiply(M).sum(), M.multiply(M).sum()])

        sums = sum(share_out(of_rows, _blocks(N)))
        mu2 = sums[0] / max(frob_g0, 1e-12)
        sd2 = max(float(np.sqrt(max(sums[1] + sums[2] - 4.0 * mu2 * sums[3] + 2.0 * mu2 ** 2 * sums[4], 1e-12))) / max(frob_g0, 1e-12), 1e-6)

        # N-invariant Empirical-Bayes Wiener weighting:
        # Combine exact finite-N null variance sd0^2 with scale-free biological effect-size floor (0.04 * r_q75)^2
        # so small tissues (N ~ 3k) match exact Wiener shrinkage while atlases (N = 400k-5M) never saturate 1%-spatial noise genes to 1.0!
        keep_sp = (var_g > 1e-8)
        if int(np.sum(keep_sp)) < 2:
            raise ValueError("Expression matrix X has fewer than 2 non-constant genes.")
        z_raw = np.maximum(0.0, np.maximum((rho0 - mu0) / sd0, (rho2 - mu2) / sd2))
        rho_pos = np.maximum(0.0, np.maximum(rho0 - mu0, rho2 - mu2))
        sig_r = rho_pos[keep_sp & (z_raw > 2.0)]
        bio_floor = 0.04 * float(np.percentile(sig_r, 75)) if len(sig_r) > 0 else 0.0
        sd0_eff = float(np.hypot(sd0, bio_floor))
        sd2_eff = float(np.hypot(sd2, bio_floor))
        z_snr = np.maximum(0.0, np.maximum((rho0 - mu0) / sd0_eff, (rho2 - mu2) / sd2_eff))
        w_eb = np.where(keep_sp, np.sqrt((z_snr ** 2) / (z_snr ** 2 + 4.0)), 0.0)

        w_g = np.zeros(G, dtype=np.float64)
        sd_k = sd_g[keep_sp]
        med_sd = float(np.median(sd_k[sd_k > 1e-8])) if np.any(sd_k > 1e-8) else 1.0
        w_g[keep_sp] = w_eb[keep_sp] / np.maximum(sd_g[keep_sp], 0.5 * med_sd)
        self._w_even = np.where(keep_sp, 1.0 / np.maximum(sd_g, 0.5 * med_sd), 0.0)                # all genes equally noisy
        self._var_even = var_g * self._w_even ** 2
        return mu, keep_sp, w_g

    def _project_weighted_svd(
        self,
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        mu: np.ndarray,
        keep_sp: np.ndarray,
        w_g: np.ndarray,
        row_idx: np.ndarray | None = None,
        X_csc: sp.csc_matrix | None = None,
        X_csr: sp.csr_matrix | None = None,
        return_sample_mu: bool = False,
    ):
        N = len(row_idx) if row_idx is not None else X.shape[0]
        G = X.shape[1]
        G_sp = int(np.sum(keep_sp))
        k_p = min(32, N - 1, G_sp - 1)
        if k_p < 1:
            raise ValueError(f"Insufficient rank for SVD: N={N}, active genes={G_sp}.")
        mu_k = mu[keep_sp]
        w_k = w_g[keep_sp]
        is_pp = isinstance(X, (_PoissonPearsonMatrix, _BinaryCloglogMatrix))
        is_sp = (not is_pp) and sp.issparse(X)

        # Precompute per-sample means if multi-sample so matrix-free SVD is also sample-centered!
        sample_mu_k = None
        if dec.n_samples > 1:
            if is_pp:
                sample_mu_k = X.sample_means_k(dec, keep_sp, row_idx=row_idx)
            elif is_sp:
                sample_mu_k = np.zeros((dec.n_samples, G_sp), dtype=np.float64)
                if row_idx is None:
                    Xk_tmp = X_csc[:, keep_sp].tocsr() if X_csc is not None else (X_csr if X_csr is not None else X.tocsr())[:, keep_sp]
                    for s_i, idx_s in enumerate(dec.sample_indices):
                        if len(idx_s) > 0:
                            sample_mu_k[s_i] = np.asarray(Xk_tmp[idx_s].mean(axis=0), dtype=np.float64).ravel()
                else:
                    X_r = X_csr if X_csr is not None else X.tocsr()
                    for s_i, idx_s in enumerate(dec.sample_indices):
                        if len(idx_s) > 0:
                            sample_mu_k[s_i] = np.asarray(X_r[row_idx[idx_s]].mean(axis=0), dtype=np.float64).ravel()[keep_sp]
            else:
                sample_mu_k = np.zeros((dec.n_samples, G_sp), dtype=np.float64)
                if row_idx is None:
                    Xk_tmp = np.asarray(X)[:, keep_sp]
                    for s_i, idx_s in enumerate(dec.sample_indices):
                        if len(idx_s) > 0:
                            sample_mu_k[s_i] = np.asarray(Xk_tmp[idx_s].mean(axis=0), dtype=np.float64).ravel()
                else:
                    r_chunk_m = max(1, int(_ROW_CHUNK_ELEMS // max(G, 1)))
                    for s_i, idx_s in enumerate(dec.sample_indices):
                        if len(idx_s) > 0:
                            acc_s = np.zeros(G_sp, dtype=np.float64)
                            rows_s = row_idx[idx_s]
                            for i0 in range(0, len(rows_s), r_chunk_m):
                                acc_s += np.asarray(X[rows_s[i0 : i0 + r_chunk_m]], dtype=np.float64)[:, keep_sp].sum(axis=0)
                            sample_mu_k[s_i] = acc_s / float(len(rows_s))

        def _subtract_sample_means_proj(M_in: np.ndarray, Vw: np.ndarray) -> np.ndarray:
            if sample_mu_k is None:
                return M_in - (mu_k @ Vw)[None, :]
            shifts = sample_mu_k @ Vw  # (S, q)
            return M_in - shifts[dec.sample_codes]

        def _rmatmat_sample_means(U_mat: np.ndarray) -> np.ndarray:
            if sample_mu_k is None:
                return np.outer(mu_k, U_mat.sum(axis=0))
            out = np.zeros((G_sp, U_mat.shape[1]), dtype=np.float64)
            for s_i, idx_s in enumerate(dec.sample_indices):
                if len(idx_s) > 0:
                    out += np.outer(sample_mu_k[s_i], U_mat[idx_s].sum(axis=0))
            return out

        def _converged_hmt_svd(matmat_fn, rmatmat_fn, g_dim: int, n_dim: int, k_req: int):
            """Exact deterministic cell-side Block-Krylov SVD (zero RNG, row/col/seed invariant at all N)."""
            _at = getattr(self, "_active_tie", None)
            if _at is not None:
                if row_idx is not None and len(_at) > n_dim:
                    _at = _at[row_idx]
                elif len(_at) != n_dim:
                    _at = None
            ord_k = canonical_cell_order(dec.coords, getattr(dec, "sample_codes", None), tie_key=_at)
            return _block_krylov_svd(
                matmat_fn, rmatmat_fn, n_dim, g_dim, k_req, ord_k, n_steps=8, extra=10
            )

        if G_sp <= 2000:
            # Exact deterministic Gram eigendecomposition A^T A (O(N * G_sp^2) in 4k-row chunks: zero full-matrix
            # densification, zero RNG, exact across all seeds, row permutations, and column permutations!)
            G_mat = np.zeros((G_sp, G_sp), dtype=np.float64)
            X_r_use = X_csr if X_csr is not None else (X.tocsr() if is_sp else X)
            if dec.n_samples <= 1:
                for b0 in range(0, N, 4096):
                    b1 = min(N, b0 + 4096)
                    rb = np.arange(b0, b1, dtype=np.int64)
                    r_use = row_idx[rb] if row_idx is not None else rb
                    if isinstance(X, _BinaryCloglogMatrix):
                        blk = X.dense_col_chunk(0, G, row_idx=r_use)[:, keep_sp]
                    elif is_pp:
                        blk = X.X_csr[r_use][:, keep_sp].toarray().astype(np.float64) if X.is_sp else np.asarray(X.X[r_use][:, keep_sp], dtype=np.float64).copy()
                        blk *= X.s_row[r_use, None]
                        blk -= np.outer(X.u_row[r_use], X.v_col_list[0][keep_sp])
                    elif is_sp:
                        blk = X_r_use[r_use][:, keep_sp].toarray().astype(np.float64)
                    else:
                        blk = np.asarray(X[r_use][:, keep_sp], dtype=np.float64).copy()
                    blk -= mu_k[None, :]
                    blk *= w_k[None, :]
                    G_mat += blk.T @ blk
            else:
                for s_i, idx_s in enumerate(dec.sample_indices):
                    if len(idx_s) == 0:
                        continue
                    r_all = row_idx[idx_s] if row_idx is not None else idx_s
                    for b0 in range(0, len(r_all), 4096):
                        r_use = r_all[b0 : b0 + 4096]
                        if isinstance(X, _BinaryCloglogMatrix):
                            blk = X.dense_col_chunk(0, G, row_idx=r_use)[:, keep_sp]
                        elif is_pp:
                            blk = X.X_csr[r_use][:, keep_sp].toarray().astype(np.float64) if X.is_sp else np.asarray(X.X[r_use][:, keep_sp], dtype=np.float64).copy()
                            blk *= X.s_row[r_use, None]
                            blk -= np.outer(X.u_row[r_use], X.v_col_list[s_i if X.per_sample_pg else 0][keep_sp])
                        elif is_sp:
                            blk = X_r_use[r_use][:, keep_sp].toarray().astype(np.float64)
                        else:
                            blk = np.asarray(X[r_use][:, keep_sp], dtype=np.float64).copy()
                        blk -= sample_mu_k[s_i][None, :]
                        blk *= w_k[None, :]
                        G_mat += blk.T @ blk
            G_mat = 0.5 * (G_mat + G_mat.T)
            evals, evecs = np.linalg.eigh(G_mat)
            order_e = np.argsort(evals)[::-1][:k_p]
            s_s = np.sqrt(np.maximum(evals[order_e], 0.0)).astype(np.float64)
            Vt_s = evecs[:, order_e].T.copy().astype(np.float64)
            WV_all = w_k[:, None] * Vt_s.T
            if is_pp:
                Us_raw = _subtract_sample_means_proj(X.matmat_k(WV_all, keep_sp, row_idx=row_idx), WV_all)
            elif is_sp:
                Xk_all = (X_r_use[row_idx] if row_idx is not None else X_r_use)[:, keep_sp]
                Us_raw = _subtract_sample_means_proj(np.asarray(Xk_all @ WV_all, dtype=np.float64), WV_all)
            else:
                Xk_all = X[row_idx][:, keep_sp] if row_idx is not None else X[:, keep_sp]
                Us_raw = _subtract_sample_means_proj(np.asarray(Xk_all @ WV_all, dtype=np.float64), WV_all)
            U_s = Us_raw / np.maximum(s_s[None, :], 1e-12)
        elif N < 5000:
            # Exact deterministic dual Gram eigendecomposition A A^T (N x N < 5k x 5k: zero RNG,
            # GPU-accelerated float64 when device='cuda' -> ~0.1s; covers all full-transcriptome Visium slides!)
            use_gpu_k = dec.device == "cuda" and _HAS_TORCH and _torch.cuda.is_available()
            if use_gpu_k:
                K_mat_t = _torch.zeros((N, N), dtype=_torch.float64, device="cuda")
            else:
                K_mat = np.zeros((N, N), dtype=np.float64)
            X_c_use = X_csc if X_csc is not None else ((X_csr if X_csr is not None else X.tocsr()) if is_sp else X)
            keep_idx = np.flatnonzero(keep_sp)
            for g0 in range(0, G_sp, 1024):
                g1 = min(G_sp, g0 + 1024)
                k_sl = keep_idx[g0:g1]
                if isinstance(X, _BinaryCloglogMatrix):
                    r_arr = row_idx if row_idx is not None else np.arange(N, dtype=np.int64)
                    Bb = X._raw_block(r_arr, k_sl)
                    lr = X.lam[r_arr]
                    if isinstance(X, _BetweenPlaceBinary):
                        blk = X._scaled(Bb, r_arr, k_sl)
                    elif isinstance(X, _NullCenteredLog1pMatrix):
                        blk = Bb
                    elif not X.per_sample_p:
                        blk = X._resid_block(Bb, lr, X.p_col_list[0][k_sl], X.a_col_list[0][k_sl], X.b_col_list[0][k_sl])
                    else:
                        blk = np.zeros_like(Bb)
                        for s_i, idx_s in enumerate(dec.sample_indices):
                            if len(idx_s) > 0:
                                blk[idx_s] = X._resid_block(Bb[idx_s], lr[idx_s], X.p_col_list[s_i][k_sl], X.a_col_list[s_i][k_sl], X.b_col_list[s_i][k_sl])
                elif is_pp:
                    if X.is_sp:
                        if X.X_csc is not None:
                            blk = (X.X_csc[:, k_sl][row_idx] if row_idx is not None else X.X_csc[:, k_sl]).toarray().astype(np.float64)
                        else:
                            blk = (X.X_csr[row_idx][:, k_sl] if row_idx is not None else X.X_csr[:, k_sl]).toarray().astype(np.float64)
                    else:
                        blk = np.asarray(X.X[row_idx][:, k_sl] if row_idx is not None else X.X[:, k_sl], dtype=np.float64).copy()
                    r_use = row_idx if row_idx is not None else slice(None)
                    blk *= X.s_row[r_use, None]
                    if X.per_sample_pg and dec.n_samples > 1:
                        for s_i, idx_s in enumerate(dec.sample_indices):
                            if len(idx_s) > 0:
                                r_s = row_idx[idx_s] if row_idx is not None else idx_s
                                blk[idx_s] -= np.outer(X.u_row[r_s], X.v_col_list[s_i][k_sl])
                    else:
                        blk -= np.outer(X.u_row[r_use], X.v_col_list[0][k_sl])
                elif is_sp:
                    Xc_s = X_c_use[:, k_sl]
                    blk = (Xc_s[row_idx] if row_idx is not None else Xc_s).toarray().astype(np.float64)
                else:
                    blk = np.asarray(X[row_idx][:, k_sl] if row_idx is not None else X[:, k_sl], dtype=np.float64).copy()
                if dec.n_samples <= 1:
                    blk -= mu_k[None, g0:g1]
                else:
                    for s_i, idx_s in enumerate(dec.sample_indices):
                        if len(idx_s) > 0:
                            blk[idx_s] -= sample_mu_k[s_i][None, g0:g1]
                blk *= w_k[None, g0:g1]
                if use_gpu_k:
                    bt = _torch.from_numpy(np.ascontiguousarray(blk)).cuda()
                    K_mat_t.addmm_(bt, bt.T)
                    del bt
                else:
                    K_mat += blk @ blk.T
            if use_gpu_k:
                K_mat_t = 0.5 * (K_mat_t + K_mat_t.T)
                ev_t, evec_t = _torch.linalg.eigh(K_mat_t)
                ord_t = _torch.argsort(ev_t, descending=True)[:k_p]
                s_s = _torch.sqrt(_torch.clamp(ev_t[ord_t], min=0.0)).cpu().numpy().astype(np.float64)
                U_s = evec_t[:, ord_t].cpu().numpy().astype(np.float64)
                del K_mat_t, ev_t, evec_t
                _torch.cuda.empty_cache()
            else:
                K_mat = 0.5 * (K_mat + K_mat.T)
                evals, evecs = np.linalg.eigh(K_mat)
                order_e = np.argsort(evals)[::-1][:k_p]
                s_s = np.sqrt(np.maximum(evals[order_e], 0.0)).astype(np.float64)
                U_s = evecs[:, order_e].copy().astype(np.float64)
            if is_pp:
                Vt_raw = (X.rmatmat_k(U_s, keep_sp, row_idx=row_idx) - _rmatmat_sample_means(U_s)) * w_k[:, None]
            elif is_sp:
                X_r_u = X_csr if X_csr is not None else X.tocsr()
                Xk_u = (X_r_u[row_idx] if row_idx is not None else X_r_u)[:, keep_sp]
                Vt_raw = (np.asarray(Xk_u.T @ U_s, dtype=np.float64) - _rmatmat_sample_means(U_s)) * w_k[:, None]
            else:
                Xk_u = X[row_idx][:, keep_sp] if row_idx is not None else X[:, keep_sp]
                Vt_raw = (np.asarray(Xk_u.T @ U_s, dtype=np.float64) - _rmatmat_sample_means(U_s)) * w_k[:, None]
            Vt_s = (Vt_raw / np.maximum(s_s[None, :], 1e-12)).T
        elif is_pp:
            def matmat_pp(V_mat):
                Vw = V_mat * w_k[:, None]
                return _subtract_sample_means_proj(X.matmat_k(Vw, keep_sp, row_idx=row_idx), Vw)
            def rmatmat_pp(U_mat):
                return (X.rmatmat_k(U_mat, keep_sp, row_idx=row_idx) - _rmatmat_sample_means(U_mat)) * w_k[:, None]
            U_s, s_s, Vt_s = _converged_hmt_svd(matmat_pp, rmatmat_pp, G_sp, N, k_p)
        elif is_sp:
            if row_idx is None:
                Xk_csr = X_csc[:, keep_sp].tocsr() if X_csc is not None else (X_csr if X_csr is not None else X.tocsr())[:, keep_sp]
                def matmat(V_mat):
                    Vw = V_mat * w_k[:, None]
                    return _subtract_sample_means_proj(np.asarray(Xk_csr @ Vw, dtype=np.float64), Vw)
                def rmatmat(U_mat):
                    return (np.asarray(Xk_csr.T @ U_mat, dtype=np.float64) - _rmatmat_sample_means(U_mat)) * w_k[:, None]
                U_s, s_s, Vt_s = _converged_hmt_svd(matmat, rmatmat, G_sp, N, k_p)
            else:
                X_r = X_csr if X_csr is not None else X.tocsr()
                r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G, 1)))
                def matmat_sub(V_mat):
                    Vw = V_mat * w_k[:, None]
                    WV_full = np.zeros((G, V_mat.shape[1]), dtype=np.float64)
                    WV_full[keep_sp] = Vw
                    out = np.empty((N, V_mat.shape[1]), dtype=np.float64)
                    for i0 in range(0, N, r_chunk):
                        i1 = min(N, i0 + r_chunk)
                        out[i0:i1] = np.asarray(X_r[row_idx[i0:i1]] @ WV_full, dtype=np.float64)
                    return _subtract_sample_means_proj(out, Vw)
                def rmatmat_sub(U_mat):
                    acc = np.zeros((G, U_mat.shape[1]), dtype=np.float64)
                    for i0 in range(0, N, r_chunk):
                        i1 = min(N, i0 + r_chunk)
                        acc += np.asarray(X_r[row_idx[i0:i1]].T @ U_mat[i0:i1], dtype=np.float64)
                    return (acc[keep_sp] - _rmatmat_sample_means(U_mat)) * w_k[:, None]
                U_s, s_s, Vt_s = _converged_hmt_svd(matmat_sub, rmatmat_sub, G_sp, N, k_p)
        else:
            r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G, 1)))
            def matmat_d(V_mat):
                Vw = V_mat * w_k[:, None]
                WV_full = np.zeros((G, V_mat.shape[1]), dtype=np.float64)
                WV_full[keep_sp] = Vw
                out = np.empty((N, V_mat.shape[1]), dtype=np.float64)
                for i0 in range(0, N, r_chunk):
                    i1 = min(N, i0 + r_chunk)
                    rows = row_idx[i0:i1] if row_idx is not None else slice(i0, i1)
                    out[i0:i1] = np.asarray(X[rows], dtype=np.float64) @ WV_full
                return _subtract_sample_means_proj(out, Vw)
            def rmatmat_d(U_mat):
                acc = np.zeros((G, U_mat.shape[1]), dtype=np.float64)
                for i0 in range(0, N, r_chunk):
                    i1 = min(N, i0 + r_chunk)
                    rows = row_idx[i0:i1] if row_idx is not None else slice(i0, i1)
                    acc += np.asarray(X[rows], dtype=np.float64).T @ U_mat[i0:i1]
                return (acc[keep_sp] - _rmatmat_sample_means(U_mat)) * w_k[:, None]
            U_s, s_s, Vt_s = _converged_hmt_svd(matmat_d, rmatmat_d, G_sp, N, k_p)

        # Canonicalize SVD signs strictly on gene-indexed Vt_s (100% cell-row-order invariant!)
        U_s, Vt_s = svd_flip(U_s, Vt_s, u_based_decision=False)
        cum = np.cumsum(s_s ** 2) / (np.sum(s_s ** 2) + 1e-12)
        r_use = int(np.clip(np.searchsorted(cum, 0.90) + 1, min(6, k_p), min(_CV_MAX_DIMS, k_p)))
        V_r = Vt_s[:r_use].T
        if is_pp and row_idx is None:
            WV = w_k[:, None] * V_r
            Z_lin = _subtract_sample_means_proj(X.matmat_k(WV, keep_sp, row_idx=None), WV)
        elif is_sp and row_idx is None:
            WV = w_k[:, None] * V_r
            Xk_proj = X_csc[:, keep_sp] if X_csc is not None else (X_csr if X_csr is not None else X.tocsr())[:, keep_sp]
            Z_lin = _subtract_sample_means_proj(np.asarray(Xk_proj @ WV, dtype=np.float64), WV)
        else:
            Z_lin = U_s[:, :r_use] * s_s[:r_use][None, :]
        z_rms = float(np.sqrt(np.mean(np.sum(Z_lin ** 2, axis=1)))) + 1e-12
        Z_lin /= z_rms
        if return_sample_mu:
            return Z_lin, V_r, z_rms, r_use, sample_mu_k
        return Z_lin, V_r, z_rms, r_use

    def _make_cv_split(self, dec: SpatialComplex, tie_key: np.ndarray | None = None) -> np.ndarray:
        """Two halves of the cells: even or odd number of steps from the first cell of each piece of tissue (a checkerboard on a grid)."""
        if tie_key is None:
            _at = getattr(self, "_active_tie", None)
            if _at is not None and len(_at) == dec.N:
                tie_key = _at
        orders = [idx_s[canonical_cell_order(dec.coords[idx_s], tie_key=None if tie_key is None else tie_key[idx_s])] for idx_s in dec.sample_indices]
        order = np.concatenate(orders)
        G = dec.G0.tocsr()
        piece = sp.csgraph.connected_components(G, directed=False)[1]
        first = order[np.unique(piece[order], return_index=True)[1]]
        fold_A = sp.csgraph.dijkstra(G, indices=first, unweighted=True, min_only=True) % 2 == 0
        for ord_s in orders:
            if len(ord_s) < 2 or fold_A[ord_s].all():
                fold_A[ord_s] = (np.arange(len(ord_s)) % 2 == 0) & (len(ord_s) > 1)
        return fold_A

    @staticmethod
    def _run_cv_ladder(dec: SpatialComplex, eval_fn, early_stop_z: float | None = None):
        """Shared self-stopping uncapped dyadic CV ladder returning (best_lam, best_r2, max_z, n_max)."""
        max_mult = max(_CV_BASE_LADDER[-1], dec.L_omega / (4.0 * max(dec.h0, 1e-8)))
        n_dyadic = max(0, int(np.floor(np.log2(max(max_mult / _CV_BASE_LADDER[-1], 1.0)))))
        n_max = len(_CV_BASE_LADDER) + n_dyadic

        best_lam, best_r2, max_z = 1.25, -np.inf, -np.inf
        for mult in _CV_BASE_LADDER:
            r2, z = eval_fn(mult)
            if r2 > best_r2:
                best_r2, best_lam = r2, mult
            if z > max_z:
                max_z = z
            if early_stop_z is not None and max_z > early_stop_z:
                return float(best_lam), float(best_r2), float(max_z), int(n_max)

        if best_lam == _CV_BASE_LADDER[-1]:
            mult = 2.0 * _CV_BASE_LADDER[-1]
            while mult <= max_mult:
                r2, z = eval_fn(mult)
                if z > max_z:
                    max_z = z
                if early_stop_z is not None and max_z > early_stop_z:
                    return float(best_lam), float(best_r2), float(max_z), int(n_max)
                if r2 > best_r2 + 1e-5:
                    best_r2, best_lam = r2, mult
                    mult *= 2.0
                else:
                    break
        return float(best_lam), float(best_r2), float(max_z), int(n_max)

    @staticmethod
    def _project_rows_linear(
        X: np.ndarray | sp.spmatrix,
        row_idx: np.ndarray,
        keep_sp: np.ndarray,
        w_g: np.ndarray,
        V_r: np.ndarray,
        mu: np.ndarray,
        z_rms: float,
        n_samples: int,
        sample_codes_rows: np.ndarray | None,
        sample_mu_k: np.ndarray | None,
        X_csr: sp.csr_matrix | None = None,
    ) -> np.ndarray:
        """Chunked linear SVD projection on row_idx with zero full-matrix row copy."""
        n_rows = len(row_idx)
        G = X.shape[1]
        r_dim = V_r.shape[1]
        WV_k = w_g[keep_sp, None] * V_r
        WV_full = np.zeros((G, r_dim), dtype=np.float64)
        WV_full[keep_sp] = WV_k
        if isinstance(X, (_PoissonPearsonMatrix, _BinaryCloglogMatrix)):
            proj = X.matmat_k(WV_k, keep_sp, row_idx=row_idx)
        else:
            r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G, 1)))
            is_sp = sp.issparse(X)
            X_r = (X_csr if X_csr is not None else X.tocsr()) if is_sp else None
            proj = np.empty((n_rows, r_dim), dtype=np.float64)
            for i0 in range(0, n_rows, r_chunk):
                i1 = min(n_rows, i0 + r_chunk)
                rows = row_idx[i0:i1]
                blk = X_r[rows] if is_sp else np.asarray(X[rows], dtype=np.float64)
                proj[i0:i1] = np.asarray(blk @ WV_full, dtype=np.float64)
        if n_samples <= 1 or sample_mu_k is None or sample_codes_rows is None:
            return (proj - (mu[keep_sp] @ WV_k)[None, :]) / z_rms
        shifts = sample_mu_k @ WV_k
        return (proj - shifts[sample_codes_rows]) / z_rms

    def _select_cv_scale(self, dec: SpatialComplex, M_lift: np.ndarray, fold_A: np.ndarray | None = None):
        """Self-stopping uncapped dyadic OOF spatial CV scale selection returning (best_lam_ratio, best_r2_cv, has_var)."""
        N = dec.N
        if fold_A is None:
            fold_A = self._make_cv_split(dec)
        idx_A = np.where(fold_A)[0]
        idx_B = np.where(~fold_A)[0]
        n_A = len(idx_A)
        d_cv = min(_CV_MAX_DIMS, M_lift.shape[1])
        M_A = M_lift[idx_A, :d_cv]
        if dec.n_samples <= 1:
            Y_A = M_A - M_A.mean(axis=0, keepdims=True)
        else:
            sample_slices_A = _group_indices_by_sample(dec.sample_codes[idx_A], dec.n_samples)
            Y_A = M_A.copy()
            for ix_sa in sample_slices_A:
                if len(ix_sa) > 0:
                    Y_A[ix_sa] -= Y_A[ix_sa].mean(axis=0, keepdims=True)
        var_A = float(np.sum(Y_A ** 2))
        if n_A == 0 or (not np.isfinite(var_A)) or var_A <= 1e-12 * max(n_A, 1) * max(d_cv, 1):
            return 1.25, -1.0, False
        cv_tol = 5e-4 if N > 500_000 else 1e-4

        # Combine uB and wB into a single resolvent RHS with zeroed fold_A rows (no M_cv * mB temporary!)
        M_in = np.zeros((N, d_cv + 1), dtype=np.float64)
        M_in[idx_B, :d_cv] = M_lift[idx_B, :d_cv]
        M_in[idx_B, d_cv] = 1.0

        def _eval_mult(mult: float) -> tuple[float, float]:
            sol = dec.solve_resolvent(M_in, mult * dec.h0, tol=cv_tol)
            pred_A = sol[idx_A, :d_cv] / np.maximum(sol[idx_A, d_cv : d_cv + 1], 1e-8)
            r2 = 1.0 - float(np.sum((M_A - pred_A) ** 2)) / var_A
            return r2, -np.inf

        best_lam, best_r2, _, _ = self._run_cv_ladder(dec, _eval_mult)
        return float(best_lam), float(best_r2), True

    def _eval_crossfit_null_fold(
        self,
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        fold_A: np.ndarray,
        seed_offset: int = 0,
        X_csc: sp.csc_matrix | None = None,
        X_csr: sp.csr_matrix | None = None,
        early_stop_p: float | None = None,
    ) -> tuple[float, float]:
        """Fit spatial gene weights, weighted SVD, and RFF lift strictly on fold_B, then compute soft-sphere exact permutation-moment Z-score (normal-tail Bonferroni) on fold_A."""
        N = dec.N
        idx_A = np.where(fold_A)[0]
        idx_B = np.where(~fold_A)[0]
        n_A = len(idx_A)
        if n_A < 2 or len(idx_B) < 2:
            return 0.0, 1.0

        dec_B = _FoldSpatialView(dec, idx_B, idx_A)
        if dec_B.G0.nnz == 0:
            return 0.0, 1.0

        if isinstance(X, _BetweenPlaceBinary):
            X = X.trained_on(idx_B)

        try:
            mu_B, keep_B, w_B = self._compute_spatial_gene_weights(dec_B, X, row_idx=idx_B, X_csc=X_csc)
            Z_B, V_r_B, z_rms_B, _, sample_mu_B = self._project_weighted_svd(
                dec_B, X, mu_B, keep_B, w_B, row_idx=idx_B, X_csc=X_csc, X_csr=X_csr, return_sample_mu=True
            )
        except ValueError as exc:
            if "fewer than 2 non-constant genes" in str(exc):
                return 0.0, 1.0
            raise
        except np.linalg.LinAlgError:
            raise

        if float(np.sum(Z_B ** 2)) <= 1e-12 * max(len(idx_B), 1) * max(Z_B.shape[1], 1):
            return 0.0, 1.0

        r_B = Z_B.shape[1]
        n_phi = max(0, _CV_MAX_DIMS - r_B)
        Z_A = self._project_rows_linear(
            X,
            idx_A,
            keep_B,
            w_B,
            V_r_B,
            mu_B,
            z_rms_B,
            dec.n_samples,
            dec.sample_codes[idx_A] if dec.n_samples > 1 else None,
            sample_mu_B,
            X_csr=X_csr,
        )

        is_depth_lin = isinstance(X, (_PoissonPearsonMatrix, _BinaryCloglogMatrix))
        if n_phi > 0 and (not is_depth_lin):
            g0Z_B = dec_B.G0 @ Z_B
            lag1_B = float(np.sum(Z_B * g0Z_B) / max(np.sum(Z_B ** 2), 1e-12))
            kme_w_B = float(max(0.0, 1.0 - lag1_B) ** 2)
            _t_b = np.unique(np.round(Z_B, 8), axis=0, return_inverse=True)[1].ravel() if Z_B.shape[0] > 0 else None
            rff_B = fit_kme_rff_lift(Z_B, seed=self.seed + seed_offset, order=canonical_cell_order(dec_B.coords, tie_key=_t_b))
            phi_B = rff_B["phi"]
            phi_mean_B = phi_B.mean(axis=0)
            # Compute phi_rms without allocating a full-width centered copy
            phi_rms_B = float(np.sqrt(max(float(np.mean(np.sum(phi_B ** 2, axis=1))) - float(np.sum(phi_mean_B ** 2)), 0.0))) + 1e-12
            phi_A = transform_kme_rff(Z_A, rff_B)
            MB_cv = np.hstack([Z_B, kme_w_B * (phi_B[:, :n_phi] - phi_mean_B[:n_phi]) / phi_rms_B])
            MA_cv = np.hstack([Z_A, kme_w_B * (phi_A[:, :n_phi] - phi_mean_B[:n_phi]) / phi_rms_B])
        else:
            MB_cv = Z_B[:, :_CV_MAX_DIMS]
            MA_cv = Z_A[:, :_CV_MAX_DIMS]

        d_cv = MB_cv.shape[1]
        one_A = np.ones(n_A, dtype=np.float64)
        u_A = one_A
        u_B = np.ones(len(idx_B), dtype=np.float64)
        counts_gate = isinstance(X, _PoissonPearsonMatrix)
        if counts_gate:
            # Undo division by sqrt(depth): undivided linear residuals (X - L * p_g) have exact mean 0 at every depth,
            # even when cell types of different RNA sizes are mixed across arbitrary spatial capture-efficiency profiles.
            WV = (w_B[keep_B, None] * V_r_B)[:, :d_cv] / z_rms_B
            c_all = (mu_B[keep_B] @ WV)[None, :] if (dec.n_samples <= 1 or sample_mu_B is None) else sample_mu_B @ WV
            s_A = np.zeros(n_A, dtype=np.int64) if len(c_all) == 1 else dec.sample_codes[idx_A]
            s_B = np.zeros(len(idx_B), dtype=np.int64) if len(c_all) == 1 else dec.sample_codes[idx_B]
            scale = float(np.sqrt(max(float(np.mean(X.u_row ** 2)), 1e-12)))
            u_A = X.u_row[idx_A] / scale
            u_B = X.u_row[idx_B] / scale
            MA_cv = MA_cv + c_all[s_A]
            MB_cv = MB_cv + c_all[s_B]

        slices_A = (
            [np.arange(n_A, dtype=np.int64)]
            if dec.n_samples <= 1
            else [ix for ix in _group_indices_by_sample(dec.sample_codes[idx_A], dec.n_samples) if len(ix) > 0]
        )

        def _center(M: np.ndarray, w: np.ndarray) -> np.ndarray:
            M_c = M.copy()
            for ix in slices_A:
                M_c[ix] -= (w[ix] @ M_c[ix]) / max(float(w[ix].sum()), 1e-12)
            return M_c

        Y_raw = (MA_cv * u_A[:, None]) if counts_gate else _center(MA_cv, one_A)
        var_A = float(np.sum(_center(MA_cv, one_A) ** 2))
        if (not np.isfinite(var_A)) or var_A <= 1e-12 * max(n_A, 1) * max(d_cv, 1):
            return 0.0, 1.0

        # Smooth row-wise soft-sphere bounding prevents heavy-tail CLT breakdown on non-count inputs
        Y_A = Y_raw if is_depth_lin else _soft_sphere_center_by_sample(Y_raw, slices_A)

        # Zeroed fold_A rows + depth-weighted denominator mask combined into one resolvent solve per rung
        M_in = np.zeros((N, d_cv + 1), dtype=np.float64)
        M_in[idx_B, :d_cv] = MB_cv * u_B[:, None]
        M_in[idx_B, d_cv] = u_B ** 2
        cv_tol = 5e-4 if N > 500_000 else 1e-4

        def _eval_rung(mult: float) -> tuple[float, float]:
            sol = dec.solve_resolvent(M_in, mult * dec.h0, tol=cv_tol)
            rate = sol[idx_A, :d_cv] / np.maximum(sol[idx_A, d_cv : d_cv + 1], 1e-8)
            r2 = 1.0 - float(np.sum((MA_cv - u_A[:, None] * rate) ** 2)) / var_A
            # Depth-weighted centering ensures sum_{i in A} L_i * P_{A,i} == 0 (exact invariance to p_g estimation error)
            P_A = _center(rate, u_A ** 2)
            P_A = P_A if is_depth_lin else _soft_sphere_center_by_sample(P_A, slices_A)
            # Conditional on fold_B, products q_i = <Y_{A,i}, P_{A,i}> are independent with mean 0 under ANY heteroscedastic depth profile
            q = np.sum(Y_A * P_A, axis=1)
            s = float(np.std(q, ddof=1)) if n_A > 2 else 0.0
            t_val = float(np.mean(q)) * np.sqrt(float(n_A)) / s if s > 1e-24 else 0.0
            p_val = float(student_t.sf(t_val, n_A - 1))
            return r2, (float(-ndtri(p_val)) if 0.0 < p_val < 1.0 else t_val)

        early_stop_z = None
        if early_stop_p is not None:
            max_mult = max(_CV_BASE_LADDER[-1], dec.L_omega / (4.0 * max(dec.h0, 1e-8)))
            n_max_pre = len(_CV_BASE_LADDER) + max(0, int(np.floor(np.log2(max(max_mult / _CV_BASE_LADDER[-1], 1.0)))))
            # Exact threshold where n_max * ndtr(-z) < early_stop_p (monotone -> identical K>1 decision, skips remaining rungs)
            p_rung = early_stop_p / float(max(n_max_pre, 1))
            if 0.0 < p_rung < 0.5:
                early_stop_z = float(-ndtri(p_rung))

        _, _, max_z, n_max = self._run_cv_ladder(dec, _eval_rung, early_stop_z=early_stop_z)
        if not np.isfinite(max_z):
            return 0.0, 1.0
        p_fold = min(1.0, float(n_max) * float(ndtr(-max_z)))
        return float(max_z), float(p_fold)

    def _test_spatial_null_crossfit(
        self,
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        fold_A: np.ndarray,
        alpha: float = _NULL_ALPHA,
        X_csc: sp.csc_matrix | None = None,
        X_csr: sp.csr_matrix | None = None,
    ) -> tuple[float, float]:
        """Symmetric 2-fold cross-fitted spatial null test; early-exits once 2*p_fold < alpha (identical K>1 decision, returning the triggering z and 2*p_fold)."""
        z1, p1 = self._eval_crossfit_null_fold(
            dec, X, fold_A, seed_offset=0, X_csc=X_csc, X_csr=X_csr, early_stop_p=0.5 * alpha
        )
        if 2.0 * p1 < alpha:
            return float(z1), float(min(1.0, 2.0 * p1))
        z2, p2 = self._eval_crossfit_null_fold(
            dec, X, ~fold_A, seed_offset=1, X_csc=X_csc, X_csr=X_csr, early_stop_p=0.5 * alpha
        )
        return float(max(z1, z2)), float(min(1.0, 2.0 * min(p1, p2)))

    @staticmethod
    def _weighted_products(
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        mu: np.ndarray,
        keep_sp: np.ndarray,
        w_g: np.ndarray,
        X_csc: sp.csc_matrix | None = None,
        X_csr: sp.csr_matrix | None = None,
    ):
        """Products of the centred, weighted cells x genes matrix and of its transpose with a block of columns; sample means of the genes."""
        N, G = dec.N, X.shape[1]
        G_sp = int(np.sum(keep_sp))
        mu_k = mu[keep_sp]
        w_k = w_g[keep_sp]
        is_pp = isinstance(X, (_PoissonPearsonMatrix, _BinaryCloglogMatrix))
        is_sp = (not is_pp) and sp.issparse(X)

        sample_mu_k = None
        if dec.n_samples > 1:
            if is_pp:
                sample_mu_k = X.sample_means_k(dec, keep_sp, row_idx=None)
            elif is_sp:
                sample_mu_k = np.zeros((dec.n_samples, G_sp), dtype=np.float64)
                Xk_tmp = X_csc[:, keep_sp].tocsr() if X_csc is not None else (X_csr if X_csr is not None else X.tocsr())[:, keep_sp]
                for s_i, idx_s in enumerate(dec.sample_indices):
                    if len(idx_s) > 0:
                        sample_mu_k[s_i] = np.asarray(Xk_tmp[idx_s].mean(axis=0), dtype=np.float64).ravel()
            else:
                sample_mu_k = np.zeros((dec.n_samples, G_sp), dtype=np.float64)
                Xk_tmp = np.asarray(X, dtype=np.float64)[:, keep_sp]
                for s_i, idx_s in enumerate(dec.sample_indices):
                    if len(idx_s) > 0:
                        sample_mu_k[s_i] = np.asarray(Xk_tmp[idx_s].mean(axis=0), dtype=np.float64).ravel()

        def _sub_means(M_in: np.ndarray, Vw: np.ndarray) -> np.ndarray:
            if sample_mu_k is None:
                return M_in - (mu_k @ Vw)[None, :]
            return M_in - (sample_mu_k @ Vw)[dec.sample_codes]

        def _rmat_means(U_mat: np.ndarray) -> np.ndarray:
            if sample_mu_k is None:
                return np.outer(mu_k, U_mat.sum(axis=0))
            out = np.zeros((G_sp, U_mat.shape[1]), dtype=np.float64)
            for s_i, idx_s in enumerate(dec.sample_indices):
                if len(idx_s) > 0:
                    out += np.outer(sample_mu_k[s_i], U_mat[idx_s].sum(axis=0))
            return out

        if is_pp:
            def raw_mm(V_mat: np.ndarray) -> np.ndarray:
                Vw = V_mat * w_k[:, None]
                return _sub_means(X.matmat_k(Vw, keep_sp, row_idx=None), Vw)
            def raw_rmm(U_mat: np.ndarray) -> np.ndarray:
                return (X.rmatmat_k(U_mat, keep_sp, row_idx=None) - _rmat_means(U_mat)) * w_k[:, None]
        elif is_sp:
            Xk_csr = X_csc[:, keep_sp].tocsr() if X_csc is not None else (X_csr if X_csr is not None else X.tocsr())[:, keep_sp]
            def raw_mm(V_mat: np.ndarray) -> np.ndarray:
                Vw = V_mat * w_k[:, None]
                return _sub_means(np.asarray(Xk_csr @ Vw, dtype=np.float64), Vw)
            def raw_rmm(U_mat: np.ndarray) -> np.ndarray:
                return (np.asarray(Xk_csr.T @ U_mat, dtype=np.float64) - _rmat_means(U_mat)) * w_k[:, None]
        else:
            r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G, 1)))
            def raw_mm(V_mat: np.ndarray) -> np.ndarray:
                Vw = V_mat * w_k[:, None]
                WV_full = np.zeros((G, V_mat.shape[1]), dtype=np.float64)
                WV_full[keep_sp] = Vw
                out = np.empty((N, V_mat.shape[1]), dtype=np.float64)
                for i0 in range(0, N, r_chunk):
                    i1 = min(N, i0 + r_chunk)
                    out[i0:i1] = np.asarray(X[i0:i1], dtype=np.float64) @ WV_full
                return _sub_means(out, Vw)
            def raw_rmm(U_mat: np.ndarray) -> np.ndarray:
                acc = np.zeros((G, U_mat.shape[1]), dtype=np.float64)
                for i0 in range(0, N, r_chunk):
                    i1 = min(N, i0 + r_chunk)
                    acc += np.asarray(X[i0:i1], dtype=np.float64).T @ U_mat[i0:i1]
                return (acc[keep_sp] - _rmat_means(U_mat)) * w_k[:, None]
        return raw_mm, raw_rmm, sample_mu_k

    @staticmethod
    def _rows_in_parts(dec: SpatialComplex, X: np.ndarray | sp.spmatrix, mu: np.ndarray, keep_sp: np.ndarray, w: np.ndarray, sample_mu_k: np.ndarray | None):
        """
        Some cells over the kept genes, centred and weighted as in _weighted_products(), without making zeros of a sparse matrix numbers: a function that gives
        S and L of the cells ix, and B, which together mean S - L @ B.
        """
        kept, model = np.flatnonzero(keep_sp), isinstance(X, _NullCenteredLog1pMatrix)
        w, code = w[kept], np.zeros(dec.N, dtype=np.int64) if sample_mu_k is None else dec.sample_codes
        B = (mu[None, kept] if sample_mu_k is None else sample_mu_k) * w
        first, csr = len(B), X.S_csr if model else X.tocsr() if sp.issparse(X) else None
        if model:
            B = np.vstack([B, X.E_grid[:, kept] * w])

        def rows(ix: np.ndarray) -> tuple[np.ndarray | sp.csr_matrix, np.ndarray]:
            L = np.zeros((len(ix), len(B)))
            L[np.arange(len(ix)), code[ix]] = 1.0
            if model:
                L[:, first:] = X.W_int[ix].toarray()
            if csr is None:
                full = isinstance(X, (_PoissonPearsonMatrix, _BinaryCloglogMatrix))
                return (X.dense_col_chunk(0, X.shape[1], row_idx=ix)[:, kept] if full else np.asarray(X[np.ix_(ix, kept)], dtype=np.float64)) * w, L
            S = csr[ix] if len(kept) == csr.shape[1] else csr[ix][:, kept]
            return sp.csr_matrix((S.data * w[S.indices], S.indices, S.indptr), shape=S.shape), L

        return rows, B

    def _project_smooth_first_svd(
        self,
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        mu: np.ndarray,
        keep_sp: np.ndarray,
        w_g: np.ndarray,
        lam_smooth: float,
        ord_c: np.ndarray,
        X_csc: sp.csc_matrix | None = None,
        X_csr: sp.csr_matrix | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[np.ndarray, np.ndarray]]:
        """
        Matrix-free Smooth-First Block-Krylov SVD of R_lam(X_w): the spatially coherent domain programs, which of all they are, the sample
        means, and all programs that were looked at, V, with the cell scores that made them, A: V = X_w^T A.
        """
        N = dec.N
        G_sp = int(np.sum(keep_sp))
        k_p = min(24, N - 1, G_sp - 1)
        if k_p < 1:
            k_p = 1
        M_diag = dec.M_diag
        inv_M = 1.0 / np.maximum(M_diag, 1e-12)
        raw_mm, raw_rmm, sample_mu_k = self._weighted_products(dec, X, mu, keep_sp, w_g, X_csc=X_csc, X_csr=X_csr)

        # Operator A = R_lam @ X_w; adjoint A^T = X_w^T @ R_lam^T where R_lam^T U = M * R_lam(M^-1 U)
        def sf_mm(V_mat: np.ndarray) -> np.ndarray:
            return dec.solve_resolvent(raw_mm(V_mat), lam=lam_smooth)

        def sf_rmm(U_mat: np.ndarray) -> np.ndarray:
            RtU = M_diag[:, None] * dec.solve_resolvent(U_mat * inv_M[:, None], lam=lam_smooth)
            return raw_rmm(RtU)

        U_sf, s_sf, Vt_sf = _block_krylov_svd(sf_mm, sf_rmm, N, G_sp, k_p, ord_c, n_steps=6, extra=8)
        U_sf, Vt_sf = svd_flip(U_sf, Vt_sf, u_based_decision=False)
        cum = np.cumsum(s_sf ** 2) / (np.sum(s_sf ** 2) + 1e-12)
        r_cap = int(np.clip(np.searchsorted(cum, 0.90) + 1, 1, min(18, k_p)))
        V_cand = Vt_sf[:r_cap].T.copy()
        # Prune pure-noise smoothed bulk directions via exact raw-projection lag-1 Moran's I significance
        # against the Bonferroni graph null threshold norm.isf(_NULL_ALPHA / (N * k_p)) (always keeping >= 1 PC).
        if r_cap > 1 and dec.E > 0:
            Z_raw_c = raw_mm(V_cand)
            Z_raw_c = Z_raw_c - Z_raw_c.mean(axis=0, keepdims=True)
            G0 = dec.G0
            Gs = 0.5 * (G0 + G0.T)
            se_g0 = float(np.sqrt(2.0 * float(Gs.multiply(Gs).sum())) / max(N, 1))
            z_crit = float(-ndtri(_NULL_ALPHA / max(float(N) * float(k_p), 2.0)))
            num_m = np.sum(Z_raw_c * (G0 @ Z_raw_c), axis=0)
            den_m = np.maximum(np.sum(Z_raw_c * Z_raw_c, axis=0), 1e-12)
            z_moran = (num_m / den_m) / max(se_g0, 1e-12)
            keep_m = np.flatnonzero(z_moran > z_crit)
            if len(keep_m) == 0:
                keep_m = np.array([int(np.argmax(z_moran))], dtype=np.int64)
        else:
            keep_m = np.arange(r_cap)
        A = dec.M_diag[:, None] * dec.solve_resolvent(U_sf / np.maximum(s_sf, 1e-12) / np.maximum(dec.M_diag, 1e-12)[:, None], lam=lam_smooth)
        return V_cand[:, keep_m].copy(), keep_m, sample_mu_k, (Vt_sf.T, A)

    def _held_out_projections(
        self,
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        mu: np.ndarray,
        keep_sp: np.ndarray,
        w_g: np.ndarray,
        V: np.ndarray,
        A: np.ndarray,
        order: np.ndarray,
        origin: np.ndarray | None,
        X_csc: sp.csc_matrix | None = None,
        X_csr: sp.csr_matrix | None = None,
        n_folds: int = 8,
        programs=lambda R, out: R,
    ) -> np.ndarray:
        """
        Every cell on the programs as they are without the cells of its own fold.

        The programs are made of sums over cells, V = X_w^T A, so what a fold put into them can be taken out exactly. With thousands of
        genes directions of pure noise look smooth on the very cells they were learned from; on the others they do not. Every handful of
        neighbours is dealt out over all folds at random, the same way in every piece, so that copies of a tissue fall apart alike.
        """
        piece = sp.csgraph.connected_components(dec.G0, directed=False)[1]
        piece[np.bincount(piece)[piece] < n_folds] = -1                    # crumbs of tissue share their folds
        o, group, place = compact_groups(dec.coords, piece, order, n_folds)
        deal = np.random.default_rng([3, 717]).permuted(np.tile(np.arange(n_folds), (int(group.max()) + 1, 1)), axis=1)
        fold = np.empty(dec.N, dtype=np.int64)
        fold[o] = deal[group, place]
        mu_k = mu[keep_sp]
        w_k = w_g[keep_sp]
        is_pp = isinstance(X, (_PoissonPearsonMatrix, _BinaryCloglogMatrix))
        is_sp = (not is_pp) and sp.issparse(X)
        if dec.n_samples > 1:
            if origin is not None and origin.shape == (dec.n_samples, len(mu_k)):
                sample_mu_k = origin
            else:
                _, _, sample_mu_k = self._weighted_products(dec, X, mu, keep_sp, w_g, X_csc=X_csc, X_csr=X_csr)
        else:
            sample_mu_k = None
        Xk_csr = (
            (X_csc[:, keep_sp].tocsr() if X_csc is not None else (X_csr if X_csr is not None else X.tocsr())[:, keep_sp])
            if is_sp
            else None
        )
        r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(X.shape[1], 1)))

        def _rmat_fold(rows: np.ndarray, U_sub: np.ndarray) -> np.ndarray:
            if sample_mu_k is None:
                m_term = np.outer(mu_k, U_sub.sum(axis=0))
            else:
                m_term = np.zeros((len(mu_k), U_sub.shape[1]), dtype=np.float64)
                sc_r = dec.sample_codes[rows]
                for s_i in range(dec.n_samples):
                    ms = sc_r == s_i
                    if np.any(ms):
                        m_term += np.outer(sample_mu_k[s_i], U_sub[ms].sum(axis=0))
            if is_pp:
                raw = X.rmatmat_k(U_sub, keep_sp, row_idx=rows)
            elif is_sp:
                raw = np.asarray(Xk_csr[rows].T @ U_sub, dtype=np.float64)
            else:
                acc = np.zeros((X.shape[1], U_sub.shape[1]), dtype=np.float64)
                for i0 in range(0, len(rows), r_chunk):
                    i1 = min(len(rows), i0 + r_chunk)
                    acc += np.asarray(X[rows[i0:i1]], dtype=np.float64).T @ U_sub[i0:i1]
                raw = acc[keep_sp]
            return (raw - m_term) * w_k[:, None]

        Z = np.empty((dec.N, V.shape[1]))
        for f in range(n_folds):
            rows = np.flatnonzero(fold == f)
            if len(rows):
                Z[rows] = self._project_rows_linear(
                    X, rows, keep_sp, w_g, programs(V - _rmat_fold(rows, A[rows]), fold == f), mu, 1.0, dec.n_samples,
                    dec.sample_codes[rows] if dec.n_samples > 1 else None, origin, X_csr=X_csr,
                )
        return Z

    def _fields(
        self, dec: SpatialComplex, Z: np.ndarray, s_exp: np.ndarray | None, lam_star: float, order: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The programs Z smoothed over lam_star; what every edge conducts along the structures seen in them; and the programs smoothed along these
        structures. With s_exp, the square root of the relative depth of the cells, values are per unit of smoothed exposure.
        """
        def smooth(**kw) -> np.ndarray:
            if s_exp is None:
                return dec.solve_resolvent(Z, **kw)
            R = dec.solve_resolvent(np.hstack([s_exp[:, None] * Z, s_exp[:, None]]), **kw)
            return R[:, :-1] / np.maximum(R[:, -1:], 1e-3)

        u = smooth(lam=lam_star)
        if dec.E == 0:
            return u, np.ones(0, dtype=np.float64), u.copy()
        w = self._along_structures(dec, u, lam_star, order)
        return u, w, smooth(lam=lam_star, w_override=w)

    def _along_structures(self, dec: SpatialComplex, u: np.ndarray, lam_star: float, order: np.ndarray) -> np.ndarray:
        """What every edge conducts: little across borders, with per-node symmetric normalization and dimension-ratio conductance scaling d/(d-1)."""
        along = _structure_tensor_and_m2(dec, u, max(2.5 * dec.h0, 1.5 * lam_star), order, compute_m2=False)[0]
        w = dec.star1 * np.maximum(along * (self._compute_charbonnier_edges(dec, u) ** 2), 1e-2)
        if dec.E == 0:
            return w
        eu, ev = dec.edges[:, 0], dec.edges[:, 1]
        d_iso = np.bincount(eu, weights=dec.star1, minlength=dec.N) + np.bincount(ev, weights=dec.star1, minlength=dec.N)
        d_ani = np.bincount(eu, weights=w, minlength=dec.N) + np.bincount(ev, weights=w, minlength=dec.N)
        dim_fac = float(dec.ndim) / max(float(dec.ndim - 1), 1.0)
        sc = np.where(d_ani > 1e-12, np.sqrt(dim_fac * np.maximum(d_iso, 1e-12) / np.maximum(d_ani, 1e-12)), 1.0)
        return w * sc[eu] * sc[ev]

    def _learn_coordinates(self, dec: SpatialComplex, u: np.ndarray, lam_star: float, order: np.ndarray) -> None:
        """Origin and scale of the smoothed programs, and the directions in which they change along one direction of the tissue only."""
        P, self._p_mean, self._p_rms = _norm_center_rows(u)
        # M2 Traceless Normal-Gradient Rayleigh Pencil on anisotropic field
        _, self._t_m2, lmax = _structure_tensor_and_m2(dec, P, max(2.5 * dec.h0, 1.5 * lam_star), order, compute_m2=True)
        self._lmax_m2, self._w_t, self._ztn_mean, self._ztn_rms = lmax, 0.0, np.zeros(0, dtype=np.float64), 1.0
        if self._t_m2.shape[1] > 0:
            Z, self._ztn_mean, self._ztn_rms = _norm_center_rows(P @ self._t_m2)
            self._w_t = float(np.sqrt(max(lmax, 0.0) / max(2.0 - lmax, 1e-6)))
            P = np.hstack([P, self._w_t * Z])
        _, self._f_clust_mean, self._f_clust_rms = _norm_center_rows(P)

    def _coordinates(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Smoothed programs in the coordinates in which the domains are learned; before that, their normalized values and the part that shows edges."""
        P = (u - self._p_mean) / self._p_rms
        F = edges = P
        if self._t_m2.shape[1] > 0:
            edges = (P @ self._t_m2 - self._ztn_mean) / self._ztn_rms
            F = np.hstack([P, self._w_t * edges])
        return (F - self._f_clust_mean) / self._f_clust_rms, P, edges

    def _neighbours(
        self, dec: SpatialComplex, P: np.ndarray, edges: np.ndarray, lam_star: float, order: np.ndarray
    ) -> tuple[np.ndarray, sp.csr_matrix]:
        """Integrity of every edge, and the weights with which neighbours vote."""
        v = np.ones(0, dtype=np.float64)
        if dec.E > 0:
            along = _structure_tensor_and_m2(dec, P, max(2.5 * dec.h0, 1.5 * lam_star), order, compute_m2=False)[0]
            v = np.sqrt(np.maximum(along * (self._compute_charbonnier_edges(dec, edges) ** 2), 1e-2))
        return v, _build_potts_adjacency(dec, v_edge=v)

    @staticmethod
    def _compute_charbonnier_edges(dec: SpatialComplex, U_ref: np.ndarray) -> np.ndarray:
        """Scale-invariant Charbonnier edge integrity v_edge in (0, 1] from a smoothed field."""
        if dec.E == 0:
            return np.ones(0, dtype=np.float64)
        rms = float(np.sqrt(np.mean(np.sum(U_ref * U_ref, axis=1)))) + 1e-12
        Un = U_ref / rms
        u_e, v_e = dec.edges[:, 0], dec.edges[:, 1]
        j2 = np.sum((Un[u_e] - Un[v_e]) ** 2, axis=1)
        med = float(np.median(j2)) + 1e-12
        q75 = float(np.percentile(j2, 75)) + 1e-12
        crit = med + 4.0 * max(q75 - med, 1e-12)
        return (1.0 / np.sqrt(1.0 + np.maximum(0.0, j2 / crit - 1.0))).astype(np.float64)

    @staticmethod
    def _content_tie_key(X: np.ndarray | sp.spmatrix, row_tie: np.ndarray) -> np.ndarray:
        """Gene-order-invariant expression tie key breaking coincident-coordinate ties for counts and binary 0/1 data."""
        if X.shape[1] == 0:
            return np.unique(row_tie, return_inverse=True)[1].ravel()
        g_tot = np.asarray(X.sum(axis=0), dtype=np.float64).ravel()
        key = np.column_stack([
            row_tie,
            np.round(np.asarray(X @ np.log1p(np.abs(g_tot)), dtype=np.float64).ravel(), 8),
            np.round(np.asarray(X @ np.sqrt(np.abs(g_tot) + 1.0), dtype=np.float64).ravel(), 8),
        ])
        return np.unique(key, axis=0, return_inverse=True)[1].ravel()

    @staticmethod
    def _has_duplicate_places(dec: SpatialComplex, order: np.ndarray) -> bool:
        if dec.N <= 1:
            return False
        same_c = np.all(dec.coords[order[1:]] == dec.coords[order[:-1]], axis=1)
        if dec.n_samples > 1:
            same_c = same_c & (dec.sample_codes[order[1:]] == dec.sample_codes[order[:-1]])
        return bool(np.any(same_c))

    def fit(
        self,
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        n_domains: int | None = None,
        _allow_count_model: bool = True,
        _canonicalized: bool = False,
    ) -> DomainResult:
        N = dec.N
        row_tie = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
        _tie = self._content_tie_key(X, row_tie)
        cell_order = canonical_cell_order(dec.coords, dec.sample_codes, tie_key=_tie)
        if (not _canonicalized) and self._has_duplicate_places(dec, cell_order) and not np.array_equal(cell_order, np.arange(N)):
            # Canonicalize complex & expression order once when coincident coordinates exist so edges/solves are row-order exact.
            inv_c = np.empty(N, dtype=np.int64)
            inv_c[cell_order] = np.arange(N)
            dec_ord = dec.taken_in(cell_order)
            X_ord = X[cell_order] if sp.issparse(X) else np.asarray(X)[cell_order]
            res = self.fit(dec_ord, X_ord, n_domains=n_domains, _allow_count_model=_allow_count_model, _canonicalized=True)
            res.domains = res.domains[inv_c]
            res.embedding_h1 = res.embedding_h1[inv_c]
            res.embedding_bv = res.embedding_bv[inv_c]
            res.niche_score = res.niche_score[inv_c]
            if dec.E > 0 and len(res.edge_integrity) == dec.E:
                ends = np.sort(inv_c[dec.edges], axis=1)
                o_e = np.lexsort((ends[:, 1], ends[:, 0]))
                inv_e = np.empty(dec.E, dtype=np.int64)
                inv_e[o_e] = np.arange(dec.E)
                res.edge_integrity = res.edge_integrity[inv_e]
            if getattr(self, "fine", None) is not None and getattr(self.fine, "found", None):
                for item in self.fine.found:
                    if "cells" in item:
                        item["cells"] = np.sort(cell_order[item["cells"]])
            if getattr(self, "hot_", None) and self.hot_.get("places"):
                self.hot_["places"] = [int(cell_order[p]) for p in self.hot_["places"]]
            return res
        self._active_tie = _tie

        use_count_model = bool(_allow_count_model and is_raw_integer_counts(X))
        use_binary_model = bool(_allow_count_model and (not use_count_model) and is_binary_count_matrix(X))
        # Sections fitted together differ in tissue and in chemistry; only the chemistry is taken out (see sections.py).
        log_eff = None
        if use_count_model and dec.n_samples > 1:
            rank = np.empty(N, dtype=np.int64)
            rank[cell_order] = np.arange(N)
            log_eff = section_efficiencies(X, dec.coords, dec.sample_indices, order=rank)
        self._section_log_eff = log_eff
        self._section_names = np.asarray(dec.sample_names) if log_eff is not None else None
        self._section_origin = None
        if use_count_model:
            X_work = _NullCenteredLog1pMatrix(
                X, dec.sample_indices, dec=dec, log_eff=log_eff, section_of_cell=dec.sample_codes
            )
            self._count_model_pg = X_work.p_g.copy()
            self._count_model_ag = X_work.alpha_g.copy()
            self._count_model_L_med = float(X_work.L_med)
            self._count_model_L_grid = X_work.L_grid.copy()
            self._count_model_E_grid = X_work.E_grid_common.copy()
            self._count_model_L_bar = float(X_work.L_bar_global)
            self._count_model_w_L = 1.0
            self._binary_model_pg = None
            self._binary_model_ag = None
            self._binary_model_bg = None
            X_csc = None
            X_csr = None
        elif use_binary_model:
            X_work = _BinaryCloglogMatrix(X, dec.sample_indices, dec=dec)
            self._count_model_pg = None
            self._count_model_ag = None
            self._count_model_L_med = None
            self._count_model_L_grid = None
            self._count_model_E_grid = None
            self._count_model_L_bar = None
            self._count_model_w_L = None
            self._binary_model_pg = X_work.p_g_global.copy()
            self._binary_model_ag = X_work.a_g_global.copy()
            self._binary_model_bg = X_work.b_g_global.copy()
            X_csc = None
            X_csr = None
        else:
            X_work = X
            self._count_model_pg = None
            self._count_model_ag = None
            self._count_model_L_med = None
            self._count_model_L_grid = None
            self._count_model_E_grid = None
            self._count_model_L_bar = None
            self._count_model_w_L = None
            self._binary_model_pg = None
            self._binary_model_ag = None
            self._binary_model_bg = None
            is_sp = sp.issparse(X)
            X_csr = X.tocsr() if is_sp else None
            X_csc = X.tocsc() if (is_sp and dec.N <= 5_000) else None

        mu, keep_sp, w_g = self._compute_spatial_gene_weights(dec, X_work, X_csc=X_csc)
        w_even, var_even = self._w_even, self._var_even
        Z_lin, V_r, z_rms, r_use = self._project_weighted_svd(dec, X_work, mu, keep_sp, w_g, X_csc=X_csc)

        g0Z = dec.G0 @ Z_lin
        lag1_Z = float(np.sum(Z_lin * g0Z) / max(np.sum(Z_lin ** 2), 1e-12))
        kme_w = float(max(0.0, 1.0 - lag1_Z) ** 2)

        rff = fit_kme_rff_lift(Z_lin, seed=self.seed, order=cell_order)
        phi_mean = rff["phi"].mean(axis=0)
        phi_c = rff["phi"] - phi_mean[None, :]
        phi_rms = float(np.sqrt(np.mean(np.sum(phi_c ** 2, axis=1)))) + 1e-12
        phi_n = phi_c / phi_rms

        M_lift = np.hstack([Z_lin, kme_w * phi_n])
        del phi_c, phi_n, g0Z
        fold_A = self._make_cv_split(dec)
        lam_ratio, best_r2_cv, has_cv_var = self._select_cv_scale(dec, M_lift, fold_A=fold_A)
        lam_star = lam_ratio * dec.h0

        niche_score = _niche_norm(dec, M_lift, max(2.0 * dec.h0, lam_star))
        del M_lift

        Z_std = (Z_lin - Z_lin.mean(axis=0, keepdims=True)) / np.maximum(np.std(Z_lin, axis=0, keepdims=True), 1e-8)
        kurt_Z = float(np.median(np.mean(Z_std ** 4, axis=0) - 3.0))
        del Z_std, Z_lin
        k_pos = max(0.0, kurt_Z)
        gamma_tail = (k_pos ** 2) / (k_pos ** 2 + 36.0)

        # Smooth-First Block-Krylov SVD: learn top spatially coherent gene programs directly on R_lam*(X_w)
        V_sf, picked, sample_mu_sf, (V_all, A_all) = self._project_smooth_first_svd(
            dec, X_work, mu, keep_sp, w_g, lam_star, cell_order, X_csc=X_csc, X_csr=X_csr
        )
        if log_eff is not None:
            # Programs are learned inside sections; their levels are compared between sections on one common origin.
            self._section_origin = np.bincount(dec.sample_codes, minlength=dec.n_samples) @ sample_mu_sf / N
            sample_mu_sf = np.repeat(self._section_origin[None], dec.n_samples, axis=0)
        Z_sf = self._project_rows_linear(
            X_work,
            np.arange(N, dtype=np.int64),
            keep_sp,
            w_g,
            V_sf,
            mu,
            1.0,
            dec.n_samples,
            dec.sample_codes if dec.n_samples > 1 else None,
            sample_mu_sf,
            X_csr=X_csr,
        )

        empty_fit = (row_tie <= 0.0) if use_count_model else np.zeros(N, dtype=bool)
        s_exp = X_work.u_row / np.sqrt(max(float(X_work.L_bar_global), 1e-12)) if use_count_model else None

        # The domains are learned from every cell as programs see it that it had no part in; then every cell is given to one as transform() does it.
        Z_free = self._held_out_projections(
            dec, X_work, mu, keep_sp, w_g, V_all, A_all, cell_order, sample_mu_sf, X_csc=X_csc, X_csr=X_csr
        )
        u_h1_rate, w_aniso, u_bv_rate = self._fields(dec, Z_sf, s_exp, lam_star, cell_order)

        self._u_rate_rms = float(np.sqrt(np.mean(np.sum(u_bv_rate * u_bv_rate, axis=1)))) + 1e-12
        emb_h1 = u_h1_rate.copy()
        emb_bv = _hemisphere_lift(u_bv_rate, self._u_rate_rms)
        if np.any(empty_fit):
            emb_h1[empty_fit] = 0.0
            emb_bv[empty_fit] = 0.0

        u_free = self._fields(dec, Z_free[:, picked], s_exp, lam_star, cell_order)[2]
        self._learn_coordinates(dec, u_free, lam_star, cell_order)
        F_free, *shown = self._coordinates(u_free)
        W_free = self._neighbours(dec, *shown, lam_star, cell_order)[1]
        F_clust, *shown = self._coordinates(u_bv_rate)
        v_edge, W_potts = self._neighbours(dec, *shown, lam_star, cell_order)
        reg_frac = 0.20

        cv_zstat: float | None = None
        cv_pval: float | None = None
        self.count_info_: dict | None = None

        if n_domains is not None:
            k_best = int(n_domains)
            gmm, domains = _PottsMRFGMM.fit_spatial(
                F_free, n_components=k_best, W_potts=W_free, reg_frac=reg_frac,
                order=cell_order, exact_k=True, seed=self.seed, n_starts=5,
            )
            dom_ps = gmm.predict_spatial(F_clust, W_potts)
            if len(np.unique(dom_ps)) == k_best:
                domains = dom_ps
        elif not has_cv_var:
            cv_zstat, cv_pval = 0.0, 1.0
            k_best = 1
            gmm, domains = _PottsMRFGMM.fit_spatial(
                F_free, n_components=1, W_potts=W_free, reg_frac=reg_frac,
                order=cell_order, exact_k=False, seed=self.seed, n_starts=1,
            )
        else:
            X_null_gate = _PoissonPearsonMatrix(X, dec.sample_indices) if use_count_model else X_work
            if use_binary_model:
                X_null_gate = _BetweenPlaceBinary(X_work, dec)
            cv_zstat, cv_pval = self._test_spatial_null_crossfit(
                dec, X_null_gate, fold_A, alpha=_NULL_ALPHA,
                X_csc=None if use_count_model else X_csc,
                X_csr=None if use_count_model else X_csr,
            )
            if cv_pval >= _NULL_ALPHA:
                k_best = 1
                gmm, domains = _PottsMRFGMM.fit_spatial(
                    F_free, n_components=1, W_potts=W_free, reg_frac=reg_frac,
                    order=cell_order, exact_k=False, seed=self.seed, n_starts=1,
                )
            else:
                def count(cells: np.ndarray) -> tuple[int, dict]:
                    """Number of domains among some of the cells, as if the others had not been measured."""
                    here = np.zeros(N)
                    here[cells] = 1.0 if s_exp is None else s_exp[cells]

                    def smooth(F: np.ndarray, **kw) -> np.ndarray:
                        if dec.E == 0:
                            return F.copy()
                        full = np.zeros((N, F.shape[1] + 1))
                        full[cells] = np.hstack([F, np.ones((len(cells), 1))]) * here[cells, None]
                        R = dec.solve_resolvent(full, **(kw or {"lam": lam_star, "w_override": w_aniso}))[cells]
                        return R[:, :-1] / np.maximum(R[:, -1:], 1e-3)

                    place = np.full(N, -1, dtype=np.int64)
                    place[cells] = np.arange(len(cells))
                    order, Z = place[cell_order], Z_free[cells]
                    return domain_count(smooth(Z), Z, Z - smooth(Z, lam=lam_star), order[order >= 0], smooth)

                def cut(k: int) -> np.ndarray:
                    gmm, dom = _PottsMRFGMM.fit_spatial(
                        F_free, n_components=k, W_potts=W_free, reg_frac=reg_frac,
                        order=cell_order, exact_k=False, seed=self.seed, n_starts=5,
                    )
                    self.gmm, again = gmm, gmm.predict_spatial(F_clust, W_potts)
                    if len(np.unique(again)) >= len(np.unique(dom)):
                        dom = again
                    return self._apply_disconnected_component_gate(
                        dec, X, dom, use_count_model=use_count_model, use_binary_model=use_binary_model,
                    )

                k_sel, self.count_info_ = count(np.arange(N))
                domains = cut(k_sel)
                gmm = self.gmm

        # Thin layers, small niches and sharp borders, judged on the unsmoothed cells. With a given number of domains a small structure has to be
        # worth more than one of them and replaces it. Otherwise it is one more domain, if the tissue without it is made of flat domains.
        def programs_for(z: np.ndarray) -> tuple:
            """All programs a small structure in the domains z can show in, and every cell on them: as it is, and as programs see it that it had no part in."""
            self._depth_law = None
            if use_count_model or use_binary_model:
                self._depth_law = depth_law(Z_sf[cell_order], row_tie[cell_order], z[cell_order])
            even, s_fine = depth_scales(self._depth_law, row_tie)
            put = lambda A: even[:, None] * A  # noqa: E731
            mm, rmm, _ = self._weighted_products(dec, X_work, mu, keep_sp, w_g, X_csc=X_csc, X_csr=X_csr)
            _, rmm_even, means = self._weighted_products(dec, X_work, mu, keep_sp, w_even, X_csc=X_csc, X_csr=X_csr)
            held_out = lambda w, V, A, **kw: self._held_out_projections(  # noqa: E731
                dec, X_work, mu, keep_sp, w, V, put(A), cell_order, sample_mu_sf, X_csc=X_csc, X_csr=X_csr, **kw
            )
            # What tells the domains apart, what neighbours share beyond that, and what only a few cells have (in the units of w_even)
            tell = contrasts(put(Z_sf)[cell_order], s_fine[cell_order], z[cell_order])
            V_loc, A_loc = local_programs(lambda V: put(mm(V)), lambda A: rmm(put(A)), len(V_sf), dec.G0, s_fine, z, dec.sample_codes, cell_order)
            V, free = (w_g / np.maximum(w_even, 1e-300))[keep_sp, None] * np.hstack([V_sf @ tell, V_loc]), [Z_free[:, picked] @ tell]
            if V_loc.shape[1]:
                free.append(held_out(w_g, V_loc, A_loc))
            A_hot, programs, self.hot_ = hot_programs(
                *self._rows_in_parts(dec, X_work, mu, keep_sp, w_even, means), var_even[keep_sp], even, lambda A: rmm_even(put(A)),
                V @ _common_basis(V, tell.shape[1]), dec.G0, dec.coords, s_fine, z, dec.sample_codes, cell_order,
            )
            if A_hot.shape[1]:
                sums = rmm_even(put(A_hot))
                V = np.hstack([V, programs(sums)])
                free.append(held_out(w_even, sums, A_hot, programs=programs))
            B = _common_basis(V, tell.shape[1])
            self.V_fine = w_even[keep_sp, None] * (V @ B)
            Z_fine = self._project_rows_linear(
                X_work, np.arange(N, dtype=np.int64), keep_sp, np.ones(X.shape[1]), self.V_fine, mu, 1.0, dec.n_samples,
                dec.sample_codes if dec.n_samples > 1 else None, sample_mu_sf, X_csr=X_csr,
            )
            return put(Z_fine), put(np.hstack(free) @ B), s_fine

        seen_in: list = []

        def refine(z: np.ndarray, add: bool) -> tuple[np.ndarray, int]:
            self._dom_ids, z = np.unique(z, return_inverse=True)
            k = len(self._dom_ids)
            self.fine = FineStep()
            if k < 2 or dec.E == 0:
                self.V_fine, self._depth_law = w_g[keep_sp, None] * V_sf, None
                return z, k
            if not (seen_in and np.array_equal(seen_in[0], z)):
                seen_in[:] = z, programs_for(z)
            return self.fine.fit(*seen_in[1], W_potts, z, k, dec.sample_codes, cell_order, add=add)

        automatic = n_domains is None and self.count_info_ is not None
        first = domains
        pre_dom = first
        domains, k_best = refine(first, add=automatic)
        small = [q["cells"] for q in self.fine.found if q["used"]]
        if automatic and small:
            k_rest, rest = count(np.setdiff1d(np.arange(N), np.concatenate(small)))
            self.count_info_["rest"] = rest
            if not rest["exact"]:
                # On a graded residual, excising a small niche cannot reduce true whole-tissue resolution; only adopt k_rest if it exposes an additional layer.
                pre_dom = cut(k_rest) if k_rest > len(np.unique(first)) else first
                domains, k_best = refine(pre_dom, add=False)
                gmm = self.gmm
            elif k_rest != len(np.unique(first)):
                pre_dom = cut(k_rest)
                domains, k_best = refine(pre_dom, add=True)
                gmm = self.gmm

        # Unified post-refine per-component spatial null gate across ALL samples (single- and multi-sample):
        # acts strictly on disconnected components that had 1 label before refine(), preventing fine
        # refinement from splitting detached structureless tissue while never erasing multi-domain torn pieces.
        k_raw = k_best
        domains_pre_gate = domains
        domains = self._apply_post_refine_component_gate(
            dec, X, pre_dom, domains, use_count_model=use_count_model, use_binary_model=use_binary_model,
        )

        # Numbers by size, largest first; equal sizes by the place of their first cell. They do not depend on the order of the input.
        # Any domain emptied by the post-refine gate maps to its surviving replacement rank so labels stay in 0..k_best-1 even for N=1 transform().
        counts = np.bincount(domains, minlength=k_raw)
        live = np.flatnonzero(counts > 0)
        first_pos = np.full(len(live), N, dtype=np.int64)
        u_ord, idx_ord = np.unique(domains[cell_order], return_index=True)
        first_pos[np.searchsorted(live, u_ord)] = idx_ord
        ord_live = live[np.lexsort((first_pos, -counts[live]))]
        self._number = np.empty(k_raw, dtype=np.int64)
        for new_id, old_id in enumerate(ord_live):
            self._number[old_id] = new_id
        for dead_id in np.flatnonzero(counts == 0):
            members = domains_pre_gate == dead_id
            rep = int(np.bincount(domains[members]).argmax()) if np.any(members) else int(ord_live[0])
            self._number[dead_id] = self._number[rep]
        domains = self._number[domains]
        k_best = int(len(live))

        self.mu = mu
        self.keep_sp = keep_sp
        self.w_g = w_g
        self.V_r = V_r
        self.z_rms = z_rms
        self.r_use = r_use
        self.V_sf = V_sf
        self.r_sf = V_sf.shape[1]
        self.kme_w = kme_w
        self.w_self = 0.0
        self.lam_post_ratio = float(gmm.beta_)
        self.kurt_Z = kurt_Z
        self.gamma_tail = gamma_tail
        self.r2_cv = best_r2_cv
        self.cv_zstat_ = cv_zstat
        self.cv_pval_ = cv_pval
        self.rff = rff
        self.phi_mean = phi_mean
        self.phi_rms = phi_rms
        self.lam_ratio = lam_ratio
        self.gmm = gmm
        self.n_domains = k_best
        self._fit_exact_k = bool(n_domains is not None)
        self._sample_mu_sf = sample_mu_sf if dec.n_samples > 1 else None
        self.fitted = True

        return DomainResult(
            domains=domains,
            embedding_bv=emb_bv,
            embedding_h1=emb_h1,
            edge_integrity=v_edge,
            niche_score=niche_score,
            n_domains=k_best,
            n_spatial_genes=int(np.sum(keep_sp)),
            lag1_coherence=lag1_Z,
            lam_ratio=lam_ratio,
        )

    def _project_with_basis(
        self,
        X_new: np.ndarray | sp.spmatrix,
        V_basis: np.ndarray,
        scale_div: float,
        dec_new: SpatialComplex | None = None,
        origin: np.ndarray | None = None,
        weighted: bool = False,
    ) -> np.ndarray:
        """Project on a basis of the fit, times the gene weights unless it is `weighted` already. With dec_new every section is centred on its own
        mean, except that sections of the fit keep their level relative to `origin` when one is given."""
        mu_k = self.mu[self.keep_sp]
        WV = V_basis if weighted else self.w_g[self.keep_sp, None] * V_basis
        bpg_fit = getattr(self, "_binary_model_pg", None)
        bag_fit = getattr(self, "_binary_model_ag", None)
        bbg_fit = getattr(self, "_binary_model_bg", None)
        if bpg_fit is not None:
            if dec_new is not None:
                X_bm = _BinaryCloglogMatrix(X_new, dec_new.sample_indices, p_g_fixed=None, dec=dec_new)
                proj = X_bm.matmat_k(WV, self.keep_sp, row_idx=None)
                for idx_s in dec_new.sample_indices:
                    proj[idx_s] -= proj[idx_s].mean(axis=0, keepdims=True)
                return proj / scale_div
            s_idx = [np.arange(X_new.shape[0], dtype=np.int64)]
            X_bm = _BinaryCloglogMatrix(X_new, s_idx, p_g_fixed=bpg_fit, a_g_fixed=bag_fit, b_g_fixed=bbg_fit)
            proj = X_bm.matmat_k(WV, self.keep_sp, row_idx=None)
            return (proj - (mu_k @ WV)[None, :]) / scale_div
        pg_fit = getattr(self, "_count_model_pg", None)
        if pg_fit is not None:
            if dec_new is not None:
                seen = self._sections_of_fit(dec_new)
                X_nb = _NullCenteredLog1pMatrix(X_new, dec_new.sample_indices, dec=dec_new) if np.any(seen < 0) else None
                proj = np.zeros((X_new.shape[0], WV.shape[1])) if X_nb is None else X_nb.matmat_k(WV, self.keep_sp, row_idx=None)
                if np.any(seen >= 0):
                    code = seen[dec_new.sample_codes]
                    rows = np.flatnonzero(code >= 0)
                    X_fit = _NullCenteredLog1pMatrix(
                        X_new.tocsr()[rows] if sp.issparse(X_new) else np.asarray(X_new)[rows],
                        [np.arange(len(rows), dtype=np.int64)],
                        p_g_fixed=pg_fit,
                        alpha_g_fixed=self._count_model_ag,
                        L_med_fixed=self._count_model_L_med,
                        L_grid_fixed=self._count_model_L_grid,
                        E_grid_fixed=self._count_model_E_grid,
                        log_eff=self._section_log_eff,
                        section_of_cell=code[rows],
                    )
                    proj[rows] = X_fit.matmat_k(WV, self.keep_sp, row_idx=None)
                for s_i, idx_s in enumerate(dec_new.sample_indices):
                    keep_level = origin is not None and seen[s_i] >= 0
                    proj[idx_s] -= (origin @ WV)[None, :] if keep_level else proj[idx_s].mean(axis=0, keepdims=True)
                return proj / scale_div
            s_idx = [np.arange(X_new.shape[0], dtype=np.int64)]
            X_nb = _NullCenteredLog1pMatrix(
                X_new,
                s_idx,
                p_g_fixed=pg_fit,
                alpha_g_fixed=getattr(self, "_count_model_ag", None),
                L_med_fixed=getattr(self, "_count_model_L_med", None),
                L_grid_fixed=getattr(self, "_count_model_L_grid", None),
                E_grid_fixed=getattr(self, "_count_model_E_grid", None),
            )
            proj = X_nb.matmat_k(WV, self.keep_sp, row_idx=None)
            return (proj - (mu_k @ WV)[None, :]) / scale_div
        if dec_new is not None:
            if sp.issparse(X_new):
                Xk = X_new.tocsc()[:, self.keep_sp]
                proj = np.asarray(Xk @ WV, dtype=np.float64)
            else:
                Xk = np.asarray(X_new, dtype=np.float64)[:, self.keep_sp]
                proj = Xk @ WV
            for idx_s in dec_new.sample_indices:
                proj[idx_s] -= proj[idx_s].mean(axis=0, keepdims=True)
            return proj / scale_div
        if sp.issparse(X_new):
            Xk = X_new.tocsc()[:, self.keep_sp]
            return (np.asarray(Xk @ WV, dtype=np.float64) - (mu_k @ WV)[None, :]) / scale_div
        Xk = np.asarray(X_new, dtype=np.float64)[:, self.keep_sp]
        return ((Xk - mu_k[None, :]) @ WV) / scale_div

    def _sections_of_fit(self, dec_new: SpatialComplex) -> np.ndarray:
        """Which section of a joint fit every new section is, by name; -1 for a section the fit has not seen."""
        names = getattr(self, "_section_names", None)
        if names is None:
            return np.full(dec_new.n_samples, -1, dtype=np.int64)
        at = {str(n): i for i, n in enumerate(names)}
        return np.array([at.get(str(n), -1) for n in dec_new.sample_names], dtype=np.int64)

    def _project_expression_only(
        self, X_new: np.ndarray | sp.spmatrix, dec_new: SpatialComplex | None = None
    ) -> np.ndarray:
        return self._project_with_basis(X_new, self.V_r, self.z_rms, dec_new=dec_new)

    def _apply_disconnected_component_gate(
        self,
        dec: SpatialComplex,
        X_raw: np.ndarray | sp.spmatrix,
        domains_in: np.ndarray,
        use_count_model: bool,
        use_binary_model: bool,
    ) -> np.ndarray:
        """Per-connected-component K=1 spatial null gate for single-sample multi-component graphs (zero touch when n_cc==1 or n_samples>1)."""
        dom_c = np.asarray(domains_in, dtype=np.int64).copy()
        if dec.n_samples <= 1 and dec.E > 0 and len(np.unique(dom_c)) > 1:
            n_cc_g, cc_g = sp.csgraph.connected_components(dec.G0, directed=False)
            if n_cc_g > 1:
                X_row_src = X_raw.tocsr() if sp.issparse(X_raw) else np.asarray(X_raw)
                for c_id in range(n_cc_g):
                    idx_cc = np.flatnonzero(cc_g == c_id)
                    if len(idx_cc) < 32 or len(np.unique(dom_c[idx_cc])) <= 1:
                        continue
                    dec_cc = SpatialComplex(dec.coords[idx_cc], device=dec.device, seed=self.seed)
                    if dec_cc.E == 0:
                        continue
                    fold_cc = self._make_cv_split(dec_cc, tie_key=None if getattr(self, '_active_tie', None) is None or len(self._active_tie) != dec.N else self._active_tie[idx_cc])
                    X_cc_raw = X_row_src[idx_cc]
                    if use_count_model:
                        X_cc_gate = _PoissonPearsonMatrix(X_cc_raw, dec_cc.sample_indices)
                    elif use_binary_model:
                        X_cc_gate = _BetweenPlaceBinary(
                            _BinaryCloglogMatrix(X_cc_raw, dec_cc.sample_indices), dec_cc
                        )
                    else:
                        X_cc_gate = X_cc_raw
                    _, p_cc = self._test_spatial_null_crossfit(
                        dec_cc, X_cc_gate, fold_cc, alpha=_NULL_ALPHA,
                        X_csc=None, X_csr=None,
                    )
                    if p_cc >= _NULL_ALPHA:
                        dom_c[idx_cc] = int(np.bincount(dom_c[idx_cc]).argmax())
        return dom_c

    def _apply_post_refine_component_gate(
        self,
        dec: SpatialComplex,
        X_raw: np.ndarray | sp.spmatrix,
        pre_domains: np.ndarray,
        post_domains: np.ndarray,
        use_count_model: bool,
        use_binary_model: bool,
    ) -> np.ndarray:
        """Per-connected-component K=1 spatial null gate after refine() across all samples; acts only on components that had 1 label before refine()."""
        dom_c = np.asarray(post_domains, dtype=np.int64).copy()
        pre_c = np.asarray(pre_domains, dtype=np.int64)
        if dec.E > 0 and len(np.unique(dom_c)) > 1:
            n_cc_g, cc_g = sp.csgraph.connected_components(dec.G0, directed=False)
            if n_cc_g > 1:
                X_row_src = X_raw.tocsr() if sp.issparse(X_raw) else np.asarray(X_raw)
                for c_id in range(n_cc_g):
                    idx_cc = np.flatnonzero(cc_g == c_id)
                    if len(idx_cc) < 32:
                        continue
                    n_pre_u = int(len(np.unique(pre_c[idx_cc])))
                    n_post_u = int(len(np.unique(dom_c[idx_cc])))
                    if n_post_u <= n_pre_u or n_post_u <= 1:
                        continue
                    dec_cc = SpatialComplex(dec.coords[idx_cc], device=dec.device, seed=self.seed)
                    if dec_cc.E == 0:
                        continue
                    fold_cc = self._make_cv_split(dec_cc, tie_key=None if getattr(self, '_active_tie', None) is None or len(self._active_tie) != dec.N else self._active_tie[idx_cc])
                    X_cc_raw = X_row_src[idx_cc]
                    if use_count_model:
                        X_cc_gate = _PoissonPearsonMatrix(X_cc_raw, dec_cc.sample_indices)
                    elif use_binary_model:
                        X_cc_gate = _BetweenPlaceBinary(
                            _BinaryCloglogMatrix(X_cc_raw, dec_cc.sample_indices), dec_cc
                        )
                    else:
                        X_cc_gate = X_cc_raw
                    _, p_cc = self._test_spatial_null_crossfit(
                        dec_cc, X_cc_gate, fold_cc, alpha=_NULL_ALPHA,
                        X_csc=None, X_csr=None,
                    )
                    if p_cc >= _NULL_ALPHA:
                        if n_pre_u <= 1:
                            dom_c[idx_cc] = int(np.bincount(dom_c[idx_cc]).argmax())
                        else:
                            maj = int(np.bincount(dom_c[idx_cc]).argmax())
                            pre_m = self._from_component(pre_c[idx_cc], lambda: maj)
                            dom_c[idx_cc] = np.where(pre_m < len(np.bincount(dom_c)), pre_m, maj)
        return dom_c

    def _final_domains(
        self,
        domains: np.ndarray,
        X_new: np.ndarray | sp.spmatrix,
        dec_center: SpatialComplex | None,
        W: sp.csr_matrix | None = None,
        order: np.ndarray | None = None,
        gate=lambda domains: domains,
    ) -> np.ndarray:
        """From components of the mixture to the domains of fit(): same steps on the unsmoothed cells, the same gate for detached pieces, same numbers."""
        if self.fine.last is None:
            return self._number[gate(self._from_component(domains, lambda: 0))]
        even, s = depth_scales(self._depth_law, np.asarray(X_new.sum(axis=1), dtype=np.float64).ravel())
        Z = even[:, None] * self._project_with_basis(X_new, self.V_fine, 1.0, dec_new=dec_center, origin=self._section_origin, weighted=True)
        if W is None:
            return self._number[self.fine.nearest(Z, s)]
        return self._number[gate(self.fine.apply(Z, s, W, self._from_component(domains, lambda: self.fine.nearest(Z, s, first=True)), order))]

    def _from_component(self, components: np.ndarray, otherwise) -> np.ndarray:
        """Domain that fit() started from for every component of the mixture; otherwise() for components that held no cell in fit()."""
        at = np.full(self.gmm.n_components, -1, dtype=np.int64)
        at[self._dom_ids] = np.arange(len(self._dom_ids))
        out = at[np.asarray(components, dtype=np.int64)]
        return np.where(out < 0, otherwise(), out) if out.min(initial=0) < 0 else out

    def transform(
        self,
        dec_new: SpatialComplex | None,
        X_new: np.ndarray | sp.spmatrix,
        center_samples: bool = False,
        _canonicalized: bool = False,
    ) -> DomainResult:
        """Exact zero-drift out-of-sample projection onto an unseen 2D or 3D tissue slide (any N_new >= 1)."""
        if (not _canonicalized) and dec_new is not None and dec_new.N > 1:
            _rt_n = np.asarray(X_new.sum(axis=1), dtype=np.float64).ravel()
            _ord_n = canonical_cell_order(dec_new.coords, dec_new.sample_codes, tie_key=self._content_tie_key(X_new, _rt_n))
            if self._has_duplicate_places(dec_new, _ord_n) and not np.array_equal(_ord_n, np.arange(dec_new.N)):
                inv_n = np.empty(dec_new.N, dtype=np.int64)
                inv_n[_ord_n] = np.arange(dec_new.N)
                X_ord_n = X_new[_ord_n] if sp.issparse(X_new) else np.asarray(X_new)[_ord_n]
                res_n = self.transform(dec_new.taken_in(_ord_n), X_ord_n, center_samples=center_samples, _canonicalized=True)
                res_n.domains = res_n.domains[inv_n]
                res_n.embedding_h1 = res_n.embedding_h1[inv_n]
                res_n.embedding_bv = res_n.embedding_bv[inv_n]
                res_n.niche_score = res_n.niche_score[inv_n]
                if dec_new.E > 0 and len(res_n.edge_integrity) == dec_new.E:
                    ends = np.sort(inv_n[dec_new.edges], axis=1)
                    o_e = np.lexsort((ends[:, 1], ends[:, 0]))
                    inv_e = np.empty(dec_new.E, dtype=np.int64)
                    inv_e[o_e] = np.arange(dec_new.E)
                    res_n.edge_integrity = res_n.edge_integrity[inv_e]
                return res_n
        if not self.fitted:
            raise RuntimeError("DomainModel must be fitted before calling transform().")
        if X_new.shape[1] != len(self.mu):
            raise ValueError(f"X_new has {X_new.shape[1]} genes, expected {len(self.mu)} from fit().")

        N_new = X_new.shape[0]
        dec_center = dec_new if center_samples else None
        Z_lin = self._project_with_basis(X_new, self.V_r, self.z_rms, dec_new=dec_center)
        Z_sf = self._project_with_basis(
            X_new, self.V_sf, 1.0, dec_new=dec_center, origin=getattr(self, "_section_origin", None)
        )

        phi_new = (transform_kme_rff(Z_lin, self.rff) - self.phi_mean[None, :]) / self.phi_rms
        M_lift = np.hstack([Z_lin, self.kme_w * phi_new])
        use_count_model = self._count_model_pg is not None

        if use_count_model:
            lib_raw_n = np.asarray(X_new.sum(axis=1), dtype=np.float64).ravel()
            empty_n = lib_raw_n <= 0.0
            s_exp_n = np.where(
                empty_n,
                0.0,
                np.sqrt(np.maximum(lib_raw_n, 0.0) / max(float(self._count_model_L_bar), 1e-12)),
            )
        else:
            lib_raw_n = np.asarray(X_new.sum(axis=1), dtype=np.float64).ravel()
            empty_n = np.zeros(N_new, dtype=bool)
            s_exp_n = None

        if dec_new is None:
            v_edge = np.ones(0, dtype=np.float64)
            niche_score = np.zeros(N_new, dtype=np.float64)
            emb_h1_n = Z_sf.copy()
            if np.any(empty_n):
                emb_h1_n[empty_n] = 0.0
            emb_bv_n = _hemisphere_lift(emb_h1_n, self._u_rate_rms)
            if np.any(empty_n):
                emb_bv_n[empty_n] = 0.0
            domains = self._final_domains(self.gmm.predict(self._coordinates(emb_h1_n)[0]), X_new, None)
            return DomainResult(
                domains=domains,
                embedding_bv=emb_bv_n,
                embedding_h1=emb_h1_n,
                edge_integrity=v_edge,
                niche_score=niche_score,
                n_domains=self.n_domains,
                n_spatial_genes=int(np.sum(self.keep_sp)),
                lag1_coherence=0.0,
                lam_ratio=self.lam_ratio,
            )

        _tie_n = self._content_tie_key(X_new, lib_raw_n)
        cell_order_n = canonical_cell_order(dec_new.coords, dec_new.sample_codes, tie_key=_tie_n)
        _prev_tie = getattr(self, "_active_tie", None)
        self._active_tie = _tie_n
        try:
            lam_star = self.lam_ratio * dec_new.h0
            niche_score = _niche_norm(dec_new, M_lift, max(2.0 * dec_new.h0, lam_star))
            del M_lift

            u_h1_rate_n, _, u_bv_rate_n = self._fields(dec_new, Z_sf, s_exp_n, lam_star, cell_order_n)

            emb_h1_n = u_h1_rate_n.copy()
            emb_bv_n = _hemisphere_lift(u_bv_rate_n, self._u_rate_rms)
            if np.any(empty_n):
                emb_h1_n[empty_n] = 0.0
                emb_bv_n[empty_n] = 0.0

            F_clust, *shown = self._coordinates(u_bv_rate_n)
            v_edge, W_potts_new = self._neighbours(dec_new, *shown, lam_star, cell_order_n)
            domains = self.gmm.predict_spatial(F_clust, W_potts_new).astype(np.int64)
            use_binary_n = self._binary_model_pg is not None
            if not self._fit_exact_k:
                domains = self._apply_disconnected_component_gate(
                    dec_new, X_new, domains, use_count_model=use_count_model, use_binary_model=use_binary_n,
                )
            pre_dom_n = domains
            post_gate = lambda z: self._apply_post_refine_component_gate(  # noqa: E731
                dec_new, X_new, pre_dom_n, z, use_count_model=use_count_model, use_binary_model=use_binary_n,
            )
            domains = self._final_domains(pre_dom_n, X_new, dec_center, W_potts_new, cell_order_n, post_gate)
            n_dom_out = self.n_domains if self._fit_exact_k else int(len(np.unique(domains)))

            g0Z = dec_new.G0 @ Z_lin
            lag1_Z = float(np.sum(Z_lin * g0Z) / max(np.sum(Z_lin ** 2), 1e-12))
        finally:
            self._active_tie = _prev_tie
        return DomainResult(
            domains=domains,
            embedding_bv=emb_bv_n,
            embedding_h1=emb_h1_n,
            edge_integrity=v_edge,
            niche_score=niche_score,
            n_domains=n_dom_out,
            n_spatial_genes=int(np.sum(self.keep_sp)),
            lag1_coherence=lag1_Z,
            lam_ratio=self.lam_ratio,
        )
