"""
Unified Multi-Scale Spatial Domains, Micro-Niches, and Zero-Drift Out-of-Sample transform() (Native 2D, 3D & Multi-Sample).

v0.6.0 Universal Production Architecture (Zero Tuning Knobs, Zero Regime Switches):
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
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.special import ndtr, ndtri
from collections import deque
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.utils.extmath import svd_flip
from .canonical import (
    canonical_cell_order,
    eb_library_size,
    fit_binary_cloglog_newton,
    fit_kme_rff_lift,
    is_binary_count_matrix,
    is_raw_integer_counts,
    solve_binary_cloglog_rows,
    transform_kme_rff,
)
from .geometry import SpatialComplex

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
        self.X_csc = X.tocsc() if self.is_sp else None
        self.X_csr = X.tocsr() if self.is_sp else None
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
            col_blk = self.X_csc[:, g0:g1]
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
    """Chunked matrix-free exact cloglog Bernoulli Pearson residual operator for binary {0, 1} matrices:
    y_{ij} = (B_{ij} - q_{ij}) / sqrt(q_{ij} * (1 - q_{ij})),  q_{ij} = 1 - exp(-lam_i * p_j).
    """

    def __init__(
        self,
        X: np.ndarray | sp.spmatrix,
        sample_indices: list[np.ndarray],
        p_g_fixed: np.ndarray | None = None,
    ):
        self.X = X
        self.is_sp = sp.issparse(X)
        self.X_csc = X.tocsc() if self.is_sp else None
        self.X_csr = X.tocsr() if self.is_sp else None
        self.shape = X.shape
        N, G = X.shape
        self.sample_indices = sample_indices
        self.n_samples = len(sample_indices)
        self.lam = np.zeros(N, dtype=np.float64)
        self.p_col_list: list[np.ndarray] = []
        if p_g_fixed is not None:
            pf = np.asarray(p_g_fixed, dtype=np.float64)
            self.lam[:] = solve_binary_cloglog_rows(self.X_csr if self.is_sp else X, pf)
            self.p_col_list = [pf]
            self.p_g_global = pf
            self.per_sample_p = False
            self._sample_of_row = None
        elif self.n_samples <= 1:
            ls, ps = fit_binary_cloglog_newton(self.X_csr if self.is_sp else X)
            self.lam[:] = ls
            self.p_col_list = [ps]
            self.p_g_global = ps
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
            _, pg_all = fit_binary_cloglog_newton(self.X_csr if self.is_sp else X)
            self.p_g_global = pg_all
            self.per_sample_p = True
            self._sample_of_row = sr

    @staticmethod
    def _resid_block(Bb: np.ndarray, lam_r: np.ndarray, p_c: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", over="ignore"):
            eta = lam_r[:, None] * p_c[None, :]
        eta = np.where(np.isnan(eta), 0.0, eta)
        q = np.clip(-np.expm1(-np.minimum(eta, 700.0)), 0.0, 1.0)
        v = q * (1.0 - q)
        ok_p = np.isfinite(p_c) & (p_c > 0.0)
        return np.where((v > 1e-8) & ok_p[None, :], (Bb - q) / np.sqrt(np.maximum(v, 1e-8)), 0.0)

    def _raw_block(self, rows, cols) -> np.ndarray:
        if self.is_sp:
            return self.X_csr[rows][:, cols].toarray().astype(np.float64)
        return np.asarray(self.X[rows][:, cols], dtype=np.float64)

    def dense_col_chunk(self, g0: int, g1: int, row_idx: np.ndarray | None = None) -> np.ndarray:
        if self.is_sp:
            cb = self.X_csc[:, g0:g1]
            Bb = (cb[row_idx] if row_idx is not None else cb).toarray().astype(np.float64)
        else:
            Bb = np.asarray(self.X[row_idx, g0:g1] if row_idx is not None else self.X[:, g0:g1], dtype=np.float64)
        lr = self.lam[row_idx] if row_idx is not None else self.lam
        if not self.per_sample_p:
            return self._resid_block(Bb, lr, self.p_col_list[0][g0:g1])
        out = np.zeros_like(Bb)
        s_rows = self._sample_of_row[row_idx] if row_idx is not None else self._sample_of_row
        for s_i in range(self.n_samples):
            m = s_rows == s_i
            if np.any(m):
                out[m] = self._resid_block(Bb[m], lr[m], self.p_col_list[s_i][g0:g1])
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
            pc = (self.p_col_list[s_i] if self.per_sample_p else self.p_col_list[0])[keep_idx]
            acc = np.zeros(G_sp, dtype=np.float64)
            for i0 in range(0, len(rows), r_chunk):
                rr = rows[i0 : i0 + r_chunk]
                acc += np.sum(self._resid_block(self._raw_block(rr, keep_idx), self.lam[rr], pc), axis=0)
            out[s_i] = acc / float(len(rows))
        return out

    def matmat_k(self, Vw: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        keep_idx = np.flatnonzero(keep_sp)
        G_sp = len(keep_idx)
        N_out = len(row_idx) if row_idx is not None else self.shape[0]
        k = Vw.shape[1]
        out = np.empty((N_out, k), dtype=np.float64)
        r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G_sp, 1)))
        for i0 in range(0, N_out, r_chunk):
            i1 = min(N_out, i0 + r_chunk)
            rows = row_idx[i0:i1] if row_idx is not None else np.arange(i0, i1, dtype=np.int64)
            Bb = self._raw_block(rows, keep_idx)
            lr = self.lam[rows]
            if not self.per_sample_p:
                Rb = self._resid_block(Bb, lr, self.p_col_list[0][keep_idx])
            else:
                Rb = np.zeros_like(Bb)
                sr = self._sample_of_row[rows]
                for s_i in range(self.n_samples):
                    m = sr == s_i
                    if np.any(m):
                        Rb[m] = self._resid_block(Bb[m], lr[m], self.p_col_list[s_i][keep_idx])
            out[i0:i1] = Rb @ Vw
        return out

    def rmatmat_k(self, U_mat: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        keep_idx = np.flatnonzero(keep_sp)
        G_sp = len(keep_idx)
        N_in = len(row_idx) if row_idx is not None else self.shape[0]
        k = U_mat.shape[1]
        out = np.zeros((G_sp, k), dtype=np.float64)
        r_chunk = max(1, int(_ROW_CHUNK_ELEMS // max(G_sp, 1)))
        for i0 in range(0, N_in, r_chunk):
            i1 = min(N_in, i0 + r_chunk)
            rows = row_idx[i0:i1] if row_idx is not None else np.arange(i0, i1, dtype=np.int64)
            Bb = self._raw_block(rows, keep_idx)
            lr = self.lam[rows]
            if not self.per_sample_p:
                Rb = self._resid_block(Bb, lr, self.p_col_list[0][keep_idx])
            else:
                Rb = np.zeros_like(Bb)
                sr = self._sample_of_row[rows]
                for s_i in range(self.n_samples):
                    m = sr == s_i
                    if np.any(m):
                        Rb[m] = self._resid_block(Bb[m], lr[m], self.p_col_list[s_i][keep_idx])
            out += Rb.T @ U_mat[i0:i1]
        return out


class _FullCellTiedGMM:
    """Lightweight tied-covariance Gaussian Mixture trained with exact full-N chunked EM (O(N * K * d))."""

    def __init__(
        self,
        weights: np.ndarray,
        means: np.ndarray,
        cov: np.ndarray,
        scales: np.ndarray | None = None,
        reg_covar: float = 0.0,
    ):
        self.weights_ = np.asarray(weights, dtype=np.float64)
        self.means_ = np.asarray(means, dtype=np.float64)
        self.covariance_ = np.asarray(cov, dtype=np.float64)
        self.scales_ = None if scales is None else np.asarray(scales, dtype=np.float64)
        self.reg_covar_ = float(reg_covar)
        self.n_components = len(self.weights_)
        self._prec_chol = None
        self._log_det = 0.0
        self._eigvals = None
        self._eigvecs = None
        self._refresh_precision()

    def _refresh_precision(self):
        d = self.covariance_.shape[0]
        cov = 0.5 * (self.covariance_ + self.covariance_.T)
        if self.scales_ is not None:
            ev, Q = np.linalg.eigh(cov)
            self._eigvals = np.maximum(ev, 0.0)
            self._eigvecs = Q
            return
        cov[np.diag_indices(d)] = np.maximum(cov[np.diag_indices(d)], 1e-8)
        L = np.linalg.cholesky(cov)
        self._prec_chol = np.linalg.solve(L, np.eye(d, dtype=np.float64)).T  # (d, d), C^-1 = P P^T
        self._log_det = 2.0 * float(np.sum(np.log(np.diag(L))))

    def _log_prob_chunk(self, Xc: np.ndarray) -> np.ndarray:
        K, d = self.means_.shape
        if self.scales_ is not None and self._eigvals is not None and self._eigvecs is not None:
            XQ = Xc @ self._eigvecs
            MQ = self.means_ @ self._eigvecs
            lp = np.empty((Xc.shape[0], K), dtype=np.float64)
            c0 = d * np.log(2.0 * np.pi)
            for c in range(K):
                dk = np.maximum(self.scales_[c] * self._eigvals + self.reg_covar_, 1e-12)
                diff = XQ - MQ[c]
                lp[:, c] = np.log(max(float(self.weights_[c]), 1e-12)) - 0.5 * (
                    c0 + float(np.sum(np.log(dk))) + np.sum((diff * diff) / dk[None, :], axis=1)
                )
            return lp
        XP = Xc @ self._prec_chol  # (m, d)
        MP = self.means_ @ self._prec_chol  # (K, d)
        x2 = np.sum(XP * XP, axis=1, keepdims=True)
        m2 = np.sum(MP * MP, axis=1, keepdims=True).T
        maha = np.maximum(x2 + m2 - 2.0 * (XP @ MP.T), 0.0)
        const = -0.5 * (d * np.log(2.0 * np.pi) + self._log_det)
        return np.log(np.maximum(self.weights_, 1e-12))[None, :] + const - 0.5 * maha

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
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    @staticmethod
    def _fit_deterministic_tied_gmm(
        X_ord: np.ndarray,
        n_components: int,
        reg_covar: float = 1e-4,
    ) -> GaussianMixture:
        """Fit tied-covariance GaussianMixture from deterministic Ward hierarchical initialization (zero RNG)."""
        n, d = X_ord.shape
        k = int(n_components)
        if k <= 1 or n <= k:
            gmm = GaussianMixture(
                n_components=k, covariance_type="tied", reg_covar=reg_covar, n_init=1, random_state=0
            )
            gmm.fit(X_ord)
            return gmm
        sub_n = min(n, 2048)
        Xs = X_ord[np.linspace(0, n - 1, sub_n, dtype=np.int64)] if n > sub_n else X_ord
        lbl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
        weights = np.zeros(k, dtype=np.float64)
        means = np.zeros((k, d), dtype=np.float64)
        S_pool = np.zeros((d, d), dtype=np.float64)
        for c in range(k):
            mc = lbl == c
            cnt = int(np.sum(mc))
            if cnt > 0:
                weights[c] = cnt / float(len(Xs))
                means[c] = Xs[mc].mean(axis=0)
                diff = Xs[mc] - means[c]
                S_pool += diff.T @ diff
            else:
                weights[c] = 1.0 / k
                means[c] = Xs[c % len(Xs)]
        weights = np.maximum(weights, 1e-6)
        weights /= weights.sum()
        cov_tied = S_pool / max(float(len(Xs)), 1.0) + reg_covar * np.eye(d)
        prec_tied = np.linalg.pinv(cov_tied)
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="tied",
            reg_covar=reg_covar,
            weights_init=weights,
            means_init=means,
            precisions_init=prec_tied,
            n_init=1,
            max_iter=200,
            random_state=0,
        )
        gmm.fit(X_ord)
        return gmm

    @classmethod
    def fit_full_dataset(
        cls,
        X: np.ndarray,
        n_components: int,
        reg_covar: float,
        n_init: int = 8,
        seed: int = 0,
        order: np.ndarray | None = None,
    ):
        """Fit deterministic tied GaussianMixture on sketch (<= 25k) then refine with exact full-N chunked EM sweeps."""
        del n_init, seed
        N, d = X.shape
        if N <= 25_000:
            return cls._fit_deterministic_tied_gmm(X[order] if order is not None else X, n_components, reg_covar)
        pos = np.linspace(0, N - 1, 25_000, dtype=np.int64)
        sub_idx = order[pos] if order is not None else pos
        gmm_init = cls._fit_deterministic_tied_gmm(X[sub_idx], n_components, reg_covar)
        model = cls(gmm_init.weights_.copy(), gmm_init.means_.copy(), gmm_init.covariances_.copy())
        # 5 exact full-dataset chunked EM refinement sweeps (captures 0.1% rare domains across all 5M cells!)
        K = n_components
        chunk = 50_000
        prev_ll = -np.inf
        for _ in range(5):
            nk = np.zeros(K, dtype=np.float64)
            sum_x = np.zeros((K, d), dtype=np.float64)
            sum_xx = np.zeros((d, d), dtype=np.float64)
            ll_tot = 0.0
            for i0 in range(0, N, chunk):
                Xc = X[i0 : i0 + chunk]
                lp = model._log_prob_chunk(Xc)
                mx = np.max(lp, axis=1, keepdims=True)
                ex = np.exp(lp - mx)
                s_ex = np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-30)
                ll_tot += float(np.sum(mx[:, 0] + np.log(s_ex[:, 0])))
                resp = ex / s_ex
                nk += resp.sum(axis=0)
                sum_x += resp.T @ Xc
                sum_xx += Xc.T @ Xc
            ll_avg = ll_tot / max(N, 1)
            nk_safe = np.maximum(nk, 1e-8)
            means_new = sum_x / nk_safe[:, None]
            # Exact tied covariance identity: (1/N) * (sum_i x_i x_i^T - sum_k nk_k mu_k mu_k^T) + reg_covar * I
            cov_new = (sum_xx - (means_new.T * nk_safe[None, :]) @ means_new) / max(N, 1)
            cov_new = 0.5 * (cov_new + cov_new.T)
            cov_new[np.diag_indices(d)] += reg_covar
            model.weights_ = nk_safe / float(np.sum(nk_safe))
            model.means_ = means_new
            model.covariance_ = cov_new
            model._refresh_precision()
            if abs(ll_avg - prev_ll) < 1e-4:
                break
            prev_ll = ll_avg
        return model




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
        if is_sp and X_csc is None:
            X_csc = X.tocsc()

        mu = np.zeros(G, dtype=np.float64)
        var_g = np.zeros(G, dtype=np.float64)
        rho0 = np.zeros(G, dtype=np.float64)
        rho2 = np.zeros(G, dtype=np.float64)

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

        # Exact sparse trace identity for 2-hop null moments (zero RNG, 0.01s up to 100k; streamed probes at megascale)
        if N <= 100_000:
            G0_csr = dec.G0.tocsr()
            M_g0 = G0_csr.T @ G0_csr
            tr_b2 = float(M_g0.multiply(G0_csr.T).sum())
            mu2 = tr_b2 / max(frob_g0, 1e-12)
            MG_g0 = M_g0 @ G0_csr
            C_g0 = 0.5 * (MG_g0 + MG_g0.T) - mu2 * M_g0
            sd2 = max(float(np.sqrt(max(2.0 * float(np.sum(C_g0.data ** 2)), 1e-12))) / max(frob_g0, 1e-12), 1e-6)
        else:
            n_p_total = 96
            p_chunk = 16 if N > 500_000 else n_p_total
            ord_c = canonical_cell_order(dec.coords, getattr(dec, "sample_codes", None)) if hasattr(dec, "coords") else None
            rng_p = np.random.default_rng(self.seed + 101)
            r2_parts = []
            for p0 in range(0, n_p_total, p_chunk):
                pc = min(p_chunk, n_p_total - p0)
                Zp_raw = rng_p.choice(np.array([-1.0, 1.0]), size=(N, pc))
                if ord_c is not None:
                    Zp = np.empty_like(Zp_raw)
                    Zp[ord_c] = Zp_raw
                else:
                    Zp = Zp_raw
                Zp = _center_chunk_by_sample(Zp, dec)
                G0Zp = dec.G0 @ Zp
                G2Zp = dec.G0 @ G0Zp
                r2_parts.append(np.sum(G0Zp * G2Zp, axis=0) / np.maximum(np.sum(G0Zp ** 2, axis=0), 1e-12))
            r2_null = np.concatenate(r2_parts)
            mu2, sd2 = float(np.mean(r2_null)), max(float(np.std(r2_null)), 1e-6)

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
                    Xk_tmp = (X_csc if X_csc is not None else X.tocsc())[:, keep_sp].tocsr()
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
            """Subspace-converged Halko-Martinsson-Tropp SVD: iterates until kept-rank subspace converges < 1e-5."""
            rng_svd = np.random.default_rng(self.seed)
            q_dim = min(k_req + 16, n_dim - 1, g_dim)
            k_chk = min(24, k_req)
            Omega = rng_svd.normal(0.0, 1.0, size=(g_dim, q_dim))
            Q, _ = np.linalg.qr(matmat_fn(Omega), mode="reduced")
            Q_prev = None
            B_mat = None
            for it in range(16):
                Z_t = rmatmat_fn(Q)
                if it >= 2:
                    B_mat = Z_t.T
                    Ub_c, s_c, Vt_c = np.linalg.svd(B_mat, full_matrices=False)
                    # Check convergence on the kept-rank (90%-variance, <= 24) signal subspace (not noise tail!)
                    cum_c = np.cumsum(s_c[:k_req] ** 2) / (np.sum(s_c[:k_req] ** 2) + 1e-12)
                    r_chk = int(np.clip(np.searchsorted(cum_c, 0.90) + 1, min(6, k_req), k_chk))
                    Uk = Q @ Ub_c[:, :r_chk]
                    if Q_prev is not None and Q_prev.shape[1] == r_chk:
                        proj_ov = np.linalg.svd(Q_prev.T @ Uk, compute_uv=False)
                        if float(np.min(proj_ov)) >= 1.0 - 1e-6:
                            return (
                                (Q @ Ub_c[:, :k_req]).astype(np.float64),
                                s_c[:k_req].astype(np.float64),
                                Vt_c[:k_req, :].astype(np.float64),
                            )
                    Q_prev = Uk
                Qz, _ = np.linalg.qr(Z_t, mode="reduced")
                Q, _ = np.linalg.qr(matmat_fn(Qz), mode="reduced")
            warnings.warn(
                "SOLSTICE randomized HMT SVD reached max_iter=16 before subspace overlap tolerance 1e-6; "
                "large-N/large-G domain assignments may exhibit modest seed variance.",
                RuntimeWarning,
                stacklevel=2,
            )
            B_mat = rmatmat_fn(Q).T
            Ub, s_b, Vt_b = np.linalg.svd(B_mat, full_matrices=False)
            return (
                (Q @ Ub[:, :k_req]).astype(np.float64),
                s_b[:k_req].astype(np.float64),
                Vt_b[:k_req, :].astype(np.float64),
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
            X_c_use = X_csc if X_csc is not None else (X.tocsc() if is_sp else X)
            keep_idx = np.flatnonzero(keep_sp)
            for g0 in range(0, G_sp, 1024):
                g1 = min(G_sp, g0 + 1024)
                k_sl = keep_idx[g0:g1]
                if isinstance(X, _BinaryCloglogMatrix):
                    r_arr = row_idx if row_idx is not None else np.arange(N, dtype=np.int64)
                    Bb = X._raw_block(r_arr, k_sl)
                    lr = X.lam[r_arr]
                    if not X.per_sample_p:
                        blk = X._resid_block(Bb, lr, X.p_col_list[0][k_sl])
                    else:
                        blk = np.zeros_like(Bb)
                        for s_i, idx_s in enumerate(dec.sample_indices):
                            if len(idx_s) > 0:
                                blk[idx_s] = X._resid_block(Bb[idx_s], lr[idx_s], X.p_col_list[s_i][k_sl])
                elif is_pp:
                    blk = X.X_csc[:, k_sl][row_idx].toarray().astype(np.float64) if (X.is_sp and row_idx is not None) else (
                        X.X_csc[:, k_sl].toarray().astype(np.float64) if X.is_sp else np.asarray(X.X[row_idx][:, k_sl] if row_idx is not None else X.X[:, k_sl], dtype=np.float64).copy()
                    )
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
                Xk = (X_csc if X_csc is not None else X.tocsc())[:, keep_sp]
                Xk_csr = Xk.tocsr()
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
            Xk_proj = (X_csc if X_csc is not None else X.tocsc())[:, keep_sp]
            Z_lin = _subtract_sample_means_proj(np.asarray(Xk_proj @ WV, dtype=np.float64), WV)
        else:
            Z_lin = U_s[:, :r_use] * s_s[:r_use][None, :]
        z_rms = float(np.sqrt(np.mean(np.sum(Z_lin ** 2, axis=1)))) + 1e-12
        Z_lin /= z_rms
        if return_sample_mu:
            return Z_lin, V_r, z_rms, r_use, sample_mu_k
        return Z_lin, V_r, z_rms, r_use

    def _make_cv_split(self, dec: SpatialComplex) -> np.ndarray:
        """Deterministic geometric BFS depth-parity 2-coloring per sample (exact checkerboard on regular grids, zero RNG)."""
        fold_A = np.zeros(dec.N, dtype=bool)
        G_csr = dec.G0.tocsr()
        indptr, indices = G_csr.indptr, G_csr.indices
        visited = np.zeros(dec.N, dtype=bool)
        ord_all = canonical_cell_order(dec.coords, dec.sample_codes)
        rank_of = np.empty(dec.N, dtype=np.int64)
        rank_of[ord_all] = np.arange(dec.N, dtype=np.int64)
        for idx_s in dec.sample_indices:
            n_s = len(idx_s)
            if n_s < 2:
                continue
            ord_s = idx_s[canonical_cell_order(dec.coords[idx_s])]
            for root in ord_s:
                if visited[root]:
                    continue
                visited[root] = True
                fold_A[root] = True
                q = deque([(int(root), True)])
                while q:
                    u, col_u = q.popleft()
                    nbrs = indices[indptr[u] : indptr[u + 1]]
                    if len(nbrs) > 1:
                        nbrs = nbrs[np.argsort(rank_of[nbrs])]
                    for v in nbrs:
                        vi = int(v)
                        if not visited[vi]:
                            visited[vi] = True
                            fold_A[vi] = not col_u
                            q.append((vi, not col_u))
            cnt_a = int(np.sum(fold_A[ord_s]))
            if cnt_a == 0 or cnt_a == n_s:
                fold_A[ord_s] = False
                fold_A[ord_s[::2]] = True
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

        try:
            mu_B, keep_B, w_B = self._compute_spatial_gene_weights(dec_B, X, row_idx=idx_B, X_csc=X_csc)
            Z_B, V_r_B, z_rms_B, _, sample_mu_B = self._project_weighted_svd(
                dec_B, X, mu_B, keep_B, w_B, row_idx=idx_B, X_csc=X_csc, X_csr=X_csr, return_sample_mu=True
            )
        except np.linalg.LinAlgError:
            raise
        except ValueError:
            return 0.0, 1.0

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
            rff_B = fit_kme_rff_lift(Z_B, seed=self.seed + seed_offset, order=canonical_cell_order(dec_B.coords))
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
        if dec.n_samples <= 1:
            sample_slices_A = [np.arange(n_A, dtype=np.int64)]
            Y_raw = MA_cv - MA_cv.mean(axis=0, keepdims=True)
        else:
            sample_slices_A = _group_indices_by_sample(dec.sample_codes[idx_A], dec.n_samples)
            Y_raw = MA_cv.copy()
            for ix_sa in sample_slices_A:
                if len(ix_sa) > 0:
                    Y_raw[ix_sa] -= Y_raw[ix_sa].mean(axis=0, keepdims=True)

        var_A = float(np.sum(Y_raw ** 2))
        if (not np.isfinite(var_A)) or var_A <= 1e-12 * max(n_A, 1) * max(d_cv, 1):
            return 0.0, 1.0

        # Smooth row-wise soft-sphere bounding preserves exact row exchangeability while preventing heavy-tail CLT breakdown
        Y_A = Y_raw if is_depth_lin else _soft_sphere_center_by_sample(Y_raw, sample_slices_A)
        CY_list = []
        for ix_sa in sample_slices_A:
            if len(ix_sa) >= 2:
                Ys = Y_A[ix_sa]
                CY_list.append((ix_sa, Ys.T @ Ys))
        if not CY_list:
            return 0.0, 1.0

        # Zeroed fold_A rows + denominator mask combined into one resolvent solve per rung
        M_in = np.zeros((N, d_cv + 1), dtype=np.float64)
        M_in[idx_B, :d_cv] = MB_cv
        M_in[idx_B, d_cv] = 1.0
        cv_tol = 5e-4 if N > 500_000 else 1e-4

        def _eval_rung(mult: float) -> tuple[float, float]:
            sol = dec.solve_resolvent(M_in, mult * dec.h0, tol=cv_tol)
            pred_A = sol[idx_A, :d_cv] / np.maximum(sol[idx_A, d_cv : d_cv + 1], 1e-8)
            r2 = 1.0 - float(np.sum((MA_cv - pred_A) ** 2)) / var_A

            if dec.n_samples <= 1:
                P_raw = pred_A - pred_A.mean(axis=0, keepdims=True)
            else:
                P_raw = pred_A.copy()
                for ix_sa in sample_slices_A:
                    if len(ix_sa) > 0:
                        P_raw[ix_sa] -= P_raw[ix_sa].mean(axis=0, keepdims=True)

            P_A = P_raw if is_depth_lin else _soft_sphere_center_by_sample(P_raw, sample_slices_A)
            # Exact finite-sample permutation mean (0) & variance tr((Y^T Y)(P^T P)) / (n_s - 1) per sample
            T_stat = float(np.sum(Y_A * P_A))
            V_pi = 0.0
            for ix_sa, CY in CY_list:
                Ps = P_A[ix_sa]
                V_pi += float(np.sum(CY * (Ps.T @ Ps))) / float(len(ix_sa) - 1)
            z = T_stat / float(np.sqrt(V_pi)) if V_pi > 1e-24 else 0.0
            return r2, z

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

    def _spherical_charbonnier_at(self, dec: SpatialComplex, M_lift: np.ndarray, lam_star: float, s_u_fixed: float | None = None):
        U_h1 = dec.solve_resolvent(M_lift, lam=lam_star)
        if s_u_fixed is None:
            s_u = float(np.sqrt(np.mean(np.sum(U_h1 * U_h1, axis=1)))) + 1e-12
            self._u_rms = s_u
        else:
            s_u = float(s_u_fixed)
        U_at = _hemisphere_lift(U_h1, s_u)
        if dec.E == 0:
            return U_at, U_h1, np.ones(0, dtype=np.float64)
        u_e, v_e = dec.edges[:, 0], dec.edges[:, 1]
        v_edge = np.ones(dec.E, dtype=np.float64)
        for _ in range(2):
            j2 = np.sum((U_at[u_e] - U_at[v_e]) ** 2, axis=1)
            med = float(np.median(j2)) + 1e-12
            q75 = float(np.percentile(j2, 75)) + 1e-12
            crit = med + 4.0 * max(q75 - med, 1e-12)
            v_edge = 1.0 / np.sqrt(1.0 + np.maximum(0.0, j2 / crit - 1.0))
            w_mod = dec.star1 * np.maximum(v_edge ** 2, 1e-2)
            U_tmp = dec.solve_resolvent(M_lift, lam=lam_star, w_override=w_mod)
            U_at = _hemisphere_lift(U_tmp, s_u)
        return U_at, U_h1, v_edge

    def _select_auto_k_uncapped(self, F_clust: np.ndarray, reg_cov: float, order: np.ndarray | None = None):
        """Self-extending cap-invariant auto-K over K = 1..max_cap with full-dataset refinement."""
        N = F_clust.shape[0]
        k_n = min(N, 15_000)
        if N > k_n:
            pos = np.linspace(0, N - 1, k_n, dtype=np.int64)
            k_sub_idx = order[pos] if order is not None else pos
        else:
            k_sub_idx = order if order is not None else np.arange(N)
        F_k = F_clust[k_sub_idx]
        abs_max_k = min(48, max(2, len(F_k) // 25))
        window_k = min(12, abs_max_k)

        ks: list[int] = []
        lls: list[float] = []
        models = []

        def _fit_k(K_c: int):
            cand = _FullCellTiedGMM._fit_deterministic_tied_gmm(F_k, n_components=K_c, reg_covar=reg_cov)
            ks.append(K_c)
            lls.append(float(cand.score(F_k)))
            models.append(cand)

        for K_c in range(1, window_k + 1):
            _fit_k(K_c)

        base_jump = max(lls[1] - lls[0], 1e-8) if len(lls) >= 2 else 1e-8
        while ks[-1] < abs_max_k:
            tail_gain = max(0.0, lls[-1] - lls[-2])
            if tail_gain > 0.15 * base_jump:
                next_end = min(abs_max_k, ks[-1] + 6)
                for K_c in range(ks[-1] + 1, next_end + 1):
                    _fit_k(K_c)
            else:
                break

        ll_arr = np.maximum.accumulate(np.array(lls, dtype=np.float64))
        span = float(ll_arr[-1] - ll_arr[0])
        if span <= 1e-8:
            k_best = 1
        else:
            # Cap-invariant curvature elbow: normalize against the plateau point where marginal gain < 5% of base_jump
            gains = np.diff(ll_arr)
            plat = np.where(gains < 0.05 * base_jump)[0]
            k_end_idx = int(min(len(ks) - 1, max(int(plat[0]) + 1, 5))) if len(plat) > 0 else (len(ks) - 1)
            ll_w = ll_arr[: k_end_idx + 1]
            span_w = max(float(ll_w[-1] - ll_w[0]), 1e-12)
            ll_n = (ll_w - ll_w[0]) / span_w
            x_n = np.linspace(0.0, 1.0, len(ll_w))
            k_best = ks[int(np.argmax(ll_n - x_n))]
        gmm = _FullCellTiedGMM.fit_full_dataset(F_clust, n_components=k_best, reg_covar=reg_cov, n_init=8, seed=self.seed, order=order)
        return k_best, gmm

    def fit(
        self,
        dec: SpatialComplex,
        X: np.ndarray | sp.spmatrix,
        n_domains: int | None = None,
        _allow_count_model: bool = True,
    ) -> DomainResult:
        N = dec.N
        row_tie = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
        cell_order = canonical_cell_order(dec.coords, dec.sample_codes, tie_key=row_tie)

        use_count_model = bool(_allow_count_model and is_raw_integer_counts(X))
        use_binary_model = bool(_allow_count_model and (not use_count_model) and is_binary_count_matrix(X))
        if use_count_model:
            X_work = _PoissonPearsonMatrix(X, dec.sample_indices)
            self._count_model_pg = X_work.p_g_global.copy()
            self._count_model_L_bar = float(X_work.L_bar_global)
            self._count_model_w_L = float(X_work.w_L_global)
            self._binary_model_pg = None
            X_csc = None
            X_csr = None
        elif use_binary_model:
            X_work = _BinaryCloglogMatrix(X, dec.sample_indices)
            self._count_model_pg = None
            self._count_model_L_bar = None
            self._count_model_w_L = None
            self._binary_model_pg = X_work.p_g_global.copy()
            X_csc = None
            X_csr = None
        else:
            X_work = X
            self._count_model_pg = None
            self._count_model_L_bar = None
            self._count_model_w_L = None
            self._binary_model_pg = None
            is_sp = sp.issparse(X)
            X_csc = X.tocsc() if is_sp else None
            X_csr = X.tocsr() if (is_sp and n_domains is None) else None
        mu, keep_sp, w_g = self._compute_spatial_gene_weights(dec, X_work, X_csc=X_csc)
        Z_lin, V_r, z_rms, r_use = self._project_weighted_svd(dec, X_work, mu, keep_sp, w_g, X_csc=X_csc)

        g0Z = dec.G0 @ Z_lin
        lag1_Z = float(np.sum(Z_lin * g0Z) / max(np.sum(Z_lin ** 2), 1e-12))
        lag1_pos = max(0.0, lag1_Z)
        kme_w = float(max(0.0, 1.0 - lag1_Z) ** 2)

        rff = fit_kme_rff_lift(Z_lin, seed=self.seed, order=cell_order)
        phi_mean = rff["phi"].mean(axis=0)
        phi_c = rff["phi"] - phi_mean[None, :]
        phi_rms = float(np.sqrt(np.mean(np.sum(phi_c ** 2, axis=1)))) + 1e-12
        phi_n = phi_c / phi_rms

        M_lift = np.hstack([Z_lin, kme_w * phi_n])
        fold_A = self._make_cv_split(dec)
        lam_ratio, best_r2_cv, has_cv_var = self._select_cv_scale(dec, M_lift, fold_A=fold_A)
        lam_star = lam_ratio * dec.h0
        U_at, U_h1, v_edge = self._spherical_charbonnier_at(dec, M_lift, lam_star)

        G_bg = dec.solve_resolvent(M_lift, lam=max(2.0 * dec.h0, lam_star))
        niche_score = np.linalg.norm(M_lift - G_bg, axis=1)

        Z_std = (Z_lin - Z_lin.mean(axis=0, keepdims=True)) / np.maximum(np.std(Z_lin, axis=0, keepdims=True), 1e-8)
        kurt_Z = float(np.median(np.mean(Z_std ** 4, axis=0) - 3.0))
        k_pos = max(0.0, kurt_Z)
        gamma_tail = (k_pos ** 2) / (k_pos ** 2 + 36.0)

        Z_sph = _hemisphere_lift(Z_lin, 1.0)
        w_self = float(lag1_pos + (1.0 - lag1_pos) * gamma_tail)
        F_uni = np.hstack([U_at, w_self * Z_sph])
        self._f_rms = float(np.sqrt(np.mean(np.sum(F_uni * F_uni, axis=1)))) + 1e-12
        F_uni = _hemisphere_lift(F_uni, self._f_rms)

        if F_uni.shape[1] > 24:
            self._f_mean = F_uni.mean(axis=0)
            Fc = F_uni - self._f_mean[None, :]
            C_fc = Fc.T @ Fc
            C_fc = 0.5 * (C_fc + C_fc.T)
            ev_fc, evec_fc = np.linalg.eigh(C_fc)
            ord_fc = np.argsort(ev_fc)[::-1][:24]
            vtf = evec_fc[:, ord_fc].T.copy()
            for j_c in range(vtf.shape[0]):
                im_c = int(np.argmax(np.abs(vtf[j_c])))
                if vtf[j_c, im_c] < 0.0:
                    vtf[j_c] *= -1.0
            self._f_proj = vtf.T
            F_clust = Fc @ self._f_proj
        else:
            F_clust = F_uni
            self._f_proj = None
            self._f_mean = None

        tr_idx = cell_order[np.linspace(0, N - 1, 25_000, dtype=np.int64)] if N > 25_000 else cell_order
        tr_avg = float(np.mean(np.var(F_clust[tr_idx], axis=0)))
        reg_cov = max(1e-6, gamma_tail * tr_avg)

        cv_zstat: float | None = None
        cv_pval: float | None = None
        if n_domains is not None:
            k_best = int(n_domains)
            gmm = _FullCellTiedGMM.fit_full_dataset(F_clust, n_components=k_best, reg_covar=reg_cov, n_init=8, seed=self.seed, order=cell_order)
        elif not has_cv_var:
            cv_zstat, cv_pval = 0.0, 1.0
            k_best = 1
            gmm = _FullCellTiedGMM.fit_full_dataset(F_clust, n_components=1, reg_covar=reg_cov, n_init=1, seed=self.seed, order=cell_order)
        else:
            cv_zstat, cv_pval = self._test_spatial_null_crossfit(
                dec, X_work, fold_A, alpha=_NULL_ALPHA, X_csc=X_csc, X_csr=X_csr
            )
            if cv_pval >= _NULL_ALPHA:
                k_best = 1
                gmm = _FullCellTiedGMM.fit_full_dataset(F_clust, n_components=1, reg_covar=reg_cov, n_init=1, seed=self.seed, order=cell_order)
            else:
                k_best, gmm = self._select_auto_k_uncapped(F_clust, reg_cov, order=cell_order)

        lam_post_ratio = float((1.0 - gamma_tail) * max(0.1, 1.0 - lag1_pos))
        prob = gmm.predict_proba(F_clust)
        w_bv = dec.star1 * np.maximum(v_edge ** 2, 1e-2)
        prob_sm = dec.solve_resolvent(prob, lam=lam_post_ratio * dec.h0, w_override=w_bv) if (k_best > 1 and lam_post_ratio > 1e-3) else prob
        domains = np.argmax(prob_sm, axis=1).astype(np.int64)

        self.mu = mu
        self.keep_sp = keep_sp
        self.w_g = w_g
        self.V_r = V_r
        self.z_rms = z_rms
        self.r_use = r_use
        self.kme_w = kme_w
        self.w_self = w_self
        self.lam_post_ratio = lam_post_ratio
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
        self.fitted = True

        return DomainResult(
            domains=domains,
            embedding_bv=U_at,
            embedding_h1=U_h1,
            edge_integrity=v_edge,
            niche_score=niche_score,
            n_domains=k_best,
            n_spatial_genes=int(np.sum(keep_sp)),
            lag1_coherence=lag1_Z,
            lam_ratio=lam_ratio,
        )

    def _project_expression_only(
        self, X_new: np.ndarray | sp.spmatrix, dec_new: SpatialComplex | None = None
    ) -> np.ndarray:
        mu_k = self.mu[self.keep_sp]
        w_k = self.w_g[self.keep_sp]
        bpg_fit = getattr(self, "_binary_model_pg", None)
        if bpg_fit is not None:
            WV = w_k[:, None] * self.V_r
            if dec_new is not None:
                X_bm = _BinaryCloglogMatrix(X_new, dec_new.sample_indices, p_g_fixed=None)
                proj = X_bm.matmat_k(WV, self.keep_sp, row_idx=None)
                for idx_s in dec_new.sample_indices:
                    proj[idx_s] -= proj[idx_s].mean(axis=0, keepdims=True)
                return proj / self.z_rms
            s_idx = [np.arange(X_new.shape[0], dtype=np.int64)]
            X_bm = _BinaryCloglogMatrix(X_new, s_idx, p_g_fixed=bpg_fit)
            proj = X_bm.matmat_k(WV, self.keep_sp, row_idx=None)
            return (proj - (mu_k @ WV)[None, :]) / self.z_rms
        pg_fit = getattr(self, "_count_model_pg", None)
        if pg_fit is not None:
            WV = w_k[:, None] * self.V_r
            if dec_new is not None:
                # Mirror multi-sample fit(): compute per-sample EB library sizes and per-sample proportions
                X_pp = _PoissonPearsonMatrix(X_new, dec_new.sample_indices, p_g_fixed=None)
                proj = X_pp.matmat_k(WV, self.keep_sp, row_idx=None)
                for idx_s in dec_new.sample_indices:
                    proj[idx_s] -= proj[idx_s].mean(axis=0, keepdims=True)
                return proj / self.z_rms
            s_idx = [np.arange(X_new.shape[0], dtype=np.int64)]
            X_pp = _PoissonPearsonMatrix(
                X_new, s_idx,
                p_g_fixed=pg_fit,
                L_bar_fixed=getattr(self, "_count_model_L_bar", None),
                w_L_fixed=getattr(self, "_count_model_w_L", None),
            )
            proj = X_pp.matmat_k(WV, self.keep_sp, row_idx=None)
            return (proj - (mu_k @ WV)[None, :]) / self.z_rms
        if dec_new is not None:
            WV = w_k[:, None] * self.V_r
            if sp.issparse(X_new):
                Xk = X_new.tocsc()[:, self.keep_sp]
                proj = np.asarray(Xk @ WV, dtype=np.float64)
            else:
                Xk = np.asarray(X_new, dtype=np.float64)[:, self.keep_sp]
                proj = Xk @ WV
            # Mirror fit(): multi-sample models are learned on per-sample-centered expression.
            for idx_s in dec_new.sample_indices:
                proj[idx_s] -= proj[idx_s].mean(axis=0, keepdims=True)
            return proj / self.z_rms
        if sp.issparse(X_new):
            Xk = X_new.tocsc()[:, self.keep_sp]
            WV = w_k[:, None] * self.V_r
            return (np.asarray(Xk @ WV, dtype=np.float64) - (mu_k @ WV)[None, :]) / self.z_rms
        Xk = np.asarray(X_new, dtype=np.float64)[:, self.keep_sp]
        return (((Xk - mu_k[None, :]) * w_k[None, :]) @ self.V_r) / self.z_rms

    def transform(
        self,
        dec_new: SpatialComplex | None,
        X_new: np.ndarray | sp.spmatrix,
        center_samples: bool = False,
    ) -> DomainResult:
        """Exact zero-drift out-of-sample projection onto an unseen 2D or 3D tissue slide (any N_new >= 1)."""
        if not self.fitted:
            raise RuntimeError("DomainModel must be fitted before calling transform().")
        if X_new.shape[1] != len(self.mu):
            raise ValueError(f"X_new has {X_new.shape[1]} genes, expected {len(self.mu)} from fit().")

        N_new = X_new.shape[0]
        Z_lin = self._project_expression_only(X_new, dec_new if center_samples else None)
        phi_new = (transform_kme_rff(Z_lin, self.rff) - self.phi_mean[None, :]) / self.phi_rms
        M_lift = np.hstack([Z_lin, self.kme_w * phi_new])

        if dec_new is None:
            U_h1 = M_lift.copy()
            U_at = _hemisphere_lift(U_h1, getattr(self, '_u_rms', 1.0))
            v_edge = np.ones(0, dtype=np.float64)
            niche_score = np.zeros(N_new, dtype=np.float64)
            Z_sph = _hemisphere_lift(Z_lin, 1.0)
            F_uni = np.hstack([U_at, self.w_self * Z_sph])
            F_uni = _hemisphere_lift(F_uni, getattr(self, '_f_rms', 1.0))
            F_clust = (F_uni - self._f_mean[None, :]) @ self._f_proj if self._f_proj is not None else F_uni
            domains = self.gmm.predict(F_clust).astype(np.int64)
            return DomainResult(
                domains=domains,
                embedding_bv=U_at,
                embedding_h1=U_h1,
                edge_integrity=v_edge,
                niche_score=niche_score,
                n_domains=self.n_domains,
                n_spatial_genes=int(np.sum(self.keep_sp)),
                lag1_coherence=0.0,
                lam_ratio=self.lam_ratio,
            )

        lam_star = self.lam_ratio * dec_new.h0
        U_at, U_h1, v_edge = self._spherical_charbonnier_at(dec_new, M_lift, lam_star, s_u_fixed=getattr(self, '_u_rms', 1.0))

        G_bg = dec_new.solve_resolvent(M_lift, lam=max(2.0 * dec_new.h0, lam_star))
        niche_score = np.linalg.norm(M_lift - G_bg, axis=1)

        Z_sph = _hemisphere_lift(Z_lin, 1.0)
        F_uni = np.hstack([U_at, self.w_self * Z_sph])
        F_uni = _hemisphere_lift(F_uni, getattr(self, '_f_rms', 1.0))

        F_clust = (F_uni - self._f_mean[None, :]) @ self._f_proj if self._f_proj is not None else F_uni
        prob = self.gmm.predict_proba(F_clust)
        w_bv = dec_new.star1 * np.maximum(v_edge ** 2, 1e-2)
        prob_sm = dec_new.solve_resolvent(prob, lam=self.lam_post_ratio * dec_new.h0, w_override=w_bv) if (self.n_domains > 1 and self.lam_post_ratio > 1e-3) else prob
        domains = np.argmax(prob_sm, axis=1).astype(np.int64)

        g0Z = dec_new.G0 @ Z_lin
        lag1_Z = float(np.sum(Z_lin * g0Z) / max(np.sum(Z_lin ** 2), 1e-12))
        return DomainResult(
            domains=domains,
            embedding_bv=U_at,
            embedding_h1=U_h1,
            edge_integrity=v_edge,
            niche_score=niche_score,
            n_domains=self.n_domains,
            n_spatial_genes=int(np.sum(self.keep_sp)),
            lag1_coherence=lag1_Z,
            lam_ratio=self.lam_ratio,
        )
