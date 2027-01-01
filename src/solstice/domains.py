"""
Spatial domains: what the parts of a tissue have in common, how many there are, and the same answer for new tissue (2D, 3D, several sections).

1. Values. Counts become log1p values less what depth alone makes of them; binary data their residuals; everything else stays as it is. Every section is
   centred. Genes count by how much cells agree with their contacts in them.
2. Programs. The leading directions of the values after 8 rounds of averaging over the contacts. A program is kept if cells agree with their contacts in it
   more than by chance, judged on cells that it was not made of.
3. Is there any structure at all? One half of the cells makes programs and says from its places what the other half should be (_by_chance).
4. How many domains? See resolution.py. Which? What many maps of the tissue agree on, see consensus.py.
5. Thin layers, small niches and sharp borders, judged on the unsmoothed cells: see fine.py and scan.py.
6. A detached piece of tissue has several domains only if its cells agree with their contacts in what tells the domains apart (_whole).

transform() takes the same steps with everything that fit() learned, so that the tissue of the fit gets back its own domains.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.stats import rankdata, t as student_t
from scipy.special import ndtr
from sklearn.utils.extmath import svd_flip
from .canonical import (
    recovered_counts,
    canonical_cell_order,
    in_one_order,
    compact_groups,
    fit_binary_cloglog_newton,
    fit_binary_iv_cloglog_chunk,
    is_binary_count_matrix,
    is_raw_integer_counts,
    solve_binary_cloglog_rows,
)
from .consensus import FINEST, ROUNDS, WIDE, Consensus, Neighbourhood
from .depth import DepthCurves
from .sections import _section_efficiencies_with_regime
from .geometry import SpatialComplex
from .fine import FineStep, agreement, contrasts, depth_law, depth_scales, local_programs, next_max
from .moments import Products
from .resolution import FOREST, domain_count
from .scan import hot_programs
from . import _cpu
from .units import GeneUnits, OfTotals, in_one_form, row_sums
from .solver import blocks_of, share_out, team, workers


@lru_cache(maxsize=1)
def _binary_kernels():
    """Load the optional compiler only for sparse incidence products."""
    try:
        from numba import njit as _njit, prange as _prange
    except Exception:  # pragma: no cover
        return None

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

    return _bin_matmat_csr_nb, _bin_rmatmat_csr_nb


_ROW_CHUNK_ELEMS = 25_000_000
_NULL_ALPHA = 0.01
PROGRAMS = 24
FOLDS = 8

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
    confidence: np.ndarray
    n_domains: int
    n_spatial_genes: int
    lag1_coherence: float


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
            wide = float(np.median(dec_obj.own_h0)) * 2.0 ** max(len(dec_obj.lams) - 2, 0)
            return np.maximum(dec_obj.smoother(lam_clip, wide), 1e-12)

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
        if self.is_sp and G_sp > 0 and N_out > 0 and (products := _binary_kernels()) is not None:
            rows_all = np.ascontiguousarray(row_idx, dtype=np.int64) if row_idx is not None else np.arange(N_out, dtype=np.int64)
            return products[0](*self._nb_prep(), rows_all, keep_idx, np.ascontiguousarray(Vw, dtype=np.float64))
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
        if self.is_sp and G_sp > 0 and N_in > 0 and (products := _binary_kernels()) is not None:
            rows_all = np.ascontiguousarray(row_idx, dtype=np.int64) if row_idx is not None else np.arange(N_in, dtype=np.int64)
            return products[1](*self._nb_prep(), rows_all, keep_idx, np.ascontiguousarray(U_mat, dtype=np.float64))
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


def _csr_rows(A: sp.csr_matrix, b: slice) -> sp.csr_matrix:
    """View a contiguous CSR panel without copying its values or indices."""
    if not isinstance(b, slice) or b.start is None or b.stop is None or not 0 <= b.start < min(b.stop, A.shape[0]) or b.step not in (1, None):
        return A[b]
    stop = min(b.stop, A.shape[0])
    if b.start == 0 and stop == A.shape[0]:
        return A
    lo, hi = A.indptr[b.start], A.indptr[stop]
    return sp.csr_matrix((A.data[lo:hi], A.indices[lo:hi], A.indptr[b.start : stop + 1] - lo), shape=(stop - b.start, A.shape[1]))


def _product(A: sp.csr_matrix, B: np.ndarray) -> np.ndarray:
    """Independent output rows; keep the order of the nonzeros within each one."""
    n = A.shape[0]
    panels = blocks_of(n, max(1, min(65536, n * 2 ** 19 // max(A.nnz, 1))))
    return (A @ B) if len(panels) == 1 else np.concatenate(share_out(lambda b: _csr_rows(A, b) @ B, panels))


def _nb_log1p_expectation(L_vals: np.ndarray, p_g: np.ndarray, alpha_g: np.ndarray, L_med: float) -> np.ndarray:
    """
    E[log1p(s Y)], s = L_med / L, of a count Y with mean mu = L p_g and variance mu + alpha_g mu^2 (Poisson where alpha_g = 0), for every depth and gene.

    log(1 + a) is the integral of exp(-t) (1 - exp(-a t)) / t over t > 0, so the expectation is that of exp(-t) (1 - g(s t)) / t, where g(u) = (1 + alpha mu (1 - exp(-u)))^(-1/alpha) is
    the mean of exp(-u Y). In the logarithm of t this is a smooth function that is over by t = 38 (exp(-38) = 3e-17) and proportional to t where t is small. Equal steps of 1/2 sum such
    a function to about 1e-8 of its integral, whatever the mean and the dispersion.
    """
    s, m, step = float(L_med) / np.maximum(np.asarray(L_vals, dtype=np.float64), 1.0)[:, None], p_g * float(L_med), 0.5
    low = np.log(1e-5 / (float(s.max()) + 3.0 * float(m.max(initial=0.0)))) // step             # from here down 1 - g(s t) is m t, and what the steps below add is a geometric series
    times = np.exp(step * np.arange(low, np.log(38.0) / step))

    def panel(b: slice) -> np.ndarray:
        mu, alpha = m[b] / s, np.maximum(alpha_g[b], 1e-12)
        out = np.repeat(step * times[0] / np.expm1(step) * m[None, b], len(s), axis=0)
        for t in times:
            out -= step * np.exp(-t) * np.expm1(-np.log1p(alpha * mu * -np.expm1(-s * t)) / alpha)
        return out

    return np.hstack(share_out(panel, blocks_of(len(p_g), max(1, 2**15 // len(s)))))


def _seen_only_count_view(X_cm, dec, seen: np.ndarray, log_eff: np.ndarray | None):
    """Zero-CSR-copy view of _NullCenteredLog1pMatrix with p_g, alpha_g, and E_grid fitted strictly on `seen` cells."""
    N, G = X_cm.shape
    valid_seen = seen & (~X_cm.empty)
    L = X_cm.L
    inv_L = np.where(valid_seen, 1.0 / L, 0.0)
    tot_L = float(np.sum(L[valid_seen])) if np.any(valid_seen) else 1.0
    step = max(1, min(8192, 2_000_000 // max(G, 1)))

    # Stream seen-only gene sums and 1-hop rate variation in bounded row blocks (zero full-matrix CSR copy!):
    g_sum = np.zeros(G, dtype=np.float64)
    eu, ev = dec.edges[:, 0], dec.edges[:, 1]
    ve = valid_seen[eu] & valid_seen[ev]
    has_e = bool(np.any(ve))
    if has_e:
        eu_v, ev_v = eu[ve], ev[ve]
        w_e = (L[eu_v] * L[ev_v]) / np.maximum(L[eu_v] + L[ev_v], 1e-12)
        coef_a = float(np.mean(2.0 * w_e))
        W_seen = sp.csr_matrix(
            (np.concatenate([w_e, w_e]), (np.concatenate([eu_v, ev_v]), np.concatenate([ev_v, eu_v]))),
            shape=(N, N),
        )
        deg = np.asarray(W_seen.sum(axis=1)).ravel()
        diag_g = np.zeros(G, dtype=np.float64)
        cross_g = np.zeros(G, dtype=np.float64)
    for lo in range(0, N, step):
        hi = min(N, lo + step)
        if not np.any(valid_seen[lo:hi]):
            continue
        C_blk = X_cm.counts(slice(lo, hi))
        m_loc = valid_seen[lo:hi]
        C_sub = C_blk[m_loc]
        if C_sub.nnz > 0:
            np.add.at(g_sum, C_sub.indices, C_sub.data)
        if has_e and C_blk.nnz > 0:
            C_blk.data *= np.repeat(inv_L[lo:hi], np.diff(C_blk.indptr))
            np.add.at(diag_g, C_blk.indices, np.repeat(deg[lo:hi], np.diff(C_blk.indptr)) * np.square(C_blk.data))
            Wb = W_seen[lo:hi]
            if Wb.nnz > 0:
                nb = np.unique(Wb.indices)
                # Fetch neighbor rate rows cleanly from S_csr: expm1(S_csr) * (L / L_med) * inv_L == expm1(S_csr) / L_med * valid_seen!
                S_nb = X_cm.S_csr[nb].copy()
                if S_nb.nnz > 0:
                    S_nb.data = np.expm1(S_nb.data) * np.repeat(np.where(valid_seen[nb], 1.0 / X_cm.L_med, 0.0), np.diff(S_nb.indptr))
                    Wsub = sp.csr_matrix((Wb.data, np.searchsorted(nb, Wb.indices), Wb.indptr), shape=(hi - lo, len(nb)))
                    prod = (Wsub @ S_nb).multiply(C_blk)
                    np.add.at(cross_g, prod.indices, prod.data)

    p_g_s = g_sum / max(tot_L, 1e-12)
    if has_e:
        obs_v = np.maximum(0.0, diag_g - cross_g) / float(len(eu_v))
        alpha_s = np.clip(np.maximum(0.0, obs_v - p_g_s) / np.maximum(coef_a * (p_g_s ** 2), 1e-18), 0.0, 2.0)
    else:
        alpha_s = np.zeros(G, dtype=np.float64)

    view = copy.copy(X_cm)
    view.p_g = p_g_s
    view.alpha_g = alpha_s
    E_base = _nb_log1p_expectation(X_cm.L_grid, p_g_s, alpha_s, X_cm.L_med)
    view.E_grid_common = E_base
    if log_eff is not None:
        pg_sec = p_g_s[None, :] * np.exp(log_eff)
        pg_sec *= max(float(p_g_s.sum()), 1e-300) / np.maximum(pg_sec.sum(axis=1, keepdims=True), 1e-300)
        view.E_grid = np.vstack([_nb_log1p_expectation(X_cm.L_grid, q, alpha_s, X_cm.L_med) for q in pg_sec])
    else:
        view.E_grid = E_base
    return view

def _local_rate_variation(
    X: sp.csr_matrix,
    inv_L: np.ndarray,
    W: sp.csr_matrix,
) -> np.ndarray:
    """Sum w_ij (X_ig/L_i - X_jg/L_j)^2 over undirected edges in bounded row tiles with zero full-matrix copy."""
    degree = np.asarray(W.sum(axis=1)).ravel()
    n, g = X.shape
    diag = np.zeros(g, dtype=np.float64)
    cross = np.zeros_like(diag)
    step = max(1, min(512, _ROW_CHUNK_ELEMS // max(g, 1), 2_000_000 // max(g, 1)))
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        part = X[lo:hi].astype(np.float64, copy=True)
        if part.nnz == 0:
            continue
        row_scale = np.repeat(inv_L[lo:hi], np.diff(part.indptr))
        part.data *= row_scale
        weight = np.repeat(degree[lo:hi], np.diff(part.indptr))
        np.add.at(diag, part.indices, weight * np.square(part.data))
        Wb = W[lo:hi]
        nb = np.unique(Wb.indices)
        if len(nb) > 0:
            Xnb = X[nb].astype(np.float64, copy=True)
            Xnb.data *= np.repeat(inv_L[nb], np.diff(Xnb.indptr))
            Wsub = sp.csr_matrix((Wb.data, np.searchsorted(nb, Wb.indices), Wb.indptr), shape=(hi - lo, len(nb)))
            product = (Wsub @ Xnb).multiply(part)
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
        own_csr: bool = False,
    ):
        # Own the CSR buffer once: compute count moments, then transform X_csr.data to log1p in place
        # so wide 1M x 5,000 or dense Visium inputs never hold two simultaneous full float64 CSR matrices.
        if own_csr and isinstance(X, sp.csr_matrix) and X.dtype == np.float64 and X.data.flags.writeable:
            X_csr = X
            if not X_csr.has_canonical_format:
                X_csr.sum_duplicates()
        elif sp.issparse(X):
            raw = X.tocsr()
            if raw.has_canonical_format:
                X_csr = sp.csr_matrix((raw.data.astype(np.float64), raw.indices, raw.indptr), shape=raw.shape)
            else:
                X_csr = raw.astype(np.float64, copy=True)
                X_csr.sum_duplicates()
            del raw
        else:
            X_csr = sp.csr_matrix(np.asarray(X, dtype=np.float64))
        self.shape = X_csr.shape
        N, G = self.shape

        # Sum genuine and near-integer counts in the reference reduction order.
        # Reuse exactly these owned float64 values for the eventual log counts.
        # Column queries are views of the same sorted rows, not a second matrix.
        self._columns = None
        self._column_view = N <= 5_000
        if _cpu._csr32(X_csr):
            X_csr.indices = np.frombuffer(X_csr.indices.tobytes(), dtype=np.int32)
        self._ordered = _cpu.Bands(X_csr, team())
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
        self.n_samples = len(sample_indices)
        self.sample_indices = sample_indices

        if p_g_fixed is not None:
            self.p_g = np.asarray(p_g_fixed, dtype=np.float64).copy()
        else:
            tot_L = float(np.sum(L_raw[~empty])) if np.any(~empty) else 1.0
            self.p_g = np.asarray(X_csr.sum(axis=0), dtype=np.float64).ravel() / max(tot_L, 1e-12)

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
                obs_v = self._ordered.variation(inv_L, W_sym, team())
                if obs_v is None:
                    obs_v = _local_rate_variation(X_csr, inv_L, W_sym)
                obs_v /= float(len(eu_v))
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

        step = max(1, min(_ROW_CHUNK_ELEMS, 2 ** 20) // max(G, 1))
        for lo in range(0, N, step):
            hi = min(N, lo + step)
            block = X_csr.data[X_csr.indptr[lo]:X_csr.indptr[hi]]
            block *= np.repeat(L_med / L[lo:hi], np.diff(X_csr.indptr[lo:hi + 1]))
            np.log1p(block, out=block)
        self.S_csr = self.X_csr = X_csr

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

    @property
    def S_csc(self):
        if self._column_view and self._columns is None:
            self._columns = self.S_csr.tocsc()
        return self._columns

    @S_csc.setter
    def S_csc(self, Q):
        self._columns = Q

    X_csc = S_csc

    def counts(self, b: slice) -> sp.csr_matrix:
        """What was counted in the cells b."""
        S = _csr_rows(self.S_csr, b)
        D = np.expm1(S.data)
        length = max(1, 2**20 // self.shape[1])
        for a in range(0, S.shape[0], length):
            c = min(a + length, S.shape[0])
            D[S.indptr[a]:S.indptr[c]] *= np.repeat(self.L[b][a:c] / self.L_med, np.diff(S.indptr[a:c+1]))
        return sp.csr_matrix((D, S.indices, S.indptr), shape=S.shape)

    def _raw_block(self, r_arr, k_sl):
        return self.S_csr[r_arr][:, k_sl].toarray() - (self.W_int[r_arr] @ self.E_grid[:, k_sl])

    def _resid_block(self, Bb, lr, pc, ac=None, bc=None):
        return Bb

    def dense_col_chunk(self, g0: int, g1: int, row_idx: np.ndarray | None = None) -> np.ndarray:
        W = self.W_int if row_idx is None else self.W_int[row_idx]
        if (self._column_view or self._columns is not None) and (row_idx is None or g1 - g0 != self.shape[1]):
            return np.asfortranarray(self._ordered.tile(g0, g1, row_idx)) - (W @ self.E_grid[:, g0:g1])
        return self._ordered.tile(g0, g1, row_idx) - (W @ self.E_grid[:, g0:g1])

    def sample_means_k(self, dec, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        G_sp = int(np.sum(keep_sp))
        out = np.zeros((dec.n_samples, G_sp), dtype=np.float64)
        Ek = self.E_grid[:, keep_sp]
        for s_i, idx_s in enumerate(dec.sample_indices):
            if len(idx_s) == 0:
                continue
            rows = row_idx[idx_s] if row_idx is not None else idx_s
            s_sum = self._ordered.product(np.ones((len(rows), 1)), rows, transpose=True, team=team())[keep_sp, 0]
            w_sum = np.asarray(self.W_int[rows].sum(axis=0)).ravel()
            out[s_i] = (s_sum - w_sum @ Ek) / float(len(rows))
        return out

    def matmat_k(self, Vw: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        G = self.shape[1]
        W_full = np.zeros((G, Vw.shape[1]), dtype=np.float64)
        W_full[keep_sp] = Vw
        EV = self.E_grid[:, keep_sp] @ Vw
        W = self.W_int if row_idx is None else self.W_int[row_idx]
        result = self._ordered.product(W_full, row_idx, team=team())
        for b in blocks_of(len(result)):
            result[b] -= _csr_rows(W, b) @ EV
        return result

    def rmatmat_k(self, U_mat: np.ndarray, keep_sp: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
        rows = self._ordered.indices(row_idx)
        cuts = blocks_of(len(rows))
        def part(b):
            W = _csr_rows(self.W_int, b) if row_idx is None else self.W_int[rows[b]]
            return self._ordered.product(U_mat[b], rows[b], transpose=True, team=team()), W.T @ U_mat[b]
        parts = share_out(part, cuts)
        return sum(p for p, _ in parts)[keep_sp] - self.E_grid[:, keep_sp].T @ sum(q for _, q in parts)


class _BetweenPlaceBinary(_BinaryCloglogMatrix):
    """Binary residuals that average to zero at every place under the null, whatever the cell sizes (see depth.py). Used by the K = 1 gate."""

    def __init__(self, base: "_BinaryCloglogMatrix", dec: SpatialComplex):
        self.__dict__.update(base.__dict__)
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


def _averages(t: Neighbourhood, seen: np.ndarray | None):
    """Averages over the contacts, 8 rounds, of the cells that are seen (all), and the transpose of this."""
    one = np.ones((t.n, 1)) if seen is None else seen.astype(np.float64)[:, None]
    part = one / np.maximum(t.smooth(one, WIDE), 1e-9)
    return (
        lambda F: part.astype(F.dtype, copy=False) * t.smooth(one.astype(F.dtype, copy=False) * F, WIDE),
        lambda F: one.astype(F.dtype, copy=False) * t.spread(part.astype(F.dtype, copy=False) * F, WIDE),
    )


def _smoother_than_noise(smooth, Z: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Which programs are there. Cells Z of random sign show how much so much averaging leaves of noise: s, the size of the averages, is more if there is one."""
    sign = 2.0 * np.random.default_rng([8, 717]).integers(0, 2, (len(Z), 4)) - 1.0
    noise = sum(np.sum(smooth(sign[:, [q]] * Z) ** 2, axis=0) for q in range(4)) / 4.0
    return s ** 2 > np.maximum(noise, 1e-18 * float(s[0]) ** 2)


def _common_basis(V: np.ndarray, first: int) -> np.ndarray:
    """B such that the columns of V @ B are orthonormal: they span the first columns of V, and what each of the others adds to them."""
    if V.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    size = np.maximum(np.linalg.norm(V, axis=0), 1e-300)
    V = V / size
    if first <= 0:
        A = np.zeros((0, 0), dtype=np.float64)
    else:
        _, s, Wt = np.linalg.svd(V[:, :first], full_matrices=False)
        A = Wt[s > 1e-6 * s[0]].T / s[s > 1e-6 * s[0]] if (len(s) > 0 and s[0] > 0.0) else np.zeros((first, 0), dtype=np.float64)
    U, more = V[:, :first] @ A, V[:, first:]
    into = U.T @ more
    _, s, Wt = np.linalg.svd(more - U @ into, full_matrices=False) if more.shape[1] else (None, np.zeros(0), np.zeros((0, 0)))
    B = Wt[s > 0.05].T / s[s > 0.05]
    return np.block([[A, -A @ into @ B], [np.zeros((more.shape[1], A.shape[1])), B]]) / size[:, None]


def _block_krylov_svd(
    matmat_fn,
    rmatmat_fn,
    n_dim: int,
    g_dim: int,
    k_req: int,
    n_steps: int = 8,
    extra: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Largest singular values and vectors by a deterministic block Krylov method on the shorter side of the matrix."""
    if n_dim > max(2 * g_dim, 16_384) and g_dim > 0:
        # Column-permutation-invariant, full-conditioning gene-side block-Krylov SVD:
        # starts from analytically orthonormal DCT-II cell waves (including freq=0 so constant-gene vectors are spanned
        # and gene permutations are exact), builds the Chebyshev block-Krylov basis on the shorter gene axis with zero
        # N-row QR calls inside the loop, and finishes with one parallel tall-skinny Householder QR + SVD on at most b columns.
        def _tsqr(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            bs = blocks_of(len(M))
            if len(bs) <= 1:
                return np.linalg.qr(M, mode="reduced")
            qrs = share_out(lambda sl: np.linalg.qr(M[sl], mode="reduced"), bs)
            Q2, R = np.linalg.qr(np.vstack([r for _, r in qrs]), mode="reduced")
            Q_out = np.empty((len(M), R.shape[0]), dtype=np.float64)
            offs = np.cumsum([0] + [r.shape[0] for _, r in qrs])
            def _mul(i: int) -> None:
                Q_out[bs[i]] = qrs[i][0] @ Q2[offs[i] : offs[i + 1]]
            share_out(_mul, list(range(len(bs))))
            return Q_out, R

        b = max(1, min(k_req + extra, g_dim, n_dim))
        t_ord = (np.arange(n_dim, dtype=np.float64) + 0.5) / float(max(n_dim, 1))
        freqs = np.arange(0, b, dtype=np.float64)
        Omega = np.cos(np.pi * t_ord[:, None] * freqs[None, :])
        Omega[:, 0] *= np.sqrt(1.0 / n_dim)
        if b > 1:
            Omega[:, 1:] *= np.sqrt(2.0 / n_dim)
        Z0 = rmatmat_fn(Omega)
        del Omega
        Q, Rn = np.linalg.qr(Z0, mode="reduced")
        del Z0
        dr0 = np.abs(np.diag(Rn))
        keep0 = dr0 > 1e-15 * max(float(dr0[0]) if len(dr0) > 0 else 1.0, 1e-300)
        if not np.any(keep0):
            return (
                np.zeros((n_dim, k_req), dtype=np.float64),
                np.zeros(k_req, dtype=np.float64),
                np.zeros((k_req, g_dim), dtype=np.float64),
            )
        Q = Q[:, keep0]
        Q_start = Q
        blocks_g: list[np.ndarray] = []
        images_g: list[np.ndarray] = []
        z_scale = 0.0
        for _ in range(max(1, n_steps)):
            Y = matmat_fn(Q)
            Z = rmatmat_fn(Y)
            del Y
            z_norm = float(np.max(np.linalg.norm(Z, axis=0))) if Z.size else 0.0
            z_scale = max(z_scale, z_norm)
            blocks_g.append(Q)
            images_g.append(Z)
            if sum(bl.shape[1] for bl in blocks_g) >= min(g_dim, n_dim):
                break
            W = Z.copy()
            for prev in blocks_g + blocks_g:
                W -= prev @ (prev.T @ W)
            Q, Rn = np.linalg.qr(W, mode="reduced")
            del W
            dr = np.abs(np.diag(Rn))
            keep = dr > 1e-12 * max(z_scale, float(dr[0]) if len(dr) > 0 else 1.0, 1e-300)
            if not np.any(keep):
                break
            Q = Q[:, keep]
            # Post-QR re-orthogonalization prevents QR of tiny residuals from amplifying span(blocks_g) roundoff.
            for prev in blocks_g:
                Q -= prev @ (prev.T @ Q)
            Q, Rn2 = np.linalg.qr(Q, mode="reduced")
            dr2 = np.abs(np.diag(Rn2))
            keep2 = dr2 > 1e-12 * max(float(dr2[0]) if len(dr2) > 0 else 1.0, 1e-300)
            if not np.any(keep2):
                break
            Q = Q[:, keep2]
        Q_all = np.hstack(blocks_g)
        Z_all = np.hstack(images_g)
        del blocks_g, images_g
        if Q_all.shape[1] <= b:
            V_basis = Q_all
            del Z_all, Q_start
        else:
            H = Q_all.T @ Z_all
            del Z_all
            H = 0.5 * (H + H.T)
            ev, evec = np.linalg.eigh(H)
            ord_e = np.argsort(ev)[::-1][:b]
            k_chk = min(k_req, len(ord_e))
            if k_chk > 1 and float(ev[ord_e[k_chk - 1]]) <= 1e-10 * max(float(ev[ord_e[0]]), 1e-300):
                # Normal equations lose digits when top-k singular values span > 1e5: switch cleanly to
                # normalized _tsqr subspace iteration (never squaring kappa(A), still bounded to one (N, b) buffer).
                del Q_all, ev, evec
                Qp = Q_start
                for _ in range(max(1, n_steps)):
                    Yp = matmat_fn(Qp)
                    Qup, Rup = _tsqr(Yp)
                    del Yp
                    dru = np.abs(np.diag(Rup))
                    ku = dru > 1e-15 * max(float(dru[0]) if len(dru) > 0 else 1.0, 1e-300)
                    if not np.any(ku):
                        break
                    Zp = rmatmat_fn(Qup[:, ku])
                    del Qup
                    Qp, Rzp = np.linalg.qr(Zp, mode="reduced")
                    del Zp
                    drz = np.abs(np.diag(Rzp))
                    kz = drz > 1e-15 * max(float(drz[0]) if len(drz) > 0 else 1.0, 1e-300)
                    if not np.any(kz):
                        break
                    Qp = Qp[:, kz]
                V_basis = Qp
            else:
                V_basis = Q_all @ evec[:, ord_e]
                del Q_all, Q_start
        Y = matmat_fn(V_basis)
        Qu, Ru = _tsqr(Y)
        del Y
        Ur, s_all, Vt_r = np.linalg.svd(Ru, full_matrices=False)
        ko = min(k_req, len(s_all))
        U = Qu @ Ur[:, :ko]
        del Qu
        s = s_all[:ko].astype(np.float64)
        if ko > 0 and s[0] > 0.0:
            s[s <= 10.0 * float(np.finfo(np.float64).eps) * s[0]] = 0.0
        Vt = (Vt_r[:ko, :] @ V_basis.T).copy()
        if ko < k_req:
            U_pad = np.zeros((n_dim, k_req), dtype=np.float64)
            s_pad = np.zeros(k_req, dtype=np.float64)
            Vt_pad = np.zeros((k_req, g_dim), dtype=np.float64)
            U_pad[:, :ko] = U
            s_pad[:ko] = s
            Vt_pad[:ko] = Vt
            return U_pad, s_pad, Vt_pad
        return U, s, Vt

    b = max(1, min(k_req + extra, max(1, n_dim - 1), g_dim))
    t_ord = (np.arange(n_dim, dtype=np.float64) + 0.5) / float(max(n_dim, 1))
    freqs = np.arange(1, b + 1, dtype=np.float64)
    Q, _ = np.linalg.qr(np.cos(np.pi * t_ord[:, None] * freqs[None, :]), mode="reduced")
    Z = rmatmat_fn(Q)
    del Q

    blocks: list[np.ndarray] = []
    images: list[np.ndarray] = []
    for _ in range(n_steps):
        Y = matmat_fn(Z)
        for prev in blocks + blocks:
            Y -= prev @ (prev.T @ Y)
        Q, Rn = np.linalg.qr(Y, mode="reduced")
        del Y
        dr = np.abs(np.diag(Rn))
        ref_scale = max(float(dr[0]) if len(dr) > 0 else 1.0, 1e-12)
        keep = dr > 1e-12 * ref_scale
        if not np.any(keep):
            break
        Q = Q[:, keep]
        Z = rmatmat_fn(Q)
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
    G_b = B @ B.T
    G_b = 0.5 * (G_b + G_b.T)
    ev, evec = np.linalg.eigh(G_b)
    ko = min(k_req, len(ev))
    ord_e = np.argsort(ev)[::-1][:ko]
    s = np.sqrt(np.maximum(ev[ord_e], 0.0)).astype(np.float64)
    Ub = evec[:, ord_e]
    U = np.zeros((n_dim, ko))
    for bl, part in zip(blocks, np.split(Ub, np.cumsum([bl.shape[1] for bl in blocks])[:-1])):
        U += bl @ part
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


def _agreement(share: np.ndarray, ids: np.ndarray, z: np.ndarray) -> np.ndarray:
    """How much of the maps' agreement each of the domains ids has at every cell (rows add up to 1). A cell that was given another domain than the maps have it in (z: number within ids) is there for sure."""
    A = share[:, ids]
    other = share.argmax(axis=1) != ids[z]
    A[other] = 0.0
    A[other, z[other]] = 1.0
    return A / np.maximum(A.sum(axis=1, keepdims=True), 1e-300)



def _in_double(X: np.ndarray | sp.spmatrix) -> np.ndarray | sp.csr_matrix:
    """Values that are no counts, in double precision: fit() and transform() both start from these, so that the same cells give the same sums to the last bit."""
    return X.tocsr().astype(np.float64, copy=False) if sp.issparse(X) else np.asarray(X, dtype=np.float64)


def _row_norms(X: np.ndarray | sp.spmatrix) -> np.ndarray:
    return np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel() if sp.issparse(X) else np.sum(np.asarray(X, dtype=np.float64) ** 2, axis=1))


class DomainModel:
    """Domains of a tissue, or of several sections together, and of new tissue."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.fitted = False
        self._gene_units: GeneUnits | None = None                          # what was done to the genes of the fit, if counts were found behind it
        self._told: np.ndarray | None = None                               # while fitting: how much there was of every cell before that
        self._of_totals: OfTotals | None = None                            # how values that are no counts are brought to one total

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
        is_pp = isinstance(X, _BinaryCloglogMatrix)
        is_sp = (not is_pp) and sp.issparse(X)
        use_csr_row_stream = (
            N > 5_000
            and (
                (is_sp and X_csc is None)
                or (isinstance(X, _NullCenteredLog1pMatrix) and X._columns is None)
            )
        )
        if is_sp and X_csc is None and not use_csr_row_stream:
            X_csc = X.tocsc()

        mu = np.zeros(G, dtype=np.float64)
        var_g = np.zeros(G, dtype=np.float64)
        rho0 = np.zeros(G, dtype=np.float64)
        rho2 = np.zeros(G, dtype=np.float64)

        if use_csr_row_stream:
            # Exact unified sparse + low-rank bilinear identity for X_c = S_csr - U0 @ V:
            # ZERO dense (blk_r, G) materialization and ZERO duplicate X_csc allocation!
            G0_csr = dec.G0.tocsr()
            G0_T = G0_csr.T.tocsr()
            sample_mu = np.zeros((dec.n_samples, G), dtype=np.float64)
            H_s = np.zeros((N, dec.n_samples), dtype=np.float64)
            for s_i, idx_s in enumerate(dec.sample_indices):
                H_s[idx_s, s_i] = 1.0
            if isinstance(X, _NullCenteredLog1pMatrix):
                S_csr = (X.S_csr[row_idx] if row_idx is not None else X.S_csr).tocsr()
                W_base = (X.W_int[row_idx] if row_idx is not None else X.W_int)
                if S_csr.nnz > 0 and not np.all(np.isfinite(S_csr.data)):
                    raise ValueError("Count expression matrix X contains NaN or Inf values.")
                E_g = np.asarray(X.E_grid, dtype=np.float64)
                for s_i, idx_s in enumerate(dec.sample_indices):
                    if len(idx_s) > 0:
                        ones_s = np.ones(len(idx_s), dtype=np.float64)
                        s_sum = np.asarray(ones_s @ S_csr[idx_s], dtype=np.float64).ravel()
                        w_sum = np.asarray(ones_s @ W_base[idx_s], dtype=np.float64).ravel()
                        sample_mu[s_i] = (s_sum - w_sum @ E_g) / float(len(idx_s))
                        mu += (len(idx_s) / float(N)) * sample_mu[s_i]
                U0 = sp.hstack([W_base.tocsr(), sp.csr_matrix(H_s)], format="csr") if sp.issparse(W_base) else np.hstack([np.asarray(W_base, dtype=np.float64), H_s])
                V0 = np.vstack([E_g, sample_mu])
            else:
                S_csr = (X.tocsr()[row_idx] if row_idx is not None else X.tocsr()).tocsr()
                if S_csr.nnz > 0 and not np.all(np.isfinite(S_csr.data)):
                    raise ValueError("Sparse expression matrix X contains NaN or Inf values.")
                for s_i, idx_s in enumerate(dec.sample_indices):
                    if len(idx_s) > 0:
                        sample_mu[s_i] = np.asarray(np.ones(len(idx_s), dtype=np.float64) @ S_csr[idx_s], dtype=np.float64).ravel() / float(len(idx_s))
                        mu += (len(idx_s) / float(N)) * sample_mu[s_i]
                U0 = H_s
                V0 = sample_mu

            if not S_csr.has_canonical_format:
                S_csr = S_csr.copy()
                S_csr.sum_duplicates()
            s_x2 = np.zeros(G, dtype=np.float64)
            s_xgx = np.zeros(G, dtype=np.float64)
            s_gx2 = np.zeros(G, dtype=np.float64)
            s_gxg2x = np.zeros(G, dtype=np.float64)
            nnz_2hop = min(G, max(1, int(18 * S_csr.nnz / max(N, 1))))
            blk_r = max(16, min(2048 if N > 50_000 else 1024, int(1_500_000 // max(nnz_2hop * max(1, len(blocks_of(N))), 1))))
            spans = [(r0, min(N, r0 + blk_r)) for r0 in range(0, N, blk_r)]

            for p0, p1, p2, p3 in share_out(_cpu.forms(S_csr, G0_csr), spans):
                s_x2 += p0
                s_xgx += p1
                s_gx2 += p2
                s_gxg2x += p3

            def _dense_gram(A, B) -> np.ndarray:
                M = A.T @ B
                return M.toarray().astype(np.float64) if sp.issparse(M) else np.asarray(M, dtype=np.float64)

            def _proj_st(A) -> np.ndarray:
                blks = blocks_of(N)
                if len(blks) == 1:
                    Ad = A.toarray().astype(np.float64) if sp.issparse(A) else A
                    return np.asarray(S_csr.T @ Ad, dtype=np.float64).T
                def _blk_proj(b):
                    p0, p1 = int(S_csr.indptr[b.start]), int(S_csr.indptr[b.stop])
                    Sb = sp.csr_matrix(
                        (S_csr.data[p0:p1], S_csr.indices[p0:p1], S_csr.indptr[b.start : b.stop + 1] - p0),
                        shape=(b.stop - b.start, G),
                        copy=False,
                    )
                    Ab = A[b].toarray().astype(np.float64) if sp.issparse(A) else A[b]
                    return np.asarray(Sb.T @ Ab, dtype=np.float64)
                parts = share_out(_blk_proj, blks)
                acc_p = np.zeros_like(parts[0])
                for pt in parts:
                    acc_p += pt
                return acc_p.T

            P0 = _proj_st(U0)
            G_00 = _dense_gram(U0, U0)
            U1 = G0_csr @ U0
            G_01 = _dense_gram(U0, U1)
            G_11 = _dense_gram(U1, U1)
            A1 = U1 + (G0_T @ U0)
            del U0
            P1 = _proj_st(A1)
            del A1
            G0T_U1 = G0_T @ U1
            P2 = _proj_st(G0T_U1)
            U2 = G0_csr @ U1
            G_12 = _dense_gram(U1, U2)
            del U1
            A3 = (G0_T @ U2) + (G0_T @ G0T_U1)
            del U2, G0T_U1
            P3 = _proj_st(A3)
            del A3
            s_x2 = np.maximum(s_x2 - 2.0 * np.einsum("rg,rg->g", V0, P0) + np.einsum("rg,rg->g", V0, G_00 @ V0), 0.0)
            s_xgx = s_xgx - np.einsum("rg,rg->g", V0, P1) + np.einsum("rg,rg->g", V0, G_01 @ V0)
            s_gx2 = np.maximum(s_gx2 - 2.0 * np.einsum("rg,rg->g", V0, P2) + np.einsum("rg,rg->g", V0, G_11 @ V0), 0.0)
            s_gxg2x = s_gxg2x - np.einsum("rg,rg->g", V0, P3) + np.einsum("rg,rg->g", V0, G_12 @ V0)
            del S_csr, P0, P1, P2, P3, G0_csr, G0_T
            var_g = s_x2 / float(N)
            rho0 = np.where(var_g > 1e-8, s_xgx / (N * var_g + 1e-12), 0.0)
            rho2 = np.where(var_g > 1e-8, s_gxg2x / np.maximum(s_gx2, 1e-12), 0.0)
        else:
          # A gene is independent of the other columns. Walk cache-sized panels in parallel.
          target = max(16, (2 ** 18 // max(N, 1)) // 16 * 16)
          # The reduction along a contiguous axis of width one is pairwise;
          # avoid creating a new singleton tail when splitting larger tiles.
          # Binary residuals include saturation curves evaluated by BLAS and
          # vector exponentials. Different call boundaries or thread pools can
          # change their rounding. Keep the reference layout and peak space.
          intact = is_pp and not isinstance(X, _NullCenteredLog1pMatrix)
          block = chunk_g if intact else min(chunk_g, target)
          chunks = []
          for base in range(0, G, chunk_g):
              size = min(G-base, chunk_g)
              # Even panels avoid a short remainder, where an intermediate
              # would change from a column-major to a row-major operation.
              count = -(-size // block)
              chunks.extend((base+(size*j)//count, base+(size*(j+1))//count) for j in range(count))
          def measure(chunk):
              g0, g1 = chunk
              if is_pp:
                  Xb = X.dense_col_chunk(g0, g1, row_idx=row_idx)
                  # A full-width CSR row selection has C order, including
                  # when evaluated in cache-sized panels. Keep its reduction
                  # order rather than that of a partial CSC column selection.
                  if row_idx is not None and G <= chunk_g and isinstance(X, _NullCenteredLog1pMatrix):
                      Xb = np.ascontiguousarray(Xb)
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
          share_out(measure, chunks, 1 if intact else None)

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

        sums = sum(share_out(of_rows, blocks_of(N)))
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

    @staticmethod
    def _project_rows_linear(
        X: np.ndarray | sp.spmatrix,
        row_idx: np.ndarray,
        keep_sp: np.ndarray,
        w_g: np.ndarray,
        V_r: np.ndarray,
        mu: np.ndarray,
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
        if isinstance(X, _BinaryCloglogMatrix):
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
            proj -= mu[keep_sp] @ WV_k
            return proj
        shifts = sample_mu_k @ WV_k
        return proj - shifts[sample_codes_rows]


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
        is_pp = isinstance(X, _BinaryCloglogMatrix)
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
                M_in -= (mu_k @ Vw)[None, :]
                return M_in
            return M_in - (sample_mu_k @ Vw)[dec.sample_codes]

        def _rmat_means(U_mat: np.ndarray, rows: np.ndarray | None) -> np.ndarray:
            if sample_mu_k is None:
                return np.outer(mu_k, U_mat.sum(axis=0))
            code = dec.sample_codes if rows is None else dec.sample_codes[rows]
            sums = sp.csr_matrix((np.ones(len(code)), (code, np.arange(len(code)))), shape=(dec.n_samples, len(code))) @ U_mat
            return sample_mu_k.T @ sums

        if is_pp:
            def raw_mm(V_mat: np.ndarray) -> np.ndarray:
                Vw = V_mat * w_k[:, None]
                return _sub_means(X.matmat_k(Vw, keep_sp, row_idx=None), Vw)
            def raw_rmm(U_mat: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
                return (X.rmatmat_k(U_mat, keep_sp, row_idx=rows) - _rmat_means(U_mat, rows)) * w_k[:, None]
        elif is_sp:
            Xk_csr = X_csc[:, keep_sp].tocsr() if X_csc is not None else (X_csr if X_csr is not None else X.tocsr())[:, keep_sp]
            def raw_mm(V_mat: np.ndarray) -> np.ndarray:
                Vw = V_mat * w_k[:, None]
                return _sub_means(_product(Xk_csr, Vw), Vw)
            def raw_rmm(U_mat: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
                Xr = Xk_csr if rows is None else Xk_csr[rows]
                return (sum(share_out(lambda b: np.asarray(_csr_rows(Xr, b).T @ U_mat[b], dtype=np.float64), blocks_of(len(U_mat)))) - _rmat_means(U_mat, rows)) * w_k[:, None]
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
            def raw_rmm(U_mat: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
                acc, at = np.zeros((G, U_mat.shape[1]), dtype=np.float64), np.arange(N) if rows is None else rows
                for i0 in range(0, len(at), r_chunk):
                    acc += np.asarray(X[at[i0 : i0 + r_chunk]], dtype=np.float64).T @ U_mat[i0 : i0 + r_chunk]
                return (acc[keep_sp] - _rmat_means(U_mat, rows)) * w_k[:, None]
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
                full = isinstance(X, _BinaryCloglogMatrix)
                return (X.dense_col_chunk(0, X.shape[1], row_idx=ix)[:, kept] if full else np.asarray(X[np.ix_(ix, kept)], dtype=np.float64)) * w, L
            S = csr[ix] if len(kept) == csr.shape[1] else csr[ix][:, kept]
            return sp.csr_matrix((S.data * w[S.indices], S.indices, S.indptr), shape=S.shape), L

        if model:
            def columns(tile, ix):
                j = kept[tile]
                # Materialise consecutive runs only. A few observed genes can
                # span a much wider axis than the scratch tile.
                runs = np.split(j, 1 + np.flatnonzero(np.diff(j) != 1))
                panels = [X._ordered.tile(int(r[0]), int(r[-1]) + 1, ix) for r in runs]
                Y = panels[0] if len(runs) == 1 else np.concatenate(panels, axis=1)
                Y *= w[tile]
                return Y
            rows.columns = columns
            rows.entries = csr.nnz
        return rows, B


    @staticmethod
    def _deal(dec: SpatialComplex, again: int = 0) -> np.ndarray:
        """
        Fold of every cell. Every handful of neighbours is dealt out over all folds at random, the same way in every piece, so that copies of a tissue fall apart
        alike. The same tissue is always dealt the same way, and another one if it is dealt again.
        """
        piece = sp.csgraph.connected_components(dec.G0, directed=False)[1]
        piece[np.bincount(piece)[piece] < FOLDS] = -1                      # crumbs of tissue share their folds
        o, group, place = compact_groups(dec.place, piece, np.arange(dec.N), FOLDS)
        deal = np.random.default_rng([3, 717, again][: 2 + (again > 0)]).permuted(np.tile(np.arange(FOLDS), (int(group.max()) + 1, 1)), axis=1)
        fold = np.empty(dec.N, dtype=np.int64)
        fold[o] = deal[group, place]
        return fold

    @staticmethod
    def _cells_in_order(dec: SpatialComplex, X: np.ndarray | sp.spmatrix) -> np.ndarray:
        """The cells by section and place, and by what was measured where two of them share a place."""
        order = canonical_cell_order(dec.place, dec.sample_codes)
        one, next_ = order[:-1], order[1:]
        if not np.any(np.all(dec.place[one] == dec.place[next_], axis=1) & (dec.sample_codes[one] == dec.sample_codes[next_])):
            return order
        total = np.abs(np.asarray(X.sum(axis=0), dtype=np.float64).ravel())
        key = np.asarray(X @ np.column_stack([np.ones(len(total)), np.log1p(total), np.sqrt(total + 1.0)]), dtype=np.float64)
        return canonical_cell_order(dec.place, dec.sample_codes, tie_key=np.unique(np.round(key, 8), axis=0, return_inverse=True)[1].ravel())

    @staticmethod
    def _in_input_order(res: DomainResult, dec: SpatialComplex, order: np.ndarray) -> DomainResult:
        """What was found, for the cells and edges as the input has them. order: how the model saw the cells."""
        back = np.empty(dec.N, dtype=np.int64)
        back[order] = np.arange(dec.N)
        for name in ("domains", "embedding_h1", "embedding_bv", "niche_score", "confidence"):
            setattr(res, name, getattr(res, name)[back])
        ends, place = np.sort(back[dec.edges], axis=1), np.empty(dec.E, dtype=np.int64)
        place[np.lexsort((ends[:, 1], ends[:, 0]))] = np.arange(dec.E)
        res.edge_integrity = res.edge_integrity[place]
        return res

    @workers
    def fit(self, dec: SpatialComplex, X: np.ndarray | sp.spmatrix, n_domains: int | None = None, _allow_count_model: bool = True) -> DomainResult:
        """The domains of a tissue; n_domains: their number, if it is given."""
        if np.ndim(X) != 2 or X.shape[0] != dec.N:
            raise ValueError(f"X must have a row for each of the {dec.N} cells that coords names, and a column for every gene; its shape is {np.shape(X)}.")
        if n_domains is not None and not 1 <= int(n_domains) <= dec.N:
            raise ValueError(f"n_domains must be at least 1 and at most the number of cells ({dec.N}), got {n_domains}.")
        self._gene_units = self._of_totals = None
        # Recover primitive counts before duplicate-coordinate tie breaking so normalized inputs match raw byte-for-byte.
        use_count_model = bool(_allow_count_model and is_raw_integer_counts(X))
        use_binary_model = bool(_allow_count_model and (not use_count_model) and is_binary_count_matrix(X))
        if _allow_count_model and (not use_count_model) and (not use_binary_model):
            X, use_count_model, self._gene_units = recovered_counts(X)
        told = None                                                        # how much of every cell there is to see, if its total is taken out
        if (not use_count_model) and (not use_binary_model):
            X = measured = _in_double(X)
            self._of_totals = OfTotals.of(one := in_one_form(X)) if _allow_count_model else None
            if self._of_totals is not None:
                measured, told, X = one, np.sqrt(row_sums(one, one.data**2)), self._of_totals(one)
        else:
            measured = X
        given, dec = dec, dec.facing(X)
        order = self._cells_in_order(dec, measured)                        # two cells at one place may differ in nothing but their total
        self._told = None if told is None else told[order]
        raw_sp_counts = bool(use_count_model and sp.issparse(X))
        dec, (X, self._genes) = dec.taken_in(order), in_one_order(X, order, dtype=np.float64 if (raw_sp_counts or not use_binary_model) else None)
        N, total, self.hot_ = dec.N, np.asarray(X.sum(axis=1), dtype=np.float64).ravel(), None
        # Sections fitted together differ in tissue and in chemistry; only the chemistry is taken out (see sections.py).
        log_eff, disjoint_bio = None, False
        if use_count_model and dec.n_samples > 1:
            log_eff, disjoint_bio = _section_efficiencies_with_regime(X, dec.place, dec.sample_indices)
        self._section_log_eff = log_eff
        self._section_names = np.asarray(dec.sample_names) if dec.n_samples > 1 else None
        self._section_origin = None
        X_csr = X_csc = None
        for what in ("pg", "ag", "L_med", "L_grid", "E_grid"):
            setattr(self, f"_count_model_{what}", None)
        for what in ("pg", "ag", "bg"):
            setattr(self, f"_binary_model_{what}", None)
        if use_count_model:
            X_work = _NullCenteredLog1pMatrix(X, dec.sample_indices, dec=dec, log_eff=log_eff, section_of_cell=dec.sample_codes, own_csr=raw_sp_counts)
            X = None
            self._count_model_pg, self._count_model_ag, self._count_model_L_med = X_work.p_g.copy(), X_work.alpha_g.copy(), float(X_work.L_med)
            self._count_model_L_grid, self._count_model_E_grid = X_work.L_grid.copy(), X_work.E_grid_common.copy()
        elif use_binary_model:
            X_work = _BinaryCloglogMatrix(X, dec.sample_indices, dec=dec)
            X = None
            self._binary_model_pg, self._binary_model_ag, self._binary_model_bg = X_work.p_g_global.copy(), X_work.a_g_global.copy(), X_work.b_g_global.copy()
        else:
            X_work = X
            if sp.issparse(X):
                X_csr, X_csc = X.tocsr(), None

        del X
        mu, keep_sp, w_g = self._compute_spatial_gene_weights(dec, X_work, X_csc=X_csc)
        w_even, var_even = self._w_even, self._var_even
        t = Neighbourhood(dec.G0, dec.place)
        V, A, sample_mu = self._programs(dec, X_work, mu, keep_sp, w_g, t, X_csc=X_csc, X_csr=X_csr)
        between = np.zeros((len(V), 0))                                    # directions in which whole sections differ
        if log_eff is not None:
            # Programs are learned inside sections; their levels are compared between sections on one common origin.
            sec_cnt = np.bincount(dec.sample_codes, minlength=dec.n_samples).astype(np.float64)
            self._section_origin = (sec_cnt @ sample_mu) / N
            if disjoint_bio:
                # Pairwise DESeq-anchored BIC selected sparse biological divergence H_bio over global chemistry H_chem:
                # programs span these axes too, so Z / Z_free carry the disjoint section signal.
                _, s_bet, Vt_bet = np.linalg.svd((sample_mu - self._section_origin[None, :]) * np.sqrt(sec_cnt / N)[:, None], full_matrices=False)
                if len(s_bet) > 0 and float(s_bet[0]) > 1e-12:
                    between = Vt_bet[s_bet > 1e-6 * float(s_bet[0])].T
            sample_mu = np.repeat(self._section_origin[None], dec.n_samples, axis=0)
        s_exp = np.sqrt(total / X_work.L_med) if use_count_model else None
        fold = self._deal(dec)

        mm, rmm, _ = self._weighted_products(dec, X_work, mu, keep_sp, w_g, X_csc=X_csc, X_csr=X_csr)
        genes, everyone = len(V), np.arange(N, dtype=np.int64)

        def of_genes(w: np.ndarray, V: np.ndarray, rows: np.ndarray = everyone) -> np.ndarray:
            return self._project_rows_linear(
                X_work, rows, keep_sp, w, V, mu, dec.n_samples, dec.sample_codes[rows] if dec.n_samples > 1 else None, sample_mu, X_csr=X_csr,
            )

        # What a cell is does not depend on where it is: its states are the leading components of all genes, those too that are nowhere more than elsewhere
        self.V_states = w_even[keep_sp, None] * self._states(*self._weighted_products(dec, X_work, mu, keep_sp, w_even, X_csc=X_csc, X_csr=X_csr)[:2], N, genes)
        Y = of_genes(np.ones(len(mu)), self.V_states)
        self.products = Products(Y, total)

        def project(w: np.ndarray, V: np.ndarray, rows: np.ndarray = everyone, even: np.ndarray | None = None) -> np.ndarray:
            """Cells on programs, which have a row for every gene and, below them, one for every product of two states. even: a factor for what genes give."""
            Z = of_genes(w, V[:genes], rows)
            return (Z if even is None else even[rows, None] * Z) + self.products.on(Y[rows], total[rows], V[genes:])

        def left_out(w: np.ndarray, V: np.ndarray, A: np.ndarray, programs=lambda R, out: R) -> list[np.ndarray]:
            """
            The programs as they are without the cells of each fold. They are made of sums over cells, V = X_w^T A, so what a fold put into them can be taken
            out exactly. With thousands of genes directions of pure noise look smooth on the very cells they were learned from; on the others they do not.
            """
            rmm = self._weighted_products(dec, X_work, mu, keep_sp, w, X_csc=X_csc, X_csr=X_csr)[1]
            return [programs(V - rmm(A[fold == f], np.flatnonzero(fold == f)), fold == f) for f in range(FOLDS)]

        def unseen(w: np.ndarray, programs: list[np.ndarray], even: np.ndarray | None = None) -> np.ndarray:
            """Every cell on the programs that it had no part in."""
            out = np.empty((N, programs[0].shape[1]))
            for f, P in enumerate(programs):
                out[fold == f] = project(w, P, np.flatnonzero(fold == f), even)
            return out

        # Two kinds of programs side by side, of genes and of products of states, those of products in units in which a cell is as noisy as on those of genes
        (M, A_products, known), of_products = self._programs_of_products(self.products, Y, total, dec, t), lambda M: np.vstack([np.zeros((genes, M.shape[1])), M])
        no_products = lambda V: np.vstack([V, np.zeros((len(self.products), V.shape[1]))])  # noqa: E731
        times = lambda w, V: np.concatenate([w[keep_sp], np.ones(len(self.products))])[:, None] * V  # noqa: E731     gene weights on programs

        def on_programs(V: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray, int]:
            """
            All programs, those V of genes first: as they are, as they are without the cells of each fold, and the cells on both; and how many of them are made of genes. Every cell as
            programs see it that it had no part in: how many domains there are, and what a small structure is, is judged on these values.
            """
            if between.shape[1]:
                Q, R = np.linalg.qr(between - V @ (V.T @ between), mode="reduced")
                Q = Q[:, np.abs(np.diag(R)) > 1e-8]
                V, A = np.hstack([V, Q]), np.hstack([A, np.zeros((N, Q.shape[1]))])        # no cell has made them: they are the same without any fold
            V_free, first = [no_products(P) for P in left_out(w_g, V, A)], V.shape[1]
            V = no_products(V)
            if M.shape[1]:
                M_free = [of_products(M - known @ self.products.from_cells(Y[fold == f], total[fold == f], A_products[fold == f])) for f in range(FOLDS)]
                unit = unseen(w_g, V_free)
                unit = np.sqrt(np.mean((unit - t.smooth(unit, WIDE)) ** 2))
                V, V_free = np.hstack([V, unit * of_products(M)]), [np.hstack([P, unit * Q]) for P, Q in zip(V_free, M_free)]
            return V, V_free, project(w_g, V), unseen(w_g, V_free), first

        more, finer = V.shape[1] == PROGRAMS, 1                            # whether all programs that were looked for were found, so that there may be more
        V, V_free, Z, Z_free, first = on_programs(V, A)
        del A

        def wider():
            """
            Twice as many programs, and again, as long as each of those that were found is one that cells which had no part in it share with their contacts: then there may be more. Of the
            new ones those are given of which this is true. If all new ones together tell less of what places have in common than one of those before, they make no domains: with very many
            cells there is no end of such. Yields how many were looked for before, and what on_programs() makes of all.
            """
            if not more:
                return
            most, (there, much) = PROGRAMS, self._agreed(t, Z_free[:, :PROGRAMS], s_exp, dec)
            there, much = bool(there.all()), float(much.sum())
            while there:
                W, A, _ = self._programs(dec, X_work, mu, keep_sp, w_g, t, X_csc=X_csc, X_csr=X_csr, most=2 * most)
                found = W.shape[1]
                if found <= most:
                    break
                W, W_free, Q, Q_free, last = on_programs(W, A)
                stay = np.ones(Q.shape[1], dtype=bool)
                stay[most:found], new = self._agreed(t, Q_free[:, most:found], s_exp, dec)
                new = float(new[stay[most:found]].sum())
                if new < much / most:
                    break
                there, much = found == 2 * most and bool(stay.all()), much + new
                yield most, (W[:, stay], [P[:, stay] for P in W_free], Q[:, stay], Q_free[:, stay], int(stay[:last].sum()))
                most *= 2

        self.cv_pval_: float | None = None
        self.count_info_: dict | None = None
        self.maps = Consensus()

        def cut(k: int) -> np.ndarray:
            self._share, self._groups = self.maps.fit(t, Z, Z_free, fold % 2 == 0, s_exp, k)
            return self._share.argmax(axis=1)

        def count(cells: np.ndarray, Z_free: np.ndarray, finer: int, only_flat: bool = False, above: int = 0) -> tuple[int, dict]:
            """Number of domains among some of the cells, as if the others had not been measured. only_flat: it is needed only if they are flat; above: and if there are more than that."""
            here, values = np.zeros(N), Z_free[cells]
            here[cells] = 1.0 if s_exp is None else s_exp[cells]

            def smooth(F: np.ndarray, rounds: tuple[int, ...] = ROUNDS):
                full = np.zeros((N, F.shape[1]))
                full[cells] = F
                return (U[cells] for U in t.rounds(full, here, rounds))

            return domain_count(smooth, values, values - next(smooth(values, (FINEST,))), only_flat=only_flat, finer=finer, above=above)

        if n_domains is not None:
            for most, programs in wider() if int(n_domains) > PROGRAMS + 1 else ():
                if int(n_domains) > most + 1:                              # as many as r programs can tell apart
                    V, V_free, Z, Z_free, first = programs
                else:
                    break
            domains = cut(int(n_domains))
        else:
            varied = float(np.sum((Z - Z.mean(axis=0)) ** 2)) > 1e-12 * max(Z.size, 1)
            by_chance = lambda fold: self._by_chance(dec, X_work, total, t, fold, X_csc=X_csc, X_csr=X_csr, disjoint_sections=between.shape[1] > 0)  # noqa: E731
            self.cv_pval_ = by_chance(fold) if varied and dec.E > 0 else 1.0
            if _NULL_ALPHA**2 <= self.cv_pval_ < _NULL_ALPHA:              # which half of the cells was asked about the other is chance: if that may be all, two of three have to say so
                self.cv_pval_ = float(np.median([self.cv_pval_, *(by_chance(self._deal(dec, again)) for again in (1, 2))]))
            k_sel = 1
            if self.cv_pval_ < _NULL_ALPHA:
                k_sel, self.count_info_ = count(everyone, Z_free, finer)
                # r programs tell r + 1 domains apart. Where there are half as many domains as programs or leaves, more of both are looked at. If the tissue on these is made of more flat
                # domains than that, they are needed; otherwise what else varies in it only blurs the maps, and it is left out
                for most, programs in wider() if 2 * k_sel >= min(PROGRAMS, FOREST[0][0]) else ():
                    k, info = count(everyone, programs[3], 2 * most // PROGRAMS, only_flat=True, above=most + 1)
                    if info["exact"] and k > most + 1:
                        (V, V_free, Z, Z_free, first), k_sel, self.count_info_, finer = programs, k, info, 2 * most // PROGRAMS
            domains = cut(k_sel)
        self._shown = self._shared(t, Z_free, s_exp, dec)                  # the programs that the embedding consists of
        if self.count_info_ is None or self.count_info_["exact"]:
            Z_free = None                                                  # nothing is counted again
        even_all, V_fine_free = np.ones(len(mu)), []

        # Thin layers, small niches and sharp borders, judged on the unsmoothed cells. With a given number of domains a small structure has to be
        # worth more than one of them and replaces it. Otherwise it is one more domain, if the tissue without it is made of flat domains.
        def programs_for(z: np.ndarray) -> tuple:
            """All programs a small structure in the domains z can show in, and every cell on them: as it is, and as programs see it that it had no part in."""
            self._depth_law = None
            if use_count_model or use_binary_model:
                self._depth_law = depth_law(Z[:, :first], total, z)
            even, s_fine = depth_scales(self._depth_law, total)
            put = lambda A: even[:, None] * A  # noqa: E731
            _, rmm_even, means = self._weighted_products(dec, X_work, mu, keep_sp, w_even, X_csc=X_csc, X_csr=X_csr)
            units, both = w_g / np.maximum(w_even, 1e-300), lambda P, Q: [np.hstack(q) for q in zip(P, Q)]
            # What tells the domains apart, what neighbours share beyond that, and what only a few cells have (in the units of w_even)
            tell = contrasts(np.hstack([put(Z[:, :first]), Z[:, first:]]), s_fine, z)
            V_loc, A_loc = local_programs(lambda V: put(mm(V)), lambda A: rmm(put(A)), genes, dec.G0, s_fine, z, dec.sample_codes)
            V_all, V_out = times(units, np.hstack([V @ tell, no_products(V_loc)])), [times(units, P @ tell) for P in V_free]
            if V_loc.shape[1]:
                V_out = both(V_out, [times(units, no_products(P)) for P in left_out(w_g, V_loc, put(A_loc))])
            known = V_all[:genes, np.any(V_all[:genes] != 0.0, axis=0)]
            A_hot, programs, self.hot_ = hot_programs(
                *self._rows_in_parts(dec, X_work, mu, keep_sp, w_even, means), var_even[keep_sp], even, lambda A: rmm_even(put(A)),
                known @ _common_basis(known, min(tell.shape[1], known.shape[1])), dec.G0, dec.place, s_fine, z, dec.sample_codes,
            )
            if A_hot.shape[1]:
                sums = rmm_even(put(A_hot))
                V_all, V_out = np.hstack([V_all, no_products(programs(sums))]), both(V_out, map(no_products, left_out(w_even, sums, put(A_hot), programs)))
            B = _common_basis(V_all, tell.shape[1])
            self.V_fine, V_fine_free[:] = times(w_even, V_all @ B), [times(w_even, P @ B) for P in V_out]
            return project(even_all, self.V_fine, even=even), unseen(even_all, V_fine_free, even), s_fine

        def structures(z: np.ndarray, add: bool) -> list[np.ndarray]:
            """Looks for small structures in a tissue with the domains z, and returns the cells of each."""
            self._dom_ids, z = np.unique(z, return_inverse=True)
            self.fine = FineStep()
            if len(self._dom_ids) < 2 or dec.E == 0:
                self.V_fine, self._depth_law = times(w_g, V), None
                return []
            groups = self._groups.indices.reshape(N, -1) if sp.issparse(self._groups) else self._groups
            self.fine.fit(*programs_for(z), t.votes, z, _agreement(self._share, self._dom_ids, z), groups, dec.sample_codes, add=add)
            return [q["cells"] for q in self.fine.found]

        # Flat domains can be counted, and a small structure is one more. A graded tissue has a resolution, not a number: there a structure takes the place
        # of a domain. Small structures can hide that a tissue is made of flat domains, so it is counted once more without them
        flat = self.count_info_ is not None and self.count_info_["exact"]
        small = structures(domains, add=flat)
        if self.count_info_ is not None and small and not flat:
            k_rest, self.count_info_["rest"] = count(np.setdiff1d(everyone, np.concatenate(small)), Z_free, finer, only_flat=True)
            if self.count_info_["rest"]["exact"]:
                domains = cut(k_rest)
                structures(domains, add=True)
        self._apart = None
        if self.fine.first is None:
            domains = np.unique(domains, return_inverse=True)[1]
        else:
            domains = self.fine.finish(dec.place)
            apart = self.fine.directions()
            self._apart = np.hstack([P @ apart for P in V_fine_free])
        k_raw, domains_pre_gate = len(self._dom_ids) if self.fine.first is None else len(self.fine.last[1]), domains
        domains = self._whole(dec, t, total, domains, lambda V, even: project(even_all, V, even=even), keep=n_domains is not None)

        # Numbers by size, largest first; equal sizes by their first cell
        # A domain that was only seen in pieces without structure has the number of the domain that its cells went to: labels stay in 0..k_best-1, for single cells too.
        counts = np.bincount(domains, minlength=k_raw)
        live = np.flatnonzero(counts > 0)
        first_pos = np.full(len(live), N, dtype=np.int64)
        u_ord, idx_ord = np.unique(domains, return_index=True)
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
        self.V = V
        self.n_domains = k_best
        self._fit_exact_k = bool(n_domains is not None)
        self._sample_mu = sample_mu if dec.n_samples > 1 else None
        self._rms = None
        self.fitted = True
        probs_final = self._remap_probs(getattr(self.fine, "probs_", None), k_best)
        conf_final = probs_final[np.arange(N), domains] if probs_final is not None else self._share.max(axis=1)
        res = self._result(dec, t, Z, s_exp, domains, k_best, conf_final, self._groups, total <= 0.0 if use_count_model else np.zeros(N, dtype=bool), probs=probs_final)
        for item in self.fine.found:
            item["cells"] = np.sort(order[item["cells"]])
        if self.hot_:
            self.hot_["places"] = [int(order[p]) for p in self.hot_["places"]]
        return self._in_input_order(res, given, order)

    def _remap_probs(self, probs_raw: np.ndarray | None, k_best: int) -> np.ndarray | None:
        """Remap post-FineStep posterior probabilities from raw FineStep labels onto canonical 0..k_best-1 labels."""
        if probs_raw is None or self._number is None or probs_raw.shape[1] != len(self._number):
            return None
        out = np.zeros((probs_raw.shape[0], k_best), dtype=np.float64)
        for old_id, new_id in enumerate(self._number):
            if 0 <= int(new_id) < k_best:
                out[:, int(new_id)] += probs_raw[:, old_id]
        rs = out.sum(axis=1, keepdims=True)
        return np.where(rs > 1e-300, out / np.maximum(rs, 1e-300), 1.0 / max(k_best, 1))

    def _result(
        self, dec: SpatialComplex | None, t: Neighbourhood, Z: np.ndarray, s_exp: np.ndarray | None, domains: np.ndarray, n_domains: int, confidence: np.ndarray,
        groups: sp.csr_matrix | None, empty: np.ndarray, probs: np.ndarray | None = None,
    ) -> DomainResult:
        """The domains together with what fit() and transform() show of the field they come from."""
        Z = Z[:, self._shown]
        near, wide = t.rounds(Z, s_exp, (FINEST, 2 * WIDE))
        if self._rms is None:
            self._rms = float(np.sqrt(np.mean(np.sum(wide * wide, axis=1)))) + 1e-12
        sharp = _hemisphere_lift(wide, self._rms)
        near[empty], sharp[empty] = 0.0, 0.0
        integrity = np.ones(0 if dec is None else dec.E)
        if groups is not None and len(integrity):
            of = groups.indices.reshape(len(Z), -1) if sp.issparse(groups) else groups
            integrity = np.concatenate([np.mean(of[dec.edges[b, 0]] == of[dec.edges[b, 1]], axis=1) for b in blocks_of(dec.E)])
        if probs is not None and len(integrity):
            # Combine pre-FineStep consensus agreement with post-FineStep posterior co-membership so borders of
            # rescued niches and shifted boundaries drop cleanly near 0.
            p_agree = np.concatenate([np.sum(probs[dec.edges[b, 0]] * probs[dec.edges[b, 1]], axis=1) for b in blocks_of(dec.E)])
            integrity = np.minimum(integrity, p_agree)
        # Local leave-self-out 2-hop L1 neighborhood standardization of niche_score (O(E) sparse matvec, robust to
        # adjacent outlier pairs) so tight-domain outliers are never inverted below diffuse-region normals.
        dev = np.linalg.norm(Z - near, axis=1)
        glob_scale = float(np.mean(dev)) if len(dev) else 1.0
        if dec is not None and dec.E > 0:
            g1 = np.asarray(dec.G0 @ dev).ravel()
            g2 = np.asarray(dec.G0 @ g1).ravel()
            d_self = np.asarray(dec.G0.multiply(dec.G0.T).sum(axis=1)).ravel()
            g2_lso = np.where(d_self < 0.999, (g2 - d_self * dev) / np.maximum(1.0 - d_self, 1e-12), g1)
            w_deg = np.asarray(dec.G0.sum(axis=1)).ravel()
            loc_sc = np.where(w_deg > 1e-12, np.maximum(np.where(g2_lso > 0.0, g2_lso, g1), 0.0), glob_scale)
            niche_score = dev / np.maximum(loc_sc, max(1e-6 * glob_scale, 1e-12))
        else:
            niche_score = dev / max(glob_scale, 1e-12)
        lag1 = 0.0 if dec is None else float(np.sum(Z * (dec.G0 @ Z)) / max(np.sum(Z ** 2), 1e-12))
        return DomainResult(
            domains=domains, embedding_bv=sharp, embedding_h1=near, edge_integrity=integrity, niche_score=niche_score, confidence=confidence,
            n_domains=n_domains, n_spatial_genes=int(np.sum(self.keep_sp)), lag1_coherence=lag1,
        )

    def _programs(
        self, dec: SpatialComplex, X: np.ndarray | sp.spmatrix, mu: np.ndarray, keep_sp: np.ndarray, w_g: np.ndarray, t: Neighbourhood,
        X_csc: sp.csc_matrix | None = None, X_csr: sp.csr_matrix | None = None, seen: np.ndarray | None = None, n_steps: int = 6, most: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """
        The gene programs that neighbours share: at most so many (PROGRAMS) leading directions V of the weighted matrix after it is averaged over the contacts, the scores A of the cells
        that make them, V = X_w' A, and the means of the sections. seen: the cells that make them (all).
        """
        N, G = dec.N, int(np.sum(keep_sp))
        mm, rmm, sample_mu = self._weighted_products(dec, X, mu, keep_sp, w_g, X_csc=X_csc, X_csr=X_csr)
        smooth, spread = _averages(t, seen)
        U, s, Vt = _block_krylov_svd(
            lambda V: smooth(mm(V)), lambda U: rmm(spread(U)), N, G, max(1, min(most or PROGRAMS, N - 1, G - 1)), n_steps=n_steps, extra=8,
        )
        U, Vt = svd_flip(U, Vt, u_based_decision=False)
        there = _smoother_than_noise(smooth, mm(Vt.T), s)
        there[0] = True
        # A cross-fitted null consumes the directions only, not their preimages.
        preimages = None if seen is not None else spread(U[:, there] / np.maximum(s[there], 1e-300))
        return Vt[there].T.copy(), preimages, sample_mu

    @staticmethod
    def _states(mm, rmm, n: int, n_genes: int, seen: np.ndarray | None = None) -> np.ndarray:
        """Leading principal components of cells as they are; count derived by Shannon spectral effective rank of excess singular energy."""
        one = np.ones((n, 1)) if seen is None else seen.astype(np.float64)[:, None]
        k_cap = max(1, min(PROGRAMS, n - 1, n_genes - 1))
        U, s, Vt = _block_krylov_svd(lambda V: one * mm(V), lambda U: rmm(one * U), n, n_genes, k_cap, n_steps=6, extra=8)
        _, Vt = svd_flip(U, Vt, u_based_decision=False)
        pos = s > 1e-9 * max(float(s[0]), 1e-300)
        s_p, Vt_p = s[pos], Vt[pos]
        if len(s_p) <= 2:
            k_use = len(s_p)
        else:
            m_s = len(s_p)
            q = (3 * m_s) // 4
            s_edge = float(s_p[-1]) + (m_s - 1) * max(float(s_p[q] - s_p[-1]), 0.0) / max(m_s - 1 - q, 1) if m_s >= 4 else float(s_p[-1])
            n_sig = int(np.sum(s_p > s_edge))
            e = np.maximum(s_p ** 2 - s_p[-1] ** 2, 0.0)
            tot = float(e.sum())
            if tot <= 1e-300:
                k_use = min(m_s, 2)
            else:
                p = e[e > 0.0] / tot
                er = int(np.ceil(float(np.exp(-np.sum(p * np.log(p))))))
                k_use = int(np.clip(min(er, max(n_sig, 2)), 2, m_s))
        return Vt_p[:k_use].T.copy()

    @staticmethod
    def _programs_of_products(products: Products, Y: np.ndarray, depth: np.ndarray, dec: SpatialComplex, t: Neighbourhood, seen: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Programs M of the products of states whose averages differ between places, by more than noise makes of them and by more than the averages of the
        states do: where cells have other means their products differ as well, and that is known already. The same cells with random signs show what chance can
        do; a program counts for the share of it that is more, and most tissue has none. Y: the cells on their states. A cell that has nothing to do with its
        neighbours varies by 1 in a program, times the root of this share, or by less where the program follows the means. Also the scores A of the cells that
        make the programs and the matrix C of what is known: M = C products.from_cells(A).
        """
        if len(products) == 0:
            return np.zeros((0, 0)), np.zeros((dec.N, 0)), np.zeros((0, 0))
        smooth, spread = _averages(t, seen)
        one = np.ones(dec.N) if seen is None else seen.astype(np.float64)
        square = lambda F: sum(share_out(lambda b: F[b].T.astype(np.float64) @ F[b], blocks_of(dec.N)))  # noqa: E731

        def centred(F: np.ndarray) -> np.ndarray:
            for ix in dec.sample_indices:                                            # as for genes: learned inside sections
                F[ix] -= ((one[ix] @ F[ix]) / max(float(one[ix].sum()), 1.0)).astype(F.dtype)
            return F

        P = centred(np.concatenate(share_out(lambda b: products.of(Y[b], depth[b]).astype(np.float32), blocks_of(dec.N))))
        sign = 2.0 * np.random.default_rng([8, 717]).integers(0, 2, (dec.N, 4)) - 1.0
        left = float(np.mean(smooth(sign) ** 2))
        p2_sum = sum(share_out(lambda b: float(one[b] @ np.sum(P[b].astype(np.float64) ** 2, axis=1)), blocks_of(dec.N)))
        noise = left * (p2_sum / P.shape[1])
        if not np.isfinite(noise) or noise <= 1e-30:
            return np.zeros((len(products), 0)), np.zeros((dec.N, 0)), np.zeros((len(products), len(products)))
        known = square(centred(products.of_averages(smooth(Y)).astype(np.float32))) + noise * np.eye(len(products))
        null_eigs = []
        for q in range(4):
            Sq = smooth((sign[:, [q]] * P).astype(np.float32))
            null_eigs.append(float(eigh(square(Sq), known, eigvals_only=True)[-1]))
            del Sq
        chance = next_max(null_eigs)
        S = smooth(P)
        del P
        s, M = eigh(square(S), known)
        s, M = s[s > chance][::-1], M[:, s > chance][:, ::-1]
        if M.shape[1] == 0:
            del S
            return np.zeros((len(products), 0)), np.zeros((dec.N, 0)), np.linalg.inv(known)
        M = M * np.sign(M[np.abs(M).argmax(axis=0), np.arange(M.shape[1])]) * np.sqrt(left * float(one.sum()) * (1.0 - chance / s))
        Ms = (M / s).astype(np.float64)
        proj = np.concatenate(share_out(lambda b: S[b].astype(np.float64) @ Ms, blocks_of(dec.N)))
        del S
        return M, spread(proj), np.linalg.inv(known)

    def _project_with_basis(
        self,
        X_new: np.ndarray | sp.spmatrix,
        V_basis: np.ndarray,
        dec_new: SpatialComplex | None = None,
        origin: np.ndarray | None = None,
        weighted: bool = False,
        center_unseen: bool = False,
    ) -> np.ndarray:
        """Project on a basis of the fit, times the gene weights unless it is `weighted` already. Known training sections keep their learned
        efficiencies/origins; unseen query slides project against frozen reference parameters unless `center_unseen=True`."""
        mu_k = self.mu[self.keep_sp]
        WV = V_basis if weighted else self.w_g[self.keep_sp, None] * V_basis
        seen = self._sections_of_fit(dec_new) if dec_new is not None else None
        bpg_fit = getattr(self, "_binary_model_pg", None)
        bag_fit = getattr(self, "_binary_model_ag", None)
        bbg_fit = getattr(self, "_binary_model_bg", None)
        if bpg_fit is not None:
            if dec_new is not None and center_unseen:
                X_bm = _BinaryCloglogMatrix(X_new, dec_new.sample_indices, p_g_fixed=None, dec=dec_new)
                proj = X_bm.matmat_k(WV, self.keep_sp, row_idx=None)
                for idx_s in dec_new.sample_indices:
                    proj[idx_s] -= proj[idx_s].mean(axis=0, keepdims=True)
                return proj
            s_idx = [np.arange(X_new.shape[0], dtype=np.int64)]
            X_bm = _BinaryCloglogMatrix(X_new, s_idx, p_g_fixed=bpg_fit, a_g_fixed=bag_fit, b_g_fixed=bbg_fit)
            proj = X_bm.matmat_k(WV, self.keep_sp, row_idx=None)
            return proj - mu_k @ WV
        pg_fit = getattr(self, "_count_model_pg", None)
        if pg_fit is not None:
            has_known = seen is not None and bool(np.any(seen >= 0))
            if dec_new is not None and (has_known or center_unseen):
                proj = np.zeros((X_new.shape[0], WV.shape[1]), dtype=np.float64)
                if np.any(seen < 0):
                    if center_unseen:
                        X_nb = _NullCenteredLog1pMatrix(X_new, dec_new.sample_indices, dec=dec_new)
                        proj = X_nb.matmat_k(WV, self.keep_sp, row_idx=None)
                    else:
                        u_rows = np.flatnonzero(seen[dec_new.sample_codes] < 0)
                        X_u = _NullCenteredLog1pMatrix(
                            X_new.tocsr()[u_rows] if sp.issparse(X_new) else np.asarray(X_new)[u_rows],
                            [np.arange(len(u_rows), dtype=np.int64)],
                            p_g_fixed=pg_fit,
                            alpha_g_fixed=getattr(self, "_count_model_ag", None),
                            L_med_fixed=getattr(self, "_count_model_L_med", None),
                            L_grid_fixed=getattr(self, "_count_model_L_grid", None),
                            E_grid_fixed=getattr(self, "_count_model_E_grid", None),
                        )
                        proj[u_rows] = X_u.matmat_k(WV, self.keep_sp, row_idx=None) - (mu_k @ WV)[None, :]
                if has_known:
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
                    if seen[s_i] >= 0:
                        if origin is not None:
                            proj[idx_s] -= (origin @ WV)[None, :]
                        else:
                            proj[idx_s] -= (mu_k @ WV)[None, :]
                    elif center_unseen:
                        proj[idx_s] -= proj[idx_s].mean(axis=0, keepdims=True)
                return proj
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
            return proj - mu_k @ WV
        if sp.issparse(X_new):
            Xk = X_new.tocsc()[:, self.keep_sp]
            proj = np.asarray(Xk @ WV, dtype=np.float64)
        else:
            Xk = np.asarray(X_new, dtype=np.float64)[:, self.keep_sp]
            proj = Xk @ WV
        if dec_new is not None:
            smu = getattr(self, "_sample_mu", None)
            for s_i, idx_s in enumerate(dec_new.sample_indices):
                if seen is not None and seen[s_i] >= 0 and smu is not None and int(seen[s_i]) < len(smu):
                    proj[idx_s] -= (smu[int(seen[s_i])] @ WV)[None, :]
                elif center_unseen:
                    proj[idx_s] -= proj[idx_s].mean(axis=0, keepdims=True)
                else:
                    proj[idx_s] -= (mu_k @ WV)[None, :]
            return proj
        return proj - mu_k @ WV

    def _sections_of_fit(self, dec_new: SpatialComplex) -> np.ndarray:
        """Which section of a joint fit every new section is, by name; -1 for a section the fit has not seen."""
        names = getattr(self, "_section_names", None)
        if names is None:
            return np.full(dec_new.n_samples, -1, dtype=np.int64)
        at = {str(n): i for i, n in enumerate(names)}
        return np.array([at.get(str(n), -1) for n in dec_new.sample_names], dtype=np.int64)


    def _by_chance(self, dec: SpatialComplex, X, depth: np.ndarray, t: Neighbourhood, fold: np.ndarray, X_csc=None, X_csr=None, disjoint_sections: bool = False) -> float:
        """
        The chance that cells which have nothing to do with their neighbours look as much as if they had.

        Half of the cells, those of every second fold, make programs and say from their places what the other half should be; then the halves change roles.
        Given the half that predicts, every other cell times what is predicted for it has mean 0, and they are independent of each other. Counts are taken
        as they are, less depth times the mean profile of their section: that has mean 0 at every depth, whatever the noise. So has detected or not, less
        what the depth of the cell makes of it (see depth.py). Other values are bounded, since single ones can be as far off as they like. If expression shows
        nothing, the products of the states of the cells are asked in the same way. How large a product is depends on the depth of the cell, and which cells
        have that depth depends on how well a place was captured. So only places are compared where cells are equally deep, as those that predict tell.
        """
        N, code = dec.N, dec.sample_codes
        H = sp.csr_matrix((np.ones(N), (code, np.arange(N))), shape=(dec.n_samples, N))
        counts, binary = isinstance(X, _NullCenteredLog1pMatrix), isinstance(X, _BinaryCloglogMatrix) and not isinstance(X, _NullCenteredLog1pMatrix)
        if not counts and not binary:
            # On continuous inputs, X.sum(axis=1) cancels to 0 on centered/standardized matrices; row L2 norm tracks local technical amplitude!
            depth = _row_norms(X) if self._told is None else self._told

        def level(F: np.ndarray, w: np.ndarray, H: sp.csr_matrix = H) -> np.ndarray:
            """Mean of every section (or other group of cells, the rows of H), at each of its cells."""
            return H.T @ (np.asarray(H @ (w[:, None] * F)) / np.maximum(np.asarray(H @ w), 1e-300)[:, None])

        def _predict_capture(train_mask: np.ndarray, target_mask: np.ndarray) -> np.ndarray:
            """Nested seen-only spatial capture instrument: zero held-cell depth ever enters."""
            def _cols(mask: np.ndarray, test: np.ndarray) -> np.ndarray:
                z = np.zeros((N, 1), dtype=np.float64)
                for s_i in range(dec.n_samples):
                    m_s = mask & (code == s_i)
                    if np.any(m_s):
                        z[m_s, 0] = rankdata(depth[m_s]) / float(np.sum(m_s))
                M_x = np.hstack([u[test] for u in t.rounds(z, mask.astype(np.float64), ROUNDS)])
                c_t = code[test]
                for s_i in range(dec.n_samples):
                    ts = c_t == s_i
                    if np.any(ts):
                        M_x[ts] -= M_x[ts].mean(axis=0, keepdims=True)
                return M_x

            zx, zy = [], []
            for f_v in np.unique(fold[train_mask]):
                fit_m = train_mask & (fold != f_v)
                val_m = train_mask & (fold == f_v)
                if not (np.any(fit_m) and np.any(val_m)):
                    continue
                x_v = _cols(fit_m, val_m)
                y_v = np.zeros(int(np.sum(val_m)), dtype=np.float64)
                c_v = code[val_m]
                d_v = depth[val_m]
                for s_i in range(dec.n_samples):
                    fs = fit_m & (code == s_i)
                    vs = c_v == s_i
                    if np.any(fs) and np.any(vs):
                        tr_s = np.sort(depth[fs])
                        y_s = (np.searchsorted(tr_s, d_v[vs], "left") + np.searchsorted(tr_s, d_v[vs], "right") + 1.0) / (2.0 * len(tr_s))
                        y_v[vs] = y_s - float(np.mean(y_s))
                zx.append(x_v)
                zy.append(y_v)
            X_t = _cols(train_mask, target_mask)
            if not zx:
                return X_t.mean(axis=1)
            co = np.linalg.lstsq(np.vstack(zx), np.concatenate(zy), rcond=None)[0]
            return X_t @ co

        def _capture_instrument(seen: np.ndarray) -> np.ndarray:
            """Out-of-fold spatial capture score for every cell (held cells strictly from seen; seen cells nested OOF)."""
            d_hat = np.zeros(N, dtype=np.float64)
            d_hat[~seen] = _predict_capture(seen, ~seen)
            for f_v in np.unique(fold[seen]):
                tgt = seen & (fold == f_v)
                tr = seen & (~tgt)
                if np.any(tr) and np.any(tgt):
                    d_hat[tgt] = _predict_capture(tr, tgt)
            return d_hat

        def equally_deep(seen: np.ndarray, d_hat: np.ndarray) -> sp.csr_matrix:
            """Groups of unseen cells of one section at equal predicted spatial capture (zero held-depth leakage)."""
            ix = np.flatnonzero(~seen)
            told = d_hat[ix]
            order, n = np.lexsort((told, code[ix])), np.bincount(code[ix], minlength=dec.n_samples)
            of = code[ix][order]
            place = (np.arange(len(ix)) - (np.cumsum(n) - n)[of]) * np.maximum(np.round(np.cbrt(n)), 1).astype(np.int64)[of] // np.maximum(n, 1)[of]
            group = np.cumsum(np.r_[0, (np.diff(place) != 0) | (np.diff(of) != 0)])
            return sp.csr_matrix((np.ones(len(ix)), (group, ix[order])), shape=(int(group[-1]) + 1, N))

        def chance(Y: np.ndarray, size: np.ndarray, seen: np.ndarray, groups: sp.csr_matrix = H) -> float:
            """Correlation-free minimum one-sided Student-t p-value across ROUNDS on unseen cells."""
            best = 1.0
            for F in t.rounds(Y / np.maximum(size, 1e-12)[:, None], size * seen, ROUNDS):
                q = np.einsum("ij,ij->i", Y, F - level(F, size * (1.0 - seen), groups))[~seen]
                spread = float(np.std(q, ddof=1)) if len(q) > 2 else 0.0
                if spread > 1e-300:
                    best = min(best, float(student_t.sf(float(np.mean(q)) * np.sqrt(len(q)) / spread, len(q) - 1)))
            return best

        if counts:
            total = np.where(X.empty, 0.0, X.L)
            step = max(1, min(65536, N * 2**20 // max(1, X.S_csr.nnz)))
            H_null = sp.csr_matrix((np.ones(N), (np.zeros(N, dtype=np.int64), np.arange(N))), shape=(1, N)) if disjoint_sections else H
        between, halves, least, asked = _BetweenPlaceBinary(X, dec) if binary else None, [], 1.0, 2 * 2 * len(ROUNDS)
        for seen in (fold % 2 == 0, fold % 2 == 1):
            ix = np.flatnonzero(seen)
            W = dec.G0[ix][:, ix]
            if W.nnz == 0 or len(ix) == N:
                continue
            half = SimpleNamespace(
                N=len(ix), n_samples=dec.n_samples, sample_codes=code[ix], sample_indices=_group_indices_by_sample(code[ix], dec.n_samples),
                G0=(sp.diags(1.0 / np.maximum(np.asarray(W.sum(axis=1)).ravel(), 1e-300)) @ W).tocsr(),
            )
            values = between.trained_on(ix) if binary else (_seen_only_count_view(X, dec, seen, self._section_log_eff) if (counts and isinstance(X, _NullCenteredLog1pMatrix)) else X)
            try:
                mu, keep, w = self._compute_spatial_gene_weights(half, values, row_idx=ix, X_csc=X_csc)
            except ValueError as problem:
                if "fewer than 2 non-constant genes" in str(problem):
                    continue
                raise
            halves.append((seen, values, mu, keep, self._w_even))
            V = self._programs(dec, values, mu, keep, w, t, X_csc=X_csc, X_csr=X_csr, seen=seen, n_steps=3)[0]
            if counts:
                # Strictly seen-only profile & overall: zero held-half count leakage into B or Y!
                def totals_seen(b):
                    value = np.zeros((dec.n_samples, X.shape[1]))
                    for lo in range(b.start, b.stop, step):
                        r = slice(lo, min(lo + step, b.stop))
                        m_r = seen[r]
                        if not np.any(m_r):
                            continue
                        A = X.counts(r)[m_r]
                        np.add.at(value, (np.repeat(code[r][m_r], np.diff(A.indptr)), A.indices), A.data)
                    return value
                sums_s = sum(share_out(totals_seen, blocks_of(N)))
                tot_s = np.bincount(code[ix], total[ix], dec.n_samples)
                seen_pos = sums_s.sum(axis=0) > 0.0
                overall_s = np.maximum(sums_s.sum(axis=0) / max(float(tot_s.sum()), 1e-300), 1e-300)
                profile_s = np.broadcast_to(overall_s[None, :], sums_s.shape).copy() if disjoint_sections else (sums_s / np.maximum(tot_s, 1e-300)[:, None])
                if disjoint_sections:
                    p_s = sums_s / np.maximum(tot_s, 1e-300)[:, None]
                    d_s = np.where(seen_pos[keep][None, :], ((p_s - overall_s[None, :])[:, keep]) / np.sqrt(overall_s[keep])[None, :], 0.0)
                    _, sb, Vtb = np.linalg.svd(d_s, full_matrices=False)
                    if len(sb) > 0 and float(sb[0]) > 1e-12:
                        V = np.hstack([V, Vtb[0:1].T])
                B, size = np.zeros((len(mu), V.shape[1])), total
                use_g = keep & seen_pos
                B[use_g] = (w[use_g] / np.maximum(self._w_even[use_g], 1e-300) / np.sqrt(overall_s[use_g]))[:, None] * V[seen_pos[keep]]
                Y = np.empty((N, B.shape[1]))
                levels = profile_s @ B
                def apply(b):
                    Y[b] = X.counts(b) @ B
                    Y[b] -= total[b, None] * levels[code[b]]
                share_out(apply, blocks_of(N, step))
            else:
                size = np.ones(N)
                Y = self._project_rows_linear(values, np.arange(N), keep, w, V, mu, 1, None, None, X_csr=X_csr)
                Y -= level(Y, 1.0 - seen)
                if not binary:
                    far = np.einsum("ij,ij->i", Y, Y)
                    Y /= np.sqrt(far + max(float(np.median(far)), 1e-300))[:, None]
                    Y -= level(Y, 1.0 - seen)
            # what is bounded depends on how much was seen of a cell, so then as well only cells are compared of which as much was seen
            groups = H_null if (counts and disjoint_sections) else H if self._told is None or counts or binary else equally_deep(seen, _capture_instrument(seen))
            least = min(least, chance(Y, size, seen, groups=groups))
        if asked * least < _NULL_ALPHA:
            return min(1.0, asked * least)
        for seen, values, mu, keep, w in halves:
            mm, rmm, _ = self._weighted_products(dec, values, mu, keep, w, X_csc=X_csc, X_csr=X_csr)
            Y = self._project_rows_linear(values, np.arange(N), keep, w, self._states(mm, rmm, N, int(np.sum(keep)), seen), mu, 1, None, None, X_csr=X_csr)
            # Second-order products block ONLY: condition on strictly seen-only spatial capture instrument D_hat
            # (independent of each held cell's intrinsic RNA -> closes the Berkson collider with zero held-depth leakage).
            d_hat = _capture_instrument(seen)
            products = Products(Y, d_hat, seen)
            M = self._programs_of_products(products, Y, d_hat, dec, t, seen)[0]
            if M.shape[1] == 0:
                continue
            P = products.on(Y, d_hat, M)
            products.learn_depth(Y, d_hat, np.flatnonzero(~seen))
            P[~seen] = products.on(Y[~seen], d_hat[~seen], M)
            least = min(least, chance(P - level(P, 1.0 - seen), np.ones(N), seen, equally_deep(seen, d_hat)))
        return min(1.0, asked * least)

    @staticmethod
    def _agreed(t: Neighbourhood, Z: np.ndarray, s: np.ndarray | None, dec: SpatialComplex) -> tuple[np.ndarray, np.ndarray]:
        """Which columns of Z cells have in common with their contacts, by more than chance; and how much of every column it is."""
        if Z.shape[1] == 0:
            return np.zeros(0, dtype=bool), np.zeros(0)
        s = np.ones(dec.N) if s is None else s
        both = np.array(share_out(lambda j: [a.sum() for a in agreement(Z[:, [j]], s, t.contacts, dec.sample_codes, dec.n_samples)], list(range(Z.shape[1]))))
        return ndtr(-both[:, 0] / np.sqrt(np.maximum(both[:, 1], 1e-300))) < _NULL_ALPHA / Z.shape[1], both[:, 0]

    @classmethod
    def _shared(cls, t: Neighbourhood, Z: np.ndarray, s: np.ndarray | None, dec: SpatialComplex) -> np.ndarray:
        """The same, or all of them if there are none."""
        there = cls._agreed(t, Z, s, dec)[0]
        return there if there.any() else ~there

    def _whole(self, dec: SpatialComplex, t: Neighbourhood, total: np.ndarray, z: np.ndarray, project, keep: bool) -> np.ndarray:
        """
        A detached piece of tissue may be one domain, whatever the domains z of the tissue say about it. Where a piece has several of them, its cells must agree with
        their contacts in the directions in which the domains differ. If they do so no more than chance would have it, the piece is one domain: that of most
        of its cells. keep: domains that would be lost altogether keep their cells.
        """
        n, piece = sp.csgraph.connected_components(dec.G0, directed=False)
        several = np.flatnonzero(np.bincount(np.unique(piece * (int(z.max()) + 1) + z) // (int(z.max()) + 1), minlength=n) > 1)
        if n < 2 or len(several) == 0 or self._apart is None:
            return z
        even, s = depth_scales(self._depth_law, total)
        Y = project(self._apart, even).reshape(dec.N, FOLDS, -1)[np.arange(dec.N), self._deal(dec)]
        both, var = agreement(Y, s, t.contacts, piece, n)
        chance, z = ndtr(-both / np.sqrt(np.maximum(var, 1e-300))), z.copy()
        first = np.full(n, dec.N)
        np.minimum.at(first, piece, np.arange(dec.N))
        size = np.bincount(z)
        for c in sorted(several[chance[several] > _NULL_ALPHA / len(several)], key=lambda c: (-chance[c], first[c])):
            cells = np.flatnonzero(piece == c)
            here = np.bincount(z[cells], minlength=len(size))
            most = int(here.argmax())
            if keep and np.any(np.delete(here == size, most) & (np.delete(here, most) > 0)):
                continue
            size -= here
            size[most] += len(cells)
            z[cells] = most
        return z

    def _final_domains(self, share: np.ndarray, project, total: np.ndarray, dec: SpatialComplex | None, t: Neighbourhood | None, return_probs: bool = False):
        """From what the maps say to the domains of fit(): same steps on the unsmoothed cells, same test of detached pieces, same numbers. total: depth of the cells."""
        domains = share.argmax(axis=1)
        if self.fine.last is None:
            out = self._number[self._from_component(domains, lambda: 0)]
            return (out, None) if return_probs else out
        even, s = depth_scales(self._depth_law, total)
        Z = project(self.V_fine, even)
        if dec is None:
            z_out, probs = self.fine.nearest(Z, s, return_probs=True)
            out = self._number[z_out]
            return (out, probs) if return_probs else out
        z = self._from_component(domains, lambda: self.fine.nearest(Z, s, first=True))
        z, probs = self.fine.apply(Z, s, t.votes, z, _agreement(share, self._dom_ids, z), dec.place, return_probs=True)
        out = self._number[self._whole(dec, t, total, z, project, keep=self._fit_exact_k)]
        return (out, probs) if return_probs else out

    def _from_component(self, components: np.ndarray, otherwise) -> np.ndarray:
        """Domain that fit() started from for every branch of the consensus; otherwise() for branches that held no cell in fit()."""
        at = np.full(max(self.maps.k, int(np.max(components, initial=0)) + 1), -1, dtype=np.int64)
        at[self._dom_ids] = np.arange(len(self._dom_ids))
        out = at[np.asarray(components, dtype=np.int64)]
        return np.where(out < 0, otherwise(), out) if out.min(initial=0) < 0 else out

    def transform(self, dec_new: SpatialComplex | None, X_new: np.ndarray | sp.spmatrix, center_samples: bool = False) -> DomainResult:
        """The domains of the fit in new tissue, or in single cells if dec_new is None: the same steps with everything that fit() learned."""
        if not self.fitted:
            raise RuntimeError("DomainModel must be fitted before calling transform().")
        if X_new.shape[1] != len(self.mu):
            raise ValueError(f"X_new has {X_new.shape[1]} genes, expected {len(self.mu)} from fit().")
        given, order = dec_new, None
        if self._count_model_pg is not None and not is_raw_integer_counts(X_new):
            counts = None if self._gene_units is None else self._gene_units.counts(X_new)
            X_new = recovered_counts(X_new)[0] if counts is None else counts
            if self._gene_units is not None and not is_raw_integer_counts(X_new) and not is_binary_count_matrix(X_new):      # cells of which little was seen
                raise ValueError("X_new holds no counts and was not scaled as the tissue of fit() was: give it scaled by the same means and deviations, or as counts.")
        if self._count_model_pg is None and getattr(self, "_binary_model_pg", None) is None:
            X_new = measured = _in_double(X_new)
            if self._of_totals is not None:
                measured, X_new = in_one_form(X_new), self._of_totals(X_new)
        else:
            measured = X_new
        if given is not None:
            dec_new = given.facing(X_new)
            order = self._cells_in_order(dec_new, measured)
            dec_new = dec_new.taken_in(order)
        X_new = in_one_order(X_new, order, self._genes)[0]

        N_new = X_new.shape[0]
        use_count_model = self._count_model_pg is not None
        total = np.asarray(X_new.sum(axis=1), dtype=np.float64).ravel()
        of_genes = lambda V, weighted: self._project_with_basis(  # noqa: E731
            X_new, V, dec_new=dec_new, origin=self._section_origin, weighted=weighted, center_unseen=center_samples)
        genes, Y = int(np.sum(self.keep_sp)), of_genes(self.V_states, True)

        def project(V: np.ndarray, even: np.ndarray | None = None, weighted: bool = True) -> np.ndarray:
            """As in fit()."""
            Z = of_genes(V[:genes], weighted)
            return (Z if even is None else even[:, None] * Z) + self.products.on(Y, total, V[genes:])

        Z = project(self.V, weighted=False)
        empty = total <= 0.0 if use_count_model else np.zeros(N_new, dtype=bool)
        s_exp = np.sqrt(total / self._count_model_L_med) if use_count_model else None
        if dec_new is None:
            t = Neighbourhood(sp.csr_matrix((N_new, N_new)), np.zeros((N_new, 2)))
            share, groups = self.maps.predict(t, Z, s_exp)
            domains, raw_pf = self._final_domains(share, project, total, None, None, return_probs=True)
            pf = self._remap_probs(raw_pf, self.n_domains)
            cf = pf[np.arange(N_new), domains] if pf is not None else share.max(axis=1)
            return self._result(None, t, Z, s_exp, domains, self.n_domains, cf, groups, empty, probs=pf)

        t = Neighbourhood(dec_new.G0, dec_new.place)
        share, groups = self.maps.predict(t, Z, s_exp)
        domains, raw_pf = self._final_domains(share, project, total, dec_new, t, return_probs=True)
        pf = self._remap_probs(raw_pf, self.n_domains)
        cf = pf[np.arange(N_new), domains] if pf is not None else share.max(axis=1)
        res = self._result(
            dec_new, t, Z, s_exp, domains, self.n_domains if self._fit_exact_k else int(len(np.unique(domains))), cf, groups, empty, probs=pf,
        )
        return self._in_input_order(res, given, order)
