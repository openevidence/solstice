"""
Strictly Y-Independent Tripartite Calibrated Spatially Variable Gene (SVG) Discovery (Native 2D, 3D & Multi-Sample).

Universal Production Architecture:
  1. Multiscale Band-Pass Kurtosis-Exact Satterthwaite generalized chi^2:
     Var(Q_g) = 2 * tr((B^T B)^2) + max(0, kappa_{4,g}) * sum_i ((B^T B)_ii)^2.
  2. Split-Probe Calibrated Riemannian-Metric 2D/3D Expected-Euler-Characteristic (GKF)
     fusing Rank-Inverse-Normal band-pass residuals (dense/heavy-tailed) with the outlier-invariant
     Leave-Self-Out (LSO) Binary-Indicator Bennett bound on the pole-free Matern-1 resolvent R_lam^2
     via Liu-Xie ACAT (exact sparse null control + high power on weak sparse hotspots).
  3. Streaming All-Tile Welch-Tiled Full-Resolution Window-Debiased 2D/3D Whittle Spatial Periodogram
     with exact Hermitian unique_mask deduplication, Gamma-Satterthwaite probe-variance calibration
     for averaged Welch spectra, and Nyquist frequency bound k_hi = min(0.45 / h0, 0.90 * k_nyq).
  4. Uncapped dyadic scale ladder, per-connected-component centering on the coarsest band, exact sparse O(nnz log nnz)
     rank-inverse-normal transform, and scale-streamed N-adaptive gene batching.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import uniform_filter
from scipy.special import gammaincc
from scipy.stats import gamma, norm, rankdata
try:
    import torch as _torch
    _HAS_TORCH = True
except ImportError:
    _torch = None
    _HAS_TORCH = False
from .canonical import (
    acat_combine,
    bh_fdr,
    canonical_cell_order,
    fit_binary_cloglog_newton,
    gcv_ridge_residual,
    gkf_exact_metric_pvalue,
    gkf_exact_metric_pvalues_vec,
    liu_tang_zhang_chi2_pvalues,
    is_binary_count_matrix,
    is_raw_integer_counts,
    satterthwaite_chi2_pvalue,
)
from .depth import DepthCurves
from .geometry import SpatialComplex, NyquistGrid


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
    n_half: int = 0
    achieved_rel_se: float | None = None


def _center_by_sample(Xb: np.ndarray, dec: SpatialComplex) -> np.ndarray:
    if dec.n_samples <= 1:
        return Xb - Xb.mean(axis=0, keepdims=True)
    Xc = Xb.copy()
    for idx_s in dec.sample_indices:
        Xc[idx_s] -= Xc[idx_s].mean(axis=0, keepdims=True)
    return Xc




def _col_nnz_from_csc(
    blk: sp.csc_matrix,
    sample_codes: np.ndarray | None = None,
    n_samples: int = 1,
) -> np.ndarray:
    """Count non-zero entries per column from a CSC slice (skips explicit zeros and duplicate coords)."""
    if blk.nnz > 0 and not blk.has_canonical_format:
        blk = blk.copy()
        blk.sum_duplicates()
    gb = blk.shape[1]
    indptr = blk.indptr
    data = blk.data
    if sample_codes is None or n_samples <= 1:
        out = np.empty(gb, dtype=np.int64)
        for j in range(gb):
            s0, s1 = int(indptr[j]), int(indptr[j + 1])
            out[j] = 0 if s0 == s1 else int(np.count_nonzero(data[s0:s1]))
        return out
    indices = blk.indices
    out = np.zeros((n_samples, gb), dtype=np.int64)
    for j in range(gb):
        s0, s1 = int(indptr[j]), int(indptr[j + 1])
        if s0 == s1:
            continue
        for k0 in range(s0, s1, 4096):
            k1 = min(s1, k0 + 4096)
            d_k = data[k0:k1]
            r_k = indices[k0:k1]
            if np.any(d_k == 0):
                r_k = r_k[d_k != 0]
            if len(r_k) > 0:
                out[:, j] += np.bincount(sample_codes[r_k], minlength=n_samples)
    return out




def _non_singleton_mask(M: np.ndarray) -> np.ndarray:
    """Shift- and scale-invariant non-singleton mask: >= 2 entries > col min AND >= 2 entries < col max, chunked for zero peak-RSS bloat."""
    n_rows, n_cols = M.shape
    if n_rows < 4:
        return np.zeros(n_cols, dtype=bool)
    c_min = np.min(M, axis=0)
    c_max = np.max(M, axis=0)
    gt_cnt = np.zeros(n_cols, dtype=np.int32)
    lt_cnt = np.zeros(n_cols, dtype=np.int32)
    step = 1024
    for r0 in range(0, n_rows, step):
        blk = M[r0 : r0 + step]
        gt_cnt += np.sum(blk > c_min[None, :], axis=0, dtype=np.int32)
        lt_cnt += np.sum(blk < c_max[None, :], axis=0, dtype=np.int32)
    return (gt_cnt >= 2) & (lt_cnt >= 2)


def _build_component_projector(dec: SpatialComplex):
    """Exact ker(K) projector (per-connected-component centering; subsumes sample centering and zeros isolated nodes)."""
    n_comp, labels = connected_components(dec.G0, directed=False, return_labels=True)
    if n_comp <= 1:
        return 1, labels, None
    counts = np.bincount(labels, minlength=n_comp).astype(np.float64)
    inv_counts = 1.0 / np.maximum(counts, 1.0)
    return n_comp, labels, inv_counts


def _center_by_component(Xb: np.ndarray, n_comp: int, labels: np.ndarray, inv_counts: np.ndarray | None) -> np.ndarray:
    if n_comp <= 1 or inv_counts is None:
        return Xb - Xb.mean(axis=0, keepdims=True)
    sums = np.zeros((n_comp, Xb.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, Xb)
    means = sums * inv_counts[:, None]
    return Xb - means[labels]


def _sparse_rin_col(col_csc: sp.csc_matrix, N: int) -> np.ndarray:
    """Exact Blom rank-inverse-normal on a single sparse CSC column in O(nnz log nnz)."""
    data = col_csc.data
    idx = col_csc.indices
    nz = data != 0.0
    if not np.all(nz):
        data = data[nz]
        idx = idx[nz]
    nnz = len(data)
    n_zero = N - nnz
    n_neg = int(np.sum(data < 0.0)) if nnz > 0 else 0
    rk_zero = n_neg + 0.5 * (n_zero + 1.0)
    ri_zero = float(norm.ppf((rk_zero - 0.375) / (N + 0.25)))
    ri = np.full(N, ri_zero, dtype=np.float64)
    if nnz > 0:
        rk_nz = rankdata(data)
        rk_nz = np.where(data > 0.0, rk_nz + n_zero, rk_nz)
        ri[idx] = norm.ppf((rk_nz - 0.375) / (N + 0.25))
    return (ri - float(np.mean(ri))) / max(float(np.std(ri)), 1.0)


def _sidak_from_min_p(p1: float, n_modes: int) -> float:
    lam = float(n_modes) * float(np.clip(p1, 1e-300, 1.0))
    pc = float(-np.expm1(-lam)) if lam < 1e-2 else float(1.0 - np.exp(-min(lam, 700.0)))
    return float(np.clip(pc, 1e-300, 1.0 - 1e-4))




def _estimate_eb_ivw_exposure(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    X_csc: sp.csc_matrix | None,
    lib_raw: np.ndarray,
    lam_med: float,
    Z_probe: np.ndarray,
    batch_genes: int,
    n_iter: int = 8,
    c_se: float = 2.0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, str]:
    """2-start Empirical-Bayes Inverse-Variance Weighted (EB-IVW) mesoscale compositional exposure.

    Alternates gene-level Cauchy-SNR weights w_j = 1 / (1 + (max(0, chi_bar_j - 1) / (c_se * se_chi))^2)
    paired with exact NB inverse-variance weights u_j = w_j / (1 + alpha_j * mu_bar_j) and weighted
    exposure factors f_i = sum_j u_j sX_ij / (sL_i * sum_j u_j p_j), shrunk toward 1.0 by exact
    Empirical-Bayes sampling variance of f_i. Initialized from both (A) f = 1 (exact raw-total
    Multinomial) and (B) median smoothed log-ratio, selecting the fixed point maximizing the effective
    constant-gene count sum_j w_j (exact 50% compositional breakdown point). Streams when N * G > 64M;
    the cached path chunks all float64 arithmetic in <= 8M-element blocks (no full N x G float64 copy).
    """
    N, G = X.shape
    is_sp = X_csc is not None
    if G < 2 or N < 4:
        return np.ones(N, dtype=np.float64), None, None, "raw"

    sL = np.maximum(dec.solve_resolvent(lib_raw, lam_med), 1e-12)
    RZ = dec.solve_resolvent(Z_probe, lam_med)
    n_eff_i = 1.0 / np.maximum(np.mean(RZ * RZ, axis=1), 1e-12)
    del RZ

    S = dec.n_samples
    pg_list = [np.zeros(G, dtype=np.float64) for _ in range(S)]
    al_list = [np.zeros(G, dtype=np.float64) for _ in range(S)]
    tot_list = [max(float(np.sum(lib_raw[ix])), 0.0) for ix in dec.sample_indices]
    lmean_list = [float(np.mean(lib_raw[ix])) if len(ix) > 0 else 0.0 for ix in dec.sample_indices]
    use_cache = (int(N) * int(G) <= 250_000_000)
    sX_cache = np.empty((N, G), dtype=np.float32) if use_cache else None
    n_bins = 256
    h_lo, h_hi = -4.0, 4.0
    h_sc = float(n_bins - 1) / (h_hi - h_lo)
    med_hist = np.zeros((N, n_bins), dtype=np.int32) if not use_cache else None
    fin_g = np.zeros(G, dtype=bool)

    for g0 in range(0, G, batch_genes):
        g1 = min(G, g0 + batch_genes)
        Xb = (X_csc if (g0 == 0 and g1 == G) else X_csc[:, g0:g1]).toarray().astype(np.float64) if is_sp else np.asarray(X[:, g0:g1], dtype=np.float64)
        fg = np.all(np.isfinite(Xb), axis=0)
        fin_g[g0:g1] = fg
        if not np.any(fg):
            if sX_cache is not None:
                sX_cache[:, g0:g1] = 0.0
            continue
        fi_loc = np.flatnonzero(fg)
        Xa = Xb[:, fi_loc]
        sXa = np.maximum(dec.solve_resolvent(Xa, lam_med), 0.0)
        if sX_cache is not None:
            sX_cache[:, g0:g1] = 0.0
            sX_cache[:, g0 + fi_loc] = sXa.astype(np.float32)
        for s_i, idx_s in enumerate(dec.sample_indices):
            ts = tot_list[s_i]
            if ts <= 1e-12 or len(idx_s) < 2:
                continue
            ls = lib_raw[idx_s]
            Xs = Xa[idx_s]
            pg_b = np.sum(Xs, axis=0) / ts
            pg_list[s_i][g0 + fi_loc] = pg_b
            mu0 = ls[:, None] * pg_b[None, :]
            v0 = mu0 * np.maximum(1.0 - pg_b[None, :], 0.0)
            df0 = Xs - mu0
            al_b = np.maximum(0.0, np.sum(df0 * df0 - v0, axis=0) / np.maximum(np.sum(mu0 * mu0, axis=0), 1e-12))
            al_list[s_i][g0 + fi_loc] = al_b
            if med_hist is not None:
                ok_loc = np.flatnonzero(pg_b > 0.0)
                if len(ok_loc) > 0:
                    mu_s = sL[idx_s, None] * pg_b[None, ok_loc]
                    lr = np.log(np.maximum(sXa[np.ix_(idx_s, ok_loc)], 1e-12) / np.maximum(mu_s, 1e-12))
                    bi = np.clip(np.rint((lr - h_lo) * h_sc).astype(np.int32), 0, n_bins - 1)
                    for cj in range(bi.shape[1]):
                        med_hist[idx_s, bi[:, cj]] += 1

    f_out = np.ones(N, dtype=np.float64)
    wj_out = np.ones((S, G), dtype=np.float64)
    we_out = np.zeros((S, G), dtype=np.float64)
    any_updated = False

    if use_cache and sX_cache is not None:
        for s_i, idx_s in enumerate(dec.sample_indices):
            ns = len(idx_s)
            ts = tot_list[s_i]
            if ns < 4 or ts <= 1e-12:
                continue
            pg = pg_list[s_i]
            ok_idx = np.flatnonzero(fin_g & (pg > 0.0))
            ga = len(ok_idx)
            if ga < 2:
                continue
            ls = lib_raw[idx_s]
            sls = sL[idx_s]
            ne_s = np.maximum(n_eff_i[idx_s], 1.0)
            ne_safe = ne_s[:, None]
            pga = pg[ok_idx]
            ala = al_list[s_i][ok_idx]
            mu_bar = lmean_list[s_i] * pga
            nb_scale = 1.0 / (1.0 + ala * mu_bar)
            single_s = (S == 1)
            df_dom = max(float(ns) / float(np.mean(ne_s)), 2.0)
            z_den = max(c_se * float(np.sqrt(2.0 / df_dom)), 1e-6)

            use_gpu_eb = (dec.device == "cuda" and _HAS_TORCH and _torch.cuda.is_available() and (ns * ga <= 250_000_000))
            if use_gpu_eb:
                sX_sub = sX_cache[:, ok_idx] if single_s else sX_cache[np.ix_(idx_s, ok_idx)]
                sX_t = _torch.from_numpy(np.ascontiguousarray(sX_sub, dtype=np.float32)).cuda()
                pga_t = _torch.from_numpy(pga.astype(np.float32)).cuda()
                ala_t = _torch.from_numpy(ala.astype(np.float32)).cuda()
                nbs_t = _torch.from_numpy(nb_scale.astype(np.float32)).cuda()
                sls_t = _torch.from_numpy(sls.astype(np.float32)).cuda()
                ne_t = _torch.from_numpy(ne_s.astype(np.float32)).cuda()[:, None]
                log_pga_t = _torch.log(pga_t.clamp_min(1e-12))[None, :]
                log_sls_t = _torch.log(sls_t.clamp_min(1e-12))[:, None]
                med_r = np.empty(ns, dtype=np.float64)
                r_chk_g = max(1, min(ns, int(32_000_000 // max(ga, 1))))
                for i0 in range(0, ns, r_chk_g):
                    i1 = min(ns, i0 + r_chk_g)
                    lr_t = _torch.log(sX_t[i0:i1].clamp_min(1e-12)) - log_sls_t[i0:i1] - log_pga_t
                    med_r[i0:i1] = _torch.exp(_torch.quantile(lr_t, 0.5, dim=1)).cpu().numpy().astype(np.float64)
                med_r = np.clip(np.where(np.isfinite(med_r) & (med_r > 0.0), med_r, 1.0), 0.05, 20.0)
                med_r *= ts / max(float(np.sum(ls * med_r)), 1e-12)

                best_sc = -1.0
                best_f = np.ones(ns, dtype=np.float64)
                best_u = nb_scale.copy()
                c_chk_g = max(16, min(ga, int(64_000_000 // max(ns, 1))))
                for f0 in (np.ones(ns, dtype=np.float64), med_r):
                    f_i = f0.copy()
                    w_j = np.ones(ga, dtype=np.float64)
                    for _ in range(n_iter):
                        u_prev = w_j * nb_scale
                        up_sum = max(float(np.sum(u_prev * pga)), 1e-12)
                        f_sls_t = _torch.from_numpy((f_i * sls).astype(np.float32)).cuda()[:, None]
                        we_all_t = _torch.from_numpy(((u_prev * pga) / up_sum).astype(np.float32)).cuda()
                        num_t = _torch.zeros(ns, dtype=_torch.float32, device="cuda")
                        w_new = np.empty(ga, dtype=np.float64)
                        for j0 in range(0, ga, c_chk_g):
                            j1 = min(ga, j0 + c_chk_g)
                            sb_t = sX_t[:, j0:j1]
                            mu_t = f_sls_t * pga_t[None, j0:j1]
                            v_t = (mu_t * ((1.0 - we_all_t[None, j0:j1]).clamp_min(0.0) + ala_t[None, j0:j1] * mu_t) / ne_t).clamp_min(1e-12)
                            ex_t = (_torch.mean(((sb_t - mu_t) ** 2) / v_t, dim=0) - 1.0).clamp_min(0.0)
                            zv_t = ex_t / float(z_den)
                            wc_t = 1.0 / (1.0 + zv_t * zv_t)
                            w_new[j0:j1] = wc_t.cpu().numpy().astype(np.float64)
                            num_t.addmv_(sb_t, wc_t * nbs_t[j0:j1])
                        num = num_t.cpu().numpy().astype(np.float64)
                        w_j = w_new
                        u_j = w_j * nb_scale
                        den = sls * max(float(np.sum(u_j * pga)), 1e-12)
                        f_new = num / np.maximum(den, 1e-12)
                        s_u2p = float(np.sum(u_j * u_j * pga))
                        s_u2ap2 = float(np.sum(u_j * u_j * ala * pga * pga))
                        v_f = (sls * s_u2p + (sls * sls) * s_u2ap2) / np.maximum(ne_s * den * den, 1e-12)
                        tau2 = max(0.0, float(np.var(f_new - 1.0)) - float(np.mean(v_f)))
                        w_eb = tau2 / np.maximum(tau2 + v_f, 1e-12)
                        f_new = 1.0 + w_eb * (f_new - 1.0)
                        f_new = np.where(np.isfinite(f_new) & (f_new > 1e-6), f_new, 1.0)
                        f_new *= ts / max(float(np.sum(ls * f_new)), 1e-12)
                        f_i = f_new
                    sc_v = float(np.sum(w_j))
                    if sc_v > best_sc + 1e-9:
                        best_sc = sc_v
                        best_f = f_i
                        best_u = w_j * nb_scale
                del sX_t, pga_t, ala_t, nbs_t, sls_t, ne_t
            else:
                r_chk = max(1, min(ns, int(8_000_000 // max(ga, 1))))
                log_pga = np.log(np.maximum(pga, 1e-12))[None, :]
                med_r = np.empty(ns, dtype=np.float64)
                for i0 in range(0, ns, r_chk):
                    i1 = min(ns, i0 + r_chk)
                    rb = (sX_cache[i0:i1, ok_idx] if single_s else sX_cache[np.ix_(idx_s[i0:i1], ok_idx)]).astype(np.float64)
                    lr = np.log(np.maximum(rb, 1e-12)) - np.log(np.maximum(sls[i0:i1], 1e-12))[:, None] - log_pga
                    med_r[i0:i1] = np.exp(np.median(lr, axis=1))
                med_r = np.clip(np.where(np.isfinite(med_r) & (med_r > 0.0), med_r, 1.0), 0.05, 20.0)
                med_r *= ts / max(float(np.sum(ls * med_r)), 1e-12)

                c_chk = max(16, min(ga, int(8_000_000 // max(ns, 1))))
                best_sc = -1.0
                best_f = np.ones(ns, dtype=np.float64)
                best_u = nb_scale.copy()
                for f0 in (np.ones(ns, dtype=np.float64), med_r):
                    f_i = f0.copy()
                    w_j = np.ones(ga, dtype=np.float64)
                    for _ in range(n_iter):
                        u_prev = w_j * nb_scale
                        up_sum = max(float(np.sum(u_prev * pga)), 1e-12)
                        f_sls = (f_i * sls)[:, None]
                        num = np.zeros(ns, dtype=np.float64)
                        w_new = np.empty(ga, dtype=np.float64)
                        for j0 in range(0, ga, c_chk):
                            j1 = min(ga, j0 + c_chk)
                            oj = ok_idx[j0:j1]
                            sb = (sX_cache[:, oj] if single_s else sX_cache[np.ix_(idx_s, oj)]).astype(np.float64)
                            pg_c = pga[j0:j1][None, :]
                            al_c = ala[j0:j1][None, :]
                            we_c = (u_prev[j0:j1] * pga[j0:j1])[None, :] / up_sum
                            mu_s = f_sls * pg_c
                            v_null = np.maximum(mu_s * (np.maximum(1.0 - we_c, 0.0) + al_c * mu_s) / ne_safe, 1e-12)
                            ex = np.maximum(0.0, np.mean(((sb - mu_s) ** 2) / v_null, axis=0) - 1.0)
                            zv = ex / z_den
                            wc = 1.0 / (1.0 + zv * zv)
                            w_new[j0:j1] = wc
                            num += sb @ (wc * nb_scale[j0:j1])
                        w_j = w_new
                        u_j = w_j * nb_scale
                        den = sls * max(float(np.sum(u_j * pga)), 1e-12)
                        f_new = num / np.maximum(den, 1e-12)
                        s_u2p = float(np.sum(u_j * u_j * pga))
                        s_u2ap2 = float(np.sum(u_j * u_j * ala * pga * pga))
                        v_f = (sls * s_u2p + (sls * sls) * s_u2ap2) / np.maximum(ne_s * den * den, 1e-12)
                        tau2 = max(0.0, float(np.var(f_new - 1.0)) - float(np.mean(v_f)))
                        w_eb = tau2 / np.maximum(tau2 + v_f, 1e-12)
                        f_new = 1.0 + w_eb * (f_new - 1.0)
                        f_new = np.where(np.isfinite(f_new) & (f_new > 1e-6), f_new, 1.0)
                        f_new *= ts / max(float(np.sum(ls * f_new)), 1e-12)
                        f_i = f_new
                    sc_v = float(np.sum(w_j))
                    if sc_v > best_sc + 1e-9:
                        best_sc = sc_v
                        best_f = f_i
                        best_u = w_j * nb_scale
            f_out[idx_s] = best_f
            wj_out[s_i, ok_idx] = best_u / max(float(np.max(best_u)), 1e-12)
            we_out[s_i, ok_idx] = (best_u * pga) / max(float(np.sum(best_u * pga)), 1e-12)
            any_updated = True
        del sX_cache
        return f_out, wj_out, we_out, ("eb_ivw" if any_updated else "raw")

    # Streaming path (N * G > 64M): row-chunked 256-bin median for Seed B + n_iter_st streaming passes
    med_all = np.ones(N, dtype=np.float64)
    if med_hist is not None:
        for i0 in range(0, N, 8192):
            i1 = min(N, i0 + 8192)
            cs = np.cumsum(med_hist[i0:i1], axis=1)
            half = np.maximum((cs[:, -1:] + 1) // 2, 1)
            b_med = np.argmax(cs >= half, axis=1)
            med_all[i0:i1] = np.where(cs[:, -1] > 0, np.exp(h_lo + b_med / h_sc), 1.0)
        del med_hist
    for s_i, idx_s in enumerate(dec.sample_indices):
        ts = tot_list[s_i]
        if ts > 1e-12 and len(idx_s) > 0:
            mr = np.clip(med_all[idx_s], 0.05, 20.0)
            med_all[idx_s] = mr * (ts / max(float(np.sum(lib_raw[idx_s] * mr)), 1e-12))

    nb_list = [1.0 / (1.0 + al_list[s_i] * (lmean_list[s_i] * pg_list[s_i])) for s_i in range(S)]
    f_cand = [np.ones(N, dtype=np.float64), med_all]
    w_cand = [np.ones((S, G), dtype=np.float64), np.ones((S, G), dtype=np.float64)]
    zden_by_s = [
        max(c_se * float(np.sqrt(2.0 / max(float(len(ix)) / max(float(np.mean(n_eff_i[ix])), 1.0), 2.0))), 1e-6)
        if len(ix) > 0 else 1.0
        for ix in dec.sample_indices
    ]
    n_it_st = min(n_iter, 6)
    for _ in range(n_it_st):
        up_sum_c = [[max(float(np.sum(w_cand[ci][s_i] * nb_list[s_i] * pg_list[s_i])), 1e-12) for s_i in range(S)] for ci in range(2)]
        num_c = [np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)]
        for g0 in range(0, G, batch_genes):
            g1 = min(G, g0 + batch_genes)
            fg = fin_g[g0:g1]
            if not np.any(fg):
                continue
            Xb = (X_csc if (g0 == 0 and g1 == G) else X_csc[:, g0:g1]).toarray().astype(np.float64) if is_sp else np.asarray(X[:, g0:g1], dtype=np.float64)
            fi_loc = np.flatnonzero(fg)
            sXa = np.maximum(dec.solve_resolvent(Xb[:, fi_loc], lam_med), 0.0)
            g_glob = g0 + fi_loc
            for s_i, idx_s in enumerate(dec.sample_indices):
                if tot_list[s_i] <= 1e-12 or len(idx_s) < 4:
                    continue
                pg_b = pg_list[s_i][g_glob]
                ok_b = pg_b > 0.0
                if not np.any(ok_b):
                    continue
                ol = np.flatnonzero(ok_b)
                gg = g_glob[ol]
                pga = pg_b[ol]
                ala = al_list[s_i][gg]
                nba = nb_list[s_i][gg]
                sX_s = sXa[np.ix_(idx_s, ol)]
                mu_base = sL[idx_s, None] * pga[None, :]
                ne_s = np.maximum(n_eff_i[idx_s, None], 1.0)
                zd_s = zden_by_s[s_i]
                for ci in range(2):
                    fi_s = f_cand[ci][idx_s]
                    we_b = (w_cand[ci][s_i, gg] * nba * pga) / up_sum_c[ci][s_i]
                    mu_s = fi_s[:, None] * mu_base
                    vn = np.maximum(mu_s * (np.maximum(1.0 - we_b[None, :], 0.0) + ala[None, :] * mu_s) / ne_s, 1e-12)
                    zv = np.maximum(0.0, np.mean(((sX_s - mu_s) ** 2) / vn, axis=0) - 1.0) / zd_s
                    wj_new = 1.0 / (1.0 + zv * zv)
                    w_cand[ci][s_i, gg] = wj_new
                    num_c[ci][idx_s] += sX_s @ (wj_new * nba)
        for ci in range(2):
            for s_i, idx_s in enumerate(dec.sample_indices):
                ts = tot_list[s_i]
                if ts <= 1e-12 or len(idx_s) < 4:
                    continue
                pga = pg_list[s_i]
                ala = al_list[s_i]
                uj = np.where(fin_g & (pga > 0.0), w_cand[ci][s_i] * nb_list[s_i], 0.0)
                sls = sL[idx_s]
                ne_s = np.maximum(n_eff_i[idx_s], 1.0)
                den = sls * max(float(np.sum(uj * pga)), 1e-12)
                fn = num_c[ci][idx_s] / np.maximum(den, 1e-12)
                s_u2p = float(np.sum(uj * uj * pga))
                s_u2ap2 = float(np.sum(uj * uj * ala * pga * pga))
                v_f = (sls * s_u2p + (sls * sls) * s_u2ap2) / np.maximum(ne_s * den * den, 1e-12)
                tau2 = max(0.0, float(np.var(fn - 1.0)) - float(np.mean(v_f)))
                fn = 1.0 + (tau2 / np.maximum(tau2 + v_f, 1e-12)) * (fn - 1.0)
                fn = np.where(np.isfinite(fn) & (fn > 1e-6), fn, 1.0)
                f_cand[ci][idx_s] = fn * (ts / max(float(np.sum(lib_raw[idx_s] * fn)), 1e-12))

    for s_i, idx_s in enumerate(dec.sample_indices):
        ok = fin_g & (pg_list[s_i] > 0.0)
        if int(np.sum(ok)) < 2 or tot_list[s_i] <= 1e-12 or len(idx_s) < 4:
            continue
        sc0 = float(np.sum(w_cand[0][s_i, ok]))
        sc1 = float(np.sum(w_cand[1][s_i, ok]))
        ci = 1 if sc1 > sc0 + 1e-9 else 0
        f_out[idx_s] = f_cand[ci][idx_s]
        uj = w_cand[ci][s_i, ok] * nb_list[s_i][ok]
        wj_out[s_i, ok] = uj / max(float(np.max(uj)), 1e-12)
        wp = uj * pg_list[s_i][ok]
        we_out[s_i, ok] = wp / max(float(np.sum(wp)), 1e-12)
        any_updated = True
    return f_out, wj_out, we_out, ("eb_ivw_stream" if any_updated else "raw")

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
    """Discover calibrated SVGs in native 2D, 3D, or multi-sample tissues across broad, focal, and periodic patterns."""
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")
    if gene_names is None:
        gene_names = np.array([f"gene_{g}" for g in range(G)])
    else:
        gene_names = np.asarray(gene_names)

    # N-adaptive batching caps working memory even at flagship N = 5M cells
    if batch_genes is None:
        batch_genes = max(16, min(256, int(1.6e8 // max(N, 1))))
    batch_genes = max(1, int(batch_genes))

    ndim = dec.ndim
    lams = dec.lams[: min(4, len(dec.lams))]
    row_s1 = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
    if sp.issparse(X):
        row_s2 = np.zeros(N, dtype=np.float64)
        _Xcsr_s2 = X if sp.isspmatrix_csr(X) else X.tocsr()
        _indptr = _Xcsr_s2.indptr
        _data = _Xcsr_s2.data
        _step = 4_000_000
        if len(_data) > 0:
            _r_chunk = max(1, min(N, _step // max(int(len(_data) // max(N, 1)), 1)))
            for _r0 in range(0, N, _r_chunk):
                _r1 = min(N, _r0 + _r_chunk)
                _p0, _p1 = int(_indptr[_r0]), int(_indptr[_r1])
                if _p1 > _p0:
                    _d = _data[_p0:_p1].astype(np.float64, copy=False)
                    _starts = _indptr[_r0:_r1] - _p0
                    _lens = np.diff(_indptr[_r0 : _r1 + 1])
                    _nz = _lens > 0
                    if np.any(_nz):
                        row_s2[_r0:_r1][_nz] = np.add.reduceat(_d * _d, _starts[_nz])
    else:
        row_s2 = np.sum(np.asarray(X, dtype=np.float64) ** 2, axis=1)
    row_tie = np.round(row_s1, 8) + 1e-3 * np.round(np.sqrt(np.maximum(row_s2, 0.0)), 8)
    cell_order = canonical_cell_order(dec.coords, dec.sample_codes, tie_key=row_tie)
    rng = np.random.default_rng(seed + 303)

    achieved_rel_se: float | None = None
    n_half = max(12, int(n_probes) // 2)

    Z_p1_ord = rng.normal(0.0, 1.0, size=(N, n_half))
    Z_p2_ord = rng.normal(0.0, 1.0, size=(N, n_half))
    Z_p1 = np.empty_like(Z_p1_ord)
    Z_p2 = np.empty_like(Z_p2_ord)
    Z_p1[cell_order] = Z_p1_ord
    Z_p2[cell_order] = Z_p2_ord
    if dec.n_samples > 1:
        Z_p1 = _center_by_sample(Z_p1, dec)
        Z_p2 = _center_by_sample(Z_p2, dec)

    # Local 1-hop max cell volume/area for M-matrix LSO-Bennett off-diagonal bound
    M_diag = np.maximum(dec.M_diag, 1e-12)
    has_nbr = (np.asarray(dec.G0.sum(axis=1)).ravel() > 1e-12)[:, None]
    M_nbr = M_diag.copy()
    if dec.E > 0:
        u_e, v_e = dec.edges[:, 0], dec.edges[:, 1]
        np.maximum.at(M_nbr, u_e, M_diag[v_e])
        np.maximum.at(M_nbr, v_e, M_diag[u_e])

    # Stream probe resolvents scale-by-scale (2 live tensors instead of len(lams))
    n_cc, cc_labels, cc_inv = _build_component_projector(dec)
    M_vec = M_diag[:, None]
    band_meta = []
    u_grid = np.linspace(2.0, 7.5, 220)
    gp1_curr = dec.solve_resolvent(Z_p1, float(lams[0]))
    gp2_curr = dec.solve_resolvent(Z_p2, float(lams[0]))
    for m_i in range(len(lams)):
        lam = float(lams[m_i])
        # Leave-self-out diagonal weight w_ii_r1 of R_lam for exact band-matched heteroscedastic variance smoothing
        raw_w_r1 = 0.5 * (np.mean(Z_p1 * gp1_curr, axis=1) + np.mean(Z_p2 * gp2_curr, axis=1)) / M_diag
        sm_w_r1 = np.maximum(dec.solve_resolvent(raw_w_r1, max(1.5 * lam, 2.0 * dec.h0)), 0.0)
        w_ii_r1 = np.clip(sm_w_r1 * M_diag, 0.0, 0.85)
        om_w_r1 = 1.0 - w_ii_r1
        # Pole-free Matern-1 resolvent R_lam^2 probes for LSO binary-indicator Bennett focal bound
        gp1_2 = dec.solve_resolvent(gp1_curr, lam)
        gp2_2 = dec.solve_resolvent(gp2_curr, lam)
        raw_s2 = np.mean(gp1_2 ** 2, axis=1)
        sm_s2 = np.maximum(dec.solve_resolvent(raw_s2, max(2.0 * lam, 2.5 * dec.h0)), 0.30 * float(np.median(raw_s2)))
        raw_gii = 0.5 * (np.mean(Z_p1 * gp1_2, axis=1) + np.mean(Z_p2 * gp2_2, axis=1)) / M_diag
        med_gii = max(float(np.median(raw_gii)), 1e-18)
        sm_gii = np.maximum(dec.solve_resolvent(raw_gii, max(1.5 * lam, 2.0 * dec.h0)), 0.30 * med_gii)
        wii = np.clip(sm_gii * M_diag, 0.0, 0.90)
        one_m_w = 1.0 - wii
        sig_lso2 = np.maximum(sm_s2 - wii ** 2, 0.25 * sm_s2) / (one_m_w ** 2)
        sig_lso = np.sqrt(np.maximum(sig_lso2, 1e-12))
        b_i = np.minimum(sig_lso, np.maximum(wii, sm_gii * M_nbr) / one_m_w)
        b_i = np.maximum(b_i, 1e-12)
        Zv2 = gp2_2 / np.sqrt(np.maximum(sm_s2, 1e-10))[:, None]
        dir_e2 = float(np.sum(Zv2 * (dec.K @ Zv2)) / float(n_half))
        if ndim == 3:
            L_top2 = max(((max(dir_e2, 1e-12) / 3.0) ** 1.5) / np.sqrt(max(dec.area, 1e-12)), 1.0)
        else:
            L_top2 = 0.5 * dir_e2
        gkf_c2 = np.array([gkf_exact_metric_pvalue(u, L_top2, dec.area, dec.perim, ndim=ndim, two_sided=False) for u in u_grid])
        u_gkf2_90 = float(u_grid[np.argmin(np.abs(gkf_c2 - 0.10))])
        scale_cal2 = max(1.0, float(np.percentile(np.max(Zv2, axis=0), 90)) / max(u_gkf2_90, 1e-8))
        del gp1_2, gp2_2, Zv2

        if m_i + 1 < len(lams):
            lam_next = float(lams[m_i + 1])
            gp1_next = dec.solve_resolvent(Z_p1, lam_next)
            gp2_next = dec.solve_resolvent(Z_p2, lam_next)
            Bp1 = gp1_curr - gp1_next
            Bp2 = gp2_curr - gp2_next
            Bt_Bp1 = M_vec * (dec.solve_resolvent(Bp1 / M_vec, lam) - dec.solve_resolvent(Bp1 / M_vec, lam_next))
            Bt_z1 = M_vec * (dec.solve_resolvent(Z_p1 / M_vec, lam) - dec.solve_resolvent(Z_p1 / M_vec, lam_next))
            Bt_z2 = M_vec * (dec.solve_resolvent(Z_p2 / M_vec, lam) - dec.solve_resolvent(Z_p2 / M_vec, lam_next))
            B_A_z1 = dec.solve_resolvent(Bt_Bp1, lam) - dec.solve_resolvent(Bt_Bp1, lam_next)
            gp1_curr, gp2_curr = gp1_next, gp2_next
        else:
            Bp1 = _center_by_component(gp1_curr, n_cc, cc_labels, cc_inv)
            Bp2 = _center_by_component(gp2_curr, n_cc, cc_labels, cc_inv)
            Bt_Bp1 = _center_by_component(M_vec * dec.solve_resolvent(Bp1 / M_vec, lam), n_cc, cc_labels, cc_inv)
            Z_c1 = _center_by_component(Z_p1, n_cc, cc_labels, cc_inv)
            Z_c2 = _center_by_component(Z_p2, n_cc, cc_labels, cc_inv)
            Bt_z1 = _center_by_component(M_vec * dec.solve_resolvent(Z_c1 / M_vec, lam), n_cc, cc_labels, cc_inv)
            Bt_z2 = _center_by_component(M_vec * dec.solve_resolvent(Z_c2 / M_vec, lam), n_cc, cc_labels, cc_inv)
            B_A_z1 = _center_by_component(dec.solve_resolvent(Bt_Bp1, lam), n_cc, cc_labels, cc_inv)

        tr1 = float(np.sum(Bp1 ** 2) + np.sum(Bp2 ** 2)) / (2.0 * n_half)
        if m_i + 1 == len(lams):
            q_all_b = np.concatenate([np.sum(Bp1 ** 2, axis=0), np.sum(Bp2 ** 2, axis=0)])
            achieved_rel_se = float(np.std(q_all_b, ddof=1) / max(float(np.mean(q_all_b)) * np.sqrt(float(len(q_all_b))), 1e-12))
        tr2 = float(np.sum(Bt_Bp1 ** 2)) / float(n_half)
        tr3 = float(np.sum(B_A_z1 ** 2)) / float(n_half)
        A_ii = 0.5 * (np.mean(Bt_z1 ** 2, axis=1) + np.mean(Bt_z2 ** 2, axis=1))
        A2_ii = np.mean(Bt_Bp1 ** 2, axis=1)
        A3_ii = np.mean(B_A_z1 ** 2, axis=1)
        lam_diag_sm = max(1.5 * lam, 2.0 * dec.h0)
        A_ii_sm = np.maximum(A_ii, 0.0)
        A2_ii_sm = np.maximum(A2_ii, 0.0)
        A3_ii_sm = np.maximum(dec.solve_resolvent(A3_ii, lam_diag_sm), 0.0)
        if dec.n_samples <= 1:
            if float(np.sum(A_ii_sm)) > 1e-12:
                A_ii_sm = A_ii_sm * (tr1 / float(np.sum(A_ii_sm)))
            if float(np.sum(A2_ii_sm)) > 1e-12:
                A2_ii_sm = A2_ii_sm * (tr2 / float(np.sum(A2_ii_sm)))
            if float(np.sum(A3_ii_sm)) > 1e-12:
                A3_ii_sm = A3_ii_sm * (tr3 / float(np.sum(A3_ii_sm)))
        else:
            for ix_s in dec.sample_indices:
                t1s = float(np.sum(Bp1[ix_s] ** 2) + np.sum(Bp2[ix_s] ** 2)) / (2.0 * n_half)
                t2s = float(np.sum(Bt_Bp1[ix_s] ** 2)) / float(n_half)
                t3s = float(np.sum(B_A_z1[ix_s] ** 2)) / float(n_half)
                if float(np.sum(A_ii_sm[ix_s])) > 1e-12:
                    A_ii_sm[ix_s] *= t1s / float(np.sum(A_ii_sm[ix_s]))
                if float(np.sum(A2_ii_sm[ix_s])) > 1e-12:
                    A2_ii_sm[ix_s] *= t2s / float(np.sum(A2_ii_sm[ix_s]))
                if float(np.sum(A3_ii_sm[ix_s])) > 1e-12:
                    A3_ii_sm[ix_s] *= t3s / float(np.sum(A3_ii_sm[ix_s]))
        A2_off_ii_sm = np.maximum(A2_ii_sm - A_ii_sm ** 2, 0.0)
        sum_Aii2 = float(np.sum(A_ii ** 2))
        sum_Aii3 = float(np.sum(A_ii ** 3))
        sum_Aii_A2ii = float(np.sum(A_ii * A2_ii))
        if dec.n_samples > 1:
            tr1_by_s = np.array(
                [float(np.sum(Bp1[ix] ** 2) + np.sum(Bp2[ix] ** 2)) / (2.0 * n_half) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            tr2_by_s = np.array(
                [float(np.sum(Bt_Bp1[ix] ** 2)) / float(n_half) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            tr3_by_s = np.array(
                [float(np.sum(B_A_z1[ix] ** 2)) / float(n_half) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            sum_Aii2_by_s = np.array(
                [float(np.sum(A_ii[ix] ** 2)) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            sum_Aii3_by_s = np.array(
                [float(np.sum(A_ii[ix] ** 3)) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            sum_Aii_A2ii_by_s = np.array(
                [float(np.sum(A_ii[ix] * A2_ii[ix])) for ix in dec.sample_indices],
                dtype=np.float64,
            )
        else:
            tr1_by_s = tr2_by_s = tr3_by_s = sum_Aii2_by_s = sum_Aii3_by_s = sum_Aii_A2ii_by_s = None

        raw_v = np.mean(Bp1 ** 2, axis=1)
        lam_v = min(max(2.0 * lam, 2.5 * dec.h0), max(0.10 * dec.L_omega, 2.5 * dec.h0))
        med_rv = float(np.median(raw_v[raw_v > 0])) if np.any(raw_v > 0) else 1e-10
        sm_v = np.maximum(dec.solve_resolvent(raw_v, lam_v), np.maximum(0.50 * raw_v, max(0.30 * med_rv, 1e-10)))
        sig_i = np.sqrt(np.maximum(sm_v, 1e-10))

        Z_val = Bp2 / sig_i[:, None]
        dir_e = float(np.sum(Z_val * (dec.K @ Z_val)) / float(n_half))
        if ndim == 3:
            L_top = max(((max(dir_e, 1e-12) / 3.0) ** 1.5) / np.sqrt(max(dec.area, 1e-12)), 1.0)
        else:
            L_top = 0.5 * dir_e
        gkf_curve = np.array([gkf_exact_metric_pvalue(u, L_top, dec.area, dec.perim, ndim=ndim) for u in u_grid])
        u_gkf_90 = float(u_grid[np.argmin(np.abs(gkf_curve - 0.10))])
        val_max = np.max(np.abs(Z_val), axis=0)
        scale_cal = float(np.percentile(val_max, 90)) / max(u_gkf_90, 1e-8)

        band_meta.append({
            "tr1": tr1,
            "tr2": tr2,
            "tr3": tr3,
            "sum_Aii2": sum_Aii2,
            "sum_Aii3": sum_Aii3,
            "sum_Aii_A2ii": sum_Aii_A2ii,
            "tr1_by_s": tr1_by_s,
            "tr2_by_s": tr2_by_s,
            "tr3_by_s": tr3_by_s,
            "sum_Aii2_by_s": sum_Aii2_by_s,
            "sum_Aii3_by_s": sum_Aii3_by_s,
            "sum_Aii_A2ii_by_s": sum_Aii_A2ii_by_s,
            "sig_eff": sig_i * scale_cal,
            "L_top": L_top,
            "wii": wii,
            "one_m_w": one_m_w,
            "sig_lso2": sig_lso2,
            "b_i": b_i,
            "L_top2": L_top2,
            "scale_cal2": scale_cal2,
            "w_ii_r1": w_ii_r1,
            "om_w_r1": om_w_r1,
            "A_ii_sm": A_ii_sm,
            "A2_off_ii_sm": A2_off_ii_sm,
            "A3_ii_sm": A3_ii_sm,
        })

    n_comp = 2 * len(lams) + 1
    is_sp = sp.issparse(X)
    X_csc = X.tocsc() if is_sp else None
    use_count_model = bool(_allow_count_model and state_basis is None and is_raw_integer_counts(X))
    use_binary_model = bool(_allow_count_model and state_basis is None and (not use_count_model) and is_binary_count_matrix(X))
    lib_raw = np.maximum(row_s1, 0.0) if use_count_model else None

    # Native 2D/3D streaming all-tile Welch-tiled & Hermitian-deduplicated Whittle null spectrum
    # with Gamma-Satterthwaite probe-variance calibration when Welch averaging is active.
    grids = [
        NyquistGrid(dec.coords[idx_s], float(dec.h0_per_sample[s_i]), float(dec.L_omega_per_sample[s_i]))
        for s_i, idx_s in enumerate(dec.sample_indices)
    ]
    n_tot_p = 2 * n_half
    whittle_specs = []
    for s_i, (gr, idx_s) in enumerate(zip(grids, dec.sample_indices)):
        kn = np.sqrt(gr.k2)
        k_nyq_s = 0.5 / gr.dx
        k_hi_s = min(0.45 / gr.h0, 0.90 * k_nyq_s)
        # k_hi_s <= 0.90 * k_nyq_s strictly excludes DC (kn=0) and Nyquist real modes (kn>=k_nyq_s)
        kv_c = (kn > 1.0 / (gr.L_omega + 1e-8)) & (kn <= k_hi_s) & gr.unique_mask & (~gr.real_mask)
        nm_c = int(np.sum(kv_c))
        Z_both_s = np.hstack([Z_p1[idx_s], Z_p2[idx_s]])
        if use_count_model and lib_raw is not None:
            w_lib_s = np.sqrt(np.maximum(lib_raw[idx_s], 0.0))
            w_rms = float(np.sqrt(np.mean(w_lib_s * w_lib_s)))
            if w_rms > 1e-12:
                Z_both_s = Z_both_s * (w_lib_s / w_rms)[:, None]
        P_batch = gr.power_spectrum_batch(Z_both_s, device=dec.device)
        P_null = np.mean(P_batch, axis=0)
        P_null_sq = np.sum(P_batch * P_batch, axis=0) if gr.use_welch else None
        k_bins = np.linspace(0.0, min(0.5 / gr.h0, k_nyq_s), 40)
        P_rad = np.maximum(uniform_filter(P_null, size=3, mode="nearest"), 1e-12)

        alpha_c = None
        if gr.use_welch and P_null_sq is not None:
            P_null_sq /= float(n_tot_p)
            bessel = float(n_tot_p) / max(float(n_tot_p - 1), 1.0)
            var_P = np.maximum((P_null_sq - P_null ** 2) * bessel, 1e-24)
            max_a = max(1.0, 2.0 * len(gr._welch_tiles))
            if nm_c > 0:
                a_glob_c = float(np.clip((np.mean(P_null[kv_c]) ** 2) / max(np.mean(var_P[kv_c]), 1e-24), 1.0, max_a))
                a_grid_c = np.full_like(gr.k2, a_glob_c)
                for bi in range(len(k_bins) - 1):
                    mb = kv_c & (kn >= k_bins[bi]) & (kn < k_bins[bi + 1])
                    if int(np.sum(mb)) >= 16:
                        a_grid_c[mb] = float(np.clip((np.mean(P_null[mb]) ** 2) / max(np.mean(var_P[mb]), 1e-24), 1.0, max_a))
                alpha_c = a_grid_c[kv_c]
        W_tile = None
        T_hom = 1.0
        if gr.use_welch:
            t_mats, _ = gr._get_spread_csr()
            rows_w = [np.asarray(St.multiply(St).sum(axis=0)).ravel() for St in t_mats if St.nnz > 0]
            if len(rows_w) >= 2:
                W_tile = np.vstack(rows_w)
                if use_count_model and lib_raw is not None:
                    w_hom = W_tile @ np.maximum(lib_raw[idx_s], 0.0)
                else:
                    w_hom = np.sum(W_tile, axis=1)
                T_hom = float((np.sum(w_hom) ** 2) / max(float(np.sum(w_hom * w_hom)), 1e-18))
        whittle_specs.append((gr, idx_s, kv_c, nm_c, P_rad, alpha_c, W_tile, T_hom))

    bin_curves = None
    if use_binary_model:
        # 0/1 input: the undivided residual around each gene's depth response, learned between places (see depth.py)
        hops = (dec.G0 @ dec.G0 + dec.G0).tocsr()
        hops.setdiag(0.0)
        hops.eliminate_zeros()
        X_rows = X.tocsr() if is_sp else sp.csr_matrix(np.asarray(X, dtype=np.float64))
        bin_curves = []
        for idx_s in dec.sample_indices:
            Xs_b = X_rows[idx_s]
            ls_b, _ = fit_binary_cloglog_newton(Xs_b)
            curves = DepthCurves(ls_b, np.asarray(Xs_b.mean(axis=0)).ravel())
            bin_curves.append(curves.fit(Xs_b, hops[idx_s][:, idx_s]) if len(idx_s) >= 2 else curves)
    use_lso_ben = (state_basis is None)
    use_sparse_rin = bool(is_sp and state_basis is None and dec.n_samples <= 1 and (not use_count_model) and (not use_binary_model))

    def _score_genes(lib_exp: np.ndarray | None):
        undivided = use_binary_model or (use_count_model and lib_exp is not None)
        n_foc_u = min(2, len(lams))
        n_comp_use = (len(lams) + n_foc_u + 1) if undivided else n_comp
        P_all_cur = np.ones((n_comp_use, G), dtype=np.float64)
        p_glob_cur = np.ones(G, dtype=np.float64)
        p_gkf_cur = np.ones(G, dtype=np.float64)
        p_whit_cur = np.ones(G, dtype=np.float64)
        mc_fac = 1.0 + 1.0 / float(2 * n_half)

        for g0 in range(0, G, batch_genes):
            g1 = min(G, g0 + batch_genes)
            Xb = (X_csc if (g0 == 0 and g1 == G) else X_csc[:, g0:g1]).toarray().astype(np.float64) if is_sp else np.asarray(X[:, g0:g1], dtype=np.float64)
            gb = g1 - g0
            if undivided:
                # Exact Undivided Linear Residual U_ig = (X_ig - lib_exp_i * p_g) / rms_g:
                # E[U_ig | x_i] == 0 identically at every spatial capture efficiency c(x_i) AND under arbitrary mixtures
                # of cell types with heterogeneous RNA sizes s_i. Calibrated via exact zero-diagonal band-matched
                # leave-self-out heteroscedastic 3-moment Liu-Tang-Zhang chi^2 + Welch Gamma-Satterthwaite Whittle.
                U = np.zeros((N, gb), dtype=np.float64)
                U_whit = np.zeros((N, gb), dtype=np.float64)
                V_foc = np.zeros((N, gb), dtype=np.float64)
                M_foc = np.ones((N, gb), dtype=np.float64)
                valid_col = np.zeros(gb, dtype=bool)
                ok_by_s = np.zeros((dec.n_samples, gb), dtype=np.float64) if dec.n_samples > 1 else None
                fin_col = np.all(np.isfinite(Xb), axis=0)

                for s_i, idx_s in enumerate(dec.sample_indices):
                    ns = len(idx_s)
                    if ns < 2:
                        continue
                    Xs = Xb[idx_s]
                    x_sum = np.sum(Xs, axis=0)
                    x_sd = np.std(Xs, axis=0)
                    act = fin_col & (x_sum > 0.0) & _non_singleton_mask(Xs) & (x_sd > 1e-8)
                    act_idx = np.flatnonzero(act)
                    if len(act_idx) == 0:
                        continue
                    Xa = Xs[:, act_idx]
                    if use_binary_model:
                        p_hat_s = bin_curves[s_i].predicted(np.arange(ns), g0 + act_idx)
                        Us = Xa - p_hat_s
                        Us -= np.mean(Us, axis=0, keepdims=True)
                        vb_0 = np.maximum(p_hat_s * (1.0 - p_hat_s), 1e-8)
                        od_b = np.maximum(1.0, np.mean(Us * Us, axis=0) / np.maximum(np.mean(vb_0, axis=0), 1e-8))
                        vf_s = vb_0 * od_b[None, :]
                        mf_s = np.ones_like(Us)
                    else:
                        lib_s = lib_exp[idx_s]
                        tot_Ls = max(float(np.sum(lib_s)), 1e-12)
                        p_s = x_sum[act_idx] / tot_Ls
                        Us = Xa - lib_s[:, None] * p_s[None, :]
                        # Exact 2-term physics null variance Var(U_ig | L_i) = a_g * L_i + b_g * L_i^2 fit on
                        # Rice (1984) 1-hop graph first-difference variance (cancels spatial signal mean; unbiased under all nulls!).
                        mu_s = np.maximum(lib_s[:, None] * p_s[None, :], 1e-12)
                        Ls_n = lib_s / max(float(np.mean(lib_s)), 1e-12)
                        Ls_n2 = Ls_n * Ls_n
                        G0_s = dec.G0[idx_s][:, idx_s]
                        g0_deg = np.asarray(G0_s.sum(axis=1)).ravel()
                        Us2 = Us * Us
                        g0_U = np.asarray(G0_s @ Us)
                        d2_s = 0.5 * (g0_deg[:, None] * Us2 + np.asarray(G0_s @ Us2) - 2.0 * Us * g0_U)
                        w_deg = np.where(g0_deg > 1e-12, 1.0 / np.maximum(g0_deg, 1e-12), 0.0)
                        v_rice = np.where(g0_deg[:, None] > 1e-12, d2_s * w_deg[:, None], Us2)
                        s11 = float(np.sum(Ls_n2))
                        s12 = float(np.sum(Ls_n * Ls_n2))
                        s22 = float(np.sum(Ls_n2 * Ls_n2))
                        r1 = Ls_n @ v_rice
                        r2 = Ls_n2 @ v_rice
                        det = s11 * s22 - s12 * s12
                        if det > 1e-12 * s11 * s22:
                            a_g = (s22 * r1 - s12 * r2) / det
                            b_g = (s11 * r2 - s12 * r1) / det
                        else:
                            a_g = r1 / max(s11, 1e-12)
                            b_g = np.zeros_like(a_g)
                        neg_a = a_g < 0.0
                        neg_b = b_g < 0.0
                        a_g = np.where(neg_a, 0.0, np.where(neg_b, np.maximum(r1 / max(s11, 1e-12), 0.0), a_g))
                        b_g = np.where(neg_b, 0.0, np.where(neg_a, np.maximum(r2 / max(s22, 1e-12), 0.0), b_g))
                        vf_s = np.maximum(a_g[None, :] * Ls_n[:, None] + b_g[None, :] * Ls_n2[:, None], mu_s)
                        # Exact 1-hop Laplacian-residual Bernstein L3/L2 jump scale:
                        # equals full L3/L2 under spatial nulls (blocking 1-cell outliers), while canceling coherent multi-cell islet amplitude!
                        nbr_mean = np.where(g0_deg[:, None] > 1e-12, g0_U * w_deg[:, None], 0.0)
                        d1_pos = np.maximum(Us - nbr_mean, 0.0)
                        m_bern = np.sum(d1_pos ** 3, axis=0) / np.maximum(np.sum(d1_pos * d1_pos, axis=0), 1e-12)
                        mf_s = np.maximum(np.maximum(1.0, vf_s / mu_s), m_bern[None, :])
                    rms_s = np.sqrt(np.maximum(np.mean(Us * Us, axis=0), 1e-18))
                    ok_r = rms_s > 1e-8
                    if not np.any(ok_r):
                        continue
                    if not np.all(ok_r):
                        act_idx = act_idx[ok_r]
                        Us = Us[:, ok_r]
                        vf_s = vf_s[:, ok_r]
                        mf_s = mf_s[:, ok_r]
                        rms_s = rms_s[ok_r]
                    Us_n = Us / rms_s[None, :]
                    U[np.ix_(idx_s, act_idx)] = Us_n
                    V_foc[np.ix_(idx_s, act_idx)] = vf_s / (rms_s * rms_s)[None, :]
                    M_foc[np.ix_(idx_s, act_idx)] = mf_s / rms_s[None, :]
                    Uc = Us_n - np.mean(Us_n, axis=0, keepdims=True)
                    sd_c = np.std(Uc, axis=0)
                    U_whit[np.ix_(idx_s, act_idx)] = np.where(sd_c[None, :] > 1e-8, Uc / np.maximum(sd_c[None, :], 1e-8), 0.0)
                    valid_col[act_idx] = True
                    if ok_by_s is not None:
                        ok_by_s[s_i, act_idx] = 1.0

                del Xb
                inv_j = np.flatnonzero(~valid_col)
                if len(inv_j) > 0:
                    p_gkf_cur[g0 + inv_j] = 0.95
                if not np.any(valid_col):
                    continue
                U2 = U * U
                rhs_u = np.hstack([U, U2, V_foc])
                use_gpu_u = (dec.device == "cuda" and _HAS_TORCH and _torch.cuda.is_available() and (rhs_u.size <= 120_000_000))
                if use_gpu_u:
                    rhs_t = _torch.from_numpy(np.ascontiguousarray(rhs_u, dtype=np.float32)).cuda()
                    U_t = rhs_t[:, :gb]
                    M_foc_t = _torch.from_numpy(np.ascontiguousarray(M_foc, dtype=np.float32)).cuda()
                    has_nbr_t = _torch.from_numpy(has_nbr).cuda()
                    sol_curr_t = dec.solve_resolvent_cuda(rhs_t, float(lams[0]))
                    cc_labels_t = _torch.from_numpy(cc_labels.astype(np.int64)).cuda() if n_cc > 1 else None
                    cc_inv_t = _torch.from_numpy(cc_inv.astype(np.float32)).cuda() if n_cc > 1 else None

                    def _center_cc_u_gpu(F_t):
                        if n_cc <= 1:
                            return F_t - _torch.mean(F_t, dim=0, keepdim=True)
                        sums = _torch.zeros((n_cc, F_t.shape[1]), dtype=_torch.float32, device="cuda")
                        sums.index_add_(0, cc_labels_t, F_t)
                        return F_t - (sums * cc_inv_t[:, None])[cc_labels_t]

                    for m_i in range(len(lams)):
                        meta = band_meta[m_i]
                        lam = float(lams[m_i])
                        GU_t = sol_curr_t[:, :gb]
                        GV_np = sol_curr_t[:, gb : 2 * gb].to(_torch.float64).cpu().numpy()
                        GF_t = sol_curr_t[:, 2 * gb : 3 * gb]
                        v_lso = np.maximum((GV_np - meta["w_ii_r1"][:, None] * U2) / meta["om_w_r1"][:, None], 1e-8)
                        if ok_by_s is not None:
                            for s_i, idx_s in enumerate(dec.sample_indices):
                                v_lso[idx_s] *= ok_by_s[s_i][None, :]
                        if m_i + 1 < len(lams):
                            sol_next_t = dec.solve_resolvent_cuda(rhs_t, float(lams[m_i + 1]))
                            BR_t = GU_t - sol_next_t[:, :gb]
                        else:
                            sol_next_t = None
                            BR_t = _center_cc_u_gpu(GU_t)
                        Q_raw = _torch.sum(BR_t.to(_torch.float64) ** 2, dim=0).cpu().numpy()
                        diag_obs = meta["A_ii_sm"] @ U2
                        mu_ref = meta["A_ii_sm"] @ v_lso
                        Q_ltz = np.maximum(0.0, (Q_raw - diag_obs) + mu_ref)
                        var_hc = 2.0 * (meta["A2_off_ii_sm"] @ (0.5 * (U2 * v_lso + v_lso * v_lso))) * mc_fac
                        c3_hc = 8.0 * (meta["A3_ii_sm"] @ (v_lso ** 3)) * mc_fac
                        pg = liu_tang_zhang_chi2_pvalues(Q_ltz, mu_ref, var_hc, c3_hc, valid_mask=valid_col)

                        P_all_cur[m_i, g0:g1] = pg
                        p_glob_cur[g0:g1] = np.minimum(p_glob_cur[g0:g1], pg)
                        # Calibrated LSO-Bennett focal-hotspot excursion on focal bands (m_i < n_foc_u, depth-invariant!)
                        if m_i < n_foc_u:
                            G2_t = dec.solve_resolvent_cuda(_torch.cat([GU_t, GF_t], dim=1), lam)
                            GU2_t = G2_t[:, :gb]
                            GF2_t = G2_t[:, gb : 2 * gb]
                            wii_t = _torch.from_numpy(meta["wii"].astype(np.float32)).cuda()[:, None]
                            omw_t = _torch.from_numpy(meta["one_m_w"].astype(np.float32)).cuda()[:, None]
                            sl2_t = _torch.from_numpy(meta["sig_lso2"].astype(np.float32)).cuda()[:, None]
                            bi_t = _torch.from_numpy(meta["b_i"].astype(np.float32)).cuda()[:, None] * M_foc_t
                            t_ex_t = ((GU2_t - wii_t * U_t) / omw_t).clamp_min(0.0)
                            v_i_t = GF2_t.clamp_min(0.0) * sl2_t
                            ok_t = (v_i_t > 1e-18) & has_nbr_t
                            v_s_t = _torch.where(ok_t, v_i_t, _torch.ones_like(v_i_t))
                            u_t = _torch.where(ok_t, (bi_t * t_ex_t) / v_s_t, _torch.zeros_like(v_i_t))
                            h_t = (1.0 + u_t) * _torch.log1p(u_t) - u_t
                            z2_t = _torch.where(u_t < 1e-5, (t_ex_t * t_ex_t) / v_s_t, (2.0 * v_s_t / (bi_t * bi_t)) * h_t)
                            z_t = _torch.sqrt(_torch.where(ok_t, z2_t.clamp_min(0.0), _torch.zeros_like(z2_t)))
                            zmax_ben = (_torch.max(z_t, dim=0).values.cpu().numpy().astype(np.float64)) / meta["scale_cal2"]
                            pk = np.minimum(
                                0.95,
                                gkf_exact_metric_pvalues_vec(
                                    zmax_ben, meta["L_top2"], dec.area, dec.perim, ndim=ndim, two_sided=False, valid_mask=valid_col
                                ),
                            )
                            P_all_cur[len(lams) + m_i, g0:g1] = pk
                            p_gkf_cur[g0:g1] = np.minimum(p_gkf_cur[g0:g1], pk)
                        if sol_next_t is not None:
                            sol_curr_t = sol_next_t
                    del rhs_t, sol_curr_t, M_foc_t
                else:
                    sol_curr = dec.solve_resolvent(rhs_u, float(lams[0]))
                    for m_i in range(len(lams)):
                        meta = band_meta[m_i]
                        lam = float(lams[m_i])
                        GU_c = sol_curr[:, :gb]
                        GV_c = sol_curr[:, gb : 2 * gb]
                        GF_c = sol_curr[:, 2 * gb : 3 * gb]
                        v_lso = np.maximum((GV_c - meta["w_ii_r1"][:, None] * U2) / meta["om_w_r1"][:, None], 1e-8)
                        if ok_by_s is not None:
                            for s_i, idx_s in enumerate(dec.sample_indices):
                                v_lso[idx_s] *= ok_by_s[s_i][None, :]
                        if m_i + 1 < len(lams):
                            sol_next = dec.solve_resolvent(rhs_u, float(lams[m_i + 1]))
                            BR = GU_c - sol_next[:, :gb]
                        else:
                            sol_next = None
                            BR = _center_by_component(GU_c, n_cc, cc_labels, cc_inv)
                        Q_raw = np.sum(BR * BR, axis=0)
                        diag_obs = meta["A_ii_sm"] @ U2
                        mu_ref = meta["A_ii_sm"] @ v_lso
                        Q_ltz = np.maximum(0.0, (Q_raw - diag_obs) + mu_ref)
                        var_hc = 2.0 * (meta["A2_off_ii_sm"] @ (0.5 * (U2 * v_lso + v_lso * v_lso))) * mc_fac
                        c3_hc = 8.0 * (meta["A3_ii_sm"] @ (v_lso ** 3)) * mc_fac
                        pg = liu_tang_zhang_chi2_pvalues(Q_ltz, mu_ref, var_hc, c3_hc, valid_mask=valid_col)

                        P_all_cur[m_i, g0:g1] = pg
                        p_glob_cur[g0:g1] = np.minimum(p_glob_cur[g0:g1], pg)
                        if m_i < n_foc_u:
                            G2_c = dec.solve_resolvent(np.hstack([GU_c, GF_c]), lam)
                            GU2_c = G2_c[:, :gb]
                            GF2_c = G2_c[:, gb : 2 * gb]
                            t_ex = np.maximum(0.0, (GU2_c - meta["wii"][:, None] * U) / meta["one_m_w"][:, None])
                            v_i = np.maximum(GF2_c, 0.0) * meta["sig_lso2"][:, None]
                            bi = meta["b_i"][:, None] * M_foc
                            ok_b = (v_i > 1e-18) & has_nbr
                            v_s = np.where(ok_b, v_i, 1.0)
                            u_b = np.where(ok_b, (bi * t_ex) / v_s, 0.0)
                            h_b = (1.0 + u_b) * np.log1p(u_b) - u_b
                            z2_b = np.where(u_b < 1e-5, (t_ex * t_ex) / v_s, (2.0 * v_s / (bi * bi)) * h_b)
                            z_b = np.sqrt(np.where(ok_b, np.maximum(z2_b, 0.0), 0.0))
                            zmax_ben = np.max(z_b, axis=0) / meta["scale_cal2"]
                            pk = np.minimum(
                                0.95,
                                gkf_exact_metric_pvalues_vec(
                                    zmax_ben, meta["L_top2"], dec.area, dec.perim, ndim=ndim, two_sided=False, valid_mask=valid_col
                                ),
                            )
                            P_all_cur[len(lams) + m_i, g0:g1] = pk
                            p_gkf_cur[g0:g1] = np.minimum(p_gkf_cur[g0:g1], pk)
                        if sol_next is not None:
                            sol_curr = sol_next

                # Whittle periodogram on per-sample zero-mean unit-std undivided residual U_whit
                n_sw = len(whittle_specs)
                ps_mat = np.ones((n_sw, gb), dtype=np.float64)
                ps_has = np.zeros((n_sw, gb), dtype=bool)
                for s_w, (gr, idx_s, kv_c, nm_c, P_rad, alpha_c, W_tile, T_hom) in enumerate(whittle_specs):
                    if nm_c == 0:
                        continue
                    act_w = valid_col if ok_by_s is None else (valid_col & (ok_by_s[s_w] > 0.0))
                    act_j = np.flatnonzero(act_w)
                    if len(act_j) == 0:
                        continue
                    Us_w = U_whit[idx_s][:, act_j]
                    S_batch = gr.power_spectrum_batch(Us_w, device=dec.device)
                    Sg_kv = S_batch[:, kv_c] / P_rad[kv_c][None, :]
                    Sg_kv = Sg_kv / np.maximum(np.mean(Sg_kv, axis=1, keepdims=True), 1e-12)
                    if gr.use_welch and alpha_c is not None:
                        if W_tile is not None and T_hom > 1.0:
                            Wg = W_tile @ (Us_w * Us_w)
                            Tg = (np.sum(Wg, axis=0) ** 2) / np.maximum(np.sum(Wg * Wg, axis=0), 1e-18)
                            t_rat = np.minimum(1.0, Tg / T_hom)
                            a_tile = np.maximum(1.0, alpha_c[None, :] * t_rat[:, None])
                        else:
                            a_tile = alpha_c[None, :]
                        # Exact Choi-Wette (1969) Gamma MLE shape across all frequencies (unit-mean Sg_kv):
                        # captures intra-tile heteroscedastic broadening identically with zero tail trimming!
                        s_cw = np.maximum(-np.mean(np.log(np.maximum(Sg_kv, 1e-12)), axis=1), 1e-6)
                        a_mle = (3.0 - s_cw + np.sqrt((s_cw - 3.0) ** 2 + 24.0 * s_cw)) / (12.0 * s_cw)
                        a_eff = np.maximum(1.0, np.minimum(a_tile, a_mle[:, None]))
                        p1_arr = np.min(gammaincc(a_eff, Sg_kv * a_eff), axis=1)
                    else:
                        p1_arr = np.exp(-np.minimum(np.max(Sg_kv, axis=1), 700.0))
                    p1_c = np.clip(p1_arr, 0.0, 1.0)
                    pw_arr = np.where(
                        p1_c <= 0.0,
                        1e-300,
                        np.where(
                            p1_c < 1e-7,
                            np.minimum(1.0, float(nm_c) * p1_c),
                            -np.expm1(float(nm_c) * np.log1p(-np.minimum(p1_c, 1.0 - 1e-15))),
                        ),
                    )
                    ps_mat[s_w, act_j] = np.clip(pw_arr, 1e-300, 1.0)
                    ps_has[s_w, act_j] = True
                for j in range(gb):
                    hs = ps_has[:, j]
                    if not np.any(hs):
                        continue
                    vals = ps_mat[hs, j]
                    pw = float(vals[0]) if len(vals) == 1 else float(acat_combine(vals))
                    P_all_cur[-1, g0 + j] = pw
                    p_whit_cur[g0 + j] = pw
                continue
            else:
                if state_basis is not None:
                    Rb, _ = gcv_ridge_residual(state_basis, Xb, device=dec.device)
                else:
                    Rb = _center_by_sample(Xb, dec)

                if dec.n_samples <= 1:
                    sd = np.std(Rb, axis=0)
                    valid_col = np.all(np.isfinite(Rb), axis=0) & _non_singleton_mask(Xb) & (sd > 1e-8)
                    Rb = np.where(valid_col[None, :], Rb / np.maximum(sd[None, :], 1e-8), 0.0)
                    kappa4 = np.where(valid_col, np.maximum(0.0, np.mean(Rb ** 4, axis=0) - 3.0), 0.0)
                    ok_by_s = kappa4_by_s = None
                    R_int = np.zeros_like(Rb)
                    for j in range(gb):
                        if not valid_col[j]:
                            continue
                        if use_sparse_rin and X_csc is not None:
                            R_int[:, j] = _sparse_rin_col(X_csc[:, g0 + j], N)
                        else:
                            rk = rankdata(Rb[:, j])
                            ri = norm.ppf((rk - 0.375) / (N + 0.25))
                            R_int[:, j] = (ri - float(np.mean(ri))) / max(float(np.std(ri)), 1.0)
                else:
                    fin_col = np.all(np.isfinite(Rb), axis=0)
                    R_int = np.zeros_like(Rb)
                    ok_by_s = np.zeros((dec.n_samples, gb), dtype=np.float64)
                    kappa4_by_s = np.zeros((dec.n_samples, gb), dtype=np.float64)
                    for s_i, idx_s in enumerate(dec.sample_indices):
                        Rs = Rb[idx_s] - Rb[idx_s].mean(axis=0, keepdims=True)
                        sd_s = np.std(Rs, axis=0, keepdims=True)
                        ok_s = fin_col & _non_singleton_mask(Xb[idx_s]) & (sd_s.ravel() > 1e-8)
                        ok_by_s[s_i] = ok_s.astype(np.float64)
                        Rs_n = np.where(ok_s[None, :], Rs / np.maximum(sd_s, 1e-8), 0.0)
                        Rb[idx_s] = Rs_n
                        kappa4_by_s[s_i] = np.where(ok_s, np.maximum(0.0, np.mean(Rs_n ** 4, axis=0) - 3.0), 0.0)
                        if np.any(ok_s):
                            ns = len(idx_s)
                            rk_mat = rankdata(Rs_n[:, ok_s], axis=0)
                            ri_mat = norm.ppf((rk_mat - 0.375) / (ns + 0.25))
                            ri_mat -= np.mean(ri_mat, axis=0, keepdims=True)
                            ri_mat /= np.maximum(np.std(ri_mat, axis=0, keepdims=True), 1.0)
                            R_int[np.ix_(idx_s, np.where(ok_s)[0])] = ri_mat
                    valid_col = np.any(ok_by_s > 0.0, axis=0)
                    kappa4 = None

            # Compute empirical skewness k3 for 3-moment Liu-Tang-Zhang generalized chi^2 calibration
            if ok_by_s is None:
                k3_sq = np.where(valid_col, (np.mean(Rb ** 3, axis=0)) ** 2, 0.0)
                k3_sq_by_s = None
            else:
                k3_sq = None
                k3_sq_by_s = np.zeros((dec.n_samples, gb), dtype=np.float64)
                for s_i, idx_s in enumerate(dec.sample_indices):
                    if len(idx_s) >= 2:
                        k3_sq_by_s[s_i] = np.where(ok_by_s[s_i] > 0.0, (np.mean(Rb[idx_s] ** 3, axis=0)) ** 2, 0.0)

            if use_lso_ben:
                Ib = (Xb > 0.0).astype(np.float64)
                Db = V0_lso = GV_curr = None
                if dec.n_samples <= 1:
                    phat = np.mean(Ib, axis=0, keepdims=True)
                else:
                    phat = np.empty_like(Ib)
                    for s_i, idx_s in enumerate(dec.sample_indices):
                        if ok_by_s is not None:
                            Ib[idx_s] *= ok_by_s[s_i][None, :]
                        phat[idx_s] = np.mean(Ib[idx_s], axis=0, keepdims=True)
                del Xb
                rhs_all = np.hstack([Rb, R_int, Ib])
            else:
                Ib = Db = V0_lso = phat = GI_curr = GV_curr = None
                del Xb
                rhs_all = np.hstack([Rb, R_int])

            use_gpu_score = (dec.device == "cuda" and _HAS_TORCH and _torch.cuda.is_available() and (rhs_all.size <= 120_000_000))
            if use_gpu_score:
                rhs_t = _torch.from_numpy(np.ascontiguousarray(rhs_all, dtype=np.float32)).cuda()
                stk_curr_t = dec.solve_resolvent_cuda(rhs_t, float(lams[0]))
                GR_curr_t = stk_curr_t[:, :gb]
                GRi_curr_t = stk_curr_t[:, gb : 2 * gb]
                GI_curr_t = stk_curr_t[:, 2 * gb : 3 * gb] if use_lso_ben else None
                GV_curr_t = stk_curr_t[:, 3 * gb : 4 * gb] if (use_lso_ben and Db is not None) else None
                Db_t = rhs_t[:, 2 * gb : 3 * gb] if (use_lso_ben and Db is not None) else None
                Ib_t = rhs_t[:, 2 * gb : 3 * gb] if (use_lso_ben and Db is None) else None
                phat_t = _torch.from_numpy(np.ascontiguousarray(phat, dtype=np.float32)).cuda() if (use_lso_ben and phat is not None) else None
                has_nbr_t = _torch.from_numpy(has_nbr).cuda()
                cc_labels_t = _torch.from_numpy(cc_labels.astype(np.int64)).cuda() if n_cc > 1 else None
                cc_inv_t = _torch.from_numpy(cc_inv.astype(np.float32)).cuda() if n_cc > 1 else None

                def _center_cc_gpu(F_t):
                    if n_cc <= 1:
                        return F_t - _torch.mean(F_t, dim=0, keepdim=True)
                    sums = _torch.zeros((n_cc, F_t.shape[1]), dtype=_torch.float32, device="cuda")
                    sums.index_add_(0, cc_labels_t, F_t)
                    means = sums * cc_inv_t[:, None]
                    return F_t - means[cc_labels_t]

                for m_i in range(len(lams)):
                    meta = band_meta[m_i]
                    lam = float(lams[m_i])
                    if m_i + 1 < len(lams):
                        stk_next_t = dec.solve_resolvent_cuda(rhs_t, float(lams[m_i + 1]))
                        BR_t = GR_curr_t - stk_next_t[:, :gb]
                        Bi_t = GRi_curr_t - stk_next_t[:, gb : 2 * gb]
                    else:
                        stk_next_t = None
                        BR_t = _center_cc_gpu(GR_curr_t)
                        Bi_t = _center_cc_gpu(GRi_curr_t)

                    Q = _torch.sum(BR_t.to(_torch.float64) ** 2, dim=0).cpu().numpy()
                    mc_fac = 1.0 + 1.0 / float(2 * n_half)
                    if ok_by_s is None:
                        var_g = 2.0 * meta["tr2"] * mc_fac + kappa4 * meta["sum_Aii2"]
                        c3_g = 8.0 * meta["tr3"] * mc_fac + 12.0 * np.maximum(kappa4, 0.0) * meta["sum_Aii_A2ii"] + k3_sq * meta["sum_Aii3"]
                        pg = liu_tang_zhang_chi2_pvalues(Q, meta["tr1"], var_g, c3_g, valid_mask=valid_col)
                    else:
                        tr1_g = meta["tr1_by_s"] @ ok_by_s
                        var_g = 2.0 * (meta["tr2_by_s"] * mc_fac) @ ok_by_s + (meta["sum_Aii2_by_s"] @ kappa4_by_s)
                        c3_g = (
                            8.0 * (meta["tr3_by_s"] * mc_fac) @ ok_by_s
                            + 12.0 * (meta["sum_Aii_A2ii_by_s"] @ np.maximum(kappa4_by_s, 0.0))
                            + (meta["sum_Aii3_by_s"] @ k3_sq_by_s)
                        )
                        pg = liu_tang_zhang_chi2_pvalues(Q, tr1_g, var_g, c3_g, valid_mask=valid_col)

                    if meta["L_top"] > 0.0:
                        sig_eff_t = _torch.from_numpy(meta["sig_eff"].astype(np.float32)).cuda()[:, None]
                        zmax_rin = _torch.max(_torch.abs(Bi_t) / sig_eff_t, dim=0).values.cpu().numpy().astype(np.float64)
                        pk_rin = gkf_exact_metric_pvalues_vec(
                            zmax_rin, meta["L_top"], dec.area, dec.perim, ndim=ndim, two_sided=True, valid_mask=valid_col
                        )
                    else:
                        pk_rin = np.ones(gb, dtype=np.float64)

                    if use_lso_ben and GI_curr_t is not None and (phat_t is not None or Db_t is not None):
                        wii_t = _torch.from_numpy(meta["wii"].astype(np.float32)).cuda()[:, None]
                        omw_t = _torch.from_numpy(meta["one_m_w"].astype(np.float32)).cuda()[:, None]
                        sl2_t = _torch.from_numpy(meta["sig_lso2"].astype(np.float32)).cuda()[:, None]
                        if Db_t is not None and GV_curr_t is not None:
                            G2_t = dec.solve_resolvent_cuda(_torch.cat([GI_curr_t, GV_curr_t], dim=1), lam)
                            GI2_t = G2_t[:, :gb]
                            GV2_t = G2_t[:, gb : 2 * gb]
                            t_ex_t = ((GI2_t - wii_t * Db_t) / omw_t).clamp_min(0.0)
                            v_i_t = GV2_t.clamp_min(0.0) * sl2_t
                        else:
                            GI2_t = dec.solve_resolvent_cuda(GI_curr_t, lam)
                            c_lso_t = (GI2_t - wii_t * Ib_t) / omw_t
                            t_ex_t = (c_lso_t - phat_t).clamp_min(0.0)
                            v_i_t = phat_t * (1.0 - phat_t) * sl2_t
                        bi_t = _torch.from_numpy(meta["b_i"].astype(np.float32)).cuda()[:, None]
                        ok_t = (v_i_t > 1e-18) & has_nbr_t
                        v_s_t = _torch.where(ok_t, v_i_t, _torch.ones_like(v_i_t))
                        u_t = _torch.where(ok_t, (bi_t * t_ex_t) / v_s_t, _torch.zeros_like(v_i_t))
                        h_t = (1.0 + u_t) * _torch.log1p(u_t) - u_t
                        z2_t = _torch.where(u_t < 1e-5, (t_ex_t * t_ex_t) / v_s_t, (2.0 * v_s_t / (bi_t * bi_t)) * h_t)
                        z_t = _torch.sqrt(_torch.where(ok_t, z2_t.clamp_min(0.0), _torch.zeros_like(z2_t)))
                        zmax_ben = (_torch.max(z_t, dim=0).values.cpu().numpy().astype(np.float64)) / meta["scale_cal2"]
                        pk_ben = gkf_exact_metric_pvalues_vec(
                            zmax_ben, meta["L_top2"], dec.area, dec.perim, ndim=ndim, two_sided=False, valid_mask=valid_col
                        )
                        pk = np.minimum(0.95, 2.0 * np.minimum(pk_rin, pk_ben))
                    else:
                        pk = np.minimum(0.95, pk_rin)

                    if stk_next_t is not None:
                        GR_curr_t = stk_next_t[:, :gb]
                        GRi_curr_t = stk_next_t[:, gb : 2 * gb]
                        if use_lso_ben:
                            GI_curr_t = stk_next_t[:, 2 * gb : 3 * gb]
                            GV_curr_t = stk_next_t[:, 3 * gb : 4 * gb] if Db is not None else None

                    P_all_cur[2 * m_i, g0:g1] = pg
                    P_all_cur[2 * m_i + 1, g0:g1] = pk
                    p_glob_cur[g0:g1] = np.minimum(p_glob_cur[g0:g1], pg)
                    p_gkf_cur[g0:g1] = np.minimum(p_gkf_cur[g0:g1], pk)
                del rhs_t, stk_curr_t
            else:
                stk_curr = dec.solve_resolvent(rhs_all, float(lams[0]))
                GR_curr = stk_curr[:, :gb]
                GRi_curr = stk_curr[:, gb : 2 * gb]
                if use_lso_ben:
                    GI_curr = stk_curr[:, 2 * gb : 3 * gb]
                    GV_curr = stk_curr[:, 3 * gb : 4 * gb] if Db is not None else None

                for m_i in range(len(lams)):
                    meta = band_meta[m_i]
                    lam = float(lams[m_i])
                    if m_i + 1 < len(lams):
                        lam_next = float(lams[m_i + 1])
                        stk_next = dec.solve_resolvent(rhs_all, lam_next)
                        GR_next = stk_next[:, :gb]
                        GRi_next = stk_next[:, gb : 2 * gb]
                        BR = GR_curr - GR_next
                        Bi = GRi_curr - GRi_next
                        GI_next = stk_next[:, 2 * gb : 3 * gb] if use_lso_ben else None
                        GV_next = stk_next[:, 3 * gb : 4 * gb] if (use_lso_ben and Db is not None) else None
                    else:
                        BR = _center_by_component(GR_curr, n_cc, cc_labels, cc_inv)
                        Bi = _center_by_component(GRi_curr, n_cc, cc_labels, cc_inv)
                        GR_next = GRi_next = GI_next = GV_next = None

                    Q = np.sum(BR ** 2, axis=0)
                    mc_fac = 1.0 + 1.0 / float(2 * n_half)
                    if ok_by_s is None:
                        var_g = 2.0 * meta["tr2"] * mc_fac + kappa4 * meta["sum_Aii2"]
                        c3_g = 8.0 * meta["tr3"] * mc_fac + 12.0 * np.maximum(kappa4, 0.0) * meta["sum_Aii_A2ii"] + k3_sq * meta["sum_Aii3"]
                        pg = liu_tang_zhang_chi2_pvalues(Q, meta["tr1"], var_g, c3_g, valid_mask=valid_col)
                    else:
                        tr1_g = meta["tr1_by_s"] @ ok_by_s
                        var_g = 2.0 * (meta["tr2_by_s"] * mc_fac) @ ok_by_s + (meta["sum_Aii2_by_s"] @ kappa4_by_s)
                        c3_g = (
                            8.0 * (meta["tr3_by_s"] * mc_fac) @ ok_by_s
                            + 12.0 * (meta["sum_Aii_A2ii_by_s"] @ np.maximum(kappa4_by_s, 0.0))
                            + (meta["sum_Aii3_by_s"] @ k3_sq_by_s)
                        )
                        pg = liu_tang_zhang_chi2_pvalues(Q, tr1_g, var_g, c3_g, valid_mask=valid_col)

                    if meta["L_top"] > 0.0:
                        zmax_rin = np.max(np.abs(Bi) / meta["sig_eff"][:, None], axis=0)
                        pk_rin = gkf_exact_metric_pvalues_vec(
                            zmax_rin, meta["L_top"], dec.area, dec.perim, ndim=ndim, two_sided=True, valid_mask=valid_col
                        )
                    else:
                        pk_rin = np.ones(gb, dtype=np.float64)

                    if use_lso_ben and Ib is not None and GI_curr is not None and (phat is not None or Db is not None):
                        wii = meta["wii"][:, None]
                        if Db is not None and V0_lso is not None and GV_curr is not None:
                            G2_stk = dec.solve_resolvent(np.hstack([GI_curr, GV_curr]), lam)
                            GI2 = G2_stk[:, :gb]
                            GV2 = G2_stk[:, gb : 2 * gb]
                            t_ex = np.maximum((GI2 - wii * Db) / meta["one_m_w"][:, None], 0.0)
                            v_i = np.maximum(GV2, 0.0) * meta["sig_lso2"][:, None]
                        else:
                            GI2 = dec.solve_resolvent(GI_curr, lam)
                            c_lso = (GI2 - wii * Ib) / meta["one_m_w"][:, None]
                            t_ex = np.maximum(c_lso - phat, 0.0)
                            v_i = phat * (1.0 - phat) * meta["sig_lso2"][:, None]
                        b_i = meta["b_i"][:, None]
                        ok = (v_i > 1e-18) & has_nbr
                        v_safe = np.where(ok, v_i, 1.0)
                        u_arg = np.where(ok, (b_i * t_ex) / v_safe, 0.0)
                        h_val = (1.0 + u_arg) * np.log1p(u_arg) - u_arg
                        z2_ben = np.where(u_arg < 1e-5, (t_ex * t_ex) / v_safe, (2.0 * v_safe / (b_i ** 2)) * h_val)
                        z_ben = np.sqrt(np.where(ok, np.maximum(z2_ben, 0.0), 0.0))
                        zmax_ben = np.max(z_ben, axis=0) / meta["scale_cal2"]
                        pk_ben = gkf_exact_metric_pvalues_vec(
                            zmax_ben, meta["L_top2"], dec.area, dec.perim, ndim=ndim, two_sided=False, valid_mask=valid_col
                        )
                        pk = np.minimum(0.95, 2.0 * np.minimum(pk_rin, pk_ben))
                    else:
                        pk = np.minimum(0.95, pk_rin)

                    if m_i + 1 < len(lams):
                        GR_curr, GRi_curr = GR_next, GRi_next
                        if use_lso_ben:
                            GI_curr, GV_curr = GI_next, GV_next

                    P_all_cur[2 * m_i, g0:g1] = pg
                    P_all_cur[2 * m_i + 1, g0:g1] = pk
                    p_glob_cur[g0:g1] = np.minimum(p_glob_cur[g0:g1], pg)
                    p_gkf_cur[g0:g1] = np.minimum(p_gkf_cur[g0:g1], pk)

            # Use linear zero-mean Rb for Whittle under the count/binary model (batched GPU/CPU FFT!)
            R_whit = Rb if (use_count_model or use_binary_model) else R_int
            n_sw = len(whittle_specs)
            ps_mat = np.ones((n_sw, gb), dtype=np.float64)
            ps_has = np.zeros((n_sw, gb), dtype=bool)
            for s_w, (gr, idx_s, kv_c, nm_c, P_rad, alpha_c, _wt, _th) in enumerate(whittle_specs):
                if nm_c == 0:
                    continue
                act_w = valid_col if ok_by_s is None else (valid_col & (ok_by_s[s_w] > 0.0))
                act_j = np.flatnonzero(act_w)
                if len(act_j) == 0:
                    continue
                S_batch = gr.power_spectrum_batch(R_whit[idx_s][:, act_j], device=dec.device)
                inv_Prad_kv = 1.0 / P_rad[kv_c]
                Sg_kv = S_batch[:, kv_c] * inv_Prad_kv[None, :]
                if gr.use_welch and alpha_c is not None:
                    p1_arr = np.min(gammaincc(alpha_c[None, :], Sg_kv * alpha_c[None, :]), axis=1)
                else:
                    s_max_arr = np.max(Sg_kv, axis=1)
                    p1_arr = np.exp(-np.minimum(s_max_arr, 700.0))
                p1_c = np.clip(p1_arr, 0.0, 1.0)
                pw_arr = np.where(
                    p1_c <= 0.0,
                    1e-300,
                    np.where(
                        p1_c < 1e-7,
                        np.minimum(1.0, float(nm_c) * p1_c),
                        -np.expm1(float(nm_c) * np.log1p(-np.minimum(p1_c, 1.0 - 1e-15))),
                    ),
                )
                ps_mat[s_w, act_j] = np.clip(pw_arr, 1e-300, 1.0)
                ps_has[s_w, act_j] = True

            for j in range(gb):
                hs = ps_has[:, j]
                if not np.any(hs):
                    continue
                vals = ps_mat[hs, j]
                pw = float(vals[0]) if len(vals) == 1 else float(acat_combine(vals))
                P_all_cur[-1, g0 + j] = pw
                p_whit_cur[g0 + j] = pw

        pvals_cur = acat_combine(np.minimum(P_all_cur, 0.95), axis=0)
        qvals_cur = bh_fdr(pvals_cur)
        return p_glob_cur, p_gkf_cur, p_whit_cur, pvals_cur, qvals_cur

    exposure_mode = "binary_cloglog" if use_binary_model else ("raw" if (use_count_model and lib_raw is not None) else "off")
    exposure_max_log = 0.0
    exposure_rms_log = 0.0
    lib_use = lib_raw
    if use_count_model and lib_raw is not None and G >= 2:
        lam_med = float(lams[-2]) if len(lams) >= 2 else float(lams[-1])
        f_eb, _, _, exposure_mode = _estimate_eb_ivw_exposure(
            dec, X, X_csc, lib_raw, lam_med, Z_p1, batch_genes=batch_genes,
        )
        lib_cand = lib_raw * f_eb
        for idx_s in dec.sample_indices:
            ts_raw = float(np.sum(lib_raw[idx_s]))
            ts_new = float(np.sum(lib_cand[idx_s]))
            if ts_raw > 1e-12 and ts_new > 1e-12:
                lib_cand[idx_s] *= (ts_raw / ts_new)
                ok_l = lib_raw[idx_s] > 0.0
                if np.any(ok_l):
                    lr = np.log(np.maximum(lib_cand[idx_s][ok_l] / lib_raw[idx_s][ok_l], 1e-12))
                    exposure_max_log = max(exposure_max_log, float(np.max(np.abs(lr))))
                    exposure_rms_log = max(exposure_rms_log, float(np.sqrt(np.mean(lr ** 2))))
        lib_use = lib_cand
    p_glob_min, p_gkf_min, p_whit_arr, pvals, qvals = _score_genes(lib_use)

    scores = -np.log10(np.clip(pvals, 1e-300, 1.0))

    cats = np.full(G, "non_svg", dtype=object)
    sig_mask = qvals < 0.05
    pillar_names = ("domain_gradient", "focal_hotspot", "periodic_striated")
    for g in np.where(sig_mask)[0]:
        best_pillar = int(np.argmin([p_glob_min[g], p_gkf_min[g], p_whit_arr[g]]))
        cats[g] = pillar_names[best_pillar]

    table = pd.DataFrame({
        "gene": gene_names,
        "score": scores,
        "p_val": pvals,
        "q_val": qvals,
        "p_global": p_glob_min,
        "p_focal_gkf": p_gkf_min,
        "p_periodic_whittle": p_whit_arr,
        "category": cats,
    })
    return SVGResult(
        table=table,
        pvals=pvals,
        qvals=qvals,
        scores=scores,
        categories=cats,
        exposure_mode=exposure_mode,
        exposure_max_log=exposure_max_log,
        exposure_rms_log=exposure_rms_log,
        n_half=int(n_half),
        achieved_rel_se=achieved_rel_se,
    )
