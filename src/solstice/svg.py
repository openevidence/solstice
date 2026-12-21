"""
Strictly Y-Independent Tripartite Calibrated Spatially Variable Gene (SVG) Discovery (Native 2D, 3D & Multi-Sample).

v0.7.0 Universal Production Architecture:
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
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import gammaln
from scipy.sparse.csgraph import connected_components
from scipy.stats import gamma, norm, rankdata
from .canonical import (
    acat_combine,
    bh_fdr,
    canonical_cell_order,
    eb_library_size,
    gcv_ridge_residual,
    gkf_exact_metric_pvalue,
    is_raw_integer_counts,
    satterthwaite_chi2_pvalue,
)
from .geometry import SpatialComplex, NyquistGrid


_SENTINEL = 0.95
_SVG_FDR = 0.05
_FOCAL_RHS_BYTES = 16 * 1024 ** 2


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


def _col_nnz_dense(arr: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray:
    """Count non-zero entries per column in row chunks (<= 64 KB bool temp plus one row-chunk copy when indexed)."""
    n_cols = arr.shape[1]
    out = np.zeros(n_cols, dtype=np.int64)
    rc = max(1, min(256, 65536 // max(n_cols, 1)))
    if row_idx is None:
        n_rows = arr.shape[0]
        for i0 in range(0, n_rows, rc):
            out += np.count_nonzero(arr[i0 : i0 + rc], axis=0)
    else:
        n_rows = len(row_idx)
        for i0 in range(0, n_rows, rc):
            out += np.count_nonzero(arr[row_idx[i0 : i0 + rc]], axis=0)
    return out


def _sidak_from_min_p(p1: float, n_modes: int) -> float:
    lam = float(n_modes) * float(np.clip(p1, 1e-300, 1.0))
    pc = float(-np.expm1(-lam)) if lam < 1e-2 else float(1.0 - np.exp(-min(lam, 700.0)))
    return float(np.clip(pc, 1e-300, 1.0 - 1e-4))


def _impulse_width(dec: SpatialComplex) -> int:
    return max(1, _FOCAL_RHS_BYTES // (dec.N * np.dtype(np.float64).itemsize))


def _impulse_blocks(dec: SpatialComplex, centers: np.ndarray):
    """Target the dense RHS budget, with at least one column per solve."""
    width = _impulse_width(dec)
    for start in range(0, centers.size, width):
        block = centers[start:start + width]
        impulses = np.zeros((dec.N, block.size), dtype=np.float64)
        impulses[block, np.arange(block.size)] = 1.0
        yield start, block, impulses


def _bennett_h_over_u2(u: float) -> float:
    # The alternating series starts at 1/2 - u/6 + u²/12. At sqrt(eps)
    # the omitted term is below floating-point precision.
    if u < np.sqrt(np.finfo(float).eps):
        return 0.5 - u / 6.0
    return ((1.0 + u) * np.log1p(u) - u) / (u * u)


def _confirmed_detection_peaks(
    dec: SpatialComplex,
    lam: float,
    peaks: np.ndarray,
    selected: np.ndarray,
    detection: np.ndarray,
    probability: np.ndarray,
    cache: OrderedDict | None = None,
) -> np.ndarray:
    """Evaluate the leave-self-out Bennett statistic at the proposed peaks."""
    centers, center_index = np.unique(peaks, return_inverse=True)
    scores = np.zeros(selected.size, dtype=np.float64)
    probability = np.broadcast_to(probability, detection.shape)
    mass = dec.M_diag / dec.M_diag.max()
    cache_capacity = _FOCAL_RHS_BYTES // mass.nbytes

    def score(i: int, weights: np.ndarray) -> None:
        squared = weights * weights
        upper = float(weights.max())
        for k in np.flatnonzero(center_index == i):
            gene = selected[k]
            q = probability[:, gene]
            variance = float(np.dot(squared, q * (1.0 - q)))
            excess = float(np.dot(weights, detection[:, gene] - q))
            if variance > 0.0 and upper > 0.0 and excess > 0.0:
                u = upper * excess / variance
                scores[k] = (excess / np.sqrt(variance)) * np.sqrt(2.0 * _bennett_h_over_u2(u))

    missing = []
    for i, center in enumerate(centers):
        key = (lam, int(center))
        if cache is not None and key in cache:
            cache.move_to_end(key)
            score(i, cache[key])
        else:
            missing.append(i)

    missing = np.asarray(missing, dtype=np.int64)
    solve = dec._solve_cached_direct_resolvent if dec._direct_resolvent_available() else dec.solve_resolvent
    for start, block, impulses in _impulse_blocks(dec, centers[missing]):
        columns = solve(impulses, lam)
        columns = solve(columns, lam)
        # Mass reversibility converts Green columns to proportional rows.
        # SpatialComplex builds -K with nonnegative off-diagonals even on
        # obtuse simplices. Project away negative iterative roundoff.
        columns *= mass[:, None]
        np.maximum(columns, 0.0, out=columns)
        columns[block, np.arange(block.size)] = 0.0
        for offset, center in enumerate(block):
            weights = columns[:, offset]
            score(missing[start + offset], weights)
            if cache is not None and cache_capacity:
                while len(cache) >= cache_capacity:
                    cache.popitem(last=False)
                cache[(lam, int(center))] = weights.copy()
    return scores


def _intensity_row_norms(
    dec: SpatialComplex,
    lam: float,
    next_lam: float | None,
    centers: np.ndarray,
    component_projector: tuple,
    row_norms: np.ndarray,
) -> None:
    centers = np.unique(centers[row_norms[centers] < 0.0])
    mass = dec.M_diag[:, None]
    solve = dec._solve_cached_direct_resolvent if dec._direct_resolvent_available() else dec.solve_resolvent
    for _, block, impulses in _impulse_blocks(dec, centers):
        if next_lam is None:
            impulses = _center_by_component(impulses, *component_projector)
        impulses /= mass
        rows = solve(impulses, lam)
        if next_lam is not None:
            rows -= solve(impulses, next_lam)
        rows *= mass
        # B is block diagonal across samples and annihilates sample constants.
        row_norms[block] = np.sqrt(np.einsum("ij,ij->j", rows, rows))


def _focal_candidate_order(z: np.ndarray, first: int) -> np.ndarray:
    """Order every remaining positive score by its optimistic upper bound."""
    keep = z > 0.0
    keep[first] = False
    peaks = np.flatnonzero(keep)
    return peaks[np.argsort(-z[peaks], kind="stable")]


def _confirm_focal_scan(
    dec: SpatialComplex,
    scores: np.ndarray,
    pvalues: np.ndarray,
    competitor: np.ndarray,
    l_top: float,
    two_sided: bool,
    clipped_ceiling: float,
    confirm,
) -> None:
    """Confirm candidates until optimistic scores bound all remaining points."""
    ceiling = np.minimum(competitor, clipped_ceiling)
    genes = np.flatnonzero(pvalues < ceiling)
    if genes.size == 0:
        return
    first_peaks = np.argmax(scores, axis=0)
    peaks = first_peaks[genes]
    remaining = {}
    best = ceiling.copy()
    active = genes
    width = _impulse_width(dec) if dec.device == "cuda" and not dec._direct_resolvent_available() else 1
    while active.size:
        proposed = scores[peaks, active]
        verified = np.minimum(proposed, confirm(peaks, active))
        p = gkf_exact_metric_pvalue(verified, l_top, dec.area, dec.perim,
                                    ndim=dec.ndim, two_sided=two_sided)
        np.fmin.at(best, active, p)

        next_peaks, next_genes = [], []
        changed = np.unique(active[verified != proposed])
        # Batch promising competitors on the iterative CUDA path. A single
        # solve can use the buffer that would otherwise hold separate RHSs.
        per_gene = max(1, width // max(changed.size, 1))
        for gene in changed:
            if gene not in remaining:
                remaining[gene] = iter(_focal_candidate_order(scores[:, gene], first_peaks[gene]))
            for _ in range(per_gene):
                next_peak = next(remaining[gene], None)
                if next_peak is None:
                    break
                optimistic = gkf_exact_metric_pvalue(
                    scores[next_peak, gene], l_top, dec.area, dec.perim,
                    ndim=dec.ndim, two_sided=two_sided,
                )
                if not (optimistic < best[gene]):
                    remaining[gene] = iter(())
                    break
                next_genes.append(gene)
                next_peaks.append(next_peak)
        active = np.asarray(next_genes, dtype=np.int64)
        peaks = np.asarray(next_peaks, dtype=np.int64)
    pvalues[genes] = np.maximum(pvalues[genes], best[genes])


def _confirm_focal_routes(
    p_detection: np.ndarray, p_intensity: np.ndarray, confirm_detection, confirm_intensity,
) -> None:
    """Confirm the optimistic leader, then any competing route that can beat it."""
    detection_first = p_detection <= p_intensity
    confirm_detection(np.where(detection_first, 0.5 * _SENTINEL, 0.0))
    confirm_intensity(np.where(detection_first, p_detection, 0.5 * _SENTINEL))
    confirm_detection(np.where(detection_first, 0.0, p_intensity))


def _bound_intensity_permutation_floor(
    pvalues: np.ndarray,
    counts: np.ndarray | sp.spmatrix,
    columns: np.ndarray,
    sample_indices: list[np.ndarray],
    valid: np.ndarray,
    floors: np.ndarray,
    *,
    sample_active: np.ndarray | None = None,
) -> None:
    """Use exact supplied-value multiplicities at constant within-sample exposure."""
    smallest = min(len(indices) for indices in sample_indices)
    for gene in np.flatnonzero(valid & (pvalues < 1.0 / smallest)):
        if floors[gene] < 0.0:
            x = counts[:, columns[gene]]
            x = x.toarray().ravel() if sp.issparse(x) else np.asarray(x).ravel()
            # The count model accepts near integers but uses their supplied
            # values. Preserve those multiplicities without rounding ties.
            log_floor = 0.0
            for sample, indices in enumerate(sample_indices):
                # Skipped count-model samples have a zero intensity field;
                # rearranging their counts cannot create another statistic.
                if sample_active is not None and not sample_active[sample, gene]:
                    continue
                _, multiplicities = np.unique(x[indices], return_counts=True)
                log_floor += float(gammaln(multiplicities + 1).sum() - gammaln(len(indices) + 1))
            floors[gene] = np.exp(log_floor)
        pvalues[gene] = max(pvalues[gene], floors[gene])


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
    row_s2 = np.asarray(
        X.power(2).sum(axis=1) if sp.issparse(X) else np.sum(np.asarray(X, dtype=np.float64) ** 2, axis=1),
        dtype=np.float64,
    ).ravel()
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
        gkf_c2 = gkf_exact_metric_pvalue(u_grid, L_top2, dec.area, dec.perim, ndim=ndim, two_sided=False)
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
            gp1_curr, gp2_curr = gp1_next, gp2_next
        else:
            Bp1 = _center_by_component(gp1_curr, n_cc, cc_labels, cc_inv)
            Bp2 = _center_by_component(gp2_curr, n_cc, cc_labels, cc_inv)
            Bt_Bp1 = _center_by_component(M_vec * dec.solve_resolvent(Bp1 / M_vec, lam), n_cc, cc_labels, cc_inv)
            Z_c1 = _center_by_component(Z_p1, n_cc, cc_labels, cc_inv)
            Bt_z1 = _center_by_component(M_vec * dec.solve_resolvent(Z_c1 / M_vec, lam), n_cc, cc_labels, cc_inv)

        tr1 = float(np.sum(Bp1 ** 2) + np.sum(Bp2 ** 2)) / (2.0 * n_half)
        if m_i + 1 == len(lams):
            q_all_b = np.concatenate([np.sum(Bp1 ** 2, axis=0), np.sum(Bp2 ** 2, axis=0)])
            achieved_rel_se = float(np.std(q_all_b, ddof=1) / max(float(np.mean(q_all_b)) * np.sqrt(float(len(q_all_b))), 1e-12))
        tr2 = float(np.sum(Bt_Bp1 ** 2)) / float(n_half)
        A_ii = np.mean(Bt_z1 ** 2, axis=1)
        sum_Aii2 = float(np.sum(A_ii ** 2))
        if dec.n_samples > 1:
            tr1_by_s = np.array(
                [float(np.sum(Bp1[ix] ** 2) + np.sum(Bp2[ix] ** 2)) / (2.0 * n_half) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            tr2_by_s = np.array(
                [float(np.sum(Bt_Bp1[ix] ** 2)) / float(n_half) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            sum_Aii2_by_s = np.array(
                [float(np.sum(A_ii[ix] ** 2)) for ix in dec.sample_indices],
                dtype=np.float64,
            )
        else:
            tr1_by_s = tr2_by_s = sum_Aii2_by_s = None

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
        gkf_curve = gkf_exact_metric_pvalue(u_grid, L_top, dec.area, dec.perim, ndim=ndim)
        u_gkf_90 = float(u_grid[np.argmin(np.abs(gkf_curve - 0.10))])
        val_max = np.max(np.abs(Z_val), axis=0)
        scale_cal = float(np.percentile(val_max, 90)) / max(u_gkf_90, 1e-8)

        band_meta.append({
            "tr1": tr1,
            "tr2": tr2,
            "sum_Aii2": sum_Aii2,
            "tr1_by_s": tr1_by_s,
            "tr2_by_s": tr2_by_s,
            "sum_Aii2_by_s": sum_Aii2_by_s,
            "sig_eff": sig_i * scale_cal,
            "scale_cal": scale_cal,
            "intensity_row_norms": np.full(N, -1.0),
            "L_top": L_top,
            "wii": wii,
            "one_m_w": one_m_w,
            "sig_lso2": sig_lso2,
            "b_i": b_i,
            "L_top2": L_top2,
            "scale_cal2": scale_cal2,
        })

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
        kv_base = (kn > 1.0 / (gr.L_omega + 1e-8)) & (kn <= k_hi_s) & gr.unique_mask
        kv_c = kv_base & (~gr.real_mask)
        kv_r = kv_base & gr.real_mask
        nm_c = int(np.sum(kv_c))
        nm_r = int(np.sum(kv_r))
        P_null = np.zeros_like(gr.k2)
        P_null_sq = np.zeros_like(gr.k2) if gr.use_welch else None
        for p_i in range(n_half):
            p1 = gr.power_spectrum_1d(Z_p1[idx_s, p_i])
            p2 = gr.power_spectrum_1d(Z_p2[idx_s, p_i])
            P_null += p1 + p2
            if P_null_sq is not None:
                P_null_sq += p1 * p1 + p2 * p2
        P_null /= float(n_tot_p)
        k_bins = np.linspace(0.0, min(0.5 / gr.h0, k_nyq_s), 40)
        P_rad = np.full_like(gr.k2, float(np.median(P_null[kv_base])) if np.any(kv_base) else 1.0)
        for bi in range(len(k_bins) - 1):
            mb = (kn >= k_bins[bi]) & (kn < k_bins[bi + 1])
            if np.any(mb):
                P_rad[mb] = float(np.mean(P_null[mb]))
        P_rad = np.maximum(P_rad, 1e-12)

        alpha_c = alpha_r = None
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
            if nm_r > 0:
                a_glob_r = float(np.clip((np.mean(P_null[kv_r]) ** 2) / max(np.mean(var_P[kv_r]), 1e-24), 0.5, max_a))
                alpha_r = np.full(nm_r, a_glob_r, dtype=np.float64)
        whittle_specs.append((gr, idx_s, kv_c, kv_r, nm_c, nm_r, P_rad, alpha_c, alpha_r))

    n_comp = 2 * len(lams) + 1
    is_sp = sp.issparse(X)
    X_csc = X.tocsc() if is_sp else None
    use_count_model = bool(_allow_count_model and state_basis is None and is_raw_integer_counts(X))
    lib_raw = np.maximum(row_s1, 0.0) if use_count_model else None
    uniform_exposure = lib_raw is not None and all(
        np.ptp(lib_raw[indices]) == 0.0 for indices in dec.sample_indices
    )
    count_data = X_csc if X_csc is not None else X
    use_lso_ben = (state_basis is None)
    detection_rows = OrderedDict()
    use_sparse_rin = bool(is_sp and state_basis is None and dec.n_samples <= 1 and not use_count_model)

    def _score_genes(
        lib_exp: np.ndarray | None,
        null_mask: np.ndarray | None,
        selected: np.ndarray | None = None,
        components: tuple[np.ndarray, ...] | None = None,
    ):
        refining = selected is not None
        if components is None:
            components = (
                np.ones((n_comp, G), dtype=np.float64),
                np.ones(G, dtype=np.float64),
                np.ones(G, dtype=np.float64),
                np.ones(G, dtype=np.float64),
            )
        P_all_cur, p_glob_cur, p_gkf_cur, p_whit_cur = components

        width = selected.size if refining else G
        for g0 in range(0, width, batch_genes):
            g1 = min(width, g0 + batch_genes)
            columns = selected[g0:g1] if refining else np.arange(g0, g1)
            block = columns if refining else slice(g0, g1)
            if is_sp and X_csc is not None:
                X_blk = X_csc[:, block]
                if dec.n_samples <= 1:
                    nnz_col_b = _col_nnz_from_csc(X_blk)
                    nnz_by_s_b = None
                else:
                    nnz_col_b = None
                    nnz_by_s_b = _col_nnz_from_csc(X_blk, dec.sample_codes, dec.n_samples)
                Xb = X_blk.toarray()
                del X_blk
                Xb = Xb.astype(np.float64, copy=False)
            else:
                nnz_col_b = None
                nnz_by_s_b = None
                Xb = np.asarray(X[:, block], dtype=np.float64)
            gb = len(columns)
            Q0_depth = None
            if use_count_model and lib_exp is not None:
                # Vectorized deterministic count model (zero RNG -> exact row-, column-, and seed-invariant residuals):
                # 1) Exact Multinomial-NB sufficiency conditioning on null-consistent exposure lib_exp:
                #    E[X_ij | L_i] == L_i * p_j identically (zero (1-w_L)*sqrt(N) shrinkage bias at all N and G),
                #    with exact Binomial baseline variance L_i p_j (1 - p_j) for genes in null_mask (L_i p_j outside).
                # 2) Smooth odd variance-stabilized R_int = arcsinh(r) / max(std, 1) for focal Gaussian excursion bounds;
                #    linear zero-mean Rb for Satterthwaite and Welch Whittle periodograms.
                # 3) 64-bin equal-count depth-quantile monotone hurdle-Poisson Bernoulli profile-MLE Q0_depth with
                #    unshrunken leave-gene-out exposure and exact full-N Newton mean matching for LSO-Bennett.
                Rb = None if refining else np.zeros((N, gb), dtype=np.float64)
                R_int = np.zeros((N, gb), dtype=np.float64)
                Q0_depth = np.zeros((N, gb), dtype=np.float64)
                valid_col = np.zeros(gb, dtype=bool)
                ok_by_s = np.zeros((dec.n_samples, gb), dtype=np.float64) if dec.n_samples > 1 else None
                kappa4_by_s = np.zeros_like(ok_by_s) if ok_by_s is not None and not refining else None
                fin_col = np.all(np.isfinite(Xb), axis=0)
                in_null_b = null_mask[block] if null_mask is not None else np.ones(gb, dtype=bool)

                for s_i, idx_s in enumerate(dec.sample_indices):
                    ns = len(idx_s)
                    if ns < 2:
                        continue
                    lib_s = lib_exp[idx_s]
                    l_tot_s = max(float(np.sum(lib_s)), 1e-12)
                    Xs = Xb[idx_s]
                    x_sum = np.sum(Xs, axis=0)
                    x_sd = np.std(Xs, axis=0)
                    x_nnz_b = nnz_col_b if dec.n_samples <= 1 else (nnz_by_s_b[s_i] if nnz_by_s_b is not None else None)
                    x_nnz = x_nnz_b if x_nnz_b is not None else _col_nnz_dense(Xs)
                    act = fin_col & (x_sum > 0.0) & (x_sd > 1e-8) & (x_nnz >= 2)
                    act_idx = np.flatnonzero(act)
                    if len(act_idx) == 0:
                        del Xs
                        continue
                    Xa = Xs[:, act_idx]
                    in_n_a = in_null_b[act_idx]
                    ga = len(act_idx)

                    p_g = x_sum[act_idx] / l_tot_s
                    muj = lib_s[:, None] * p_g[None, :]
                    # Exact Binomial variance (1 - p_g) when gene j is part of lib_exp; Poisson baseline when excluded
                    v_base = np.where(in_n_a[None, :], muj * np.maximum(1.0 - np.minimum(p_g[None, :], 1.0), 0.0), muj)
                    diff = Xa - muj
                    aj_tot = np.maximum(
                        0.0, np.sum(diff * diff - v_base, axis=0) / np.maximum(np.sum(muj * muj, axis=0), 1e-12)
                    )
                    var_nb = v_base + aj_tot[None, :] * (muj * muj)
                    rj = np.where(var_nb > 1e-12, diff / np.sqrt(np.maximum(var_nb, 1e-12)), 0.0)
                    rj -= np.mean(rj, axis=0, keepdims=True)
                    sd_r = np.std(rj, axis=0)
                    ok_a = sd_r > 1e-8
                    if not np.any(ok_a):
                        del Xs, Xa, muj, v_base, diff, var_nb, rj
                        continue
                    if not np.all(ok_a):
                        act_idx = act_idx[ok_a]
                        Xa = Xa[:, ok_a]
                        in_n_a = in_n_a[ok_a]
                        rj = rj[:, ok_a]
                        sd_r = sd_r[ok_a]
                        ga = len(act_idx)

                    rj_std = rj / sd_r[None, :]
                    if Rb is not None:
                        Rb[np.ix_(idx_s, act_idx)] = rj_std

                    ra = np.arcsinh(rj_std)
                    ra -= np.mean(ra, axis=0, keepdims=True)
                    sd_ra = np.maximum(np.std(ra, axis=0), 1.0)
                    R_int[np.ix_(idx_s, act_idx)] = ra / sd_ra[None, :]

                    # Unshrunken leave-gene-out exposure for Q0_depth (independent of X_ij, zero shrinkage bias)
                    l_eff = np.where(in_n_a[None, :], np.maximum(lib_s[:, None] - Xa, 0.0), lib_s[:, None])

                    # 64-bin equal-count depth-quantile monotone hurdle-Poisson Bernoulli profile-MLE for Q0_depth:
                    # q_i(pi, c) = (1 - pi) * (1 - exp(-c * l_eff_i)) with exact full-N Newton matching mean(q_i) == p_obs.
                    Ib_a = (Xa > 0.0).astype(np.float64)
                    p_obs = np.mean(Ib_a, axis=0)
                    q0_mat = np.zeros((ns, ga), dtype=np.float64)
                    hi_obs = p_obs >= 1.0 - 1e-12
                    q0_mat[:, hi_obs] = 1.0
                    mid_obs = (p_obs > 0.0) & (~hi_obs)
                    if np.any(mid_obs):
                        m_idx = np.flatnonzero(mid_obs)
                        le_m = l_eff[:, m_idx]
                        Ib_m = Ib_a[:, m_idx]
                        po_m = p_obs[m_idx]
                        lm_m = np.maximum(np.mean(le_m, axis=0), 1e-12)

                        n_bins = min(ns, 64)
                        ord_c_loc = canonical_cell_order(dec.coords[idx_s], tie_key=row_tie[idx_s]) if hasattr(dec, "coords") else np.arange(ns)
                        inv_ord_c = np.empty(ns, dtype=np.int64)
                        inv_ord_c[ord_c_loc] = np.arange(ns, dtype=np.int64)
                        ord_l = np.lexsort((inv_ord_c, lib_s))
                        edges = np.linspace(0, ns, n_bins + 1, dtype=np.int64)
                        w_bin = (edges[1:] - edges[:-1]).astype(np.float64)
                        w_frac = w_bin / float(ns)
                        n_m = len(m_idx)
                        L_bin = np.empty((n_bins, n_m), dtype=np.float64)
                        K_bin = np.empty((n_bins, n_m), dtype=np.float64)
                        le_ord = le_m[ord_l]
                        Ib_ord = Ib_m[ord_l]
                        for b_i in range(n_bins):
                            e0, e1 = int(edges[b_i]), int(edges[b_i + 1])
                            L_bin[b_i] = np.mean(le_ord[e0:e1], axis=0)
                            K_bin[b_i] = np.sum(Ib_ord[e0:e1], axis=0)
                        N_minus_K = w_bin[:, None] - K_bin

                        def _solve_c_w(L_arr: np.ndarray, w_f: np.ndarray, lm_arr: np.ndarray, pc_v: np.ndarray, n_it: int = 8) -> np.ndarray:
                            cr_v = -np.log(np.maximum(1.0 - pc_v, 1e-12)) / lm_arr
                            for _ in range(n_it):
                                e_cl = np.exp(-np.clip(cr_v[None, :] * L_arr, 0.0, 700.0))
                                fv = w_f @ (1.0 - e_cl) - pc_v
                                if float(np.max(np.abs(fv))) <= 1e-11:
                                    break
                                dfv = w_f @ (L_arr * e_cl)
                                step = np.where(dfv > 1e-18, fv / np.maximum(dfv, 1e-18), 0.0)
                                cr_v = np.maximum(1e-18, cr_v - step)
                            return cr_v

                        def _solve_c_full(le_arr: np.ndarray, pc_v: np.ndarray, cr_init: np.ndarray, n_it: int = 6) -> np.ndarray:
                            cr_v = cr_init.copy()
                            for _ in range(n_it):
                                e_cl = np.exp(-np.clip(cr_v[None, :] * le_arr, 0.0, 700.0))
                                fv = np.mean(1.0 - e_cl, axis=0) - pc_v
                                if float(np.max(np.abs(fv))) <= 1e-11:
                                    break
                                dfv = np.mean(le_arr * e_cl, axis=0)
                                step = np.where(dfv > 1e-18, fv / np.maximum(dfv, 1e-18), 0.0)
                                cr_v = np.maximum(1e-18, cr_v - step)
                            return cr_v

                        def _ll_bin(pi_v: np.ndarray) -> np.ndarray:
                            omp_v = np.maximum(1.0 - pi_v, 1e-12)
                            pc_v = np.clip(po_m / omp_v, 1e-12, 1.0 - 1e-12)
                            cr_v = _solve_c_w(L_bin, w_frac, lm_m, pc_v, n_it=8)
                            q_v = np.clip(omp_v[None, :] * (-np.expm1(-np.clip(cr_v[None, :] * L_bin, 0.0, 700.0))), 1e-12, 1.0 - 1e-12)
                            return np.sum(K_bin * np.log(q_v) + N_minus_K * np.log(1.0 - q_v), axis=0)

                        a_p = np.zeros_like(po_m)
                        b_p = np.maximum(1.0 - po_m - 1e-9, 0.0)
                        inv_phi = 0.5 * (np.sqrt(5.0) - 1.0)
                        c_p = b_p - inv_phi * (b_p - a_p)
                        d_p = a_p + inv_phi * (b_p - a_p)
                        llc = _ll_bin(c_p)
                        lld = _ll_bin(d_p)
                        for _ in range(12):
                            go_left = llc >= lld
                            b_p = np.where(go_left, d_p, b_p)
                            a_p = np.where(go_left, a_p, c_p)
                            c_next = b_p - inv_phi * (b_p - a_p)
                            d_next = a_p + inv_phi * (b_p - a_p)
                            p_eval = np.where(go_left, c_next, d_next)
                            ll_new = _ll_bin(p_eval)
                            llc, lld = np.where(go_left, ll_new, lld), np.where(go_left, llc, ll_new)
                            c_p, d_p = c_next, d_next
                        pi_mid = 0.5 * (a_p + b_p)
                        ll_mid = _ll_bin(pi_mid)
                        ll_0 = _ll_bin(np.zeros_like(po_m))
                        po_clip = np.clip(po_m, 1e-12, 1.0 - 1e-12)
                        ll_flat = np.sum(K_bin * np.log(po_clip)[None, :] + N_minus_K * np.log(1.0 - po_clip)[None, :], axis=0)

                        pi_best = np.where(ll_0 >= ll_mid, 0.0, pi_mid)
                        best_ll = np.maximum(ll_0, ll_mid)
                        is_flat = ll_flat >= best_ll
                        pi_best = np.minimum(pi_best, np.maximum(1.0 - po_m - 1e-9, 0.0))
                        omp_b = np.maximum(1.0 - pi_best, 1e-12)
                        pc_b = np.clip(po_m / omp_b, 1e-12, 1.0 - 1e-12)
                        cr_init = _solve_c_w(L_bin, w_frac, lm_m, pc_b, n_it=8)
                        cr_b = _solve_c_full(le_m, pc_b, cr_init, n_it=6)
                        q_cur = omp_b[None, :] * (-np.expm1(-np.clip(cr_b[None, :] * le_m, 0.0, 700.0)))
                        q0_mat[:, m_idx] = np.where(is_flat[None, :], po_m[None, :], q_cur)
                        del le_m, Ib_m, le_ord, Ib_ord, q_cur

                    Q0_depth[np.ix_(idx_s, act_idx)] = np.clip(q0_mat, 0.0, 1.0)
                    valid_col[act_idx] = True
                    if ok_by_s is not None:
                        ok_by_s[s_i, act_idx] = 1.0
                    if kappa4_by_s is not None:
                        kappa4_by_s[s_i, act_idx] = np.maximum(0.0, np.mean(rj_std ** 4, axis=0) - 3.0)
                    # The count-model workspace is no longer needed after the
                    # residuals and detection probabilities have been stored.
                    # Release it before the band solves and the next sample.
                    del Xs, Xa, muj, v_base, diff, var_nb, rj, rj_std, ra, l_eff, Ib_a, q0_mat

                if dec.n_samples <= 1 and Rb is not None:
                    kappa4 = np.where(valid_col, np.maximum(0.0, np.mean(Rb ** 4, axis=0) - 3.0), 0.0)
                else:
                    kappa4 = None
            else:
                if state_basis is not None:
                    Rb, _ = gcv_ridge_residual(state_basis, Xb, device=dec.device)
                else:
                    Rb = _center_by_sample(Xb, dec)

                if dec.n_samples <= 1:
                    sd = np.std(Rb, axis=0)
                    nnz_col = nnz_col_b if (nnz_col_b is not None) else _col_nnz_dense(Xb)
                    valid_col = np.all(np.isfinite(Rb), axis=0) & (sd > 1e-8) & (nnz_col >= 2)
                    Rb = np.where(valid_col[None, :], Rb / np.maximum(sd[None, :], 1e-8), 0.0)
                    kappa4 = np.where(valid_col, np.maximum(0.0, np.mean(Rb ** 4, axis=0) - 3.0), 0.0)
                    ok_by_s = kappa4_by_s = None
                    R_int = np.zeros_like(Rb)
                    for j in range(gb):
                        if not valid_col[j]:
                            continue
                        if use_sparse_rin and X_csc is not None:
                            R_int[:, j] = _sparse_rin_col(X_csc[:, columns[j]], N)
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
                        nnz_s = nnz_by_s_b[s_i] if (nnz_by_s_b is not None) else _col_nnz_dense(Xb, idx_s)
                        ok_s = fin_col & (sd_s.ravel() > 1e-8) & (nnz_s >= 2)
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

            if use_lso_ben:
                Ib = (Xb > 0.0).astype(np.float64)
                if Q0_depth is not None:
                    Db = Ib - Q0_depth
                    V0_lso = Q0_depth * (1.0 - Q0_depth)
                    phat = None
                    del Xb
                    GI_curr = dec.solve_resolvent(Db, float(lams[0]))
                    GV_curr = dec.solve_resolvent(V0_lso, float(lams[0]))
                else:
                    Db = V0_lso = GV_curr = None
                    if dec.n_samples <= 1:
                        phat = np.mean(Ib, axis=0, keepdims=True)
                    else:
                        phat = np.empty_like(Ib)
                        for idx_s in dec.sample_indices:
                            phat[idx_s] = np.mean(Ib[idx_s], axis=0, keepdims=True)
                    del Xb
                    GI_curr = dec.solve_resolvent(Ib, float(lams[0]))
            else:
                Ib = Db = V0_lso = phat = GI_curr = GV_curr = None
                del Xb

            if not refining:
                GR_curr = dec.solve_resolvent(Rb, float(lams[0]))
            GRi_curr = dec.solve_resolvent(R_int, float(lams[0]))
            intensity_floors = np.full(gb, -1.0, dtype=np.float64)
            if refining and use_count_model:
                intensity_var = np.array([
                    np.var(R_int[ix, :], axis=0, ddof=1) if ix.size > 1 else np.zeros(gb)
                    for ix in dec.sample_indices
                ])

            for m_i in range(len(lams)):
                meta = band_meta[m_i]
                lam = float(lams[m_i])
                if m_i + 1 < len(lams):
                    lam_next = float(lams[m_i + 1])
                    if not refining:
                        GR_next = dec.solve_resolvent(Rb, lam_next)
                        BR = GR_curr - GR_next
                        GR_curr = GR_next
                    GRi_next = dec.solve_resolvent(R_int, lam_next)
                    Bi = GRi_curr - GRi_next
                    GRi_curr = GRi_next
                else:
                    if not refining:
                        BR = _center_by_component(GR_curr, n_cc, cc_labels, cc_inv)
                    Bi = _center_by_component(GRi_curr, n_cc, cc_labels, cc_inv)

                if not refining:
                    Q = np.sum(BR ** 2, axis=0)
                    pg = np.ones(gb, dtype=np.float64)
                    if ok_by_s is None:
                        tr2_g = meta["tr2"] * (1.0 + 1.0 / float(2 * n_half)) + 0.5 * kappa4 * meta["sum_Aii2"]
                        pg[valid_col] = satterthwaite_chi2_pvalue(Q[valid_col], meta["tr1"], tr2_g[valid_col])
                    else:
                        tr1_g = meta["tr1_by_s"] @ ok_by_s
                        tr2_g = (meta["tr2_by_s"] * (1.0 + 1.0 / float(2 * n_half))) @ ok_by_s + 0.5 * (meta["sum_Aii2_by_s"] @ kappa4_by_s)
                        pg[valid_col] = satterthwaite_chi2_pvalue(Q[valid_col], tr1_g[valid_col], tr2_g[valid_col])

                if meta["L_top"] >= 16.0:
                    if refining:
                        scores_intensity = np.abs(Bi) / meta["sig_eff"][:, None]
                        zmax_rin = np.max(scores_intensity, axis=0)
                    else:
                        zmax_rin = np.max(np.abs(Bi) / meta["sig_eff"][:, None], axis=0)
                    pk_rin = np.where(valid_col, gkf_exact_metric_pvalue(
                        zmax_rin, meta["L_top"], dec.area, dec.perim, ndim=ndim,
                    ), 1.0)
                    if uniform_exposure:
                        _bound_intensity_permutation_floor(
                            pk_rin, count_data, columns, dec.sample_indices, valid_col, intensity_floors,
                            sample_active=ok_by_s,
                        )
                else:
                    pk_rin = np.ones(gb, dtype=np.float64)

                if use_lso_ben and Ib is not None and GI_curr is not None and (phat is not None or Db is not None):
                    GI2 = dec.solve_resolvent(GI_curr, lam)
                    wii = meta["wii"][:, None]
                    if Db is not None and V0_lso is not None and GV_curr is not None:
                        GV2 = dec.solve_resolvent(GV_curr, lam)
                        if m_i + 1 < len(lams):
                            lam_n = float(lams[m_i + 1])
                            GI_curr = dec.solve_resolvent(Db, lam_n)
                            GV_curr = dec.solve_resolvent(V0_lso, lam_n)
                        t_ex = np.maximum((GI2 - wii * Db) / meta["one_m_w"][:, None], 0.0)
                        v_i = np.maximum(GV2, 0.0) * meta["sig_lso2"][:, None]
                        del GV2
                    else:
                        if m_i + 1 < len(lams):
                            GI_curr = dec.solve_resolvent(Ib, float(lams[m_i + 1]))
                        c_lso = (GI2 - wii * Ib) / meta["one_m_w"][:, None]
                        t_ex = np.maximum(c_lso - phat, 0.0)
                        v_i = phat * (1.0 - phat) * meta["sig_lso2"][:, None]
                        del c_lso
                    del GI2
                    b_i = meta["b_i"][:, None]
                    ok = (v_i > 1e-18) & has_nbr
                    v_safe = np.where(ok, v_i, 1.0)
                    u_arg = np.where(ok, (b_i * t_ex) / v_safe, 0.0)
                    h_val = (1.0 + u_arg) * np.log1p(u_arg) - u_arg
                    z2_ben = np.where(u_arg < 1e-5, (t_ex * t_ex) / v_safe, (2.0 * v_safe / (b_i ** 2)) * h_val)
                    z_ben = np.sqrt(np.where(ok, np.maximum(z2_ben, 0.0), 0.0))
                    del t_ex, v_i, v_safe, u_arg, h_val, z2_ben
                    z_ben /= meta["scale_cal2"]
                    zmax_ben = np.max(z_ben, axis=0)
                    pk_ben = np.where(valid_col, gkf_exact_metric_pvalue(
                        zmax_ben, meta["L_top2"], dec.area, dec.perim, ndim=ndim, two_sided=False,
                    ), 1.0)
                    if refining:
                        detection_p = Q0_depth if Q0_depth is not None else phat

                        def confirm_detection(competitor):
                            def score(peaks, genes):
                                return (_confirmed_detection_peaks(
                                    dec, lam, peaks, genes, Ib, detection_p, detection_rows,
                                ) / meta["scale_cal2"])

                            _confirm_focal_scan(
                                dec, z_ben, pk_ben, competitor, meta["L_top2"],
                                False, 0.5 * _SENTINEL, score,
                            )

                        if use_count_model and meta["L_top"] >= 16.0:
                            row_norms = meta["intensity_row_norms"]
                            next_lam = float(lams[m_i + 1]) if m_i + 1 < len(lams) else None

                            def confirm_intensity(competitor):
                                def score(peaks, genes):
                                    _intensity_row_norms(
                                        dec, lam, next_lam, peaks, (n_cc, cc_labels, cc_inv), row_norms,
                                    )
                                    confirmed_sd = (
                                        row_norms[peaks] * np.sqrt(intensity_var[dec.sample_codes[peaks], genes])
                                        * meta["scale_cal"]
                                    )
                                    return np.abs(Bi[peaks, genes]) / np.maximum(meta["sig_eff"][peaks], confirmed_sd)

                                _confirm_focal_scan(
                                    dec, scores_intensity, pk_rin, competitor, meta["L_top"],
                                    True, 0.5 * _SENTINEL, score,
                                )

                            _confirm_focal_routes(pk_ben, pk_rin, confirm_detection, confirm_intensity)
                        else:
                            confirm_detection(pk_rin)
                    pk = np.minimum(_SENTINEL, 2.0 * np.minimum(pk_rin, pk_ben))
                else:
                    pk = np.minimum(_SENTINEL, pk_rin)

                if refining:
                    previous = P_all_cur[2 * m_i + 1, block]
                    P_all_cur[2 * m_i + 1, block] = np.maximum(previous, pk)
                else:
                    P_all_cur[2 * m_i, block] = pg
                    P_all_cur[2 * m_i + 1, block] = pk
                    p_glob_cur[block] = np.minimum(p_glob_cur[block], pg)
                    p_gkf_cur[block] = np.minimum(p_gkf_cur[block], pk)

            if refining:
                continue
            # Use linear zero-mean Rb for Whittle under the count model (prevents arcsinh skewness step ringing on depth blocks)
            R_whit = Rb if use_count_model else R_int
            for j in range(gb):
                if not valid_col[j]:
                    continue
                ps_samp = []
                for s_w, (gr, idx_s, kv_c, kv_r, nm_c, nm_r, P_rad, alpha_c, alpha_r) in enumerate(whittle_specs):
                    if ok_by_s is not None and ok_by_s[s_w, j] <= 0.0:
                        continue
                    if nm_c + nm_r == 0:
                        continue
                    Sg = gr.power_spectrum_1d(R_whit[idx_s, j]) / P_rad
                    p_modes = []
                    if nm_c > 0:
                        if gr.use_welch and alpha_c is not None:
                            p1_c = float(np.min(gamma.sf(Sg[kv_c], a=alpha_c, scale=1.0 / alpha_c)))
                        else:
                            s_max_c = float(np.max(Sg[kv_c]))
                            p1_c = float(np.exp(-min(s_max_c, 700.0)))
                        p_modes.append(_sidak_from_min_p(p1_c, nm_c))
                    if nm_r > 0:
                        if gr.use_welch and alpha_r is not None:
                            p1_r = float(np.min(gamma.sf(Sg[kv_r], a=alpha_r, scale=1.0 / alpha_r)))
                        else:
                            s_max_r = float(np.max(Sg[kv_r]))
                            p1_r = float(2.0 * norm.sf(np.sqrt(max(s_max_r, 0.0))))
                        p_modes.append(_sidak_from_min_p(p1_r, nm_r))
                    if len(p_modes) == 1:
                        ps_samp.append(p_modes[0])
                    elif len(p_modes) == 2:
                        ps_samp.append(float(acat_combine(np.array(p_modes))))
                if ps_samp:
                    pw = ps_samp[0] if len(ps_samp) == 1 else float(acat_combine(np.array(ps_samp)))
                    P_all_cur[-1, columns[j]] = pw
                    p_whit_cur[columns[j]] = pw

        return components

    exposure_mode = "raw" if (use_count_model and lib_raw is not None) else "off"
    exposure_max_log = 0.0
    exposure_rms_log = 0.0
    null_mask = np.ones(G, dtype=bool)
    components = _score_genes(lib_raw, null_mask)
    p_by_band, p_glob_min, p_gkf_min, p_whit_arr = components
    pvals = acat_combine(np.minimum(p_by_band, _SENTINEL), axis=0)
    qvals = bh_fdr(pvals)
    if use_lso_ben and np.any(qvals < _SVG_FDR):
        # Dropping all focal evidence gives an upper envelope on every
        # corrected p-value. Only discoveries whose BH decision can change,
        # or whose leading component is focal, need geometric confirmation.
        no_focal = p_by_band.copy()
        no_focal[1:-1:2] = _SENTINEL
        upper = bh_fdr(acat_combine(np.minimum(no_focal, _SENTINEL), axis=0))
        focal_leads = (p_gkf_min < p_glob_min) & (p_gkf_min <= p_whit_arr)
        selected = np.flatnonzero((qvals < _SVG_FDR) & ((upper >= _SVG_FDR) | focal_leads))
        if selected.size:
            _score_genes(lib_raw, null_mask, selected, components)
            p_gkf_min = np.min(p_by_band[1:-1:2], axis=0)
            pvals = acat_combine(np.minimum(p_by_band, _SENTINEL), axis=0)
            qvals = bh_fdr(pvals)

    scores = -np.log10(np.clip(pvals, 1e-300, 1.0))

    cats = np.full(G, "non_svg", dtype=object)
    sig_mask = qvals < _SVG_FDR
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
