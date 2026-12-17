"""
Strictly Y-Independent Tripartite Calibrated Spatially Variable Gene (SVG) Discovery (Native 2D & 3D).

Combines three orthogonal spatial tests on the strictly Y-independent geometric operator:
  1. Multiscale Band-Pass Kurtosis-Exact Satterthwaite generalized chi^2:
     Var(Q_g) = 2 * tr((B^T B)^2) + max(0, kappa_{4,g}) * sum_i ((B^T B)_ii)^2
     using the exact M-self-adjoint transpose B^T = M B M^{-1}.
  2. Split-Probe Calibrated Riemannian-Metric 2D/3D Expected-Euler-Characteristic (GKF)
     on centered Rank-Inverse-Normal residuals.
  3. Window-Debiased 2D/3D Whittle Spatial Periodogram on Nyquist grid (rfftn).
Fused via Liu-Xie ACAT + Benjamini-Hochberg FDR.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.fft import rfftn
from scipy.stats import norm, rankdata
from .canonical import acat_combine, bh_fdr, satterthwaite_chi2_pvalue, gkf_exact_metric_pvalue, gcv_ridge_residual
from .geometry import SpatialComplex, NyquistGrid


@dataclass
class SVGResult:
    table: pd.DataFrame
    pvals: np.ndarray
    qvals: np.ndarray
    scores: np.ndarray
    categories: np.ndarray


def find_svgs(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    gene_names: list[str] | np.ndarray | None = None,
    state_basis: np.ndarray | None = None,
    edge_integrity: np.ndarray | None = None,
    n_probes: int = 96,
    batch_genes: int = 256,
    seed: int = 0,
) -> SVGResult:
    """Discover calibrated SVGs in native 2D or 3D across broad, focal hotspot, and periodic patterns."""
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")
    if gene_names is None:
        gene_names = np.array([f"gene_{g}" for g in range(G)])
    else:
        gene_names = np.asarray(gene_names)

    ndim = dec.ndim
    lams = dec.lams[: min(4, len(dec.lams))]
    n_half = max(12, n_probes // 2)
    rng = np.random.default_rng(seed + 303)
    Z_p1 = rng.normal(0.0, 1.0, size=(N, n_half))
    Z_p2 = rng.normal(0.0, 1.0, size=(N, n_half))

    Gp1 = [dec.solve_resolvent(Z_p1, float(l)) for l in lams]
    Gp2 = [dec.solve_resolvent(Z_p2, float(l)) for l in lams]

    M_vec = dec.M_diag[:, None]
    band_meta = []
    u_grid = np.linspace(2.0, 7.5, 220)
    for m_i in range(len(lams)):
        lam = float(lams[m_i])
        if m_i + 1 < len(lams):
            lam_next = float(lams[m_i + 1])
            Bp1 = Gp1[m_i] - Gp1[m_i + 1]
            Bp2 = Gp2[m_i] - Gp2[m_i + 1]
            Bt_Bp1 = M_vec * (dec.solve_resolvent(Bp1 / M_vec, lam) - dec.solve_resolvent(Bp1 / M_vec, lam_next))
            Bt_z1 = M_vec * (dec.solve_resolvent(Z_p1 / M_vec, lam) - dec.solve_resolvent(Z_p1 / M_vec, lam_next))
        else:
            Bp1 = Gp1[m_i] - Gp1[m_i].mean(axis=0, keepdims=True)
            Bp2 = Gp2[m_i] - Gp2[m_i].mean(axis=0, keepdims=True)
            Bt_Bp1 = M_vec * dec.solve_resolvent(Bp1 / M_vec, lam)
            Bt_Bp1 = Bt_Bp1 - Bt_Bp1.mean(axis=0, keepdims=True)
            Z_c1 = Z_p1 - Z_p1.mean(axis=0, keepdims=True)
            Bt_z1 = M_vec * dec.solve_resolvent(Z_c1 / M_vec, lam)
            Bt_z1 = Bt_z1 - Bt_z1.mean(axis=0, keepdims=True)

        tr1 = float(np.sum(Bp1 ** 2) + np.sum(Bp2 ** 2)) / (2.0 * n_half)
        tr2 = float(np.sum(Bt_Bp1 ** 2)) / float(n_half)
        A_ii = np.mean(Bt_z1 ** 2, axis=1)
        sum_Aii2 = float(np.sum(A_ii ** 2))

        raw_v = np.mean(Bp1 ** 2, axis=1)
        sm_v = np.maximum(dec.solve_resolvent(raw_v, max(2.0 * lam, 2.5 * dec.h0)), 0.30 * float(np.median(raw_v)))
        sig_i = np.sqrt(np.maximum(sm_v, 1e-10))

        Z_val = Bp2 / sig_i[:, None]
        # Exact isotropic Riemannian Dirichlet volume: in d-D, L_d ~ (E[Z^T K Z] / d)^(d/2) * Vol^(1 - d/2) ->
        # for d=2: 0.5 * E[Z^T K Z]; for d=3: (E[Z^T K Z] / 3)^(3/2) / sqrt(Vol)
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
            "sum_Aii2": sum_Aii2,
            "sig_eff": sig_i * scale_cal,
            "L_top": L_top,
        })

    # Native 2D or 3D Window-Debiased Whittle null spectrum on Nyquist grid
    grid = NyquistGrid(dec.coords, dec.h0, dec.L_omega)
    k_norm = np.sqrt(grid.k2)
    k_nyq = 0.5 / grid.dx
    k_hi = min(0.45 / grid.h0, 0.90 * k_nyq)
    k_valid = (k_norm > 1.0 / (grid.L_omega + 1e-8)) & (k_norm <= k_hi) & grid.unique_mask
    n_modes = int(np.sum(k_valid))
    real_valid = grid.real_mask[k_valid]
    P_null = np.zeros_like(grid.k2)
    for p_i in range(n_half):
        P_null += np.abs(rfftn(grid.spread_1d(Z_p1[:, p_i]))) ** 2
        P_null += np.abs(rfftn(grid.spread_1d(Z_p2[:, p_i]))) ** 2
    P_null /= (2.0 * n_half)
    k_bins = np.linspace(0.0, min(0.5 / grid.h0, k_nyq), 40)
    P_rad = np.full_like(grid.k2, float(np.median(P_null[k_valid])) if np.any(k_valid) else 1.0)
    for bi in range(len(k_bins) - 1):
        mb = (k_norm >= k_bins[bi]) & (k_norm < k_bins[bi + 1])
        if np.any(mb):
            P_rad[mb] = float(np.mean(P_null[mb]))
    P_rad = np.maximum(P_rad, 1e-12)

    n_comp = 2 * len(lams) + 1
    P_all = np.ones((n_comp, G), dtype=np.float64)
    p_glob_min = np.ones(G, dtype=np.float64)
    p_gkf_min = np.ones(G, dtype=np.float64)
    p_whit_arr = np.ones(G, dtype=np.float64)

    for g0 in range(0, G, batch_genes):
        g1 = min(G, g0 + batch_genes)
        Xb = X[:, g0:g1].toarray().astype(np.float64) if sp.issparse(X) else np.asarray(X[:, g0:g1], dtype=np.float64)
        gb = g1 - g0
        if state_basis is not None:
            Rb, _ = gcv_ridge_residual(state_basis, Xb)
        else:
            Rb = Xb - Xb.mean(axis=0, keepdims=True)
        sd = np.std(Rb, axis=0, keepdims=True)
        valid_col = (sd.ravel() > 1e-8) & np.all(np.isfinite(Rb), axis=0)
        Rb = np.where(valid_col[None, :], Rb / np.maximum(sd, 1e-8), 0.0)

        kappa4 = np.where(valid_col, np.maximum(0.0, np.mean(Rb ** 4, axis=0) - 3.0), 0.0)

        R_int = np.zeros_like(Rb)
        for j in range(gb):
            if valid_col[j]:
                rk = rankdata(Rb[:, j])
                ri = norm.ppf((rk - 0.375) / (N + 0.25))
                ri = (ri - float(np.mean(ri))) / max(float(np.std(ri)), 1.0)
                R_int[:, j] = ri

        GR = [dec.solve_resolvent(Rb, float(l)) for l in lams]
        GR_i = [dec.solve_resolvent(R_int, float(l)) for l in lams]

        for m_i in range(len(lams)):
            meta = band_meta[m_i]
            if m_i + 1 < len(lams):
                BR = GR[m_i] - GR[m_i + 1]
                Bi = GR_i[m_i] - GR_i[m_i + 1]
            else:
                BR = GR[m_i] - GR[m_i].mean(axis=0, keepdims=True)
                Bi = GR_i[m_i] - GR_i[m_i].mean(axis=0, keepdims=True)

            Q = np.sum(BR ** 2, axis=0)
            pg = np.array([
                # Satterthwaite variance is 2*tr2_eff -> 2*tr(A^2) + kappa4*sum(A_ii^2)
                satterthwaite_chi2_pvalue(Q[j], meta["tr1"], meta["tr2"] + 0.5 * kappa4[j] * meta["sum_Aii2"])
                if valid_col[j] else 1.0
                for j in range(gb)
            ])
            Ze = Bi / meta["sig_eff"][:, None]
            zmax = np.max(np.abs(Ze), axis=0)
            pk = np.array([
                gkf_exact_metric_pvalue(zmax[j], meta["L_top"], dec.area, dec.perim, ndim=ndim) if valid_col[j] else 1.0
                for j in range(gb)
            ])
            P_all[2 * m_i, g0:g1] = pg
            P_all[2 * m_i + 1, g0:g1] = pk
            p_glob_min[g0:g1] = np.minimum(p_glob_min[g0:g1], pg)
            p_gkf_min[g0:g1] = np.minimum(p_gkf_min[g0:g1], pk)

        for j in range(gb):
            if valid_col[j] and n_modes > 0:
                Sg = (np.abs(rfftn(grid.spread_1d(R_int[:, j]))) ** 2) / P_rad
                sg_v = Sg[k_valid]
                p_modes = np.where(
                    real_valid,
                    2.0 * norm.sf(np.sqrt(np.maximum(sg_v, 0.0))),
                    np.exp(-sg_v),
                )
                p_min = float(np.clip(np.min(p_modes), 1e-300, 1.0 - 1e-12))
                pw = float(np.clip(-np.expm1(n_modes * np.log1p(-p_min)), 1e-300, 1.0 - 1e-4))
                P_all[-1, g0 + j] = pw
                p_whit_arr[g0 + j] = pw

    pvals = acat_combine(P_all, axis=0)
    qvals = bh_fdr(pvals)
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
    return SVGResult(table=table, pvals=pvals, qvals=qvals, scores=scores, categories=cats)
