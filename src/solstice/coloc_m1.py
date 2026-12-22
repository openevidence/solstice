"""Matrix-free leave-two-out whole-transcriptome precision co-enrichment (M1).

Implements the exact pair-excluded covariance-whitened off-diagonal operator
with exposure-null projection in O(N * r + nnz * r) time and O(N * r) memory
(zero N x N Gram matrices, zero dense Laplacian eigendecomposition):

1. Strict IEEE-754 verified raw-count recovery (raw integers, linear row-scaled
   CP10k/CPM/median counts, and log1p / log2 / log10 transforms thereof, delegating to
   solstice.canonical.recover_exact_counts). Binary 0/1, negative, and non-integer
   continuous inputs fall back cleanly to unit exposure.
2. Exposure-orthogonal unit-energy residual operator A = P_q diag(e^{-1/2}) X D^{-1},
   with q = sqrt(e) / ||sqrt(e)|| and field-unit regularization v = 1 + (m - 1) / dof
   (flat under 0.5x/2x scaling; does not vanish as N grows on small panels).
3. Matrix-free randomized HMT-SVD (rank r, row-permutation-invariant gene-space
   sketch) with exact isotropic-tail energy correction and exact 2x2 Woodbury
   deletion of each tested pair's columns: P_{-2} = P + U M U^T.
4. Exact symmetric zero-diagonal spatial kernels across scales: symmetrized
   1-hop contact K_0 = (G_0 + G_0^T) / 2 plus 3-fold cross-fitted symmetric
   paracrine resolvents K_lam^{cf} = (3/2) sum_f P_f R_lam (I - P_f) (exact
   zero diagonal without Hutchinson noise), projected onto symmetric
   zero-diagonal exposure-null matrices via the exact O(N) Frobenius annihilator.
5. Exact role-swap-symmetric p-value calibration via max(p_left, p_right) using
   the lower bound of EHW, 1-hop sandwich, and SOLSTICE's composite Harville-
   Woodbury SPDE-DEC + V_spec REML engine (zero N x N eigenbasis).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

from .canonical import acat_combine, bh_fdr, is_raw_integer_counts, recover_exact_counts as _canonical_recover_counts
from .geometry import SpatialComplex


def recover_exact_counts(X: np.ndarray | sp.spmatrix) -> tuple[sp.csr_matrix | None, str]:
    """Low-memory wrapper delegating verified count recovery to solstice.canonical.recover_exact_counts.

    Handles raw integer counts (max >= 2), linear row-scaled counts (CP10k/CPM/median),
    and log1p / log2 / log10 transforms using exact dtype-bounded continued-fraction
    recovery. Probes a 512-row prefix first on large matrices to avoid unnecessary
    copies on continuous, negative, or binary 0/1 inputs.
    """
    N, G = X.shape
    if N == 0 or G == 0:
        return None, "empty"
    if is_raw_integer_counts(X):
        Xc = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.rint(np.asarray(X)).astype(np.float32))
        if Xc.nnz == 0:
            return None, "empty"
        tag = "raw_int" if np.issubdtype(X.dtype, np.integer) else "raw_float_int"
        if Xc.dtype != np.float32:
            Xc = sp.csr_matrix((np.rint(Xc.data).astype(np.float32), Xc.indices.copy(), Xc.indptr.copy()), shape=Xc.shape)
        Xc.eliminate_zeros()
        return Xc, tag
    # Fast prefix guard (512 rows) against negative, non-finite, or binary 0/1 matrices
    n_pr = min(N, 512)
    Xp = X[:n_pr]
    vp = Xp.data if sp.issparse(Xp) else np.asarray(Xp).ravel()
    if vp.size > 0:
        if not np.all(np.isfinite(vp)) or float(np.min(vp)) < 0.0:
            return None, "neg_or_nonfinite"
        vmax_p = float(np.max(vp))
        if vmax_p < 1.0 + 1e-6 and np.all((vp <= 1e-6) | (np.abs(vp - 1.0) <= 1e-6)):
            return None, "binary_or_constant"
    for lb, tag in ((None, "rec_ln"), (2.0, "rec_log2"), (10.0, "rec_log10")):
        if N > n_pr and vp.size > 0:
            cp_r, _ = _canonical_recover_counts(Xp, log_base=lb)
            if cp_r is None:
                continue
        c_rec, info = _canonical_recover_counts(X, log_base=lb)
        if c_rec is not None:
            mode = "rec_lin" if info.get("mode") == "linear" else tag
            return c_rec, mode
    return None, "unrecoverable"


def exposure_annihilator(q: np.ndarray, b: np.ndarray, anchor: int | None = None) -> np.ndarray:
    """Solve (I - 2 diag(q^2) + q q^T) a = b in O(N), stably even for a half-depth outlier."""
    p = int(np.argmax(q)) if anchor is None else int(anchor)
    d = 1.0 - 2.0 * q * q
    # Handle near-uniform q stably (when 2 q_p^2 ~ 1, d_p ~ 0 -> exact 2x2 Schur pivot handles it)
    mask = np.ones(len(q), dtype=bool)
    mask[p] = False
    dm = d[mask]
    qm = q[mask]
    bm = b[mask]
    # Guard against 2-spot degenerate exposure where d_m == 0
    inv_dm = np.where(np.abs(dm) > 1e-14, 1.0 / np.where(np.abs(dm) > 1e-14, dm, 1.0), 0.0)
    M = np.array([[d[p], q[p]], [-q[p], 1.0 + float(np.sum((qm * qm) * inv_dm))]], dtype=np.float64)
    rhs = np.array([b[p], float(np.dot(qm, bm * inv_dm))], dtype=np.float64)
    ap, c = np.linalg.solve(M, rhs)
    a = np.empty_like(q, dtype=np.float64)
    a[p] = ap
    a[mask] = (bm - qm * c) * inv_dm
    return a


def _hmt_svd_exposure(
    N: int,
    G: int,
    mm,
    rmm,
    k: int,
    seed: int = 0,
    n_iter: int = 5,
    ord_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-permutation-invariant matrix-free top-k left singular vectors and values of A (N x G)."""
    k_eff = min(max(int(k), 1), N - 1, G)
    q_dim = min(k_eff + 16, N - 1, G)
    rng = np.random.default_rng(seed + 7919)
    # Gene-space sketch is inherently invariant to row permutations of A
    Omega = rng.standard_normal((G, q_dim))
    Q, _ = np.linalg.qr(mm(Omega), mode="reduced")
    del Omega
    for _ in range(n_iter):
        Qz, _ = np.linalg.qr(rmm(Q), mode="reduced")
        Q, _ = np.linalg.qr(mm(Qz), mode="reduced")
        del Qz
    B = rmm(Q).T  # (q_dim, G)
    Ub, sb, Vtb = np.linalg.svd(B, full_matrices=False)
    del B
    U = (Q @ Ub[:, :k_eff]).astype(np.float64, copy=False)
    s = sb[:k_eff].astype(np.float64, copy=False)
    V = Vtb[:k_eff, :].T.astype(np.float64, copy=True)
    # Canonicalize column signs by max-abs loading in gene space (row-perm invariant)
    for j in range(k_eff):
        if V[int(np.argmax(np.abs(V[:, j]))), j] < 0.0:
            U[:, j] *= -1.0
            V[:, j] *= -1.0
    return U, s, V


def compute_specific_coloc(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    pair_indices: np.ndarray,
    reml_engine,
    fold_ids: np.ndarray,
    W_pure_geo: np.ndarray,
    rank: int = 96,
    scale_mul: float = 1.0,
    max_paracrine_scales: int = 2,
    seed: int = 0,
    recover_counts: bool = True,
    bg_mask: np.ndarray | None = None,
    exposure_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Compute matrix-free M1 leave-two-out whitened off-diagonal co-enrichment across scales.

    Returns (spec_score, spec_p_val, spec_q_val, meta) of length len(pair_indices).
    Never allocates an N x N matrix or densifies a large sparse X.
    """
    N, G = X.shape
    p_arr = np.asarray(pair_indices, dtype=np.int64)
    n_p = len(p_arr)
    if n_p == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, {"mode": "empty"}

    if recover_counts:
        C_rec, rec_mode = recover_exact_counts(X)
    else:
        C_rec, rec_mode = None, "disabled"
    is_count = C_rec is not None
    Xw = C_rec if is_count else (X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=np.float64))
    is_sp = sp.issparse(Xw)

    if exposure_override is not None:
        e = np.asarray(exposure_override, dtype=np.float64).ravel()
        is_count = True
        rec_mode = f'{rec_mode}+e_override'
    elif is_count:
        e = np.asarray(Xw.sum(axis=1), dtype=np.float64).ravel()
        # Fallback if fewer than 3 spots have positive exposure
        if int(np.count_nonzero(e)) < 3:
            is_count = False
            rec_mode = "degenerate_e"
            Xw = X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=np.float64)
            is_sp = sp.issparse(Xw)
            e = np.ones(N, dtype=np.float64)
    else:
        e = np.ones(N, dtype=np.float64)

    pos_e = e > 0.0
    dof = max(int(np.sum(pos_e)) - 1, 1)
    e_sum = max(float(np.sum(e)), 1e-30)
    d_inv = np.where(pos_e, 1.0 / np.sqrt(np.maximum(e, 1e-30)), 0.0)
    q = np.sqrt(np.maximum(e, 0.0)) / np.sqrt(e_sum)
    # Deterministic row-shuffle-invariant anchor for exposure_annihilator
    q_anchor = int(np.argmax(q))
    if np.allclose(q, q[0], rtol=1e-12, atol=1e-14):
        # Uniform q: use canonical coordinate-order first spot
        q_anchor = int(np.lexsort(tuple(dec.coords[:, d] for d in range(dec.coords.shape[1] - 1, -1, -1)))[0])

    # Exact O(nnz) column norms ||P_q (d * x_j)||
    if is_sp:
        raw_n2 = np.asarray(Xw.power(2).T @ (d_inv * d_inv), dtype=np.float64).ravel()
        col_s = np.asarray(Xw.sum(axis=0), dtype=np.float64).ravel()
        val_n2 = raw_n2 - (col_s * col_s) / e_sum
        Xw_csc = Xw.tocsc()
    else:
        # Chunk over rows when N is large to keep RAM low
        raw_n2 = np.zeros(G, dtype=np.float64)
        qtY = np.zeros(G, dtype=np.float64)
        r_blk = max(1024, min(16384, int(2.5e7 // max(G, 1))))
        for r0 in range(0, N, r_blk):
            r1 = min(N, r0 + r_blk)
            Yb = np.asarray(Xw[r0:r1], dtype=np.float64) * d_inv[r0:r1, None]
            raw_n2 += np.sum(Yb * Yb, axis=0)
            qtY += q[r0:r1] @ Yb
        val_n2 = raw_n2 - qtY * qtY
        Xw_csc = None
    cnorm = np.sqrt(np.where(val_n2 > N * np.finfo(np.float64).eps * np.maximum(raw_n2, 1e-30), val_n2, 0.0))
    valid = cnorm > 0.0
    n_val = int(np.sum(valid))
    if n_val < 3 or N < 8:
        return np.zeros(n_p), np.ones(n_p), np.ones(n_p), {"mode": rec_mode, "skipped": "too_few_valid_genes"}
    inv_cn = np.where(valid, 1.0 / np.maximum(cnorm, 1e-30), 0.0)
    if bg_mask is not None:
        bgm = np.asarray(bg_mask, dtype=bool) & valid
        inv_cn_bg = np.where(bgm, inv_cn, 0.0)
        n_val_bg = int(np.sum(bgm))
        if n_val_bg < 1:
            return np.zeros(n_p), np.ones(n_p), np.ones(n_p), {'mode': rec_mode, 'skipped': 'empty_bg'}
        m_bg = n_val_bg
    else:
        inv_cn_bg = inv_cn
        n_val_bg = n_val
        m_bg = n_val - 2
    v = float(scale_mul) * (1.0 + (m_bg - 1.0) / float(dof))  # unit='field'

    # Unique endpoint unit residuals R_ep (N, n_u)
    u_genes, inv_map = np.unique(p_arr, return_inverse=True)
    pi, pj = inv_map.reshape(-1, 2).T
    if is_sp:
        M_ep = Xw_csc[:, u_genes].toarray().astype(np.float64)
        del Xw_csc
    else:
        M_ep = np.asarray(Xw[:, u_genes], dtype=np.float64)
    M_ep *= d_inv[:, None]
    M_ep -= np.outer(q, q @ M_ep)
    R_ep = M_ep * inv_cn[u_genes][None, :]
    del M_ep

    # Top-r matrix-free SVD of A = P_q diag(d) X diag(inv_cn)
    r_eff = min(int(rank), n_val_bg, dof - 1 if dof > 1 else 1)
    if is_sp:
        def mm(V):
            Vs = V * inv_cn_bg[:, None]
            Z = np.asarray(Xw @ Vs, dtype=np.float64) * d_inv[:, None]
            return Z - np.outer(q, q @ Z)

        def rmm(U):
            Uc = U - np.outer(q, q @ U)
            Z = Uc * d_inv[:, None]
            return np.asarray(Xw.T @ Z, dtype=np.float64) * inv_cn_bg[:, None]
    else:
        def mm(V):
            Vs = V * inv_cn_bg[:, None]
            Z = np.empty((N, V.shape[1]), dtype=np.float64)
            r_blk = max(1024, min(16384, int(2.5e7 // max(G, 1))))
            for r0 in range(0, N, r_blk):
                r1 = min(N, r0 + r_blk)
                Z[r0:r1] = (np.asarray(Xw[r0:r1], dtype=np.float64) @ Vs) * d_inv[r0:r1, None]
            return Z - np.outer(q, q @ Z)

        def rmm(U):
            Uc = U - np.outer(q, q @ U)
            out = np.zeros((G, U.shape[1]), dtype=np.float64)
            r_blk = max(1024, min(16384, int(2.5e7 // max(G, 1))))
            for r0 in range(0, N, r_blk):
                r1 = min(N, r0 + r_blk)
                Zb = Uc[r0:r1] * d_inv[r0:r1, None]
                out += np.asarray(Xw[r0:r1], dtype=np.float64).T @ Zb
            return out * inv_cn_bg[:, None]

    U_r, s_r, V_r = _hmt_svd_exposure(N, G, mm, rmm, k=r_eff, seed=seed, n_iter=5)
    V_ep = V_r[u_genes, :].copy()  # (n_u, r_eff)
    del C_rec, Xw, V_r
    s2 = s_r * s_r
    rem_d = max(dof - r_eff, 0)
    lam_tail = max(0.0, float(n_val_bg - np.sum(s2)) / rem_d) if rem_d > 0 else 0.0
    alpha = v / (v + lam_tail)
    w_r = (s2 - lam_tail) / (v + s2)
    # Note: for a vector y_r = U_r c strictly inside span(U_r), P y_r = U_r ((v / (v + s^2)) * c)!
    p_eig_r = v / (v + s2)

    def apply_P(Z: np.ndarray) -> np.ndarray:
        return alpha * (Z - U_r @ (w_r[:, None] * (U_r.T @ Z)))

    # Coefficients of A_r[:, u_genes] and P @ A_r[:, u_genes] in the U_r basis: (r_eff, n_u)
    Yr_coef = s_r[:, None] * V_ep.T
    Ur_coef = p_eig_r[:, None] * Yr_coef
    Q_ep = apply_P(R_ep)   # (N, n_u)
    del V_ep

    # Multi-scale exact-symmetric zero-diagonal spatial operators
    K0 = (0.5 * (dec.G0 + dec.G0.T)).tocsr()
    sqM = np.sqrt(np.maximum(dec.M_diag, 1e-30))
    isqM = 1.0 / sqM
    tol_res = 1e-3 if N >= 20_000 else 1e-4

    def make_cf_res(lam: float):
        def op(X_in: np.ndarray) -> np.ndarray:
            X2 = X_in[:, None] if X_in.ndim == 1 else X_in
            out = np.zeros_like(X2, dtype=np.float64)
            for c0 in range(0, X2.shape[1], 24):
                Xc = X2[:, c0 : c0 + 24]
                for fk in range(3):
                    mk = fold_ids == fk
                    if np.any(mk):
                        U = dec.solve_resolvent(np.where(mk[:, None], 0.0, Xc * isqM[:, None]), lam, tol=tol_res)
                        out[mk, c0 : c0 + 24] = sqM[mk, None] * U[mk]
            return 1.5 * out
        return op

    op_list = [lambda X_in: np.asarray(K0 @ X_in, dtype=np.float64)]
    for si in range(1, min(1 + max_paracrine_scales, len(dec.lams))):
        op_list.append(make_cf_res(float(dec.lams[si])))

    # 1-hop EHW weight + nuisance matrix for REML variance calibration
    d1 = 1.0 + np.asarray(dec.G0.sum(axis=0), dtype=np.float64).ravel()
    isq_d1 = 1.0 / np.sqrt(np.maximum(d1, 1e-12))
    # Include q in W_coloc alongside W_pure_geo (removes global polynomial/density gradient when estimating (ell, h2))
    if np.allclose(q, q[0], rtol=1e-12, atol=1e-14):
        W_coloc = W_pure_geo
    else:
        W_coloc = np.hstack([W_pure_geo, q[:, None]])
    # Pre-cache REML block subsamples for W_coloc (reused across all pairs and scales)
    reml_engine._w_fact_cache.clear()
    ep_sd = np.std(R_ep, axis=0)
    R_ep_n = np.where(ep_sd[None, :] > 1e-12, R_ep / np.maximum(ep_sd[None, :], 1e-12), 0.0)
    n_s = len(op_list)
    p_scales = np.ones((n_p, n_s), dtype=np.float64)
    pred_scales = np.zeros((n_p, n_s), dtype=np.float64)
    p_chunk = max(16, min(64, int(1.0e7 // max(N, 1))))

    for si, K_fn in enumerate(op_list):
        a_off = exposure_annihilator(q, K_fn(q[:, None]).ravel(), anchor=q_anchor)
        c_off = 2.0 * q * a_off

        def W_op(X_in: np.ndarray) -> np.ndarray:
            X2 = X_in[:, None] if X_in.ndim == 1 else X_in
            return K_fn(X2) + c_off[:, None] * X2 - np.outer(a_off, q @ X2) - np.outer(q, a_off @ X2)

        # Exact diag(P W P) and W @ Ur_ep computed in one chunked pass over U_r (zero extra W_op solves for Ur_ep!)
        diag_base = np.zeros(N, dtype=np.float64)
        UtB = np.empty((r_eff, r_eff), dtype=np.float64)
        WUr_ep = np.zeros((N, len(u_genes)), dtype=np.float64)
        for c0 in range(0, r_eff, 24):
            c1 = min(r_eff, c0 + 24)
            WUc = W_op(U_r[:, c0:c1])
            wc = w_r[None, c0:c1]
            diag_base -= 2.0 * np.sum((U_r[:, c0:c1] * wc) * WUc, axis=1)
            UtB[:, c0:c1] = (U_r.T @ WUc) * wc
            WUr_ep += WUc @ Ur_coef[c0:c1, :]
        for c0 in range(0, r_eff, 24):
            c1 = min(r_eff, c0 + 24)
            diag_base += np.sum((U_r[:, c0:c1] * w_r[None, c0:c1]) * (U_r @ UtB[c0:c1, :].T), axis=1)
        diag_base *= alpha * alpha

        Zr_ep = apply_P(WUr_ep)
        del WUr_ep
        Zq_ep = apply_P(W_op(Q_ep))  # (N, n_u)

        for k0 in range(0, n_p, p_chunk):
            k1 = min(n_p, k0 + p_chunk)
            nc = k1 - k0
            Lc = np.zeros((N, nc), dtype=np.float64)
            Rc = np.zeros((N, nc), dtype=np.float64)
            sc_c = np.zeros(nc, dtype=np.float64)
            for off, k in enumerate(range(k0, k1)):
                i, j = int(pi[k]), int(pj[k])
                if i == j or not (valid[u_genes[i]] and valid[u_genes[j]]):
                    continue
                Y = R_ep[:, [i, j]]
                Yr = U_r @ Yr_coef[:, [i, j]]
                Ur = U_r @ Ur_coef[:, [i, j]]
                Zr = Zr_ep[:, [i, j]]
                Zq = Zq_ep[:, [i, j]]
                # A_r A_r^T - Yr Yr^T is strictly PSD for every rank r -> v I - Yr^T P Yr is strictly SPD!
                S2 = v * np.eye(2) - Yr.T @ Ur
                S2 = 0.5 * (S2 + S2.T)
                ev2, evec2 = np.linalg.eigh(S2)
                M2 = (evec2 * (1.0 / np.maximum(ev2, 1e-4 * v))[None, :]) @ evec2.T
                V2 = Ur @ M2
                C2 = 0.5 * (Yr.T @ Zr + Zr.T @ Yr)  # exact Ur^T W Ur
                diag_del = diag_base + np.sum(V2 * (2.0 * Zr + V2 @ C2), axis=1)
                ak = exposure_annihilator(q, -diag_del * q, anchor=q_anchor)
                bk = 2.0 * q * ak - diag_del
                # (P + V2 Ur^T) W (P + V2 Ur^T) Y, using Ur^T W Q = Yr^T Zq and Yr^T Y = Ur^T ...
                g2 = M2 @ (Ur.T @ Y)
                raw = Zq + Zr @ g2 + V2 @ (Yr.T @ Zq + C2 @ g2)
                Bk = raw + bk[:, None] * Y - np.outer(q, ak @ Y) - np.outer(ak, q @ Y)
                lk, rk = Bk[:, 0], Bk[:, 1]
                Lc[:, off] = lk
                Rc[:, off] = rk
                sc = 0.5 * (float(np.dot(lk, Y[:, 1])) + float(np.dot(rk, Y[:, 0])))
                sc_c[off] = sc
                rms = np.sqrt(max(float(np.dot(lk, lk) * np.dot(rk, rk)), 1e-30))
                pred_scales[k, si] = sc / rms

            # Fast EHW + 1-hop baseline (gives exact monotone p in [0.5, 1) for sc <= 0 and lower bound for sc > 0)
            p_i_sl = pi[k0:k1]
            p_j_sl = pj[k0:k1]
            S1 = Lc * R_ep[:, p_j_sl]
            S2m = Rc * R_ep[:, p_i_sl]
            v_hw = np.maximum(np.sum(S1 * S1, axis=0), np.sum(S2m * S2m, axis=0))
            S1w = S1 * isq_d1[:, None]
            AS1 = S1w + dec.G0 @ S1w
            S2w = S2m * isq_d1[:, None]
            AS2 = S2w + dec.G0 @ S2w
            v_1h = np.maximum(np.sum(AS1 * AS1, axis=0), np.sum(AS2 * AS2, axis=0))
            v_lb = np.maximum.reduce([v_hw, v_1h, np.full(nc, 1e-30)])
            p_lb = norm.sf(sc_c / np.sqrt(v_lb))
            p_scales[k0:k1, si] = p_lb

            # Refine ALL positive-score pairs with exact B=3 composite REML (no screening threshold inversion!)
            for off in range(nc):
                if sc_c[off] <= 0.0:
                    continue
                k = k0 + off
                i, j = int(pi[k]), int(pj[k])
                lk, rk = Lc[:, off], Rc[:, off]
                nl, nr = float(np.std(lk)), float(np.std(rk))
                if nl <= 1e-12 or nr <= 1e-12:
                    continue
                _, _, pp1, _ = reml_engine.test_batch(
                    lk / nl, R_ep_n[:, j : j + 1], W_reml=W_coloc, include_z_in_reml=True,
                )
                _, _, pp2, _ = reml_engine.test_batch(
                    rk / nr, R_ep_n[:, i : i + 1], W_reml=W_coloc, include_z_in_reml=True,
                )
                p_scales[k, si] = max(float(p_lb[off]), float(pp1[0]), float(pp2[0]))

        del Zr_ep, Zq_ep

    reml_engine._w_fact_cache.clear()
    with np.errstate(divide="ignore", invalid="ignore"):
        p_comb = np.array([float(acat_combine(np.clip(p_scales[k], 1e-300, 0.99))) for k in range(n_p)], dtype=np.float64)
    q_comb = bh_fdr(p_comb)
    pred_best = np.max(pred_scales, axis=1)
    return pred_best, p_comb, q_comb, {"mode": rec_mode, "rank": r_eff, "v": v, "n_scales": n_s, "is_count": is_count}
