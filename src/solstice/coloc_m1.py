"""M1: Exposure-annihilated, transcriptome-partialized specific colocalization.

Computes leave-two-out precision-whitened spatial colocalization scores and
composite REML calibrated p-values. The same precision is computed via a
small gene-space Cholesky, a small cell-space Cholesky, or a matrix-free
iterative solve. The gene-space computation has an exact operator diagonal;
the cell-space computation is exact at contact distance. Other diagonals
use 32 canonical-order Rademacher probes.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

from .canonical import acat_combine, bh_fdr, is_raw_integer_counts, recover_exact_counts as _canonical_recover_counts
from .canonical import canonical_cell_order
from .geometry import SpatialComplex


def _coalesced(X):
    """Use the value at each coordinate, not its individual summands.

    Combine repeated entries before count recovery, rounding or scaling.
    Borrow ordinary compressed matrices and never rewrite caller storage.
    """
    if sp.issparse(X):
        if X.format not in ("csr", "csc"):
            X = X.tocsr()
        if not X.has_canonical_format:
            X = X.copy()
            X.sum_duplicates()
    return X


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
    X = _coalesced(X)
    if is_raw_integer_counts(X):
        Xc = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.rint(np.asarray(X)).astype(np.float32))
        if Xc.nnz == 0:
            return None, "empty"
        tag = "raw_int" if np.issubdtype(X.dtype, np.integer) else "raw_float_int"
        if Xc.dtype != np.float32:
            Xc = sp.csr_matrix((np.rint(Xc.data).astype(np.float32), Xc.indices.copy(), Xc.indptr.copy()), shape=Xc.shape)
        # Explicit zeros need no pruning; Xc may be the caller’s own CSR.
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


# A CPU/GPU workspace tile holds 16 MiB of double-precision values. This
# controls memory traffic only; every column participates in every solve.
_PANEL = 2 ** 21


def _projected_norms(X, d_inv: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Squared norms before and after removing the unit vector q.

    Sparse norm differences cost O(nnz). If subtraction loses even the
    leading bit, use the centered vectors themselves, as for dense input.
    The two evaluations agree algebraically, including zero-exposure rows.
    """
    n, g = X.shape
    if sp.issparse(X):
        # Bound scratch by stored entries, not by matrix dimensions. Slice
        # before casting or squaring: neither temporary covers all of X.
        X = X.tocsr()
        ends = np.searchsorted(X.indptr, np.arange(_PANEL, X.nnz, _PANEL))
        cuts = np.r_[0, np.unique(ends), n]
        raw, mean = np.zeros((2, g))
        for i, j in zip(cuts[:-1], cuts[1:]):
            Z = X[i:j].astype(np.float64, copy=False)
            Z.sum_duplicates()
            mean += Z.T @ (d_inv[i:j] * q[i:j])
            np.square(Z.data, out=Z.data)
            raw += Z.T @ (d_inv[i:j] ** 2)
        removed = mean ** 2
        val = raw - removed
        columns = np.flatnonzero(removed > val)
        if len(columns):
            # Visit each row once, even if every gene needs centering.
            val[columns] = 0.
            height = max(1, _PANEL // len(columns))
            for start, end in zip(cuts[:-1], cuts[1:]):
                for i in range(start, end, height):
                    rows = slice(i, min(i + height, end))
                    Y = X[rows, columns].astype(np.float64, copy=False).toarray()
                    Y *= d_inv[rows, None]
                    Y -= np.outer(q[rows], mean[columns])
                    val[columns] += np.einsum("ij,ij->j", Y, Y)
        return raw, val

    raw, val = np.empty(g), np.empty(g)
    width = max(1, _PANEL // n)
    for j in range(0, g, width):
        cols = slice(j, j + width)
        Y = np.asarray(X[:, cols], dtype=np.float64) * d_inv[:, None]
        raw[cols] = np.einsum("ij,ij->j", Y, Y)
        Y -= np.outer(q, q @ Y)
        val[cols] = np.einsum("ij,ij->j", Y, Y)
    return raw, val


def _background_precision(
    X: np.ndarray | sp.spmatrix,
    d_inv: np.ndarray,
    inv_cn: np.ndarray,
    q: np.ndarray,
    v: float,
) -> np.ndarray:
    """v (v I + A A.T)^-1 for A = (I - q q.T) diag(d_inv) X diag(inv_cn).

    Only the lower triangle is needed up through inversion. Sparse products
    cost the sum of squared column occupancies. Pack frequently occupied
    columns into BLAS panels instead of scattering quadratic numbers of
    updates, and give disjoint row panels of the sparse product to workers.
    Both parts accumulate the very same outer products in double precision.
    """
    from scipy.linalg.blas import dger, dsymv, dsyr2, dsyrk
    from scipy.linalg.lapack import dpotrf, dpotri
    from .solver import share_out

    n = X.shape[0]
    gram = np.zeros((n, n), dtype=np.float64, order="F")
    active = np.flatnonzero(inv_cn)
    if sp.issparse(X):
        X = _coalesced(X).tocsc()
        # One scattered double can touch an entire 64-byte line. Count at
        # least one cell per stored entry, and at least its share of the
        # exposure mass. For a sparse column x with support S, Cauchy gives
        # (q.T x)^2 <= ||x||^2 sum(q[S]^2), so even in highly uneven tissue
        # the sparse part cannot lose most of its norm under projection.
        cost = np.maximum(1.0, n * (q * q))
        nonempty = np.flatnonzero(np.diff(X.indptr))
        occupancy = np.zeros(X.shape[1], dtype=np.float64)
        occupancy[nonempty] = np.add.reduceat(cost[X.indices], X.indptr[nonempty])
        pack = occupancy[active] * (64 // gram.itemsize) >= n
        rare, active = active[~pack], active[pack]
        if len(rare):
            subset = X[:, rare].astype(np.float64, copy=False)
            subset.data *= d_inv[subset.indices]
            subset.data *= np.repeat(inv_cn[rare], np.diff(subset.indptr))
            rows = subset.tocsr()
            del subset
            # Reuse each sparse block on both sides of the product. A
            # worker owns a square tile, not a copy of a matrix prefix.
            tiles = [slice(j, j + 256) for j in range(0, n, 256)]
            left = [rows[s] for s in tiles]
            del rows
            right = [block.T.tocsr() for block in left]

            def triangle(ij: tuple[int, int]) -> None:
                i, j = ij
                gram[tiles[i], tiles[j]] = (left[i] @ right[j]).toarray()

            share_out(triangle, [(i, j) for i in range(len(tiles)) for j in range(i + 1)])
            del left, right
            # The projected sparse Gram is a symmetric rank-two update.
            r = dsymv(1.0, gram, q, lower=1)
            r -= (0.5 * (q @ r)) * q
            gram = dsyr2(-1.0, r, q, a=gram, lower=1, overwrite_a=1)

    for j in range(0, len(active), 1024):
        indices = active[j : j + 1024]
        panel = X[:, indices]
        if sp.issparse(panel):
            panel = panel.astype(np.float64, copy=False).toarray(order="F")
        else:
            panel = np.array(panel, copy=True, dtype=np.float64, order="F")
        panel *= d_inv[:, None]
        # Center before normalizing: a nearly constant column may have a
        # tiny residual even when its raw squared norm is enormous.
        panel = dger(-1.0, q, q @ panel, a=panel, overwrite_a=1)
        # Reorthogonalization removes roundoff amplified by division by a
        # small residual norm. The exposure projector is idempotent.
        panel = dger(-1.0, q, q @ panel, a=panel, overwrite_a=1)
        panel *= inv_cn[indices]
        gram = dsyrk(1.0, panel, beta=1.0, c=gram, lower=1, overwrite_c=1)

    gram[np.diag_indices(n)] += v
    triangular, info = dpotrf(gram, lower=1, overwrite_a=1, clean=0)
    if info != 0:
        raise np.linalg.LinAlgError(f"Background Cholesky factorization failed ({info})")
    p, info = dpotri(triangular, lower=1, overwrite_c=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"Background precision inversion failed ({info})")
    p *= v
    for j in range(n):
        p[:j, j] = p[j, :j]
    return p


def _contact_diagonal(P: np.ndarray, kernel: sp.csr_matrix, q: np.ndarray, a: np.ndarray) -> np.ndarray:
    """diag(P W P), with W the zero-diagonal exposure-corrected contact kernel."""
    rows = P.T  # symmetric; take contiguous rows
    diagonal = -2.0 * (rows @ q) * (rows @ a)
    diagonal += np.einsum("ij,ij,j->i", rows, rows, 2.0 * q * a)
    for j in range(0, len(q), 256):
        panel = slice(j, j + 256)
        diagonal[panel] += np.einsum("ij,ji->i", rows[panel], kernel @ rows[panel].T)
    return diagonal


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
    Uses exact G x G Cholesky (<= 512 bg genes), exact N x N dual Cholesky (N <= 5,000), or matrix-free Block-CG (N > 5,000).
    """
    N, G = X.shape
    p_arr = np.asarray(pair_indices, dtype=np.int64)
    n_p = len(p_arr)
    if n_p == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, {"mode": "empty"}

    X = _coalesced(X)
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

    raw_n2, val_n2 = _projected_norms(Xw, d_inv, q)
    if not np.isfinite(val_n2).all():
        raise ValueError("Expression and exposure must have finite projected norms.")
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
        M_ep = Xw[:, u_genes].toarray().astype(np.float64)
    else:
        M_ep = np.asarray(Xw[:, u_genes], dtype=np.float64)
    M_ep *= d_inv[:, None]
    M_ep -= np.outer(q, q @ M_ep)
    R_ep = M_ep * inv_cn[u_genes][None, :]
    del M_ep

    # No gene rank truncation: evaluate P = v (v I + A A.T)^-1 directly
    # when a small factor fits in memory, and by conjugate gradients otherwise.
    inv_cn_bg2 = inv_cn_bg * inv_cn_bg
    use_exact_gram = (n_val_bg <= 512)
    use_exact_dual_n = (not use_exact_gram) and (N <= 5_000)
    U_ex = None
    P_ex = None
    Z_pr = None
    Q_pr = None
    if use_exact_gram:
        bg_cols = np.flatnonzero(inv_cn_bg > 0.0)
        if is_sp:
            A_bg = Xw[:, bg_cols].toarray().astype(np.float64)
        else:
            A_bg = np.asarray(Xw[:, bg_cols], dtype=np.float64).copy()
        A_bg *= d_inv[:, None]
        A_bg -= np.outer(q, q @ A_bg)
        A_bg *= inv_cn_bg[bg_cols][None, :]
        G_m = A_bg.T @ A_bg
        G_m = 0.5 * (G_m + G_m.T)
        G_m[np.diag_indices_from(G_m)] += v
        L_g = np.linalg.cholesky(G_m)
        from scipy.linalg import solve_triangular as _st_m1
        U_ex = _st_m1(L_g, A_bg.T, lower=True, check_finite=False).T  # (N, n_val_bg)
        del A_bg, G_m, L_g

        def apply_P(B_in: np.ndarray, tol_cg: float = 1e-7, max_it: int = 80) -> np.ndarray:
            B2 = B_in[:, None] if B_in.ndim == 1 else np.asarray(B_in, dtype=np.float64)
            out_P = B2 - U_ex @ (U_ex.T @ B2)
            return out_P[:, 0] if B_in.ndim == 1 else out_P
    elif use_exact_dual_n:
        P_ex = _background_precision(Xw, d_inv, inv_cn_bg, q, v)

        def apply_P(B_in: np.ndarray, tol_cg: float = 1e-7, max_it: int = 80) -> np.ndarray:
            B2 = B_in[:, None] if B_in.ndim == 1 else np.asarray(B_in, dtype=np.float64)
            out_P = P_ex @ B2
            return out_P[:, 0] if B_in.ndim == 1 else out_P

        # The contact diagonal is exact. Probe the longer-range operators.
        n_probes = 32
        ord_pr = canonical_cell_order(dec.coords, dec.sample_codes)
        rng_pr = np.random.default_rng(int(seed) + 271828)
        Z_ord = rng_pr.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(N, n_probes))
        Z_pr = np.empty_like(Z_ord)
        Z_pr[ord_pr] = Z_ord
        del Z_ord
        Q_pr = P_ex @ Z_pr
    else:
        if is_sp:
            def apply_AAt(Z: np.ndarray) -> np.ndarray:
                Uc = Z - np.outer(q, q @ Z)
                Zt = np.asarray(Xw.T @ (Uc * d_inv[:, None]), dtype=np.float64) * inv_cn_bg2[:, None]
                Y_out = np.asarray(Xw @ Zt, dtype=np.float64) * d_inv[:, None]
                return Y_out - np.outer(q, q @ Y_out)
        else:
            r_blk_cg = max(1024, min(16384, int(2.5e7 // max(G, 1))))
            def apply_AAt(Z: np.ndarray) -> np.ndarray:
                Uc = Z - np.outer(q, q @ Z)
                Zt = np.zeros((G, Z.shape[1]), dtype=np.float64)
                for r0 in range(0, N, r_blk_cg):
                    r1 = min(N, r0 + r_blk_cg)
                    Zt += np.asarray(Xw[r0:r1], dtype=np.float64).T @ (Uc[r0:r1] * d_inv[r0:r1, None])
                Zt *= inv_cn_bg2[:, None]
                Y_out = np.empty((N, Z.shape[1]), dtype=np.float64)
                for r0 in range(0, N, r_blk_cg):
                    r1 = min(N, r0 + r_blk_cg)
                    Y_out[r0:r1] = (np.asarray(Xw[r0:r1], dtype=np.float64) @ Zt) * d_inv[r0:r1, None]
                return Y_out - np.outer(q, q @ Y_out)

        def apply_P(B_in: np.ndarray, tol_cg: float = 1e-7, max_it: int = 80) -> np.ndarray:
            """Exact matrix-free P @ B = v * (v I + A A^T)^{-1} B via chunked vectorized Conjugate Gradient."""
            B2 = B_in[:, None] if B_in.ndim == 1 else np.asarray(B_in, dtype=np.float64)
            out_P = np.empty_like(B2, dtype=np.float64)
            c_blk = max(16, min(64, int(4.0e6 // max(N, 1))))
            for c0 in range(0, B2.shape[1], c_blk):
                c1 = min(B2.shape[1], c0 + c_blk)
                Bc = B2[:, c0:c1]
                qtB = q @ Bc
                B_perp = Bc - np.outer(q, qtB)
                bn = np.maximum(np.sqrt(np.sum(B_perp * B_perp, axis=0)), 1e-30)
                Xc = np.zeros_like(B_perp)
                Rc = B_perp.copy()
                Pc = Rc.copy()
                rs_old = np.sum(Rc * Rc, axis=0)
                converged = False
                for _ in range(max_it):
                    if float(np.max(np.sqrt(rs_old) / bn)) < tol_cg:
                        converged = True
                        break
                    AP = v * Pc + apply_AAt(Pc)
                    al = rs_old / np.maximum(np.sum(Pc * AP, axis=0), 1e-30)
                    Xc += Pc * al[None, :]
                    Rc -= AP * al[None, :]
                    rs_new = np.sum(Rc * Rc, axis=0)
                    Pc = Rc + Pc * (rs_new / np.maximum(rs_old, 1e-30))[None, :]
                    rs_old = rs_new
                if not converged and float(np.max(np.sqrt(rs_old) / bn)) >= tol_cg:
                    import warnings as _w_cg
                    _w_cg.warn(
                        f"coloc_m1 Block-CG did not reach tol={tol_cg} in {max_it} steps "
                        f"(max_rel_res={float(np.max(np.sqrt(rs_old) / bn)):.2e})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                out_P[:, c0:c1] = v * Xc + np.outer(q, qtB)
            return out_P[:, 0] if B_in.ndim == 1 else out_P

        n_probes = 32
        ord_pr = canonical_cell_order(dec.coords, dec.sample_codes)
        rng_pr = np.random.default_rng(int(seed) + 271828)
        Z_ord = rng_pr.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(N, n_probes))
        Z_pr = np.empty_like(Z_ord)
        Z_pr[ord_pr] = Z_ord
        del Z_ord
        Q_pr = apply_P(Z_pr, tol_cg=1e-4)

    Q_ep = apply_P(R_ep)  # exact P @ R_ep (N, n_u)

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

    d1 = 1.0 + np.asarray(dec.G0.sum(axis=0), dtype=np.float64).ravel()
    isq_d1 = 1.0 / np.sqrt(np.maximum(d1, 1e-12))
    if np.allclose(q, q[0], rtol=1e-12, atol=1e-14):
        W_coloc = W_pure_geo
    else:
        W_coloc = np.hstack([W_pure_geo, q[:, None]])
    reml_engine._w_fact_cache.clear()
    ep_sd = np.std(R_ep, axis=0)
    R_ep_n = np.where(ep_sd[None, :] > 1e-12, R_ep / np.maximum(ep_sd[None, :], 1e-12), 0.0)
    n_s = len(op_list)
    p_scales = np.ones((n_p, n_s), dtype=np.float64)
    pred_scales = np.zeros((n_p, n_s), dtype=np.float64)
    # Two directions, each with an instrument, target, residual and product.
    # Bound their aggregate storage, not just one of the eight columns.
    p_chunk = max(1, min(64, _PANEL // (8 * N)))

    for si, K_fn in enumerate(op_list):
        a_off = exposure_annihilator(q, K_fn(q[:, None]).ravel(), anchor=q_anchor)
        c_off = 2.0 * q * a_off

        def W_op(X_in: np.ndarray) -> np.ndarray:
            X2 = X_in[:, None] if X_in.ndim == 1 else X_in
            return K_fn(X2) + c_off[:, None] * X2 - np.outer(a_off, q @ X2) - np.outer(q, a_off @ X2)

        if use_exact_gram:
            # Exact diag((I - U_ex U_ex^T) W (I - U_ex U_ex^T)) with diag(W) = 0 -> 1e-15 zero-noise!
            r_ex = U_ex.shape[1]
            diag_base = np.zeros(N, dtype=np.float64)
            UtB = np.empty((r_ex, r_ex), dtype=np.float64)
            for c0 in range(0, r_ex, 24):
                c1 = min(r_ex, c0 + 24)
                WUc = W_op(U_ex[:, c0:c1])
                diag_base -= 2.0 * np.sum(U_ex[:, c0:c1] * WUc, axis=1)
                UtB[:, c0:c1] = U_ex.T @ WUc
            for c0 in range(0, r_ex, 24):
                c1 = min(r_ex, c0 + 24)
                diag_base += np.sum(U_ex[:, c0:c1] * (U_ex @ UtB[c0:c1, :].T), axis=1)
            del UtB
        elif use_exact_dual_n and si == 0:
            diag_base = _contact_diagonal(P_ex, K0, q, a_off)
        else:
            # Reuse the same projected probes across scales.
            PWQ_pr = apply_P(W_op(Q_pr), tol_cg=1e-4)
            diag_base = np.mean(Z_pr * PWQ_pr, axis=1)
            del PWQ_pr

        Zq_ep = apply_P(W_op(Q_ep))  # exact P W P R_ep (N, n_u)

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
                Q = Q_ep[:, [i, j]]
                Zq = Zq_ep[:, [i, j]]
                # Only downdate endpoints actually present in background A_bg (honors bg_mask cleanly!)
                bg_loc = [c_idx for c_idx, g_idx in ((0, u_genes[i]), (1, u_genes[j])) if inv_cn_bg[g_idx] > 0.0]
                if len(bg_loc) == 0:
                    diag_del = diag_base
                    raw = Zq
                else:
                    Y_b = Y[:, bg_loc]
                    Q_b = Q[:, bg_loc]
                    Zq_b = Zq[:, bg_loc]
                    nb = len(bg_loc)
                    Sb = v * np.eye(nb) - Y_b.T @ Q_b
                    Sb = 0.5 * (Sb + Sb.T)
                    evb, evecb = np.linalg.eigh(Sb)
                    Mb = (evecb * (1.0 / np.maximum(evb, 1e-4 * v))[None, :]) @ evecb.T
                    Vb = Q_b @ Mb
                    Cb = 0.5 * (Y_b.T @ Zq_b + Zq_b.T @ Y_b)
                    diag_del = diag_base + np.sum(Vb * (2.0 * Zq_b + Vb @ Cb), axis=1)
                    gb = Mb @ (Q_b.T @ Y)
                    raw = Zq + Zq_b @ gb + Vb @ (Y_b.T @ Zq + Cb @ gb)
                ak = exposure_annihilator(q, -diag_del * q, anchor=q_anchor)
                bk = 2.0 * q * ak - diag_del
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
            del S1, S1w, S2m, S2w, AS1, AS2
            v_lb = np.maximum.reduce([v_hw, v_1h, np.full(nc, 1e-30)])
            p_lb = norm.sf(sc_c / np.sqrt(v_lb))
            p_scales[k0:k1, si] = p_lb

            # Both directions are separate, column-matched regressions.
            # There is no p-value screen: every positive score is refined.
            nl, nr = np.std(Lc, axis=0), np.std(Rc, axis=0)
            pos = np.flatnonzero((sc_c > 0.0) & (nl > 1e-12) & (nr > 1e-12))
            if len(pos):
                instruments = np.hstack([Lc[:, pos] / nl[pos], Rc[:, pos] / nr[pos]])
                targets = R_ep_n[:, np.r_[p_j_sl[pos], p_i_sl[pos]]]
                _, _, pp, _ = reml_engine.test_batch(instruments, targets, W_reml=W_coloc, include_z_in_reml=True)
                del instruments, targets
                p_scales[k0 + pos, si] = np.maximum(p_lb[pos], np.maximum(pp[:len(pos)], pp[len(pos):]))

        del Zq_ep

    reml_engine._w_fact_cache.clear()
    with np.errstate(divide="ignore", invalid="ignore"):
        p_comb = np.array([float(acat_combine(np.clip(p_scales[k], 1e-300, 0.99))) for k in range(n_p)], dtype=np.float64)
    q_comb = bh_fdr(p_comb)
    pred_best = np.max(pred_scales, axis=1)
    return pred_best, p_comb, q_comb, {"mode": rec_mode, "rank": n_val_bg, "v": v, "n_scales": n_s, "is_count": is_count}
