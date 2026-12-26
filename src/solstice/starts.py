"""
Deterministic, order- and row-permutation-invariant starts for Potts-MRF tied-GMM fitting.

A single stride subsample in spatial order depends on where the stride lands and can miss thin layers
or lock into a shallow basin. Instead, every cell contributes through two complementary full-data
representations built in canonical value order (zero RNG, zero dependence on spatial `order`, exact
translation and row-permutation invariance):

1. Feature-space PCA-bisection coreset: recursively splits the highest-SSE leaf along its canonical
   leading axis (parent-centered fused partition and scatter) into `m_target <= 512` leaves, seeding
   five outlier-safe dual-metric starts (Euclidean Ward, Euclidean/ridge-whitened PC1-quantile Lloyd,
   Lloyd-refined Ward, and soft-sphere leading-subspace Ward).
2. Spatial-graph coarsening + two-stage Ward/tied-GMM merge: maps cells smoothly onto the ridge-whitened
   soft sphere (absorbing isolated single-cell spikes into their spatial neighbors), coarsens `W_potts`
   via canonical star-collapse above 16,384 nodes and cost-gated disjoint mutual-nearest-neighbor Ward
   pairs below, cuts the single Ward dendrogram at two scale-free resolutions `K_sp in {2*K, 4*K}`,
   and merges unconstrained down to `K` under the exact ridge-regularized tied-GMM objective (resolving
   both spatially-disjoint matching layers such as L1+WM and multi-section cohorts).

All candidate starts pre-converge via exact-scatter prototype CEM, compete symmetrically to set the
Potts coupling `beta`, and undergo active-cluster-aware Hungarian deduplication before full-N EM.
"""
from __future__ import annotations

import heapq

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from .solver import share_out


def _blocks(n: int) -> list[slice]:
    """Cells in blocks, at least one."""
    return [slice(i, min(i + 50_000, n)) for i in range(0, max(n, 1), 50_000)]


def _top_pcs(S: np.ndarray, k: int = 1) -> np.ndarray:
    """Sign-canonicalized top-k eigenvectors of symmetric matrix S (1D vector when k == 1)."""
    _, V = np.linalg.eigh(0.5 * (S + S.T))
    V = V[:, -k:][:, ::-1].copy()
    flip = V[np.argmax(np.abs(V), axis=0), np.arange(k)] < 0.0
    V[:, flip] *= -1.0
    return V[:, 0] if k == 1 else V


def _ridge_cov(S: np.ndarray, reg_frac: float, eye_d: np.ndarray) -> np.ndarray:
    """Symmetrized ridge-regularized covariance with scale-safe Cholesky jitter."""
    S = 0.5 * (S + S.T)
    tr_avg = max(float(np.trace(S)) / max(len(S), 1), 1e-8)
    return (1.0 - reg_frac) * S + (reg_frac * tr_avg + 1e-10 * max(tr_avg, 1.0)) * eye_d


def _soft_sphere_bound(Xc: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Parameter-free weighted median soft-sphere bounding x / sqrt(||x||^2 + med^2)."""
    n2 = np.sum(Xc * Xc, axis=1)
    ord_n = np.argsort(n2, kind="stable")
    w_tot = max(float(w.sum()), 1e-30)
    med2 = float(n2[ord_n[min(int(np.searchsorted(np.cumsum(w[ord_n]) / w_tot, 0.5)), len(ord_n) - 1)]])
    return Xc / np.sqrt(n2 + max(med2, 1e-30 * max(float(n2.max()), 1e-30)))[:, None]


def _canonical_centroid_order(c_centered: np.ndarray, w: np.ndarray, scale: float) -> np.ndarray:
    """Canonical lexsort permutation over centered prototypes by normalized coordinates + mass."""
    d = c_centered.shape[1]
    c_norm = c_centered / max(scale, 1e-300)
    d_key = min(4, d)
    keys = [np.round(c_norm[:, j], 10) for j in range(d_key - 1, -1, -1)]
    if d > d_key:
        keys.insert(0, np.round(c_norm @ np.arange(1, d + 1, dtype=np.float64), 10))
    keys.append(w)
    return np.lexsort(keys)


def _canonical_value_order(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-permutation-, translation-, and spatial-order-independent deterministic ordering over feature rows."""
    N, d = X.shape
    blocks = _blocks(N)
    mm = share_out(lambda b: (X[b].min(axis=0), X[b].max(axis=0)), blocks)
    c0 = 0.5 * (np.min([p[0] for p in mm], axis=0) + np.max([p[1] for p in mm], axis=0))
    w1 = np.arange(1, d + 1, dtype=np.float64)
    w2 = 1.0 / (np.arange(1, d + 1, dtype=np.float64) + 0.37)

    def _keys(b: slice):
        xc = X[b] - c0[None, :]
        return xc @ w1, xc @ w2

    parts = share_out(_keys, blocks)
    k1 = np.concatenate([p[0] for p in parts])
    k2 = np.concatenate([p[1] for p in parts])
    idx = np.argsort(k1, kind="quicksort")
    k1_s = k1[idx]
    eq = k1_s[1:] == k1_s[:-1]
    if np.any(eq):
        edges = np.flatnonzero(np.diff(np.concatenate(([False], eq, [False]))))
        for a, b_end in zip(edges[0::2], edges[1::2]):
            sl = idx[a : b_end + 1]
            idx[a : b_end + 1] = sl[np.argsort(k2[sl], kind="stable")]
    return idx, c0


def _pca_bisect_coreset(
    X: np.ndarray,
    m_target: int,
    return_idx: bool = False,
):
    """Deterministic full-data PCA-bisection coreset (zero RNG, order-, core-count-, and translation-invariant).

    Compresses all N rows into m_actual <= m_target compact leaves in canonical value order,
    returning (n_m, c_m, leaf_id, mu_0, sum_xc2) [plus canonical idx when return_idx=True].
    """
    N, d = X.shape
    idx, c0 = _canonical_value_order(X)
    chunk = 16_384

    if N <= m_target:
        X_vo = X[idx].astype(np.float64, copy=True)
        mu_0 = c0 + (X_vo - c0[None, :]).mean(axis=0)
        Xc = X_vo - mu_0[None, :]
        S0 = Xc.T @ Xc
        S0 = 0.5 * (S0 + S0.T)
        leaf_id = np.empty(N, dtype=np.int64)
        leaf_id[idx] = np.arange(N, dtype=np.int64)
        out_sm = (np.ones(N, dtype=np.float64), X_vo, leaf_id, mu_0, S0)
        return (*out_sm, idx) if return_idx else out_sm

    spans_all = [(p, min(p + chunk, N)) for p in range(0, N, chunk)]

    def _root_stat(spn):
        Xb = X[idx[spn[0] : spn[1]]] - c0[None, :]
        return Xb.sum(axis=0), Xb.T @ Xb

    s_x0 = np.zeros(d, dtype=np.float64)
    s_xx0 = np.zeros((d, d), dtype=np.float64)
    for sx_b, sxx_b in share_out(_root_stat, spans_all):
        s_x0 += sx_b
        s_xx0 += sxx_b
    dm_0 = s_x0 / float(N)
    mu_0 = c0 + dm_0
    sum_xc2 = s_xx0 - float(N) * np.outer(dm_0, dm_0)
    sum_xc2 = 0.5 * (sum_xc2 + sum_xc2.T)
    sse0 = max(float(np.trace(sum_xc2)), 0.0)
    sse_tol = 1e-12 * max(sse0, 1e-30)
    v0 = None if sse0 <= 0.0 else _top_pcs(sum_xc2, 1)

    def _finish_node(cnt: int, mu_p: np.ndarray, s_x: np.ndarray, S_in: np.ndarray | None, s_xx: np.ndarray | None):
        dm = s_x / float(cnt)
        mu = mu_p + dm
        if cnt < 2:
            return 0.0, mu, None
        S = S_in if S_in is not None else (s_xx - float(cnt) * np.outer(dm, dm))
        S = 0.5 * (S + S.T)
        sse = max(float(np.trace(S)), 0.0)
        if sse <= sse_tol:
            return 0.0, mu, None
        return sse, mu, _top_pcs(S, 1)

    heap = [(-sse0, 0, 0, N, mu_0, v0)]
    finished: list[tuple[int, int, np.ndarray]] = []
    next_tie = 1

    while len(heap) + len(finished) < m_target and heap:
        neg_sse, _, start, end, mu, v = heapq.heappop(heap)
        if v is None or -neg_sse <= sse_tol or (end - start) < 2:
            finished.append((start, end, mu))
            continue
        cnt = end - start
        if cnt <= chunk:
            sl = idx[start:end]
            Xb = X[sl] - mu[None, :]
            left_m = (Xb @ v) <= 0.0
            n_left = int(np.sum(left_m))
            if n_left == 0 or n_left == cnt:
                finished.append((start, end, mu))
                continue
            idx[start:end] = np.concatenate([sl[left_m], sl[~left_m]])
            Xl, Xr = Xb[left_m], Xb[~left_m]
            sx_l, sx_r = Xl.sum(axis=0), Xr.sum(axis=0)
            n_right = cnt - n_left
            Xlc = Xl - (sx_l / float(n_left))[None, :]
            Xrc = Xr - (sx_r / float(n_right))[None, :]
            sse_l, mu_l, v_l = _finish_node(n_left, mu, sx_l, Xlc.T @ Xlc, None)
            sse_r, mu_r, v_r = _finish_node(n_right, mu, sx_r, Xrc.T @ Xrc, None)
        else:
            spans = [(p, min(p + chunk, end)) for p in range(start, end, chunk)]

            def _part_and_stat(spn):
                sl = idx[spn[0] : spn[1]]
                Xb = X[sl] - mu[None, :]
                lm = (Xb @ v) <= 0.0
                sl_l, sl_r = sl[lm], sl[~lm]
                if len(sl_l):
                    Xl = Xb[lm]
                    sxl, sxxl = Xl.sum(axis=0), Xl.T @ Xl
                else:
                    sxl, sxxl = np.zeros(d, dtype=np.float64), np.zeros((d, d), dtype=np.float64)
                if len(sl_r):
                    Xr = Xb[~lm]
                    sxr, sxxr = Xr.sum(axis=0), Xr.T @ Xr
                else:
                    sxr, sxxr = np.zeros(d, dtype=np.float64), np.zeros((d, d), dtype=np.float64)
                return sl_l, sl_r, sxl, sxxl, sxr, sxxr

            parts = share_out(_part_and_stat, spans)
            left_all = np.concatenate([p[0] for p in parts])
            right_all = np.concatenate([p[1] for p in parts])
            n_left = len(left_all)
            if n_left == 0 or n_left == cnt:
                finished.append((start, end, mu))
                continue
            idx[start : start + n_left] = left_all
            idx[start + n_left : end] = right_all
            sse_l, mu_l, v_l = _finish_node(n_left, mu, sum(p[2] for p in parts), None, sum(p[3] for p in parts))
            sse_r, mu_r, v_r = _finish_node(cnt - n_left, mu, sum(p[4] for p in parts), None, sum(p[5] for p in parts))

        mid = start + n_left
        heapq.heappush(heap, (-sse_l, next_tie, start, mid, mu_l, v_l))
        next_tie += 1
        heapq.heappush(heap, (-sse_r, next_tie, mid, end, mu_r, v_r))
        next_tie += 1

    leaves = finished + [(s, e, mu) for _, _, s, e, mu, _ in heap]
    n_m = np.array([float(e - s) for s, e, _ in leaves], dtype=np.float64)
    c_m = np.vstack([mu for _, _, mu in leaves]).astype(np.float64, copy=False)

    perm_l = _canonical_centroid_order(c_m - mu_0[None, :], n_m, float(np.sqrt(sse0 / float(N))))
    n_m = n_m[perm_l]
    c_m = c_m[perm_l]
    leaf_id = np.empty(N, dtype=np.int64)
    for new_l, old_l in enumerate(perm_l):
        s, e, _ = leaves[int(old_l)]
        leaf_id[idx[s:e]] = new_l
    out_all = (n_m, c_m, leaf_id, mu_0, sum_xc2)
    return (*out_all, idx) if return_idx else out_all


def _weighted_ward_labels(
    P: np.ndarray,
    w: np.ndarray,
    K: int,
    adj: np.ndarray | None = None,
    snap_k: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact mass-weighted Ward clustering of M prototypes into K clusters (unconstrained or graph-constrained)."""
    m_n = len(w)
    if m_n <= K:
        base = np.arange(m_n, dtype=np.int64) % K
        return (base, base.copy()) if snap_k is not None else base
    masses = np.array(w, dtype=np.float64, copy=True)
    means = np.asarray(P, dtype=np.float64) - ((masses @ P) / max(float(masses.sum()), 1e-30))[None, :]
    alive = np.ones(m_n, dtype=bool)
    lbl = np.arange(m_n, dtype=np.int64)
    A = np.array(adj, dtype=bool, copy=True) if adj is not None else None
    if A is not None:
        np.fill_diagonal(A, False)

    p2 = np.sum(means * means, axis=1)
    C = (masses[:, None] * masses[None, :]) / np.maximum(masses[:, None] + masses[None, :], 1e-30) * np.maximum(
        p2[:, None] + p2[None, :] - 2.0 * (means @ means.T), 0.0
    )
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, np.inf)

    snapped: np.ndarray | None = None
    for rem_k in range(m_n, K, -1):
        if snap_k is not None and rem_k == snap_k:
            snapped = np.unique(lbl, return_inverse=True)[1].astype(np.int64)
        flat = int(np.argmin(np.where(A, C, np.inf))) if (A is not None and np.any(A)) else int(np.argmin(C))
        i, j = divmod(flat, m_n)
        w_new = masses[i] + masses[j]
        means[i] = (masses[i] * means[i] + masses[j] * means[j]) / w_new
        masses[i] = w_new
        lbl[lbl == j] = i
        alive[j] = False
        if A is not None:
            A[i, :] |= A[j, :]
            A[:, i] = A[i, :]
            A[i, i] = False
            A[j, :] = A[:, j] = False
        C[j, :] = C[:, j] = np.inf
        c_row = np.where(alive, (masses * w_new / np.maximum(masses + w_new, 1e-30)) * np.sum((means - means[i]) ** 2, axis=1), np.inf)
        c_row[i] = np.inf
        C[i, :] = C[:, i] = c_row
    out = np.unique(lbl, return_inverse=True)[1].astype(np.int64)
    if snap_k is not None:
        return out, (snapped if snapped is not None else out.copy())
    return out


def _weighted_lloyd(P: np.ndarray, w: np.ndarray, init_centers: np.ndarray, max_iter: int = 30) -> np.ndarray:
    """Deterministic mass-weighted Lloyd K-means on M prototypes (translation-invariant)."""
    K = len(init_centers)
    p0 = (w @ P) / max(float(w.sum()), 1e-30)
    Pc = np.asarray(P, dtype=np.float64) - p0[None, :]
    C = np.asarray(init_centers, dtype=np.float64) - p0[None, :]
    p2 = np.sum(Pc * Pc, axis=1, keepdims=True)
    last = None
    for _ in range(max_iter):
        c2 = np.sum(C * C, axis=1)[None, :]
        d2_mat = np.maximum(p2 + c2 - 2.0 * (Pc @ C.T), 0.0)
        lbl = np.argmin(d2_mat, axis=1)
        if last is not None and np.array_equal(lbl, last):
            break
        last = lbl
        min_d2 = None
        for k in range(K):
            m = lbl == k
            if np.any(m):
                wk = w[m]
                C[k] = (wk @ Pc[m]) / max(float(wk.sum()), 1e-30)
            else:
                if min_d2 is None:
                    min_d2 = np.min(d2_mat, axis=1).copy()
                pick = int(np.argmax(w * min_d2))
                C[k] = Pc[pick]
                min_d2[pick] = -1.0
    return lbl


def _weighted_pc1_quantile_centers(P: np.ndarray, w: np.ndarray, K: int) -> np.ndarray:
    """Mass-weighted PC1 quantile seeding (sign-canonicalized)."""
    w_tot = max(float(w.sum()), 1e-30)
    Pc = P - ((w @ P) / w_tot)[None, :]
    v = _top_pcs((Pc * w[:, None]).T @ Pc, 1)
    ord_p = np.argsort(Pc @ v, kind="stable")
    cdf = np.cumsum(w[ord_p]) / w_tot
    edges = np.linspace(0.0, 1.0, K + 1)
    centers = np.empty((K, P.shape[1]), dtype=np.float64)
    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        m = (cdf >= lo) if k == K - 1 else ((cdf >= lo) & (cdf < hi))
        if not np.any(m):
            centers[k] = P[ord_p[min(int(np.searchsorted(cdf, 0.5 * (lo + hi))), len(ord_p) - 1)]]
        else:
            sel = ord_p[m]
            ws = w[sel]
            centers[k] = (ws @ P[sel]) / max(float(ws.sum()), 1e-30)
    return centers


def _mnn_spatial_coarsen(
    X: np.ndarray,
    W_potts: sp.csr_matrix,
    mu_0: np.ndarray,
    sum_xc2: np.ndarray,
    m_target: int,
    L_wh: np.ndarray,
    idx_canon: np.ndarray,
    pair_frac: float = 0.5,
    star_above: int = 16_384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Deterministic, order-, outlier-, & row-permutation-invariant soft-sphere MNN Ward coarsening.

    Coarsens W_potts in canonical feature order `idx_canon` on float32 soft-sphere ridge-whitened
    coordinates (`y / sqrt(||y||^2 + med^2)` in [-1, 1]): canonical star-collapse above `star_above`
    and cost-gated disjoint MNN pairing at/below `star_above`, then recovers exact float64 Euclidean
    supernode centroids and bridges disconnected components via nearest bounded-whitened MST.
    """
    N, d = X.shape
    if W_potts.nnz == 0:
        return None
    idtype = np.int32 if N < 2_147_483_647 else np.int64
    blocks = _blocks(N)
    inv_idx = np.empty(N, dtype=idtype)
    inv_idx[idx_canon] = np.arange(N, dtype=idtype)

    def _dedup_edges(ea: np.ndarray, eb: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = np.minimum(ea, eb), np.maximum(ea, eb)
        U = sp.csr_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(n_nodes, n_nodes))
        U.sum_duplicates()
        return np.repeat(np.arange(n_nodes, dtype=idtype), np.diff(U.indptr)), U.indices.astype(idtype, copy=False)

    # 1) Extract unique undirected off-diagonal edges in canonical node indices BEFORE allocating c_cur (lower peak RSS).
    W_csr = W_potts if sp.isspmatrix_csr(W_potts) else W_potts.tocsr()
    rows_w = np.repeat(np.arange(N, dtype=idtype), np.diff(W_csr.indptr))
    cols_w = W_csr.indices.astype(idtype, copy=False)
    ok = (rows_w != cols_w) & (W_csr.data > 0.0)
    r0 = inv_idx[rows_w[ok]]
    c0 = inv_idx[cols_w[ok]]
    del rows_w, cols_w, ok
    if len(r0) == 0:
        return None
    u, v = _dedup_edges(r0, c0, N)
    del r0, c0, inv_idx

    # 2) Single-pass scale-safe soft-sphere bounding (pre-scaled to unit mean squared norm before float32 cast).
    wh = np.linalg.solve(L_wh, np.eye(d, dtype=np.float64)).T
    tr_wh = float(np.trace(wh.T @ (sum_xc2 / float(N)) @ wh))
    c_cur = np.zeros((N, d), dtype=np.float32)
    if tr_wh > 0.0:
        wh_s = wh / np.sqrt(tr_wh)
        n2_all = np.empty(N, dtype=np.float64)

        def _fill_raw(b: slice):
            yw = (X[idx_canon[b]] - mu_0[None, :]) @ wh_s
            n2_all[b] = np.einsum("ij,ij->i", yw, yw)
            c_cur[b] = yw.astype(np.float32)

        share_out(_fill_raw, blocks)
        n2_max = float(n2_all.max())
        if n2_max > 0.0:
            reg_s = max(float(np.median(n2_all)), 1e-30 * n2_max)

            def _scale_bnd(b: slice):
                c_cur[b] *= (1.0 / np.sqrt(n2_all[b] + reg_s)).astype(np.float32)[:, None]

            share_out(_scale_bnd, blocks)
        del n2_all

    chunk_e = 100_000

    def _costs(C: np.ndarray, w: np.ndarray, uu: np.ndarray, vv: np.ndarray) -> np.ndarray:
        def _ec(spn: slice) -> np.ndarray:
            us, vs = uu[spn], vv[spn]
            df = C[us] - C[vs]
            wu, wv = w[us], w[vs]
            return (wu * wv / np.maximum(wu + wv, np.float32(1e-30))) * np.einsum("ij,ij->i", df, df)

        E = len(uu)
        if E <= chunk_e:
            return _ec(slice(0, E))
        return np.concatenate(share_out(_ec, [slice(p, min(p + chunk_e, E)) for p in range(0, E, chunk_e)]))

    # 3) Contract exact zero-cost edges first (exact invariance on strictly symmetric degenerate lattices).
    w_cur = np.ones(N, dtype=np.float32)
    n_cur = N
    sp_id = np.arange(N, dtype=idtype)
    cost_cur: np.ndarray | None = _costs(c_cur, w_cur, u, v)
    zero_m = cost_cur == 0.0
    if np.any(zero_m):
        G_z = sp.csr_matrix((np.ones(int(np.sum(zero_m)), dtype=bool), (u[zero_m], v[zero_m])), shape=(N, N))
        n_cur, sp_id = connected_components(G_z, directed=False)
        sp_id = sp_id.astype(idtype, copy=False)
        first = np.full(n_cur, N, dtype=idtype)
        np.minimum.at(first, sp_id, np.arange(N, dtype=idtype))
        ord_c = np.argsort(first)
        inv_c = np.empty(n_cur, dtype=idtype)
        inv_c[ord_c] = np.arange(n_cur, dtype=idtype)
        sp_id = inv_c[sp_id]
        w_cur = np.bincount(sp_id, minlength=n_cur).astype(np.float32)
        c_cur = c_cur[first[ord_c]]
        gu, gv = sp_id[u], sp_id[v]
        keep_e = gu != gv
        u, v = _dedup_edges(gu[keep_e], gv[keep_e], n_cur) if np.any(keep_e) else (np.empty(0, dtype=idtype), np.empty(0, dtype=idtype))
        cost_cur = None

    # 4) Iterative canonical star-collapse (> star_above) + cost-gated disjoint MNN pairing (<= star_above).
    min_live = min(m_target, max(1, m_target // 2))
    while len(u) > 0:
        has_e = np.zeros(n_cur, dtype=bool)
        has_e[u] = True
        has_e[v] = True
        n_live = int(np.sum(has_e))
        target_live = max(m_target - (n_cur - n_live), min_live)
        if n_live <= target_live:
            break
        if cost_cur is None:
            cost_cur = _costs(c_cur, w_cur, u, v)
        min_c = np.full(n_cur, np.inf, dtype=np.float32)
        np.minimum.at(min_c, u, cost_cur)
        np.minimum.at(min_c, v, cost_cur)
        mu_m = cost_cur == min_c[u]
        mv_m = cost_cur == min_c[v]
        rm = np.concatenate([u[mu_m], v[mv_m]])
        cm = np.concatenate([v[mu_m], u[mv_m]])
        best = np.full(n_cur, n_cur, dtype=idtype)
        np.minimum.at(best, rm, cm)
        best = np.where(best < n_cur, best, -1)

        idx_cur = np.arange(n_cur, dtype=idtype)
        mutual = (best >= 0) & (best[np.maximum(best, 0)] == idx_cur)
        if not np.any(mutual):
            break

        if n_live > star_above:
            head = np.where(mutual, np.minimum(idx_cur, best), -1)
            rest = idx_cur[~mutual]
            br = best[rest]
            to = np.where(br >= 0, head[np.maximum(br, 0)], -1)
            head[rest] = np.where(to >= 0, to, rest)
            kept, gid = np.unique(head, return_inverse=True)
            gid = gid.astype(idtype, copy=False)
            n_next = len(kept)
            if n_next == n_cur:
                break
            w_next = np.bincount(gid, weights=w_cur, minlength=n_next).astype(np.float32)
            P_agg = sp.csr_matrix((w_cur, (gid, idx_cur)), shape=(n_next, n_cur))
            c_next = (P_agg @ c_cur) / np.maximum(w_next, np.float32(1e-30))[:, None]
            del P_agg
        else:
            valid = mutual & (idx_cur < best)
            u_p, v_p = idx_cur[valid], best[idx_cur[valid]]
            n_keep = min(n_live - target_live, max(1, int(np.ceil(pair_frac * len(u_p)))))
            if n_keep < len(u_p):
                p_cost = min_c[u_p]
                piv = float(np.partition(p_cost, n_keep - 1)[n_keep - 1])
                lt = p_cost < piv
                sel = np.concatenate([np.flatnonzero(lt), np.flatnonzero(p_cost == piv)[: n_keep - int(np.sum(lt))]])
                u_p, v_p = u_p[sel], v_p[sel]
            head = idx_cur.copy()
            head[v_p] = u_p
            kept, gid = np.unique(head, return_inverse=True)
            gid = gid.astype(idtype, copy=False)
            n_next = len(kept)
            w_next = w_cur[kept].copy()
            c_next = c_cur[kept].copy()
            gp = gid[u_p]
            wu, wv = w_cur[u_p], w_cur[v_p]
            wp = wu + wv
            w_next[gp] = wp
            c_next[gp] = (wu[:, None] * c_cur[u_p] + wv[:, None] * c_cur[v_p]) / wp[:, None]

        sp_id = gid[sp_id]
        gu, gv = gid[u], gid[v]
        keep_e = gu != gv
        u, v = _dedup_edges(gu[keep_e], gv[keep_e], n_next) if np.any(keep_e) else (np.empty(0, dtype=idtype), np.empty(0, dtype=idtype))
        n_cur, w_cur, c_cur, cost_cur = n_next, w_next, c_next, None

    if n_cur > m_target:
        has_e = np.zeros(n_cur, dtype=bool)
        if len(u) > 0:
            has_e[u] = True
            has_e[v] = True
        n_live = int(np.sum(has_e))
        if n_live == 0 or n_live > m_target:
            return None
        # Deterministically absorb excess smallest-mass isolated dust supernodes into nearest kept supernode.
        dead = np.flatnonzero(~has_e)
        n_drop = n_cur - m_target
        drop = dead[np.argsort(w_cur[dead], kind="stable")[:n_drop]]
        keep_mask = np.ones(n_cur, dtype=bool)
        keep_mask[drop] = False
        kept = np.flatnonzero(keep_mask)
        C_k = c_cur[kept].astype(np.float64)
        ck2 = np.sum(C_k * C_k, axis=1)
        nn_pos = np.empty(n_drop, dtype=idtype)
        for p0 in range(0, n_drop, 4096):
            p1 = min(p0 + 4096, n_drop)
            Cd = c_cur[drop[p0:p1]].astype(np.float64)
            d2 = np.maximum(np.sum(Cd * Cd, axis=1, keepdims=True) + ck2[None, :] - 2.0 * (Cd @ C_k.T), 0.0)
            nn_pos[p0:p1] = np.argmin(d2, axis=1)
        gid = np.empty(n_cur, dtype=idtype)
        gid[kept] = np.arange(m_target, dtype=idtype)
        gid[drop] = nn_pos
        sp_id = gid[sp_id]
        w_next = np.bincount(gid, weights=w_cur, minlength=m_target).astype(np.float32)
        P_agg = sp.csr_matrix((w_cur, (gid, np.arange(n_cur, dtype=idtype))), shape=(m_target, n_cur))
        c_cur = (P_agg @ c_cur) / np.maximum(w_next, np.float32(1e-30))[:, None]
        w_cur = w_next
        u, v = gid[u], gid[v]
        n_cur = m_target

    # 5) Recover exact float64 Euclidean supernode centroids in canonical order via chunked CSR SpMM.
    def _acc_eucl(b: slice) -> np.ndarray:
        cnt = b.stop - b.start
        P_b = sp.csr_matrix((np.ones(cnt, dtype=np.float64), (sp_id[b], np.arange(cnt, dtype=idtype))), shape=(n_cur, cnt))
        return P_b @ (X[idx_canon[b]] - mu_0[None, :])

    w64 = w_cur.astype(np.float64)
    c_eucl_c = sum(share_out(_acc_eucl, blocks)) / np.maximum(w64, 1.0)[:, None]

    # 6) Canonicalize supernode ordering by normalized centered Euclidean centroids + mass.
    sse_s = max(float(np.sum(w64[:, None] * (c_eucl_c * c_eucl_c))), 0.0)
    perm_s = _canonical_centroid_order(c_eucl_c, w64, float(np.sqrt(sse_s / float(N))))
    inv_s = np.empty(n_cur, dtype=np.int64)
    inv_s[perm_s] = np.arange(n_cur, dtype=np.int64)

    n_s = w64[perm_s]
    c_s = mu_0[None, :] + c_eucl_c[perm_s]
    c_s_bnd = c_cur[perm_s].astype(np.float64)

    adj_s = np.zeros((n_cur, n_cur), dtype=bool)
    if len(u) > 0:
        ua, va = inv_s[u], inv_s[v]
        adj_s[ua, va] = adj_s[va, ua] = True
    np.fill_diagonal(adj_s, False)

    # Bridge disconnected components (e.g. edge-pruned tiny islands) via nearest bounded-whitened MST.
    n_ac, ac = connected_components(adj_s, directed=False)
    if n_ac > 1:
        p2 = np.sum(c_s_bnd * c_s_bnd, axis=1)
        D2 = np.maximum(p2[:, None] + p2[None, :] - 2.0 * (c_s_bnd @ c_s_bnd.T), 0.0)
        comp = ac.copy()
        for _ in range(n_ac - 1):
            i, j = divmod(int(np.argmin(np.where(comp[:, None] != comp[None, :], D2, np.inf))), n_cur)
            adj_s[i, j] = adj_s[j, i] = True
            cj = comp[j]
            comp[comp == cj] = comp[i]
    return n_s, c_s, c_s_bnd, adj_s


def _greedy_tied_gmm_merge(
    c_s: np.ndarray,
    n_s: np.ndarray,
    sum_xc2: np.ndarray,
    mu_0: np.ndarray,
    N: int,
    reg_frac: float,
    lbl_init: np.ndarray,
    K_target: int,
) -> np.ndarray:
    """Exact greedy tied-GMM NLL merge from K_sp spatially-contiguous regions down to K_target."""
    lbl = np.unique(lbl_init, return_inverse=True)[1].astype(np.int64)
    K_cur = int(lbl.max()) + 1
    if K_cur <= K_target:
        return lbl
    d = c_s.shape[1]
    eye_d = np.eye(d, dtype=np.float64)
    c_mc = c_s - mu_0[None, :]
    nk = np.bincount(lbl, weights=n_s, minlength=K_cur).astype(np.float64)
    dm = np.array([(n_s[lbl == k] @ c_mc[lbl == k]) / max(nk[k], 1e-30) for k in range(K_cur)])
    alive = np.ones(K_cur, dtype=bool)

    def _nll(nk_v: np.ndarray, dm_v: np.ndarray) -> float:
        S_pool = (sum_xc2 - (dm_v * nk_v[:, None]).T @ dm_v) / float(N)
        L = np.linalg.cholesky(_ridge_cov(S_pool, reg_frac, eye_d))
        wh = np.linalg.solve(L, eye_d)
        pi_k = np.maximum(nk_v / float(N), 1e-3 / float(len(nk_v)))
        pi_k /= pi_k.sum()
        return (
            float(np.sum(np.log(np.diag(L))))
            + 0.5 * float(np.trace(wh @ S_pool @ wh.T))
            - float(np.sum((nk_v / float(N)) * np.log(pi_k)))
        )

    for _ in range(K_cur - K_target):
        act = np.flatnonzero(alive)
        n_act = len(act)
        if n_act > 20:
            S_now = (sum_xc2 - (dm[act] * nk[act, None]).T @ dm[act]) / float(N)
            L_now = np.linalg.cholesky(_ridge_cov(S_now, reg_frac, eye_d))
            W_a = np.linalg.solve(L_now, dm[act].T).T
            p2 = np.sum(W_a * W_a, axis=1)
            na = nk[act]
            D_m = (na[:, None] * na[None, :]) / np.maximum(na[:, None] + na[None, :], 1e-30) * np.maximum(
                p2[:, None] + p2[None, :] - 2.0 * (W_a @ W_a.T), 0.0
            )
            iu, ju = np.triu_indices(n_act, k=1)
            top = np.argsort(D_m[iu, ju], kind="stable")[:32]
            pairs = [(int(act[iu[t]]), int(act[ju[t]])) for t in top]
        else:
            pairs = [(int(act[ai]), int(act[aj])) for ai in range(n_act) for aj in range(ai + 1, n_act)]

        best = (np.inf, -1, -1)
        for i, j in pairs:
            w_ij = nk[i] + nk[j]
            dm_ij = (nk[i] * dm[i] + nk[j] * dm[j]) / max(w_ij, 1e-30)
            keep = act[(act != i) & (act != j)]
            nk_try = np.append(nk[keep], w_ij)
            dm_try = np.vstack([dm[keep], dm_ij[None, :]]) if len(keep) else dm_ij[None, :]
            val = _nll(nk_try, dm_try)
            if val < best[0] - 1e-12 * abs(val):
                best = (val, i, j)
        _, bi, bj = best
        w_new = nk[bi] + nk[bj]
        dm[bi] = (nk[bi] * dm[bi] + nk[bj] * dm[bj]) / max(w_new, 1e-30)
        nk[bi] = w_new
        alive[bj] = False
        lbl[lbl == bj] = bi
    return np.unique(lbl, return_inverse=True)[1].astype(np.int64)


def _proto_cem(
    c_m: np.ndarray,
    n_m: np.ndarray,
    sum_xc2: np.ndarray,
    mu_0: np.ndarray,
    N: int,
    K: int,
    reg_frac: float,
    init_lbl: np.ndarray,
    n_iter: int = 25,
) -> tuple[np.ndarray, float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact-scatter Classification (hard) tied-GMM EM on coreset prototypes (translation-invariant)."""
    m_n, d = c_m.shape
    c_mc = c_m - mu_0[None, :]
    eye_d = np.eye(d, dtype=np.float64)
    const_term = -0.5 * d * np.log(2.0 * np.pi)
    lbl = init_lbl.copy()

    def _fit_params(cur_lbl: np.ndarray):
        R_m = np.full((m_n, K), 0.02 / max(K - 1, 1), dtype=np.float64)
        R_m[np.arange(m_n), cur_lbl] = 0.98
        wR = n_m[:, None] * R_m
        nk = np.maximum(wR.sum(axis=0), 1e-6)
        pi_k = np.maximum(nk / float(N), 1e-3 / float(K))
        pi_k /= pi_k.sum()
        dm = (wR.T @ c_mc) / nk[:, None]
        S_pool = (sum_xc2 - (dm * nk[:, None]).T @ dm) / float(N)
        S_pool = 0.5 * (S_pool + S_pool.T)
        cov_reg = _ridge_cov(S_pool, reg_frac, eye_d)
        L_chol = np.linalg.cholesky(cov_reg)
        whiten = np.linalg.solve(L_chol, eye_d)
        return nk, pi_k, dm, S_pool, cov_reg, L_chol, whiten

    state = _fit_params(lbl)
    for _ in range(n_iter):
        _, pi_k, dm, _, _, _, whiten = state
        W_m = dm @ whiten.T
        P_m = W_m @ whiten
        fixed = -0.5 * np.sum(W_m * W_m, axis=1) + np.log(pi_k)
        new_lbl = np.argmax(P_m @ c_mc.T + fixed[:, None], axis=0)
        if np.array_equal(new_lbl, lbl):
            break
        lbl = new_lbl
        state = _fit_params(lbl)

    nk, pi_k, dm, S_pool, cov_reg, L_chol, whiten = state
    ll_ex = (
        float(N) * (const_term - float(np.sum(np.log(np.diag(L_chol)))))
        - 0.5 * float(N) * float(np.trace(whiten @ S_pool @ whiten.T))
        + float(np.sum(nk * np.log(pi_k)))
    )
    return lbl, -ll_ex / float(N), (pi_k, mu_0[None, :] + dm, cov_reg)


def _dedup_proto_starts(
    candidates: list[tuple[np.ndarray, float, tuple]],
    weights: np.ndarray,
    K: int,
    thresh: float = 0.99,
) -> list[tuple[np.ndarray, float, tuple]]:
    """Deduplicate prototype starts only when active count, global overlap, and every active cluster match."""
    w_tot = max(float(weights.sum()), 1e-30)
    kept: list[tuple[np.ndarray, float, tuple]] = []
    kept_meta: list[tuple[np.ndarray, int]] = []
    for hard_lbl, score, payload in candidates:
        masses = np.bincount(hard_lbl, weights=weights, minlength=K)
        n_act = int(np.sum(masses > 0.0))
        dup = False
        for (k_lbl, _, _), (k_masses, k_act) in zip(kept, kept_meta):
            if n_act != k_act:
                continue
            conf = np.zeros((K, K), dtype=np.float64)
            np.add.at(conf, (hard_lbl, k_lbl), weights)
            r_i, c_i = linear_sum_assignment(-conf)
            if float(conf[r_i, c_i].sum()) / w_tot < thresh:
                continue
            m_max = np.maximum(masses[r_i], k_masses[c_i])
            active = m_max > 0.0
            if np.all(conf[r_i[active], c_i[active]] >= 0.90 * m_max[active]):
                dup = True
                break
        if not dup:
            kept.append((hard_lbl, score, payload))
            kept_meta.append((masses, n_act))
    return kept


def build_proto_starts(
    X: np.ndarray,
    K: int,
    W_potts: sp.csr_matrix,
    reg_frac: float,
    n_starts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, tuple, list[tuple[np.ndarray, float, tuple]]]:
    """Build deterministic dual-metric feature + two-stage spatial-Ward prototype starts for Potts-MRF EM.

    Returns (mu_0, sum_xc2, leaf_id, lbl_s1, s1_full, best_cem_params, unique_cands).
    """
    N, d = X.shape
    eye_d = np.eye(d, dtype=np.float64)
    m_target = min(N, max(K, min(512, max(256, 8 * K))))
    n_m, c_m, leaf_id, mu_0, sum_xc2, idx_canon = _pca_bisect_coreset(X, m_target, return_idx=True)

    L_0 = np.linalg.cholesky(_ridge_cov(sum_xc2 / float(N), reg_frac, eye_d))
    c_m_c = c_m - mu_0[None, :]
    c_wh = np.linalg.solve(L_0, c_m_c.T).T

    # Feature-space outlier-safe dual-metric starts:
    # (1) Eucl m-Ward, (2) Eucl PC1-quant+w-Lloyd, (3) Ridge-wh PC1-quant+w-Lloyd,
    # (4) w-Lloyd from S1, (5) Soft-sphere top-min(4, d)-PC m-Ward.
    n_s = max(1, int(n_starts))
    lbl_s1 = _weighted_ward_labels(c_m, n_m, K)
    s1_full = len(np.unique(lbl_s1)) == K
    raw_starts: list[np.ndarray] = [lbl_s1]
    if n_s >= 2:
        raw_starts.append(_weighted_lloyd(c_m, n_m, _weighted_pc1_quantile_centers(c_m, n_m, K), 30))
    if n_s >= 3:
        raw_starts.append(_weighted_lloyd(c_wh, n_m, _weighted_pc1_quantile_centers(c_wh, n_m, K), 30))
    if n_s >= 4:
        c_s1 = np.array([
            (n_m[m] @ c_m[m]) / max(float(n_m[m].sum()), 1e-30) if np.any(m) else c_m[k % len(c_m)]
            for k in range(K)
            for m in (lbl_s1 == k,)
        ])
        raw_starts.append(_weighted_lloyd(c_m, n_m, c_s1, 30))
    if n_s >= 5 and d >= 2:
        c_bnd = _soft_sphere_bound(c_m_c, n_m)
        c_bnd -= (n_m @ c_bnd) / float(N)
        V_sub = _top_pcs((c_bnd * n_m[:, None]).T @ c_bnd, min(4, d))
        raw_starts.append(_weighted_ward_labels(c_bnd @ V_sub, n_m, K))

    cem_raw: list[tuple[np.ndarray, float, tuple]] = []
    for lbl in raw_starts:
        l_em, nll, params = _proto_cem(c_m, n_m, sum_xc2, mu_0, N, K, reg_frac, lbl, n_iter=25)
        cem_raw.append((l_em, nll, ("soft", params)))

    # Two-stage spatial-Ward starts on W_potts (single Ward dendrogram cut at {2*K, 4*K} -> exact tied-GMM merge to K).
    if W_potts.nnz > 0 and n_s >= 2:
        sp_co = _mnn_spatial_coarsen(X, W_potts, mu_0, sum_xc2, m_target, L_wh=L_0, idx_canon=idx_canon)
        if sp_co is not None:
            n_sp, c_sp, c_sp_wbnd, adj_sp = sp_co
            c_sp_ebnd = _soft_sphere_bound(c_sp - mu_0[None, :], n_sp)
            k_lo = min(len(n_sp), 2 * K)
            k_hi = min(len(n_sp), 4 * K)
            for P_sw in (c_sp_ebnd, c_sp_wbnd):
                if k_hi > k_lo:
                    lbl_lo, lbl_hi = _weighted_ward_labels(P_sw, n_sp, k_lo, adj=adj_sp, snap_k=k_hi)
                    over_cuts = (lbl_hi, lbl_lo)
                else:
                    over_cuts = (_weighted_ward_labels(P_sw, n_sp, k_lo, adj=adj_sp),)
                for lbl_over in over_cuts:
                    lbl_sp = _greedy_tied_gmm_merge(c_sp, n_sp, sum_xc2, mu_0, N, reg_frac, lbl_over, K)
                    _, nll_sp, params_sp = _proto_cem(c_sp, n_sp, sum_xc2, mu_0, N, K, reg_frac, lbl_sp, n_iter=25)
                    pi_sp, means_sp, cov_sp = params_sp
                    wh_sp = np.linalg.solve(np.linalg.cholesky(cov_sp), eye_d)
                    W_m_sp = (means_sp - mu_0[None, :]) @ wh_sp.T
                    fix_sp = -0.5 * np.sum(W_m_sp * W_m_sp, axis=1) + np.log(np.maximum(pi_sp, 1e-12))
                    l_on_cm = np.argmax((W_m_sp @ wh_sp) @ c_m_c.T + fix_sp[:, None], axis=0).astype(np.int64)
                    cem_raw.append((l_on_cm, nll_sp, ("soft", params_sp)))

    # Stable tie-guarded ordering: ties within 1e-9 relative NLL keep original start order.
    cem_runs: list[tuple[np.ndarray, float, tuple]] = []
    rem = list(cem_raw)
    while rem:
        pick_i = 0
        for j in range(1, len(rem)):
            if rem[j][1] < rem[pick_i][1] - 1e-9 * abs(rem[pick_i][1]):
                pick_i = j
        cem_runs.append(rem.pop(pick_i))

    all_cands = list(cem_runs)
    if n_s >= 2:
        all_cands.append((lbl_s1, np.inf, ("hard", lbl_s1)))
    unique_cands = _dedup_proto_starts(all_cands, n_m, K, thresh=0.99)
    return mu_0, sum_xc2, leaf_id, lbl_s1, s1_full, cem_runs[0][2][1], unique_cands
