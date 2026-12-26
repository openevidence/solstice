"""Regression tests for deterministic full-data starts in _PottsMRFGMM.fit_spatial (issue #24)."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score

from solstice import SOLSTICE, SpatialComplex
from solstice.canonical import canonical_cell_order
from solstice.domains import DomainModel, _PottsMRFGMM
from solstice.starts import _dedup_proto_starts, _mnn_spatial_coarsen, _pca_bisect_coreset, _weighted_lloyd


def _knn_potts(coords: np.ndarray, k: int = 8) -> sp.csr_matrix:
    n = len(coords)
    if n <= 1:
        return sp.csr_matrix((n, n), dtype=np.float64)
    k_use = min(k, n - 1)
    _, idx = cKDTree(coords).query(coords, k=k_use + 1)
    rows = np.repeat(np.arange(n, dtype=np.int64), k_use)
    cols = idx[:, 1:].ravel()
    w = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n, n))
    w = 0.5 * (w + w.T)
    rs = np.asarray(w.sum(axis=1)).ravel()
    return (sp.diags(np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)) @ w).tocsr()


def _maha_trap_cortex(n: int = 6000, seed: int = 707, outlier_frac: float = 0.0, add_m2: bool = True):
    """Graded 5-layer cortex where Euclidean starts split wide L2/3 & merge L4+L5, while reg_frac=0.20 tied-GMM's true minimum is all 5 layers."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 2.0, n)
    u = rng.uniform(0.0, 1.0, n)
    ang = 0.45
    coords = np.column_stack([
        t * 1000.0 * np.cos(ang) - u * 1000.0 * np.sin(ang),
        t * 1000.0 * np.sin(ang) + u * 1000.0 * np.cos(ang),
    ])
    y = np.digitize(u, [0.10, 0.50, 0.59, 0.70])
    z = np.zeros((n, 10), dtype=np.float64)
    z[:, 0] = 4.8 * (u - 0.5) + rng.normal(0.0, 0.18, n)
    z[:, 1] = 2.6 * ((u - 0.5) ** 2 - 0.1) + 0.9 * (t - 1.0) + rng.normal(0.0, 0.16, n)
    means_orth = np.array([
        [+0.85, +0.10, +0.05, +0.00],
        [+0.00, +0.55, -0.05, -0.05],
        [-0.10, +0.00, +0.72, +0.05],
        [-0.12, -0.08, -0.58, +0.70],
        [-0.18, -0.52, -0.05, -0.55],
    ])
    z[:, 2:6] = means_orth[y] + rng.normal(0.0, 0.06, (n, 4))
    z[:, 6:] = rng.normal(0.0, 0.07, (n, 4))
    if outlier_frac > 0.0:
        n_out = max(1, int(round(outlier_frac * n)))
        out_idx = rng.choice(n, n_out, replace=False)
        z[out_idx] += rng.normal(0.0, 5.0, (n_out, 10))
    z -= z.mean(axis=0, keepdims=True)
    p = z / (np.sqrt(np.mean(np.sum(z * z, axis=1))) + 1e-12)
    if add_m2:
        # Append 2 exact linear-combination columns mirroring F_free's collinear M2 features.
        m2 = np.column_stack([0.6 * p[:, 0] + 0.8 * p[:, 2], -0.5 * p[:, 1] + 0.7 * p[:, 3]])
        m2 = (m2 - m2.mean(axis=0, keepdims=True)) / (np.sqrt(np.mean(np.sum(m2 * m2, axis=1))) + 1e-12)
        x = np.hstack([p, 0.5 * m2])
    else:
        x = p
    x -= x.mean(axis=0, keepdims=True)
    x /= np.sqrt(np.mean(np.sum(x * x, axis=1))) + 1e-12
    return x, _knn_potts(coords, k=8), canonical_cell_order(coords), y


def _hard_energy_per_cell(x: np.ndarray, w: sp.csr_matrix, z: np.ndarray, beta: float, reg_frac: float = 0.20) -> float:
    n, d = x.shape
    k = int(z.max()) + 1
    r = np.eye(k)[z]
    nk = np.maximum(r.sum(axis=0), 1e-6)
    mu = (r.T @ x) / nk[:, None]
    diff = x - mu[z]
    s = (diff.T @ diff) / float(n)
    c = (1.0 - reg_frac) * s + reg_frac * (np.trace(s) / d) * np.eye(d) + 1e-10 * np.eye(d)
    chol = np.linalg.cholesky(c)
    wd = np.linalg.solve(chol, diff.T)
    ll = -0.5 * (n * d * np.log(2.0 * np.pi) + 2.0 * n * np.sum(np.log(np.diag(chol))) + np.sum(wd * wd)) + np.sum(nk * np.log(nk / n))
    sp_term = 0.5 * beta * float(np.sum(r * (w @ r))) if w.nnz > 0 else 0.0
    return -float(ll + sp_term) / float(n)


def test_fit_spatial_order_shift_invariance_maha_trap():
    """Shifting order by q=1..5 (or order=None) must leave domains, beta_, and energy bit-identical while recovering all 5 Mahalanobis layers."""
    x, w, order, y = _maha_trap_cortex(n=8000, seed=707, outlier_frac=0.0, add_m2=True)
    m0, z0 = _PottsMRFGMM.fit_spatial(x, n_components=5, W_potts=w, reg_frac=0.20, order=order, exact_k=True, n_starts=5)
    e0 = _hard_energy_per_cell(x, w, z0, m0.beta_)
    assert adjusted_rand_score(y, z0) > 0.98

    for q in range(1, 6):
        mq, zq = _PottsMRFGMM.fit_spatial(x, n_components=5, W_potts=w, reg_frac=0.20, order=np.roll(order, -q), exact_k=True, n_starts=5)
        np.testing.assert_array_equal(zq, z0)
        assert mq.beta_ == m0.beta_
        assert _hard_energy_per_cell(x, w, zq, mq.beta_) == pytest.approx(e0, abs=1e-12)

    mn, zn = _PottsMRFGMM.fit_spatial(x, n_components=5, W_potts=w, reg_frac=0.20, order=None, exact_k=True, n_starts=5)
    np.testing.assert_array_equal(zn, z0)
    assert mn.beta_ == m0.beta_


def test_end_to_end_order_shift_and_thinning_stability(monkeypatch):
    """End-to-end SOLSTICE(n_domains=5) on a curved graded cortex is invariant to order shifts in fit_spatial and stable under 10% count thinning."""
    rng = np.random.default_rng(42)
    n, g = 6000, 150
    t = rng.uniform(0.0, 2.2, n)
    u = rng.uniform(0.0, 1.0, n)
    ang = 0.52
    x_raw = t * 1000.0
    y_raw = u * 1000.0 + 220.0 * np.sin(1.3 * t)
    coords = np.column_stack([
        x_raw * np.cos(ang) - y_raw * np.sin(ang),
        x_raw * np.sin(ang) + y_raw * np.cos(ang),
    ]).astype(np.float64)
    y = np.digitize(u, [0.12, 0.44, 0.56, 0.74])

    # Overlapping laminar cell types + ubiquitous non-laminar types + depth/tangential gradients.
    centers = np.array([0.05, 0.20, 0.36, 0.50, 0.65, 0.82, 0.94, 1.12])
    widths = np.array([0.06, 0.09, 0.09, 0.06, 0.08, 0.09, 0.07, 0.13])
    logits = -0.5 * ((u[:, None] - centers[None, :]) / widths[None, :]) ** 2
    logits[:, 7] -= 2.5
    t_z = (t - t.mean()) / (t.std() + 1e-8)
    logits[:, 1] += 0.35 * t_z
    logits[:, 2] -= 0.35 * t_z
    logits[:, 5] += 0.30 * np.sin(1.8 * t_z)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    is_ubiq = rng.random(n) < 0.25
    ct = np.minimum((np.cumsum(probs, axis=1) < rng.random(n)[:, None]).sum(axis=1), 7)
    ct[is_ubiq] = 8 + rng.integers(0, 4, int(is_ubiq.sum()))

    log_rate = np.tile(rng.normal(-0.8, 0.55, g), (n, 1))
    s1, s2, s3, s4 = int(g * 40 / 180), int(g * 60 / 180), int(g * 75 / 180), int(g * 90 / 180)
    slope = rng.uniform(1.2, 2.2, s1) * rng.choice([-1.0, 1.0], s1)
    log_rate[:, 0:s1] += 1.6 * (u[:, None] - 0.5) * slope[None, :]
    log_rate[:, s1:s2] += 1.1 * ((u[:, None] - 0.5) ** 2 - 0.1) * rng.uniform(2.5, 4.0, s2 - s1)[None, :]
    log_rate[:, s2:s3] += 0.55 * t_z[:, None] * rng.uniform(0.8, 1.5, s3 - s2)[None, :]
    log_rate[:, s3:s4] += 0.55 * np.cos(1.5 * t_z)[:, None] * rng.uniform(0.8, 1.5, s4 - s3)[None, :]
    step = max(2, (g - s4) // 12)
    amps = [1.6, 1.35, 1.35, 1.00, 1.00, 1.20, 1.35, 1.80, 1.6, 1.6, 1.6, 1.6]
    for ci, amp in enumerate(amps):
        lo, hi = s4 + ci * step, min(g, s4 + (ci + 1) * step)
        if lo < hi:
            log_rate[ct == ci, lo:hi] += amp
    size_fac = rng.lognormal(0.0, 0.45, n)
    rates = np.exp(np.clip(log_rate, -5.0, 5.0))
    rates *= (120.0 * size_fac / np.maximum(rates.sum(axis=1), 1e-8))[:, None]
    counts = sp.csr_matrix(rng.poisson(rates).astype(np.int64))
    keep = np.asarray(counts.sum(axis=1)).ravel() >= 10
    counts, coords, y = counts[keep], coords[keep], y[keep]

    m_ref = SOLSTICE(device="cpu", seed=0)
    r_ref = m_ref.fit(counts, coords, n_domains=5)
    assert r_ref.n_domains == 5 and adjusted_rand_score(y, r_ref.domains) > 0.50
    np.testing.assert_array_equal(m_ref.transform(counts, coords).domains, r_ref.domains)
    beta_ref = m_ref.domain_model_.gmm.beta_

    orig_fit = _PottsMRFGMM.fit_spatial
    for q in (1, 2, 3, 5):
        def _rolled(cls, X, *args, _q=q, **kwargs):
            if kwargs.get("order") is not None:
                kwargs = dict(kwargs)
                kwargs["order"] = np.roll(kwargs["order"], -_q)
            return orig_fit.__func__(cls, X, *args, **kwargs)

        monkeypatch.setattr(_PottsMRFGMM, "fit_spatial", classmethod(_rolled))
        mq = SOLSTICE(device="cpu", seed=0)
        rq = mq.fit(counts, coords, n_domains=5)
        np.testing.assert_array_equal(rq.domains, r_ref.domains)
        assert mq.domain_model_.gmm.beta_ == beta_ref
    monkeypatch.setattr(_PottsMRFGMM, "fit_spatial", orig_fit)

    # 10% binomial transcript thinning + centroid jitter + >=10-tx filter must stay in the same basin.
    tx_ref = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    for draw in range(5):
        drng = np.random.default_rng(900 + draw)
        thinned = counts.copy()
        thinned.data = drng.binomial(thinned.data, 0.9).astype(np.int64)
        thinned.eliminate_zeros()
        c_jit = coords + drng.normal(0.0, 1.0, coords.shape) * (1.5 / np.sqrt(np.maximum(tx_ref, 1.0)))[:, None]
        k_t = np.asarray(thinned.sum(axis=1)).ravel() >= 10
        rt = SOLSTICE(device="cpu", seed=0).fit(thinned[k_t], c_jit[k_t], n_domains=5)
        near = cKDTree(c_jit[k_t]).query(coords)[1]
        assert adjusted_rand_score(r_ref.domains, rt.domains[near]) >= 0.80


def test_outlier_robustness_and_small_niche_preservation():
    """Isolated 0.5% outliers must not hijack a domain, while genuine 20-cell niches remain intact."""
    x, w, order, y = _maha_trap_cortex(n=6000, seed=707, outlier_frac=0.005, add_m2=False)
    m0, z0 = _PottsMRFGMM.fit_spatial(x, n_components=5, W_potts=w, reg_frac=0.20, order=order, exact_k=True, n_starts=5)
    assert adjusted_rand_score(y, z0) > 0.98
    assert np.bincount(z0, minlength=5).min() > 400
    m3, z3 = _PottsMRFGMM.fit_spatial(x, n_components=5, W_potts=w, reg_frac=0.20, order=np.roll(order, -3), exact_k=True, n_starts=5)
    np.testing.assert_array_equal(z3, z0)
    assert m3.beta_ == m0.beta_

    # Small 20-cell niche embedded in 3 bands (N=3600 > 2048).
    rng = np.random.default_rng(71)
    side = 60
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (side * side, 2))
    y_n = np.minimum((gx.ravel() / side * 3).astype(int), 2)
    niche = np.argsort(np.linalg.norm(c - np.array([0.5, 0.4]) * side, axis=1))[:20]
    y_n[niche] = 3
    base = rng.gamma(0.7, 1.0, 120) + 0.05
    mu = np.tile(base, (4, 1))
    for k in range(4):
        mu[k, 25 * k : 25 * k + 25] *= 4.0
    x_cnt = sp.csr_matrix(rng.poisson(0.6 * mu[y_n] * rng.lognormal(0.0, 0.3, len(c))[:, None]).astype(np.float32))
    dec = SpatialComplex(c, device="cpu", seed=0)
    res = DomainModel(seed=0).fit(dec, x_cnt, n_domains=4)
    inside = y_n == 3
    best_f1 = max(2 * np.sum((res.domains == k) & inside) / (np.sum(res.domains == k) + np.sum(inside)) for k in np.unique(res.domains))
    assert res.n_domains == 4 and best_f1 > 0.95

    # Prototype-start deduplication must never drop a distinct 20/4000-cell small-niche start.
    w_niche = np.array([1000.0, 1000.0, 1000.0, 980.0, 20.0])
    l4 = np.array([0, 1, 2, 3, 3], dtype=np.int64)
    l5 = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    l5_re = np.array([0, 1, 2, 4, 3], dtype=np.int64)
    assert len(_dedup_proto_starts([(l4, 1.0, "a"), (l5, 2.0, "b")], w_niche, 5)) == 2
    assert len(_dedup_proto_starts([(l5, 1.0, "a"), (l5_re, 2.0, "b")], w_niche, 5)) == 1
    w_two = np.array([980.0, 20.0, 1000.0, 1000.0, 980.0, 20.0])
    a5 = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    b5 = np.array([0, 4, 1, 2, 3, 3], dtype=np.int64)
    assert len(_dedup_proto_starts([(a5, 1.0, "a"), (b5, 2.0, "b")], w_two, 5)) == 2


def test_row_permutation_invariance_symmetric_lattice_and_jittered():
    """Exact 0-cell row-permutation invariance on both a strictly symmetric degenerate lattice and a jittered tissue."""
    # 1) Strictly symmetric 30x30 regular lattice with equal-variance quadrant features (degenerate eigenvalues).
    side = 30
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    n = len(coords)
    q_x = (coords[:, 0] >= side / 2.0).astype(float) - 0.5
    q_y = (coords[:, 1] >= side / 2.0).astype(float) - 0.5
    x_sym = np.column_stack([q_x, q_y, q_x * q_y, 0.5 * (q_x + q_y)])
    w_sym = _knn_potts(coords, k=4)
    ord_sym = canonical_cell_order(coords)
    m0, z0 = _PottsMRFGMM.fit_spatial(x_sym, n_components=4, W_potts=w_sym, reg_frac=0.20, order=ord_sym, exact_k=True, n_starts=5)
    for rep in range(3):
        perm = np.random.default_rng(700 + rep).permutation(n)
        wp = w_sym[perm][:, perm].tocsr()
        mp, zp = _PottsMRFGMM.fit_spatial(x_sym[perm], n_components=4, W_potts=wp, reg_frac=0.20, order=canonical_cell_order(coords[perm]), exact_k=True, n_starts=5)
        np.testing.assert_array_equal(zp, z0[perm])
        assert mp.beta_ == pytest.approx(m0.beta_, rel=0.0, abs=1e-12)

    # 2) Jittered 5-layer cortex (N=3000 > 2048).
    x_j, w_j, ord_j, _ = _maha_trap_cortex(n=3000, seed=314)
    mj0, zj0 = _PottsMRFGMM.fit_spatial(x_j, n_components=5, W_potts=w_j, reg_frac=0.20, order=ord_j, exact_k=True, n_starts=5)
    perm_j = np.random.default_rng(808).permutation(len(x_j))
    inv_j = np.empty_like(perm_j)
    inv_j[perm_j] = np.arange(len(perm_j))
    mjp, zjp = _PottsMRFGMM.fit_spatial(x_j[perm_j], n_components=5, W_potts=w_j[perm_j][:, perm_j].tocsr(), reg_frac=0.20, order=inv_j[ord_j], exact_k=True, n_starts=5)
    np.testing.assert_array_equal(zjp, zj0[perm_j])
    assert mjp.beta_ == pytest.approx(mj0.beta_, rel=0.0, abs=1e-12)

    # 3) Multi-chunk N=55,000 (>50,000 chunk boundary) must remain bit-identical across row permutations (no label-ID flip).
    rng_mc = np.random.default_rng(5500)
    n_mc = 55_000
    rows_mc = np.repeat(np.arange(n_mc, dtype=np.int32), 4)
    cols_mc = np.column_stack([
        (np.arange(n_mc) + 1) % n_mc,
        (np.arange(n_mc) - 1) % n_mc,
        (np.arange(n_mc) + 250) % n_mc,
        (np.arange(n_mc) - 250) % n_mc,
    ]).ravel().astype(np.int32)
    w_mc = sp.csr_matrix((np.full(len(rows_mc), 0.25, dtype=np.float64), (rows_mc, cols_mc)), shape=(n_mc, n_mc))
    y_mc = np.repeat(np.arange(5), n_mc // 5)
    x_mc = rng_mc.normal(0.0, 2.5, (5, 8))[y_mc] + rng_mc.normal(0.0, 1.2, (n_mc, 8))
    mc0, zc0 = _PottsMRFGMM.fit_spatial(x_mc, n_components=5, W_potts=w_mc, reg_frac=0.20, exact_k=True, n_starts=5)
    perm_mc = rng_mc.permutation(n_mc)
    mcp, zcp = _PottsMRFGMM.fit_spatial(x_mc[perm_mc], n_components=5, W_potts=w_mc[perm_mc][:, perm_mc].tocsr(), reg_frac=0.20, exact_k=True, n_starts=5)
    np.testing.assert_array_equal(zcp, zc0[perm_mc])
    assert mcp.beta_ == pytest.approx(mc0.beta_, rel=0.0, abs=1e-12)


def test_fit_spatial_edge_cases():
    """Verify all boundary conditions: N=0, N=1, K=1, N<=K, K=2, d=1, small N<256, constant/duplicate X, empty W, reg_frac in {0,1}, small n_iter, n_starts=1, float32."""
    rng = np.random.default_rng(2026)

    # N == 0
    m_empty, z_empty = _PottsMRFGMM.fit_spatial(np.zeros((0, 4)), 3, sp.csr_matrix((0, 0)), exact_k=True)
    assert z_empty.shape == (0,) and m_empty.n_components == 3 and m_empty.beta_ == 0.0

    # N == 1 and K == 1
    m_one, z_one = _PottsMRFGMM.fit_spatial(np.array([[1.0, 2.0, 3.0]]), 1, sp.csr_matrix((1, 1)))
    assert np.array_equal(z_one, [0]) and m_one.n_components == 1 and np.isfinite(m_one.wss_)

    # N <= K row-order invariance via order
    x_nk = rng.normal(size=(4, 3))
    w_nk = sp.csr_matrix((4, 4))
    ord_nk = np.array([2, 0, 3, 1], dtype=np.int64)
    m_nk0, z_nk0 = _PottsMRFGMM.fit_spatial(x_nk, 5, w_nk, order=ord_nk, exact_k=True)
    perm = np.array([3, 1, 0, 2], dtype=np.int64)
    inv_p = np.argsort(perm)
    m_nkp, z_nkp = _PottsMRFGMM.fit_spatial(x_nk[perm], 5, w_nk, order=inv_p[ord_nk], exact_k=True)
    np.testing.assert_array_equal(z_nkp, z_nk0[perm])
    np.testing.assert_allclose(m_nkp.means_, m_nk0.means_)

    # Small N < 256, K == 2, d == 1, float32 input
    coords_s = rng.uniform(0.0, 20.0, (120, 2))
    w_s = _knn_potts(coords_s, k=6)
    x_1d = np.where(coords_s[:, 0:1] > 10.0, 2.5, -2.5).astype(np.float32) + rng.normal(0.0, 0.3, (120, 1)).astype(np.float32)
    m_1d, z_1d = _PottsMRFGMM.fit_spatial(x_1d, 2, w_s, exact_k=True, n_starts=5)
    assert adjusted_rand_score((coords_s[:, 0] > 10.0).astype(int), z_1d) > 0.95
    assert np.isfinite(m_1d.score(x_1d.astype(np.float64)))

    # Constant all-zero, constant large-offset (1e5), and 2-unique-row duplicate X with K=5 (m_act < K)
    for x_deg in (
        np.zeros((80, 4), dtype=np.float64),
        np.full((80, 4), 1e5, dtype=np.float64),
        np.vstack([np.zeros((40, 4)), np.ones((40, 4))]),
    ):
        w_deg = _knn_potts(rng.uniform(0.0, 10.0, (80, 2)), k=4)
        for ex_k in (True, False):
            m_d, z_d = _PottsMRFGMM.fit_spatial(x_deg, 5, w_deg, reg_frac=0.20, exact_k=ex_k, n_starts=5)
            assert z_d.shape == (80,) and np.all(np.isfinite(m_d.means_)) and np.all(np.isfinite(m_d.covariance_))
            assert np.isfinite(m_d.gmm_ll_) and np.isfinite(m_d.ent_) and np.isfinite(m_d.wss_)
            if ex_k:
                assert len(np.unique(z_d)) == 5

    # Empty W_potts (nnz == 0) -> beta_ == 0.0
    x_3 = np.vstack([rng.normal(-3.0, 0.4, (100, 4)), rng.normal(0.0, 0.4, (100, 4)), rng.normal(3.0, 0.4, (100, 4))])
    m_nw, z_nw = _PottsMRFGMM.fit_spatial(x_3, 3, sp.csr_matrix((300, 300)), exact_k=True)
    assert m_nw.beta_ == 0.0 and adjusted_rand_score(np.repeat([0, 1, 2], 100), z_nw) > 0.98

    # reg_frac in {0.0, 1.0} on rank-deficient X, n_starts in {1, 2, 3, 4, 5}, explicit small n_iter in {0, 1, 5, 8}
    x_rk = np.column_stack([x_3, x_3[:, 0] + 0.5 * x_3[:, 1]])
    w_rk = _knn_potts(rng.uniform(0.0, 20.0, (300, 2)), k=6)
    for rf in (0.0, 1.0):
        m_rf, z_rf = _PottsMRFGMM.fit_spatial(x_rk, 3, w_rk, reg_frac=rf, exact_k=True, n_starts=5)
        assert m_rf.reg_frac_ == rf and np.all(np.isfinite(m_rf.means_)) and len(np.unique(z_rf)) == 3
        assert m_rf.predict_spatial(x_rk, w_rk).shape == (300,)
    for ns in (1, 2, 3, 4, 5):
        m_ns, z_ns = _PottsMRFGMM.fit_spatial(x_rk, 3, w_rk, exact_k=True, n_starts=ns)
        assert len(np.unique(z_ns)) == 3 and 1.5 <= m_ns.beta_ <= 8.0
    for ni in (0, 1, 5, 8):
        m_ni, z_ni = _PottsMRFGMM.fit_spatial(x_rk, 3, w_rk, exact_k=True, n_iter=ni, n_starts=5)
        assert z_ni.shape == (300,) and len(np.unique(z_ni)) == 3
    m_bm, _ = _PottsMRFGMM.fit_spatial(x_rk, 3, w_rk, beta_mult=0.5, exact_k=True)
    assert 1.5 <= m_bm.beta_ <= 8.0
    m_bm0, z_bm0 = _PottsMRFGMM.fit_spatial(x_rk, 3, w_rk, beta_mult=0.0, exact_k=True)
    assert m_bm0.beta_ == 1.5 and len(np.unique(z_bm0)) == 3

    # exact_k=False fit vs predict_spatial parity & closed-form gmm_ll_ consistency
    m_exf, z_exf = _PottsMRFGMM.fit_spatial(x_3, 3, w_rk, reg_frac=0.20, exact_k=False, n_starts=5)
    np.testing.assert_array_equal(m_exf.predict_spatial(x_3, w_rk), z_exf)
    assert np.isfinite(m_exf.gmm_ll_) and abs(m_exf.gmm_ll_ - m_exf.score(x_3) * len(x_3)) < 5.0

    # K > 512 (coreset target expands cleanly to K without shape/index failure)
    coords_bigk = rng.uniform(0.0, 50.0, (540, 2))
    x_bigk = rng.normal(0.0, 1.0, (540, 4))
    w_bigk = _knn_potts(coords_bigk, k=4)
    m_bigk, z_bigk = _PottsMRFGMM.fit_spatial(x_bigk, 520, w_bigk, reg_frac=0.20, exact_k=True, n_iter=2, n_starts=2)
    assert z_bigk.shape == (540,) and len(np.unique(z_bigk)) == 520 and np.all(np.isfinite(m_bigk.means_))

    # Over-specified fixed K=4 on rank-1 bimodal data must keep all K components alive in predict_spatial() for fit==transform parity.
    c_ov = rng.uniform(0.0, 20.0, (400, 2))
    w_ov = _knn_potts(c_ov, k=6)
    x_ov1 = np.where(c_ov[:, 0:1] > 10.0, 1.5, -1.5) + rng.normal(0.0, 0.25, (400, 1))
    x_ov = np.hstack([x_ov1, 0.7 * x_ov1])
    m_ov, z_ov = _PottsMRFGMM.fit_spatial(x_ov, 4, w_ov, reg_frac=0.20, exact_k=True, n_starts=5)
    assert len(np.unique(z_ov)) == 4
    np.testing.assert_array_equal(m_ov.predict_spatial(x_ov, w_ov), z_ov)

    # Large-offset translation invariance (+/-1e8, +1e12) without catastrophic cancellation.
    m_tr0, z_tr0 = _PottsMRFGMM.fit_spatial(x_3, 3, w_rk, reg_frac=0.20, exact_k=True, n_starts=5)
    for off in (1e8, -1e8, 1e12):
        m_tr, z_tr = _PottsMRFGMM.fit_spatial(x_3 + off, 3, w_rk, reg_frac=0.20, exact_k=True, n_starts=5)
        np.testing.assert_array_equal(z_tr, z_tr0)
        assert m_tr.beta_ == pytest.approx(m_tr0.beta_, rel=0.0, abs=1e-12)

    # Tiny-scale input (1e-8) must not collapse coreset leaves to 1, and small scale (1e-3) recovers exact clusters.
    n_tiny, _, _, _, _ = _pca_bisect_coreset(x_3 * 1e-8, 64)
    assert len(n_tiny) == 64
    m_tiny, z_tiny = _PottsMRFGMM.fit_spatial(x_3 * 1e-8, 3, w_rk, reg_frac=0.20, exact_k=True, n_starts=5)
    assert np.all(np.isfinite(m_tiny.means_)) and len(np.unique(z_tiny)) == 3
    _, z_sm = _PottsMRFGMM.fit_spatial(x_3 * 1e-3, 3, w_rk, reg_frac=0.20, exact_k=True, n_starts=5)
    assert adjusted_rand_score(np.repeat([0, 1, 2], 100), z_sm) > 0.99

    # Multi-empty-cluster Lloyd re-seeding must pick distinct prototypes rather than collapsing onto one.
    pts_ll = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]], dtype=np.float64)
    init_ll = np.array([[0.0, 0.0], [100.0, 100.0], [100.0, 100.0]], dtype=np.float64)
    lbl_ll = _weighted_lloyd(pts_ll, np.ones(4, dtype=np.float64), init_ll, max_iter=10)
    assert len(np.unique(lbl_ll)) == 3


def _disjoint_layer_basin_trap(n: int = 4800, seed: int = 201):
    """6-zone cortical strip (L1, wide L2/3, L4, L5, L6, WM) -> 5 domains uniting disjoint L1+WM, with interspersed cell-type variance and edge-pruned islands."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 2.2, n)
    u = rng.uniform(0.0, 1.0, n)
    ang = 0.37
    coords = np.column_stack([
        t * 1000.0 * np.cos(ang) - u * 1000.0 * np.sin(ang),
        t * 1000.0 * np.sin(ang) + u * 1000.0 * np.cos(ang),
    ])
    zone = np.digitize(u, [0.09, 0.49, 0.60, 0.73, 0.88])
    y = np.array([0, 1, 2, 3, 4, 0])[zone]

    z = np.zeros((n, 10), dtype=np.float64)
    z[:, 0] = np.array([+2.6, -0.5, -0.7, -0.9, -1.1])[y] + rng.normal(0.0, 0.35, n)
    u_l23 = (u - 0.29) / 0.20
    s1 = rng.choice([-1.0, 1.0], n)
    s2 = rng.choice([-1.0, 1.0], n)
    z[:, 1] = np.array([0.0, 0.0, -0.4, -0.5, -1.4])[y] + np.where(y == 1, 1.0 * u_l23, 0.0) + 1.2 * s1 + rng.normal(0.0, 0.25, n)
    z[:, 2] = 0.96 * s2 + rng.normal(0.0, 0.25, n)
    m_layer = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [+1.1, 0.0, 0.0, 0.0],
        [-0.2, +0.9, +0.9, 0.0],
        [-0.2, -0.9, -0.9, +0.6],
        [-0.3, 0.0, 0.0, -1.3],
    ])
    z[:, 3:7] = m_layer[y] + rng.normal(0.0, 0.65, (n, 4))
    z[:, 7:] = rng.normal(0.0, 0.35, (n, 3))
    z -= z.mean(axis=0, keepdims=True)
    x = z / (np.sqrt(np.mean(np.sum(z * z, axis=1))) + 1e-12)

    w = _knn_potts(coords, k=8).tolil()
    for i in range(0, 16, 2):
        w[i, :] = 0.0
        w[:, i] = 0.0
    w = w.tocsr()
    w.eliminate_zeros()
    rs = np.asarray(w.sum(axis=1)).ravel()
    w = (sp.diags(np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)) @ w).tocsr()
    return x, w, canonical_cell_order(coords), y, zone


def test_spatial_ward_disjoint_layer_basin_trap():
    """Two-stage spatial-Ward + greedy tied-GMM merge escapes the L1+WM / wide-L2/3 basin trap where feature-only starts stall."""
    x, w, order, y, zone = _disjoint_layer_basin_trap(n=4800, seed=201)
    m0, z0 = _PottsMRFGMM.fit_spatial(x, n_components=5, W_potts=w, reg_frac=0.20, order=order, exact_k=True, n_starts=5)
    e0 = _hard_energy_per_cell(x, w, z0, m0.beta_)
    assert adjusted_rand_score(y, z0) > 0.95
    assert e0 <= _hard_energy_per_cell(x, w, y, m0.beta_) + 1e-3

    # Spatially-disjoint L1 and WM must be united into the same domain.
    l1_mode = int(np.bincount(z0[zone == 0]).argmax())
    wm_mode = int(np.bincount(z0[zone == 5]).argmax())
    assert l1_mode == wm_mode
    assert np.mean(z0[zone == 0] == l1_mode) > 0.95 and np.mean(z0[zone == 5] == wm_mode) > 0.95

    # Exact bit-identity across order shifts q=1..5, order=None, and row permutation.
    for q in range(1, 6):
        mq, zq = _PottsMRFGMM.fit_spatial(x, n_components=5, W_potts=w, reg_frac=0.20, order=np.roll(order, -q), exact_k=True, n_starts=5)
        np.testing.assert_array_equal(zq, z0)
        assert mq.beta_ == m0.beta_
    mn, zn = _PottsMRFGMM.fit_spatial(x, n_components=5, W_potts=w, reg_frac=0.20, order=None, exact_k=True, n_starts=5)
    np.testing.assert_array_equal(zn, z0)
    assert mn.beta_ == m0.beta_

    perm = np.random.default_rng(404).permutation(len(x))
    mp, zp = _PottsMRFGMM.fit_spatial(x[perm], n_components=5, W_potts=w[perm][:, perm].tocsr(), reg_frac=0.20, order=None, exact_k=True, n_starts=5)
    np.testing.assert_array_equal(zp, z0[perm])
    assert mp.beta_ == pytest.approx(m0.beta_, rel=0.0, abs=1e-12)

    # Consistent global-minimum recovery across independent perturbation draws.
    for seed in (200, 202):
        xp, wp, ordp, yp, _ = _disjoint_layer_basin_trap(n=4800, seed=seed)
        _, zp_s = _PottsMRFGMM.fit_spatial(xp, n_components=5, W_potts=wp, reg_frac=0.20, order=ordp, exact_k=True, n_starts=5)
        assert adjusted_rand_score(yp, zp_s) > 0.95

    # > m_target (300) isolated dust cells must neither starve connected tissue nor disable spatial-Ward (exact row-perm invariant).
    x_d, w_d, _, y_d, _ = _disjoint_layer_basin_trap(n=5400, seed=201)
    w_d = w_d.tolil()
    for i in range(300):
        w_d[i, :] = 0.0
        w_d[:, i] = 0.0
    w_d = w_d.tocsr()
    w_d.eliminate_zeros()
    rs_d = np.asarray(w_d.sum(axis=1)).ravel()
    w_d = (sp.diags(np.where(rs_d > 0, 1.0 / np.maximum(rs_d, 1e-12), 0.0)) @ w_d).tocsr()
    md0, zd0 = _PottsMRFGMM.fit_spatial(x_d, n_components=5, W_potts=w_d, reg_frac=0.20, order=None, exact_k=True, n_starts=5)
    assert adjusted_rand_score(y_d[300:], zd0[300:]) > 0.95
    perm_d = np.random.default_rng(777).permutation(len(x_d))
    mdp, zdp = _PottsMRFGMM.fit_spatial(x_d[perm_d], n_components=5, W_potts=w_d[perm_d][:, perm_d].tocsr(), reg_frac=0.20, order=None, exact_k=True, n_starts=5)
    np.testing.assert_array_equal(zdp, zd0[perm_d])
    assert mdp.beta_ == pytest.approx(md0.beta_, rel=0.0, abs=1e-12)

    # 256 duplicate cross-region edges must never overflow int8 and drop adjacency in _mnn_spatial_coarsen.
    x_blk = np.vstack([np.zeros((256, 3), dtype=np.float64), np.ones((256, 3), dtype=np.float64)])
    r_b = np.concatenate([np.arange(255), np.arange(256, 511), np.arange(256)])
    c_b = np.concatenate([np.arange(1, 256), np.arange(257, 512), np.arange(256, 512)])
    w_blk = sp.csr_matrix((np.ones(len(r_b)), (r_b, c_b)), shape=(512, 512))
    w_blk = (w_blk + w_blk.T).tocsr()
    _, _, _, mu_b, sxx_b, idx_b = _pca_bisect_coreset(x_blk, 256, return_idx=True)
    sp_b = _mnn_spatial_coarsen(x_blk, w_blk, mu_b, sxx_b, 256, L_wh=np.eye(3), idx_canon=idx_b)
    assert sp_b is not None and len(sp_b[0]) == 2 and bool(sp_b[3][0, 1])
