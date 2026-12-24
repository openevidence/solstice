"""Regression tests for 2D Delaunay void-triangle filtering without stranding edges."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree

from solstice import SpatialComplex
from solstice.geometry import canonical_cell_order
from solstice.svg import find_svgs


def test_exact_delaunay_2d_excludes_void_triangles_from_stiffness():
    """Kept boundary edges must match the isolated block and not inherit void-triangle stiffness."""
    xs, ys = np.meshgrid(np.arange(6) * 10.0, np.arange(4) * 10.0)
    bot = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)

    # Top block separated by a wide lumen (> void_cut)
    xs_t, ys_t = np.meshgrid(np.arange(6) * 10.0, np.arange(4) * 10.0)
    top_near = np.column_stack([xs_t.ravel(), ys_t.ravel() + 65.0]).astype(np.float64)
    top_far = np.column_stack([xs_t.ravel(), ys_t.ravel() + 95.0]).astype(np.float64)

    dec_bot = SpatialComplex(bot, device="cpu", seed=0)
    dec_near = SpatialComplex(np.vstack([bot, top_near]), device="cpu", seed=0)
    dec_far = SpatialComplex(np.vstack([bot, top_far]), device="cpu", seed=0)

    # Boundary edge (20, 21) on the top edge of the bottom block (x=20..30, y=30)
    u_target, v_target = 20, 21
    idx_bot = np.where((dec_bot.edges[:, 0] == u_target) & (dec_bot.edges[:, 1] == v_target))[0]
    idx_near = np.where((dec_near.edges[:, 0] == u_target) & (dec_near.edges[:, 1] == v_target))[0]
    idx_far = np.where((dec_far.edges[:, 0] == u_target) & (dec_far.edges[:, 1] == v_target))[0]
    assert len(idx_bot) == 1 and len(idx_near) == 1 and len(idx_far) == 1

    w_bot = float(dec_bot.star1[idx_bot[0]])
    w_near = float(dec_near.star1[idx_near[0]])
    w_far = float(dec_far.star1[idx_far[0]])
    assert np.isclose(w_bot, 0.5, rtol=1e-12, atol=1e-12), f"Expected exact 0.5 boundary cotangent weight, got {w_bot:.6f}"
    assert np.isclose(w_near, w_bot, rtol=1e-12, atol=1e-12), (
        f"Void-triangle stiffness leaked into boundary edge weight (near vs bot): {w_near:.6f} vs {w_bot:.6f}"
    )
    assert np.isclose(w_far, w_bot, rtol=1e-12, atol=1e-12), (
        f"Void-triangle stiffness leaked into boundary edge weight (far vs bot): {w_far:.6f} vs {w_bot:.6f}"
    )


def _node_conductances(dec: SpatialComplex) -> np.ndarray:
    cond = np.zeros(dec.N, dtype=np.float64)
    np.add.at(cond, dec.edges[:, 0], dec.star1)
    np.add.at(cond, dec.edges[:, 1], dec.star1)
    return cond


def _good_tri_counts(coords2d: np.ndarray, dec: SpatialComplex) -> np.ndarray:
    N = coords2d.shape[0]
    tree = cKDTree(coords2d)
    dk, _ = tree.query(coords2d, k=min(5, N), workers=-1)
    r_char = float(np.percentile(dk[:, -1], 95))
    void_cut = max(1.5 * r_char, 2.2 * dec.h0)
    ord_c = canonical_cell_order(coords2d)
    tri = Delaunay(coords2d[ord_c])
    simplices = ord_c[tri.simplices]
    p0, p1, p2 = coords2d[simplices[:, 0]], coords2d[simplices[:, 1]], coords2d[simplices[:, 2]]
    e_max_tri = np.maximum.reduce([
        np.linalg.norm(p1 - p0, axis=1),
        np.linalg.norm(p2 - p1, axis=1),
        np.linalg.norm(p0 - p2, axis=1),
    ])
    good_tri = e_max_tri <= void_cut
    st = simplices[good_tri]
    e_tri_u = np.concatenate([st[:, 0], st[:, 1], st[:, 2]])
    e_tri_v = np.concatenate([st[:, 1], st[:, 2], st[:, 0]])
    eu, ev = np.minimum(e_tri_u, e_tri_v), np.maximum(e_tri_u, e_tri_v)
    T_cnt = sp.csr_matrix((np.ones(len(eu), dtype=np.int32), (eu, ev)), shape=(N, N))
    return np.asarray(T_cnt[dec.edges[:, 0], dec.edges[:, 1]]).ravel()


def test_exact_delaunay_2d_disconnected_mixed_density_invariance():
    """Adding a disconnected denser island across a void must leave sparse-island axis-aligned star1 unchanged."""
    xd, yd = np.meshgrid(np.arange(40, dtype=np.float64), np.arange(40, dtype=np.float64))
    dense = np.column_stack([xd.ravel(), yd.ravel()])
    xs, ys = np.meshgrid(np.arange(20, dtype=np.float64) * 2.0, np.arange(20, dtype=np.float64) * 2.0 + 59.0)
    sparse = np.column_stack([xs.ravel(), ys.ravel()])
    n_d = len(dense)

    dec_sp = SpatialComplex(sparse, device="cpu", seed=0)
    dec_cb = SpatialComplex(np.vstack([dense, sparse]), device="cpu", seed=0)

    # Compare all axis-aligned lattice edges (length 2.0), avoiding co-circular diagonal flips in Qhull.
    sp_axis = {
        (int(u), int(v)): float(w)
        for (u, v), el, w in zip(dec_sp.edges, dec_sp.elen, dec_sp.star1)
        if np.isclose(el, 2.0, rtol=1e-9, atol=1e-9)
    }
    cb_axis = {
        (int(u - n_d), int(v - n_d)): float(w)
        for (u, v), el, w in zip(dec_cb.edges, dec_cb.elen, dec_cb.star1)
        if u >= n_d and v >= n_d and np.isclose(el, 2.0, rtol=1e-9, atol=1e-9)
    }
    assert len(sp_axis) == 2 * 20 * 19
    assert set(sp_axis.keys()) == set(cb_axis.keys())

    w_sp = np.array([sp_axis[k] for k in sorted(sp_axis)])
    w_cb = np.array([cb_axis[k] for k in sorted(cb_axis)])
    assert np.allclose(w_cb, w_sp, rtol=1e-12, atol=1e-12)
    assert np.isclose(sp_axis[(10, 11)], 0.5, rtol=1e-12, atol=1e-12)
    assert np.isclose(cb_axis[(10, 11)], 0.5, rtol=1e-12, atol=1e-12)


def test_exact_delaunay_2d_tear_suppressed_and_monotone_signed_cot():
    """Tear edges must stay below main's 0.50, dropping a triangle must not jump star1 up, and signed cot cancels."""
    # 1. 2.0-wide tear between two 10x10 unit lattices (void_cut = 2.2)
    x1, y1 = np.meshgrid(np.arange(10, dtype=np.float64), np.arange(10, dtype=np.float64))
    b1 = np.column_stack([x1.ravel(), y1.ravel()])
    b2 = np.column_stack([x1.ravel(), y1.ravel() + 11.0])
    tear = np.vstack([b1, b2])
    dec_t = SpatialComplex(tear, device="cpu", seed=0)
    ng_t = _good_tri_counts(tear, dec_t)
    cross = (dec_t.edges[:, 0] < 100) ^ (dec_t.edges[:, 1] < 100)
    assert int(np.sum(cross)) == 10
    assert np.all(ng_t[cross] == 0)
    assert np.all(dec_t.star1[cross] < 0.50)
    a_cross = 0.5 * (dec_t.star0[dec_t.edges[cross, 0]] + dec_t.star0[dec_t.edges[cross, 1]])
    expected_cross = np.clip(np.sqrt(a_cross) / dec_t.elen[cross], 0.05, 20.0)
    assert np.allclose(dec_t.star1[cross], expected_cross, rtol=1e-12, atol=1e-12)

    # 2. Monotonicity: dropping a flanking acute triangle across void_cut must not jump star1 upward
    # Surrounding unit grid stabilizes h0=1.0 and void_cut=2.2 far from the test diamond.
    gx, gy = np.meshgrid(np.arange(12, dtype=np.float64) + 10.0, np.arange(12, dtype=np.float64))
    bg = np.column_stack([gx.ravel(), gy.ravel()])

    def _build_diamond(y_low: float) -> tuple[float, int]:
        pts = np.vstack([
            np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [0.5, -y_low]], dtype=np.float64),
            bg,
        ])
        dec_d = SpatialComplex(pts, device="cpu", seed=0)
        idx = np.where((dec_d.edges[:, 0] == 0) & (dec_d.edges[:, 1] == 1))[0]
        assert len(idx) == 1
        ng_d = _good_tri_counts(pts, dec_d)
        return float(dec_d.star1[idx[0]]), int(ng_d[idx[0]])

    # Surrounding 12x12 unit grid gives h0=1.0, r_char~1.795, void_cut~2.692.
    # For y_low = 2.4, side length is sqrt(0.25 + 5.76) = 2.452 <= 2.692 (kept, acute apex).
    # For y_low = 2.8, side length is sqrt(0.25 + 7.84) = 2.844 > 2.692 (dropped).
    w_kept, ng_kept = _build_diamond(2.4)
    w_drop, ng_drop = _build_diamond(2.8)
    assert ng_kept == 2 and ng_drop == 1
    assert w_drop <= w_kept + 1e-12, f"Dropping flanking triangle jumped star1 upward: {w_kept:.6f} -> {w_drop:.6f}"

    # 3. Signed Delaunay cancellation: obtuse (120 deg, cot < 0) + acute (53.13 deg, cot > 0), sum < 180, both <= void_cut
    pts_sc = np.vstack([
        np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5 / np.sqrt(3.0)], [0.5, -1.0]], dtype=np.float64),
        bg,
    ])
    dec_sc = SpatialComplex(pts_sc, device="cpu", seed=0)
    idx_sc = np.where((dec_sc.edges[:, 0] == 0) & (dec_sc.edges[:, 1] == 1))[0]
    assert len(idx_sc) == 1
    ng_sc = _good_tri_counts(pts_sc, dec_sc)
    assert int(ng_sc[idx_sc[0]]) == 2
    du1 = pts_sc[0] - pts_sc[2]
    dv1 = pts_sc[1] - pts_sc[2]
    cot1 = float(np.dot(du1, dv1) / abs(du1[0] * dv1[1] - du1[1] * dv1[0]))
    du2 = pts_sc[0] - pts_sc[3]
    dv2 = pts_sc[1] - pts_sc[3]
    cot2 = float(np.dot(du2, dv2) / abs(du2[0] * dv2[1] - du2[1] * dv2[0]))
    assert cot1 < 0.0 and cot2 > 0.0
    w_signed = 0.5 * (cot1 + cot2)
    w_clamped_before = 0.5 * (max(cot1, 0.0) + max(cot2, 0.0))
    assert w_signed > 0.05 and w_signed < w_clamped_before
    assert np.isclose(float(dec_sc.star1[idx_sc[0]]), w_signed, rtol=1e-10, atol=1e-10)


def test_exact_delaunay_2d_no_stranded_low_conductance_nodes():
    """Kept edges with zero surviving flanking triangles must not collapse to the bare 0.05 floor."""
    rng = np.random.default_rng(11)
    coords_u = rng.uniform(0.0, 100.0, size=(5000, 2))
    dec_u = SpatialComplex(coords_u, device="cpu", seed=0)
    assert np.all((dec_u.star1 >= 0.05) & (dec_u.star1 <= 20.0))
    n_good_u = _good_tri_counts(coords_u, dec_u)
    if np.any(n_good_u == 0):
        assert float(np.median(dec_u.star1[n_good_u == 0])) > 0.25
        assert float(np.min(dec_u.star1[n_good_u == 0])) > 0.05
    cond_u = _node_conductances(dec_u)
    med_u = float(np.median(cond_u))
    assert int(np.sum(cond_u < 0.10 * med_u)) <= int(0.001 * len(coords_u))

    # Heterogeneous multi-density cloud (3x density contrast + lumen gap)
    rng_h = np.random.default_rng(19)
    dense = rng_h.uniform([0.0, 0.0], [50.0, 100.0], size=(3000, 2))
    sparse = rng_h.uniform([65.0, 0.0], [115.0, 100.0], size=(1000, 2))
    coords_h = np.vstack([dense, sparse])
    dec_h = SpatialComplex(coords_h, device="cpu", seed=0)
    assert np.all((dec_h.star1 >= 0.05) & (dec_h.star1 <= 20.0))
    n_good_h = _good_tri_counts(coords_h, dec_h)
    if np.any(n_good_h == 0):
        assert float(np.median(dec_h.star1[n_good_h == 0])) > 0.25
        assert float(np.min(dec_h.star1[n_good_h == 0])) > 0.05
    cond_h = _node_conductances(dec_h)
    med_h = float(np.median(cond_h))
    # Bounded low-conductance tail even with 3x density contrast and lumen gap
    assert int(np.sum(cond_h < 0.10 * med_h)) <= int(0.005 * len(coords_h))


def test_exact_delaunay_2d_void_filter_scale_invariance():
    """2D void-triangle stiffness filtering and FV fallback must be coordinate-scale invariant."""
    rng = np.random.default_rng(29)
    left = rng.uniform([0.0, 0.0], [40.0, 40.0], size=(300, 2))
    right = rng.uniform([60.0, 0.0], [100.0, 40.0], size=(300, 2))
    coords = np.vstack([left, right])

    dec_base = SpatialComplex(coords, device="cpu", seed=0)
    for scale in (1e-6, 1e-3, 1e3, 1e6):
        dec_s = SpatialComplex(coords * scale, device="cpu", seed=0)
        assert np.array_equal(dec_s.edges, dec_base.edges)
        assert np.allclose(dec_s.star1, dec_base.star1, rtol=1e-10, atol=1e-12)


def test_exact_delaunay_2d_void_filter_dense_gaussian_svg_null():
    """Non-lattice uniform cloud under dense Gaussian null must stay at 0 false SVG discoveries."""
    rng = np.random.default_rng(37)
    coords = rng.uniform(0.0, 100.0, size=(4000, 2))
    dec = SpatialComplex(coords, device="cpu", seed=0)
    X_null = rng.normal(0.0, 1.0, size=(len(coords), 200))
    svg = find_svgs(dec, X_null, seed=0)
    assert int((svg.qvals < 0.05).sum()) == 0
    assert np.all(np.isfinite(svg.pvals))
