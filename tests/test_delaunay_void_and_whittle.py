"""Regression tests for 2D Delaunay void-triangle filtering, E==0 guard, and Whittle Nyquist/real-mode calibration."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from solstice import SOLSTICE, SpatialComplex
from solstice.domains import DomainModel
from solstice.geometry import NyquistGrid
from solstice.svg import find_svgs


def test_exact_delaunay_2d_excludes_void_triangles_from_stiffness():
    """Kept boundary edges must not inherit cotangent stiffness from void triangles spanning a lumen."""
    xs, ys = np.meshgrid(np.arange(6) * 10.0, np.arange(4) * 10.0)
    bot = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)

    # Top block separated by a wide lumen (> void_cut)
    xs_t, ys_t = np.meshgrid(np.arange(6) * 10.0, np.arange(4) * 10.0)
    top_near = np.column_stack([xs_t.ravel(), ys_t.ravel() + 65.0]).astype(np.float64)
    top_far = np.column_stack([xs_t.ravel(), ys_t.ravel() + 95.0]).astype(np.float64)

    dec_near = SpatialComplex(np.vstack([bot, top_near]), device="cpu", seed=0)
    dec_far = SpatialComplex(np.vstack([bot, top_far]), device="cpu", seed=0)

    # Find boundary edge (2, 3) on the top edge of the bottom block (x=20..30, y=30)
    # In meshgrid(x, y): index = iy * 6 + ix -> iy=3, ix=2 is 20, iy=3, ix=3 is 21
    u_target, v_target = 20, 21
    idx_near = np.where((dec_near.edges[:, 0] == u_target) & (dec_near.edges[:, 1] == v_target))[0]
    idx_far = np.where((dec_far.edges[:, 0] == u_target) & (dec_far.edges[:, 1] == v_target))[0]
    assert len(idx_near) == 1 and len(idx_far) == 1

    w_near = float(dec_near.star1[idx_near[0]])
    w_far = float(dec_far.star1[idx_far[0]])
    assert np.isclose(w_near, w_far, rtol=1e-12, atol=1e-12), (
        f"Void-triangle stiffness leaked into boundary edge weight: {w_near:.6f} vs {w_far:.6f}"
    )


def test_spherical_charbonnier_at_handles_zero_edges():
    """_spherical_charbonnier_at must not crash with IndexError when dec.E == 0."""
    rng = np.random.default_rng(3)
    coords = rng.uniform(0.0, 100.0, size=(24, 2))
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dec.edges = np.zeros((0, 2), dtype=np.int64)
    dec.elen = np.zeros(0, dtype=np.float64)
    dec.E = 0
    dec.star1 = np.zeros(0, dtype=np.float64)
    dec.K = sp.csr_matrix((dec.N, dec.N), dtype=np.float64)
    dec.G0 = sp.csr_matrix((dec.N, dec.N), dtype=np.float64)
    dec._lu_cache.clear()

    dm = DomainModel(seed=0)
    M_lift = rng.normal(0.0, 1.0, size=(dec.N, 8))
    U_at, U_h1, v_edge = dm._spherical_charbonnier_at(dec, M_lift, lam_star=dec.h0)
    assert U_at.shape == M_lift.shape
    assert U_h1.shape == M_lift.shape
    assert len(v_edge) == 0


def test_nyquist_grid_unique_real_modes_and_coarse_dx_svg_null():
    """Verify exact rfftn DOF partitioning (2D & 3D) and SVG null calibration when grid.dx > h0."""
    rng = np.random.default_rng(9)
    # 2D grid DOF check
    c2 = rng.uniform(0.0, 100.0, size=(120, 2))
    g2 = NyquistGrid(c2, h0=5.0, L_omega=141.4)
    dof2 = 2 * int(np.sum(g2.unique_mask & (~g2.real_mask))) + int(np.sum(g2.unique_mask & g2.real_mask))
    assert dof2 == int(np.prod(g2.shape))

    # 3D grid DOF check
    c3 = rng.uniform(0.0, 40.0, size=(120, 3))
    g3 = NyquistGrid(c3, h0=5.0, L_omega=69.3)
    dof3 = 2 * int(np.sum(g3.unique_mask & (~g3.real_mask))) + int(np.sum(g3.unique_mask & g3.real_mask))
    assert dof3 == int(np.prod(g3.shape))

    # Large-span domain forcing grid.dx > 0.5 * h0 (max_dim=512 exceeded)
    xs, ys = np.meshgrid(np.arange(12) * 10.0, np.arange(12) * 10.0)
    patch1 = np.column_stack([xs.ravel(), ys.ravel()])
    patch2 = patch1 + np.array([7000.0, 0.0])  # L_omega > 700 * h0 -> grid.dx > h0
    coords_wide = np.vstack([patch1, patch2]) + rng.uniform(-1.0, 1.0, (288, 2))
    dec_wide = SpatialComplex(coords_wide, device="cpu", seed=0)
    gw = NyquistGrid(dec_wide.coords, dec_wide.h0, dec_wide.L_omega)
    assert gw.dx > dec_wide.h0

    X_null = rng.normal(0.0, 1.0, size=(len(coords_wide), 60))
    svg = find_svgs(dec_wide, X_null, seed=0)
    assert int((svg.qvals < 0.05).sum()) == 0
    assert np.all(np.isfinite(svg.pvals))
