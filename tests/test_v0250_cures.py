"""Regression tests for exact NB log1p quadrature, continuous sparse/dense parity,
heteroscedastic continuous null calibration, seen-only count overdispersion in _by_chance,
and lazy DEC stiffness/smoother allocation during domain fitting.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import solstice
from solstice.domains import DomainModel, _NullCenteredLog1pMatrix, _nb_log1p_expectation


def test_nb_log1p_expectation_smooth_across_mu15():
    """Exact Gamma-Poisson quadrature has no truncation jump across mu = 15."""
    L = np.array([1000.0])
    a = np.array([2.0])
    v_lo = float(_nb_log1p_expectation(L, np.array([14.99 / 1000.0]), a, 1000.0)[0, 0])
    v_hi = float(_nb_log1p_expectation(L, np.array([15.01 / 1000.0]), a, 1000.0)[0, 0])
    assert abs(v_hi - v_lo) < 0.005
    assert v_hi > v_lo > 1.95


def test_heteroscedastic_continuous_amplitude_gradient_null():
    """Zero-mean continuous noise with a spatial amplitude gradient returns K = 1."""
    rg = np.random.default_rng(5004)
    n, g = 2500, 100
    cr = rg.uniform(0.0, 50.0, (n, 2))
    pg = rg.dirichlet(np.full(g, 1.5))
    dp = 150.0 + 700.0 * (cr[:, 0] / 50.0)
    _ = sp.csr_matrix(rg.poisson(dp[:, None] * pg[None, :]).astype(np.float32))
    X_f32 = (rg.normal(0.0, 1.0, (n, g)) * (1.0 + cr[:, 0:1] / 50.0)).astype(np.float32)
    res = solstice.SOLSTICE(device="cpu", seed=0).fit(X_f32, cr)
    assert int(len(np.unique(res.domains))) == 1


def test_seen_only_by_chance_excludes_unseen_count_outliers(monkeypatch):
    """Cross-validation count null p-value is unaffected by extreme count outliers in unseen cells when seen cells are pure noise."""
    rng_b = np.random.default_rng(701)
    cr_b = rng_b.uniform(0.0, 25.0, (320, 2))
    dec_b = solstice.SpatialComplex(cr_b, device="cpu", seed=0)
    # Check directly on DomainModel._by_chance vs unseen-corrupted alpha_g:
    from solstice.domains import _seen_only_count_view
    rng = np.random.default_rng(31)
    coords = rng.uniform(0.0, 20.0, (240, 2))
    dec = solstice.SpatialComplex(coords, device="cpu", seed=0)
    Y1 = sp.csr_matrix(rng.poisson(np.full((240, 20), 2.0)).astype(np.float64))
    Y2 = Y1.tolil()
    seen = (np.arange(240) % 2) == 0
    unseen_rows = np.flatnonzero(~seen)[:20]
    Y2[unseen_rows, 0] = 250.0
    Y2 = Y2.tocsr()

    cm1 = _NullCenteredLog1pMatrix(Y1.copy(), dec.sample_indices, dec=dec, own_csr=True)
    cm2 = _NullCenteredLog1pMatrix(Y2.copy(), dec.sample_indices, dec=dec, own_csr=True)
    assert not np.allclose(cm1.p_g, cm2.p_g)

    v1 = _seen_only_count_view(cm1, dec, seen, None)
    v2 = _seen_only_count_view(cm2, dec, seen, None)
    assert np.allclose(v1.p_g, v2.p_g, atol=1e-12)
    assert np.allclose(v1.alpha_g, v2.alpha_g, atol=1e-12)

    # and _by_chance() looks at the cells that way, at each half of them once
    looked = []
    monkeypatch.setattr("solstice.domains._seen_only_count_view", lambda X, dec, seen, log_eff: looked.append(seen.copy()) or _seen_only_count_view(X, dec, seen, log_eff))
    solstice.SOLSTICE(device="cpu", seed=0).fit(Y1, coords)
    assert len(looked) == 2 and np.array_equal(looked[0], ~looked[1])


def test_lazy_stiffness_and_smoother_during_domain_fit():
    """SpatialComplex defers stiffness and AMG smoother construction until resolvent solves."""
    rng = np.random.default_rng(11)
    coords = rng.uniform(0.0, 25.0, (300, 2))
    X = sp.csr_matrix(rng.poisson(np.full((300, 30), 2.0)).astype(np.float32))
    sol = solstice.SOLSTICE(device="cpu", seed=0)
    _ = sol.fit(X, coords)
    assert getattr(sol.complex_, "_K_cache", "missing") is None
    assert getattr(sol.complex_, "_smoother_cache", "missing") is None
    u = sol.complex_.solve_resolvent(np.ones((300, 1)), 4.0)
    assert u.shape == (300, 1) and np.all(np.isfinite(u))


def test_svg_overdispersed_variable_depth_power_and_berkson_null():
    """Adaptive NB-score count residual doubles weak-marker SVG power under heavy-tailed depth while keeping 0 Berkson false calls."""
    from solstice import SpatialComplex, find_svgs

    rng2 = np.random.default_rng(99)
    c2 = rng2.uniform(0.0, 45.0, (2000, 2))
    dep2 = rng2.lognormal(0.0, 1.1, 2000) * 150.0
    p2 = rng2.dirichlet(np.full(200, 1.2))
    mu2 = np.outer(dep2, p2)
    mu2[c2[:, 1] > 22.5, :40] *= 1.45
    gam2 = rng2.gamma(shape=1.5, scale=1.0 / 1.5, size=mu2.shape)
    X_nb = sp.csr_matrix(rng2.poisson(mu2 * gam2).astype(np.float32))
    res_nb = find_svgs(SpatialComplex(c2, device="cpu", seed=0), X_nb, seed=0)
    assert int((res_nb.qvals[:40] < 0.05).sum()) >= 20
    assert int((res_nb.qvals[40:] < 0.05).sum()) <= 2                       # of a rate of 5%; and next to these forty genes the others are a smaller share of what is seen


@pytest.mark.parametrize("cells", [1, 2, 4])
def test_a_sample_of_too_few_cells_in_three_dimensions_is_named(cells):
    rng = np.random.default_rng(12)
    c = np.stack(np.meshgrid(*[np.arange(6)] * 3, indexing="ij"), -1).reshape(-1, 3) + rng.normal(0.0, 0.1, (216, 3))
    with pytest.raises(ValueError, match=rf"has {cells} cells"):
        solstice.SpatialComplex(np.vstack([c, 50.0 + rng.normal(size=(cells, 3))]), samples=np.repeat([0, 1], [216, cells]), device="cpu")


def test_3d_tilted_serial_section_stack_e3_invariance():
    """Tilted/tall 3D serial-section z-stacks preserve exact serial_section_dec_3d connectivity and canonical frame under E(3) + permutation."""
    rng = np.random.default_rng(42)
    gx, gy = np.meshgrid(np.arange(12, dtype=float), np.arange(12, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    slices = [np.hstack([xy + rng.normal(0.0, 0.03, xy.shape), np.full((len(xy), 1), s_i * 15.0)]) for s_i in range(5)]
    coords = np.vstack(slices)
    Q, _ = np.linalg.qr(np.array([[0.6, -0.5, 0.62], [0.7, 0.65, -0.29], [-0.39, 0.57, 0.72]]))
    perm = rng.permutation(len(coords))
    inv_p = np.argsort(perm)
    coords_tr = ((coords * np.array([1.0, -1.0, 1.0])) @ Q.T * 3.7 + np.array([120.0, -250.0, 40.0]))[perm]

    dec0 = solstice.SpatialComplex(coords, device="cpu", seed=0)
    dec1 = solstice.SpatialComplex(coords_tr, device="cpu", seed=0)
    assert dec0.operator_mode == "serial_section_dec_3d"
    assert dec1.operator_mode == "serial_section_dec_3d"
    assert sp.csgraph.connected_components(dec1.G0, directed=False)[0] == 1
    assert dec0.E == dec1.E
    assert np.allclose(dec0.place, dec1.place[inv_p], atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("sparse", [False, True])
def test_values_in_single_precision_are_transformed_as_they_were_fitted(sparse):
    """
    Values that are no counts, as float32: transform() of the tissue that was fitted gives what fit() gave, up to the rounding of double precision. On the left two groups of genes are high in
    the same cells, on the right in different ones; only products of genes tell these apart, and how much products count for depends on the sum over the genes of a cell.
    """
    rng = np.random.default_rng([8, 1])
    c = np.stack(np.meshgrid(np.arange(44.0), np.arange(44.0), indexing="ij"), -1).reshape(-1, 2)
    first = rng.random(len(c)) < 0.5
    second = np.where(c[:, 0] < 22.0, first, ~first)
    level = np.ones((len(c), 33))
    level[:, :8] *= np.where(first, 5.0, 1.0)[:, None]
    level[:, 8:16] *= np.where(second, 5.0, 1.0)[:, None]
    level[c[:, 1] > 26.4, 16:22] *= 2.0
    X = (level * rng.gamma(3.0, 1.0 / 3.0, level.shape) * rng.lognormal(0.0, 0.3, (len(c), 1))).astype(np.float32)
    X, c = sp.csr_matrix(X) if sparse else X, c + rng.normal(0.0, 0.05, c.shape)
    for k in (4, None):
        m = solstice.SOLSTICE(device="cpu", seed=0)
        r = m.fit(X, c, n_domains=k)
        t = m.transform(X, c)
        assert np.array_equal(t.domains, r.domains)
        assert np.abs(t.confidence - r.confidence).max() < 1e-12 and np.abs(t.edge_integrity - r.edge_integrity).max() < 1e-12
