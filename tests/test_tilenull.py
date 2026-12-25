
"""Exact null of the tiled spectrum: brute-force covariance, tail formula, false calls on unevenly packed tissue."""
import numpy as np
import pytest
import scipy.sparse as sp

from solstice.geometry import NyquistGrid, SpatialComplex
from solstice.svg import find_svgs
from solstice.tilenull import TileNull, _gauss_rule, log_tail_weighted_chi2


def _band(g):
    kn = np.sqrt(g.k2)
    return (kn > 1.0 / g.L_omega) & (kn <= min(0.45 / g.h0, 0.45 / g.dx)) & g.unique_mask & (~g.real_mask)


@pytest.mark.parametrize("ndim,n,side,cap", [(2, 300, 17.0, 512), (2, 900, 200.0, 32), (3, 400, 7.4, 96)])
def test_covariance_spectrum_matches_brute_force(ndim, n, side, cap):
    rng = np.random.default_rng(3)
    c = rng.uniform(0.0, side, (n, ndim))
    c[: n // 2] *= 0.6
    g = NyquistGrid(c, h0=1.0, L_omega=side, max_dim=cap)
    kv = _band(g)
    v = rng.gamma(2.0, 0.5, n)
    null = TileNull(g, kv, [v])
    basis = np.eye(n)
    tiles = g._welch_tiles if g.use_welch else [(np.arange(n), g._corner_idx, g._corner_w)]
    ks = np.flatnonzero(kv.ravel())[:: max(1, int(kv.sum()) // 12)][:12]
    A = []
    for ids, ix, w in tiles:
        S = np.zeros((int(np.prod(g.shape)), n))
        for q, u in zip(ix, w):
            np.add.at(S, (np.asarray(q), np.asarray(ids)), np.asarray(u))
        A.append(np.fft.rfftn(S.T.reshape((n,) + tuple(g.shape)), axes=tuple(range(1, ndim + 1))).reshape(n, -1)[:, ks])
    A = np.stack(A)  # (tiles, cells, frequencies)
    pos = {k: i for i, k in enumerate(np.flatnonzero(kv.ravel()))}
    for j, k in enumerate(ks):
        R = np.concatenate([A[:, :, j].real, A[:, :, j].imag])
        ev = np.linalg.eigvalsh((R * (v / v.mean())) @ R.T)
        lam, nu = null.lam[0, pos[k]], null.nu[0, pos[k]]
        assert np.isclose(np.sum(lam * nu), ev.sum(), rtol=1e-5)
        assert np.isclose(np.sum(lam**2 * nu), np.sum(ev**2), rtol=1e-4)
        far = ev.sum() + np.array([4.0, 8.0, 12.0]) * np.sqrt(2.0 * np.sum(ev**2))
        exact, three = (log_tail_weighted_chi2(far, np.tile(a, (3, 1)), np.tile(b, (3, 1))) for a, b in ((np.maximum(ev, 0.0), np.ones(len(ev))), (lam, nu)))
        assert np.allclose(three, exact, rtol=0.02)
    if cap == 32:
        assert null.T > 1


def test_tail_formula():
    q = np.array([1.5, 3.0, 8.0, 20.0, 80.0, 400.0])
    assert np.allclose(log_tail_weighted_chi2(q, np.full((6, 2), 0.5)), -q, atol=0.09)
    rng = np.random.default_rng(0)
    lam = np.array([1.0, 0.6, 0.3, 0.05])
    draw = rng.standard_normal((2_000_000, 4)) ** 2 @ lam
    for x in (3.0, 6.0, 10.0, 14.0):
        assert abs(log_tail_weighted_chi2(np.array([x]), lam[None])[0] - np.log(np.mean(draw > x))) < 0.12
    many = rng.gamma(2.0, 1.0, (4, 150))
    x, w = _gauss_rule(np.stack([(many**p).sum(axis=1) for p in range(6)], axis=1))
    for f in (1.3, 1.8, 2.5):
        a, b = log_tail_weighted_chi2(many.sum(axis=1) * f, many), log_tail_weighted_chi2(many.sum(axis=1) * f, x, w)
        assert np.all(np.abs(a - b) <= 0.06 * np.abs(a) + 0.02)


def test_leading_frequencies_hold_the_minimum():
    rng = np.random.default_rng(5)
    c = rng.uniform(0.0, 50.0, (2500, 2))
    c[:1250] *= 0.4
    g = NyquistGrid(c, h0=0.5, L_omega=50.0, max_dim=256)
    kv = _band(g)
    null = TileNull(g, kv, [np.ones(2500)])
    Z = rng.standard_normal((2500, 40))
    Z /= np.sqrt(np.mean(Z**2, axis=0))
    P, squares = g.power_spectrum_batch(Z)[:, kv], (null.products @ Z**2).T
    one = np.ones((40, 1))
    assert np.allclose(null.min_pvalues(P, one, squares), null.min_pvalues(P, one, squares, n_top=null.M), rtol=1e-9)


def test_marks_crowded_into_one_tile_are_judged_as_such():
    """Twenty equal marks at random places, but eight of them in one corner: the tile that holds them makes the power uneven, not a stripe."""
    rng = np.random.default_rng(8)
    c = rng.uniform(0.0, 200.0, (4000, 2))
    g = NyquistGrid(c, h0=1.0, L_omega=200.0, max_dim=32)
    kv = _band(g)
    null = TileNull(g, kv, [np.ones(4000)])
    corner, Z = np.flatnonzero((c < 40.0).all(axis=1)), np.zeros((4000, 200))
    for j in range(200):
        Z[np.r_[rng.choice(corner, 8, replace=False), rng.choice(4000, 12, replace=False)], j] = 1.0
    Z -= Z.mean(axis=0)
    p = null.min_pvalues(g.power_spectrum_batch(Z, mean=np.ones(4000))[:, kv], np.ones((200, 1)), (null.products @ Z**2).T)
    assert null.T > 8 and np.mean(p < 0.05) < 0.08 and p.min() > 1e-4


@pytest.mark.parametrize("form", ["counts", "detected", "log"])
def test_uneven_packing_makes_no_stripes(form):
    rng = np.random.default_rng(33)
    n = 4000
    c = rng.uniform(0.0, n**0.5, (n, 2))
    c[: n // 2] *= 0.35
    X = sp.csr_matrix(rng.poisson(np.outer(rng.lognormal(0, 0.4, n), 0.5 * rng.gamma(2, 0.5, 400))).astype(np.float32))
    if form == "detected":
        X.data = np.ones_like(X.data)
    if form == "log":
        X = X.multiply(1e4 / np.maximum(np.asarray(X.sum(axis=1)), 1)).tocsr()
        X.data = np.log1p(X.data)
    t = find_svgs(SpatialComplex(c, device="cpu", seed=0), X, seed=0)
    p = t.table["p_periodic_whittle"].to_numpy()
    assert int(np.sum(t.qvals < 0.05)) <= 1
    assert np.mean(p < 0.05) < 0.09 and np.mean(p < 0.01) < 0.03


def test_equal_depth_cells_singular_variance_shares_calibrated():
    """Equal-depth counts, equal-detection 0/1, and mixed-equal-depth sections must not collapse null spectrum."""
    from solstice import SpatialComplex, find_svgs

    rng = np.random.default_rng(0)
    coords = rng.uniform(0.0, 50.0, (2500, 2))
    dec = SpatialComplex(coords, device="cpu", seed=0)

    # 1. Equal-depth multinomial counts (depth = 1000 in every cell)
    p = rng.gamma(0.7, 1.0, 200)
    p /= p.sum()
    X_eq = sp.csr_matrix(rng.multinomial(1000, p, size=2500).astype(np.float32))
    r_cnt = find_svgs(dec, X_eq, seed=0)
    assert int(np.sum(r_cnt.qvals < 0.05)) <= 1, f"Equal-depth count null inflated: {(r_cnt.qvals < 0.05).sum()}/200"

    # 2. Equal-detection binary 0/1 (exactly 40 genes detected per cell)
    B_eq = np.zeros((2500, 200), dtype=np.float32)
    for i in range(2500):
        B_eq[i, rng.choice(200, 40, replace=False)] = 1.0
    r_bin = find_svgs(dec, sp.csr_matrix(B_eq), seed=0)
    assert int(np.sum(r_bin.qvals < 0.05)) <= 1, f"Equal-detection binary null inflated: {(r_bin.qvals < 0.05).sum()}/200"

    # 3. Two sections where only section 0 has equal depth
    c2 = np.vstack([coords[:1250], coords[1250:]])
    samp = np.array([0] * 1250 + [1] * 1250)
    X_s1 = rng.poisson(np.outer(rng.lognormal(np.log(1000.0), 0.4, 1250), p)).astype(np.float32)
    X_mix = sp.vstack([X_eq[:1250], sp.csr_matrix(X_s1)], format="csr")
    dec2 = SpatialComplex(c2, samples=samp, device="cpu", seed=0)
    r_mix = find_svgs(dec2, X_mix, seed=0)
    assert int(np.sum(r_mix.qvals < 0.05)) <= 1, f"Mixed equal-depth section null inflated: {(r_mix.qvals < 0.05).sum()}/200"
