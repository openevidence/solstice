
"""Automatic number of domains: exact on flat domains, unchanged by copies, depth and row order, a median on graded tissue."""
import numpy as np
import pytest
import scipy.sparse as sp

from solstice.domains import DomainModel
from solstice.geometry import SpatialComplex
from solstice.resolution import count_from_gains, cut_leaves, domain_count, is_flat, ward_gains


def _tissue(k, side=44, seed=0, contrast=3.5, depth=(300.0, 1200.0)):
    """Blocks of k flat domains, each with its own raised genes."""
    rng = np.random.default_rng([k, seed])
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.05, (side * side, 2))
    nx = int(np.ceil(np.sqrt(k)))
    rows = [k // nx + (1 if r < k % nx else 0) for r in range(nx)]
    r = np.minimum((c[:, 0] / side * nx).astype(int).clip(0), nx - 1)
    m = np.array(rows)[r]
    y = np.cumsum([0] + rows)[r] + np.minimum((c[:, 1] / side * m).astype(int).clip(0), m - 1)
    G = max(200, 12 * k + 20)
    p = rng.gamma(0.5, 1.0, G)
    P = np.tile(p, (k, 1))
    for q in range(k):
        P[q, 12 * q : 12 * q + 12] = contrast * np.maximum(P[q, 12 * q : 12 * q + 12], p.mean())
    P /= P.sum(axis=1, keepdims=True)
    return sp.csr_matrix(rng.poisson(rng.uniform(*depth, len(c))[:, None] * P[y]).astype(np.float32)), c, y


def _count(X, c, samples=None):
    return DomainModel(seed=0).fit(SpatialComplex(c, device="cpu", samples=samples, seed=0), X, n_domains=None).n_domains


@pytest.mark.parametrize("k", [2, 3, 5, 9, 12])
def test_flat_domains_are_counted_exactly(k):
    X, c, _ = _tissue(k)
    assert _count(X, c) == k


def test_copies_and_row_order_change_nothing():
    X, c, _ = _tissue(4, side=30)
    k = _count(X, c)
    w = 1.5 * np.ptp(c[:, 0])
    p = np.random.default_rng(1).permutation(len(c))
    assert k == 4 and _count(X[p], c[p]) == k
    for n in (2, 4):
        assert _count(sp.vstack([X] * n).tocsr(), np.vstack([c + [i * w, 0] for i in range(n)])) == k


def test_many_small_cores_on_a_grid_share_their_domains():
    """Six cores of 144 cells on exact grid places: the folds that are left out must not follow the rows of the grid."""
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(12.0), np.arange(12.0))
    c = np.vstack([np.column_stack([gx.ravel(), gy.ravel()]) + [300.0 * (i % 3), 300.0 * (i // 3)] for i in range(6)])
    y = np.tile((gy.ravel() // 4).astype(int), 6)
    mean = np.full((len(c), 50), 0.8)
    for k in range(3):
        mean[y == k, 10 * k : 10 * k + 10] = 4.5
    model = DomainModel(seed=0)
    out = model.fit(SpatialComplex(c, device="cpu", seed=0), sp.csr_matrix(rng.poisson(mean).astype(np.float32)), n_domains=None)
    assert out.n_domains == 3 and model.count_info_["gains"][2] < 2 * model.count_info_["floor"]


def test_count_rule():
    assert count_from_gains(np.array([1.0, 0.6, 0.5, 0.004, 0.003, 0.002]), 0.003) == (4, True)  # three clear gains, then noise
    k, exact = count_from_gains(0.8 ** np.arange(31), 1e-4)  # an even slope has no true count
    assert not exact and 3 <= k <= 12
    k, exact = count_from_gains(np.array([1.0, 0.9, 0.8, 0.7]), 1e-6)  # every gain is real up to the last leaf: nothing shows where it ends
    assert not exact and k <= 5
    g = np.array([143.0, 99.0, 3.3, 1.3, 0.7, 0.7])  # one gain a hair above noise changes nothing
    assert count_from_gains(g, 1.0)[0] == 3 and is_flat(g, 1.0, 3) and not is_flat(0.8 ** np.arange(31), 1e-4, 5)
    assert not count_from_gains(np.array([1.8, 0.7, 0.6, 0.5]), 1.0)[1]  # nothing stands clear of noise


def test_ward_gains_add_up_to_the_variance_between_leaves():
    rng = np.random.default_rng(0)
    M, w = rng.normal(size=(20, 3)), rng.dirichlet(np.ones(20))
    assert np.isclose(ward_gains(M, w).sum(), np.sum(w[:, None] * (M - w @ M) ** 2))


def _fields(mean, noise=1.0, seed=0):
    """A smoothed field, its unsmoothed values and what light smoothing removed, for a grid of cells with the given mean profile."""
    side = int(np.sqrt(len(mean)))
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    rng = np.random.default_rng(seed)
    dec = SpatialComplex(np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.05, (side * side, 2)), device="cpu", seed=0)
    Z = mean + rng.normal(0, noise, mean.shape)
    smooth = lambda F: dec.solve_resolvent(F, lam=4.0 * dec.h0)  # noqa: E731
    return smooth(Z), Z, Z - dec.solve_resolvent(Z, lam=2.0 * dec.h0), np.arange(len(Z)), smooth


def test_gains_of_real_domains_stand_clear_of_the_noise_floor():
    y = np.repeat([0, 1], 800)
    k, info = domain_count(*_fields(2.0 * y[:, None] * np.array([1.0, 0, 0, 0])))
    assert k == 2 and info["exact"] and info["gains"][0] > 5 * info["floor"] and info["gains"][1] < 3 * info["floor"]


def test_count_does_not_depend_on_the_random_stream():
    side = 40
    x = np.repeat(np.arange(side), side) / side
    three_bands = np.array([[0, 0, 0], [2.0, 0, 0], [0, 1.5, 0]])[np.minimum((3 * x).astype(int), 2)]
    slope = np.column_stack([4.0 * x, 2.0 * np.sin(3.0 * x), np.zeros(side * side)])
    for mean, exact in ((three_bands, True), (slope, False)):
        f = _fields(mean)
        out = [domain_count(*f, stream=s) for s in range(4)]
        assert len({k for k, _ in out}) == 1 and all(i["exact"] == exact and len(i["counts"]) == 1 and i["twins"] <= 64 for _, i in out)
    assert domain_count(*_fields(three_bands))[0] == 3


def test_leaves_are_deterministic_and_cover_all_cells():
    Y = np.random.default_rng(3).normal(size=(5000, 5))
    a, b = (cut_leaves(Y, 40, np.arange(5000)) for _ in range(2))
    assert np.array_equal(a, b) and len(np.unique(a)) == 40

