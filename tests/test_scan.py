"""The search for programs that only a few cells next to each other have, by itself."""
import numpy as np
import scipy.sparse as sp

from solstice.geometry import SpatialComplex
from solstice.scan import MOST, _level, _not_noise, hot_programs


def _search(X, dec, z, known=None):
    """hot_programs on a dense matrix whose genes are equally noisy."""
    n, g = X.shape
    known = np.linalg.qr(np.random.default_rng(9).normal(size=(g, 2)))[0] if known is None else known
    return hot_programs(
        lambda ix: (sp.csr_matrix(X[ix]), np.zeros((len(ix), 1))), np.zeros((1, g)), np.ones(g), np.ones(n), lambda A: X.T @ A, known,
        dec.G0, dec.coords, np.ones(n), z, np.zeros(n, dtype=np.int64), np.arange(n),
    )


def _noise(side=40, genes=300, seed=0):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.05, (side * side, 2))
    return rng.normal(size=(side * side, genes)), SpatialComplex(c, device="cpu", seed=0), (gx.ravel() >= side // 2).astype(np.int64)


def test_noise_has_no_programs():
    found = [len(_search(*_noise(seed=s))[2]["places"]) for s in range(12)]
    assert sum(found) <= 1


def test_the_genes_of_a_small_place_make_a_program_and_do_not_come_back():
    X, dec, z = _noise()
    inside = np.argsort(np.linalg.norm(dec.coords - [10.0, 12.0], axis=1))[:20]
    X[np.ix_(inside, np.arange(30))] += 1.5
    A, programs, info = _search(X, dec, z)
    assert info["places"] and set(info["places"]) <= set(inside.tolist()) and len(info["places"]) == len(set(info["places"])) <= MOST
    v = programs(X.T @ A)[:, 0]
    assert np.sum(v[:30] ** 2) > 0.8 * np.sum(v ** 2)


def test_many_strong_places_end_the_search():
    X, dec, z = _noise()
    rng = np.random.default_rng(3)
    for k in range(40):                         # forty places with genes of their own
        inside = np.argsort(np.linalg.norm(dec.coords - rng.uniform(3, 37, 2), axis=1))[:12]
        X[np.ix_(inside, rng.permutation(300)[:20])] += 3.0
    info = _search(X, dec, z)[2]
    assert len(info["places"]) == len(set(info["places"])) == MOST


def test_level_and_weights():
    rng = np.random.default_rng(1)
    above = [rng.gumbel(size=200).max() > _level(rng.gumbel(size=64), 200) for _ in range(20000)]
    assert 0.005 < np.mean(above) < 0.02
    z2 = np.r_[rng.normal(size=1000) ** 2, np.full(20, 40.0)]
    w = _not_noise(z2)
    assert w[1000:].min() > 0.99 and np.mean(w[:1000]) < 0.1


def test_hot_programs_full_rank_known_returns_empty():
    """When known spans all G genes, the orthogonal complement is zero and hot_programs must not scan float32 round-off noise."""
    X, dec, z = _noise(side=24, genes=16, seed=7)
    A, programs, info = _search(X, dec, z, known=np.eye(16))
    assert A.shape == (len(z), 0) and programs is None and info["hot"] == 0 and info["places"] == [] and info["level"] == 0.0
