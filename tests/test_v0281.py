"""v0.28.1: the same answers as before, in large tissues without looking on and on for more domains, and in doubtful ones only if they do not hang on one draw."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import solstice
from solstice import SpatialComplex, canonical, domains
from solstice.svg import find_svgs


def _halves(seed: int, apart: float) -> tuple[np.ndarray, np.ndarray]:
    """900 cells with about 40 molecules each; the genes of those on the right differ by so much (as a logarithm)."""
    rng = np.random.default_rng([2811, seed])
    c = rng.uniform(0, 30.0, (900, 2))
    p = rng.dirichlet(np.full(30, 0.8))
    q = p * np.exp(apart * rng.normal(size=30))
    return rng.poisson(40 * np.stack([p, q / q.sum()])[(c[:, 0] > 15).astype(int)]).astype(float), c


@pytest.mark.parametrize("seed", [352, 1531, 1780])
def test_what_only_one_way_to_halve_the_cells_shows_is_no_domain(seed):
    """Where nothing differs, one draw of the cells that say what others should be finds something in one of hundreds of tissues. Others do not find it again."""
    X, c = _halves(seed, 0.0)
    m = domains.DomainModel(seed=0)
    assert m.fit(SpatialComplex(c, device="cpu"), X).n_domains == 1 and m.cv_pval_ > 0.01


@pytest.mark.parametrize("seed", [779, 1354])
def test_faint_domains_that_every_draw_shows_are_found_however_the_tissue_lies(seed):
    X, c = _halves(seed, 0.25)
    m = domains.DomainModel(seed=0)
    found = m.fit(SpatialComplex(c, device="cpu"), X)
    assert found.n_domains == 2 and 1e-4 < m.cv_pval_ < 0.01                                # so more than one draw was asked
    rng = np.random.default_rng(seed)
    t = 1.234
    for turn in (np.eye(2), np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]), np.diag([-100.0, 100.0])):
        cells, genes, n = rng.permutation(900), rng.permutation(30), domains.DomainModel(seed=0)
        again = n.fit(SpatialComplex((c @ turn.T + 7.0)[cells], device="cpu"), X[cells][:, genes])
        assert np.isclose(n.cv_pval_, m.cv_pval_, rtol=1e-6) and np.array_equal(again.domains, found.domains[cells])


def test_programs_that_tell_next_to_nothing_start_no_search_for_more_domains(monkeypatch):
    """Twelve domains and 30 smooth programs. With so many cells there are ever more programs that are real, but all further ones together tell less than one of the first."""
    rng, side = np.random.default_rng(2812), 100
    c = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), -1).reshape(-1, 2).astype(float)
    u, y = c / side, (c[:, 0] // 25).astype(int) * 3 + (c[:, 1] * 3 // side).astype(int)
    P = np.tile(rng.gamma(0.5, 1.0, 800) + 0.05, (12, 1))
    for k in range(12):
        P[k, 10 * k : 10 * k + 10] *= 5.0
    R = (P / P.sum(axis=1, keepdims=True))[y]
    for q in range(30):
        w = rng.normal(size=(6, 2)) * rng.uniform(2, 7)
        R[:, 120 + 10 * q : 130 + 10 * q] *= np.exp(0.8 * np.tanh(sum(np.sin(u @ w[i] + rng.uniform(0, 6.28)) for i in range(6)) / 1.5))[:, None]
    X = sp.csr_matrix(rng.poisson(600 * R / R.sum(axis=1, keepdims=True)).astype(np.float32))
    finer, count = [], domains.domain_count
    monkeypatch.setattr(domains, "domain_count", lambda *a, **k: finer.append(k.get("finer", 1)) or count(*a, **k))
    assert solstice.SOLSTICE(device="cpu", seed=0).fit(X, c).n_domains == 12 and max(finer) == 1


def test_values_that_are_no_counts_are_seen_to_be_none_on_the_first_cells(monkeypatch):
    rng = np.random.default_rng(2813)
    c = rng.uniform(0.0, 40.0, (1500, 2))
    X = rng.poisson(3.0 * rng.dirichlet(np.full(60, 0.8), 1) * 60, (1500, 60)).astype(float)
    Z = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0)) * rng.lognormal(0.0, 0.02, X.shape)
    seen, tried = [], canonical._count_multipliers
    monkeypatch.setattr(canonical, "_count_multipliers", lambda x, *a: seen.append(len(x)) or tried(x, *a))
    find_svgs(SpatialComplex(c, device="cpu"), Z)
    assert seen and max(seen) < 0.1 * np.count_nonzero(Z)
