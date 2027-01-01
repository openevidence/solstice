"""Tissues of any size and with any number of domains: three dimensions beyond 60,000 cells, more than 32 domains, more than 24 programs."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

import solstice
from solstice import geometry
from solstice.canonical import _site_scales, canonical_cell_order


def _patchwork(cols: int, rows: int, programs: int, side: int, depth: float, seed: int) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Square domains side by side. Each has a program of ten genes of its own; where there are more domains than programs, the others have two that no other has together."""
    rng = np.random.default_rng([48, seed])
    k = cols * rows
    c = np.stack(np.meshgrid(np.arange(cols * side), np.arange(rows * side), indexing="ij"), -1).reshape(-1, 2).astype(float)
    y = rng.permutation(k)[(c[:, 0] // side).astype(int) + cols * (c[:, 1] // side).astype(int)]
    P = np.tile(rng.gamma(1.0, 1.0, 10 * programs + 140) + 0.1, (k, 1))
    for d in range(k):
        for q in {d % programs, *([(d - programs + programs // 2) % programs] if d >= programs else [])}:
            P[d, 10 * q : 10 * q + 10] *= 6.0
    P /= P.sum(axis=1, keepdims=True)
    X = rng.poisson(depth * rng.lognormal(0.0, 0.3, (len(c), 1)) * P[y]).astype(np.float32)
    return sp.csr_matrix(X), c + rng.normal(0.0, 0.05, c.shape), y


@pytest.mark.parametrize("programs", [36, 47])
def test_forty_eight_domains_are_counted_and_told_apart(programs):
    X, c, y = _patchwork(8, 6, programs, 20, 300.0, 1)
    m = solstice.SOLSTICE(device="cpu", seed=0)
    r = m.fit(X, c)
    assert 45 <= r.n_domains <= 51 and adjusted_rand_score(y, r.domains) > 0.95
    assert np.array_equal(m.transform(X, c).domains, r.domains)


def test_nine_domains_need_no_more_programs_than_before(monkeypatch):
    """A tissue whose domains fit into the programs that it has keeps these."""
    X, c, y = _patchwork(3, 3, 9, 20, 300.0, 1)
    r = solstice.SOLSTICE(device="cpu", seed=0).fit(X, c)
    assert r.n_domains == 9 and adjusted_rand_score(y, r.domains) > 0.99
    learned = []
    programs = solstice.domains.DomainModel._programs
    monkeypatch.setattr(solstice.domains.DomainModel, "_programs", lambda self, *a, **k: learned.append(k.get("most")) or programs(self, *a, **k))
    solstice.SOLSTICE(device="cpu", seed=0).fit(X, c)
    assert not any(learned)


@pytest.mark.parametrize("n_domains", [None, 30])
def test_thirty_domains_on_twenty_five_genes(n_domains):
    """Twenty-five genes have no more than twenty-four programs: there are none to add, whatever the number of domains."""
    rng = np.random.default_rng(0)
    c = np.stack(np.meshgrid(np.arange(60), np.arange(50), indexing="ij"), -1).reshape(-1, 2).astype(float)
    y = (c[:, 0] // 10).astype(int) + 6 * (c[:, 1] // 10).astype(int)
    X = (4.0 * rng.standard_normal((30, 25))[y] + rng.normal(0.0, 0.15, (len(c), 25))).astype(np.float32)
    r = solstice.SOLSTICE(device="cpu", seed=0).fit(X, c + rng.normal(0.0, 0.05, c.shape), n_domains=n_domains)
    assert r.n_domains == 30 and adjusted_rand_score(y, r.domains) > 0.99


def test_of_no_programs_none_is_shared():
    d = solstice.SpatialComplex(np.random.default_rng(2).uniform(0.0, 15.0, (200, 2)), device="cpu")
    assert solstice.domains.DomainModel._agreed(solstice.domains.Neighbourhood(d.G0, d.place), np.zeros((200, 0)), None, d)[0].shape == (0,)


def _packed(side: int, jitter: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3) - 0.5 * (side - 1)
    return c + rng.normal(0.0, jitter, c.shape)


def _in_order(c: np.ndarray) -> tuple[np.ndarray, float, float]:
    c = np.round(c * 2**20) / 2**20
    c = c[canonical_cell_order(c)]
    h0, _, _, r_char = _site_scales(c)
    return c, h0, r_char


@pytest.mark.parametrize("kind", ["packed", "lattice", "scattered", "uneven", "flat"])
def test_the_complex_does_not_depend_on_the_tiles(kind, monkeypatch):
    rng = np.random.default_rng(1)
    c = {
        "packed": lambda: _packed(20, 0.1, 0),
        "lattice": lambda: _packed(20, 0.0, 0),
        "scattered": lambda: rng.uniform(0.0, 20.0, (8000, 3)),
        "uneven": lambda: np.concatenate([rng.normal(0.0, 2.0, (5000, 3)), rng.uniform(-40.0, 40.0, (3000, 3))]),
        "flat": lambda: rng.uniform(0.0, 90.0, (8000, 2)),
    }[kind]()
    c, h0, r_char = _in_order(c)
    monkeypatch.setattr(geometry, "_TILE", len(c))
    whole = geometry._delaunay_in_tiles(c, h0, r_char)
    for size in (3000, 700):
        monkeypatch.setattr(geometry, "_TILE", size)
        for a, b in zip(whole, geometry._delaunay_in_tiles(c, h0, r_char)):
            assert np.array_equal(a, b)


@pytest.fixture(scope="module")
def shells() -> tuple[solstice.SpatialComplex, np.ndarray]:
    """84,000 cells in two thick shells, one inside the other, with a cleft of a cell and a half between them, around a hollow."""
    c = _packed(66, 0.05, 1)
    r = np.linalg.norm(c, axis=1)
    c, r = (q[((r > 12.0) & (r < 20.5)) | ((r > 22.0) & (r < 28.8))] for q in (c, r))
    return solstice.SpatialComplex(c, device="cpu"), r > 21.0


def test_more_than_sixty_thousand_cells_have_a_true_complex(shells):
    d, outer = shells
    assert d.N > 75_000 and d.operator_mode == "delaunay_dec_3d"
    across = outer[d.edges[:, 0]] != outer[d.edges[:, 1]]
    assert across.mean() < 0.005 and d.star1[across].sum() < 0.0002 * d.star1.sum()
    hollow = 0.5 * (d.place[d.edges[:, 0]] + d.place[d.edges[:, 1]])
    assert np.linalg.norm(hollow, axis=1).min() > 11.0
    solid = 4.0 / 3.0 * np.pi * (20.0**3 - 12.5**3 + 28.3**3 - 22.5**3)
    assert abs(d.area / solid - 1.0) < 0.05


def test_nothing_goes_past_a_wall_that_is_one_cell_thick():
    """108,000 cells: tissue whose cells lie at random inside and outside of a closed sheet of cells. Contacts lead into the wall and out of it, not over it."""
    rng = np.random.default_rng(1)
    c = rng.uniform(-29.0, 29.0, (200_000, 3))
    r = np.linalg.norm(c, axis=1)
    n = int(4.0 * np.pi * 20.0**2 / (0.7**2 * np.sqrt(0.75)))
    up, turn = np.arccos(1.0 - (2.0 * np.arange(n) + 1.0) / n), np.pi * (1.0 + np.sqrt(5.0)) * (np.arange(n) + 0.5)
    wall = 20.0 * np.column_stack([np.cos(turn) * np.sin(up), np.sin(turn) * np.sin(up), np.cos(up)]) + rng.normal(0.0, 0.05, (n, 3))
    inside, outside = c[(r > 10.0) & (r < 19.6)], c[(r > 20.4) & (r < 29.0)]
    side = np.concatenate([np.full(len(inside), -1), np.zeros(n, dtype=int), np.ones(len(outside), dtype=int)])
    d = solstice.SpatialComplex(np.vstack([inside, wall, outside]), device="cpu")
    a, b = side[d.edges[:, 0]], side[d.edges[:, 1]]
    assert d.N > 75_000 and d.star1[a * b < 0].sum() < 1e-4 * d.star1[a != b].sum()


def test_what_diffuses_in_a_large_block_goes_as_far_as_it_should():
    """A wave of length 20 in a block with closed walls loses 1 / (1 + s^2 k^2) of its height when it is smoothed over the length s."""
    c = _packed(41, 0.1, 3)
    d = solstice.SpatialComplex(c, device="cpu")
    k, s = np.pi / 20.0, 4.0 * d.h0
    x = c[:, 0] + 20.0
    wave = np.cos(k * x)
    out = d.solve_resolvent(wave[:, None], s)[:, 0]
    assert abs(float(out @ wave / (wave @ wave)) * (1.0 + (s * k) ** 2) - 1.0) < 0.03


def test_stiffness_of_a_large_block_is_that_of_space():
    """Beyond 60,000 cells the energy of a straight slope is the volume that it is in, whichever way it goes, and volumes add up to that of the block."""
    c = _packed(41, 0.1, 3)
    d = solstice.SpatialComplex(c, device="cpu")
    assert d.operator_mode == "delaunay_dec_3d" and abs(d.area / 40.0**3 - 1.0) < 0.02
    for way in np.vstack([np.eye(3), np.ones(3) / np.sqrt(3.0)]):
        step = (c[d.edges[:, 1]] - c[d.edges[:, 0]]) @ way
        assert abs(float(np.sum(d.star1 * step**2)) / d.area - 1.0) < 0.05
