"""Signaling: does the ligand made around a cell change what the cell does, through the receptor it bears? Planted responses, tissues in which nothing signals, and what must not matter."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import chi2, norm

from solstice import SpatialComplex, find_signaling
from solstice.signaling import _Alike, _any, _Apart, _best, _Cells, _Judges, _Known, _law, _mirrored, _Steep, _strays, _tiles, _unsure, _Waves, halves


def _grid(side, rng, h=10.0, jitter=0.1):
    x, y = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    return (np.column_stack([x.ravel(), y.ravel()]) + rng.normal(0.0, jitter, (side**2, 2))) * h


def _fields(side, length, count, rng):
    f = gaussian_filter(rng.standard_normal((count, 2 * side, 2 * side)), (0, length, length), mode="wrap")[:, :side, :side].reshape(count, -1).T
    return (f - f.mean(axis=0)) / f.std(axis=0)


def _log(Y):
    return np.log1p(1e4 * Y / np.maximum(Y.sum(axis=1, keepdims=True), 1.0))


def _means(contacts, V):
    return contacts @ V / np.maximum(np.asarray(contacts.sum(axis=1)), 1.0)


def _tissue(seed, side=45, genes=240, planted=0, strength=3.0, both_ways=False, needs_receptor=True):
    """Counts of cells of five kinds that sit together and differ in depth. Of planted pairs (k, 20 + k) six genes, 40 + 6 k on, lose counts where the receptor meets the ligand made around it."""
    rng = np.random.default_rng([7, seed])
    coords, kind = _grid(side, rng), _fields(side, 4.0, 5, rng).argmax(axis=1)
    mean = rng.gamma(1.5, 1.0, (5, genes)) + 0.2
    mean[:, :40] = rng.gamma(4.0, 0.5, (5, 40)) + 0.3
    Y = rng.poisson(mean[kind] * rng.lognormal(0.0, 0.4, len(kind))[:, None]).astype(np.float64)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    contacts = dec.G0.tocsr().astype(bool).astype(np.float64)
    contacts.setdiag(0.0)
    contacts.eliminate_zeros()
    share = Y / Y.sum(axis=1, keepdims=True)
    around = _means(contacts, share)
    for k in range(planted):
        dose = around[:, k] / around[:, k].mean() * (share[:, 20 + k] / share[:, 20 + k].mean() if needs_receptor else 1.0)
        dose = dose / (1.0 + dose)
        for v, g in enumerate(range(40 + 6 * k, 46 + 6 * k)):
            Y[:, g] = rng.binomial(Y[:, g].astype(np.int64), np.exp(-strength * (1.0 - dose if both_ways and v % 2 else dose)))
    return dec, _log(Y), kind


def _turned(x, degrees):
    a = np.deg2rad(degrees)
    return x @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def _asked(planted, null, rng, genes=240):
    """Planted pairs with their genes, and pairs of other genes with genes in which nothing was planted."""
    free = np.arange(40 + 6 * planted, genes)
    return [(k, 20 + k, list(range(40 + 6 * k, 46 + 6 * k))) for k in range(planted)] + [(int(q[0]), int(q[1]), [int(g) for g in q[2:]]) for q in (rng.choice(free, 8, replace=False) for _ in range(null))]


def _known(Z, W=None, C=None):
    """Columns of which every pair of genes sees the same, but for a few."""
    return _Known(Z, Z.T.astype(np.float64) @ Z, np.zeros((len(Z), 0), dtype=np.float32) if W is None else W, np.zeros((0, Z.shape[1])) if C is None else C)


def test_alike_cells_are_compared_by_least_squares():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 5)) * [5, 1, 1, 1, 1]
    group = halves(X, 3, 1)
    assert set(np.bincount(group)) <= {62, 63}
    assert np.ptp([X[group == g, 0].mean() for g in range(8)]) > 10.0, "groups are not cut across directions in which cells differ much"
    assert np.mean(halves(X, 3, 2) == group) < 0.6, "another tree cuts in another way"
    Z, F = rng.normal(size=(500, 7)).astype(np.float32), rng.normal(size=(500, 3))
    part, x = group >> 2, X[:, :2].astype(np.float32)                                       # two parts of four groups each, with straight lines of their own along two directions
    alike = _Alike(group, _known(Z), group >> 1, part, x)
    M = np.hstack([Z, np.eye(8)[group], *(x * (part == p)[:, None] for p in range(2))])
    rest = F - M @ np.linalg.lstsq(M, F, rcond=None)[0]
    assert np.allclose(alike.out(F), rest, atol=1e-5)
    assert np.allclose(alike.explained(sp.csc_matrix(F)), np.sum(F**2 - rest**2, axis=0), rtol=1e-5)
    assert np.allclose(alike.left(), 1.0 - np.einsum("ij,ji->i", M, np.linalg.pinv(M)), atol=1e-6)
    W, C = rng.normal(size=(500, 2)).astype(np.float32), rng.normal(size=(2, 7))            # the same columns, written as those of all genes without what two of them add
    again = _Alike(group, _known(Z + (W @ C).astype(np.float32), W, C), group >> 1, part, x)
    assert np.allclose(again.out(F), rest, atol=1e-5)


def test_halves_of_the_genes_know_the_same_and_share_no_accident():
    """Each half of the genes says what the states of the cells are. Both know of the depth of a cell, and what one says wrongly the other does not."""
    rng, side = np.random.default_rng(83), 25
    dec, one = SpatialComplex(_grid(side, rng), device="cpu", seed=0), np.ones(side**2, dtype=np.int64)
    cells = _Cells(dec, sp.csc_matrix(rng.standard_normal((side**2, 60))), one)
    assert np.bincount(cells.half, minlength=2)[:2].min() >= 20, "without any state, each half has its genes"
    alike = []
    for _ in range(4):
        U, V = (np.linalg.qr(rng.standard_normal((n, 3)))[0] for n in (side**2, 2500))
        X = 1.25 * (side + 50.0) * U @ V.T + rng.standard_normal((side**2, 2500))           # states that hardly stand above noise
        cells = _Cells(dec, sp.csc_matrix(X), one)
        first, many = cells.fixed.shape[1], cells.strong.shape[1]
        wrong = [Z - U @ (U.T @ Z) for Z in (known.Z[:, first : first + many].astype(np.float64) for known, *_ in cells.halves)]
        alike += (np.sum(wrong[0] * wrong[1], axis=0) / np.sqrt(np.sum(wrong[0] ** 2, axis=0) * np.sum(wrong[1] ** 2, axis=0))).tolist()
    assert abs(np.mean(alike)) < 0.06, f"what both halves say wrongly goes together: {np.mean(alike):.3f}"


def test_what_is_left_of_the_states_without_some_genes():
    """Two genes make most of the weaker of two states. Without them only one state stands above noise, a mixture of the two, and nothing of the other is left in the cells."""
    size, theirs = np.array([100.0, 40.0]), np.array([[0.3, 0.15], [0.15, 0.95]])           # of the states; and what the two genes give to them
    others = np.linalg.qr(np.random.default_rng(89).standard_normal((48, 2)))[0]
    strong = np.vstack([np.linalg.cholesky(theirs).T, others @ np.linalg.cholesky(np.eye(2) - theirs).T]) * size
    left = size[:, None] * _Cells._standing(SimpleNamespace(strong=strong, units=np.ones(50), fixed=np.zeros((400, 1))), [0, 1])
    gone, kept = np.linalg.eigh(np.outer(size, size) * (np.eye(2) - theirs))[1].T
    assert np.abs(gone @ left).max() < 1e-9 * np.abs(kept @ left).max()


def test_waves_are_told_as_they_were_before_any_comparison():
    """Twelve genes make the only state. Without them cells are compared by place alone, and that takes far more of long waves; what is told of a field as it was before is the same."""
    rng, side = np.random.default_rng(103), 45
    X = rng.standard_normal((side**2, 160))
    X[:, :12] += 1.5 * _fields(side, 4.0, 1, rng)
    dec = SpatialComplex(_grid(side, rng), device="cpu", seed=0)
    cells = _Cells(dec, sp.csc_matrix(X / np.linalg.norm(X, axis=0)), np.ones(side**2, dtype=np.int64))
    waves, bare = _Waves(dec.place, float(np.median(dec.own_h0)), dec.sample_codes, cells.whole, cells.left), next(cells.alike(list(range(12))))
    waves.learn(cells.whole.out(rng.standard_normal((side**2, 64))))
    assert cells.whole.whole and not bare.whole
    F, exposure = _fields(side, 3.0, 100, rng) + rng.standard_normal((side**2, 100)), _fields(side, 3.0, 1, rng)
    power = np.append(waves.energy(exposure)[:, 0], np.sum(exposure**2))
    said = [np.mean(w.spectra(way.out(F))[0] @ power) for w, way in ((waves, cells.whole), (waves.again(bare, bare.left()), bare), (waves, bare))]
    assert abs(np.log(said[1] / said[0])) < 0.2 and said[2] < 0.8 * said[0], said


def test_targets_that_share_an_uneven_slope_are_one_witness():
    """Twenty targets go with the receptor in some places and against it in others, all alike. What that makes of their sums with receptor x ligand around is one accident."""
    p, side = [], 45
    for seed in range(6):
        rng = np.random.default_rng([109, seed])
        X, slope = rng.standard_normal((side**2, 120)), _fields(side, 5.0, 2, rng)
        X[:, :2] = 0.8 * _fields(side, 4.0, 2, rng) + 0.6 * X[:, :2]
        for k in range(2):
            X[:, 10 + 20 * k : 30 + 20 * k] += 0.25 * slope[:, [k]] * X[:, [2 + k]]
        dec = SpatialComplex(_grid(side, rng), device="cpu", seed=0)
        p.extend(find_signaling(dec, X, np.zeros(side**2), [(k, 2 + k, list(range(10 + 20 * k, 30 + 20 * k))) for k in range(2)]).table.p_val)
    assert np.sum(np.array(p) < 0.01) <= 1 and min(p) > 1e-4, np.sort(p).round(5)


def test_what_is_not_known_of_a_gene_goes_with_its_own_strength():
    """A few genes are fields over the tissue, all others accidents of single cells. How strong the long waves of such a field are is told by them alone, and is as uncertain as they are few."""
    rng, side = np.random.default_rng(97), 40
    dec, exposure = SpatialComplex(_grid(side, rng), device="cpu", seed=0), _fields(side, 4.0, 1, rng)
    waves = _Waves(dec.place, float(np.median(dec.own_h0)), dec.sample_codes, SimpleNamespace(out=lambda F: F), np.ones(len(dec.place)))
    waves.learn(rng.standard_normal((side**2, 200)))
    spectrum, doubt = waves.spectra(_fields(side, 5.0, 100, rng) + rng.standard_normal((side**2, 100)))
    power = np.append(waves.energy(exposure)[:, 0], np.sum(exposure**2))
    said, unsure = spectrum @ power, np.einsum("t,gtu,u->g", power, doubt, power)
    assert 0.3 < np.mean((said - said.mean()) ** 2 / unsure) < 3.0


def test_what_neighbours_share_is_measured():
    """Accidents that every cell has for itself, and fields that neighbours share: a sum of either with a smooth exposure varies as much as it is said to."""
    rng, side = np.random.default_rng(37), 40
    coords = _grid(side, rng)
    dec, exposure = SpatialComplex(coords, device="cpu", seed=0), _fields(side, 3.0, 1, rng)[:, 0]
    waves = _Waves(dec.place, float(np.median(dec.own_h0)), dec.sample_codes, SimpleNamespace(out=lambda F: F), np.ones(len(dec.place)))
    own = np.diag(waves.mixed) / np.bincount(waves.tile, waves.twice[:, 0])
    across = own[waves.tile.reshape(waves.shape[0], -1)[:16, :16]]                          # waves that are not so short that the grid of the cells matters
    assert np.all(np.abs(np.log(across / across.T)) < 0.5), "waves along one axis are as strong as waves along the other"
    for shape in ((8, 8), (8, 8, 8)):
        tile, _, once = _tiles(shape)
        assert np.array_equal(tile[once], tile[_mirrored(shape)][once]), "a wave that is one with its mirror image is in one tile with it"
    power = np.append(waves.energy(exposure[:, None])[:, 0], np.sum(exposure**2))
    for length in (0.0, 1.5, 4.0):
        F = rng.standard_normal((side**2, 1500)) if length == 0.0 else _fields(side, length, 1500, rng) + 0.5 * rng.standard_normal((side**2, 1500))
        F /= np.sqrt(np.mean(F**2, axis=0))
        waves.learn(F[:, :200])
        said, seen = waves.typical @ power / power[-1], np.var(exposure @ F) / power[-1]
        assert 0.8 * seen < said < 1.25 * seen, f"length {length}: said {said:.2f}, seen {seen:.2f}"


def test_how_uneven_a_slope_is_can_be_seen_from_all_that_is_known():
    """A response goes with the receptor as steeply as what is known of a cell says, in random directions: sums with the receptor times any of it stray as many times more."""
    rng, n, many = np.random.default_rng(43), 3000, 30
    known, receptor = rng.standard_normal((n, many)).astype(np.float32), rng.standard_normal((n, 1)).astype(np.float32)
    group = halves(rng.normal(size=(n, 3)), 6, 0)
    alike = _Alike(group, _known(known), group, group >> 5, np.zeros((n, 1), dtype=np.float32))
    steep = _Steep(receptor, receptor, np.zeros((n, 1), dtype=np.float32), alike, np.full(n, 0.9), None, np.zeros((n, 0), dtype=np.float32))
    steep.beside(receptor)
    for size in (0.0, 1.0, 3.0):                                                            # of the slopes' spread, against that of chance
        F = rng.standard_normal((n, 400)) + receptor * (known @ rng.normal(0.0, np.sqrt(size / n), (many, 400)))
        uneven = steep.in_kind(F.astype(np.float32))
        assert abs(np.mean(uneven) / ((1.0 + size) * 0.9) - 1.0) < 0.1, f"{size}: {np.mean(uneven):.2f}"


@pytest.mark.parametrize("where", ["in rows", "anywhere", "three sections", "in a part"])
def test_a_slope_may_be_a_field_over_the_tissue(where):
    """
    A response goes with the receptor more steeply in some places than in others. Its sums with the receptor times ligands that are as smooth are as rare as is said, wherever cells sit
    and wherever the receptor varies. And a cell's answer to the ligand is no such field.
    """
    rng, side, many = np.random.default_rng(47), 50, 60
    fields = lambda count: _fields(2 * side, 6.0, count, rng)[at]                           # of points twice as near as cells
    sit = rng.uniform(0.0, 10.0 * side, (side**2, 2)) if where in ("anywhere", "three sections") else _grid(side, rng)
    at = np.ravel_multi_index(tuple(np.clip(np.rint(sit / 5.0), 0, 2 * side - 1).astype(np.int64).T), (2 * side, 2 * side))
    section = np.zeros(len(sit), dtype=np.int64) if where != "three sections" else (sit[:, 0] * 3.0 / (10.0 * side)).astype(np.int64)
    dec = SpatialComplex(sit, samples=None if where != "three sections" else section, device="cpu", seed=0)
    receptor = rng.standard_normal((side**2, 1)) * np.where((sit[:, :1] < 5.0 * side) & (where == "in a part"), 0.05, 1.0)
    apart, slopes = _Apart(dec.place, dec.sample_codes), np.hstack([size * fields(many) for size in (0.0, 0.3, 1.0)])

    def rare(Y: np.ndarray, ligand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        without = lambda own, F: F - own @ np.linalg.lstsq(own, F, rcond=None)[0]
        t = without(receptor, receptor * ligand)
        x = (Y.T @ t)[:, 0] ** 2 / (without(receptor, Y).T ** 2 @ t**2)[:, 0]
        told, few = apart.strays([without(np.hstack([receptor, t]), Y).astype(np.float32)], receptor.astype(np.float32), ligand.astype(np.float32), t.astype(np.float32))
        return chi2.sf(_unsure(x, told[:, 0], few[:, 0], float(len(Y))), 1), told[:, 0]

    ligands, noise = fields(60), rng.standard_normal(slopes.shape)
    p = np.array([rare(noise + receptor * slopes, g)[0] for g in ligands.T[:, :, None]]).reshape(60, 3, many)
    called = [np.mean(p < a, axis=(0, 2)) for a in (0.05, 0.01, 0.001)]
    assert np.all(called[0] > 0.02) and np.all(called[0] < 0.1) and np.all(called[1] < 0.03) and np.all(called[2] < 0.01), called
    answers, told = zip(*(rare(noise[:, :5] + 0.5 * receptor * g, g) for g in ligands.T[:20, :, None]))
    assert np.max(answers) < 1e-4 and np.mean(told) < 1.3, (np.max(answers), np.mean(told))


@pytest.mark.parametrize("sizes", ["equal 6", "equal 20", "normal 40", "heavy 300"])
def test_law_of_sums_of_coins(sizes):
    """As often as they fall. If the variance is less than the terms make, the largest are there only so often that all together make it."""
    rng = np.random.default_rng(1)
    how, n = sizes.split()
    a = np.sort(np.abs({"equal": np.ones, "normal": rng.standard_normal, "heavy": lambda m: rng.standard_t(3, m)}[how](int(n))))[::-1]
    for share in (1.0, 0.5):
        V = share * float(np.sum(a**2))
        most = max((V - np.sum(a[k + 1 :] ** 2)) / (k + 1) for k in range(len(a)))
        there = np.minimum(most / a**2, 1.0)
        S = np.abs(np.concatenate([((2.0 * rng.integers(0, 2, (50_000, len(a))) - 1.0) * (rng.random((50_000, len(a))) < there)) @ a for _ in range(8)]))
        at = np.quantile(S, [0.9, 0.99, 0.999, 0.9999])
        p, least = _law(at, np.full(4, V), np.ones((len(a), 1)), a[:, None])
        exact = np.array([np.mean(S >= s) for s in at])
        assert np.all((p > 0.35 * exact) & (p < np.maximum(1.4 * exact, 1.001 * least))) and np.all(p >= least), (p, exact)
    alike, least = _law(np.array([np.sum(a)]), np.array([np.sum(a**2)]), np.ones((len(a), 1)), a[:, None])
    assert np.isclose(alike[0], 2.0 ** (1 - len(a)), rtol=0.05) and np.isclose(least[0], 2.0 ** (1 - len(a))), "all fall alike"
    one, _ = _law(np.array([10.0]), np.array([40.0]), np.ones((101, 1)), np.append(10.0, np.full(100, 0.1))[:, None])
    assert one[0] > 0.15, "a sum that is one term says nothing, however large it is"
    huge, _ = _law(np.array([20.0, 45.0]), np.full(2, 400.0), np.ones((101, 1)), np.append(1e4, np.full(100, 1.0))[:, None])
    assert huge.min() > 0.02, "one that is huge is hardly ever there"
    alone, _ = _law(np.array([1e4]), np.full(1, 400.0), np.ones((101, 1)), np.append(1e4, np.full(100, 1.0))[:, None])
    assert alone[0] > 0.002, "a sum that is one huge term is no rarer than that is there"


def test_what_judges_say_and_how_sure_they_are():
    """Squares stray more where more was taken. Many judges tell by how much; of few that saw nothing, half of all that could be is believed."""
    rng = np.random.default_rng(5)
    taken = 5.0 * rng.chisquare(1, (4000, 3))
    a, b = _strays((1.1 + [0.0, 0.05, 0.5] * taken) * rng.chisquare(1, taken.shape), taken)
    assert np.all(np.abs(a - 1.1) < 0.12) and b[0] < 0.003 and np.allclose(b[1:], [0.05, 0.5], rtol=0.15), (a, b)
    few = _strays(rng.chisquare(1, (20, 40)), 1e-3 * rng.chisquare(1, (20, 40)))[1]
    assert np.all((few > 0.4) & (few < 0.6)), few


@pytest.mark.parametrize("sides", [1, 2])
def test_the_best_of_many_reaches_costs_what_it_should(sides):
    """Ten reaches of which neighbours see nearly the same: the best one is as rare as it is said to be, and a reach that can say nothing costs nothing."""
    rng = np.random.default_rng(2)
    at = np.append(0.0, np.cumsum(np.sqrt(-2.0 * np.log([0.99, 0.95, 0.9, 0.9, 0.8, 0.8, 0.7, 0.6, 0.5]))))
    together = np.exp(-((at[:, None] - at) ** 2) / 2.0)                                     # what a sum shows changes smoothly from reach to reach
    z = rng.standard_normal((200_000, 10)) @ np.linalg.cholesky(together + 1e-9 * np.eye(10)).T
    p, apart = sides * norm.sf(np.abs(z) if sides == 2 else z), np.diag(together, 1)
    best = _best(np.minimum(p, 1.0), apart, sides=sides)
    assert np.all(best >= p.min(axis=1) - 1e-12)
    for a in (0.5, 0.2, 0.05, 0.01, 0.001):
        assert abs(np.mean(best < a) - a) < 0.06 * a + 4.0 * np.sqrt(a / len(p)), f"{a}: {np.mean(best < a)}"
    assert np.allclose(_best(p[:5, :1], np.zeros(0), sides=sides), p[:5, 0], rtol=1e-12)
    mute = _best(np.column_stack([p[:50, :1], np.ones((50, 3))]), np.zeros(3), np.array([0.0, 1.0, 1.0, 1.0]), sides)
    assert np.allclose(mute[p[:50, 0] < 0.5], p[:50, 0][p[:50, 0] < 0.5])


def test_a_look_that_finds_nothing_takes_nothing_away():
    p = np.random.default_rng(3).random((100_000, 3))
    for looks in (1, 2, 3):
        together = np.array([_any(*q) for q in p[:, :looks]])
        assert 0.047 < np.mean(together < 0.05) < 0.0525 and np.mean(together < 0.01) < 0.0110, looks
    assert np.isclose(_any(1e-6, 1.0, 1.0), 3e-6, rtol=1e-3) and _any(1e-6, 0.99, 0.999) == _any(1e-6, 0.5, 0.5) and _any(0.7, 0.9, 1.0) == 0.7


@pytest.mark.parametrize("both_ways", [False, True])
def test_planted_responses_are_found_and_others_are_not(both_ways):
    found, false = [], []
    for seed in range(6):                                                                   # of 24 such tissues about two in three are found; three tissues are too few to tell
        dec, X, kind = _tissue(seed, planted=8, both_ways=both_ways)
        table = find_signaling(dec, X, kind, _asked(8, 30, np.random.default_rng(seed))).table
        found += table.p_val[:8].tolist()
        false += table.p_val[8:].tolist()
    assert np.mean(np.array(found) < 0.05) >= 0.5, f"found {np.round(found, 4)}"
    assert np.mean(np.array(false) < 0.05) <= 0.12, f"false {np.sort(false)[:12]}"


def test_an_answer_to_a_gradient_is_found():
    """
    A ligand is made on one side of a border and spreads across it; on the other side some cells bear the receptor. All that tells of a response is one gradient. Genes that follow the
    distance from the border whatever a cell bears are no response.
    """
    rng, side = np.random.default_rng(71), 40
    coords = _grid(side, rng)
    dec, made = SpatialComplex(coords, device="cpu", seed=0), coords[:, 1] < 10.0 * (0.5 * side + 3.0 * np.sin(coords[:, 0] / 60.0))
    near = np.exp(-cdist(coords, coords) / 35.0) - np.eye(len(coords))
    near /= near.sum(axis=1, keepdims=True)                                                 # nothing leaves the tissue
    X = rng.normal(0.0, 0.45, (len(coords), 60)) + 1.5 * made[:, None] * (np.arange(60) >= 50)
    X[:, 0], X[:, 2] = (made * np.maximum(2.0 + np.sin(coords[:, 0] / k) + rng.normal(0.0, 0.3, len(coords)), 0.0) for k in (35.0, 25.0))
    X[:, [1, 3]] = 2.4 * (~made[:, None] & (rng.random((len(coords), 2)) < 0.5)) + rng.normal(0.0, 0.15, (len(coords), 2))
    answer, depth = X[:, 1] * (near @ X[:, 0]), near @ made
    X[:, 4:7] += (answer / answer[~made].std())[:, None]
    X[:, 7:10] += (depth / depth.std())[:, None]
    p = find_signaling(dec, X, made.astype(np.int64), [(0, 1, [4, 5, 6]), (2, 3, [7, 8, 9])]).table.p_val
    assert p[0] < 1e-6 and p[1] > 1e-2, p.tolist()


def test_genes_that_respond_are_named():
    """Without given targets every gene is one: where the evidence of a pair is strong, the genes named are those that respond."""
    named, found = [], 0
    for seed in range(2):
        dec, X, kind = _tissue(seed, side=110, planted=4)
        result = find_signaling(dec, X, kind, [(k, 20 + k) for k in range(4)])
        found += int((result.table.p_val < 0.05).sum())
        for k in range(4):
            first = result.responses[(result.responses.pair == f"{k}->{20 + k}") & (result.responses.q_val < 0.05)]
            named += np.isin(first.gene, range(40 + 6 * k, 46 + 6 * k)).tolist()
    assert found >= 2 and len(named) >= 6 and np.mean(named) >= 0.8, f"{found} pairs found, {np.sum(named)} of {len(named)} named genes respond"


def test_a_response_to_the_ligand_alone_is_told_apart():
    dec, X, kind = _tissue(0, planted=8, needs_receptor=False, strength=2.5)
    table = find_signaling(dec, X, kind, _asked(8, 0, np.random.default_rng(0))).table
    assert (table.ligand_p_val < 0.01).mean() >= 0.7
    assert (table.p_val < 0.01).sum() <= 1


def _nothing_signals(kind, seed):
    rng = np.random.default_rng([11, seed])
    side, genes = 45, 160
    coords = _grid(side, rng)
    if kind == "smooth fields":
        X = _fields(side, 3.0, genes, rng)
    elif kind == "noisy fields":
        X = _fields(side, 5.0, genes, rng) + rng.standard_normal((side**2, genes))
    elif kind == "layers":
        X = _fields(side, 3.0, genes, rng) * np.exp(1.2 * np.sin(coords[:, [0]] / 40.0))
    elif kind == "no order":                                                                # skewed counts; genes that go together in a cell; no cell knows its neighbours
        together = np.where(np.arange(genes) < genes // 2, rng.exponential(1.0, (side**2, 1)), rng.exponential(1.0, (side**2, genes)))
        X = np.log1p(rng.poisson(np.exp(0.6 * together - 1.5)))
    elif kind == "depth rises":
        share = rng.gamma(0.7, 1.0, genes) + 0.05
        X = _log(rng.poisson(np.outer(200.0 * np.exp(1.5 * coords[:, 0] / coords[:, 0].max()), share / share.sum())))
    else:
        return _tissue(100 + seed, side=side, genes=genes)
    return SpatialComplex(coords, device="cpu", seed=0), X, (coords[:, 0] > coords[:, 0].mean()).astype(int)


@pytest.mark.parametrize("kind", ["smooth fields", "noisy fields", "layers", "no order", "depth rises", "kinds of cells"])
def test_nothing_is_found_where_nothing_signals(kind):
    p, q = [], []
    for seed in range(3):
        dec, X, domains = _nothing_signals(kind, seed)
        table = find_signaling(dec, X, domains, _asked(0, 40, np.random.default_rng(seed), X.shape[1])).table
        p.append(table[["p_val", "ligand_p_val", "spread_p_val", "coloc_p_val"]].to_numpy())
        q.append(table[["q_val", "ligand_q_val", "spread_q_val", "coloc_q_val"]].to_numpy())
    p, q = np.vstack(p), np.vstack(q)
    assert np.all(np.mean(p < 0.05, axis=0) <= [0.11, 0.11, 0.15, 0.11]), f"share below 0.05: {np.mean(p < 0.05, axis=0)}"      # squares of smooth fields: fewer waves than they seem
    assert np.sum(np.any(q.reshape(3, 40, 4) < 0.05, axis=1)) <= 2, "of twelve families"


def test_a_few_bright_spots_are_no_evidence():
    """Genes are smooth and very uneven: a few bright spots make most of what is seen of any of them, and each spot is one accident, however many cells it has."""
    p = []
    for seed in (6, 13):
        rng = np.random.default_rng([97, seed, 24])
        coords, X = _grid(56, rng), np.exp(1.5 * np.stack([(f := gaussian_filter(rng.standard_normal((56, 56)), 3.0, mode="reflect").ravel()) / f.std() for _ in range(120)], axis=1))
        pairs = [(k, 24 + k, [int(t) for t in rng.choice(np.arange(48, 120), 3, replace=False)]) for k in range(24)]
        p.append(find_signaling(SpatialComplex(coords, device="cpu", seed=0), X, np.zeros(56**2), pairs).table[["p_val", "ligand_p_val"]].to_numpy())
    p = np.vstack(p)
    assert np.mean(p < 0.05) < 0.06 and p.min() > 3e-4, np.sort(p, axis=None)[:6]


def test_nothing_is_found_among_all_genes_where_nothing_signals():
    """Without given targets. Every fourth gene goes with the receptor of its cell, more steeply in some kinds of cells than in others: these are not to be taken for responses."""
    p = []
    for seed in range(4):
        rng = np.random.default_rng([31, seed])
        dec, X, kind = _tissue(500 + seed, genes=160)
        Y, slope = np.expm1(X), rng.normal(0.8, 0.7, (5, 40)).clip(0.0)
        level = Y[:, 30] / Y[:, 30].mean()
        Y[:, 40:160:3] *= np.exp(-slope[kind] * (level / (1.0 + level))[:, None])
        p += find_signaling(dec, np.log1p(Y), kind, [(l, 30) for l in range(20)]).table.p_val.tolist()
    assert np.mean(np.array(p) < 0.05) <= 0.075, np.sort(p)[:12]


def test_a_response_that_goes_with_its_receptor_is_no_evidence():
    """Targets go with the receptor of the same cell, more steeply in some kinds of cells than in others, and kinds differ in the ligand around them. No ligand does anything."""
    p, ligand = [], []
    for seed in range(6):
        rng = np.random.default_rng([13, seed])
        dec, X, kind = _tissue(200 + seed)
        Y, slope = np.expm1(X), rng.normal(0.8, 0.7, (5, 30)).clip(0.0)
        for i in range(30):
            level = Y[:, 40 + i] / Y[:, 40 + i].mean()
            Y[:, 80 + i] *= np.exp(-slope[kind, i] * level / (1.0 + level))
        table = find_signaling(dec, np.log1p(Y), kind, [(int(rng.integers(0, 20)), 40 + i, [80 + i]) for i in range(30)]).table
        p += table.p_val.tolist()
        ligand += table.ligand_p_val.tolist()
    for a in (np.array(p), np.array(ligand)):
        assert np.mean(a < 0.05) <= 0.1 and np.mean(a < 1e-3) <= 0.012, f"{np.mean(a < 0.05)}, {np.mean(a < 1e-3)}"


def test_genes_that_follow_the_crowd_are_no_evidence():
    """Cells lie three times as dense on one side as on the other, and ligand, receptor and response all follow how dense it is around a cell."""
    p = []
    for seed in range(4):
        rng = np.random.default_rng([17, seed])
        coords = np.column_stack([800.0 * rng.beta(0.65, 1.35, 3000), rng.uniform(0.0, 600.0, 3000)])
        dense = 1.0 / np.maximum(cKDTree(coords).query(coords, 13)[0][:, -1], 1e-3)
        X = rng.normal(0.0, 0.6, (3000, 90)) + np.outer((dense - dense.mean()) / dense.std(), np.arange(90) < 60)
        p.append(find_signaling(SpatialComplex(coords, device="cpu", seed=0), X, np.zeros(3000), [(3 * k, 3 * k + 1, [3 * k + 2]) for k in range(20)]).table[["p_val", "ligand_p_val"]].to_numpy())
    assert np.all(np.mean(np.vstack(p) < 0.05, axis=0) <= 0.12), np.mean(np.vstack(p) < 0.05, axis=0)


def test_a_receptor_that_all_cells_of_a_kind_bear():
    """One kind of cells bears the receptor, all of its cells alike, and answers to a ligand that others make here and there."""
    found = []
    for seed in range(4):
        rng = np.random.default_rng([19, seed])
        coords = _grid(55, rng)
        bears, sends = _fields(55, 5.0, 1, rng)[:, 0] > 0.0, rng.random(55**2) < 0.08
        dec, X = SpatialComplex(coords, device="cpu", seed=0), rng.normal(0.0, 0.5, (55**2, 60))
        X[:, 0] += 2.0 * sends * _fields(55, 7.0, 1, rng)[:, 0].clip(0.0)
        X[:, 1] += 3.0 * bears
        X[:, 4:20] += 2.0 * bears[:, None]
        around = dec.solve_resolvent(X[:, 0], lam=2.0 * dec.h0)
        X[:, 2] += 1.2 * bears * (around - around.mean()) / around.std()
        table = find_signaling(dec, X, bears.astype(int), [(0, 1, [2]), (0, 1, [3])]).table
        found.append(np.minimum(table.p_val, table.ligand_p_val).tolist())
    assert np.median(np.array(found)[:, 0]) < 1e-3 and np.min(np.array(found)[:, 1]) > 1e-3, np.round(found, 5)


def test_cells_that_switch_either_way():
    """The more receptor meets the ligand, the farther cells stray from the mean, half of them up and half of them down."""
    dec, X, kind = _tissue(300)
    contacts, rng = dec.G0.tocsr().astype(bool).astype(np.float64), np.random.default_rng(23)
    contacts.setdiag(0.0)
    contacts.eliminate_zeros()
    dose = X[:, [20]] * _means(contacts, X[:, [0]])
    X[:, 40] = rng.normal(0.0, 0.5, len(X)) + 2.0 * (dose[:, 0] / dose.max()) * rng.choice([-1.0, 1.0], len(X))
    table = find_signaling(dec, X, kind, [(0, 20, [40]), (0, 20, [41]), (1, 21, [40])]).table
    assert table.spread_p_val[0] < 1e-4 and table.p_val[0] > 0.01 and table.spread_p_val[1:].min() > 1e-3, table.spread_p_val.tolist()


@pytest.mark.parametrize("wider", [False, True])
def test_a_receptor_that_marks_a_domain_is_no_evidence(wider):
    """The response follows the ligand around, or a wider hill around its source, whatever receptor a cell bears; and the receptor marks the domain in which the source lies."""
    p = []
    for seed in range(3):
        rng = np.random.default_rng(601 + 10 * seed)
        coords = _grid(30, rng, h=1.0, jitter=0.05)
        dec, domain = SpatialComplex(coords, device="cpu", seed=0), (coords[:, 0] >= 15.0).astype(int)
        apart, far = (domain - domain.mean()) / domain.std(), (coords[:, 0] - 10.5) ** 2 + (coords[:, 1] - 15.0) ** 2
        ligand, hill = np.exp(-far / (14.0 if wider else 20.0)), np.exp(-far / 70.0)
        hill = (hill - hill.mean()) / hill.std() if wider else dec.solve_resolvent(ligand, lam=2.0 * dec.h0)
        columns, pairs = [np.maximum(ligand + rng.normal(0.0, 0.05, 900), 0.0)], []
        for own in (0.1, 0.3, 0.5, 0.7):
            for _ in range(8):
                receptor = np.sqrt(1.0 - own) * apart + np.sqrt(own) * rng.normal(size=900)
                columns += [receptor - receptor.min(), 1.5 * hill + rng.normal(0.0, 0.45, 900)]
                pairs.append((0, len(columns) - 2, [len(columns) - 1]))
        table = find_signaling(dec, np.column_stack(columns), domain, pairs).table
        assert not (table.q_val < 0.05).any()
        p += table.p_val.tolist()
    assert np.mean(np.array(p) < 0.05) <= 0.11


def test_what_the_neighbours_are_is_not_what_they_make():
    """
    A response follows the state of the neighbours along a curve that the ligand follows too; what a neighbour makes beyond that does nothing. The state is known only from other genes,
    with errors. If these were left in both the ligand and the response, one pair in five would be called here, and more in larger tissue.
    """
    rng = np.random.default_rng(41)
    coords = _grid(60, rng)
    dec, n = SpatialComplex(coords, device="cpu", seed=0), len(coords)
    contacts = dec.G0.tocsr().astype(bool).astype(np.float64)
    contacts.setdiag(0.0)
    contacts.eliminate_zeros()
    state = rng.normal(0.0, 1.0, n)
    X = rng.normal(0.0, 1.0, (n, 200)) + np.outer(state, np.where(np.arange(200) < 80, rng.normal(0.0, 1.0, 200), 0.0))
    around = _means(contacts, state[:, None] ** 2)
    pairs = [(80 + 3 * k, 81 + 3 * k, [82 + 3 * k]) for k in range(40)]
    X[:, 80::3][:, :40] += 1.5 * state[:, None] ** 2
    X[:, 82::3][:, :39] += 1.0 * (around / around.std())
    table = find_signaling(dec, X, np.zeros(n), pairs[:39]).table
    assert (table.ligand_p_val < 0.05).mean() <= 0.11 and not (table.ligand_q_val < 0.05).any(), table.ligand_p_val.round(4).tolist()


def test_receptor_beside_its_ligand():
    """Spots of cells that make a ligand, here and there, each in a ring of cells that bear its receptor."""
    rng = np.random.default_rng(2026)
    coords = _grid(64, rng)
    X, dec = rng.normal(0.0, 0.8, (len(coords), 60)), SpatialComplex(coords, device="cpu", seed=0)
    spots = rng.uniform(40.0, 600.0, (1, 2))
    while len(spots) < 24:
        new = rng.uniform(40.0, 600.0, 2)
        if np.hypot(*(spots - new).T).min() > 80.0:
            spots = np.vstack([spots, new])
    far = cKDTree(spots).query(coords)[0]
    X[far < 18.0, 0] += 3.0
    X[(far >= 18.0) & (far < 38.0), 1] += 3.0
    pairs = [(0, 1)] + [(2 * k, 2 * k + 1) for k in range(1, 12)]
    table = find_signaling(dec, X, np.zeros(len(X)), pairs).table
    assert table.coloc_p_val[0] < 0.01 and not (table.coloc_q_val[1:] < 0.05).any(), table.coloc_p_val.round(4).tolist()
    assert find_signaling(dec, X[rng.permutation(len(X))], np.zeros(len(X)), pairs[:1]).table.coloc_p_val[0] > 0.05
    X[:, 1] *= -1.0
    assert find_signaling(dec, X, np.zeros(len(X)), pairs[:1]).table.coloc_p_val[0] > 0.2, "cells that lack the receptor sit there"


def test_a_response_that_leaves_no_doubt():
    """Targets that are hardly anything but receptor x ligand around: their chance is too small for a number, and still one."""
    rng, side = np.random.default_rng(107), 70
    X, dec = rng.standard_normal((side**2, 60)), SpatialComplex(_grid(side, rng), device="cpu", seed=0)
    contacts = dec.G0.tocsr().astype(bool).astype(np.float64)
    contacts.setdiag(0.0)
    X[:, 2:7] = 5.0 * X[:, [1]] * _means(contacts, X[:, [0]]) + 0.1 * rng.standard_normal((side**2, 5))
    for constant in (0.0, 1e4):                                                             # that every value holds as well
        table = find_signaling(dec, X + constant, np.zeros(side**2), [(0, 1, [2, 3, 4, 5, 6]), (0, 9, [2, 3])]).table
        assert 0.0 < table.p_val[0] < 1e-100 and table.effect_r[0] > 0.9 and table.p_val[1] > 1e-3, table.p_val.tolist()


def test_judges_are_rare_and_common():
    """Genes that judge how far sums stray are of every abundance, and each is held against others as rare or as common as any."""
    rng, side = np.random.default_rng(113), 24
    X = np.log1p(rng.poisson(np.exp(np.linspace(-4.0, 2.0, 600)), (side**2, 600))).astype(np.float64)
    dec = SpatialComplex(_grid(side, rng), device="cpu", seed=0)
    cells = _Cells(dec, sp.csc_matrix(X / np.linalg.norm(X, axis=0)), np.ones(side**2, dtype=np.int64))
    judges = _Judges(cells, _Waves(dec.place, float(np.median(dec.own_h0)), dec.sample_codes, cells.whole, cells.left))
    ligands, receptors = np.array(judges.pairs).T / (len(judges.pick) - 1.0)
    assert len(judges.pairs) == 32 and (ligands != receptors).all()
    for at in (ligands, receptors):
        assert at.min() < 0.1 and at.max() > 0.9 and abs(at.mean() - 0.5) < 0.1
    assert abs(np.corrcoef(ligands, receptors)[0, 1]) < 0.4


def test_a_gene_that_is_its_own_receptor():
    rng = np.random.default_rng(42)
    dec = SpatialComplex(_grid(24, rng), device="cpu", seed=0)
    contacts = dec.G0.tocsr().astype(bool).astype(np.float64)
    contacts.setdiag(0.0)
    contacts.eliminate_zeros()
    X = rng.normal(0.0, 1.0, (24**2, 40))
    X[:, 0] = np.maximum(2.0 + rng.normal(0.0, 1.5, len(X)), 0.0)
    both = (X[:, [0]] - X[:, 0].mean()) * (_means(contacts, X[:, [0]]) - X[:, 0].mean())
    X[:, 2:6] += both / both.std()
    table = find_signaling(dec, X, np.zeros(len(X)), [(0, 0, [2, 3, 4, 5]), (0, 0, [6, 7]), (1, 1, [2, 3])]).table
    assert table.p_val[0] < 1e-3 and table.p_val[1:].min() > 0.01 and table.coloc_p_val.isna().all(), table.p_val.tolist()


def test_a_ligand_and_a_receptor_do_not_respond_to_themselves():
    """What is held equal cannot respond: asked for as a target, it says nothing, and takes nothing from the others."""
    dec, X, kind = _tissue(7, planted=2)
    mine = list(range(40, 46))
    table = find_signaling(dec, X, kind, [(0, 20, [20]), (0, 20, [0]), (0, 20, [0, 20]), (3, 23, [23, 100]), (0, 20, mine), (0, 20, [*mine, 20])]).table
    assert (table[["p_val", "ligand_p_val"]].to_numpy()[:3] == 1.0).all(), table.p_val.tolist()
    assert table.p_val[3] > 0.01 and np.isclose(table.p_val[5], table.p_val[4], rtol=0.4), table.p_val.tolist()


@pytest.mark.parametrize("dims", [2, 3])
def test_the_unit_of_the_coordinates_does_not_matter(dims):
    """Genes that follow how crowded it is, in tissue measured in meters or in tenths of a micron: the same answers, and no response."""
    rng = np.random.default_rng([59, dims])
    side = {2: 30, 3: 9}[dims]
    x = np.stack(np.meshgrid(*[np.arange(float(side))] * dims, indexing="ij"), axis=-1).reshape(-1, dims) + rng.normal(0.0, 0.05, (side**dims, dims)) - side / 2.0
    x *= (1.0 - {2: 0.55, 3: 0.35}[dims] * np.exp(-np.sum(x**2, axis=1) / side))[:, None]
    dense = 1.0 / SpatialComplex(x, device="cpu", seed=0).star0
    X = rng.normal(0.0, 1.0, (len(x), 20))
    X[:, 1] = 1.0
    X[:, [0, 2]] = 3.0 * ((dense - dense.mean()) / dense.std())[:, None] + rng.normal(0.0, 0.3, (len(x), 2))
    asked = ["p_val", "ligand_p_val", "coloc_p_val"]
    base, small = (find_signaling(SpatialComplex(x * unit, device="cpu", seed=0), X, np.zeros(len(x)), [(0, 1, [2]), (3, 4, [5])]).table for unit in (1.0, 1e-5))
    assert np.allclose(base[asked], small[asked], rtol=1e-3, atol=1e-6) and base[asked].to_numpy().min() > 1e-3
    assert np.allclose(small.length_scale, 1e-5 * base.length_scale, rtol=1e-3)


def test_what_happens_elsewhere_takes_nothing_away():
    """In one domain all cells bear the receptor alike and respond to the ligand; in the other there is none of it, and the receptor varies."""
    for seed in (67, 68):
        rng = np.random.default_rng(seed)
        coords = _grid(35, rng, h=1.0, jitter=0.05)
        dec, here = SpatialComplex(coords, device="cpu", seed=0), coords[:, 0] < 17.5
        X = rng.normal(0.0, 1.0, (len(coords), 30))
        X[:, 0] = np.where(here, np.maximum(0.0, rng.normal(2.0, 1.5, len(X))), 0.0)
        X[:, 1] = np.where(here, 5.0, np.maximum(0.0, rng.normal(5.0, 2.0, len(X))))
        X[:, 2] = 0.8 * X[:, 1] * (dec.G0 @ X[:, 0]) + rng.normal(0.0, 1.0, len(X))
        table = find_signaling(dec, X, (~here).astype(int), [(0, 1, [2]), (0, 1, [3])]).table
        assert table.ligand_p_val[0] < 1e-4 and table[["p_val", "ligand_p_val"]].to_numpy()[1].min() > 1e-2, table[["p_val", "ligand_p_val"]].to_numpy().tolist()


def test_in_three_dimensions():
    rng = np.random.default_rng(29)
    x = np.stack(np.meshgrid(*[np.arange(14.0)] * 3, indexing="ij"), axis=-1).reshape(-1, 3) * 10.0
    dec, X = SpatialComplex(x + rng.normal(0.0, 1.0, x.shape), device="cpu", seed=0), rng.normal(0.0, 1.0, (len(x), 60))
    contacts = dec.G0.tocsr().astype(bool).astype(np.float64)
    contacts.setdiag(0.0)
    contacts.eliminate_zeros()
    X[:, 2] += 1.5 * X[:, 1] * _means(contacts, X[:, [0]])[:, 0] / _means(contacts, X[:, [0]]).std()
    table = find_signaling(dec, X, np.zeros(len(X)), [(0, 1, [2]), *((3 * k, 3 * k + 1, [3 * k + 2]) for k in range(1, 20))]).table
    assert table.p_val[0] < 1e-6 and not (table.q_val[1:] < 0.05).any() and (table.p_val[1:] < 0.05).sum() <= 4      # one time in a hundred more than that
    flat = rng.uniform(0.0, 500.0, (4000, 2))                                               # a flat tissue is the same whether or not it has a third coordinate, and takes no more room
    deep = np.column_stack([flat, np.zeros(4000)])
    assert _Apart(SpatialComplex(deep, device="cpu", seed=0).place, np.zeros(4000, dtype=np.int64)).points < 10 * 4000
    X = rng.normal(0.0, 1.0, (4000, 40))
    of = lambda x: find_signaling(SpatialComplex(x, device="cpu", seed=0), X, np.zeros(4000), [(0, 1, [2]), (3, 4, [5])]).table[["p_val", "ligand_p_val", "coloc_p_val"]].to_numpy()
    assert np.allclose(of(flat), of(deep), atol=0.02)


def test_targets_that_share_a_hidden_field_are_one_witness():
    """Twenty targets share a field over the tissue that no other gene knows of. With a ligand that is a field as well they all go, or none does: that is one accident, not twenty."""
    rng, side = np.random.default_rng(101), 45
    X = rng.standard_normal((side**2, 124))
    X[:, :64] += _fields(side, 3.0, 64, rng)
    X[:, 64:84] += 0.65 * _fields(side, 4.0, 1, rng)
    table = find_signaling(SpatialComplex(_grid(side, rng), device="cpu", seed=0), X, np.zeros(side**2), [(k, 32 + k, range(64, 84)) for k in range(32)]).table
    assert np.sum(table.ligand_p_val < 0.01) <= 1 and np.sum(table.p_val < 0.01) <= 1


def test_order_units_and_labels_do_not_matter():
    dec, X, kind = _tissue(3, side=30, planted=3)
    pairs, numbers = _asked(3, 5, np.random.default_rng(0)) + [(0, 20)], ["p_val", "t_stat", "effect_r", "length_scale", "ligand_p_val", "spread_p_val", "coloc_p_val"]
    names, rng = np.array([f"g{i}" for i in range(X.shape[1])]), np.random.default_rng(4)
    of = lambda dec, X, domains, names=names: find_signaling(dec, X, domains, [(f"g{l}", f"g{r}", *[[f"g{g}" for g in t] for t in more]) for l, r, *more in pairs], gene_names=names).table[numbers].to_numpy()
    base, coords = of(dec, X, kind), np.asarray(dec.coords, dtype=np.float64)
    cells, genes = rng.permutation(len(X)), rng.permutation(X.shape[1])
    same = lambda a, b=base, **q: np.allclose(a, b, equal_nan=True, **(q or dict(rtol=0.0, atol=0.0)))
    assert same(of(SpatialComplex(coords[cells], device="cpu", seed=0), X[np.ix_(cells, genes)], kind[cells], names[genes]))
    twice = sp.csr_matrix((np.repeat(X.ravel() / 2.0, 2), np.tile(np.repeat(np.arange(X.shape[1]), 2), len(X)), 2 * X.shape[1] * np.arange(len(X) + 1)), shape=X.shape)      # every value in two halves
    kept = twice.copy()
    assert same(of(dec, sp.csr_matrix(X), kind), atol=1e-9) and same(of(dec, twice, kind), atol=1e-9)
    assert all(np.array_equal(getattr(twice, k), getattr(kept, k)) for k in ("data", "indices", "indptr")), "the input is not to be touched"
    assert same(of(dec, X * rng.lognormal(0.0, 3.0, X.shape[1]), kind), rtol=5e-3, atol=2e-4), "units of a gene"
    other = of(SpatialComplex(_turned(coords, 37.0) * [-1000.0, 1000.0] + 500.0, device="cpu", seed=0), X, kind)
    assert same(np.delete(other, 3, axis=1), np.delete(base, 3, axis=1)) and np.allclose(other[:, 3], 1000.0 * base[:, 3]), "turned, mirrored, and in other units"
    assert same(of(dec, X, pd.Categorical([f"kind {k}" for k in kind]))) and same(of(dec, X, kind.astype(np.float64) - 1.0))
    side = coords[:, 0] > np.median(coords[:, 0])
    apart = of(SpatialComplex(coords, samples=side, device="cpu", seed=0), X, kind)
    assert same(of(SpatialComplex(coords + 1e5 * side[:, None], samples=np.where(side, "a", "b"), device="cpu", seed=0), X, kind), apart, rtol=1e-9), "names of sections, and where they lie"
    stacked = SpatialComplex(coords[np.arange(len(X)) // 2 * 2], device="cpu", seed=0)      # two cells at every place
    assert same(of(stacked, X * rng.lognormal(0.0, 3.0, X.shape[1]), kind), of(stacked, X, kind), rtol=5e-3, atol=2e-4), "units of a gene, where cells share a place"


def test_a_few_cells_less_change_little():
    """One cell in a hundred is taken away: how cells are cut into groups changes, the answers hardly do."""
    alike = []
    for seed in range(2):
        dec, X, kind = _tissue(400 + seed, planted=8)
        pairs, coords, kept = _asked(8, 30, np.random.default_rng(seed)), np.asarray(dec.coords), np.sort(np.random.default_rng(seed).choice(len(X), len(X) - len(X) // 100, replace=False))
        p = [find_signaling(SpatialComplex(coords[k], device="cpu", seed=0), X[k], kind[k], pairs).table.p_val for k in (np.arange(len(X)), kept)]
        alike.append(np.corrcoef(*(norm.isf(np.clip(q, 1e-9, 1.0 - 1e-3)) for q in p))[0, 1])
    assert np.mean(alike) > 0.85, alike


def test_what_cannot_be_answered_is_not():
    dec, X, kind = _tissue(5, side=20)
    X[:, 7], X[:, 8] = 0.0, 2.5
    empty = find_signaling(dec, X, kind, [])
    table = find_signaling(dec, X, kind, [(7, 20, [50]), (0, 8, [50, 51]), (0, 20, [7]), (0, 20, [0]), (1, 1, [50]), (7, 8)]).table
    assert list(empty.table.columns) == list(table.columns) and len(empty.table) == 0
    assert (table.p_val[[0, 1, 2, 5]] > 0.9).all() and table.p_val.notna().all() and np.isnan(table.coloc_p_val[4])
    X[:, 9] = kind == kind[0]
    alone = find_signaling(dec, X, kind == kind[0], [(0, 20, [9])]).table
    assert alone.p_val[0] == 1.0 and alone.t_stat[0] == 0.0 and alone.effect_r[0] == 0.0, "nothing is left of a gene that is the domain itself"
    for value in (0.0, 1.0):
        nothing = find_signaling(dec, np.full(X.shape, value), kind, [(0, 20, [50]), (0, 20)]).table
        assert (nothing[["p_val", "ligand_p_val", "coloc_p_val"]] == 1.0).all(axis=None) and (nothing.effect_r == 0.0).all()
    with pytest.raises(ValueError, match="no target"):
        find_signaling(dec, X, kind, [(0, 20, [])])
    for side in (3, 5, 8):
        dec, X, kind = _tissue(6, side=side)
        assert (find_signaling(dec, X, kind, [(0, 20, [50, 51]), (1, 21)]).table.p_val > 1e-3).all()
    with pytest.raises(ValueError):
        find_signaling(dec, X[1:], kind[1:], [(0, 20)])
    with pytest.raises(ValueError):
        find_signaling(dec, X, kind[1:], [(0, 20)])
    for make in (np.array, sp.csr_matrix):
        bad = X.copy()
        bad[3, 100] = np.nan
        with pytest.raises(ValueError):
            find_signaling(dec, make(bad), kind, [(0, 20)])
    skipped = find_signaling(dec, X, kind, [("no such gene", "g0")], gene_names=[f"g{i}" for i in range(X.shape[1])])
    assert len(skipped.table) == 0 and skipped.n_skipped_pairs == 1
    with pytest.raises(KeyError, match="no such gene"):
        find_signaling(dec, X, kind, [("no such gene", "g0")], gene_names=[f"g{i}" for i in range(X.shape[1])], skip_missing=False)
    with pytest.raises(KeyError, match="2 genes are named"):
        find_signaling(dec, X, kind, [("g1", "g0")], gene_names=["g0", "g1", "g1", *(f"g{i}" for i in range(3, X.shape[1]))])
    for beyond in (X.shape[1], -1):
        with pytest.raises(IndexError, match="there is no gene"):
            find_signaling(dec, X, kind, [(0, beyond)])


def test_cells_that_share_a_few_places():
    """Where cells sit at a few places, what a place does and what the ligand there does cannot be told apart. Nothing signals, and nothing is found."""
    for places in (1, 2, 3, 6, 30):
        p = []
        for seed in range(2):
            rng = np.random.default_rng([83, places, seed])
            at = np.append(np.arange(places), rng.integers(0, places, 900 - places))
            X = np.log1p(rng.poisson(rng.gamma(1.0, 1.0, 40) * np.exp(rng.normal(0.0, 0.4, (places, 40)))[at])).astype(np.float64)
            dec = SpatialComplex(rng.uniform(0.0, 10.0, (places, 2))[at], device="cpu", seed=0)
            p.append(find_signaling(dec, X, np.zeros(900), [(k, 8 + k, [16 + k, 24 + k]) for k in range(8)]).table[["p_val", "ligand_p_val", "coloc_p_val"]].to_numpy())
        p = np.vstack(p)
        assert np.all(np.mean(p < 0.05, axis=0) <= 0.2) and p.min() > 1e-3, f"{places} places: {np.mean(p < 0.05, axis=0)}, {p.min()}"


def test_a_state_that_asked_genes_make_is_none():
    """
    A receptor varies much where no ligand is made, and hardly where it is; its target goes with it. Both vary together, more than noise: a state, but for these two genes there is none.
    What it says of the other genes is chance, and goes with the very accidents of the two.
    """
    for others in (0, 60):
        p = []
        for seed in range(10):
            rng = np.random.default_rng([7, seed])
            coords = _grid(35, rng)
            here = coords[:, 0] < 175.0
            ligand, receptor = np.where(here, np.maximum(rng.normal(2.0, 1.5, len(coords)), 0.0), 0.0), rng.normal(5.0, np.where(here, 0.05, 2.0))
            X = np.column_stack([ligand, receptor, receptor + rng.normal(0.0, 1.0, len(coords)), rng.normal(0.0, 1.0, (len(coords), others))])
            p.append(find_signaling(SpatialComplex(coords, device="cpu", seed=0), X, here, [(0, 1, [2])]).table.p_val[0])
        assert np.sum(np.array(p) < 0.05) <= 2 and min(p) > 1e-3, f"{others} other genes: {np.round(p, 4).tolist()}"


def test_sections_are_apart_and_compared_among_themselves():
    parts = [_tissue(20 + s, side=36, planted=6) for s in range(3)]
    coords, X = np.vstack([np.asarray(p[0].coords) for p in parts]), np.vstack([p[1] * (1.0 + 0.3 * s) + 0.5 * s for s, p in enumerate(parts)])      # one on top of the other, each measured in its own way
    section, kind = np.repeat(np.arange(3), 36**2), np.concatenate([p[2] for p in parts])
    dec = SpatialComplex(coords, samples=section, device="cpu", seed=0)
    table = find_signaling(dec, X, kind, _asked(6, 40, np.random.default_rng(0))).table
    assert (table.p_val[:6] < 0.05).mean() >= 0.5
    assert (table.p_val[6:] < 0.05).mean() <= 0.125
    views = np.vstack([_turned(coords[section == s], 50.0 * s) + 1e4 * s for s in range(3)])
    again = find_signaling(SpatialComplex(views, samples=section, device="cpu", seed=0), X, kind, _asked(6, 40, np.random.default_rng(0))[:4]).table
    assert np.array_equal(again.p_val, table.p_val[:4]), "every section may be turned by itself"
