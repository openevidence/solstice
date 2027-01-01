"""Gene tests on values that are no counts, how far ligands reach, and cell types of which only one makes a gene."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import solstice
from solstice import SpatialComplex, find_signaling, find_svgs
from solstice.svg import _normal_scores


def _uneven(seed: int, n: int = 2500, genes: int = 200) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    """Counts in cells of which seven times as much is seen on one side as on the other; three genes are twice as strong in the upper half."""
    rng = np.random.default_rng([280, seed])
    c = rng.uniform(0.0, 50.0, (n, 2))
    P = np.tile(rng.dirichlet(np.full(genes, 0.8)), (n, 1))
    P[:, :3] = 0.01 * np.where(c[:, 1:] > 25.0, 2.0, 1.0)
    return rng.poisson(100.0 * (1.0 + 6.0 * c[:, :1] / 50.0) * rng.lognormal(0.0, 0.3, (n, 1)) * P).astype(np.float64), c, rng


@pytest.mark.parametrize("kind", ["log of noisy counts", "log per 10,000, 10% noise", "the same, z-scores cut at 10"])
def test_genes_are_compared_among_cells_seen_equally_well(kind):
    X, c, rng = _uneven(1)
    log = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0))
    noisy = log * rng.lognormal(0.0, 0.1, log.shape)
    Z = {"log of noisy counts": np.log1p(X * rng.lognormal(0.0, 0.1, X.shape)), "log per 10,000, 10% noise": noisy,
         "the same, z-scores cut at 10": np.clip((noisy - noisy.mean(axis=0)) / noisy.std(axis=0), -10.0, 10.0)}[kind].astype(np.float32)
    dec = SpatialComplex(c, device="cpu")
    q = find_svgs(dec, Z).qvals
    assert (q[:3] < 1e-3).all() and (q[3:] < 0.05).sum() <= 2
    if Z.min() >= 0.0:
        assert np.array_equal(find_svgs(dec, sp.csr_matrix(Z)).qvals, q)


@pytest.mark.parametrize("single", [False, True])
def test_genes_do_not_depend_on_the_order_of_cells_that_share_a_place(single):
    """Two cells at one place, some with one gene each, the same one: they differ in nothing but how much was seen of them."""
    X, c, rng = _uneven(6, n=1200, genes=40)
    c[600:] = c[:600]
    some = np.flatnonzero(rng.random(600) < 0.4)
    for cell, times in ((some, 1.0), (some + 600, 9.0)) if single else ():
        X[cell] = 0.0
        X[cell, some % 40] = times
    Z = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 50.0)) * rng.lognormal(0.0, 0.05, X.shape)
    p = find_svgs(SpatialComplex(c, device="cpu"), Z).pvals
    for _ in range(4):
        cells = rng.permutation(1200)
        assert np.array_equal(find_svgs(SpatialComplex(c[cells], device="cpu"), Z[cells]).pvals, p)


def test_scores_say_nothing_of_the_class():
    rng = np.random.default_rng(281)
    cls = rng.integers(0, 7, 3000)
    X = np.where(rng.random((3000, 5)) < 0.1 * (cls[:, None] + 1), rng.gamma(1.0, 1.0 + cls[:, None], (3000, 5)), 0.0)
    X[:, 4] -= 1.0
    S = _normal_scores(X, cls)
    for k in range(7):
        assert np.allclose(S[cls == k].mean(axis=0), 0.0, atol=1e-12)
        for g in range(5):
            o = np.argsort(X[cls == k, g], kind="stable")
            assert (np.diff(S[cls == k, g][o]) >= 0.0).all()
    assert np.allclose(S.std(axis=0), 1.0) and np.array_equal(_normal_scores(sp.csr_matrix(X), cls), S)
    assert np.allclose(_normal_scores(X), _normal_scores(X, np.zeros(3000, dtype=np.int64)))


def test_counts_that_stray_in_one_place_only_do_not_make_a_gene_vary():
    """A gene without a pattern whose spread is larger where more is seen of the cells."""
    rng = np.random.default_rng(282)
    c = rng.uniform(0.0, 50.0, (2500, 2))
    depth = 200.0 * rng.lognormal(0.0, 1.0, 2500)
    X = rng.poisson(depth[:, None] * rng.dirichlet(np.full(300, 1.4)) * rng.gamma(0.5, 2.0, (2500, 300))).astype(np.float64)
    assert (find_svgs(SpatialComplex(c, device="cpu"), X).qvals < 0.05).sum() <= 1


@pytest.mark.parametrize("length", [4.0, 8.0, 12.0])
def test_the_range_of_a_ligand_is_told(length):
    side, step, told = 60, 10.0, []
    for seed in range(3):
        rng = np.random.default_rng([283, seed])
        c = step * (np.column_stack(np.divmod(np.arange(side**2), side)) + rng.normal(0.0, 0.08, (side**2, 2)))
        dec = SpatialComplex(c, device="cpu")
        X = rng.normal(size=(len(c), 25))
        X[:, 0], X[:, 1] = np.maximum(X[:, 0] - 1.2, 0.0), np.maximum(X[:, 1], 0.0)
        around = dec.solve_resolvent(X[:, 0], lam=length * step)
        dose = (X[:, 1] - X[:, 1].mean()) * (around - around.mean())
        X[:, 2:5] = 1.5 * dose[:, None] / dose.std() + 0.35 * rng.normal(size=(len(c), 3))
        told.append(find_signaling(dec, X, np.zeros(len(c)), [(0, 1, [2, 3, 4])]).table.length_scale.iloc[0] / step)
    assert abs(np.log(np.median(told) / length)) < np.log(1.35), told


def test_a_pair_of_cell_types_needs_both_ends():
    """Type 0 is full of gene 0 and type 1 of gene 1. Together they are a pair; with genes that are the same everywhere they are not."""
    rng = np.random.default_rng(284)
    c = rng.uniform(0.0, 60.0, (2400, 2))
    kind = ((c[:, 0] > 30.0).astype(int) + 2 * (c[:, 1] > 30.0)).astype(str)
    mean = 120.0 * (1.0 + 3.0 * c[:, :1] / 60.0) * np.tile(rng.dirichlet(np.full(40, 1.0)), (2400, 1))
    mean[kind == "0", 0] *= 12.0
    mean[kind == "1", 1] *= 12.0
    pairs = [(0, 1)] + [(0, g) for g in range(2, 20)] + [(g, 1) for g in range(20, 38)]
    table = find_signaling(SpatialComplex(c, device="cpu"), rng.poisson(mean).astype(np.float64), kind, lr_pairs=pairs, cell_types=kind).by_cell_type
    both = table[(table.pair == "0->1") & (table.source == "0") & (table.target == "1")]
    assert both.q_val.iloc[0] < 1e-3 and (table.q_val[table.pair != "0->1"] < 0.05).mean() < 0.01      # where one end was enough, one in six


def _turned(c: np.ndarray, how: str) -> np.ndarray:
    a = 1.234
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return {"turned": c @ turn.T, "mirrored": c * [1.0, -1.0], "all": (c @ turn.T * [1.0, -1.0]) * 100.0 + [500.0, -300.0]}[how]


GRIDS = {
    "20 x 16 squares": np.array([(i, j) for i in range(20) for j in range(16)], dtype=float),
    "18 x 18 squares": np.array([(i, j) for i in range(18) for j in range(18)], dtype=float),
    "18 x 18 hexagons": np.array([(i + 0.5 * (j % 2), j * 3**0.5 / 2.0) for i in range(18) for j in range(18)]),
}


@pytest.mark.parametrize("grid", list(GRIDS))
@pytest.mark.parametrize("how", ["turned", "mirrored", "all"])
def test_a_grid_that_is_its_own_mirror_image_lies_as_what_it_holds_tells(grid, how):
    """Its shape has several frames that look the same: which one is taken may not hang on how it lay under the microscope."""
    c, rng = GRIDS[grid], np.random.default_rng(285)
    mean = np.full((len(c), 36), 2.0)
    mean[c[:, 0] > np.median(c[:, 0]), :6] = 4.0
    X = rng.poisson(mean).astype(float)
    one, other = (SpatialComplex(x, device="cpu", seed=0) for x in (c, _turned(c, how)))
    assert abs(one.G0 - other.G0).max() < 1e-12
    for V in (X, np.log1p(X) * rng.lognormal(0.0, 0.05, X.shape)):
        a, b = find_svgs(one, V), find_svgs(other, V)
        assert np.array_equal(a.qvals < 0.05, b.qvals < 0.05) and np.abs(a.pvals - b.pvals).max() < 1e-9
    a, b = (solstice.SOLSTICE(device="cpu", seed=0).fit(X, x) for x in (c, _turned(c, how)))
    assert np.array_equal(a.domains, b.domains) and np.abs(a.confidence - b.confidence).max() < 1e-6


def test_either_diagonal_of_a_square_weighs_the_same():
    c = np.array([(i, j) for i in range(6) for j in range(6)], dtype=float)
    dec = SpatialComplex(c, device="cpu", seed=0)
    inside = lambda k: 0 < k % 6 < 5 and 0 < k // 6 < 5  # noqa: E731
    slanted = {(u, v): w for (u, v), w in zip(dec.edges.tolist(), dec.star1) if abs(v - u) in (5, 7)}
    assert len(slanted) == 2 * 25 and np.ptp(list(slanted.values())) < 1e-12
    assert np.ptp([dec.star0[k] for k in range(36) if inside(k)]) < 1e-12


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("form", [np.asarray, sp.csr_matrix])
def test_gene_tests_refuse_values_that_are_no_numbers(bad, form):
    rng = np.random.default_rng(286)
    c, X = rng.uniform(0.0, 12.0, (150, 2)), rng.poisson(2.0, (150, 20)).astype(float)
    X[2, 1] = bad
    with pytest.raises(ValueError, match="NaN or Inf"):
        find_svgs(SpatialComplex(c, device="cpu"), form(X))


def test_shapes_and_numbers_of_domains_that_cannot_be():
    rng = np.random.default_rng(287)
    c, X = rng.uniform(0.0, 12.0, (150, 2)), rng.poisson(2.0, (150, 20)).astype(float)
    with pytest.raises(ValueError, match="150 cells|149 cells"):
        solstice.SOLSTICE(device="cpu").fit(X, c[:-1])
    with pytest.raises(ValueError, match="matrix"):
        find_svgs(SpatialComplex(c, device="cpu"), np.ones(150))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert solstice.SOLSTICE(device="cpu").fit(X[:64], c[:64], n_domains=64).n_domains == 64
    for k in (0, -3, 151):
        with pytest.raises(ValueError, match="n_domains"):
            solstice.SOLSTICE(device="cpu").fit(X, c, n_domains=k)


@pytest.mark.parametrize("arguments", [["-o", "-"], ["-o", "out.h5ad.gz"], ["-o", "nowhere/out.h5ad"], ["-o", "out.h5ad", "--n-domains", "0"], ["-o", "out.h5ad", "--n-domains", "-3"]])
def test_the_command_line_refuses_what_it_cannot_do_before_it_computes(tmp_path, monkeypatch, arguments):
    from solstice.cli import main

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stop:
        main(["fit", "there_is_no_such_file.h5ad", *arguments])
    assert stop.value.code == 2 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("alike", ["quantiles", "moments"])
def test_the_order_of_genes_with_the_same_values_changes_nothing(alike):
    """After quantile normalization every gene has the same values, in other cells: nothing that is told by them alone says which gene comes first."""
    rng = np.random.default_rng(290)
    c = rng.uniform(0.0, 30.0, (900, 2))
    depth = 1.0 + 4.0 * c[:, :1] / 30.0
    X = rng.poisson(depth * rng.lognormal(0.5, 0.6, 50), (900, 50)) * rng.lognormal(0.0, 0.1, (900, 50)) + 0.01 * rng.random((900, 50))
    X[:, :5] *= 1.0 + 2.0 * (np.sin(c[:, :1] / 3.0) > 0.0)
    if alike == "quantiles":
        X = np.sort(np.log1p(X), axis=0).mean(axis=1)[X.argsort(axis=0).argsort(axis=0)]
    else:
        X[:, 10:20] = X[rng.permuted(np.tile(np.arange(900), (10, 1)), axis=1).T, 10 + np.arange(10) % 2]
        X[:, 20:22] = X[:, 10:12]
    dec = SpatialComplex(c, device="cpu")
    p = find_svgs(dec, X).pvals
    for _ in range(3):
        genes, cells = rng.permutation(50), rng.permutation(900)
        assert np.abs(find_svgs(dec, X[:, genes]).pvals - p[genes]).max() < 1e-5               # as near as the largest peak of a periodogram is found on any processor
        assert np.abs(find_svgs(SpatialComplex(c[cells], device="cpu"), X[cells][:, genes]).pvals - p[genes]).max() < 1e-5


def test_a_slope_that_turns_says_nothing_about_changes_of_spread(monkeypatch):
    """How far a slope that changes its sign lets a sum stray is known of responses, not of how far they stray: of that nothing is told, and it must not count as little known."""
    from solstice import signaling

    rng = np.random.default_rng(291)
    c = np.column_stack(np.divmod(np.arange(1600), 40)) + rng.normal(0.0, 0.1, (1600, 2))
    dec = SpatialComplex(c, device="cpu")
    X = rng.normal(size=(1600, 24))
    pairs = [(i, 6 + i, [12 + i, 18 + i]) for i in range(6)]
    seen, place = [], signaling._Steep.in_place

    def in_place(self, F):
        out, plain = place(self, F), self.apart.strays(self._rest(F), self.receptor, self.ligand, self.answer)
        more = self.given.shape[1]
        seen.append(F.shape[1] > more and np.array_equal(out[0][more:], plain[0][more:]) and np.array_equal(out[1][more:], plain[1][more:]))
        return out

    monkeypatch.setattr(signaling._Steep, "in_place", in_place)
    find_signaling(dec, X, np.zeros(1600, dtype=int), pairs)
    assert seen and all(seen)


def test_counts_of_a_pbx_file_are_normalized_for_signaling(tmp_path):
    from test_pbx import write_synthetic_pbx

    from solstice.anndata_io import _normalize_cp10k_log1p

    rng = np.random.default_rng(288)
    c = rng.uniform(0.0, 20.0, (400, 2)).astype(np.float32).astype(float)
    X = sp.csr_matrix(rng.poisson(3.0 * (1.0 + 4.0 * c[:, :1] / 20.0), (400, 12)).astype(np.float32))
    names, pairs = [f"G{i}" for i in range(12)], [("G0", "G1"), ("G2", "G3")]
    path = write_synthetic_pbx(tmp_path / "t.pbx", X, c, names)
    domains = np.zeros(400, dtype=int)
    given = find_signaling(SpatialComplex(c, device="cpu"), _normalize_cp10k_log1p(X), domains, lr_pairs=pairs, gene_names=names).table
    read = find_signaling(str(path), None, domains, lr_pairs=pairs).table
    m = solstice.SOLSTICE(device="cpu", seed=0)
    m.fit(str(path), n_domains=1)
    assert np.array_equal(read.p_val, given.p_val) and np.array_equal(m.find_signaling(str(path), pairs, domains=domains).table.p_val, given.p_val)
