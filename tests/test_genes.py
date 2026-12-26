"""The gene test: exact weights, the exact law of exchanged cells, no false calls for rare or common genes, power for small spots, one answer whatever the seed."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from solstice import SpatialComplex, find_svgs
from solstice.arrays import Arrays, Level
from solstice.canonical import canonical_cell_order
from solstice.focal import HotSpots, like_cells
from solstice.solver import Smoother
from solstice.svg import NEAR, _Band, _normal_scores, _tree_basis


def _tissue(seed, n=900, packed=0.0):
    """Cells at random places; a share of them packed into a corner."""
    rng = np.random.default_rng([31, seed])
    c = rng.uniform(0, np.sqrt(n), (n, 2))
    c[: int(packed * n)] *= 0.35
    return c, rng


def _islets(seed, n=1600, spots=20, plain=180, cells=12, fold=30.0, rate=0.05, wild=0):
    """Genes that are raised in one islet each, and genes without any pattern."""
    c, rng = _tissue(seed, n)
    mu = np.hstack([np.full((n, spots), rate), np.full((n, plain), 0.5)])
    for g in range(spots):
        centre = rng.uniform(0.1, 0.9, 2) * np.sqrt(n)
        mu[np.argsort(np.linalg.norm(c - centre, axis=1))[:cells], g] *= fold
    X = rng.poisson(mu * rng.lognormal(0, 0.4, (n, 1))).astype(np.float32)
    for g in range(X.shape[1] if wild else 0):
        X[rng.choice(n, wild, replace=False), g] += 60
    return sp.csr_matrix(X), c


def _in_order(c):
    """The tissue with its cells in spatial order, as the gene test takes it, and its pieces."""
    dec = SpatialComplex(c, device="cpu", seed=0)
    dec = dec.taken_in(canonical_cell_order(dec.coords, dec.sample_codes))
    return dec, connected_components(dec.G0, directed=False)[1]


@pytest.mark.parametrize("dims,cells,steps", [(2, 1, NEAR), (2, 6, NEAR), (2, 1, 4 * NEAR), (3, 1, NEAR), (3, 8, NEAR)])
def test_weights_of_the_law_of_a_band(dims, cells, steps):
    """What is read off the tree basis against the matrix of the form, written out for all pairs of cells."""
    n = 480
    dec, piece = _in_order(np.random.default_rng(5).uniform(0, n ** (1 / dims), (n, dims)))
    arrays = Arrays(False)
    level = Level(arrays, dec, piece, piece, cells)
    basis = _tree_basis(level.coords, level.codes, np.arange(level.n), np.random.default_rng(0), columns=level.n)
    assert basis.shape == (level.n, level.n) and np.allclose((basis.T @ basis).toarray(), np.eye(level.n), atol=1e-12)
    band = _Band(arrays, level, basis, steps)
    B = band.broad(level.means(np.eye(n)))
    A = B.T @ B
    others = A - np.diag(np.diag(A))
    by_group = lambda v: np.bincount(level.group, v, level.n)  # noqa: E731
    a1, pairs, triples = band._weights
    assert np.allclose(a1, by_group(np.diag(A)), rtol=1e-3)
    assert np.allclose(pairs, 2.0 * by_group(np.sum(others ** 2, axis=1)), rtol=2e-2)
    assert np.isclose(triples.sum(), 8.0 * np.trace(others @ others @ others), rtol=0.05)
    assert np.isclose(band._cubes.sum(), 4.0 * np.sum(others ** 3), rtol=0.15)


def test_tree_basis_keeps_functions_apart_when_columns_are_few():
    dec, piece = _in_order(_tissue(0, 3000)[0])
    level = Level(Arrays(False), dec, piece, piece, 1)
    few, full = (_tree_basis(level.coords, level.codes, np.arange(level.n), np.random.default_rng(0), columns=k) for k in (100, 3000))
    assert few.shape[1] < 200 and np.allclose(np.asarray(few.multiply(few).sum(axis=1)).ravel(), 1.0)
    own_few, own_full = (np.sum(Z.toarray() * level.walk(Z.toarray(), 8), axis=1) for Z in (few, full))
    assert np.sqrt(np.mean((own_few - own_full) ** 2)) < 0.1 * own_full.mean() and abs(own_few.mean() / own_full.mean() - 1.0) < 0.01


@pytest.mark.parametrize("kind", ["rates", "present"])
def test_chance_of_a_place_is_that_of_cells_trading_places(kind):
    """The saddlepoint formula against 400,000 exchanges inside the depth classes, at the highest place of every gene."""
    X, c = _islets(3, n=900, spots=0, plain=12)
    order = canonical_cell_order(c, np.zeros(900, dtype=np.int64))
    dec, piece = _in_order(c)
    X = X[order].toarray().astype(float)
    depth = X.sum(axis=1)
    S = _normal_scores((X > 0) * 1.0 if kind == "present" else X / np.maximum(depth, 1.0)[:, None]).astype(np.float32)
    arrays, cls = Arrays(False), like_cells(depth, dec.sample_indices)
    level = Level(arrays, dec, piece, piece, 1)
    W = level.ends(np.arange(900), 2).toarray()
    own = np.diag(W).copy()
    np.fill_diagonal(W, 0.0)
    rest = np.sum(W ** 2, axis=1)
    W /= np.maximum(W.sum(axis=1), 1e-12)[:, None]
    place = np.argmax(np.where(own[:, None] < 0.4, W @ S, -9.0), axis=0)
    rng, chance, sampled = np.random.default_rng(1), np.empty(12), np.empty(12)
    for g, i in enumerate(place):
        alone = np.ones(900)
        alone[i] = own[i]                    # the only place that is looked at
        chance[g] = HotSpots(arrays, level, {2: (alone, rest)}, [slice(0, 900)], cls)(S, np.ones((1, 12)), balanced=False)[0, g]
        got = np.zeros(400_000)
        for j in np.flatnonzero(W[i] > 0.0):
            got += W[i, j] * S[rng.choice(np.flatnonzero(cls == cls[j]), len(got)), g]
        sampled[g] = np.mean(got >= W[i] @ S[:, g] - 1e-4)
    enough = sampled * 400_000 > 60                    # present or not: a sum of few values has jumps, of which the formula gives the middle
    assert enough.sum() >= 6 and np.all(np.abs(np.log(chance[enough] / sampled[enough])) < (0.4 if kind == "rates" else 0.9)), np.c_[chance, sampled]


def test_spots_of_a_dozen_cells_are_found_and_nothing_else():
    found = false = 0
    for seed in range(3):
        X, c = _islets(seed)
        q = find_svgs(SpatialComplex(c, device="cpu", seed=0), X, seed=0).qvals < 0.05
        found, false = found + int(q[:20].sum()), false + int(q[20:].sum())
    assert found >= 45 and false <= 5, (found, false)


def test_two_wild_values_do_not_hide_a_spot():
    X, c = _islets(0, wild=2)
    q = find_svgs(SpatialComplex(c, device="cpu", seed=0), X, seed=0).qvals < 0.05
    assert q[:20].sum() >= 10 and q[20:].sum() <= 2


@pytest.mark.parametrize("n,packed,parts", [(1600, 0.0, 6), (12_000, 0.5, 8)])
def test_rare_genes_are_no_patterns(n, packed, parts):
    """Genes with 2 to 60 molecules, in small tissue and in unevenly packed large tissue (many tiles): two neighbours that both have one are chance."""
    c, rng = _tissue(9, n, packed)
    depth = rng.lognormal(0, 0.5, n)
    X = rng.poisson(np.outer(depth, np.r_[10 ** rng.uniform(0.3, 1.8, 400), np.full(100, 0.5 * n)] / depth.sum())).astype(np.float32)
    out = find_svgs(SpatialComplex(c, device="cpu", seed=0), sp.csr_matrix(X), seed=0)
    assert (out.qvals < 0.05).sum() <= 1
    for part in ("p_global", "p_focal_gkf", "p_periodic_whittle"):
        p = out.table[part].to_numpy()[:400]
        assert p.min() > 1e-5 and np.mean(p < 0.001) < 0.01 * parts, (part, p.min())


@pytest.mark.parametrize("form", ["counts", "present", "logarithms"])
@pytest.mark.parametrize("packed", [0.0, 0.5])
def test_no_spots_where_cells_have_traded_places(form, packed):
    c, rng = _tissue(9, 1600, packed)
    X = rng.poisson(rng.gamma(0.5, 0.6, 400) * rng.lognormal(0, 0.8, (1600, 1))).astype(np.float32)
    if form == "present":
        X = (X > 0).astype(np.float32)
    elif form == "logarithms":
        X = np.log1p(X / np.maximum(X.sum(axis=1, keepdims=True), 1) * 200)
    out = find_svgs(SpatialComplex(c, device="cpu", seed=0), sp.csr_matrix(X), seed=0)
    p = out.table["p_focal_gkf"].to_numpy()
    assert np.mean(p < 0.05) < 0.11 and np.mean(p < 0.01) < 0.03 and p.min() > 1e-6 and (out.qvals < 0.05).sum() <= 1


@pytest.mark.parametrize("present", [False, True])
def test_mixed_cell_sizes_and_uneven_capture_are_no_pattern(present):
    """Four cell types of unlike size and profile at random places, in tissue that captures ten times more on one side than on the other."""
    rng = np.random.default_rng(4)
    c, n, genes = np.random.default_rng(3).uniform(0, 50, (2500, 2)), 2500, 300
    kind, p = rng.integers(0, 4, n), rng.gamma(0.3, 1.0, genes)
    q = p * rng.gamma(2.0, 0.5, (4, genes))
    q /= q.sum(axis=1, keepdims=True)
    X = rng.poisson((200 + 1800 * c[:, :1] / 50) * np.array([0.5, 1.0, 2.0, 4.0])[kind][:, None] / 1.875 * q[kind]).astype(np.float32)
    out = find_svgs(SpatialComplex(c, device="cpu", seed=0), sp.csr_matrix((X > 0).astype(np.float32) if present else X), seed=0)
    assert (out.qvals < 0.05).sum() <= 1


def test_a_place_with_one_neighbour_has_the_chance_of_that_neighbour():
    """Pairs of cells far from everything else: a rare value next door is no more surprising than it is rare."""
    grid = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(20.0), np.arange(20.0))])
    pairs = np.array([[100.0 + 40 * i, 40.0 * j + k] for i in range(4) for j in range(4) for k in (0, 1)])
    c = np.vstack([grid, pairs])
    X = np.random.default_rng(0).poisson(1.0, (len(c), 12)).astype(np.float32)
    X[:, :4] = 0
    for g in range(4):
        X[np.random.default_rng(g).choice(400, 7, replace=False), g] = 1
        X[400 + 2 * g, g] = 1
    p = find_svgs(SpatialComplex(c, device="cpu", seed=0), sp.csr_matrix(X), seed=0).table["p_focal_gkf"].to_numpy()
    assert p.min() > 1e-3


def test_same_calls_whatever_the_seed_the_order_and_the_batches():
    X, c = _islets(4, fold=12.0)
    runs = [find_svgs(SpatialComplex(c, device="cpu", seed=0), X, seed=s).pvals for s in range(3)]
    runs.append(find_svgs(SpatialComplex(c, device="cpu", seed=0), X, seed=0, batch_genes=7).pvals)
    order = np.random.default_rng(0).permutation(len(c))
    runs.append(find_svgs(SpatialComplex(c[order], device="cpu", seed=0), X[order], seed=0).pvals)
    logs = np.log(np.stack(runs))
    assert np.abs(logs[1:] - logs[0]).max() < 1e-6


def test_samples_are_tested_each_on_its_own_places():
    X, c = _islets(1)
    X2, c2 = _islets(2)
    joint = SpatialComplex(np.vstack([c, c2]), samples=np.repeat(["a", "b"], [len(c), len(c2)]), device="cpu", seed=0)
    q = find_svgs(joint, sp.vstack([X, X2]).tocsr(), seed=0).qvals < 0.05
    assert q[:20].sum() >= 15 and q[20:].sum() <= 2


@pytest.mark.parametrize("direct", [True, False])
def test_smoothing_solves_the_linear_system(direct):
    """Factors and conjugate gradients against a dense solution; a column does not depend on the columns beside it."""
    c, rng = _tissue(6, 1500, 0.4)
    dec = SpatialComplex(c, device="cpu", seed=0)
    F = rng.poisson(0.5, (1500, 24)).astype(float)
    for s in dec.lams[:4]:
        truth = np.linalg.solve(np.diag(dec.M_diag) + s * s * dec.K.toarray(), dec.M_diag[:, None] * F)
        smooth = Smoother(dec.M_diag, dec.K, np.arange(1500)[::-1], dec.h0, False, direct)
        assert np.abs(smooth(F, float(s)) - truth).max() < 2e-3 * F.std()
        assert np.allclose(smooth(F[:, 5:6], float(s))[:, 0], smooth(F, float(s))[:, 5], rtol=1e-5)


def test_one_row_tissue_svg_no_nan_and_recovers_signal():
    """One-row (1D) tissues >= 260 spacings long must return finite calibrated SVG q-values alone and in multi-sample studies."""
    import scipy.sparse as sp
    from solstice import SpatialComplex, find_svgs

    rng = np.random.default_rng(8)
    c_row = np.column_stack([np.arange(320, dtype=np.float64), np.zeros(320, dtype=np.float64)])
    X_row = rng.poisson(1.0, (320, 30)).astype(np.float32)
    X_row[:, :5] = rng.poisson(np.where(c_row[:, :1] < 107.0, 3.5, 0.5), (320, 5)).astype(np.float32)

    r1 = find_svgs(SpatialComplex(c_row, device="cpu"), sp.csr_matrix(X_row), seed=0)
    assert not np.any(np.isnan(r1.qvals)), "NaN q-values on single one-row tissue"
    assert int((r1.qvals[:5] < 0.05).sum()) == 5, f"Expected 5/5 true genes, got {(r1.qvals[:5] < 0.05).sum()}"
    assert int((r1.qvals[5:] < 0.05).sum()) <= 2, f"Too many false calls on one-row tissue: {(r1.qvals[5:] < 0.05).sum()}"

    # Multi-sample: normal 2D sample + one-row sample must stay finite for both
    c_2d = rng.uniform(0.0, 25.0, (320, 2))
    X_2d = rng.poisson(1.0, (320, 30)).astype(np.float32)
    X_2d[:, :5] = rng.poisson(np.where(c_2d[:, :1] < 8.3, 3.5, 0.5), (320, 5)).astype(np.float32)
    c_both = np.vstack([c_2d, c_row])
    X_both = sp.vstack([sp.csr_matrix(X_2d), sp.csr_matrix(X_row)], format="csr")
    samp = np.repeat([0, 1], 320)
    r2 = find_svgs(SpatialComplex(c_both, device="cpu", samples=samp), X_both, seed=0)
    assert not np.any(np.isnan(r2.qvals)), "NaN q-values when one sample is a 1D row"
    assert int((r2.qvals[:5] < 0.05).sum()) == 5


def test_binary_01_ubiquitous_gene_focal_depth_null():
    """Ubiquitous (~99.9% detected) binary 0/1 genes under spatially uneven depth must not trigger false focal SVGs."""
    rng = np.random.default_rng(1701)
    side = 45
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (side * side, 2))
    N, G = len(c), 200
    # Smooth 4x depth field with a localized shallow dip (like white-matter / low-UMI spots on real slides)
    r2 = (c[:, 0] - 12.0) ** 2 + (c[:, 1] - 12.0) ** 2
    L = (0.5 + 1.5 * (c[:, 0] / side)) * (1.0 - 0.65 * np.exp(-r2 / 18.0)) * rng.lognormal(0.0, 0.15, N)
    p_g = np.concatenate([rng.uniform(0.08, 0.8, G - 10), np.full(10, 12.0)])
    Xb = sp.csr_matrix((rng.poisson(np.outer(L, p_g)) > 0).astype(np.float32))
    # Ensure the last 10 genes are ~99.9% detected (not constant 1)
    for g in range(G - 10, G):
        if int(Xb[:, g].sum()) == N:
            Xb[0, g] = 0.0
    Xb.eliminate_zeros()
    sv = find_svgs(SpatialComplex(c, device="cpu", seed=0), Xb, seed=0)
    assert int((sv.qvals < 0.05).sum()) == 0, (
        f"False binary 0/1 depth SVGs: {sv.table[sv.table['q_val'] < 0.05][['gene', 'p_focal_gkf', 'q_val']]}"
    )


def test_binary_01_gamma_poisson_and_localized_depth_hotpatch_iut():
    """Berger IUT binary focal test blocks both ubiquitous Gamma-Poisson 1 - mu(d) peaks and localized 3x depth hot-patches."""
    rng = np.random.default_rng(709)
    gx, gy = np.meshgrid(np.arange(50.0), np.arange(50.0))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (2500, 2))
    dec = SpatialComplex(c, device="cpu", seed=0)

    # 1. Localized 3%-area 3x depth hot-patch at det=50% (raw-B alone emits ~11 FPs; Berger IUT emits 0!)
    dep_patch = np.where(np.linalg.norm(c - [25.0, 25.0], axis=1) <= 5.0, 3.0, 1.0)
    dep_patch = dep_patch / dep_patch.mean()
    mu_p = np.outer(dep_patch, np.full(150, -np.log(0.5)))
    Xb_patch = sp.csr_matrix((rng.poisson(mu_p) > 0).astype(np.float32))
    tbl_p = find_svgs(dec, Xb_patch).table
    assert int((tbl_p["q_val"] < 0.05).sum()) == 0, f"Localized depth hot-patch emitted {(tbl_p['q_val'] < 0.05).sum()} FPs"

    # 2. Mixed moderate background (150 genes, rate=0.4) + ubiquitous Gamma-Poisson (50 genes, rate=12.0, r=2)
    #    over a localized 0.12x low-depth hole (r <= 3) * lognormal(0, 0.35): U-only (v0.15.0) emits focal FPs; Berger IUT emits 0!
    rng2 = np.random.default_rng(709)
    dep_low = rng2.lognormal(0.0, 0.35, size=len(c))
    dep_low[np.linalg.norm(c - [25.0, 25.0], axis=1) <= 3.0] *= 0.12
    dep_low = dep_low / dep_low.mean()
    rates_mix = np.concatenate([np.full(150, 0.4), np.full(50, 12.0)])
    mu_gp = np.outer(dep_low, rates_mix)
    lam_gp = rng2.gamma(shape=2.0, scale=mu_gp / 2.0)
    Xb_gp = sp.csr_matrix((rng2.poisson(lam_gp) > 0).astype(np.float32))
    tbl_gp = find_svgs(dec, Xb_gp).table
    assert int((tbl_gp["p_focal_gkf"] < 1e-4).sum()) == 0, f"Gamma-Poisson ubiquitous binary emitted {(tbl_gp['p_focal_gkf'] < 1e-4).sum()} focal FPs"
    assert int((tbl_gp["q_val"] < 0.05).sum()) == 0, f"Gamma-Poisson ubiquitous binary emitted {(tbl_gp['q_val'] < 0.05).sum()} q<0.05 FPs"


def test_binary_01_multisample_unmeasured_section_masked():
    """Multi-sample binary focal SVG test must mask unmeasured sections cleanly without NaN or phantom focal hits."""
    rng = np.random.default_rng(1602)
    gx, gy = np.meshgrid(np.arange(20.0), np.arange(20.0))
    c0 = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (400, 2))
    c = np.vstack([c0, c0 + np.array([200.0, 0.0])])
    sids = np.concatenate([np.zeros(400, dtype=int), np.ones(400, dtype=int)])
    dec = SpatialComplex(c, samples=sids, device="cpu", seed=0)
    Xb = (rng.poisson(0.5, (800, 30)) > 0).astype(np.float32)
    Xb[400:, 0] = 0.0
    Xb[400, 0] = 1.0
    tbl = find_svgs(dec, sp.csr_matrix(Xb)).table
    assert np.all(np.isfinite(tbl["p_val"])) and np.all(np.isfinite(tbl["q_val"]))
    assert int((tbl["q_val"] < 0.05).sum()) == 0

