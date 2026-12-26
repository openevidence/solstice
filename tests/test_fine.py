"""Thin layers, small niches and borders: found when they are there, not found when they are not, and the same again in transform()."""
import numpy as np
import pytest
import scipy.sparse as sp

from solstice.domains import DomainModel
from solstice.fine import _best_level, _next_max, depth_law, depth_scales
from solstice.geometry import SpatialComplex


def _bands(small=None, side=36, seed=0, fold=4.0, depth=lambda x, rng: rng.lognormal(0.0, 0.3, len(x)), plain_genes=0, hidden=False):
    """
    Three bands, and a small structure with raised genes of its own: ("layer", rows) or ("niche", cells). plain_genes: genes without pattern.
    hidden: the structure keeps the raised genes of the band around it.
    """
    rng = np.random.default_rng([71, seed])
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.05, (side * side, 2))
    y = np.minimum((gx.ravel() / side * 3).astype(int), 2)
    band = y.copy()
    if small is not None and small[0] == "layer":
        y[np.abs(gy.ravel() - side // 2 + 0.5) < small[1] / 2] = 3
    elif small is not None:
        centre = np.array([0.5, 0.4]) * side if hidden else rng.uniform(0.25 * side, 0.75 * side, 2)          # hidden: inside one band
        y[np.argsort(np.linalg.norm(c - centre, axis=1))[: small[1]]] = 3
    base = rng.gamma(0.7, 1.0, 120) + 0.05
    mu = np.tile(base, (4, 1))
    for k in range(4):
        mu[k, 25 * k : 25 * k + 25] *= fold
    mu = np.hstack([mu, np.tile(rng.gamma(0.7, 1.0, plain_genes) * 0.5, (4, 1))])
    mu = np.where((hidden & (y == 3))[:, None], np.maximum(mu[y], mu[band]), mu[y])
    X = rng.poisson(0.6 * mu * depth(gx.ravel() / side, rng)[:, None]).astype(np.float32)
    return sp.csr_matrix(X), c, y


def _f1(domains, inside):
    return max(2 * np.sum((domains == k) & inside) / (np.sum(domains == k) + np.sum(inside)) for k in np.unique(domains))


@pytest.mark.parametrize("small", [("layer", 2), ("niche", 20)])
@pytest.mark.parametrize("given", [True, False])
def test_structures_a_few_cells_wide_are_found_and_carried_over(small, given):
    X, c, y = _bands(small)
    dec, model = SpatialComplex(c, device="cpu", seed=0), DomainModel(seed=0)
    out = model.fit(dec, X, n_domains=4 if given else None)
    assert out.n_domains == 4 and _f1(out.domains, y == 3) > 0.95 and np.mean(model.transform(dec, X).domains == out.domains) == 1.0
    p = np.random.default_rng(1).permutation(len(c))
    again = DomainModel(seed=0).fit(SpatialComplex(c[p], device="cpu", seed=0), X[p], n_domains=4 if given else None)
    assert np.array_equal(again.domains, out.domains[p])
    alone = model.transform(None, X).domains                      # single cells, no places: the same domains by profile
    assert np.mean(alone == out.domains) > 0.95


@pytest.mark.parametrize("seed", range(3))
def test_a_niche_of_twenty_cells_is_found_in_large_tissue(seed):
    X, c, y = _bands(("niche", 20), side=90, seed=seed)
    for k in (None, 4):
        out = DomainModel(seed=0).fit(SpatialComplex(c, device="cpu", seed=0), X, n_domains=k)
        assert out.n_domains == 4 and _f1(out.domains, y == 3) > 0.9


@pytest.mark.parametrize("plain_genes", [0, 1000])
def test_a_niche_that_keeps_the_genes_of_its_band_is_found(plain_genes):
    """Nothing that tells the bands apart shows it: its own genes have to be found first, place by place."""
    X, c, y = _bands(("niche", 20), side=45, plain_genes=plain_genes, hidden=True)
    dec, model = SpatialComplex(c, device="cpu", seed=0), DomainModel(seed=0)
    out = model.fit(dec, X, n_domains=None)
    assert out.n_domains == 4 and _f1(out.domains, y == 3) > 0.9 and np.mean(model.transform(dec, X).domains == out.domains) == 1.0
    p, q = np.random.default_rng(1).permutation(len(c)), np.random.default_rng(2).permutation(X.shape[1])
    again = DomainModel(seed=0).fit(SpatialComplex(c[p], device="cpu", seed=0), X[p][:, q], n_domains=None)
    assert np.array_equal(again.domains, out.domains[p])


def test_genes_without_pattern_do_not_make_flat_tissue_look_graded():
    """The smoothest of thousands of directions looks smooth on the cells it was chosen on; the count must not see it."""
    X, c, y = _bands(("niche", 20), plain_genes=1500)
    model = DomainModel(seed=0)
    out = model.fit(SpatialComplex(c, device="cpu", seed=0), X, n_domains=None)
    assert out.n_domains == 4 and _f1(out.domains, y == 3) > 0.95
    info = model.count_info_
    assert info["exact"] and info["gains"][3] < 2 * info["floor"]


@pytest.mark.parametrize("seed", range(3))
def test_nothing_is_added_to_plain_bands_however_uneven_the_depth(seed):
    X, c, y = _bands(seed=seed, depth=lambda x, rng: 0.4 + 2.0 * x)
    model = DomainModel(seed=0)
    out = model.fit(SpatialComplex(c, device="cpu", seed=0), X, n_domains=None)
    assert out.n_domains == 3 and not any(q["used"] for q in model.fine.found) and np.mean(out.domains[y == 1] == out.domains[y == 1][0]) > 0.97


@pytest.mark.parametrize("seed", range(4))
def test_nothing_is_added_to_small_plain_tissue_with_thousands_of_genes(seed):
    """Programs chosen on the cells they are read off look like structures: whether there is one is decided on cells the programs did not see."""
    X, c, y = _bands(side=30, seed=seed, plain_genes=2900, depth=lambda x, rng: 0.4 + 1.2 * x)
    out = DomainModel(seed=0).fit(SpatialComplex(c, device="cpu", seed=0), X, n_domains=None)
    assert out.n_domains == 3


def test_depth_law_gives_every_cell_the_same_noise():
    rng = np.random.default_rng(0)
    n = 6000
    z, depth = rng.integers(0, 3, n), rng.uniform(100, 1600, n)
    m = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    Z = m[z] * (depth[:, None] / 700) ** 0.3 + rng.normal(size=(n, 2)) * (depth[:, None] / 700) ** -0.6
    b, g, ref = depth_law(Z, depth, z)
    assert abs(b + 1.2) < 0.1 and abs(g - 0.3) < 0.1
    even, s = depth_scales((b, g, ref), depth)
    r = np.abs((even[:, None] * Z)[z == 0]).mean(axis=1)
    assert abs(r[depth[z == 0] < 400].mean() / r[depth[z == 0] > 1200].mean() - 1.0) < 0.15
    assert np.all(depth_scales(None, depth)[0] == 1.0)


def test_chance_levels():
    rng = np.random.default_rng(1)
    for n in (4, 8):
        assert 0.007 < np.mean([x[n] > _next_max(list(x[:n])) for x in rng.gumbel(size=(20000, n + 1))]) < 0.013
    gain, size = np.array([50.0, 40.0, 5.0, 4.0]), np.array([10.0, 10.0, 3.0, 3.0])
    by_chance = [(np.array([6.0, 5.5, 4.5]), np.array([4.0, 4.0, 4.0]))]
    assert 6.0 < _best_level(gain, size, by_chance) < 40.0          # the two small ones are what chance gives
    assert np.isinf(_best_level(gain[2:], size[2:], by_chance))


def test_detached_shuffled_copy_stays_single_domain_in_fit_and_transform():
    """A detached cell-permuted copy must stay one domain after fine.py in both fit() and transform() (auto-K & fixed-K)."""
    import scipy.sparse as sp
    from solstice import SOLSTICE

    rng = np.random.default_rng(17)
    side = 36
    c_real = np.column_stack(np.divmod(np.arange(side * side), side)).astype(np.float64)
    n = len(c_real)
    # 4 distinct layers plus a sharp 30-cell niche so fine.py actively fires on the real piece
    y = np.minimum((c_real[:, 0] / side * 4).astype(int), 3)
    niche = (c_real[:, 0] >= 15) & (c_real[:, 0] < 20) & (c_real[:, 1] >= 15) & (c_real[:, 1] < 21)
    y[niche] = 4
    G = 80
    rates = np.full((5, G), 0.15)
    for k in range(4):
        rates[k, k * 14 : (k + 1) * 14] = 2.6
    rates[4, 56:76] = 4.5
    L = rng.lognormal(0.0, 0.25, n)
    X_real = sp.csr_matrix(rng.poisson(rates[y] * L[:, None]).astype(np.float32))

    # Detached permuted copy 3 tissue widths away (zero shared graph component)
    perm = rng.permutation(n)
    c_shuf = c_real + np.array([side * 4.0, 0.0])
    X_shuf = X_real[perm]

    for noise_first in (False, True):
        if noise_first:
            c_all = np.vstack([c_shuf, c_real])
            X_all = sp.vstack([X_shuf, X_real], format="csr")
            sl_noise = slice(0, n)
        else:
            c_all = np.vstack([c_real, c_shuf])
            X_all = sp.vstack([X_real, X_shuf], format="csr")
            sl_noise = slice(n, 2 * n)

        for k_arg in (None, 5):
            model = SOLSTICE(device="cpu", seed=0)
            res = model.fit(X_all, c_all, n_domains=k_arg)
            assert len(np.unique(res.domains[sl_noise])) == 1, (
                f"fit(n_domains={k_arg}, noise_first={noise_first}) split detached shuffled copy: "
                f"{np.unique(res.domains[sl_noise], return_counts=True)}"
            )
            tr = model.transform(X_all, c_all)
            assert len(np.unique(tr.domains[sl_noise])) == 1, (
                f"transform(n_domains={k_arg}, noise_first={noise_first}) split detached shuffled copy"
            )
            assert np.array_equal(res.domains, tr.domains), (
                f"transform != fit for n_domains={k_arg}, noise_first={noise_first}"
            )


@pytest.mark.parametrize("seed", range(3))
def test_a_mixed_domain_survives_beside_a_niche(seed):
    """Three pure domains, a fourth mixed from their three cell types, and a niche of 25 cells of a fourth type inside the first."""
    rng = np.random.default_rng([717, seed])
    side, g = 48, np.arange(48.0)
    c = np.column_stack([a.ravel() for a in np.meshgrid(g, g)]) + rng.normal(0, 0.05, (side * side, 2))
    y = np.minimum((c[:, 0].clip(0) / side * 4).astype(int), 3)
    kind = np.where(y < 3, y, rng.integers(0, 3, len(y)))
    niche = np.argsort(np.linalg.norm(c - [side * rng.uniform(0.06, 0.2), side * rng.uniform(0.2, 0.8)], axis=1))[:25]
    kind[niche], y[niche] = 3, 4
    mu = np.tile(rng.gamma(0.6, 1.0, 200) + 0.05, (4, 1))
    for k in range(4):
        mu[k, 30 * k : 30 * (k + 1)] *= 4.0
    X = rng.poisson(mu[kind] * rng.lognormal(0.0, 0.3, (len(y), 1))).astype(np.float32)
    for n_domains in (None, 5, 4):                      # with one domain too few the niche is a part of the first domain
        out = DomainModel(seed=0).fit(SpatialComplex(c, device="cpu", seed=0), X, n_domains=n_domains)
        assert out.n_domains == (n_domains or 5) and _f1(out.domains, y == 3) > 0.9 and (n_domains == 4 or _f1(out.domains, y == 4) > 0.9)


def test_mixeddom_domain_preserved_and_thin_niches_intact():
    """Mixed-cell-type domains must survive fine.py at K=4, K=5, and auto-K while 2-cell layers & 20-cell niches stay intact."""
    import scipy.sparse as sp
    from solstice import SOLSTICE

    def _best_f1(mask: np.ndarray, labels: np.ndarray) -> float:
        return float(max(
            2.0 * np.sum((labels == k) & mask) / (np.sum(labels == k) + np.sum(mask))
            for k in np.unique(labels)
        ))

    # Part A: 3 pure domains + 1 mixed-cell-type domain (made of those 3 cell types) + 25-cell niche
    rng = np.random.default_rng([717, 0])
    s = 48
    g = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(float(s)), np.arange(float(s)))]) + rng.normal(0.0, 0.05, (s * s, 2))
    y = np.minimum((g[:, 0].clip(0.0) / s * 4.0).astype(int), 3)
    n = len(g)
    kind = np.where(y < 3, y, rng.integers(0, 3, n))
    cen = np.array([s * rng.uniform(0.06, 0.2), s * rng.uniform(0.2, 0.8)])
    q_niche = np.argsort(np.linalg.norm(g - cen, axis=1))[:25]
    kind[q_niche] = 3
    G = 200
    b = rng.gamma(0.6, 1.0, G) + 0.05
    T = np.tile(b, (4, 1))
    for q in range(4):
        T[q, q * 30 : (q + 1) * 30] *= 5.0
    X = sp.csr_matrix(rng.poisson(T[kind] * rng.lognormal(0.0, 0.3, (n, 1))).astype(np.float32))
    mix_mask = y == 3
    for k_arg in (4, 5, None):
        res = SOLSTICE(device="cpu", seed=0).fit(X, g, n_domains=k_arg)
        f1_mix = _best_f1(mix_mask, res.domains)
        assert f1_mix >= 0.85, f"Mixed-cell-type domain lost at n_domains={k_arg}: F1={f1_mix:.3f}"

    # Part B: 20-cell niche & 2-cell layer still recovered with F1 >= 0.95
    rng2 = np.random.default_rng(2026)
    s2 = 45
    g2 = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(float(s2)), np.arange(float(s2)))]) + rng2.normal(0.0, 0.05, (s2 * s2, 2))
    y2 = np.minimum((g2[:, 0].clip(0.0) / s2 * 3.0).astype(int), 2)
    niche2 = np.argsort(np.linalg.norm(g2 - np.array([22.0, 22.0]), axis=1))[:20]
    y2[niche2] = 3
    rates = np.full((4, 100), 0.15)
    for k in range(4):
        rates[k, k * 20 : (k + 1) * 20] = 3.0
    X2 = sp.csr_matrix(rng2.poisson(rates[y2]).astype(np.float32))
    res2 = SOLSTICE(device="cpu", seed=0).fit(X2, g2, n_domains=4)
    niche_mask = np.zeros(len(g2), dtype=bool)
    niche_mask[niche2] = True
    assert _best_f1(niche_mask, res2.domains) >= 0.95


def test_a_given_count_is_kept_in_torn_tissue():
    """Twenty detached pieces of 49 shallow cells, every fourth of one kind only: no piece is thrown back to one domain when the count is given."""
    rng = np.random.default_rng([91, 0])
    q = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(7.0), np.arange(7.0))])
    c = np.vstack([q + [p % 5 * 19, p // 5 * 19] for p in range(20)]) + rng.normal(0, 0.05, (20 * 49, 2))
    y = np.concatenate([np.full(49, 2) if p % 4 == 3 else (q[:, 0] >= 3.5).astype(int) for p in range(20)])
    mu = np.tile(rng.gamma(0.7, 1.0, 120) + 0.05, (3, 1))
    mu *= 15.0 / mu[0].sum()
    for k in range(3):
        mu[k, 30 * k : 30 * (k + 1)] *= 4.0
    X = rng.poisson(mu[y] * rng.lognormal(0.0, 0.3, (len(y), 1))).astype(np.float32)
    for n_domains in (3, None):
        dec, model = SpatialComplex(c, device="cpu", seed=0), DomainModel(seed=0)
        out = model.fit(dec, X, n_domains=n_domains)
        assert np.array_equal(model.transform(dec, X).domains, out.domains)
        assert n_domains is None or (out.n_domains == 3 and min(_f1(out.domains, y == k) for k in range(3)) > 0.95)


@pytest.mark.parametrize("seed", [2026, 1, 2])
@pytest.mark.parametrize("fold", [8.0, 20.0])
def test_a_very_strong_niche_has_no_strangers(fold, seed):
    """Cells at the borders of other bands that the smooth cut put into the niche go home, although they are half of all its cells."""
    rng, side = np.random.default_rng(seed), 45
    c = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(float(side)), np.arange(float(side)))]) + rng.normal(0.0, 0.05, (side * side, 2))
    y = np.minimum((c[:, 0].clip(0.0) / side * 3).astype(int), 2)
    y[np.argsort(np.linalg.norm(c - 22.0, axis=1))[:20]] = 3
    rates = np.full((4, 100), 3.0 / fold)
    for k in range(4):
        rates[k, 20 * k : 20 * (k + 1)] = 3.0
    X = rng.poisson(rates[y]).astype(np.float32)
    for n_domains in (4, None):
        out = DomainModel(seed=0).fit(SpatialComplex(c, device="cpu", seed=0), X, n_domains=n_domains)
        assert out.n_domains == 4 and _f1(out.domains, y == 3) > 0.95

def test_two_sample_shuffled_copy_stays_single_domain_in_fit_and_transform():
    """Passing a real slide (with a small niche) plus its cell-permuted copy via samples=[0, 1] must keep the shuffled copy single-domain in fit() and transform()."""
    import scipy.sparse as sp
    from solstice import SOLSTICE

    rng = np.random.default_rng(709)
    side = 36
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (side * side, 2))
    n, G = len(c), 160
    y = np.minimum((c[:, 0].clip(0.0) / side * 4.0).astype(int), 3)
    # Plant a 25-cell niche inside sample 0 so fine.py triggers replacement on sample 1 (shuffled mixture)!
    niche = np.argsort(np.linalg.norm(c - np.array([6.0, 18.0]), axis=1))[:25]
    y[niche] = 4
    base = rng.gamma(0.5, 1.0, G) + 0.02
    base /= base.sum()
    P = np.tile(base, (5, 1))
    for k in range(5):
        P[k, k * 25 : (k + 1) * 25] *= 6.0
    P /= P.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(150.0), 0.35, n)
    X_real = sp.csr_matrix(rng.poisson(L[:, None] * P[y]).astype(np.float32))
    X_shuf = X_real[rng.permutation(n)]

    for noise_first in (False, True):
        c_all = np.vstack([c, c])
        X_all = sp.vstack([X_shuf, X_real], format="csr") if noise_first else sp.vstack([X_real, X_shuf], format="csr")
        samp = np.array([0] * n + [1] * n)
        sl_noise = slice(0, n) if noise_first else slice(n, 2 * n)
        for k_arg in (None, 5):
            m = SOLSTICE(device="cpu", seed=0)
            r = m.fit(X_all, c_all, n_domains=k_arg, samples=samp)
            tr = m.transform(X_all, c_all, samples_new=samp)
            cnt = np.bincount(r.domains[sl_noise])
            assert (1.0 - cnt.max() / cnt.sum()) <= 0.005, f"Shuffled second sample split (k={k_arg}, nf={noise_first}): {cnt}"
            assert np.array_equal(r.domains, tr.domains)

def test_fixed_k_torn_tissue_not_collapsed():
    """Explicit fixed n_domains=2 on 20x49 low-UMI torn fragments must recover layers (ARI >= 0.85, exact K=2) in fit() and transform()."""
    import scipy.sparse as sp
    from sklearn.metrics import adjusted_rand_score as ARI
    from solstice import SOLSTICE

    rng = np.random.default_rng([3, 0])
    nf, m, fold, G, umi, side = 20, 49, 3.0, 120, 60.0, 7
    cs, ys = [], []
    for f in range(nf):
        gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
        c = np.column_stack([gx.ravel(), gy.ravel()])[:m]
        th = rng.uniform(0.0, 2.0 * np.pi)
        ys.append(((c - c.mean(0)) @ np.array([np.cos(th), np.sin(th)]) > 0).astype(int))
        cs.append(c + rng.normal(0.0, 0.05, c.shape) + np.array([(f % 10) * (side + 30.0), (f // 10) * (side + 30.0)]))
    c_torn = np.vstack(cs)
    y_torn = np.concatenate(ys)
    base = rng.gamma(0.5, 1.0, G)
    base /= base.sum()
    r2 = base.copy()
    g_idx = rng.permutation(G)[: G // 5]
    r2[g_idx[::2]] *= fold
    r2[g_idx[1::2]] /= fold
    P = np.stack([base, r2 / r2.sum()])
    X_torn = sp.csr_matrix(rng.poisson(umi * rng.lognormal(0.0, 0.3, (len(c_torn), 1)) * P[y_torn]).astype(np.float32))
    X_torn = X_torn[:, np.asarray(X_torn.sum(0)).ravel() > 0]

    mod = SOLSTICE(device="cpu", seed=0)
    res = mod.fit(X_torn, c_torn, n_domains=2)
    assert res.n_domains == 2 and len(np.unique(res.domains)) == 2
    assert float(ARI(y_torn, res.domains)) >= 0.85, f"Fixed-K torn tissue collapsed: ARI={ARI(y_torn, res.domains):.3f}"
    tr = mod.transform(X_torn, c_torn)
    assert tr.n_domains == 2 and np.array_equal(res.domains, tr.domains)


def test_many_small_pieces_transform_parity_and_single_cell_bounds():
    """On tissues of many small pieces, transform()==fit() must be exact and single-cell N=1 transform() must stay in 0..n_domains-1."""
    import scipy.sparse as sp
    from solstice import SOLSTICE

    for idx in range(6):
        rng = np.random.default_rng(2100 + idx)
        nf, m_c, side, G = 30, 36, 6, 100
        cs, ys = [], []
        for f in range(nf):
            gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
            c = np.column_stack([gx.ravel(), gy.ravel()])[:m_c]
            th = rng.uniform(0.0, 2.0 * np.pi)
            ys.append(((c - c.mean(0)) @ np.array([np.cos(th), np.sin(th)]) > 0).astype(int) if f < 15 else rng.integers(0, 2, m_c))
            cs.append(c + rng.normal(0.0, 0.05, c.shape) + np.array([(f % 10) * (side + 25.0), (f // 10) * (side + 25.0)]))
        c_all = np.vstack(cs)
        y_all = np.concatenate(ys)
        base = rng.gamma(0.5, 1.0, G)
        base /= base.sum()
        P = np.tile(base, (4, 1))
        for k in range(4):
            P[k, k * 20 : (k + 1) * 20] *= 3.0
        P /= P.sum(axis=1, keepdims=True)
        # 2-domain tissue evaluated at auto-K and fixed K=2, 4
        X_all = sp.csr_matrix(rng.poisson(75.0 * rng.lognormal(0.0, 0.25, (len(c_all), 1)) * P[y_all]).astype(np.float32))
        X_all = X_all[:, np.asarray(X_all.sum(0)).ravel() > 0]
        for k_arg in (None, 2, 4):
            mod = SOLSTICE(device="cpu", seed=0)
            res = mod.fit(X_all, c_all, n_domains=k_arg)
            tr = mod.transform(X_all, c_all)
            assert np.array_equal(res.domains, tr.domains), f"transform!=fit on small-pieces idx={idx} k={k_arg}"
            if k_arg is not None:
                assert res.n_domains == k_arg and tr.n_domains == k_arg
            for j in range(0, len(c_all), 60):
                t1 = mod.transform(X_all[j : j + 1], c_all[j : j + 1])
                assert 0 <= int(t1.domains[0]) < res.n_domains, f"N=1 label {t1.domains[0]} >= n_domains {res.n_domains}"


def test_repeated_coords_equal_total_row_shuffle_invariant():
    """Repeated coordinates with identical row totals must keep row-order-invariant domains on both counts and binary 0/1 data."""
    import scipy.sparse as sp
    from solstice import SOLSTICE

    rng = np.random.default_rng(1304)
    side = 24
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c_raw = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.35, (side * side, 2))
    c = np.round(c_raw / 2.0) * 2.0
    N, G = len(c), 48
    y = np.minimum((np.clip(c_raw[:, 0], 0.0, None) / side * 4.0).astype(int), 3)

    b = rng.gamma(0.7, 1.0, G) + 0.05
    mu = np.tile(b, (4, 1))
    for q in range(4):
        mu[q, q * 10 : (q + 1) * 10] *= 3.0
    mu *= 18.0 / mu.sum(axis=1).mean()
    X_cnt = rng.poisson(mu[y]).astype(np.float32)

    X_bin = np.zeros((N, G), dtype=np.float32)
    X_eq_cnt = np.zeros((N, G), dtype=np.float32)
    for i in range(N):
        base_g = y[i] * 10
        chosen = base_g + rng.choice(10, size=4, replace=False)
        bg = 40 + rng.choice(8, size=2, replace=False)
        cols = np.concatenate([chosen, bg])
        X_bin[i, cols] = 1.0
        # All rows sum to exactly 12 with distinct per-gene count profiles
        X_eq_cnt[i, cols] = [4.0, 3.0, 2.0, 1.0, 1.0, 1.0]

    for X_mat in (sp.csr_matrix(X_cnt), sp.csr_matrix(X_eq_cnt), sp.csr_matrix(X_bin)):
        for k_arg in (4, None):
            m0 = SOLSTICE(device="cpu", seed=0)
            r0 = m0.fit(X_mat, c, n_domains=k_arg)
            assert np.array_equal(r0.domains, m0.transform(X_mat, c).domains)
            for sd in range(4):
                rp = np.random.default_rng(400 + sd).permutation(N)
                inv = np.empty(N, dtype=np.int64)
                inv[rp] = np.arange(N)
                ms = SOLSTICE(device="cpu", seed=0)
                rs = ms.fit(X_mat[rp], c[rp], n_domains=k_arg)
                assert np.array_equal(rs.domains[inv], r0.domains)
                assert np.array_equal(ms.transform(X_mat[rp], c[rp]).domains[inv], r0.domains)


def test_active_tie_half_length_crossfit_null_10k():
    """Auto-K cross-fit null gate at N > 10,000 and G > 2,000 must slice _active_tie to training fold length."""
    import scipy.sparse as sp
    from solstice import SOLSTICE

    rng = np.random.default_rng(101)
    gx, gy = np.meshgrid(np.arange(102.0), np.arange(100.0))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (10200, 2))
    X = sp.random(10200, 2100, density=0.004, format="csr", random_state=101, data_rvs=lambda s: rng.integers(1, 5, size=s).astype(np.float32))
    rows_e = np.arange(2100) % 10200
    X = (
        X
        + sp.csr_matrix((np.ones(2100, dtype=np.float32), (rows_e, np.arange(2100))), shape=(10200, 2100))
        + sp.csr_matrix((np.ones(2100, dtype=np.float32), ((rows_e + 1) % 10200, np.arange(2100))), shape=(10200, 2100))
    ).tocsr()
    res = SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=None)
    assert res.n_domains == 1


def test_contrasts_canonical_order_above_witnesses():
    """Passing cell_order into contrasts() keeps domain contrast directions invariant to row shuffles above WITNESSES=5000."""
    from solstice.fine import contrasts

    rng = np.random.default_rng(303)
    N = 12000
    c = rng.uniform(0.0, 100.0, (N, 2))
    Z = rng.normal(0.0, 1.0, (N, 6))
    z = (c[:, 0] >= 50.0).astype(np.int64)
    Z[z == 0, 0] += 2.0
    Z[z == 1, 1] += 2.0
    s = np.ones(N)
    o0 = np.lexsort((c[:, 1], c[:, 0]))
    u0 = contrasts(Z[o0], s[o0], z[o0])
    p = rng.permutation(N)
    cp, Zp, sp_, zp = c[p], Z[p], s[p], z[p]
    op = np.lexsort((cp[:, 1], cp[:, 0]))
    up = contrasts(Zp[op], sp_[op], zp[op])
    assert float(np.max(np.abs(np.abs(u0) - np.abs(up)))) < 1e-12


def test_taken_in_canonical_csr_and_transform_tie_restore():
    """taken_in() produces bit-identical CSR K/G0 across row shuffles, and transform() restores _active_tie."""
    import scipy.sparse as sp
    from solstice import SOLSTICE, SpatialComplex
    from solstice.canonical import canonical_cell_order

    rng = np.random.default_rng(404)
    side = 16
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.round((np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.25, (side * side, 2))) / 2.0) * 2.0
    y = (c[:, 0] >= side / 2.0).astype(int)
    X = sp.csr_matrix(rng.poisson(np.where(y[:, None] == 0, 0.5, 3.0), (len(c), 24)).astype(np.float32))
    p = rng.permutation(len(c))

    dec0 = SpatialComplex(c, device="cpu", seed=0)
    decp = SpatialComplex(c[p], device="cpu", seed=0)
    k0 = DomainModel._content_tie_key(X, np.asarray(X.sum(1)).ravel())
    kp = DomainModel._content_tie_key(X[p], np.asarray(X[p].sum(1)).ravel())
    o0 = canonical_cell_order(c, dec0.sample_codes, tie_key=k0)
    op = canonical_cell_order(c[p], decp.sample_codes, tie_key=kp)
    t0, tp = dec0.taken_in(o0), decp.taken_in(op)
    assert np.array_equal(t0.K.indptr, tp.K.indptr)
    assert np.array_equal(t0.K.indices, tp.K.indices)
    assert np.array_equal(t0.K.data, tp.K.data)
    assert np.array_equal(t0.G0.indptr, tp.G0.indptr)
    assert np.array_equal(t0.G0.indices, tp.G0.indices)
    assert np.array_equal(t0.G0.data, tp.G0.data)

    m = SOLSTICE(device="cpu", seed=0)
    m.fit(X, c, n_domains=2)
    tie_before = m.domain_model_._active_tie.copy()
    m.transform(X[:20], c[:20])
    assert np.array_equal(m.domain_model_._active_tie, tie_before)


def test_pieces_worth_least_cost_bound():
    """_pieces_worth caps gain by least_cost so a pocket matching another existing domain is not scored as needing a new profile."""
    from solstice.fine import _Cells, _Contacts, _pieces_worth

    side = 20
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.column_stack([gx.ravel(), gy.ravel()])
    N = len(c)
    dec = SpatialComplex(c, device="cpu", seed=0)
    # Two domains: left (0) mean [0, 0], right (1) mean [6, 0]; plant a 25-cell pocket inside domain 0 whose expression matches domain 1!
    z = (gx.ravel() >= side / 2.0).astype(np.int64)
    rng = np.random.default_rng(701)
    Z = rng.normal(0.0, 0.3, (N, 2))
    Z[z == 1, 0] += 6.0
    pocket = np.flatnonzero((gx.ravel() >= 2) & (gx.ravel() <= 6) & (gy.ravel() >= 7) & (gy.ravel() <= 11))
    Z[pocket, 0] += 6.0
    t = _Contacts(dec.G0.tocsr())
    cells = _Cells(Z, np.ones(N), z, 2, t)
    cost_new = cells.cost_apart(pocket)
    _, gain = _pieces_worth(cells, t, pocket, cost_new)
    # Without least_cost bound, gain vs z==0 would be > +300; with least_cost bound, pocket already matches domain 1 so gain is tiny/non-positive!
    assert float(gain.max()) < 50.0


def test_hot_places_mapped_back_on_duplicate_coords():
    """When duplicate coordinates trigger canonicalization, hot_['places'] must index the caller's original row order."""
    import scipy.sparse as sp
    from solstice import SOLSTICE

    rng = np.random.default_rng(702)
    side = 32
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.04, (side * side, 2))
    # Force a duplicate coordinate pair so canonicalization runs
    c[1] = c[0]
    N, G = len(c), 120
    y = (gx.ravel() >= side / 2.0).astype(int)
    X = rng.poisson(np.where(y[:, None] == 0, 1.5, 1.5), (N, G)).astype(np.float32)
    X[y == 0, :20] = rng.poisson(4.0, (int((y == 0).sum()), 20))
    X[y == 1, 20:40] = rng.poisson(4.0, (int((y == 1).sum()), 20))
    niche = np.argsort(np.linalg.norm(c - [8.0, 16.0], axis=1))[:20]
    X[np.ix_(niche, np.arange(60, 85))] = rng.poisson(9.0, (20, 25))
    # Permute rows so caller order != canonical order
    p = rng.permutation(N)
    inv = np.empty(N, dtype=np.int64)
    inv[p] = np.arange(N)
    m = SOLSTICE(device="cpu", seed=0)
    m.fit(sp.csr_matrix(X[p]), c[p], n_domains=None)
    places = m.domain_model_.hot_.get("places", []) if getattr(m.domain_model_, "hot_", None) else []
    assert len(places) > 0
    # Every reported place in caller indices must land inside the permuted niche!
    niche_in_caller = set(inv[niche].tolist())
    assert set(places) <= niche_in_caller, f"Unmapped hot_ places: {places} vs niche {sorted(niche_in_caller)[:5]}"


def test_fine_small_niche_apart_loop_blocks_detached_pocket():
    """_dissolve(..., small=k) must prevent cells of a dissolved domain from jumping into a disconnected small structure."""
    from solstice.fine import _Cells, _Contacts, _dissolve

    side = 24
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.column_stack([gx.ravel(), gy.ravel()])
    N = len(c)
    dec = SpatialComplex(c, device="cpu", seed=0)
    rng = np.random.default_rng(703)
    Z = rng.normal(0.0, 0.25, (N, 2))
    # Domain 0 = background [0, 0], domain 1 = detached pocket [5, 0] (to dissolve), domain 2 = small niche [5, 0] far away
    pocket_dissolve = np.flatnonzero((gx.ravel() >= 14) & (gx.ravel() <= 17) & (gy.ravel() >= 10) & (gy.ravel() <= 13))
    pocket_small = np.flatnonzero((gx.ravel() >= 3) & (gx.ravel() <= 6) & (gy.ravel() >= 10) & (gy.ravel() <= 13))
    Z[pocket_dissolve, 0] += 5.0
    Z[pocket_small, 0] += 5.0
    z = np.zeros(N, dtype=np.int64)
    z[pocket_dissolve] = 1
    z[pocket_small] = 2
    t = _Contacts(dec.G0.tocsr())
    cells = _Cells(Z, np.ones(N), z, 3, t)
    _, z2 = _dissolve(cells, t, k=1, small=2)
    # Detached dissolved pocket must fall back to background 0, NOT jump across space to disconnected small niche 2!
    assert int((z2[pocket_small] == 2).sum()) == len(pocket_small)
    assert int((z2[pocket_dissolve] == 2).sum()) == 0


def test_along_structures_dimension_ratio_scaling_2d_and_3d():
    """Per-node symmetric conductance normalization scales by d/(d-1) (2.0 in 2D, 1.5 in 3D) and is scale-invariant."""
    from solstice.domains import DomainModel

    rng = np.random.default_rng(705)
    dm = DomainModel(seed=0)

    # 2D check: 1e-3 coordinate scale invariance + d/(d-1) = 2.0 scaling
    gx, gy = np.meshgrid(np.arange(16.0), np.arange(16.0))
    c2 = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (256, 2))
    dec2 = SpatialComplex(c2, device="cpu", seed=0)
    u2 = np.column_stack([(c2[:, 0] >= 8.0).astype(float), np.sin(c2[:, 1] / 3.0)])
    w2 = dm._along_structures(dec2, u2, dec2.h0, np.arange(256))
    dec2s = SpatialComplex(c2 * 1e-3, device="cpu", seed=0)
    w2s = dm._along_structures(dec2s, u2, dec2s.h0, np.arange(256))
    assert np.allclose(w2 / np.maximum(dec2.star1, 1e-12), w2s / np.maximum(dec2s.star1, 1e-12), rtol=1e-6, atol=1e-6)
    ratio2 = float(np.sum(w2)) / float(np.sum(dec2.star1))
    assert 1.8 < ratio2 < 2.2, f"Unexpected 2D dimension-ratio conductance ratio: {ratio2}"

    # 3D check: 1e-3 coordinate scale invariance + d/(d-1) = 1.5 scaling
    g3x, g3y, g3z = np.meshgrid(np.arange(6.0), np.arange(6.0), np.arange(6.0))
    c3 = np.column_stack([g3x.ravel(), g3y.ravel(), g3z.ravel()]) + rng.normal(0.0, 0.05, (216, 3))
    dec3 = SpatialComplex(c3, device="cpu", seed=0)
    u3 = np.column_stack([(c3[:, 0] >= 3.0).astype(float), np.sin(c3[:, 1] / 2.0)])
    w3 = dm._along_structures(dec3, u3, dec3.h0, np.arange(216))
    dec3s = SpatialComplex(c3 * 1e-3, device="cpu", seed=0)
    w3s = dm._along_structures(dec3s, u3, dec3s.h0, np.arange(216))
    assert np.allclose(w3 / np.maximum(dec3.star1, 1e-12), w3s / np.maximum(dec3s.star1, 1e-12), rtol=1e-6, atol=1e-6)
    ratio3 = float(np.sum(w3)) / float(np.sum(dec3.star1))
    assert 1.35 < ratio3 < 1.65, f"Unexpected 3D dimension-ratio conductance ratio: {ratio3}"


def test_null_centered_log1p_uses_csr_row_stream_above_5k():
    """Above N=5,000, _compute_spatial_gene_weights must use the CSR row-streaming path (0 dense_col_chunk calls) and match S_csc to 1e-12."""
    from solstice.domains import DomainModel, _NullCenteredLog1pMatrix

    rng = np.random.default_rng(711)
    gx, gy = np.meshgrid(np.arange(72.0), np.arange(73.0))
    N, G = 5200, 40
    c = np.column_stack([gx.ravel()[:N], gy.ravel()[:N]]) + rng.normal(0.0, 0.05, (N, 2))
    dec = SpatialComplex(c, device="cpu", seed=0)
    mu_mat = np.full((N, G), 1.5)
    mu_mat[c[:, 0] >= 36.0, :10] = 4.0
    X_raw = sp.csr_matrix(rng.poisson(mu_mat).astype(np.float32))

    mat_stream = _NullCenteredLog1pMatrix(X_raw, dec.sample_indices)
    assert mat_stream.S_csc is None
    called = [0]

    def _forbid_dcc(*args, **kwargs):
        called[0] += 1
        raise AssertionError("dense_col_chunk should not be called for _NullCenteredLog1pMatrix at N > 5,000")

    mat_stream.dense_col_chunk = _forbid_dcc
    dm = DomainModel(seed=0)
    mu_s, keep_s, w_s = dm._compute_spatial_gene_weights(dec, mat_stream)
    assert called[0] == 0

    mat_ref = _NullCenteredLog1pMatrix(X_raw, dec.sample_indices)
    mat_ref.S_csc = mat_ref.X_csc = mat_ref.S_csr.tocsc()
    mu_r, keep_r, w_r = dm._compute_spatial_gene_weights(dec, mat_ref)
    assert np.array_equal(keep_s, keep_r)
    assert np.allclose(mu_s, mu_r, rtol=1e-12, atol=1e-12)
    assert np.allclose(w_s, w_r, rtol=1e-12, atol=1e-12)


def test_post_refine_component_gate_sets_gmm_before_from_component():
    """Fixed-K fit() must set self.gmm before _apply_post_refine_component_gate invokes _from_component() on a multi-label null component."""
    from solstice.domains import DomainModel

    rng = np.random.default_rng(715)
    gx, gy = np.meshgrid(np.arange(16.0), np.arange(16.0))
    c0 = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (256, 2))
    c = np.vstack([c0, c0 + np.array([200.0, 0.0])])
    dec = SpatialComplex(c, device="cpu", seed=0)
    # Component 0: 3 strong bands; Component 1: pure i.i.d. Poisson noise (null)
    mu_mat = np.full((512, 60), 1.5)
    mu_mat[:256][c0[:, 0] < 5.0, :15] = 6.0
    mu_mat[:256][(c0[:, 0] >= 5.0) & (c0[:, 0] < 11.0), 15:30] = 6.0
    mu_mat[:256][c0[:, 0] >= 11.0, 30:45] = 6.0
    X = sp.csr_matrix(rng.poisson(mu_mat).astype(np.float32))

    # Force the exact fixed-K trigger: pre_dom has 2 labels on null component 1, post_dom has 3 labels on component 1
    dm = DomainModel(seed=0)
    orig_gate = dm._apply_post_refine_component_gate

    def _force_multi_label_null_gate(dec_g, X_g, pre_dom, post_dom, **kw):
        pre2 = pre_dom.copy()
        post2 = post_dom.copy()
        pre2[256:384], pre2[384:] = 0, 1
        post2[256:340], post2[340:420], post2[420:] = 0, 1, 2
        return orig_gate(dec_g, X_g, pre2, post2, **kw)

    dm._apply_post_refine_component_gate = _force_multi_label_null_gate
    res = dm.fit(dec, X, n_domains=3)
    assert hasattr(dm, "gmm") and res.domains.shape == (512,)


def test_uncoalesced_raw_sparse_csr_above_5k_parity():
    """Uncoalesced duplicate-entry raw sparse CSR at N > 5,000 must match coalesced CSR to <=1e-12 and 0 label diffs."""
    from solstice.domains import DomainModel

    rng = np.random.default_rng(1601)
    gx, gy = np.meshgrid(np.arange(75.0), np.arange(74.0))
    N, G = 5_500, 80
    c = np.column_stack([gx.ravel()[:N], gy.ravel()[:N]]) + rng.normal(0.0, 0.05, (N, 2))
    dec = SpatialComplex(c, device="cpu", seed=0)
    dom_true = (c[:, 0] >= 37.5).astype(int)
    rows, cols, vals = [], [], []
    for i in range(N):
        j_pick = rng.choice(G, size=12, replace=False)
        v = rng.uniform(0.5, 2.5, size=12)
        if dom_true[i] == 1:
            v[j_pick < 20] += 1.5
        rows.append(np.full(12, i, dtype=np.int32))
        cols.append(j_pick.astype(np.int32))
        vals.append(v.astype(np.float64))
    rr, cc, vv = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    X_coal = sp.csr_matrix((vv, (rr, cc)), shape=(N, G))
    X_coal.sum_duplicates()

    # Construct genuinely uncoalesced split (a/2, a/2) and opposite-sign (1.5*a, -0.5*a) CSR matrices via (data, indices, indptr)
    def _uncoalesce(M, a, b):
        d_new = np.empty(2 * M.nnz, dtype=np.float64)
        i_new = np.empty(2 * M.nnz, dtype=np.int32)
        p_new = (2 * M.indptr).astype(np.int32)
        for r in range(M.shape[0]):
            s0, s1 = M.indptr[r], M.indptr[r + 1]
            t0, k = 2 * s0, s1 - s0
            d_new[t0 : t0 + k] = a * M.data[s0:s1]
            d_new[t0 + k : t0 + 2 * k] = b * M.data[s0:s1]
            i_new[t0 : t0 + k] = M.indices[s0:s1]
            i_new[t0 + k : t0 + 2 * k] = M.indices[s0:s1]
        U = sp.csr_matrix((d_new, i_new, p_new), shape=M.shape, copy=False)
        U.has_canonical_format = False
        return U

    X_split = _uncoalesce(X_coal, 0.5, 0.5)
    X_opp = _uncoalesce(X_coal, 1.5, -0.5)
    assert not X_split.has_canonical_format and not X_opp.has_canonical_format

    dm = DomainModel(seed=0)
    mu0, keep0, w0 = dm._compute_spatial_gene_weights(dec, X_coal, X_csc=None)
    for Xu in (X_split, X_opp):
        mu1, keep1, w1 = dm._compute_spatial_gene_weights(dec, Xu, X_csc=None)
        assert np.array_equal(keep0, keep1)
        assert float(np.max(np.abs(mu0 - mu1))) <= 1e-12
        assert float(np.max(np.abs(w0 - w1))) <= 1e-12
    r0 = DomainModel(seed=0).fit(dec, X_coal, n_domains=2)
    r1 = DomainModel(seed=0).fit(dec, X_split, n_domains=2)
    assert int((r0.domains != r1.domains).sum()) == 0 
