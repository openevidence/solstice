"""Thin layers, small niches and borders: found when they are there, not found when they are not, and the same again in transform()."""
import numpy as np
import pytest
import scipy.sparse as sp

from solstice.domains import DomainModel
from solstice.fine import _best_level, _next_max, depth_law, depth_scales
from solstice.geometry import SpatialComplex


def _bands(small=None, side=36, seed=0, fold=4.0, depth=lambda x, rng: rng.lognormal(0.0, 0.3, len(x)), plain_genes=0):
    """Three bands, and a small structure with raised genes of its own: ("layer", rows) or ("niche", cells). plain_genes: genes without pattern."""
    rng = np.random.default_rng([71, seed])
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.05, (side * side, 2))
    y = np.minimum((gx.ravel() / side * 3).astype(int), 2)
    if small is not None and small[0] == "layer":
        y[np.abs(gy.ravel() - side // 2 + 0.5) < small[1] / 2] = 3
    elif small is not None:
        centre = rng.uniform(0.25 * side, 0.75 * side, 2)
        y[np.argsort(np.linalg.norm(c - centre, axis=1))[: small[1]]] = 3
    base = rng.gamma(0.7, 1.0, 120) + 0.05
    mu = np.tile(base, (4, 1))
    for k in range(4):
        mu[k, 25 * k : 25 * k + 25] *= fold
    mu = np.hstack([mu, np.tile(rng.gamma(0.7, 1.0, plain_genes) * 0.5, (4, 1))])
    X = rng.poisson(0.6 * mu[y] * depth(gx.ravel() / side, rng)[:, None]).astype(np.float32)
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


def test_genes_without_pattern_do_not_make_flat_tissue_look_graded():
    """The smoothest of thousands of directions looks smooth on the cells it was chosen on; the count must not see it."""
    X, c, y = _bands(("niche", 20), plain_genes=1500)
    model = DomainModel(seed=0)
    out = model.fit(SpatialComplex(c, device="cpu", seed=0), X, n_domains=None)
    assert out.n_domains == 4 and _f1(out.domains, y == 3) > 0.95
    info = model.count_info_
    assert info["flat"] and info["gains"][3] < 2 * info["floor"]


@pytest.mark.parametrize("seed", range(3))
def test_nothing_is_added_to_plain_bands_however_uneven_the_depth(seed):
    X, c, y = _bands(seed=seed, depth=lambda x, rng: 0.4 + 2.0 * x)
    model = DomainModel(seed=0)
    out = model.fit(SpatialComplex(c, device="cpu", seed=0), X, n_domains=None)
    assert out.n_domains == 3 and not any(q["used"] for q in model.fine.found) and np.mean(out.domains[y == 1] == out.domains[y == 1][0]) > 0.97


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
    c_raw = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (side * side, 2))
    # Round coordinates to 2-spacing grid so multiple distinct cells share exact (x, y)!
    c = np.round(c_raw / 2.0) * 2.0
    N, G = len(c), 48
    y = (c_raw[:, 0] >= side / 2.0).astype(int) + 2 * (c_raw[:, 1] >= side / 2.0).astype(int)

    # Build BOTH integer counts AND binary 0/1 matrices with IDENTICAL row totals across every cell!
    # Every cell gets exactly 6 active genes (total = 6 for binary, total = 12 for counts) with domain-specific genes.
    X_bin = np.zeros((N, G), dtype=np.float32)
    X_cnt = np.zeros((N, G), dtype=np.float32)
    for i in range(N):
        base_g = y[i] * 10
        chosen = base_g + rng.choice(10, size=4, replace=False)
        bg = 40 + rng.choice(8, size=2, replace=False)
        cols = np.concatenate([chosen, bg])
        X_bin[i, cols] = 1.0
        # All rows sum to exactly 12 with distinct per-gene count profiles
        X_cnt[i, cols] = [4.0, 3.0, 2.0, 1.0, 1.0, 1.0]
    for X_mat in (sp.csr_matrix(X_cnt), sp.csr_matrix(X_bin)):
        m0 = SOLSTICE(device="cpu", seed=0)
        r0 = m0.fit(X_mat, c, n_domains=4)
        assert np.array_equal(r0.domains, m0.transform(X_mat, c).domains)
        for sd in range(4):
            rp = np.random.default_rng(400 + sd).permutation(N)
            inv = np.empty(N, dtype=np.int64)
            inv[rp] = np.arange(N)
            ms = SOLSTICE(device="cpu", seed=0)
            rs = ms.fit(X_mat[rp], c[rp], n_domains=4)
            assert np.array_equal(rs.domains[inv], r0.domains)
            assert np.array_equal(ms.transform(X_mat[rp], c[rp]).domains[inv], r0.domains)
