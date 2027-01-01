"""Domains as what many maps of the tissue agree on: what the engine promises, checked from outside."""
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from solstice import SOLSTICE
from solstice.consensus import Consensus, Neighbourhood, direction_weights
from solstice.domains import DomainModel
from solstice.fine import agreement
from solstice.geometry import SpatialComplex


def _grid(side, rng, jitter=0.05):
    return np.column_stack(np.divmod(np.arange(side * side), side)).astype(float) + rng.normal(0.0, jitter, (side * side, 2))


def _layers(side, k, rng, umi=60.0, fold=4.0, genes=120):
    """k layers, each with its own raised genes."""
    c = _grid(side, rng)
    y = np.minimum((c[:, 0].clip(0) / side * k).astype(int), k - 1)
    P = np.tile(rng.gamma(0.7, 1.0, genes) + 0.05, (k, 1))
    for q in range(k):
        P[q, q * genes // k : (q + 1) * genes // k] *= fold
    P /= P.sum(axis=1, keepdims=True)
    return sp.csr_matrix(rng.poisson(umi * rng.lognormal(0.0, 0.3, (len(c), 1)) * P[y]).astype(np.float32)), c, y


def _torn(rng, pieces=20, cells=49, umi=60.0):
    """Many small pieces of two layers each, cut at different angles."""
    side = int(np.ceil(np.sqrt(cells)))
    q = np.column_stack(np.divmod(np.arange(side * side), side))[:cells].astype(float)
    base = rng.gamma(0.5, 1.0, 120)
    base /= base.sum()
    other, g = base.copy(), rng.permutation(120)[:24]
    other[g[::2]] *= 3.0
    other[g[1::2]] /= 3.0
    C, y = [], []
    for f in range(pieces):
        a = rng.uniform(0.0, 2.0 * np.pi)
        y.append(((q - q.mean(0)) @ [np.cos(a), np.sin(a)] > 0).astype(int))
        C.append(q + rng.normal(0.0, 0.05, q.shape) + [(f % 10) * (side + 30.0), (f // 10) * (side + 30.0)])
    y = np.concatenate(y)
    X = sp.csr_matrix(rng.poisson(umi * rng.lognormal(0.0, 0.3, (len(y), 1)) * np.stack([base, other / other.sum()])[y]).astype(np.float32))
    return X[:, np.asarray(X.sum(0)).ravel() > 0], np.vstack(C), y


def test_cells_that_have_nothing_in_common_agree_by_chance():
    """The test of a detached piece: exact for independent cells of any noise, blind to level and depth, and sharp for real structure."""
    rng = np.random.default_rng(5)
    c = np.vstack([_grid(12, rng) + [40.0 * p, 0.0] for p in range(200)])
    piece, s = np.repeat(np.arange(200), 144), rng.lognormal(0.0, 0.5, len(c))
    contacts = Neighbourhood(SpatialComplex(c, device="cpu", seed=0).G0, c).contacts
    noise = rng.standard_t(3, (len(c), 3)) * rng.lognormal(0.0, 0.5, (len(c), 1)) + rng.normal(0.0, 3.0, (200, 3))[piece] + s[:, None] * rng.normal(0.0, 2.0, (200, 3))[piece]
    both, var = agreement(noise, s, contacts, piece, 200)
    z = both / np.sqrt(var)
    assert abs(z.mean()) < 0.25 and 0.8 < z.std() < 1.2 and np.mean(z > 2.33) < 0.04
    layers = noise + 1.5 * np.sign(c[:, [1]] - 5.5)
    both, var = agreement(layers, s, contacts, piece, 200)
    assert np.mean(both / np.sqrt(var) > 2.33) > 0.95


@pytest.mark.parametrize("kind", ["normal", "heavy", "depth", "zero_one"])
def test_structureless_tissue_is_called_structured_at_the_level_that_is_promised(kind):
    """40 tissues without structure at a level of 1%: at most two calls."""
    calls = 0
    for seed in range(40):
        rng = np.random.default_rng([17, seed])
        c = _grid(20, rng)
        if kind == "normal":
            X = rng.normal(size=(400, 60))
        elif kind == "heavy":
            X = rng.standard_t(2, size=(400, 60))
        else:
            X = rng.poisson((20.0 * (1.0 + 9.0 * c[:, [0]].clip(0) / 20.0)) * rng.dirichlet(np.full(60, 0.4))).astype(np.float32)
            X = sp.csr_matrix((X > 0).astype(np.float32) if kind == "zero_one" else X)
        calls += DomainModel(seed=0).fit(SpatialComplex(c, device="cpu", seed=0), X).n_domains > 1
    assert calls <= 2


@pytest.mark.parametrize("n_domains", [6, 9, 12, None])
def test_a_shuffled_piece_beside_layers_stays_whole(n_domains):
    """Six layers beside the same cells in random places: the piece without structure is one domain, also if more domains are asked for than there are."""
    rng = np.random.default_rng([88, 0])
    X, c, y = _layers(30, 6, rng, umi=150.0)
    X2, c2 = sp.vstack([X, X[rng.permutation(len(c))]], format="csr"), np.vstack([c, c + [120.0, 0.0]])
    m = SOLSTICE(device="cpu", seed=0)
    r = m.fit(X2, c2, n_domains=n_domains)
    assert len(np.unique(r.domains[len(c) :])) == 1
    assert adjusted_rand_score(y, r.domains[: len(c)]) > (0.9 if n_domains is None else 0.6)      # the mixed piece is a seventh kind of tissue
    assert np.array_equal(m.transform(X2, c2).domains, r.domains)


def test_small_pieces_are_judged_by_what_the_whole_tissue_taught():
    """No piece of 49 cells at 60 UMI can prove its two layers alone; twenty together leave no doubt."""
    X, c, y = _torn(np.random.default_rng([3, 0]))
    m = SOLSTICE(device="cpu", seed=0)
    r = m.fit(X, c)
    assert r.n_domains == 2 and adjusted_rand_score(y, r.domains) > 0.85
    assert np.array_equal(m.transform(X, c).domains, r.domains)


@pytest.mark.parametrize("kind", ["counts", "values", "zero_one", "sections", "same_places", "three_dimensions"])
def test_every_number_is_the_same_to_the_last_bit_for_shuffled_cells_and_genes(kind):
    """Not only the domains: a sum that differs in its last bit is a tie that is broken differently in the next tissue."""
    rng = np.random.default_rng(9)
    X, c, y = _layers(24, 3, rng)
    samples = None
    if kind == "values":
        X = np.log1p(X.toarray()) + rng.normal(0.0, 0.1, X.shape)
    elif kind == "zero_one":
        X = sp.csr_matrix((X.toarray() > 0).astype(np.float32))
    elif kind == "sections":
        samples = np.array(["a", "b"])[np.arange(len(c)) % 2]
    elif kind == "same_places":
        c[:100] = c[100:200]
    elif kind == "three_dimensions":
        c = np.column_stack([c, rng.integers(0, 3, len(c)).astype(float)])
    a = SOLSTICE(device="cpu", seed=0).fit(X, c, samples=samples)
    p, g = rng.permutation(len(c)), rng.permutation(X.shape[1])
    m = SOLSTICE(device="cpu", seed=1)
    b = m.fit(X[p][:, g], c[p], samples=None if samples is None else samples[p])
    again = m.transform(X[p][:, g], c[p], samples_new=None if samples is None else samples[p])
    for name in ("domains", "embedding_h1", "embedding_bv", "niche_score", "confidence"):
        assert np.array_equal(getattr(a, name)[p], getattr(b, name)), name
    assert np.array_equal(b.domains, again.domains)


def test_the_answer_does_not_depend_on_scale_or_direction():
    rng = np.random.default_rng(9)
    X, c, y = _layers(24, 3, rng)
    r = SOLSTICE(device="cpu", seed=0).fit(X, c)
    turn = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    assert adjusted_rand_score(y, r.domains) > 0.95
    assert adjusted_rand_score(SOLSTICE(device="cpu", seed=0).fit(X, 1e3 * c @ turn + 5e4).domains, r.domains) > 0.99


@pytest.mark.parametrize("programs", [12, 48])
def test_the_number_of_programs_asked_for_does_not_matter(programs, monkeypatch):
    """60 genes, bands of four cells: programs that are less smooth than noise are none, and scales that see no band have nothing to say."""
    from solstice import domains

    rng = np.random.default_rng(0)
    c = _grid(48, rng)
    y = (np.arange(len(c)) % 48 // 4) % 2
    mean = np.ones((len(c), 60))
    mean[y == 0, :10] *= 2.5
    monkeypatch.setattr(domains, "PROGRAMS", programs)
    assert adjusted_rand_score(y, SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(rng.poisson(mean).astype(np.float32)), c, n_domains=2).domains) > 0.9


def test_the_number_of_domains_of_a_slope_does_not_grow_with_depth():
    """A graded tissue has a resolution and no number: on average it must be the same whether 100 % or 25 % of the counts were read."""
    number = []
    for draw in range(6):
        rng = np.random.default_rng([21, draw])
        c = _grid(40, rng)
        x = c[:, 0].clip(0) / 40.0
        P = (rng.gamma(0.7, 1.0, 200) + 0.05) * np.exp(1.5 * np.outer(x, rng.normal(size=200)))
        X = rng.poisson(2000.0 * P / P.sum(axis=1, keepdims=True))
        number.append([SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(rng.binomial(X, q).astype(np.float32)), c).n_domains for q in (1.0, 0.25)])
    assert np.min(number) > 1 and abs(np.mean(np.diff(number, axis=1))) <= 1


def test_domains_that_differ_little_are_told_apart_beside_others_that_differ_much():
    """Two large domains made of three similar ones each: six are asked for, and no map of smooth fields shows all six."""
    rng = np.random.default_rng([5, 0])
    c = _grid(48, rng)
    u, v = np.minimum((c[:, 0].clip(0) / 24).astype(int), 1), np.minimum((c[:, 1].clip(0) / 16).astype(int), 2)
    y = 3 * u + v
    P = np.tile(rng.gamma(0.5, 1.0, 300) + 0.02, (6, 1))
    for q in range(6):
        P[q, q // 3 * 30 : q // 3 * 30 + 30] *= 4.0
        P[q, 100 + q * 12 : 112 + q * 12] *= 3.0
    P /= P.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(rng.uniform(300, 1200, len(c))[:, None] * P[y]).astype(np.float32))
    for k in (6, None):
        m = SOLSTICE(device="cpu", seed=0)
        r = m.fit(X, c, n_domains=k)
        assert r.n_domains == 6 and adjusted_rand_score(y, r.domains) > 0.97
        assert np.array_equal(m.transform(X, c).domains, r.domains)


@pytest.mark.parametrize("width", [4, 12])
def test_bands_of_a_few_cells_are_not_averaged_away(width):
    """Most of the scales average over more than a band of four cells; those that see nothing have nothing to say."""
    rng = np.random.default_rng(0)
    c = _grid(48, rng)
    y = (np.arange(len(c)) % 48 // width) % 2
    mean = np.ones((len(c), 60))
    mean[y == 0, :10] *= 2.5
    assert adjusted_rand_score(y, SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(rng.poisson(mean).astype(np.float32)), c, n_domains=2).domains) > 0.9


@pytest.mark.parametrize("n_domains", [4, None])
def test_a_layer_of_three_cells_is_one_domain(n_domains):
    """Three wide layers and a thin one across them: whole, whether four domains are asked for or their number is left open."""
    rng = np.random.default_rng([71, 3])
    c = _grid(45, rng)
    y = np.minimum((c[:, 0].clip(0) / 15).astype(int), 2)
    y[np.abs(np.arange(len(c)) % 45 - 22) <= 1] = 3
    P = np.tile(rng.gamma(0.7, 1.0, 120) + 0.05, (4, 1))
    for q in range(4):
        P[q, q * 25 : q * 25 + 25] *= 3.0
    r = SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(rng.poisson(0.6 * rng.lognormal(0.0, 0.3, (len(c), 1)) * P[y]).astype(np.float32)), c, n_domains=n_domains)
    assert r.n_domains == 4 and adjusted_rand_score(y, r.domains) > 0.97


def test_detected_or_not_carries_no_trace_of_depth_however_many_cells_there_are():
    """0/1 data of 25,600 cells without structure on a fivefold slope in depth. A bounded residual, or curves that are fitted roughly, leave a trace that so many cells reveal."""
    for seed in (0, 1):
        rng = np.random.default_rng([77, 25600, seed])
        c = _grid(160, rng)
        x = c[:, [0]].clip(0) / 160.0
        X = sp.csr_matrix((rng.poisson(60.0 * (1.0 + 4.0 * x) * rng.dirichlet(np.full(150, 0.4))) > 0).astype(np.float32))
        m = DomainModel(seed=0)
        assert m.fit(SpatialComplex(c, device="cpu", seed=0), X).n_domains == 1 and m.cv_pval_ > 0.01


def test_programs_that_do_not_exist_do_no_harm():
    """Two donors that differ by a constant in all of 20 genes: there are fewer programs than are asked for, and dividing by those that are not there is fatal."""
    rng = np.random.default_rng(102)
    c = np.vstack([_grid(20, rng), _grid(20, rng)])
    donor, y = np.repeat(["a", "b"], 400), (c[:, 0] > 9.5).astype(int)
    X = rng.normal(0.0, 0.5, (800, 20)) + 5.0 * (donor == "b")[:, None]
    X[y == 1, :5] += 2.5
    assert adjusted_rand_score(y, SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=2, samples=donor).domains) > 0.95


def test_programs_count_by_how_much_they_change_the_way_the_tissue_does():
    """Of two programs that change equally much, one along the layers' direction and one in all directions, the first counts more."""
    rng = np.random.default_rng(1)
    c = _grid(40, rng)
    t = Neighbourhood(SpatialComplex(c, device="cpu", seed=0).G0, c)
    layered = np.column_stack([np.sin(c[:, 0] / 4.0), np.cos(c[:, 0] / 4.0)])
    blobs = np.sin(c[:, [0]] / 4.0 + 1.0) * np.sin(c[:, [1]] / 4.0)
    F = np.hstack([layered, blobs / blobs.std() * layered.std()])
    W = direction_weights(t, F - F.mean(0), 16)
    gain = np.linalg.norm(W, axis=0)
    assert gain[0] > 1.15 * gain[2] and gain[1] > 1.15 * gain[2]


def test_maps_give_new_cells_the_domains_of_the_fit():
    rng = np.random.default_rng(4)
    X, c, y = _layers(24, 3, rng)
    dec = SpatialComplex(c, device="cpu", seed=0)
    t = Neighbourhood(dec.G0, dec.coords)
    Z = np.log1p(X.toarray()) - np.log1p(X.toarray()).mean(0)
    maps = Consensus()
    share, groups = maps.fit(t, Z, Z, np.arange(len(c)) % 2 == 0, None, 3)
    again, _ = maps.predict(t, Z, None)
    assert np.array_equal(share, again)
    assert share.max() <= 1.0 + 1e-12 and share.min() >= 0.0 and groups.shape[0] == len(c)
    assert adjusted_rand_score(y, share.argmax(axis=1)) > 0.8


def test_tissues_too_small_to_have_domains_do_not_fail():
    rng = np.random.default_rng(3)
    for n in (4, 7, 12, 25):
        c = _grid(int(np.ceil(np.sqrt(n))), rng)[:n]
        X = sp.csr_matrix(rng.poisson(3.0, (n, 12)).astype(np.float32))
        for k in (None, 1, 2, 3):
            m = SOLSTICE(device="cpu", seed=0)
            r = m.fit(X, c, n_domains=k)
            assert len(r.domains) == n and np.all(np.isfinite(r.confidence))
            assert np.array_equal(m.transform(X, c).domains, r.domains)


def test_direction_weights_diagonal_gradient_rotation_invariant():
    """Structure-tensor scaling uses rotation-invariant diagonal trace so -45 deg (x - y) gradients match 0 deg without float32 collapse."""
    from solstice.consensus import Neighbourhood, direction_weights
    from solstice.geometry import SpatialComplex

    gx, gy = np.meshgrid(np.arange(12.0), np.arange(12.0))
    c = np.column_stack([gx.ravel(), gy.ravel()])
    dec = SpatialComplex(c, device="cpu", seed=0)
    t = Neighbourhood(dec.G0, c)
    # Capture pre-smooth tensor scale: with off-diagonal mean(T), P = [x - y, 2(x - y)] cancels by ~4e7x; diagonal trace keeps scale O(1)
    seen_max = []
    orig_smooth = t.smooth
    def _spy_smooth(F, times):
        seen_max.append(float(np.max(np.abs(F))))
        return orig_smooth(F, times)
    t.smooth = _spy_smooth
    u_diag = c[:, 0] - c[:, 1]
    P_diag = np.column_stack([u_diag, 2.0 * u_diag])
    W_diag = direction_weights(t, P_diag, 4)
    assert np.all(np.isfinite(W_diag)), "direction_weights overflowed on -45 deg diagonal gradient"
    assert seen_max and seen_max[0] < 100.0, f"Pre-smooth tensor scale collapsed by {seen_max[0]:.2e}x on -45 deg gradient"
    u_axis = c[:, 0] * 1e17
    P_axis = np.column_stack([u_axis, 2.0 * u_axis])
    W_axis = direction_weights(t, P_axis, 4)
    assert np.all(np.isfinite(W_axis))
    # Also verify exact 3D gradient orthogonal to (1, 1, 1) stays finite
    g3 = np.stack(np.meshgrid(np.arange(5.0), np.arange(5.0), np.arange(5.0)), axis=-1).reshape(-1, 3)
    dec3 = SpatialComplex(g3, device="cpu", seed=0)
    t3 = Neighbourhood(dec3.G0, g3)
    u3 = (g3[:, 0] - g3[:, 1]) * 1e17
    W3 = direction_weights(t3, np.column_stack([u3, -u3]), 4)
    assert np.all(np.isfinite(W3))


def test_consensus_fit_zero_weight_no_nan_crash():
    """Consensus.fit gracefully handles an all-zero cell weight vector without NaN/linkage crash."""
    from solstice.consensus import Consensus, Neighbourhood
    from solstice.geometry import SpatialComplex

    rng = np.random.default_rng(42)
    gx, gy = np.meshgrid(np.arange(20.0), np.arange(20.0))
    c = np.column_stack([gx.ravel(), gy.ravel()])
    dec = SpatialComplex(c, device="cpu", seed=0)
    t = Neighbourhood(dec.G0, c)
    Z = rng.normal(0.0, 0.5, (len(c), 4))
    Z[c[:, 0] >= 10.0, :2] += 5.0
    half = (np.arange(len(c)) % 2) == 0
    con = Consensus()
    share, _ = con.fit(t, Z, Z, half, np.zeros(len(c)), k=2)
    z = share.argmax(axis=1)
    assert share.shape == (len(c), 2) and np.all(np.isfinite(share)) and len(np.unique(z)) == 2 and np.all(np.isfinite(con.say))


def test_consensus_learned_mahalanobis_and_order_invariant():
    """Full-data coreset and dual-metric starts recover Mahalanobis-separated layers without row-order or stride dependence."""
    rng = np.random.default_rng(2024)
    # 5 elongated parallel sheets in R^4 sharing strong within-cluster variance along dim 0:
    # Euclidean-only starts bisect along dim 0, while ridge-whitened starts + tied-GMM recover all 5 cleanly.
    y = np.repeat(np.arange(5), [1600, 1100, 1100, 1100, 1100])
    centers = np.array([[0.0, -2.0, 0.0, 0.0], [0.0, -0.7, 1.1, 0.0], [0.0, 0.7, -1.1, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.2]])
    X = centers[y] + rng.normal(0.0, 0.18, (len(y), 4))
    X[:, 0] += rng.normal(0.0, 2.2, len(y))
    t = Neighbourhood(sp.csr_matrix((len(X), len(X))), np.zeros((len(X), 2)))

    m0 = Consensus._learned(X, [5])[0]
    z0 = m0.groups(X, t)
    assert adjusted_rand_score(y, z0) > 0.95

    # Zero stride/order dependence: rolling and arbitrary row permutation yield bit-exact labels.
    X_roll = np.roll(X, 7, axis=0)
    z_roll = Consensus._learned(X_roll, [5])[0].groups(X_roll, t)
    assert np.array_equal(np.roll(z0, 7), z_roll)
    p = rng.permutation(len(X))
    z_perm = Consensus._learned(X[p], [5])[0].groups(X[p], t)
    assert np.array_equal(z0[p], z_perm)


def test_consensus_agree_sliver_immune_two_stage():
    """Two-stage Ward(->2K)->weighted-UPGMA(->K) prevents a 0.7% multi-way border sliver from displacing two macroscopic layers."""
    from solstice.consensus import Map

    rng = np.random.default_rng(19)
    sizes = [1800, 1100, 1000, 1050, 1008, 42]  # 5 macroscopic domains + 0.7% (42-cell) multi-way border sliver
    y = np.repeat(np.arange(6), sizes)
    n, sliver = len(y), y == 5
    half = np.zeros(n, dtype=int)
    pos = 0
    for d, sz in enumerate(sizes):
        if d < 5:
            half[pos : pos + sz] = (np.arange(sz) >= sz // 2).astype(int)
        pos += sz
    # 8 scales x 5 k-values (= 40 maps): domains 1 & 2 merge in k=3,4 (35% weight) and separate in k=5,6,8 (65% -> d=0.65);
    # fine k=6,8 maps gently split each macroscopic domain across scales, while the 0.7% sliver cycles across 4 labels (d=0.75 > 0.65).
    labels, maps = [], []
    say = np.linspace(0.05, 0.14, 8)
    for s_idx in range(8):
        scale_maps = []
        for k_map in (3, 4, 5, 6, 8):
            if k_map == 3:
                lab = np.where(y == 0, 0, np.where(y <= 2, 1, 2))
            elif k_map == 4:
                lab = np.where(y == 0, 0, np.where(y <= 2, 1, np.where(y == 3, 2, 3)))
            elif k_map == 5:
                lab = np.minimum(y, 4)
            elif k_map == 6:
                lab = np.minimum(y, 4).copy()
                lab[(y == (s_idx % 5)) & (half == 1)] = 5
            else:
                lab = np.minimum(y, 4).copy()
                for offset, gid in enumerate((5, 6, 7)):
                    lab[(y == (s_idx + offset) % 5) & (half == 1)] = gid
            lab[sliver] = s_idx % min(4, k_map)
            labels.append(lab.astype(np.int64))
            scale_maps.append(Map(np.zeros((k_map, 1)), np.zeros(k_map), 0.0))
        maps.append(scale_maps)

    con = Consensus()
    con.k, con.maps, con.say = 5, maps, say
    con._agree(labels)
    z = np.asarray(con._shown(labels) @ con.table.T).argmax(axis=1)
    assert adjusted_rand_score(y[~sliver], z[~sliver]) > 0.98
    assert int(np.bincount(z, minlength=5).min()) > 900

    # Exact 0-bit row-permutation invariance of _agree()
    p = rng.permutation(n)
    con_p = Consensus()
    con_p.k, con_p.maps, con_p.say = 5, maps, say
    lab_p = [l[p] for l in labels]
    con_p._agree(lab_p)
    z_p = np.asarray(con_p._shown(lab_p) @ con_p.table.T).argmax(axis=1)
    assert np.array_equal(z[p], z_p)


def test_cortical_five_layer_thinning_stability_and_parity():
    """Anisotropic 5-layer cortex with tangential gradient and subtle L4/L5 stays stable under 10% thinning with exact fit==transform parity."""
    rng = np.random.default_rng(31)
    nx, ny = 80, 65
    gx, gy = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (nx * ny, 2))
    # 5 unequal cortical bands along x (wide L2/3, subtle L4/L5 sharing markers, L6, WM) + strong tangential y-gradient
    edges = np.array([0.0, 0.38, 0.52, 0.66, 0.84, 1.01]) * nx
    y = np.digitize(c[:, 0].clip(0.0, nx - 1e-6), edges) - 1
    G = 140
    P = np.tile(rng.gamma(0.7, 1.0, G) + 0.05, (5, 1))
    P[0, :24] *= 3.5
    P[1, 24:36] *= 2.25
    P[1, 36:48] *= 3.0
    P[2, 36:48] *= 3.0
    P[2, 48:60] *= 2.25
    P[3, 60:78] *= 3.5
    P[4, 78:96] *= 4.0
    P /= P.sum(axis=1, keepdims=True)
    rates = P[y].copy()
    gy_norm = (c[:, 1].clip(0.0, ny) / ny)[:, None]
    rates[:, 96:118] *= 0.2 + 5.0 * gy_norm
    rates[:, 118:140] *= 5.2 - 5.0 * gy_norm
    rates /= rates.sum(axis=1, keepdims=True)
    counts = rng.poisson(70.0 * rng.lognormal(0.0, 0.25, (len(c), 1)) * rates)
    X_all = sp.csr_matrix(counts.astype(np.float32))

    m0 = SOLSTICE(device="cpu", seed=0)
    r0 = m0.fit(X_all, c, n_domains=5)
    assert adjusted_rand_score(y, r0.domains) > 0.95
    assert np.array_equal(m0.transform(X_all, c).domains, r0.domains)
    for s in range(3):
        X_th = sp.csr_matrix(np.random.default_rng(100 + s).binomial(counts, 0.90).astype(np.float32))
        ms = SOLSTICE(device="cpu", seed=0)
        rs = ms.fit(X_th, c, n_domains=5)
        assert adjusted_rand_score(r0.domains, rs.domains) > 0.95
        assert adjusted_rand_score(y, rs.domains) > 0.95
        assert np.array_equal(ms.transform(X_th, c).domains, rs.domains)


def test_consensus_permutation_translation_scale_and_multichunk_invariance():
    """Exact 0-bit row/gene permutation invariance on symmetric lattice, (k1,k2) collisions, multi-chunk N > 50k, +-1e12 offset & 1e-160..1e160 scale."""
    rng = np.random.default_rng(77)
    # 1. Strictly symmetric lattice: exact 0-bit row+gene permutation invariance
    gx, gy = np.meshgrid(np.arange(20.0), np.arange(20.0))
    csym = np.column_stack([gx.ravel(), gy.ravel()])
    ys = (gx.ravel() >= 10).astype(int) + 2 * (gy.ravel() >= 10).astype(int)
    Xsym = np.ones((400, 20), dtype=np.float32)
    for k in range(4):
        Xsym[ys == k, 5 * k : 5 * (k + 1)] = 10.0
    Xsym_n = Xsym + rng.normal(0.0, 0.1, Xsym.shape).astype(np.float32)
    ra = SOLSTICE(device="cpu", seed=0).fit(Xsym_n, csym, n_domains=4)
    pr, pg = rng.permutation(400), rng.permutation(20)
    rb = SOLSTICE(device="cpu", seed=1).fit(Xsym_n[pr][:, pg], csym[pr], n_domains=4)
    assert np.array_equal(ra.domains[pr], rb.domains) and np.array_equal(ra.confidence[pr], rb.confidence)

    # 2. Adversarial (k1, k2) collision & 1e17 float-absorption exact 0-bit row-permutation invariance
    w1, w2 = np.arange(1, 6, dtype=np.float64), 1.0 / (np.arange(1, 6, dtype=np.float64) + 0.37)
    N_null = np.linalg.svd(np.vstack([w1, w2]))[2][2:].T
    X_null = np.vstack([rng.normal(mu, 0.3, (250, 3)) for mu in ([0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 3])]) @ N_null.T
    X_abs = rng.normal(0.0, 1.0, (1000, 4))
    X_abs[0, 0] = 1e17
    for X_adv in (X_null, X_abs):
        pa = rng.permutation(len(X_adv))
        t_adv = Neighbourhood(sp.csr_matrix((len(X_adv), len(X_adv))), np.zeros((len(X_adv), 2)))
        la = Consensus._learned(X_adv, [4])[0].groups(X_adv, t_adv)
        lb = Consensus._learned(X_adv[pa], [4])[0].groups(X_adv[pa], t_adv)
        assert np.array_equal(la[pa], lb)

    # 3. Direct Consensus.fit multi-chunk N > 50k exact 0-bit row-permutation invariance
    N = 52_000
    X52 = np.vstack([rng.normal(c_mu, 0.5, (N // 4, 6)) for c_mu in ([0] * 6, [3, 0, 0, 0, 0, 0], [0, 3, 0, 0, 0, 0], [0, 0, 3, 0, 0, 0])])
    t52 = Neighbourhood(sp.csr_matrix((N, N)), np.zeros((N, 2)))
    p52 = rng.permutation(N)
    sh_a, _ = Consensus().fit(t52, X52, X52, np.ones(N, bool), None, 4)
    sh_b, _ = Consensus().fit(t52, X52[p52], X52[p52], np.ones(N, bool), None, 4)
    assert np.array_equal(sh_a.argmax(axis=1)[p52], sh_b.argmax(axis=1))
    assert np.array_equal(sh_a[p52], sh_b)

    # 4. +-1e12 translation, 1e-160..1e160 scale, and r=16 + 1e12 logit cancellation stability in _learned()
    Xb = np.vstack([rng.normal([0, 0], 0.3, (300, 2)), rng.normal([4, 0], 0.3, (300, 2)), rng.normal([0, 4], 0.3, (300, 2))])
    tb = Neighbourhood(sp.csr_matrix((len(Xb), len(Xb))), np.zeros((len(Xb), 2)))
    lb = Consensus._learned(Xb, [3])[0].groups(Xb, tb)
    for X_mod in (Xb + 1e12, Xb - 1e12, Xb * 1e-8, Xb * 1e-160, Xb * 1e160):
        mm = Consensus._learned(X_mod, [3])[0]
        assert np.all(np.isfinite(mm.slope)) and np.all(np.isfinite(mm.level))
        assert adjusted_rand_score(lb, mm.groups(X_mod, tb)) > 0.999

    y16 = np.repeat(np.arange(4), 300)
    X16 = rng.normal(0.0, 1e-3, (1200, 16))
    for k in range(4):
        X16[y16 == k, k] += 8e-3
    X_off = X16 + 1e12
    X_q = X_off - 1e12  # exact same quantized point cloud without the 1e12 offset (isolates algorithmic cancellation)
    m0 = Consensus._learned(X_q, [4])[0]
    m1 = Consensus._learned(X_off, [4])[0]
    o0, o1 = getattr(m0, "origin", None), getattr(m1, "origin", None)
    L0 = (X_q if o0 is None else X_q - o0) @ m0.slope.T + m0.level
    L1 = (X_off if o1 is None else X_off - o1) @ m1.slope.T + m1.level
    perm = [int(np.argmin(np.mean(np.abs(L1 - L0[:, [j]]), axis=0))) for j in range(4)]
    assert len(set(perm)) == 4 and float(np.max(np.abs(L1[:, perm] - L0))) < 1e-9


def test_consensus_edge_cases():
    """Handles N=0/1, N<=k, k=1, r=1, constant/rank-deficient X, <k unique H rows, nnz=0, non-contiguous float32, and k=20 cleanly."""
    rng = np.random.default_rng(13)
    # N=0 and N=1 (both Consensus.fit and direct _learned)
    for n in (0, 1):
        t = Neighbourhood(sp.csr_matrix((n, n)), np.zeros((n, 2)))
        sh, gr = Consensus().fit(t, np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, bool), None, 3)
        assert sh.shape == (n, 1) and gr is None
        m_n = Consensus._learned(np.zeros((n, 3)), [2])[0]
        assert np.all(np.isfinite(m_n.slope)) and np.all(np.isfinite(m_n.level))

    # N<=k, k=1, nnz=0, non-uniform weight, non-contiguous float32
    t6 = Neighbourhood(sp.csr_matrix((6, 6)), rng.normal(size=(6, 2)))
    Z6 = rng.normal(size=(6, 3)).astype(np.float32)[::-1]
    con6 = Consensus()
    sh6, _ = con6.fit(t6, Z6, Z6, np.arange(6) % 2 == 0, np.array([0.2, 3.0, 1.0, 5.0, 0.5, 2.0]), 8)
    assert sh6.shape[0] == 6 and np.all(np.isfinite(sh6)) and sh6.min() >= 0.0 and sh6.max() <= 1.0 + 1e-12
    assert np.array_equal(sh6, con6.predict(t6, Z6, np.array([0.2, 3.0, 1.0, 5.0, 0.5, 2.0]))[0])
    assert Consensus().fit(t6, Z6, Z6, np.arange(6) % 2 == 0, None, 1)[0].shape == (6, 1)

    # r=1, constant X, rank-deficient X, and k=20
    gx, gy = np.meshgrid(np.arange(16.0), np.arange(16.0))
    c = np.column_stack([gx.ravel(), gy.ravel()])
    t = Neighbourhood(SpatialComplex(c, device="cpu", seed=0).G0, c)
    half = np.arange(len(c)) % 2 == 0
    Z1 = (c[:, [0]] > 7.5).astype(float) + rng.normal(0.0, 0.2, (len(c), 1))
    assert adjusted_rand_score(c[:, 0] > 7.5, Consensus().fit(t, Z1, Z1, half, None, 2)[0].argmax(axis=1)) > 0.95
    sh0, _ = Consensus().fit(t, np.zeros((len(c), 4)), np.zeros((len(c), 4)), half, None, 4)
    assert sh0.shape == (len(c), 1) and np.all(np.isfinite(sh0))
    u = (c[:, 0] > 7.5).astype(float) + rng.normal(0.0, 0.1, len(c))
    Zr = np.column_stack([u, 2.0 * u, -u, np.zeros(len(c))])
    assert adjusted_rand_score(c[:, 0] > 7.5, Consensus().fit(t, Zr, Zr, half, None, 2)[0].argmax(axis=1)) > 0.95
    sh20, _ = Consensus().fit(t, rng.normal(size=(len(c), 6)) + c[:, [0, 1, 0, 1, 0, 1]] * 0.2, rng.normal(size=(len(c), 6)), half, None, 20)
    assert sh20.shape == (len(c), 20) and np.all(np.isfinite(sh20))

    # H with < k unique rows directly in _agree()
    m_triv = Consensus._learned(np.vstack([np.zeros((20, 2)), np.ones((20, 2))]), [2])[0]
    con_u = Consensus()
    con_u.k, con_u.say, con_u.maps = 5, np.ones(2), [[m_triv], [m_triv]]
    con_u._agree([np.repeat([0, 1], 200), np.repeat([0, 1], 200)])
    assert con_u.table.shape[0] == 2
