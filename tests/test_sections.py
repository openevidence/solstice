"""Sections fitted together: chemistry is taken out, tissue stays."""
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from solstice import SOLSTICE


def _tissue(layers, seed, side=36, genes=300, depth=600.0, efficiency=None):
    """A square section whose horizontal bands are the given layers of one five-layer tissue; Poisson counts of mixed cell types."""
    prof = np.random.default_rng(7)
    base = prof.gamma(0.4, 1.0, genes) + 1e-3
    types = base * prof.gamma(2.0, 0.5, (6, genes))
    mix = np.array([[8, 1, 1, 1, 1, 1], [1, 8, 1, 1, 1, 1], [1, 1, 8, 1, 1, 1], [1, 1, 1, 8, 1, 1], [1, 1, 1, 1, 5, 4]], dtype=float)
    mix /= mix.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (side * side, 2))
    y = np.asarray(layers)[np.minimum((gy.ravel() * len(layers) / side).astype(int), len(layers) - 1)]
    kind = np.array([rng.choice(6, p=mix[k]) for k in y])
    q = types[kind] / types.sum(axis=1).mean()
    rate = depth * q * (1.0 if efficiency is None else efficiency)
    return sp.csr_matrix(rng.poisson(rate).astype(np.float64)), c, y


def _pair(la, lb, efficiency=None):
    Xa, ca, ya = _tissue(la, 1)
    Xb, cb, yb = _tissue(lb, 2, efficiency=efficiency)
    s = np.array(["a"] * len(ya) + ["b"] * len(yb))
    return sp.vstack([Xa, Xb]).tocsr(), np.vstack([ca, cb]), np.concatenate([ya, yb]), s


def _planted(genes=300, sd=0.3):
    return np.exp(np.random.default_rng(11).normal(0.0, sd, genes))


def _rms(d, p):
    d = d - np.average(d, weights=p)
    return float(np.sqrt(np.average(d ** 2, weights=p)))


@pytest.mark.parametrize("batch", [False, True])
def test_sections_with_different_layers_keep_their_domains(batch):
    """Layers 1-3 in one section, 3-5 in the other: centring every section on its own mean would lay layer 1 on layer 3."""
    X, c, y, s = _pair([0, 1, 2], [2, 3, 4], _planted() if batch else None)
    r = SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=5, samples=s)
    assert adjusted_rand_score(y, r.domains) > 0.85


def test_sections_with_the_same_layers_and_different_chemistry_share_domains():
    X, c, y, s = _pair([0, 1, 2, 3], [0, 1, 2, 3], _planted())
    r = SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=4, samples=s)
    assert adjusted_rand_score(y, r.domains) > 0.85


def test_efficiencies_are_recovered_and_tissue_is_not_taken_for_chemistry():
    from solstice.sections import section_efficiencies

    for la, lb in (([0, 1, 2, 3], [0, 1, 2, 3]), ([0, 1, 2], [2, 3, 4])):
        for f in (None, _planted()):
            X, c, _, s = _pair(la, lb, f)
            idx = [np.flatnonzero(s == q) for q in ("a", "b")]
            p = np.asarray(X.sum(axis=0)).ravel() / X.sum()
            m = section_efficiencies(X, c, idx)
            got, true = m[1] - m[0], np.zeros(300) if f is None else np.log(f)
            means = [np.asarray(X[i].sum(axis=0)).ravel() + 0.5 for i in idx]
            centring = np.log(means[1] / means[1].sum()) - np.log(means[0] / means[0].sum())
            if f is None:
                assert _rms(got, p) < 0.05
            else:
                assert _rms(got - true, p) < 0.5 * _rms(true, p)
            if la != lb:
                assert _rms(got - true, p) < 0.5 * _rms(centring - true, p)
    one = section_efficiencies(X, c, [np.arange(X.shape[0])])
    assert one.shape == (1, 300) and not one.any()


def test_joint_fit_round_trips_and_ignores_the_order_of_rows_and_sections():
    X, c, y, s = _pair([0, 1, 2], [2, 3, 4], _planted())
    m = SOLSTICE(device="cpu", seed=0)
    r = m.fit(X, c, n_domains=5, samples=s)
    t = m.transform(X, c, samples_new=s)
    assert np.array_equal(r.domains, t.domains)
    assert np.max(np.abs(r.embedding_h1 - t.embedding_h1)) < 1e-9
    only_b = s == "b"                                                            # one known section alone keeps its level
    tb = m.transform(X[only_b], c[only_b], samples_new=s[only_b])
    assert np.mean(tb.domains == r.domains[only_b]) > 0.99

    q = np.random.default_rng(0).permutation(len(s))
    r2 = SOLSTICE(device="cpu", seed=0).fit(X[q], c[q], n_domains=5, samples=s[q])
    assert adjusted_rand_score(r.domains[q], r2.domains) > 0.99
    swapped = np.where(s == "a", "z", "b")                                        # the other section now comes first
    r3 = SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=5, samples=swapped)
    assert adjusted_rand_score(r.domains, r3.domains) > 0.95


def test_sections_without_structure_give_one_domain():
    """Cells of four types at random places; the two sections differ in chemistry, or in how many cells of each type they hold."""
    for draw in range(3):
        for kind in ("chemistry", "composition"):
            rng = np.random.default_rng([draw, 5])
            base = rng.gamma(0.4, 1.0, 300) + 1e-3
            types = base * rng.gamma(2.0, 0.5, (4, 300))
            types /= types.sum(axis=1, keepdims=True)
            gx, gy = np.meshgrid(np.arange(30, dtype=float), np.arange(30, dtype=float))
            one = np.column_stack([gx.ravel(), gy.ravel()])
            f = np.ones((2, 300))
            w = np.full((2, 4), 0.25)
            if kind == "chemistry":
                f[1] = np.exp(rng.normal(0.0, 0.3, 300))
            else:
                w[1] = [0.55, 0.25, 0.1, 0.1]
            X = np.vstack([rng.poisson(600.0 * types[rng.choice(4, 900, p=w[k])] * f[k]) for k in range(2)]).astype(np.float64)
            r = SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(X), np.vstack([one, one]), samples=np.repeat([0, 1], 900))
            assert r.n_domains == 1


def test_joint_fit_dense_numpy_matches_sparse_csr():
    """SOLSTICE.fit on a dense numpy count matrix with samples= must succeed and match sparse CSR bit-for-bit."""
    from solstice import SOLSTICE

    rng = np.random.default_rng(17)
    gx, gy = np.meshgrid(np.arange(16, dtype=float), np.arange(16, dtype=float))
    c0 = np.column_stack([gx.ravel(), gy.ravel()])
    coords = np.vstack([c0, c0])
    samples = np.array(["sec_a"] * len(c0) + ["sec_b"] * len(c0))
    lab = (coords[:, 0] >= 8.0).astype(int)
    mu = np.full((2, 40), 0.6, dtype=np.float64)
    mu[0, :15] = 3.0
    mu[1, 15:30] = 3.0
    X_dense = rng.poisson(mu[lab]).astype(np.float32)
    X_sparse = sp.csr_matrix(X_dense)

    r_sp = SOLSTICE(device="cpu", seed=0).fit(X_sparse, coords, n_domains=2, samples=samples)
    r_dn = SOLSTICE(device="cpu", seed=0).fit(X_dense, coords, n_domains=2, samples=samples)
    assert np.array_equal(r_sp.domains, r_dn.domains)
    assert np.allclose(r_sp.embedding_bv, r_dn.embedding_bv, atol=1e-12)
