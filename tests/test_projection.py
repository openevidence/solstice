"""Regression oracles for projected precision and column-matched spatial tests."""
import numpy as np
import pytest
import scipy.sparse as sp

from solstice import SpatialComplex
from solstice.ccc import _MultiSampleREMLFFT
from solstice.coloc_m1 import compute_specific_coloc


@pytest.mark.parametrize("step, shift", [(2.0**-18, 1.0), (3.3e-6, 0.7)])
def test_background_offsets_do_not_change_specific_contact(step, shift):
    rng = np.random.default_rng(327)
    n, g = 256, 631
    dec = SpatialComplex(rng.uniform(size=(n, 2)), device="cpu")
    geometry = np.column_stack([np.ones(n), dec.coords])
    engine = _MultiSampleREMLFFT(dec, W_geo=geometry)
    pairs = np.arange(12).reshape(-1, 2)
    folds = np.arange(n) % 3
    # Test balanced deviations with both binary-exact and decimal offsets.
    values = np.tile([-3.0, -1.0, 1.0, 3.0], n // 4) * step
    X = np.column_stack([rng.permutation(values) for _ in range(g)])
    X[:, :12] = rng.normal(size=(n, 12))

    def score(Y):
        return compute_specific_coloc(
            dec, sp.csr_matrix(Y), pairs, engine, folds, geometry,
            recover_counts=False, max_paracrine_scales=0,
        )[:3]

    reference = score(X)
    X[:, 12:] += shift
    np.testing.assert_allclose(score(X), reference, rtol=0, atol=1e-10)


def test_projected_precision_and_contact_diagonal_against_dense_inverse():
    from solstice.coloc_m1 import _background_precision, _contact_diagonal

    rng = np.random.default_rng(405)
    n, g = 271, 2247
    X = rng.normal(size=(n, g)) * (rng.random((n, g)) < rng.uniform(0, 0.3, g))
    X[:, :1400] = rng.normal(size=(n, 1400))
    X[:, :3] = 0
    exposure = rng.lognormal(size=n)
    q = np.sqrt(exposure / exposure.sum())
    d = 1 / np.sqrt(exposure)
    A = X * d[:, None]
    A -= np.outer(q, q @ A)
    norms = np.linalg.norm(A, axis=0)
    scale = np.divide(1, norms, out=np.zeros_like(norms), where=norms > 0)
    scale[::7] = 0
    A *= scale
    v = 2.0
    precision = np.linalg.inv(np.eye(n) + A @ A.T / v)
    T = rng.normal(size=(n, n))
    kernel = T + T.T
    np.fill_diagonal(kernel, 0)
    a = rng.normal(size=n)
    W = kernel - np.outer(q, a) - np.outer(a, q) + np.diag(2 * q * a)
    expected = np.diag(precision @ W @ precision)
    for stored in (X.copy(), sp.csc_matrix(X), sp.csr_matrix(X)):
        p = _background_precision(stored, d, scale, q, v)
        np.testing.assert_array_equal(p, p.T)
        np.testing.assert_allclose(p, precision, rtol=0, atol=1e-11)
        diagonal = _contact_diagonal(p, sp.csr_matrix(kernel), q, a)
        np.testing.assert_allclose(diagonal, expected, rtol=0, atol=1e-11)
        np.testing.assert_array_equal(stored.toarray() if sp.issparse(stored) else stored, X)


def test_column_matched_tests_equal_independent_directions():
    rng = np.random.default_rng(134)
    n = 808
    sample = np.arange(n) % 2
    dec = SpatialComplex(rng.uniform(size=(n, 2)), samples=sample, device="cpu")
    engine = _MultiSampleREMLFFT(dec, W_geo=dec.coords)
    z = rng.normal(size=(n, 8))
    z[:, 2] = 0
    z[sample == 1, 4] = 0
    y = rng.normal(size=z.shape)
    y[:, :6] = dec.solve_resolvent(y[:, :6], 3 * dec.h0)
    for mask in (None, rng.random(n) < 0.85):
        reference = np.column_stack([
            np.concatenate(engine.test_batch(z[:, i], y[:, i], mask=mask)) for i in range(z.shape[1])
        ])
        observed = np.array(engine.test_batch(z, y, mask=mask))
        np.testing.assert_allclose(observed, reference, rtol=0, atol=1e-10)


@pytest.mark.parametrize("dimension, span", [(2, 79.0), (3, 12.5)])
def test_long_range_fft_bounds_grid_memory_and_matches_scalar(monkeypatch, dimension, span):
    from solstice import ccc

    rng = np.random.default_rng(606)
    coords = span * rng.uniform(size=(225, dimension))
    eng = ccc._SingleSampleREMLSPDE(coords, 1., span)
    V = rng.normal(size=(len(coords), 11))
    ref = np.concatenate([eng.quad_form_fft_batch(v, 4) for v in V.T])
    grids = []
    transform = ccc.rfftn

    def record(a, **kw):
        if a.ndim == dimension + 1:
            grids.append(a.nbytes)
        return transform(a, **kw)

    monkeypatch.setattr(ccc, "rfftn", record)
    np.testing.assert_allclose(eng.quad_form_fft_batch(V, 4), ref, rtol=1e-12)
    assert grids and max(grids) <= max(16 * 1024**2, 8 * np.prod(eng._pad_shape))


def test_invalid_instruments_are_not_valid_nulls():
    rng = np.random.default_rng(200)
    coords = rng.uniform(size=(128, 2))
    eng = _MultiSampleREMLFFT(SpatialComplex(coords, device="cpu"), W_geo=coords)
    y = rng.normal(size=coords.shape)
    z = rng.normal(size=y.shape)
    z[0, 0] = np.nan
    for data in (z[:, 0], z):
        with pytest.raises(ValueError):
            eng.test_batch(data, y)


def test_parallel_variance_never_factorizes_on_worker(monkeypatch):
    import threading

    rng = np.random.default_rng(912)
    c = rng.uniform(size=(400, 2))
    coords = np.vstack([c, c * (1.0 + 1e-10)])
    groups = np.repeat([0, 1], len(c))
    dec = SpatialComplex(coords, samples=groups, device="cpu")
    eng = _MultiSampleREMLFFT(dec, W_geo=coords)
    smooth = dec.solve_resolvent(rng.normal(size=(800, 8)), 3.0 * dec.h0)
    z = rng.normal(size=smooth.shape)
    # The first section has virtually, but not exactly, the same spacing.
    first, second = eng.engines
    assert first.h0 != second.h0
    for ell in first.ell_grid:
        eng._get_inv_sqrt_d(float(ell) * first.lam_spde_scale)
    main = threading.current_thread()
    original = dec.smoother._system
    misses = []

    def checked(s, K, where):
        if threading.current_thread() is not main and (where, s) not in dec.smoother._ready:
            misses.append(s)
        return original(s, K, where)

    monkeypatch.setattr(dec.smoother, "_system", checked)
    eng.test_batch(z, smooth)
    assert not misses


def test_invalid_likelihood_slices_are_excluded():
    from solstice.ccc import _SingleSampleREMLSPDE

    rng = np.random.default_rng(945)
    coords = rng.uniform(size=(88, 2))
    eng = _SingleSampleREMLSPDE(coords, 0.1, 1.)
    y = rng.normal(size=(eng.m, 4))
    W = np.ones((eng.m, 1)) / np.sqrt(eng.m)
    f = eng.factor_nuisance(W)
    for _, UWi, _, _, valid in f["entries"]:
        valid[0] = False
        UWi[0] = 1.e308
    with np.errstate(all="raise"):
        nll, s, _ = eng.fit_reml_2d_sub(y, W, factored=f)
    assert np.all(np.isinf(nll[:, 1])) and np.all(s[:, 1] == 0.)
    assert np.all(np.isfinite(nll[:, 2:]))


def test_tiled_shell_power_matches_scalar(monkeypatch):
    from solstice import ccc

    rng = np.random.default_rng(865)
    coords = 178.0 * rng.uniform(size=(310, 2))
    eng = ccc._SingleSampleREMLSPDE(coords, 1.0, 178.)
    V = rng.normal(size=(len(coords), 11))
    ref = np.vstack([eng.spec_shell_power(v) for v in V.T])
    grids = []
    transform = ccc.rfftn

    def record(a, **kw):
        if a.ndim == 3:
            grids.append(a.nbytes)
        return transform(a, **kw)

    monkeypatch.setattr(ccc, "rfftn", record)
    np.testing.assert_allclose(eng.spec_shell_power(V), ref, rtol=1e-12)
    assert grids and max(grids) <= 16 * 1024**2


def test_centering_excludes_rows_with_zero_exposure():
    from solstice.coloc_m1 import _projected_norms

    rng = np.random.default_rng(737)
    X = rng.integers(0, 3, size=(245, 131), dtype=np.int16)
    X[:40] = 2000
    d = rng.lognormal(size=len(X))
    d[:40] = 0
    q = np.divide(1, d, out=np.zeros_like(d), where=d > 0)
    q /= np.linalg.norm(q)
    Y = X * d[:, None]
    for data in (X, sp.csr_matrix(X)):
        raw, n2 = _projected_norms(data, d, q)
        np.testing.assert_allclose(raw, (Y**2).sum(0), rtol=1e-12)
        np.testing.assert_allclose(n2, ((Y - np.outer(q, q @ Y))**2).sum(0), rtol=1e-12)


def test_column_vector_keeps_shared_spectral_diagnostic():
    from solstice.ccc import _SingleSampleREMLSPDE

    rng = np.random.default_rng(321)
    eng = _SingleSampleREMLSPDE(rng.random((160, 2)), 0.05, 1.)
    z = rng.normal(size=eng.N)
    residual = rng.normal(size=(eng.N, 4))
    a, b = [], []
    ref = eng.spec_var_batch(z, residual, pz_out=a)
    obs = eng.spec_var_batch(z[:, None], residual, pz_out=b)
    np.testing.assert_allclose(obs, ref, rtol=1e-12)
    np.testing.assert_allclose(b, a, rtol=1e-12)


def test_bad_mask_is_not_a_null_test():
    rng = np.random.default_rng(109)
    coords = rng.random((100, 2))
    eng = _MultiSampleREMLFFT(SpatialComplex(coords, device="cpu"), W_geo=coords)
    mask = np.ones(len(coords))
    mask[-1] = np.nan
    with pytest.raises(ValueError):
        eng.test_batch(coords[:, 0], coords, mask=mask)


@pytest.mark.parametrize("sparse", [True, False])
def test_nonfinite_expression_cannot_be_dropped_as_an_empty_gene(sparse):
    rng = np.random.default_rng(5)
    coords = rng.random((81, 2))
    dec = SpatialComplex(coords, device="cpu")
    eng = _MultiSampleREMLFFT(dec, W_geo=coords)
    X = rng.normal(size=(len(coords), 601))
    X[0, -1] = np.nan
    with pytest.raises(ValueError):
        compute_specific_coloc(
            dec, sp.csr_matrix(X) if sparse else X, np.array([[0, 1]]),
            eng, np.arange(len(coords)) % 3, coords, recover_counts=False,
        )


def test_input_storage_is_borrowed_even_with_zeros_and_duplicates():
    from solstice.coloc_m1 import recover_exact_counts, _projected_norms

    indices = np.array([2, 1, 2, 0, 2, 0, 1])
    indptr = np.array([0, 3, 4, 5, 7])
    X = sp.csr_matrix((np.array([1., 0., 3., 0., 1., 1., 2.], np.float32), indices, indptr), (4, 3))
    X64 = sp.csr_matrix((X.data.astype(np.float64), X.indices.copy(), X.indptr.copy()), X.shape)
    ref = X.toarray()
    d = np.ones(4)
    q = np.ones(4) / 2
    for data in (X, X64):
        before = [a.copy() for a in (data.data, data.indices, data.indptr)]
        recovered, _ = recover_exact_counts(data)
        np.testing.assert_array_equal(recovered.toarray(), ref)
        raw, centered = _projected_norms(data, d, q)
        np.testing.assert_allclose(raw, np.sum(ref ** 2, axis=0))
        np.testing.assert_allclose(centered, np.sum((ref - ref.mean(0)) ** 2, axis=0))
        for a, b in zip((data.data, data.indices, data.indptr), before):
            np.testing.assert_array_equal(a, b)


def test_sparse_centering_does_not_copy_the_entire_matrix(monkeypatch):
    import tracemalloc
    from solstice import coloc_m1

    # Tall, dense-in-storage sparse input. Both sparse reductions and
    # explicit centering have to span many panels without rescanning it.
    rng = np.random.default_rng(25)
    n, g = 4096, 257
    X = np.ones((n, g), np.float32) + rng.integers(0, 2, size=(n, g)) / 1024.
    X[:, ::2] -= 1.
    X = sp.csr_matrix(X.astype(np.float32))
    d = np.ones(n)
    q = np.full(n, 1. / np.sqrt(n))
    monkeypatch.setattr(coloc_m1, "_PANEL", n)
    tracemalloc.start()
    try:
        raw, val = coloc_m1._projected_norms(X, d, q)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < X.data.nbytes
    Y = X.toarray().astype(np.float64)
    np.testing.assert_allclose(raw, np.sum(Y ** 2, axis=0), rtol=1e-12)
    np.testing.assert_allclose(val, np.sum((Y - Y.mean(0)) ** 2, axis=0), rtol=1e-12)


def test_crowded_grid_also_tiles_input_columns(monkeypatch):
    from solstice import ccc

    rng = np.random.default_rng(824)
    n = 513
    Y = rng.normal(size=(n, 18))
    pos = [rng.integers(0, 64, size=n)]
    w = [np.ones(n)]
    monkeypatch.setattr(ccc, "_PANEL", 2 * n)
    power = list(ccc._power_tiles(Y, (8, 8), pos, w, False))
    assert sum(len(v) for _, v in power) == Y.shape[1]
    assert max(Y[:, sl].size for sl, _ in power) <= ccc._PANEL


@pytest.mark.parametrize("recover", [False, True])
def test_repeated_sparse_entries_represent_one_value_before_projection(recover):
    from solstice.coloc_m1 import recover_exact_counts

    rng = np.random.default_rng(327)
    n, g = 64, 588
    coords = rng.random((n, 2))
    dec = SpatialComplex(coords, device="cpu")
    geo = np.column_stack([np.ones(n), coords])
    engine = _MultiSampleREMLFFT(dec, W_geo=geo)
    # One occupied cell per background gene. Coalescing after conversion to
    # single precision or after squaring destroys the represented counts.
    rows = np.repeat(rng.integers(n, size=g), 2)
    repeated = sp.csc_matrix(
        (np.tile([1.e8, -1.e8 + 1.], g), rows, 2 * np.arange(g + 1)), shape=(n, g)
    )
    X = sp.hstack([sp.csc_matrix(rng.poisson(2, (n, 12))), repeated], format="csc").tocsr()
    assert not X.has_canonical_format
    before = [a.copy() for a in (X.data, X.indices, X.indptr)]
    reference = X.copy()
    reference.sum_duplicates()
    if recover:
        raw, _ = recover_exact_counts(X)
        np.testing.assert_array_equal(raw.toarray(), reference.toarray())

    def scores(matrix):
        return compute_specific_coloc(
            dec, matrix, np.arange(12).reshape(-1, 2), engine, np.arange(n) % 3,
            geo, recover_counts=recover, max_paracrine_scales=0,
        )[:3]

    np.testing.assert_allclose(scores(X), scores(reference), rtol=0, atol=1.e-12)
    for a, b in zip((X.data, X.indices, X.indptr), before):
        np.testing.assert_array_equal(a, b)


def test_repeated_sparse_entries_preserve_the_precision_matrix():
    from solstice.coloc_m1 import _background_precision, _projected_norms

    n = 64
    X = sp.csc_matrix(([1.e8, -1.e8 + 1., 2.], [0, 0, 1], [0, 2, 3]), shape=(n, 2))
    q, d = np.full(n, 1. / np.sqrt(n)), np.ones(n)
    _, norms = _projected_norms(X, d, q)
    args = (d, 1. / np.sqrt(norms), q, 2.)
    np.testing.assert_allclose(
        _background_precision(X, *args), _background_precision(X.toarray(), *args), atol=1.e-12
    )
    assert X.nnz == 3
