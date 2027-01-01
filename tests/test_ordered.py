"""Native and portable arithmetic against the defining NumPy/SciPy operations."""
from __future__ import annotations

import platform

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.cluster.hierarchy import linkage

from solstice import _cpu, consensus, resolution, solver


EXACT = platform.machine().lower() in ("x86_64", "amd64")


def _same(got, reference, computed_in=None):
    """
    The last digit as well, where SciPy rounds after every operation, as the kernels do everywhere. On other processors it was compiled to round once after a product and a sum: then the
    two may differ by rounding, against the largest value (what is small may be left of large ones). computed_in: the precision of the terms, if not that of the sums.
    """
    got, reference = np.asarray(got), np.asarray(reference)
    if EXACT:
        np.testing.assert_array_equal(got, reference)
        return
    assert got.shape == reference.shape
    near = 1e-5 if np.float32 in (got.dtype, reference.dtype, computed_in) else 1e-13
    np.testing.assert_allclose(got, reference, rtol=near, atol=near * float(np.max(np.abs(reference), initial=0.0)))


def _random(n, g, rng, dtype=float):
    # Empty rows and columns, repeated coordinates coalesced by SciPy.
    rows = rng.integers(0, n - 1, 4 * n)
    cols = rng.integers(0, g - 1, len(rows))
    A = sp.csr_matrix((rng.normal(size=len(rows)).astype(dtype), (rows, cols)), shape=(n, g))
    A.sort_indices()
    return A


def test_ordered_products():
    rng = np.random.default_rng(3435)
    A = _random(137, 253, rng)
    for v in (A.indptr, A.indices, A.data):
        v.flags.writeable = False
    original = A.copy()
    for team in (1, 3):
        bands = _cpu.Bands(A, team)
        for rows in (np.arange(137)[::-1], np.array([33, 3, 3, 136, 55]), np.empty(0, dtype=int)):
            for d in (1, 8, 19, 24, 32):
                B = rng.normal(size=(d, 253)).T
                Q = rng.normal(size=(len(rows), d))
                _same(bands.product(B, rows, team=team), A[rows] @ B)
                _same(bands.product(Q, rows, True, team), A[rows].T @ Q)
            for lo, hi in ((0, 253), (200, 200), (33, 182), (252, 253)):
                np.testing.assert_array_equal(bands.tile(lo, hi, rows), A[rows, lo:hi].toarray())
        with pytest.raises(IndexError):
            bands.product(B, np.array([1 << 32]))
    for a, b in zip((A.indptr, A.indices, A.data), (original.indptr, original.indices, original.data)):
        np.testing.assert_array_equal(a, b)


def test_any_number_of_threads_gives_the_same_bits():
    rng = np.random.default_rng(1801)
    A, W = _random(337, 911, rng), abs(_random(337, 337, rng))
    B, Q, inv = rng.normal(size=(911, 24)), rng.normal(size=(337, 24)), rng.random(337)
    rows, W = rng.permutation(337), (W + W.T).tocsr()
    first = None
    for team in (1, 2, 3, 8):
        bands = _cpu.Bands(abs(A), team)
        now = [bands.product(B, rows, team=team), bands.product(Q, rows, True, team)] + ([bands.variation(inv, W, team)] if _cpu.native is not None else [])
        first = first or now
        for a, b in zip(now, first):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_graph_forms_and_walk(dtype):
    rng = np.random.default_rng(322)
    A, G = _random(193, 407, rng, dtype), _random(193, 193, rng)
    G = (G @ G).tocsr()
    op = _cpu.forms(A, G)
    for lo, hi in ((0, 7), (7, 71), (71, 193)):
        X, Y, Z = A[lo:hi], G[lo:hi] @ A, (G[lo:hi] @ G) @ A
        expected = np.stack([np.bincount(X.indices, weights=X.data.astype(float)**2, minlength=407),
                             X.multiply(Y).sum(0).A1,
                             np.bincount(Y.indices, weights=Y.data**2, minlength=407),
                             Y.multiply(Z).sum(0).A1])
        _same(op((lo, hi)), expected)
    for d in (1, 2, 3, 4, 5, 8, 16, 24, 25, 32, 53):
        F = rng.normal(size=(d, 193)).T.astype(dtype)
        # Preserve stored edge order. G.astype(dtype) can sort indices, so
        # changing precision there would also change floating addition order.
        P = sp.csr_matrix((G.data.astype(dtype), G.indices, G.indptr), shape=G.shape)
        expected = F.copy()
        for turns in (1, 2, 3):
            expected = P @ expected
            got = solver.again(G, F, turns)
            assert got.dtype == dtype and got.flags.f_contiguous == F.flags.f_contiguous
            _same(got, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_posterior_and_displacement(dtype):
    rng = np.random.default_rng(991)
    for d in (2, 8, 12, 17, 129, 273):
        A = (rng.standard_normal((51, d)) * 1e2).astype(dtype)
        P = rng.random(A.shape).astype(dtype)
        B = A + dtype(1.25) * P
        B = np.exp(B - B.max(axis=1, keepdims=True))
        B /= B.sum(axis=1, keepdims=True)
        Q, change = _cpu.posterior(A, P, dtype(1.25))
        np.testing.assert_array_equal(B, Q)
        assert np.max(np.abs(B - P)) == change


def test_patch_moments():
    rng = np.random.default_rng(7)
    W = _random(60, 111, rng, np.float32)
    spread = rng.random(60).astype(np.float32)
    perms = [np.arange(111), rng.permutation(111), rng.permutation(111)]
    D = rng.normal(size=(111, 529)).astype(np.float32)
    noise = rng.random(D.shape[1]).astype(np.float32)
    out = np.zeros((len(perms), 60))
    got = out.copy()
    add = _cpu.scan(W, perms, spread, 4.0)
    for a, b in ((0, 512), (512, 529)):
        add(D[:, a:b].copy(), noise[a:b], got)
        for p, row in zip(perms, out):
            X = D[p, a:b]
            V = (W @ X)**2
            S = np.maximum((W @ (X * X)) - V, noise[a:b]) * spread[:, None]
            row += np.maximum(V / np.maximum(S, 1e-30) - 4.0, 0.).sum(axis=1, dtype=float)
    _same(got, out, np.float32)


def test_hierarchy_ties_weights_and_labels(monkeypatch):
    rng = np.random.default_rng(711)
    for d in (1, 3, 8, 20, 129, 257):
        for A in (rng.normal(size=(63, d)), rng.integers(4, size=(63, d)).astype(float)):
            got = _cpu.linkage(A, method="ward")
            _same(got if EXACT else np.sort(got[:, 2]), linkage(A, method="ward") if EXACT else np.sort(linkage(A, method="ward")[:, 2]))      # which of equal ones comes first may hang on rounding
            at = consensus.branches(got, 7)
            w = rng.integers(1, 70, size=len(A)).astype(float)
            mass = resolution.ward_gains(A, w)
            with monkeypatch.context() as m:
                m.setattr(consensus, "native", None)
                m.setattr(resolution, "native", None)
                m.setattr(_cpu, "native", None)
                np.testing.assert_array_equal(at, consensus.branches(got, 7))
                _same(mass, resolution.ward_gains(A, w))


def test_lloyd_ties_and_scales(monkeypatch):
    original = _cpu.nearest
    rng = np.random.default_rng(79)
    for scale in (1e-100, 1., 1e100):
        X = rng.normal(size=(380, 7)) * scale
        for C in (X[:17].copy(), X[np.arange(12) // 2].copy(), np.zeros((3, X.shape[1]))):
            for turns in (1, 8, 60):
                initial = C.copy()
                got = consensus._nearest(X, C, turns)
                with monkeypatch.context() as m:
                    m.setattr(consensus, "nearest", lambda *args: None)
                    expected = consensus._nearest(X, C, turns)
                np.testing.assert_array_equal(expected, got)
                np.testing.assert_array_equal(initial, C)
            if np.array_equal(C[0], C[1]):
                assert original(X, C, 7, False, 1e-3) is None


@pytest.mark.skipif(_cpu.native is None, reason="optional extension not built")
def test_index_and_buffer_ownership():
    fast = _cpu.native
    A = sp.eye(5, format="csr")
    M = fast.Bands(A, 2, 1)
    F = fast.Forms64(A, A)
    A.indices[:] = -1
    with pytest.raises(ValueError):
        fast.Bands(A, 2, 1)
    np.testing.assert_array_equal(M.tile(np.arange(5, dtype=np.int32), 0, 5), np.eye(5))
    np.testing.assert_array_equal(F.sum(0, sp.eye(5, format="csr")), np.ones((4, 5)))
    with pytest.raises(ValueError):
        M.tile(np.array([5], np.int32), 0, 1)
    with pytest.raises(ValueError):
        F.sum(1, sp.eye(5, format="csr"))
    with pytest.raises(ValueError):
        fast.branches(np.array([[0., 2., 0., 2.]]), 1)
    with pytest.raises(ValueError):
        fast.line(np.arange(5.), np.array([0, 3, 3, 5]), 3)
    with pytest.raises(ValueError):
        fast.assign(np.ones((10, 3)), np.ones((3, 4)), 8, False, 0.)


def test_lattice_merge_sizes():
    rng = np.random.default_rng(2214)
    points = np.indices((13, 14)).reshape(2, -1).T.astype(float)
    for x in (points, np.zeros_like(points), np.repeat(points, 2, axis=0), points[rng.permutation(len(points))]):
        tree = _cpu.linkage(x, "ward")
        _same(tree if EXACT else np.sort(tree[:, 2]), linkage(x, method="ward") if EXACT else np.sort(linkage(x, method="ward")[:, 2]))
        sizes = [1] * len(x)
        for left, right, _, count in tree:
            sizes.append(sizes[int(left)] + sizes[int(right)])
            assert count == sizes[-1]


@pytest.mark.parametrize("n,g", [(121, 127), (1793, 9), (128, 67), (544, 127), (5001, 27)])
def test_column_residual_reduction(n, g):
    # The operands can have opposite memory order. A named temporary in
    # place of a disposable one changes the subsequent reduction order.
    from solstice import domains

    rng = np.random.default_rng(54)
    X = sp.csr_matrix(rng.poisson(.3, (n, g)), dtype=np.float64)
    M = domains._NullCenteredLog1pMatrix(X, [np.arange(n)])
    for rows in (None, np.arange(n)[::2]):
        for stop in (g, g - 1):
            if rows is None:
                R = (M.S_csc if M.S_csc is not None else M.S_csr)[:, :stop]
                W = M.W_int
            else:
                R = M.S_csr[rows] if stop == g else (M.S_csc[rows, :stop] if M.S_csc is not None else M.S_csr[rows, :stop])
                W = M.W_int[rows]
            ref = R.toarray() - (W @ M.E_grid[:, :stop])
            got = M.dense_col_chunk(0, stop, rows)
            np.testing.assert_array_equal(got, ref)
            np.testing.assert_array_equal(got.mean(0), ref.mean(0))


def test_popular_and_unobserved_genes():
    rng = np.random.default_rng(593)
    X = rng.normal(size=(113, 2111))
    X[:, :2015] = 0.
    X[::2, 17] = 1.
    X[::4, 999] = 3.
    X[::9, 1888] = 5.
    A = sp.csr_matrix(X)
    V = rng.normal(size=(A.shape[1], 31))
    U = rng.normal(size=(A.shape[0], 31))
    for team in (1, 2, 8):
        B = _cpu.Bands(A, team)
        for start, stop in ((0, 17), (17, 1000), (18, 1889), (2009, 2111), (0, 2111)):
            np.testing.assert_array_equal(B.tile(start, stop), X[:, start:stop])
        _same(B.product(V, team=team), A @ V)
        _same(B.product(U, transpose=True, team=team), A.T @ U)


@pytest.mark.parametrize("team", [1, 3])
def test_rate_variation_and_margins(team):
    from solstice import domains

    rng = np.random.default_rng(3627)
    n, g = 335, 899
    data = rng.poisson(.6, (n, g)).astype(float)
    # Near integers are accepted as counts. Sequential and pairwise row
    # sums differ in this case, although ordinary integer counts match.
    data += (data > 0.) * rng.uniform(0., 1e-7, data.shape)
    data[:5] = 0.
    X = sp.csr_matrix(data)
    original = X.copy()
    depth = np.asarray(X.sum(axis=1)).ravel()
    matrix = domains._NullCenteredLog1pMatrix(X, [np.arange(n)])
    np.testing.assert_array_equal(matrix.L, np.maximum(1., depth))
    np.testing.assert_array_equal(X.data, original.data)

    W = abs(_random(n,n,rng))
    W = (W + W.T).tocsr()
    W = W @ W
    inv = np.where(depth > 0., 1./np.maximum(1., depth), 0.)
    R = sp.diags(inv) @ X
    d = np.asarray(W.sum(axis=1)).ravel()
    diag = np.bincount(R.indices, weights=np.repeat(d, np.diff(R.indptr))*np.square(R.data), minlength=g)
    cross = np.asarray((W @ R).multiply(R).sum(axis=0)).ravel()
    ref = np.maximum(0., diag - cross)
    _same(domains._local_rate_variation(X,inv,W), ref)
    got = _cpu.Bands(X, team).variation(inv,W,team)
    if _cpu.native is not None:
        _same(got, ref)


def test_nonadjacent_genes_have_bounded_scratch(monkeypatch):
    from types import SimpleNamespace
    from solstice import domains

    n, g = 31, 65537
    j = np.arange(0, g, 1024)
    keep = np.zeros(g, bool)
    keep[j] = True
    rng = np.random.default_rng(867)
    y = rng.normal(size=(n, len(j)))
    x = sp.csr_matrix((y.ravel(), np.tile(j,n), np.arange(0,y.size+1,len(j))), shape=(n,g))
    A = object.__new__(domains._NullCenteredLog1pMatrix)
    A.S_csr, A.E_grid, A.W_int = x, np.ones((1,g)), sp.csr_matrix(np.ones((n,1)))
    A._ordered = _cpu.Bands(x, 2)
    rr, _ = domains.DomainModel._rows_in_parts(SimpleNamespace(N=n), A, np.zeros(g), keep, np.ones(g), None)
    def checked(a,b,rows):
        assert b-a <= len(j)
        return x[rows, a:b].toarray()
    monkeypatch.setattr(A._ordered,'tile',checked)
    ix = np.array([9,3,12,0,3,7])
    np.testing.assert_array_equal(rr.columns(slice(None), ix), y[ix])


def test_binary_depth_curve_moments():
    from types import SimpleNamespace
    from solstice import domains
    from solstice.depth import DepthCurves

    # The depth model for held-out cells multiplies a rectangular matrix of
    # calibrated curves. Compare its first moment to the defining whole panel.
    rng = np.random.default_rng(674)
    n, g, q = 1623, 519, 37
    A = object.__new__(domains._BetweenPlaceBinary)
    A.shape = (n, g)
    A.X_csr = sp.csr_matrix(rng.integers(2, size=(n,g)).astype(float))
    A.is_sp = True
    A.gene_sd = rng.uniform(.15, .5, g)
    curve = object.__new__(DepthCurves)
    curve.M = rng.random((n, q))
    curve.C = rng.random((q, g)) / q
    A.bp = [curve]
    ix = np.arange(n)[::2]
    h = len(ix)
    dec = SimpleNamespace(N=h, n_samples=1, sample_indices=[np.arange(h)], sample_codes=np.zeros(h, int),
                          G0=sp.diags([np.ones(h - 1)], [1], shape=(h,h), format='csr'))
    expected = A.dense_col_chunk(0, g, ix).mean(0)
    mu, _, _ = domains.DomainModel()._compute_spatial_gene_weights(dec,A,row_idx=ix)
    np.testing.assert_array_equal(mu, expected)


def test_dense_half_precision_before_conversion_to_csr():
    from solstice import domains

    rng = np.random.default_rng(324)
    counts = rng.poisson(.8, (260,123))
    raw = counts.astype(np.float16)
    groups = [np.arange(len(raw))]
    M = domains._NullCenteredLog1pMatrix
    reference, got = M(counts.astype(np.float64), groups), M(raw, groups)
    np.testing.assert_array_equal(raw, counts)
    np.testing.assert_array_equal(got.L, reference.L)
    np.testing.assert_array_equal(got.S_csr.data, reference.S_csr.data)
    np.testing.assert_array_equal(got.E_grid, reference.E_grid)


def test_ordered_lloyd_nan_returns_none():
    """Direct _ordered.assign with NaN, Inf, or extreme finite norm overflow returns None cleanly."""
    from solstice import _cpu
    if _cpu.native is None:
        pytest.skip("native extension not built")
    X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]], dtype=np.float64)
    C_nan = np.array([[np.nan, 0.0], [10.0, 0.0]], dtype=np.float64)
    assert _cpu.native.assign(X, C_nan, 5, False, 0.0) is None
    X_nan = X.copy(); X_nan[0, 0] = np.nan
    C_ok = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    assert _cpu.native.assign(X_nan, C_ok, 5, False, 0.0) is None
    X_big = np.full((8, 10), 1e153, dtype=np.float64)
    C_big = np.full((2, 10), 1e153, dtype=np.float64)
    assert _cpu.native.assign(X_big, C_big, 5, False, 0.0) is None
