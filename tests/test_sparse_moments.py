"""Exact local overdispersion with bounded sparse fill, including empty rows."""
import numpy as np
import pytest
import scipy.sparse as sp
from solstice import SpatialComplex
import solstice.domains as domains


def _fixture():
    rng = np.random.default_rng(4728)
    pos = rng.uniform(size=(337, 2))
    X = rng.poisson(rng.gamma(.2, 2., (len(pos), 113)))
    X[::8] = 0
    X[:, ::15] = 0
    return SpatialComplex(pos, device='cpu'), X


def _reference(d, X):
    L = X.sum(1).astype(float)
    p = X.sum(0) / L.sum()
    a, b = d.edges.T
    ok = (L[a] > 0) & (L[b] > 0)
    a, b = a[ok], b[ok]
    w = L[a] * L[b] / (L[a] + L[b])
    y = X / np.maximum(L[:, None], 1.)
    obs = np.mean(w[:, None] * (y[a] - y[b]) ** 2, axis=0)
    disp = (obs - p) / np.maximum(np.mean(2. * w) * p**2, 1.e-18)
    log = np.log1p(y * np.median(L[L > 0]))
    return np.clip(disp, 0., 2.), log


@pytest.mark.parametrize('fmt', ['dense', 'csr', 'csc', 'array'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int64])
def test_moments_and_immutable_input(monkeypatch, fmt, dtype):
    d, X = _fixture()
    alpha, log = _reference(d, X)
    A = X.astype(dtype)
    if fmt != 'dense':
        A = {'csr': sp.csr_matrix, 'csc': sp.csc_matrix, 'array': sp.csr_array}[fmt](A)
        A.data.flags.writeable = False
    monkeypatch.setattr(domains, '_ROW_CHUNK_ELEMS', 7 * X.shape[1])
    M = domains._NullCenteredLog1pMatrix(A, d.sample_indices, dec=d)
    np.testing.assert_array_equal(A.toarray() if sp.issparse(A) else A, X)
    np.testing.assert_allclose(M.alpha_g, alpha, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(M.S_csr.toarray(), log, rtol=2e-15)
    np.testing.assert_allclose(M.S_csc.toarray(), log, rtol=2e-15)
    assert np.all(np.isfinite(M.E_grid_common))


def test_sparse_fill_tiled(monkeypatch):
    d, X = _fixture()
    A = sp.csr_matrix(X, dtype=float)
    base = domains._NullCenteredLog1pMatrix(A, d.sample_indices, dec=d)
    monkeypatch.setattr(domains, '_ROW_CHUNK_ELEMS', 5 * X.shape[1])
    old = sp.csr_matrix.__matmul__
    starts = []

    def bounded(left, right):
        if sp.issparse(right) and right.shape == A.shape and left.shape[1] == d.N:
            # Exclude only the full diagonal scaling, not low-degree edge tiles.
            if left.shape[0] < d.N or np.max(np.diff(left.indptr), initial=0) > 1:
                starts.append(left.shape[0])
                assert left.shape[0] <= 5, 'one-hop sparse product spans all rows'
        return old(left, right)

    monkeypatch.setattr(sp.csr_matrix, '__matmul__', bounded)
    M = domains._NullCenteredLog1pMatrix(A, d.sample_indices, dec=d)
    assert sum(starts) == len(X)
    np.testing.assert_array_equal(M.alpha_g, base.alpha_g)
    np.testing.assert_array_equal(M.S_csr.data, base.S_csr.data)


def test_duplicates_are_summed_before_the_log():
    d, X = _fixture()
    A = sp.csr_matrix(X, dtype=float)
    B = sp.csr_matrix((np.repeat(A.data / 2, 2), np.repeat(A.indices, 2), A.indptr * 2), shape=X.shape)
    before = B.nnz
    M = domains._NullCenteredLog1pMatrix(B, d.sample_indices, dec=d)
    assert B.nnz == before
    alpha, log = _reference(d, X)
    np.testing.assert_allclose(M.alpha_g, alpha, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(M.S_csr.toarray(), log, rtol=2e-15)
