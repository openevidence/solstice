"""Memory-limited adjoints must never receive the entire Krylov basis."""
import numpy as np
import pytest

from solstice import domains


@pytest.mark.parametrize("zero", [False, True])
def test_krylov_adjoint_at_most_one_block(monkeypatch, zero):
    rng = np.random.default_rng(332)
    n, g, k = 257, 48, 8
    a = np.zeros((n, g)) if zero else rng.normal(size=(n, g))
    order = rng.permutation(n)
    widths = []

    def adjoint(q):
        widths.append(q.shape[1])
        return a.T @ q

    monkeypatch.setattr(domains, "_ROW_CHUNK_ELEMS", 500)
    u, s, vt = domains._block_krylov_svd(a.__matmul__, adjoint, n, g, k, order, n_steps=6, extra=4)
    assert max(widths) <= k + 4
    assert u.shape == (n, k) and vt.shape == (k, g)
    expected = np.linalg.svd(a, compute_uv=False)[:k]
    np.testing.assert_allclose(s, expected, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(a @ vt.T, u * s, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(u.T @ a, vt * s[:, None], atol=1e-10, rtol=1e-10)
