"""Large regular 2D Visium HD & 3D cubic grids must coarsen cleanly in row-order-invariant canonical order."""
import numpy as np
import pytest
import scipy.sparse as sp

from solstice import SpatialComplex
from solstice.solver import _aggregates


def _square(side):
    return np.column_stack(np.divmod(np.arange(side * side), side)).astype(np.float64)


def test_regular_grid_coarsens_after_row_shuffle():
    coords = _square(320)
    order = np.random.default_rng(911).permutation(len(coords))
    a = SpatialComplex(coords, device="cpu")
    b = SpatialComplex(coords[order], device="cpu")
    levels_a = _aggregates(a.smoother.K)
    levels_b = _aggregates(b.smoother.K)
    assert len(levels_a) >= 4
    assert levels_a[-1].shape[1] <= 4000
    assert len(levels_b) == len(levels_a)
    for left, right in zip(levels_a, levels_b):
        assert left.shape == right.shape
        assert (left != right).nnz == 0


def test_regular_volume_has_one_graph_after_shuffling():
    # Cubic lattice: many equidistant points share the final neighbor slot.
    coords = np.indices((18, 18, 18)).reshape(3, -1).T.astype(np.float64)
    order = np.random.default_rng(402).permutation(len(coords))
    a, b = [SpatialComplex(x, device="cpu", operator="knn_fv") for x in (coords, coords[order])]
    assert (a.K[order][:, order] != b.K).nnz == 0
    assert (a.G0[order][:, order] != b.G0).nnz == 0
    np.testing.assert_array_equal(a.M_diag[order], b.M_diag)
    before, after = _aggregates(a.smoother.K), _aggregates(b.smoother.K)
    assert len(before) == len(after) > 0
    for left, right in zip(before, after):
        assert (left != right).nnz == 0


def test_cuda_stalled_coarse_level_stays_sparse(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    coords = _square(104)
    dec = SpatialComplex(coords, device="cuda")
    # Force a non-empty hierarchy which stalls after a single aggregation (N_c = 5408 > 4000).
    rows = np.arange(dec.N)
    dec.smoother._steps = [sp.csr_matrix((np.ones(dec.N), (rows, rows // 2)))]
    toarray = sp.csr_matrix.toarray

    def checked(a, *args, **kwargs):
        assert min(a.shape) <= 4000, "unbounded coarse allocation"
        return toarray(a, *args, **kwargs)

    monkeypatch.setattr(sp.csr_matrix, "toarray", checked)
    lam = 2.0 * dec.h0
    rhs = np.random.default_rng(431).normal(size=(dec.N, 3))
    y = dec.solve_resolvent(rhs, lam)
    z = dec.solve_resolvent_cuda(torch.as_tensor(rhs, device="cuda", dtype=torch.float32), lam)
    for sol in (y, z.cpu().numpy()):
        b = dec.M_diag[:, None] * rhs
        residual = dec.M_diag[:, None] * sol + lam**2 * (dec.K @ sol) - b
        assert np.linalg.norm(residual) / np.linalg.norm(b) < 1.0e-4
