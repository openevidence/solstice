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


def test_2d_3d_coordinate_scale_invariance_and_ghost_edge_floor():
    """2D & 3D domains are scale-invariant across 1e-3..1e+5, 1-ULP x*0.1 == x/10.0, and K prunes FP64 deg+w==deg ghost edges."""
    import scipy.sparse as sp
    from sklearn.metrics import adjusted_rand_score as ARI
    from solstice import SOLSTICE, SpatialComplex

    rng = np.random.default_rng(7)
    # 2D scale invariance + 1-ULP x*0.1 vs x/10.0
    c2 = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(20.0), np.arange(20.0))]) + rng.normal(0.0, 0.05, (400, 2))
    y2 = (c2[:, 0] >= 10.0).astype(int)
    X2 = sp.csr_matrix(rng.poisson(np.where(y2[:, None] == 0, 0.5, 3.0), (400, 40)).astype(np.float32))
    base_2d = SOLSTICE(device="cpu", seed=0).fit(X2, c2, n_domains=2).domains
    for sc in (1e-5, 1e-3, 1e3, 1e5):
        r = SOLSTICE(device="cpu", seed=0).fit(X2, c2 * sc, n_domains=2)
        assert float(ARI(base_2d, r.domains)) == 1.0, f"2D scale drift at {sc}"
    r_mul = SOLSTICE(device="cpu", seed=0).fit(X2, c2 * 0.1, n_domains=2)
    r_div = SOLSTICE(device="cpu", seed=0).fit(X2, c2 / 10.0, n_domains=2)
    assert float(ARI(r_mul.domains, r_div.domains)) == 1.0, "2D 1-ULP x*0.1 vs x/10.0 drift"

    # 3D scale invariance across 1e-3..1e5 + 1-ULP
    c3 = np.indices((8, 8, 8)).reshape(3, -1).T.astype(np.float64) + rng.normal(0.0, 0.03, (512, 3))
    y3 = (c3[:, 0] >= 4.0).astype(int)
    X3 = sp.csr_matrix(rng.poisson(np.where(y3[:, None] == 0, 0.5, 3.0), (512, 40)).astype(np.float32))
    base_3d = SOLSTICE(device="cpu", seed=0).fit(X3, c3, n_domains=2).domains
    for sc in (1e-3, 1e3, 1e5):
        r3 = SOLSTICE(device="cpu", seed=0).fit(X3, c3 * sc, n_domains=2)
        assert float(ARI(base_3d, r3.domains)) == 1.0, f"3D scale drift at {sc}"
    r3_mul = SOLSTICE(device="cpu", seed=0).fit(X3, c3 * 0.1, n_domains=2)
    r3_div = SOLSTICE(device="cpu", seed=0).fit(X3, c3 / 10.0, n_domains=2)
    assert float(ARI(r3_mul.domains, r3_div.domains)) == 1.0, "3D 1-ULP x*0.1 vs x/10.0 drift"

    # FP64 deg + w == deg ghost-edge pruning in build_stiffness
    dec = SpatialComplex(c2, device="cpu")
    w_test = dec.star1.copy()
    w_test[0] = 1e-18
    K_test = dec.build_stiffness(w_test)
    e0 = dec.edges[0]
    assert float(K_test[e0[0], e0[1]]) == 0.0, f"Ghost edge leaked into K: {K_test[e0[0], e0[1]]}"
    assert float(np.abs(K_test.sum(axis=1)).max()) < 1e-12


def test_3d_serial_section_z_anisotropy_and_shuffle():
    """10x z-anisotropic 3D serial sections stay connected, recover laminar domains (ARI >= 0.95), keep K=1 on 3x z-depth null, and stay row-shuffle invariant."""
    import scipy.sparse as sp
    from sklearn.metrics import adjusted_rand_score as ARI
    from solstice import SOLSTICE, SpatialComplex

    rng = np.random.default_rng(3010)
    nz, nx, ny = 6, 14, 14
    gx, gy = np.meshgrid(np.arange(float(nx)), np.arange(float(ny)))
    xy_base = np.column_stack([gx.ravel(), gy.ravel()])
    dz = 10.0
    parts = [np.hstack([xy_base + rng.normal(0.0, 0.25, xy_base.shape), np.full((len(xy_base), 1), iz * dz)]) for iz in range(nz)]
    c = np.vstack(parts)
    N, G = len(c), 80

    dec = SpatialComplex(c, device="cpu", seed=0)
    assert dec.operator_mode == "serial_section_dec_3d"
    assert sp.csgraph.connected_components(dec.G0, directed=False)[0] == 1

    base = rng.gamma(0.7, 1.0, G)
    base /= base.sum()
    L = rng.lognormal(np.log(120.0), 0.25, N)
    y = np.minimum(((c[:, 0] + 0.35 * (c[:, 2] / dz)) / (nx + 0.35 * nz) * 3.0).astype(int), 2)
    P = np.tile(base, (3, 1))
    for k in range(3):
        P[k, k * 20 : (k + 1) * 20] *= 3.0
    P /= P.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(L[:, None] * P[y]).astype(np.float32))

    r_ak = SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=None)
    assert r_ak.n_domains == 3 and float(ARI(y, r_ak.domains)) >= 0.95

    perm = rng.permutation(N)
    r_sh = SOLSTICE(device="cpu", seed=0).fit(X[perm], c[perm], n_domains=None)
    inv = np.empty(N, dtype=np.int64)
    inv[perm] = np.arange(N)
    assert float(ARI(r_ak.domains, r_sh.domains[inv])) == 1.0

    # 3x z-depth jump null must remain K=1
    L_null = np.where(c[:, 2] < 3.0 * dz, 80.0, 240.0) * rng.lognormal(0.0, 0.2, N)
    X_null = sp.csr_matrix(rng.poisson(np.outer(L_null, base)).astype(np.float32))
    assert SOLSTICE(device="cpu", seed=0).fit(X_null, c, n_domains=None).n_domains == 1


def test_concurrent_multithread_fit_threadpool_safe():
    """Concurrent SOLSTICE.fit() calls from multiple Python threads must succeed deterministically under threadpoolctl >= 3.8."""
    import concurrent.futures
    import scipy.sparse as sp
    from solstice import SOLSTICE

    rng = np.random.default_rng(380)
    c = rng.uniform(0.0, 30.0, (600, 2))
    y = (c[:, 0] >= 15.0).astype(int)
    X = sp.csr_matrix(rng.poisson(np.where(y[:, None] == 0, 0.5, 3.0), (600, 40)).astype(np.float32))
    ref = SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=2).domains

    def _run_one(_i: int) -> np.ndarray:
        return SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=2).domains

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        outs = list(ex.map(_run_one, range(6)))
    assert all(np.array_equal(o, ref) for o in outs)
