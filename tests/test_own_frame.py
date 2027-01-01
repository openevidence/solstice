"""However the tissue lay under the microscope, the answer is the same: turned, as its mirror image, or measured in other units."""
import numpy as np
import pytest

from solstice import SOLSTICE, SpatialComplex


def _turned(x, degrees=37.0, mirror=True, larger=100.0):
    a = np.deg2rad(degrees)
    R = np.eye(x.shape[1])
    R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return x @ R.T * np.r_[-1.0 if mirror else 1.0, np.ones(x.shape[1] - 1)] * larger + 5000.0


def _layers(seed, nx=52, ny=38, genes=120, layers=4):
    rng = np.random.default_rng(seed)
    x = np.stack(np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="ij"), axis=-1).reshape(-1, 2) * 10.0 + rng.normal(0.0, 2.0, (nx * ny, 2))
    z = np.minimum((x[:, 1] + 25.0 * np.sin(x[:, 0] / 90.0)) / x[:, 1].max() * layers, layers - 1e-9).clip(0).astype(int)
    rate = rng.gamma(0.6, 1.5, (1, genes)) * np.exp(rng.normal(0.0, 0.35, (layers, genes)))
    return x, rng.poisson(rate[z] * rng.lognormal(0.0, 0.3, (len(x), 1))).astype(np.float32), z


def test_a_frame_of_its_own_is_the_same_for_every_view_and_keeps_the_input():
    x, _, _ = _layers(0)
    a, b = SpatialComplex(x, device="cpu"), SpatialComplex(_turned(x), device="cpu")
    assert np.array_equal(a.place, b.place) and np.array_equal(a.edges, b.edges)
    assert (a.G0 != b.G0).nnz == 0
    assert np.array_equal(a.coords, x) and np.isclose(b.h0, 100.0 * a.h0, rtol=1e-9) and np.allclose(b.elen, 100.0 * a.elen) and np.isclose(b.area, 1e4 * a.area)
    f = np.random.default_rng(1).normal(size=(len(x), 3))
    assert np.allclose(a.solve_resolvent(f, 3.0 * a.h0), b.solve_resolvent(f, 3.0 * b.h0), atol=1e-5)
    order = np.random.default_rng(2).permutation(len(x))
    assert np.array_equal(SpatialComplex(x[order], device="cpu").place, a.place[order])


def test_a_perfect_square_and_a_stack_of_sections_keep_their_axes():
    square = np.stack(np.meshgrid(np.arange(20.0), np.arange(20.0), indexing="ij"), axis=-1).reshape(-1, 2) * 10.0
    dec = SpatialComplex(square, device="cpu")
    assert dec.h0 == 10.0 and len(np.unique(dec.place[:, 0])) == 20
    rng = np.random.default_rng(3)
    stack = np.vstack([np.column_stack([rng.uniform(0.0, 300.0, (400, 2)) * [1.0, 0.6], np.full(400, 200.0 * k)]) for k in range(4)])
    a, b = SpatialComplex(stack, device="cpu"), SpatialComplex(_turned(stack, larger=1.0), device="cpu")
    assert a.operator_mode == b.operator_mode == "serial_section_dec_3d" and np.array_equal(a.edges, b.edges)
    assert len(np.unique(a.place[:, 2])) == 4 and np.array_equal(a.place, b.place)


@pytest.mark.parametrize("n_domains", [None, 4])
def test_domains_and_genes_are_the_same_for_every_view(n_domains):
    for seed in range(2):
        x, X, _ = _layers(seed)
        a, b = (SOLSTICE(device="cpu", seed=0) for _ in range(2))
        a.fit(X, x, n_domains=n_domains)
        b.fit(X, _turned(x), n_domains=n_domains)
        assert np.array_equal(a.domain_result_.domains, b.domain_result_.domains)
        if n_domains is None and seed == 0:
            p, q = (m.find_svgs(X).table.sort_index() for m in (a, b))
            assert np.array_equal(p.p_val, q.p_val)


def test_own_frame_and_registration_edge_cases():
    """Tiny-N (4..7), 3D clouds, duplicate sites, K=1, 0-edge graphs, and rotated transform stay finite and invariant."""
    from solstice.registration import settle
    from solstice.fine import _Cells
    import scipy.sparse as sp

    rng = np.random.default_rng(77)
    for n in (4, 5, 7):
        x = rng.normal(size=(n, 2)) * 10.0
        X = rng.poisson(3.0, size=(n, 16)).astype(np.float32)
        r = SOLSTICE(device="cpu", seed=0).fit(X, x, n_domains=None)
        assert r.domains.shape == (n,) and np.all(np.isfinite(r.confidence))
    # 3D cloud rotated/scaled
    x3 = rng.normal(size=(120, 3)) * np.array([30.0, 15.0, 7.0])
    X3 = rng.poisson(2.0, size=(120, 24)).astype(np.float32)
    r3a = SOLSTICE(device="cpu", seed=0).fit(X3, x3, n_domains=2)
    r3b = SOLSTICE(device="cpu", seed=0).fit(X3, _turned(x3), n_domains=2)
    assert np.array_equal(r3a.domains, r3b.domains)
    # Duplicate coordinates + rotated transform()
    x, X, _ = _layers(5, nx=32, ny=24, genes=60, layers=3)
    x_dup = x.copy(); x_dup[:4] = x_dup[0]
    m = SOLSTICE(device="cpu", seed=0)
    ra = m.fit(X, x_dup, n_domains=3)
    ta = m.transform(X, _turned(x_dup))
    assert np.array_equal(ra.domains, ta.domains)
    # registration.settle on K=1 and 0-edge graphs is an exact no-op
    z1 = np.zeros(8, dtype=int)
    W0 = sp.csr_matrix((8, 8), dtype=np.float64)
    c_ = _Cells(np.ones((8, 2)), np.ones(8), z1, 1, None, np.eye(2), np.zeros((1, 2)), np.eye(1))
    assert np.array_equal(settle(rng.normal(size=(8, 2)), W0, c_), z1)


def test_tied_eigenspace_own_frame_exact():
    """Whitened 2D tissues/clouds, 3D cubes with asymmetric interiors, and exact 6x6x6 cubes stay exact under O(d)."""
    from solstice.geometry import _own_frame, _tied_intrinsic_frame

    x, X, _ = _layers(11, nx=32, ny=24, genes=60, layers=4)
    z = x - x.mean(axis=0)
    w, V = np.linalg.eigh(z.T @ z)
    x_white = z @ (V / np.sqrt(w)) @ V.T * np.sqrt(len(z))
    a = SOLSTICE(device="cpu", seed=0).fit(X, x_white, n_domains=4)
    b = SOLSTICE(device="cpu", seed=0).fit(X, _turned(x_white), n_domains=4)
    assert np.array_equal(a.domains, b.domains)
    a_ak = SOLSTICE(device="cpu", seed=0).fit(X, x_white, n_domains=None)
    b_ak = SOLSTICE(device="cpu", seed=0).fit(X, _turned(x_white), n_domains=None)
    assert np.array_equal(a_ak.domains, b_ak.domains)

    # 10 random rotations + reflections + non-power-of-two scales on a 500-point whitened 2D cloud
    rng = np.random.default_rng(17)
    raw = rng.standard_normal((500, 2))
    zr = raw - raw.mean(axis=0)
    wr, Vr = np.linalg.eigh(zr.T @ zr)
    c_white = zr @ (Vr / np.sqrt(wr)) @ Vr.T * np.sqrt(len(zr))
    o0, *_ = _own_frame(c_white, np.zeros(len(c_white), dtype=int))
    for i in range(10):
        ang = np.deg2rad(37.0 if i == 0 else float(rng.uniform(0.0, 360.0)))
        sc = 100.0 if i == 0 else float(rng.uniform(1.0, 67.0))
        R2 = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        c_turn = sc * (c_white @ np.diag([-1.0 if i % 2 == 0 else 1.0, 1.0]) @ R2.T) + rng.uniform(-5000.0, 5000.0, 2)
        ot, *_ = _own_frame(c_turn, np.zeros(len(c_turn), dtype=int))
        assert np.array_equal(o0, ot)

    # 8-corner 3D cube + asymmetric isotropic interior (96 frames -> must never truncate in input order)
    corners = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]) * 5.0
    interior = rng.standard_normal((40, 3)) * 0.5
    interior[0] += np.array([1.2, 0.4, 0.1])
    zi = interior - interior.mean(axis=0)
    wi, Vi = np.linalg.eigh(zi.T @ zi)
    cube_asym = np.vstack([corners, zi @ (Vi / np.sqrt(wi)) @ Vi.T * np.sqrt(len(zi)) * 0.3])
    cube_asym -= cube_asym.mean(axis=0)
    o3, *_ = _own_frame(cube_asym, np.zeros(len(cube_asym), dtype=int))
    for _ in range(10):
        Q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        c3r = 100.0 * (cube_asym @ Q3.T) + rng.uniform(-500.0, 500.0, 3)
        o3r, *_ = _own_frame(c3r, np.zeros(len(c3r), dtype=int))
        assert np.array_equal(o3, o3r)

    # Exact 6x6x6 octahedral cubic lattice preserves symmetry under SO(3) (never falsely breaks tie)
    a6, b6, c6 = np.meshgrid(np.arange(6.0), np.arange(6.0), np.arange(6.0))
    cb = np.column_stack([a6.ravel(), b6.ravel(), c6.ravel()])
    cb -= cb.mean(axis=0)
    Q_cb, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    cb_rot = cb @ Q_cb.T
    assert np.array_equal(_tied_intrinsic_frame(cb_rot)[0], cb_rot)


def test_isotropic_3d_lattice_rotation_exact():
    """Distinct-axis 3D lattices (6x8x12) and partially-tied unique-interior 3D lattices stay exact 3D under SO(3)."""
    from solstice.geometry import _own_frame
    gx, gy, gz = np.meshgrid(np.arange(6.0), np.arange(8.0), np.arange(12.0))
    c3 = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((3, 3)))
    c3_rot = 100.0 * (c3 @ Q.T) + np.array([10.0, -20.0, 30.0])
    o1, *_ = _own_frame(c3, np.zeros(len(c3), int))
    o2, *_ = _own_frame(c3_rot, np.zeros(len(c3), int))
    assert np.array_equal(o1[np.lexsort(o1.T[::-1])], o2[np.lexsort(o2.T[::-1])])
    assert SpatialComplex(c3, device="cpu").operator_mode != "serial_section_dec_3d"

    a8, b8, c8 = np.meshgrid(np.arange(6.0), np.arange(8.0), np.arange(8.0))
    g688 = np.column_stack([a8.ravel(), b8.ravel(), c8.ravel()])
    g688[0, 1] += 0.35
    g688[1, 2] -= 0.15
    z12 = g688[:, 1:] - g688[:, 1:].mean(axis=0)
    w12, V12 = np.linalg.eigh(z12.T @ z12)
    g688[:, 1:] = z12 @ (V12 / np.sqrt(w12)) @ V12.T * np.sqrt(len(z12)) * 2.5
    o8, *_ = _own_frame(g688, np.zeros(len(g688), dtype=int))
    o8r, *_ = _own_frame(100.0 * (g688 @ Q.T) + np.array([5.0, -7.0, 9.0]), np.zeros(len(g688), dtype=int))
    assert np.array_equal(o8, o8r)
