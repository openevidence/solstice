"""Comprehensive unit, multi-physics invariant, and adversarial null-calibration tests for SOLSTICE."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import pytest
from sklearn.metrics import adjusted_rand_score

from solstice import SOLSTICE, SpatialComplex
from solstice.consensus import Neighbourhood
from solstice.domains import DomainModel
from solstice.geometry import _void_pruned_knn_nd

try:
    import torch
    _HAS_CUDA = torch.cuda.is_available()
except Exception:
    torch = None
    _HAS_CUDA = False


def _jittered_grid(nx, ny, spacing, rng, jitter=0.25):
    xs = (np.arange(nx) + 0.5) * spacing
    ys = (np.arange(ny) + 0.5) * spacing
    gx, gy = np.meshgrid(xs, ys)
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    coords += rng.uniform(-jitter * spacing, jitter * spacing, size=coords.shape)
    return coords.astype(np.float32)


def test_salt_and_pepper_domains_and_scale_rotation_invariance():
    rng = np.random.default_rng(42)
    coords = _jittered_grid(50, 48, 10.0, rng)
    N, G = len(coords), 90
    layers = np.clip((coords[:, 1] // 80.0).astype(int), 0, 5)
    mix = np.array([
        [0.05, 0.05, 0.25, 0.45, 0.20],
        [0.55, 0.10, 0.15, 0.10, 0.10],
        [0.12, 0.58, 0.14, 0.08, 0.08],
        [0.42, 0.35, 0.08, 0.08, 0.07],
        [0.08, 0.20, 0.48, 0.14, 0.10],
        [0.15, 0.10, 0.10, 0.25, 0.40],
    ])
    ct = np.array([rng.choice(5, p=mix[l]) for l in layers])
    W_ct = rng.normal(0.0, 0.15, size=(5, G))
    for c in range(5):
        W_ct[c, c * 15:(c + 1) * 15] += 2.4
    W_lay = np.zeros((6, G))
    for l in range(6):
        W_lay[l, 75 + l * 2:75 + (l + 1) * 2] = 0.7
    X = np.maximum(0.0, W_ct[ct] + W_lay[layers] + rng.normal(0, 0.7, size=(N, G))).astype(np.float32)

    model = SOLSTICE(device="cpu", seed=0)
    res = model.fit(X, coords, n_domains=6)
    ari = adjusted_rand_score(layers, res.domains)
    assert ari >= 0.75, f"Expected salt-and-pepper ARI >= 0.75, got {ari:.4f}"

    th = np.deg2rad(37.0)
    Rmat = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float32)
    res_rot = model.transform(X, (coords @ Rmat.T) * 1000.0)
    assert adjusted_rand_score(res.domains, res_rot.domains) >= 0.98


def test_auto_domain_count_selection_silhouette():
    for N, K_true in [(6000, 2), (6000, 4), (20000, 4), (6000, 6)]:
        rng = np.random.default_rng(1)
        side = np.sqrt(N) * 10.0
        coords = rng.uniform(0.0, side, size=(N, 2)).astype(np.float32)
        if K_true == 2:
            dom = (coords[:, 0] > 0.5 * side).astype(int)
        elif K_true == 4:
            dom = ((coords[:, 0] > 0.5 * side).astype(int) * 2 + (coords[:, 1] > 0.5 * side).astype(int))
        else:
            dom = np.clip((coords[:, 0] // (side / 3.0)).astype(int), 0, 2) * 2 + (coords[:, 1] > 0.5 * side).astype(int)
        G = max(32, K_true * 6)
        X = rng.normal(0.0, 0.8, size=(N, G)).astype(np.float32)
        for d in range(K_true):
            X[dom == d, d * (G // K_true):(d + 1) * (G // K_true)] += 2.0
        res = SOLSTICE(device="cpu", seed=0).fit(X, coords, n_domains=None)
        assert res.n_domains == K_true, f"N={N}, K_true={K_true}: got K={res.n_domains}"
        assert adjusted_rand_score(dom, res.domains) >= 0.95


def test_sparse_dense_spatial_weight_exact_parity():
    rng = np.random.default_rng(13)
    x = rng.beta(0.7, 1.3, size=600) * 500.0
    y = rng.uniform(0.0, 500.0, size=600)
    coords = np.column_stack([x, y])
    X_d = np.maximum(0.0, rng.normal(0.5, 1.2, size=(600, 40)))
    X_d[X_d < 0.8] = 0.0
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dm = DomainModel(seed=0)
    _, kd, wd = dm._compute_spatial_gene_weights(dec, X_d)
    _, ks, ws = dm._compute_spatial_gene_weights(dec, sp.csr_matrix(X_d))
    assert np.array_equal(kd, ks)
    assert float(np.max(np.abs(wd - ws))) < 1e-10


def test_neumann_lumen_no_tunneling():
    rng = np.random.default_rng(7)
    raw = _jittered_grid(44, 26, 10.0, rng, jitter=0.2)
    in_lumen = (raw[:, 0] > 105.0) & (raw[:, 1] > 110.0) & (raw[:, 1] < 138.0)
    coords = raw[~in_lumen]
    dec = SpatialComplex(coords, device="cpu", seed=0)
    upper = (coords[:, 0] > 130.0) & (coords[:, 1] >= 138.0)
    lower = (coords[:, 0] > 130.0) & (coords[:, 1] <= 110.0)
    sender = (coords[:, 0] >= 250.0) & (coords[:, 0] <= 380.0) & upper
    u = dec.solve_resolvent(sender.astype(np.float64), lam=5.0 * dec.h0)
    spill = float(np.mean(u[lower]) / max(np.mean(u[upper]), 1e-8))
    assert spill < 0.01


def test_svg_sparse_poisson_null_calibration_and_focal_periodic_power():
    rng = np.random.default_rng(11)
    coords = _jittered_grid(60, 60, 10.0, rng, jitter=0.22)
    N = len(coords)
    # 3 focal + 3 periodic + 100 ultra-sparse Poisson(0.02) null genes + 30 dense null genes!
    X_dense = rng.normal(0.0, 1.0, size=(N, 36))
    tls = np.argsort(np.hypot(coords[:, 0] - 300.0, coords[:, 1] - 300.0))[:35]
    X_dense[tls, 0:3] += 3.5
    for g, ang in enumerate([0.0, np.pi / 4, np.pi / 3], start=3):
        proj = coords[:, 0] * np.cos(ang) + coords[:, 1] * np.sin(ang)
        X_dense[:, g] += 0.7 * np.sin(2.0 * np.pi * proj / 50.0)
    X_dense = np.maximum(0.0, X_dense + 2.0)
    X_pois = rng.poisson(0.02, size=(N, 100)).astype(np.float64)
    X = np.hstack([X_dense, X_pois]).astype(np.float32)

    svg = SOLSTICE(device="cpu", seed=0).find_svgs(X, coords=coords)
    assert np.mean(svg.qvals[:3] < 0.05) == 1.0, "Focal hotspot SVGs missed"
    assert np.mean(svg.qvals[3:6] < 0.05) == 1.0, "Periodic striated SVGs missed"
    assert float(np.mean(svg.qvals[6:] < 0.05)) <= 0.03, f"Sparse/dense SVG null inflated: {np.sum(svg.qvals[6:] < 0.05)}/{len(svg.qvals)-6}"


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA not available")
def test_cpu_cuda_parity_and_gpu_row_order_invariance():
    rng = np.random.default_rng(123)
    coords = _jittered_grid(40, 40, 10.0, rng)
    N = len(coords)
    f = rng.normal(0.0, 1.0, size=(N, 6))
    dec_cpu = SpatialComplex(coords, device="cpu", seed=0)
    dec_gpu = SpatialComplex(coords, device="cuda", seed=0)
    u_cpu = dec_cpu.solve_resolvent(f, lam=3.0 * dec_cpu.h0)
    u_gpu = dec_gpu.solve_resolvent(f, lam=3.0 * dec_gpu.h0)
    assert float(np.max(np.abs(u_cpu - u_gpu))) < 5e-3

    # Verify large-N GPU tiled builder is strictly row-order invariant AND matches CPU edge count!
    perm = rng.permutation(N)
    e_g1, _, s0_g1, s1_g1, _, _ = _void_pruned_knn_nd(coords.astype(np.float64), dec_cpu.h0, 1.8 * dec_cpu.h0, device="cuda")
    e_g2, _, _, _, _, _ = _void_pruned_knn_nd(coords[perm].astype(np.float64), dec_cpu.h0, 1.8 * dec_cpu.h0, device="cuda")
    e_c1, _, s0_c1, s1_c1, _, _ = _void_pruned_knn_nd(coords.astype(np.float64), dec_cpu.h0, 1.8 * dec_cpu.h0, device="cpu")
    assert len(e_g1) == len(e_g2), f"GPU tiled edges depend on row order: {len(e_g1)} vs {len(e_g2)}"
    assert abs(len(e_g1) - len(e_c1)) <= 2, f"GPU vs CPU tiled edge mismatch: {len(e_g1)} vs {len(e_c1)}"
    assert abs(float(np.sum(s0_g1)) - float(np.sum(s0_c1))) / float(np.sum(s0_c1)) < 0.02


def test_anndata_roundtrip_and_validation():
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(5)
    coords = _jittered_grid(25, 25, 10.0, rng)
    N, G = len(coords), 40
    X = np.maximum(0.0, rng.normal(1.5, 0.6, size=(N, G))).astype(np.float32)
    X[coords[:, 1] > 125.0, :15] += 2.5
    adata = ad.AnnData(X=sp.csr_matrix(X))
    adata.obsm["spatial"] = coords
    adata.var_names = [f"G{i}" for i in range(G)]

    m = SOLSTICE(device="cpu", seed=0)
    m.fit_anndata(adata, n_domains=2, run_svgs=True, lr_pairs=[("G0", "G1", ["G2"])])
    assert "solstice_domain" in adata.obs
    assert "X_solstice" in adata.obsm
    assert "solstice_svg_qval" in adata.var
    assert "solstice_ccc" in adata.uns

    res2 = m.transform_anndata(adata.copy())
    assert len(res2.domains) == N

    # Validation guard: G=1 raises clean ValueError
    with pytest.raises(ValueError):
        SOLSTICE(device="cpu").fit(X[:, :1], coords)


def test_native_3d_delaunay_cavity_no_flux_domains_and_svgs():
    """Verify native 3D tetrahedral DEC (zero 2D projection): 3D spherical shells + 3D cavity no-flux + 3D SVGs."""
    rng = np.random.default_rng(77)
    # 3D U-shaped / layered volume with an empty horizontal 3D cleft between z=40 and z=70 for x > 30!
    xs = np.linspace(0.0, 100.0, 12)
    ys = np.linspace(0.0, 100.0, 12)
    zs = np.linspace(0.0, 100.0, 12)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    raw = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    raw += rng.uniform(-1.5, 1.5, size=raw.shape)
    in_cleft = (raw[:, 0] > 32.0) & (raw[:, 2] > 38.0) & (raw[:, 2] < 66.0)
    coords3d = raw[~in_cleft].astype(np.float64)
    N = len(coords3d)

    dec3 = SpatialComplex(coords3d, device="cpu", seed=0)
    assert dec3.ndim == 3
    assert dec3.operator_mode == "delaunay_dec_3d"

    # 1. Exact 3D Neumann no-flux across empty 3D cleft
    upper = (coords3d[:, 0] > 50.0) & (coords3d[:, 2] >= 66.0)
    lower = (coords3d[:, 0] > 50.0) & (coords3d[:, 2] <= 38.0)
    sender = (coords3d[:, 0] > 65.0) & upper
    u3 = dec3.solve_resolvent(sender.astype(np.float64), lam=3.0 * dec3.h0)
    spill_3d = float(np.mean(u3[lower]) / max(np.mean(u3[upper]), 1e-8))
    assert spill_3d < 0.02, f"Expected 3D cavity no-flux spillover < 0.02, got {spill_3d:.4f}"

    # 2. Native 3D domains along Z-axis (impossible if z were projected out!)
    z_dom = (coords3d[:, 2] >= 52.0).astype(int)
    X3 = rng.normal(0.0, 0.7, size=(N, 36)).astype(np.float32)
    X3[z_dom == 0, :12] += 2.2
    X3[z_dom == 1, 12:24] += 2.2
    # Add 2 focal 3D hotspot SVGs + 10 sparse Poisson(0.05) nulls
    d3_ctr = np.linalg.norm(coords3d - np.array([15.0, 50.0, 50.0]), axis=1)
    X3[np.argsort(d3_ctr)[:20], 24:26] += 4.0
    X3 = np.hstack([np.maximum(0.0, X3 + 1.5), rng.poisson(0.05, size=(N, 20)).astype(np.float32)])

    m3 = SOLSTICE(device="cpu", seed=0)
    r3 = m3.fit(X3, coords3d, n_domains=2)
    assert adjusted_rand_score(z_dom, r3.domains) >= 0.95, "Failed to separate 3D z-layers natively!"

    # 3. Native 3D calibrated SVGs (detects z-layers & 3D focal hotspot, 0 false calls on sparse nulls!)
    svg3 = m3.find_svgs(X3, coords=coords3d)
    assert np.mean(svg3.qvals[:24] < 0.05) == 1.0
    assert np.mean(svg3.qvals[24:26] < 0.05) == 1.0
    assert float(np.mean(svg3.qvals[36:] < 0.05)) <= 0.05


def test_gpu_row_order_invariance_helper_import():
    # Ensure _void_pruned_knn_nd symbol is exposed cleanly alongside SpatialComplex
    from solstice.geometry import _void_pruned_knn_nd
    assert callable(_void_pruned_knn_nd)


def test_large_sparse_matrix_free_svd():
    """Regression test: sparse input with N * G_sp > 1.2e8 uses matrix-free HMT SVD without crashing or densifying."""
    rng = np.random.default_rng(31)
    N, G = 5000, 26000  # 5000 * 26000 = 1.3e8 > 1.2e8 threshold!
    coords = rng.uniform(0.0, 500.0, size=(N, 2)).astype(np.float32)
    dom = (coords[:, 0] > 250.0).astype(int)
    # Build ultra-sparse CSR matrix (density ~0.002 -> ~260k nnz, tiny RAM, >1.2e8 N*G!)
    nnz_per_row = 50
    rows = np.repeat(np.arange(N, dtype=np.int32), nnz_per_row)
    cols = rng.integers(0, G, size=N * nnz_per_row, dtype=np.int32)
    vals = rng.exponential(1.0, size=N * nnz_per_row).astype(np.float32)
    # Inject strong domain signal on first 200 genes
    rows_sig = np.repeat(np.arange(N, dtype=np.int32), 20)
    cols_sig = np.where(np.repeat(dom, 20) == 0, rng.integers(0, 100, size=N * 20), rng.integers(100, 200, size=N * 20)).astype(np.int32)
    vals_sig = np.full(N * 20, 3.0, dtype=np.float32)
    X_sp = sp.csr_matrix(
        (np.concatenate([vals, vals_sig]), (np.concatenate([rows, rows_sig]), np.concatenate([cols, cols_sig]))),
        shape=(N, G),
    )
    dec = SpatialComplex(coords, device="cpu", seed=0)
    res = DomainModel(seed=0).fit(dec, X_sp, n_domains=2)
    assert np.all(np.isfinite(res.embedding_h1)) and res.embedding_h1.shape[0] == N
    assert adjusted_rand_score(dom, res.domains) > 0.95


def test_smooth_continuity_and_persisted_norm():
    """Verify smooth kurtosis-regularized GMM, persisted AnnData normalization, smooth gene shrinkage, and relative flat-3D guard."""
    rng = np.random.default_rng(88)
    coords = _jittered_grid(36, 36, 10.0, rng)
    N, G = len(coords), 48
    dom = ((coords[:, 0] > 180.0).astype(int) * 2 + (coords[:, 1] > 180.0).astype(int))
    X = np.zeros((N, G), dtype=np.float32)
    for d in range(4):
        idx_d = np.where(dom == d)[0]
        mask_expr = rng.random((len(idx_d), 12)) < 0.05
        X[np.ix_(idx_d, np.arange(d * 12, (d + 1) * 12))] = mask_expr * rng.exponential(4.0, size=mask_expr.shape)
    m = SOLSTICE(device="cpu", seed=0)
    r = m.fit(X, coords, n_domains=4)
    assert np.all((r.confidence > 0.0) & (r.confidence <= 1.0)), "confidence is a share of the maps"
    r_tr = m.transform(X, coords)
    assert np.array_equal(r.domains, r_tr.domains), "Zero-drift transform failed"

    # Verify fit_anndata persists normalization state onto transform_anndata (never re-guesses)
    ad = pytest.importorskip("anndata")
    X_int = rng.poisson(2.0, size=(N, 30)).astype(np.float32)
    X_int[dom == 0, :8] += 40.0
    a_fit = ad.AnnData(X=X_int.copy()); a_fit.obsm["spatial"] = coords.copy()
    X_new_low = rng.poisson(1.0, size=(N, 30)).astype(np.float32)
    a_new = ad.AnnData(X=X_new_low.copy()); a_new.obsm["spatial"] = coords.copy()
    m_ad = SOLSTICE(device="cpu", seed=0)
    m_ad.fit_anndata(a_fit, n_domains=4, run_svgs=False)
    assert m_ad._anndata_normalized_ is True
    m_ad.transform_anndata(a_new)
    assert "solstice_domain" in a_new.obs

    # Relative flat-3D guard: z-noise 1e-7 on 3600-unit xy slide collapses cleanly to 2D
    c3_flat = np.column_stack([coords * 10.0, rng.normal(0.0, 1e-7, size=N)])
    dec_flat = SpatialComplex(c3_flat, device="cpu", seed=0)
    assert dec_flat.ndim == 2 and dec_flat.operator_mode == "delaunay_dec_2d"


def test_spatial_null_returns_k1_and_tiny_query_transform():
    """Verify pure spatial coordinate null returns K=1 (zero hallucination) and N_new=1..3 transform() works gracefully."""
    rng = np.random.default_rng(77)
    coords = _jittered_grid(35, 35, 10.0, rng)
    N, G = len(coords), 40
    X_null = rng.normal(0.0, 1.0, size=(N, G)).astype(np.float32)
    m_null = SOLSTICE(device="cpu", seed=0)
    r_null = m_null.fit(X_null, coords, n_domains=None)
    assert r_null.n_domains == 1 and len(np.unique(r_null.domains)) == 1

    dom = ((coords[:, 0] > 175.0).astype(int) * 2 + (coords[:, 1] > 175.0).astype(int))
    X_str = rng.normal(0.0, 0.7, size=(N, G)).astype(np.float32)
    for d in range(4):
        X_str[dom == d, d * 8:(d + 1) * 8] += 2.5
    m_str = SOLSTICE(device="cpu", seed=0)
    r_str = m_str.fit(X_str, coords, n_domains=None)
    assert r_str.n_domains == 4
    for n_q in (1, 2, 3):
        r_q = m_str.transform(X_str[:n_q], coords[:n_q])
        assert len(r_q.domains) == n_q


def test_tilted_coplanar_3d_section_projects_isometrically_to_2d():
    """A rotated coplanar 3D tissue slice collapses isometrically to 2D instead of zeroing G0."""
    from solstice.geometry import SpatialComplex
    from solstice.svg import find_svgs

    rng = np.random.default_rng(0)
    xy = _jittered_grid(30, 30, 10.0, rng)
    X = rng.normal(0.0, 1.0, size=(len(xy), 30)).astype(np.float64)
    theta = np.deg2rad(30.0)
    rot = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(theta), -np.sin(theta)], [0.0, np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    coords_tilted = np.column_stack([xy, np.full(len(xy), 5.0)]) @ rot.T

    dec_2d = SpatialComplex(xy, device="cpu", seed=0)
    dec_tilted = SpatialComplex(coords_tilted, device="cpu", seed=0)
    assert dec_tilted.ndim == 2
    assert dec_tilted.G0.nnz == dec_2d.G0.nnz and dec_tilted.G0.nnz > 0
    g0_diff = dec_tilted.G0 - dec_2d.G0
    assert (0.0 if g0_diff.nnz == 0 else float(np.abs(g0_diff.data).max())) < 1e-10
    assert np.allclose(dec_tilted.star0, dec_2d.star0, rtol=1e-10, atol=1e-10)
    assert np.isclose(dec_tilted.h0, dec_2d.h0, rtol=1e-10)

    tab_tilted = find_svgs(dec_tilted, X, seed=0).table
    assert int((tab_tilted["q_val"] < 0.05).sum()) == 0

    coords_3d = rng.uniform(0.0, 100.0, size=(200, 3))
    dec_3d = SpatialComplex(coords_3d, device="cpu", seed=0)
    assert dec_3d.ndim == 3 and dec_3d.G0.nnz > 0


def test_v060_amg_pcg_converges_across_long_scales_without_warning():
    """Verify multilevel aggregation AMG-PCG converges cleanly (0 warnings) up to lam = 64 h0."""
    import warnings
    rng = np.random.default_rng(101)
    coords = rng.uniform(0.0, 120.0, size=(12_000, 2))
    dec = SpatialComplex(coords, device="cpu", operator="knn_fv", seed=0)
    F = rng.normal(0.0, 1.0, size=(12_000, 3))
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        U16 = dec.solve_resolvent(F, 16.0 * dec.h0, tol=1e-4)
        U64 = dec.solve_resolvent(F, 64.0 * dec.h0, tol=1e-4)
    assert len(wrec) == 0, f"AMG-PCG emitted convergence warning: {[str(w.message) for w in wrec]}"
    assert np.all(np.isfinite(U16)) and np.all(np.isfinite(U64))


def test_v060_multisample_overlapping_slides_and_batch_centering():
    """Verify samples= isolates overlapping slides (0 cross-sample edges) and removes donor batch shift."""
    rng = np.random.default_rng(102)
    c_a = _jittered_grid(20, 20, 10.0, rng)
    c_b = _jittered_grid(20, 20, 10.0, rng)  # exact overlapping (0,0) frame!
    coords = np.vstack([c_a, c_b])
    samples = np.array(["donor_A"] * len(c_a) + ["donor_B"] * len(c_b))
    dec = SpatialComplex(coords, samples=samples, device="cpu", seed=0)
    assert dec.n_samples == 2
    cross = int(np.sum(dec.sample_codes[dec.edges[:, 0]] != dec.sample_codes[dec.edges[:, 1]]))
    assert cross == 0, f"Overlapping slides leaked {cross} cross-sample edges!"

    # Plant identical left/right anatomical domains + huge donor batch offset (+5.0 on donor_B!)
    y_true = (coords[:, 0] > 100.0).astype(int)
    X = rng.normal(0.0, 0.5, size=(len(coords), 20))
    X[y_true == 1, :5] += 2.5
    X[samples == "donor_B", :] += 5.0
    m = SOLSTICE(device="cpu", seed=0)
    res = m.fit(X, coords, n_domains=2, samples=samples)
    ari = adjusted_rand_score(y_true, res.domains)
    assert ari > 0.90, f"Donor batch shift corrupted multi-sample domains: ARI={ari:.3f}"


def test_v060_anisotropic_serial_section_3d_prism_coupling():
    """Verify stacked 3D serial sections (z-gap >> xy spacing) connect across adjacent slices with accurate volume."""
    rng = np.random.default_rng(103)
    slices = []
    for k in range(4):
        xy = _jittered_grid(15, 15, 10.0, rng)
        slices.append(np.column_stack([xy, np.full(len(xy), k * 100.0)]))
    coords = np.vstack(slices)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    assert dec.operator_mode == "serial_section_dec_3d"
    cross = int(np.sum(np.abs(coords[dec.edges[:, 0], 2] - coords[dec.edges[:, 1], 2]) > 50.0))
    assert cross >= 400, f"Expected strong inter-slice prism coupling, got {cross} edges"
    # True slab volume ~ 140 * 140 * 400 = 7.84e6
    assert 3e6 < dec.area < 1.5e7, f"Unexpected serial-section volume: {dec.area:.2e}"


def test_v060_stripes_of_two_umi_per_bin_are_recovered():
    """Bins of 2 UMI say nothing one by one; the wide maps recover stripes of 15 bins."""
    rng = np.random.default_rng(104)
    gx, gy = np.meshgrid(np.arange(60, dtype=float), np.arange(60, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    true_st = (coords[:, 0] // 15).astype(int)
    lam = np.full((len(coords), 400), 2.5 / 400.0)
    for k in range(4):
        lam[true_st == k, k * 8 : (k + 1) * 8] *= 10.0
    X = sp.csr_matrix(rng.poisson(lam).astype(np.float64))
    m = SOLSTICE(device="cpu", seed=0)
    res = m.fit(X, coords, n_domains=4)
    ari = adjusted_rand_score(true_st, res.domains)
    assert ari > 0.65, f"Low-UMI sub-cellular stripes failed: ARI={ari:.3f}"


def test_v060_raw_integer_counts_detector_across_flagship_assays():
    """Verify _is_raw_integer_counts detects low-max Xenium-5K/Visium-HD counts while rejecting log1p and binary."""
    from solstice.anndata_io import _is_raw_integer_counts
    rng = np.random.default_rng(105)
    assert _is_raw_integer_counts(sp.csr_matrix(rng.poisson(0.15, size=(500, 100)).clip(0, 6).astype(np.float32))) is True
    assert _is_raw_integer_counts(sp.csr_matrix(rng.poisson(0.02, size=(500, 100)).clip(0, 2).astype(np.float32))) is True
    assert _is_raw_integer_counts(np.log1p(rng.poisson(2.0, size=(200, 50)).astype(np.float64))) is False
    assert _is_raw_integer_counts(rng.integers(0, 2, size=(200, 50)).astype(np.float32)) is False


def test_v060_welch_nyquist_grid_preserves_full_resolution_and_hermitian_dof():
    """Verify NyquistGrid activates Welch tiling above max_dim while preserving dx=0.5*h0 and exact rfftn DOF."""
    from solstice.geometry import NyquistGrid
    rng = np.random.default_rng(106)
    coords = rng.uniform(0.0, 400.0, size=(5000, 2))
    ng = NyquistGrid(coords, h0=0.5, L_omega=565.0, max_dim=256)
    assert ng.use_welch is True
    assert abs(ng.dx - 0.25) < 1e-9
    # Exact DOF conservation: 2*(unique - real) + real == prod(shape)
    dof = 2 * int(np.sum(ng.unique_mask & (~ng.real_mask))) + int(np.sum(ng.real_mask))
    assert dof == int(np.prod(ng.shape))
    P = ng.power_spectrum_1d(rng.normal(0.0, 1.0, size=5000))
    assert P.shape == ng.k2.shape and np.all(np.isfinite(P))


def test_v060_uncapped_auto_k_resolves_k16_and_keeps_null_k1():
    """Verify self-extending uncapped auto-K resolves K > 12 spatial grids while returning K=1 on shuffled nulls."""
    rng = np.random.default_rng(108)
    gx, gy = np.meshgrid(np.arange(64, dtype=float), np.arange(64, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    true_k16 = (coords[:, 0] // 16).astype(int) * 4 + (coords[:, 1] // 16).astype(int)
    X = rng.normal(0.0, 0.35, size=(len(coords), 32))
    for k in range(16):
        X[true_k16 == k, 2 * k : 2 * k + 2] += 4.5
    m = SOLSTICE(device="cpu", seed=0)
    res = m.fit(X, coords, n_domains=None)
    assert res.n_domains >= 13, f"Uncapped auto-K failed to extend past 12: got K={res.n_domains}"
    assert adjusted_rand_score(true_k16, res.domains) > 0.85
    res_null = m.fit(X[rng.permutation(len(coords))], coords, n_domains=None)
    assert res_null.n_domains == 1, f"Shuffled null returned K={res_null.n_domains} != 1"


def test_v060_serial_section_3d_exact_h0_no_lattice_false_positive_and_over_64_slices():
    """Verify M2 & M3: isotropic 3D lattice is NOT misclassified, aligned serial slices keep exact h0==lams[0], and >64 slices work without cap."""
    # 1. Isotropic 8x8x8 3D lattice (dx=dy=dz=10) must NOT trigger serial_section_dec_3d!
    gx, gy, gz = np.meshgrid(np.arange(8) * 10.0, np.arange(8) * 10.0, np.arange(8) * 10.0)
    c_iso = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    dec_iso = SpatialComplex(c_iso, device="cpu", seed=0)
    assert dec_iso.operator_mode == "delaunay_dec_3d", f"Isotropic lattice misclassified as {dec_iso.operator_mode}"
    assert abs(dec_iso.h0 - 10.0) < 1e-6

    # 2. Aligned 6-slice serial stack (dx=dy=10, dz=100) must keep exact h0 == 10.0 == dec.lams[0]!
    gx2, gy2 = np.meshgrid(np.arange(10) * 10.0, np.arange(10) * 10.0)
    xy = np.column_stack([gx2.ravel(), gy2.ravel()])
    c_aln = np.vstack([np.column_stack([xy, np.full(len(xy), k * 100.0)]) for k in range(6)])
    dec_aln = SpatialComplex(c_aln, device="cpu", seed=0)
    assert dec_aln.operator_mode == "serial_section_dec_3d"
    assert abs(dec_aln.h0 - 10.0) < 1e-6 and abs(dec_aln.h0 - dec_aln.lams[0]) < 1e-6

    # 3. 66 serial sections (> 64!) must still use serial_section_dec_3d with strong inter-slice coupling (zero 64-plane cap!)
    gx3, gy3 = np.meshgrid(np.arange(4) * 10.0, np.arange(4) * 10.0)
    xy3 = np.column_stack([gx3.ravel(), gy3.ravel()])
    c_66 = np.vstack([np.column_stack([xy3, np.full(len(xy3), k * 100.0)]) for k in range(66)])
    dec_66 = SpatialComplex(c_66, device="cpu", seed=0)
    assert dec_66.operator_mode == "serial_section_dec_3d"
    cross66 = int(np.sum(np.abs(c_66[dec_66.edges[:, 0], 2] - c_66[dec_66.edges[:, 1], 2]) > 50.0))
    assert cross66 >= 1000


def test_multi_sample_domain_transform_matches_fit_under_batch_shift():
    """Verify transform() centers per sample iff samples_new is passed, keeping crops in the reference frame."""
    rng = np.random.default_rng(3)
    gx, gy = np.meshgrid(np.arange(40) * 10.0, np.arange(40) * 10.0)
    c0 = np.column_stack([gx.ravel(), gy.ravel()])
    coords = np.vstack([c0, c0])
    samples = np.array(["s0"] * len(c0) + ["s1"] * len(c0))
    dom_true = np.concatenate([(c0[:, 0] > 195.0).astype(int), (c0[:, 0] > 195.0).astype(int)])

    X = rng.normal(0.0, 0.5, size=(len(coords), 40))
    X[dom_true == 0, :10] += 1.5
    X[dom_true == 1, 10:20] += 1.5
    X[len(c0):, :10] += 3.0
    X[len(c0):, 10:20] -= 3.0

    model = SOLSTICE(device="cpu", seed=0)
    res_fit = model.fit(X, coords, n_domains=2, samples=samples)
    assert adjusted_rand_score(dom_true, res_fit.domains) > 0.95

    # 1. Multi-sample round-trip (dense and CSR) with samples_new passed.
    res_dense = model.transform(X, coords, samples_new=samples)
    assert np.mean(res_fit.domains == res_dense.domains) == 1.0
    assert np.allclose(res_fit.embedding_h1, res_dense.embedding_h1, atol=1e-12)

    res_csr = model.transform(sp.csr_matrix(X), coords, samples_new=samples)
    assert np.mean(res_fit.domains == res_csr.domains) == 1.0
    assert np.allclose(res_fit.embedding_h1, res_csr.embedding_h1, atol=1e-12)

    # 2. Single batch-shifted slide with samples_new explicitly opts into centering.
    res_single = model.transform(X[len(c0):], c0, samples_new=np.full(len(c0), "s1"))
    assert adjusted_rand_score(res_fit.domains[len(c0):], res_single.domains) > 0.99

    # 3. Single-domain crop in the reference frame with samples_new=None is not re-centered/shattered.
    crop_idx = np.where(c0[:, 0] < 100.0)[0]
    X_crop_ref = X[crop_idx].copy()
    X_crop_ref[:, :10] += 1.5
    X_crop_ref[:, 10:20] -= 1.5
    res_crop = model.transform(X_crop_ref, c0[crop_idx])
    assert np.mean(res_crop.domains == res_fit.domains[crop_idx]) > 0.98

    # 4. Single-slide model projecting a batch-shifted query slide with samples_new.
    m_one = SOLSTICE(device="cpu", seed=0)
    r_one = m_one.fit(X[:len(c0)], c0, n_domains=2)
    r_one_shifted = m_one.transform(X[len(c0):], c0, samples_new=np.full(len(c0), "s1"), center_samples=True)
    assert adjusted_rand_score(r_one.domains, r_one_shifted.domains) > 0.99


def test_welch_nyquist_grid_thresholds_full_tile_count_not_per_quadrant():
    """Verify Welch tiling counts cells across all 4 disjoint quadrants before >=64 filtering and recovers periodic peaks."""
    from solstice.geometry import NyquistGrid

    rng = np.random.default_rng(507)
    # Wide 2650x2650 slide with h0=10 -> dx=5, dims>512 -> use_welch=True (tile_d=256 => 1280x1280 tile, 640x640 quadrant).
    # With N=700, interior tiles hold ~160 cells (>=64) while each 640x640 quadrant holds ~40 cells (<64).
    coords = rng.uniform(0.0, 2650.0, size=(700, 2))
    ng = NyquistGrid(coords, h0=10.0, L_omega=3748.0, max_dim=512)
    assert ng.use_welch is True
    assert len(ng._welch_tiles) > 0, "Welch tiling dropped all tiles with >=64 cells due to per-quadrant filtering"
    u_glob = (coords - coords.min(axis=0, keepdims=True)) / ng.dx
    for c_ids, _, _ in ng._welch_tiles:
        assert len(c_ids) >= 64
        span_u = np.ptp(u_glob[c_ids], axis=0)
        assert np.all(span_u <= ng.shape[0]), f"Merged Welch tile exceeded tile_d bounds: {span_u}"
    wave = np.sin(2.0 * np.pi * coords[:, 0] / 80.0)
    P_wave = ng.power_spectrum_1d(wave)
    assert float(np.max(P_wave)) > 20.0 * float(np.median(P_wave))


def test_multisample_svg_per_sample_standardization_and_rin_null_calibration():
    """Verify multi-sample find_svgs calibrates heterogeneous depth/variance/sparse-donor nulls and keeps donor-specific power."""
    from solstice.svg import find_svgs

    rng = np.random.default_rng(2026)
    cs = [_jittered_grid(25, 25, 10.0, rng, jitter=0.22) for _ in range(4)]
    coords = np.vstack(cs)
    samples = np.concatenate([[f"d{i}"] * len(cs[i]) for i in range(4)])
    dec = SpatialComplex(coords, samples=samples, device="cpu", seed=0)

    # 1. Heterogeneous-depth & sparse-donor Poisson spatial null (zero spatial signal)
    X_pois = np.vstack([
        np.log1p(rng.poisson(0.01, size=(len(cs[0]), 80)).astype(np.float64)),
        np.log1p(rng.poisson(0.3, size=(len(cs[1]), 80)).astype(np.float64)),
        np.log1p(rng.poisson(0.3, size=(len(cs[2]), 80)).astype(np.float64)),
        np.log1p(rng.poisson(3.0, size=(len(cs[3]), 80)).astype(np.float64)),
    ])
    res_pois = find_svgs(dec, X_pois, seed=0)
    assert np.all(np.isfinite(res_pois.pvals))
    assert int(np.sum(res_pois.qvals < 0.05)) <= 1, f"Multi-sample heterogeneous Poisson null inflated: {int(np.sum(res_pois.qvals < 0.05))}/80"

    # 2. Heteroscedastic Gaussian spatial null + planted multi-sample broad/focal/periodic SVGs
    # Pooled across 5 independent draws (45 true SVGs + 355 null genes; binomial 99% bound at <= 3.0% = 10/355)
    n_true_hits = 0
    n_null_hits = 0
    for rep in range(5):
        rng_m = np.random.default_rng(2026 + rep)
        X_mix = np.vstack([
            rng_m.normal(0.0, 0.5, size=(len(cs[0]), 80)),
            rng_m.normal(0.0, 0.5, size=(len(cs[1]), 80)),
            rng_m.normal(0.0, 0.5, size=(len(cs[2]), 80)),
            rng_m.normal(0.0, 2.0, size=(len(cs[3]), 80)),
        ])
        for i in range(4):
            idx = np.where(samples == f"d{i}")[0]
            cx, cy = coords[idx, 0], coords[idx, 1]
            sc_i = 2.0 if i == 3 else 0.5
            X_mix[idx, 0:3] += (sc_i * 1.0 * np.sin(np.pi * cx / 250.0))[:, None]
            hot = np.argsort(np.hypot(cx - 125.0, cy - 125.0))[:20]
            X_mix[idx[hot], 3:6] += sc_i * 2.5
            X_mix[idx, 6:9] += (sc_i * 0.8 * np.sin(2.0 * np.pi * cx / 50.0))[:, None]
        res_mix = find_svgs(dec, X_mix, seed=0)
        n_true_hits += int(np.sum(res_mix.qvals[:9] < 0.05))
        n_null_hits += int(np.sum(res_mix.qvals[9:] < 0.05))
    assert n_true_hits == 45, f"Missed multi-sample SVGs across 5 draws: {n_true_hits}/45"
    assert n_null_hits <= 10, f"Multi-sample heteroscedastic null inflated across 5 draws: {n_null_hits}/355"

    # 3. Donor-specific broad + moderate periodic SVGs (expressed only in d0, all-zero in d1..d3)
    X_d0 = np.zeros((len(coords), 40), dtype=np.float64)
    idx0 = np.where(samples == "d0")[0]
    X_d0[idx0] = rng.normal(0.0, 1.0, size=(len(idx0), 40))
    X_d0[idx0, 0:3] += (0.8 * np.sin(np.pi * coords[idx0, 0] / 250.0))[:, None]
    X_d0[idx0, 3:9] += (0.38 * np.sin(2.0 * np.pi * coords[idx0, 0] / 40.0))[:, None]
    res_d0 = find_svgs(dec, X_d0, seed=0)
    assert int(np.sum(res_d0.qvals[:3] < 0.05)) == 3, f"Missed donor-specific broad SVGs: {res_d0.qvals[:3]}"
    assert int(np.sum(res_d0.qvals[3:9] < 0.05)) >= 5, f"Missed donor-specific periodic SVGs: {res_d0.qvals[3:9]}"
    assert float(np.max(res_d0.table["p_periodic_whittle"].values[3:9])) < 0.05
    assert int(np.sum(res_d0.qvals[9:] < 0.05)) <= 2


def test_v070_serial_section_conductance_scales_with_inverse_dz():
    """Verify serial-section 3D prism conductance floor scales dimensionally as h0^2 / dz_gap."""
    gx, gy = np.meshgrid(np.arange(6, dtype=float) * 10.0, np.arange(6, dtype=float) * 10.0)
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    c_100 = np.vstack([np.column_stack([xy, np.zeros(len(xy))]), np.column_stack([xy, np.full(len(xy), 1000.0)])])
    c_200 = np.vstack([np.column_stack([xy, np.zeros(len(xy))]), np.column_stack([xy, np.full(len(xy), 2000.0)])])
    d1 = SpatialComplex(c_100, device="cpu", seed=0)
    d2 = SpatialComplex(c_200, device="cpu", seed=0)
    assert d1.operator_mode == "serial_section_dec_3d" and d2.operator_mode == "serial_section_dec_3d"
    wz1 = float(np.median(d1.star1[np.abs(c_100[d1.edges[:, 0], 2] - c_100[d1.edges[:, 1], 2]) > 500.0]))
    wz2 = float(np.median(d2.star1[np.abs(c_200[d2.edges[:, 0], 2] - c_200[d2.edges[:, 1], 2]) > 500.0]))
    assert abs(wz1 / wz2 - 2.0) < 1e-5, f"Expected exact 2x conductance drop, got {wz1 / wz2:.4f}"


def test_v070_sparse_rin_parity_and_component_centering():
    """Verify exact sparse Blom RIN parity (incl. negatives & explicit zeros) and ker(K) component centering."""
    from scipy.sparse.csgraph import connected_components
    from scipy.stats import norm, rankdata
    from solstice.arrays import Arrays, Level
    from solstice.svg import _normal_scores

    rng = np.random.default_rng(704)
    arr = rng.choice([-3.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 2.0], size=(400, 6))
    r_sp = _normal_scores(sp.csc_matrix(arr))
    for j in range(6):
        rk = rankdata(arr[:, j])
        ri = norm.ppf((rk - 0.375) / 400.25)
        r_dn = (ri - ri.mean()) / ri.std()
        assert np.allclose(r_sp[:, j], r_dn, atol=1e-12)

    # Disconnected single isolated cell far from a cluster
    c_main = _jittered_grid(8, 8, 10.0, rng)
    coords = np.vstack([c_main, np.array([[5000.0, 5000.0]])])
    dec = SpatialComplex(coords, device="cpu", seed=0)
    n_cc, piece = connected_components(dec.G0, directed=False)
    assert n_cc >= 2
    Y = rng.normal(size=(len(coords), 3))
    Y[-1] = [100.0, -50.0, 25.0]
    Yc = Level(Arrays(False), dec, piece, piece, 1).centre(Y)
    assert np.allclose(Yc[-1], 0.0, atol=1e-12), f"Isolated node not zeroed: {Yc[-1]}"


def test_v070_streaming_welch_all_tiles_and_lso_bennett_outlier_invariance():
    """Verify NyquistGrid streams all >16 populated tiles and LSO-Bennett stays finite & outlier-resistant."""
    from solstice import find_svgs
    from solstice.geometry import NyquistGrid

    rng = np.random.default_rng(705)
    coords = rng.uniform(0.0, 500.0, size=(20_000, 2))
    ng = NyquistGrid(coords, h0=0.5, L_omega=707.0, max_dim=256)
    assert ng.use_welch is True
    assert len(ng._welch_tiles) > 16, f"Expected >16 streamed Welch tiles, got {len(ng._welch_tiles)}"
    P = ng.power_spectrum_1d(rng.normal(size=20_000))
    assert P.shape == ng.k2.shape and np.all(np.isfinite(P))

    # LSO-Bennett on a 40x40 grid with sparse 1%->15% hotspot + single-cell outlier=50
    c = _jittered_grid(40, 40, 10.0, rng)
    dec = SpatialComplex(c, device="cpu", seed=0)
    disc = np.linalg.norm(c - np.array([200.0, 200.0]), axis=1) <= 50.0
    rates = np.full((len(c), 12), 0.01)
    rates[disc, :4] = 0.25
    X = np.log1p(rng.poisson(rates).astype(float))
    X_out = X.copy()
    X_out[0, :4] = 50.0
    s1 = find_svgs(dec, sp.csr_matrix(X), seed=0, _allow_count_model=False).table
    s2 = find_svgs(dec, sp.csr_matrix(X_out), seed=0, _allow_count_model=False).table
    assert int((s1.p_focal_gkf.values[:4] < 0.05).sum()) >= 3
    assert int((s2.p_focal_gkf.values[:4] < 0.05).sum()) >= 3


def test_crossfit_spatial_null_gate_controls_highdim_and_preserves_weak_power():
    """Half of the cells predict the other half: no false structure for G >> N or shifted sections, and power on small grids, 1 UMI per bin and in 3D."""
    rng = np.random.default_rng(701)
    coords_z = _jittered_grid(20, 20, 10.0, rng)
    X_chk = rng.normal(0.0, 1.0, size=(len(coords_z), 40))

    # Sparse vs dense cv_pval_ parity
    X_sp_chk = X_chk.copy()
    X_sp_chk[X_sp_chk < 0.5] = 0.0
    md = SOLSTICE(device="cpu", seed=0)
    ms = SOLSTICE(device="cpu", seed=0)
    rd = md.fit(X_sp_chk, coords_z, n_domains=None)
    rs = ms.fit(sp.csr_matrix(X_sp_chk), coords_z, n_domains=None)
    assert rd.n_domains == rs.n_domains == 1
    assert abs(md.domain_model_.cv_pval_ - ms.domain_model_.cv_pval_) < 1e-12

    # 2. G >> N correlated sparse spatial null (N=250, G=4000): leaks strongly under full-sample CV, blocked by cross-fit
    gx, gy = np.meshgrid(np.arange(16) * 10.0, np.arange(16) * 10.0)
    c250 = np.column_stack([gx.ravel(), gy.ravel()])[:250]
    for s in range(4):
        r_s = np.random.default_rng(800 + s)
        f = r_s.normal(0.0, 1.0, size=(250, 3))
        L = r_s.normal(0.0, 0.7, size=(3, 4000))
        X_hd = np.maximum(0.0, f @ L + r_s.normal(0.0, 1.0, size=(250, 4000)))
        m_hd = SOLSTICE(device="cpu", seed=s)
        res_hd = m_hd.fit(sp.csr_matrix(X_hd), c250, n_domains=None)
        assert res_hd.n_domains == 1, f"G>>N null seed={s} hallucinated K={res_hd.n_domains} (p={m_hd.domain_model_.cv_pval_})"
        assert m_hd.domain_model_.cv_pval_ is not None and m_hd.domain_model_.cv_pval_ >= 0.01

    # 3. Sections that differ in level only have no domains
    c_one = _jittered_grid(14, 14, 10.0, rng)
    c_ms = np.vstack([c_one, c_one, c_one])
    s_ms = np.concatenate([[f"d{i}"] * len(c_one) for i in range(3)])
    X_ms = rng.normal(0.0, 1.0, size=(len(c_ms), 120))
    X_ms[s_ms == "d1"] += 4.0
    X_ms[s_ms == "d2"] -= 4.0
    m_ms = SOLSTICE(device="cpu", seed=0)
    res_ms = m_ms.fit(X_ms, c_ms, n_domains=None, samples=s_ms)
    assert res_ms.n_domains == 1 and m_ms.domain_model_.cv_pval_ >= 0.01

    # 4. Small 10x10 2-domain grid preserves full detection & accuracy across seeds
    gx10, gy10 = np.meshgrid(np.arange(10) * 10.0, np.arange(10) * 10.0)
    c10 = np.column_stack([gx10.ravel(), gy10.ravel()])
    y10 = (c10[:, 0] >= 50.0).astype(int)
    aris_10 = []
    for s in range(4):
        r10 = np.random.default_rng(300 + s)
        X10 = r10.normal(0.0, 1.0, size=(100, 40))
        X10[y10 == 1, :8] += 1.2
        res10 = SOLSTICE(device="cpu", seed=s).fit(X10, c10, n_domains=None)
        assert res10.n_domains >= 2, f"Small 10x10 grid seed={s} collapsed to K=1"
        aris_10.append(adjusted_rand_score(y10, res10.domains))
    assert float(np.mean(aris_10)) > 0.85, f"Low 10x10 ARI: {aris_10}"

    # 5. Ultra-low-UMI 1 UMI/bin 60x60 stripes preserve detection under auto-K
    gx60, gy60 = np.meshgrid(np.arange(60, dtype=float), np.arange(60, dtype=float))
    c60 = np.column_stack([gx60.ravel(), gy60.ravel()])
    y60 = (c60[:, 0] // 15).astype(int)
    lam60 = np.full((len(c60), 400), 1.0 / 400.0)
    for k in range(4):
        lam60[y60 == k, k * 8 : (k + 1) * 8] *= 10.0
    aris60 = []
    for s60 in range(3):
        X60 = sp.csr_matrix(np.random.default_rng(500 + s60).poisson(lam60).astype(np.float64))
        res60 = SOLSTICE(device="cpu", seed=s60).fit(X60, c60, n_domains=None)
        aris60.append(adjusted_rand_score(y60, res60.domains))
    assert np.sum(np.array(aris60) > 0.0) >= 2 and float(np.mean(aris60)) > 0.40, f"1 UMI/bin 60x60 stripes, three draws (one in forty stays whole): {aris60}"

    # 6. Native 3D Delaunay null & signal through cross-fit path
    xs3, ys3, zs3 = np.meshgrid(np.arange(7) * 10.0, np.arange(7) * 10.0, np.arange(7) * 10.0)
    c3 = np.column_stack([xs3.ravel(), ys3.ravel(), zs3.ravel()])
    X3 = rng.normal(0.0, 1.0, size=(len(c3), 60))
    assert SOLSTICE(device="cpu", seed=0).fit(X3, c3, n_domains=None).n_domains == 1
    X3_sig = X3.copy()
    X3_sig[c3[:, 2] >= 35.0, :15] += 2.0
    r3_sig = SOLSTICE(device="cpu", seed=0).fit(X3_sig, c3, n_domains=None)
    assert r3_sig.n_domains >= 2 and adjusted_rand_score((c3[:, 2] >= 35.0).astype(int), r3_sig.domains) > 0.85


def test_v072_depth_preserving_compositional_null_controls_svgs_and_domains():
    """Verify depth-preserving compositional null with realistic 15x spatial depth variation gives <= nominal false SVGs and K=1 domains."""
    rng = np.random.default_rng(7201)
    coords = _jittered_grid(32, 32, 10.0, rng)
    N, G = len(coords), 400
    rad = np.hypot(coords[:, 0] - 160.0, coords[:, 1] - 160.0) / 160.0
    lib = np.round(300.0 + 4200.0 * np.exp(-2.0 * rad * rad)).astype(np.float64)
    p_g = rng.dirichlet(np.full(G, 0.5))
    X_null = sp.csr_matrix(rng.poisson(lib[:, None] * p_g[None, :]).astype(np.float64))

    m = SOLSTICE(device="cpu", seed=0)
    res_d = m.fit(X_null, coords, n_domains=None)
    res_s = m.find_svgs(X_null)
    n_q = int(np.sum(res_s.qvals < 0.05))
    assert res_d.n_domains == 1, f"Depth-preserving compositional null hallucinated K={res_d.n_domains}"
    assert n_q <= 3, f"Depth-preserving compositional null inflated false SVGs: {n_q}/{G}"


def test_v072_umi_depth_gradient_75_to_3000_zero_false_svgs():
    """Verify synthetic 12x12 75->3,000 UMI depth gradient produces 0 false SVGs (matching constant-depth grid) for both Poisson and NB counts."""
    gx, gy = np.meshgrid(np.arange(12, dtype=float) * 10.0, np.arange(12, dtype=float) * 10.0)
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    G = 300
    p_g = np.random.default_rng(7202).dirichlet(np.full(G, 0.5))
    depth_grad = np.linspace(75.0, 3000.0, 12)[(coords[:, 0] // 10).astype(int)]

    for rep in range(3):
        r = np.random.default_rng(7210 + rep)
        X_g = sp.csr_matrix(r.poisson(depth_grad[:, None] * p_g[None, :]).astype(np.float64))
        m = SOLSTICE(device="cpu", seed=0)
        rd = m.fit(X_g, coords, n_domains=None)
        rs = m.find_svgs(X_g)
        assert rd.n_domains == 1, f"75->3000 UMI gradient rep={rep} hallucinated K={rd.n_domains}"
        assert int(np.sum(rs.qvals < 0.05)) == 0, f"75->3000 UMI gradient rep={rep} called {int(np.sum(rs.qvals < 0.05))}/{G} false SVGs"

    r_nb = np.random.default_rng(7220)
    mu_nb = depth_grad[:, None] * p_g[None, :]
    X_nb = sp.csr_matrix(r_nb.poisson(r_nb.gamma(shape=2.0, scale=mu_nb / 2.0)).astype(np.float64))
    m_nb = SOLSTICE(device="cpu", seed=0)
    rd_nb = m_nb.fit(X_nb, coords, n_domains=None)
    rs_nb = m_nb.find_svgs(X_nb)
    assert rd_nb.n_domains == 1
    assert int(np.sum(rs_nb.qvals < 0.05)) == 0


def test_v072_row_order_permutation_exact_invariance_svgs_and_domains():
    """Verify shuffling cell row order produces identical SVG p-values/calls and domain partitions for continuous and raw count matrices."""
    rng = np.random.default_rng(7203)
    coords = _jittered_grid(10, 10, 10.0, rng)
    N, G = len(coords), 72
    X_cont = rng.normal(0.0, 1.0, size=(N, G))
    X_cont[:, :20] += (0.8 * np.sin(np.pi * coords[:, 0] / 100.0))[:, None]

    lib = np.linspace(200.0, 2000.0, 10)[np.clip((coords[:, 0] // 10).astype(int), 0, 9)]
    p_g = rng.dirichlet(np.full(G, 1.0))
    rates = lib[:, None] * p_g[None, :]
    rates[coords[:, 1] > 50.0, :10] *= 3.0
    X_cnt = sp.csr_matrix(rng.poisson(rates).astype(np.float64))

    for X_in, label in [(X_cont, "continuous"), (X_cnt, "raw_counts")]:
        m0 = SOLSTICE(device="cpu", seed=0)
        d0 = m0.fit(X_in, coords, n_domains=2)
        s0 = m0.find_svgs(X_in)
        for rep in range(3):
            perm = np.random.default_rng(7230 + rep).permutation(N)
            X_p = X_in[perm]
            mp = SOLSTICE(device="cpu", seed=0)
            dp = mp.fit(X_p, coords[perm], n_domains=2)
            sp_res = mp.find_svgs(X_p)
            assert np.array_equal(s0.qvals < 0.05, sp_res.qvals < 0.05), f"Row permutation flipped SVG calls ({label}, rep={rep})"
            max_dp = float(np.max(np.abs(s0.pvals - sp_res.pvals)))
            assert max_dp < 1e-8, f"Row permutation shifted SVG p-values by {max_dp:.3e} ({label}, rep={rep})"
            assert adjusted_rand_score(d0.domains[perm], dp.domains) > 0.999, f"Row permutation shifted domains ({label}, rep={rep})"


def test_v072_minority_depth_blocks_ramps_and_outliers():
    """Verify pure Poisson-Gamma EB library size handles minority depth blocks (10%-49%), ramps, low-depth edges, and 1-cell 1000x outliers."""
    rng = np.random.default_rng(7250)
    coords = _jittered_grid(24, 24, 10.0, rng)
    N, G = len(coords), 200
    p_g = rng.dirichlet(np.full(G, 0.5))
    shapes = [
        np.where(coords[:, 0] < 116.0, 300.0, 3000.0),                                   # 48.6%/51.4% step
        np.where((coords[:, 0] < 80.0) & (coords[:, 1] < 80.0), 5000.0, 1000.0),         # ~10% 5x block
        np.where(coords[:, 0] < 50.0, 100.0, 1000.0),                                    # ~20% 0.1x low edge
        np.where(coords[:, 0] < 144.0, 200.0, 200.0 + 3800.0 * (coords[:, 0] - 144.0) / 96.0),  # 60% flat + 40% ramp
        np.concatenate([[100_000.0], np.full(N - 1, 100.0)]),                            # 1-cell 1000x outlier (depth 100)
        np.concatenate([[1_000_000.0], np.full(N - 1, 1000.0)]),                         # 1-cell 1000x outlier (depth 1000)
        np.concatenate([[1_000_000.0, 1_000_000.0], np.full(N - 2, 1000.0)]),            # 2-cell 1000x outlier (depth 1000)
    ]
    for i, dep in enumerate(shapes):
        X = sp.csr_matrix(rng.poisson(dep[:, None] * p_g[None, :]).astype(np.float64))
        m = SOLSTICE(device="cpu", seed=0)
        rd = m.fit(X, coords, n_domains=None)
        rs = m.find_svgs(X)
        assert rd.n_domains == 1, f"Depth shape {i} hallucinated K={rd.n_domains}"
        assert int(np.sum(rs.qvals < 0.05)) <= 2, f"Depth shape {i} called {int(np.sum(rs.qvals < 0.05))}/{G} false SVGs"


def test_v072_regular_grid_permutation_and_zero_drift_count_transform():
    """Verify exact row-order invariance on regular 12x12 grids, multi-sample count transform==fit, batch==single-cell transform, and normalize=False."""
    rng = np.random.default_rng(7260)
    gx, gy = np.meshgrid(np.arange(12, dtype=float) * 10.0, np.arange(12, dtype=float) * 10.0)
    c_reg = np.column_stack([gx.ravel(), gy.ravel()])
    N, G = len(c_reg), 60
    X_reg_c = rng.normal(0.0, 1.0, size=(N, G))
    X_reg_c[c_reg[:, 0] >= 60.0, :12] += 1.5
    perm = rng.permutation(N)

    # Regular 12x12 grid continuous: canonical Delaunay + svd_flip -> exact invariance!
    m0 = SOLSTICE(device="cpu", seed=0); d0 = m0.fit(X_reg_c, c_reg, n_domains=2); s0 = m0.find_svgs(X_reg_c)
    mp = SOLSTICE(device="cpu", seed=0); dp = mp.fit(X_reg_c[perm], c_reg[perm], n_domains=2); sp_r = mp.find_svgs(X_reg_c[perm])
    assert float(np.max(np.abs(s0.pvals - sp_r.pvals))) < 1e-10
    assert adjusted_rand_score(d0.domains[perm], dp.domains) == 1.0

    # Batch == one-cell-at-a-time transform() on raw counts (zero query-size drift!)
    p_g = rng.dirichlet(np.full(G, 1.0))
    rates = np.where((c_reg[:, 0] >= 60.0)[:, None], 1500.0, 500.0) * p_g[None, :]
    rates[c_reg[:, 1] >= 60.0, :10] *= 4.0
    X_cnt = sp.csr_matrix(rng.poisson(rates).astype(np.float64))
    mc = SOLSTICE(device="cpu", seed=0)
    dc_fit = mc.fit(X_cnt, c_reg, n_domains=2)
    dc_rt = mc.transform(X_cnt, c_reg)
    assert np.array_equal(dc_fit.domains, dc_rt.domains)
    # Single-cell vs 2-cell batch expression-only projection (dec_new=None -> N < 4) must match exactly!
    Z_batch = mc.domain_model_.transform(None, X_cnt[:20]).embedding_h1
    Z_one = np.vstack([mc.domain_model_.transform(None, X_cnt[i : i + 1]).embedding_h1 for i in range(20)])
    assert float(np.max(np.abs(Z_batch - Z_one))) < 1e-12

    # Multi-sample raw counts fit -> transform(samples_new=samples) exact parity!
    X_ms = sp.vstack([X_cnt, sp.csr_matrix(rng.poisson(2.0 * rates).astype(np.float64))]).tocsr()
    c_ms = np.vstack([c_reg, c_reg])
    s_ms = np.array(["s0"] * N + ["s1"] * N)
    mms = SOLSTICE(device="cpu", seed=0)
    dms_fit = mms.fit(X_ms, c_ms, n_domains=2, samples=s_ms)
    dms_rt = mms.transform(X_ms, c_ms, samples_new=s_ms)
    assert adjusted_rand_score(dms_fit.domains, dms_rt.domains) == 1.0
    assert float(np.max(np.abs(dms_fit.embedding_h1 - dms_rt.embedding_h1))) < 1e-10

    # fit_anndata(normalize=False) genuinely disables count model on raw integer counts
    ad = pytest.importorskip("anndata")
    a_raw = ad.AnnData(X=X_cnt.copy(), obsm={"spatial": c_reg.copy()})
    m_off = SOLSTICE(device="cpu", seed=0)
    m_off.fit_anndata(a_raw, n_domains=2, run_svgs=False, normalize=False)
    assert m_off.domain_model_._count_model_pg is None


def test_v073_column_row_combined_shuffle_and_multi_seed_invariance():
    """Verify exact column-, row-, and combined-shuffle invariance plus multi-seed stability on both SVGs and domains."""
    rng = np.random.default_rng(7301)
    coords = _jittered_grid(16, 16, 10.0, rng)
    N, G = len(coords), 60
    dom_true = (coords[:, 0] > 80.0).astype(int)
    lib = np.round(400.0 + 1200.0 * (coords[:, 1] / 160.0)).astype(np.float64)
    p_base = rng.dirichlet(np.full(G, 1.0))
    rates = np.outer(lib, p_base)
    rates[dom_true == 1, :15] *= 4.0
    rates[dom_true == 0, 15:30] *= 4.0
    X_raw = sp.csr_matrix(rng.poisson(rates).astype(np.float64))
    gnames = [f"gene_{i}" for i in range(G)]

    m0 = SOLSTICE(device="cpu", seed=0)
    r0 = m0.fit(X_raw, coords, n_domains=None, gene_names=gnames)
    s0 = m0.find_svgs(X_raw, gene_names=gnames)
    p0 = s0.table.set_index("gene")["p_val"]
    q0 = s0.table.set_index("gene")["q_val"]

    col_p = rng.permutation(G)
    row_p = rng.permutation(N)
    for tag, rp, cp in [
        ("col_only", np.arange(N), col_p),
        ("row_only", row_p, np.arange(G)),
        ("combined", row_p, col_p),
    ]:
        Xp = X_raw[rp][:, cp]
        cp_coords = coords[rp]
        gn_p = [gnames[i] for i in cp]
        mp = SOLSTICE(device="cpu", seed=0)
        rp_dom = mp.fit(Xp, cp_coords, n_domains=None, gene_names=gn_p)
        sp_svg = mp.find_svgs(Xp, gene_names=gn_p)
        pp = sp_svg.table.set_index("gene").loc[gnames, "p_val"]
        qp = sp_svg.table.set_index("gene").loc[gnames, "q_val"]
        ari_inv = float(adjusted_rand_score(r0.domains[rp], rp_dom.domains))
        max_dp = float(np.max(np.abs(p0.values - pp.values)))
        flips = int(np.sum((q0.values < 0.05) != (qp.values < 0.05)))
        assert rp_dom.n_domains == r0.n_domains, f"{tag} changed auto-K: {r0.n_domains} -> {rp_dom.n_domains}"
        assert ari_inv >= 0.999, f"{tag} domain ARI drifted: {ari_inv:.6f}"
        assert max_dp < 1e-9, f"{tag} SVG p-values drifted: max|dp|={max_dp:.2e}"
        assert flips == 0, f"{tag} flipped {flips} SVG calls"

    for sd in range(1, 5):
        ms = SOLSTICE(device="cpu", seed=sd)
        rs_dom = ms.fit(X_raw, coords, n_domains=None, gene_names=gnames)
        ss_svg = ms.find_svgs(X_raw, gene_names=gnames)
        qs = ss_svg.table.set_index("gene").loc[gnames, "q_val"]
        ari_sd = float(adjusted_rand_score(r0.domains, rs_dom.domains))
        flips_sd = int(np.sum((q0.values < 0.05) != (qs.values < 0.05)))
        assert rs_dom.n_domains == r0.n_domains, f"seed {sd} changed auto-K: {r0.n_domains} -> {rs_dom.n_domains}"
        assert ari_sd >= 0.999, f"seed {sd} domain ARI drifted: {ari_sd:.6f}"
        assert flips_sd <= 2, f"seed {sd} flipped {flips_sd}/{G} SVG calls (exceeds Monte Carlo tolerance)"


def test_v073_zero_inflated_minority_expressed_depth_block_and_gradient_nulls():
    """Verify 10%, 30%, and 60% expressed zero-inflated genes (Poisson & NB) produce <= nominal false SVGs under 5x block and 10x gradient."""
    from solstice.svg import find_svgs

    rng = np.random.default_rng(7302)
    coords = _jittered_grid(24, 24, 10.0, rng)
    N, G = len(coords), 150
    dec = SpatialComplex(coords, device="cpu", seed=0)
    p_g = rng.dirichlet(np.full(G, 1.0))
    dep_blk = np.where(coords[:, 0] < 120.0, 1000.0, 5000.0)
    dep_grad = np.linspace(500.0, 5000.0, 24)[np.clip((coords[:, 0] // 10).astype(int), 0, 23)]

    for frac_on in (0.10, 0.30, 0.60):
        for tag, dep in [("5x_block", dep_blk), ("10x_grad", dep_grad)]:
            on = rng.random((N, G)) < frac_on
            mu_c = dep[:, None] * p_g[None, :] / frac_on
            X_zi = sp.csr_matrix(rng.poisson(np.where(on, mu_c, 0.0)).astype(np.float64))
            rs = find_svgs(dec, X_zi, seed=0)
            nq = int(np.sum(rs.qvals < 0.05))
            assert nq <= 2, f"ZI frac_on={frac_on} {tag} inflated false SVGs: {nq}/{G}"
        on_nb = rng.random((N, G)) < frac_on
        mu_nb = dep_blk[:, None] * p_g[None, :] / frac_on
        X_zinb = sp.csr_matrix(rng.poisson(np.where(on_nb, rng.gamma(1.0, mu_nb), 0.0)).astype(np.float64))
        rs_nb = find_svgs(dec, X_zinb, seed=0)
        nq_nb = int(np.sum(rs_nb.qvals < 0.05))
        assert nq_nb <= 2, f"ZINB frac_on={frac_on} 5x_block inflated false SVGs: {nq_nb}/{G}"


def test_v073_mixed_region_noise_half_stays_one_cluster():
    """Verify pure-noise half beside structured domains stays in one dominant cluster (dom_frac >= 0.90) with 0/180 null SVGs."""
    from solstice.svg import find_svgs

    rng = np.random.default_rng(42)
    N, G = 4000, 200
    coords = np.column_stack([rng.uniform(0.0, 100.0, N), rng.uniform(0.0, 50.0, N)])
    left = coords[:, 0] < 50.0
    top = coords[:, 1] >= 25.0
    rates = np.full((N, G), 1.5, dtype=np.float64)
    rates[left & top, 0:10] = 5.0
    rates[left & top, 10:20] = 1.0
    rates[left & (~top), 0:10] = 1.0
    rates[left & (~top), 10:20] = 5.0
    rates[~left, 0:20] = 3.0
    X_s4 = sp.csr_matrix(rng.poisson(rates).astype(np.float32))

    m = SOLSTICE(device="cpu", seed=0)
    rd = m.fit(X_s4, coords, n_domains=None)
    rs = find_svgs(m.complex_, X_s4, seed=0)
    _, cnts = np.unique(rd.domains[~left], return_counts=True)
    dom_frac = float(cnts.max() / int(np.sum(~left)))
    assert rd.n_domains <= 4, f"Mixed-region noise half over-split into K={rd.n_domains}"
    assert dom_frac >= 0.90, f"Mixed-region noise half fractured: dom_frac={dom_frac:.3f}"
    assert int(np.sum(rs.qvals[:20] < 0.05)) == 20, "Missed true SVGs in mixed-region fixture"
    assert int(np.sum(rs.qvals[20:] < 0.05)) <= 1, f"Null SVGs inflated in mixed-region fixture: {int(np.sum(rs.qvals[20:] < 0.05))}/180"


def test_v073_large_n_pure_depth_null_stays_k1_and_weak_disk_power():
    """Verify exact Multinomial sufficiency numerator keeps large-N pure depth nulls at K=1 and analytic residuals preserve weak focal disk power."""
    from solstice.svg import find_svgs

    # 1. Large-N (25,000 spots) pure 10x spatial depth gradient null: must stay K=1 (no sqrt(N) EB-shrinkage bias!)
    rng = np.random.default_rng(7346)
    side = 160
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    c_big = np.column_stack([gx.ravel(), gy.ravel()])[:25_000] + rng.uniform(-0.2, 0.2, (25_000, 2))
    dep_big = 100.0 + 900.0 * (c_big[:, 0] / side)
    pg_big = rng.dirichlet(np.full(40, 1.0))
    X_big = sp.csr_matrix(rng.poisson(dep_big[:, None] * pg_big[None, :]).astype(np.float32))
    m_big = SOLSTICE(device="cpu", seed=0)
    rd_big = m_big.fit(X_big, c_big, n_domains=None)
    assert rd_big.n_domains == 1, f"Large-N pure depth null hallucinated K={rd_big.n_domains} (p={m_big.domain_model_.cv_pval_:.2g})"

    # 2. Weak r=5 disk (10 rare genes + 110 null genes, 120 UMI/spot, 4 reps): preserves power with low FDP!
    gx4, gy4 = np.meshgrid(np.arange(40, dtype=float), np.arange(40, dtype=float))
    c40 = np.column_stack([gx4.ravel(), gy4.ravel()])
    in_disk = np.hypot(c40[:, 0] - 20.0, c40[:, 1] - 20.0) <= 5.0
    dec40 = SpatialComplex(c40, device="cpu", seed=0)
    tp_tot, fp_tot = 0, 0
    for rep in range(4):
        rr = np.random.default_rng(7350 + rep)
        rates = np.full((len(c40), 120), 120.0 / 120.0, dtype=np.float64)
        rates[:, :10] = 0.02
        rates[in_disk, :10] = 0.18
        Xw = sp.csr_matrix(rr.poisson(rates).astype(np.float32))
        rs = find_svgs(dec40, Xw, seed=0)
        q = rs.qvals < 0.05
        tp_tot += int(q[:10].sum())
        fp_tot += int(q[10:].sum())
    assert tp_tot >= 10, f"Weak r=5 disk power collapsed: TP={tp_tot}/40"
    assert fp_tot <= 6, f"Weak r=5 disk null FP inflated: FP={fp_tot}/440"


def test_v073_linalg_error_propagates_probe_default_parity_and_50gene_9x_gradient():
    """Verify LinAlgError is never swallowed in cross-fit null fold, find_svgs/SOLSTICE.find_svgs share default n_probes=192, and 50-gene 9x depth gradient stays K=1."""
    import inspect
    from solstice.svg import find_svgs

    sig_fn = inspect.signature(find_svgs).parameters["n_probes"].default
    sig_cls = inspect.signature(SOLSTICE.find_svgs).parameters["n_probes"].default
    assert sig_fn == sig_cls == 192, f"n_probes default mismatch: find_svgs={sig_fn}, SOLSTICE.find_svgs={sig_cls}"

    rng = np.random.default_rng(7347)
    gx, gy = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    c10 = np.column_stack([gx.ravel(), gy.ravel()])
    dec10 = SpatialComplex(c10, device="cpu", seed=0)
    dm, X10 = DomainModel(seed=0), rng.normal(size=(100, 20))
    t10 = Neighbourhood(dec10.G0, dec10.coords)

    def _boom(*args, **kwargs):
        raise np.linalg.LinAlgError("injected numerical failure")

    dm._programs = _boom
    with pytest.raises(np.linalg.LinAlgError):
        dm._by_chance(dec10, X10, np.ones(100), t10, dm._deal(dec10))

    for sd in range(3):
        rr = np.random.default_rng(7390 + sd)
        L_box = float(np.sqrt(5000.0)) * 10.0
        coords5 = rr.uniform(0.0, L_box, size=(5000, 2))
        rate5 = 0.5 * (1.0 + 8.0 * (coords5[:, 0] / L_box))
        X5 = sp.csr_matrix(rr.poisson(np.broadcast_to(rate5[:, None], (5000, 50))).astype(np.float32))
        rd5 = SOLSTICE(device="cpu", seed=sd).fit(X5, coords5, n_domains=None)
        assert rd5.n_domains == 1, f"50-gene 9x depth gradient seed={sd} split into K={rd5.n_domains}"


def test_v073_duplicated_coords_invariance_and_state_basis_regression():
    """Verify exact row-shuffle invariance with duplicated coordinates and state_basis residualization (no NameError)."""
    from solstice import find_svgs

    # 1. Duplicated coordinates row-shuffle invariance (exact symmetric triangulation expansion; no anndata required)
    rng = np.random.default_rng(7305)
    gx, gy = np.meshgrid(np.arange(12, dtype=float), np.arange(12, dtype=float))
    base_c = np.column_stack([gx.ravel(), gy.ravel()])
    coords_dup = np.vstack([base_c, base_c[:36]])  # 180 spots, 36 exact duplicates
    X_dup = sp.csr_matrix(rng.poisson(2.0, size=(len(coords_dup), 30)).astype(np.float32))
    m1 = SOLSTICE(device="cpu", seed=0)
    m1.fit(X_dup.copy(), coords_dup.copy(), n_domains=None)
    p1 = m1.find_svgs(X_dup.copy()).pvals

    perm = rng.permutation(len(coords_dup))
    m2 = SOLSTICE(device="cpu", seed=0)
    m2.fit(X_dup[perm].copy(), coords_dup[perm].copy(), n_domains=None)
    p2 = m2.find_svgs(X_dup[perm].copy()).pvals
    assert float(np.max(np.abs(p1 - p2))) < 1e-12

    # 2. Regression test for find_svgs(..., state_basis=...) (both count and continuous inputs) & exposure_mode
    dec = SpatialComplex(base_c, device="cpu", seed=0)
    sb = rng.normal(0.0, 1.0, size=(len(base_c), 3))
    X_cont = rng.normal(0.0, 1.0, size=(len(base_c), 20)).astype(np.float32)
    rs_c = find_svgs(dec, X_cont, state_basis=sb, seed=0)
    assert rs_c.pvals.shape == (20,) and np.all(np.isfinite(rs_c.pvals))
    assert rs_c.exposure_mode == "off"

    X_cnt = sp.csr_matrix(rng.poisson(3.0, size=(len(base_c), 20)).astype(np.float32))
    rs_k = find_svgs(dec, X_cnt, state_basis=sb, seed=0)
    assert rs_k.pvals.shape == (20,) and np.all(np.isfinite(rs_k.pvals))
    assert rs_k.exposure_mode == "off"
    rs_raw = find_svgs(dec, X_cnt, seed=0)
    assert rs_raw.exposure_mode in ("eb_ivw", "eb_ivw_stream")


def test_v073_e6_count_resolution_recovery_controls_and_warnings():
    """Verify E6a (layers['counts'] & raw.X), E6b (exact recovery + 6 neg/3 pos controls + dtype-bound fail-safe), E6c (0/1 off + warn), E6d (continuous off + warn)."""
    import warnings
    from solstice.canonical import recover_exact_counts

    rng = np.random.default_rng(7306)
    gx, gy = np.meshgrid(np.arange(20, dtype=float), np.arange(20, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (400, 2))
    xb = (coords[:, 0] - coords[:, 0].min()) / (coords[:, 0].max() - coords[:, 0].min())
    dep = np.where(xb < 0.5, 100.0, 500.0)
    p_g = rng.dirichlet(np.full(60, 1.0))
    X_int = sp.csr_matrix(rng.poisson(dep[:, None] * p_g[None, :]).astype(np.float32))
    # Build CP10k + log1p float32 matrix
    ls = np.maximum(np.asarray(X_int.sum(1), dtype=np.float64), 1e-12)
    X_lin = sp.csr_matrix((X_int.toarray() * (1e4 / ls)).astype(np.float32))
    X_log = sp.csr_matrix(np.log1p(X_lin.toarray()).astype(np.float32))

    # Pure-NumPy/SciPy E6b recovery & negative-control checks (run unconditionally without anndata)
    C_lin, info_lin = recover_exact_counts(X_lin)
    assert C_lin is not None and info_lin["verified"] and info_lin["mode"] == "linear"
    assert (C_lin - X_int).nnz == 0
    X_log_z = X_log.tocsr(copy=True)
    X_log_z.data[0] = 0.0
    C_lz, inf_lz = recover_exact_counts(X_log_z)
    assert C_lz is not None and inf_lz["verified"]

    Xd = X_int.toarray().astype(np.float64)
    assert recover_exact_counts(((Xd - Xd.mean(0)) / np.maximum(Xd.std(0), 1e-8)).astype(np.float32))[0] is None
    X_l2 = sp.csr_matrix(np.log2(X_lin.toarray() + 1.0).astype(np.float32))
    assert recover_exact_counts(X_l2, log_base=None)[0] is None
    Xj = X_log.copy()
    Xj.data = np.maximum(Xj.data + rng.normal(0.0, 1e-4, size=Xj.data.size), 0.0).astype(np.float32)
    assert recover_exact_counts(Xj)[0] is None
    assert recover_exact_counts(sp.csr_matrix((Xd / rng.uniform(0.5, 3.0, size=Xd.shape[1])[None, :]).astype(np.float32)))[0] is None

    X_dense_hi = (10_000 + rng.integers(0, 50, size=(30, 10))).astype(np.float64)
    X_dh_log = np.log1p(X_dense_hi * (1e4 / X_dense_hi.sum(1, keepdims=True))).astype(np.float32)
    assert recover_exact_counts(X_dh_log)[0] is None

    # AnnData-specific E6a/E6b/E6c/E6d checks (skipped cleanly in minimal .[dev] CI without anndata)
    ad = pytest.importorskip("anndata")

    # E6a(1): layers['counts']
    a_lay = ad.AnnData(X=X_log.copy(), obsm={"spatial": coords.copy()}, layers={"counts": X_int.copy()})
    m_lay = SOLSTICE(device="cpu", seed=0)
    m_lay.fit_anndata(a_lay, n_domains=None, run_svgs=True)
    assert a_lay.uns["solstice_meta"]["depth_model"] == "count"
    assert a_lay.uns["solstice_meta"]["count_source"] == "layers['counts']"
    assert m_lay.domain_result_.n_domains == 1
    assert int((a_lay.var["solstice_svg_qval"] < 0.05).sum()) == 0

    # E6a(2): raw.X
    a_raw = ad.AnnData(X=X_int.copy(), obsm={"spatial": coords.copy()})
    a_raw.raw = a_raw.copy()
    a_raw.X = X_log.copy()
    m_raw = SOLSTICE(device="cpu", seed=0)
    m_raw.fit_anndata(a_raw, n_domains=None, run_svgs=True)
    assert a_raw.uns["solstice_meta"]["depth_model"] == "count"
    assert a_raw.uns["solstice_meta"]["count_source"] == "raw.X"
    assert m_raw.domain_result_.n_domains == 1

    # E6b: exact recovery from log1p(CP10k) without layers/raw
    a_rec = ad.AnnData(X=X_log.copy(), obsm={"spatial": coords.copy()})
    m_rec = SOLSTICE(device="cpu", seed=0)
    m_rec.fit_anndata(a_rec, n_domains=None, run_svgs=True)
    assert a_rec.uns["solstice_meta"]["depth_model"] == "count"
    assert a_rec.uns["solstice_meta"]["count_source"] == "recovered_log1p"
    assert m_rec.domain_result_.n_domains == 1
    assert int((a_rec.var["solstice_svg_qval"] < 0.05).sum()) == 0

    # E6c (v0.8.0): binary 0/1 uses exact alternating 1D Newton cloglog model (depth_model='binary', zero warning)
    a_bin = ad.AnnData(X=sp.csr_matrix(np.clip(X_int.toarray(), 0.0, 1.0).astype(np.float32)), obsm={"spatial": coords.copy()})
    with warnings.catch_warnings(record=True) as w_bin:
        warnings.simplefilter("always")
        SOLSTICE(device="cpu", seed=0).fit_anndata(a_bin, n_domains=None, run_svgs=False)
    assert a_bin.uns["solstice_meta"]["depth_model"] == "binary"
    assert not any("depth model is OFF" in str(w.message) for w in w_bin)

    # E6d: continuous z-scored stays depth_model='off' + warns once
    a_cont = ad.AnnData(X=((Xd - Xd.mean(0)) / np.maximum(Xd.std(0), 1e-8)).astype(np.float32), obsm={"spatial": coords.copy()})
    with warnings.catch_warnings(record=True) as w_cont:
        warnings.simplefilter("always")
        SOLSTICE(device="cpu", seed=0).fit_anndata(a_cont, n_domains=None, run_svgs=False)
    assert a_cont.uns["solstice_meta"]["depth_model"] == "off"
    assert any("depth model is OFF" in str(w.message) for w in w_cont)


def test_v080_binary_cloglog_null_and_zero_drift_transform():
    """Verify exact alternating 1D Newton cloglog binary 0/1 model: Poisson-limit parity, depth-null calibration, and 1-cell transform invariance."""
    from solstice.canonical import fit_binary_cloglog_newton, is_binary_count_matrix, is_raw_integer_counts
    from solstice.svg import find_svgs

    rng = np.random.default_rng(42)
    N, G = 1600, 120
    gx, gy = np.meshgrid(np.arange(40.0), np.arange(40.0))
    coords = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (N, 2))
    left = coords[:, 0] < 20.0
    lam_true = np.where(left, 100.0, 500.0) * rng.uniform(0.7, 1.3, N)
    p_true = rng.dirichlet(np.full(G, 1.5))
    B_null = sp.csr_matrix((rng.poisson(np.outer(lam_true, p_true)) > 0).astype(np.float32))
    assert is_binary_count_matrix(B_null)
    assert not is_raw_integer_counts(B_null)

    m = SOLSTICE(device="cpu", seed=0)
    rd = m.fit(B_null, coords, n_domains=None)
    rs = find_svgs(m.complex_, B_null, seed=0)
    assert rd.n_domains == 1, f"Binary 5x depth-block null split into K={rd.n_domains}"
    assert int(np.sum(rs.qvals < 0.05)) <= 1, f"Binary depth-block null inflated: {int(np.sum(rs.qvals < 0.05))}/{G}"
    assert rs.exposure_mode == "binary_cloglog"

    # Sparse Poisson limit (eta << 1): lam_hat matches detection totals D_i
    B_sp = sp.csr_matrix((rng.poisson(np.outer(rng.uniform(0.5, 3.0, 1000), np.full(200, 0.005))) > 0).astype(np.float32))
    lam_h, _ = fit_binary_cloglog_newton(B_sp)
    D = np.asarray(B_sp.sum(axis=1), dtype=np.float64).ravel()
    assert float(np.corrcoef(lam_h, D)[0, 1]) > 0.999

    # Zero-drift 1-cell vs batch expression-only transform on binary 0/1
    m2 = SOLSTICE(device="cpu", seed=0)
    m2.fit(B_null, coords, n_domains=2)
    emb_b = m2.domain_model_.transform(None, B_null[:16]).embedding_bv
    emb_1 = np.vstack([m2.domain_model_.transform(None, B_null[i : i + 1]).embedding_bv for i in range(16)])
    assert float(np.max(np.abs(emb_b - emb_1))) < 1e-12


def test_v080_eb_ivw_exposure_unbalanced_and_balanced_60pct():
    """Verify 2-start EB-IVW SVG exposure controls both unbalanced one-sided shifts and balanced 60%-marker multi-domain tissues."""
    from solstice.svg import find_svgs

    rng = np.random.default_rng(42)
    N, G = 2500, 200
    gx, gy = np.meshgrid(np.arange(50.0), np.arange(50.0))
    coords = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (N, 2))
    dec = SpatialComplex(coords, device="cpu", seed=0)

    # 1. Unbalanced one-sided shift: 20/200 genes up 4x on left half (+30% total library)
    left = coords[:, 0] < 25.0
    r_unbal = np.full((N, G), 1.5, dtype=np.float64)
    r_unbal[left, :20] = 6.0
    rs_u = find_svgs(dec, sp.csr_matrix(rng.poisson(r_unbal).astype(np.float32)), seed=0)
    assert rs_u.exposure_mode in ("eb_ivw", "eb_ivw_stream")
    assert int(np.sum(rs_u.qvals[:20] < 0.05)) == 20
    assert int(np.sum(rs_u.qvals[20:] < 0.05)) <= 3, f"Unbalanced S4 null inflated: {int(np.sum(rs_u.qvals[20:] < 0.05))}/180"

    # 2. Balanced 60%-marker 4-quadrant tissue: 45% off-quadrant down, 40% constant, 15% up
    quad = (coords[:, 0] >= 25.0).astype(int) + 2 * (coords[:, 1] >= 25.0).astype(int)
    r_bal = np.full((N, G), 1.0, dtype=np.float64)
    for k in range(4):
        r_bal[quad == k, k * 30 : (k + 1) * 30] = 3.0
    rs_b = find_svgs(dec, sp.csr_matrix(rng.poisson(r_bal * rng.uniform(0.5, 2.0, (N, 1))).astype(np.float32)), seed=0)
    assert int(np.sum(rs_b.qvals[:120] < 0.05)) == 120
    assert int(np.sum(rs_b.qvals[120:] < 0.05)) <= 4, f"Balanced 60% null inflated: {int(np.sum(rs_b.qvals[120:] < 0.05))}/80"


def test_v080_rc2_domains_torn_tma_frags_k25_and_skewed_depth_null():
    """Verify v0.8.0 RC2 domains: torn tissue, 6-core TMA, >=32-cell noise fragments, K=25, and 20g skewed depth null."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(8003)

    # 1. Torn 2-domain tissue (gap of 500): must share labels across gap (K=2, ARI=1.0, fit==transform=1.0)
    gx, gy = np.meshgrid(np.arange(20, dtype=float), np.arange(20, dtype=float))
    c_half = np.column_stack([gx.ravel(), gy.ravel()])
    c_torn = np.vstack([c_half, c_half + np.array([500.0, 0.0])])
    yt_torn = np.concatenate([(c_half[:, 1] >= 10).astype(int), (c_half[:, 1] >= 10).astype(int)])
    rt = np.full((len(c_torn), 50), 0.8)
    rt[yt_torn == 0, :12] = 4.5
    rt[yt_torn == 1, 12:24] = 4.5
    X_torn = sp.csr_matrix(rng.poisson(rt).astype(np.float32))
    mt = SOLSTICE(device="cpu", seed=0)
    rdt = mt.fit(X_torn, c_torn, n_domains=None)
    trt = mt.transform(X_torn, c_torn)
    assert rdt.n_domains == 2
    assert adjusted_rand_score(yt_torn, rdt.domains) > 0.98
    assert float(np.mean(rdt.domains == trt.domains)) == 1.0

    # 2. 6-core microarray with 3 shared domain types: must recover K=3 across all 6 cores
    cs, ys = [], []
    for ci in range(6):
        ox, oy = (ci % 3) * 300.0, (ci // 3) * 300.0
        g1, g2 = np.meshgrid(np.arange(12, dtype=float), np.arange(12, dtype=float))
        cs.append(np.column_stack([ox + g1.ravel(), oy + g2.ravel()]))
        ys.append(np.where(g2.ravel() < 4, 0, np.where(g2.ravel() < 8, 1, 2)))
    c_tma = np.vstack(cs)
    y_tma = np.concatenate(ys)
    rt_m = np.full((len(c_tma), 50), 0.8)
    for k in range(3):
        rt_m[y_tma == k, k * 10 : (k + 1) * 10] = 4.5
    X_tma = sp.csr_matrix(rng.poisson(rt_m).astype(np.float32))
    mm = SOLSTICE(device="cpu", seed=0)
    rdm = mm.fit(X_tma, c_tma, n_domains=None)
    assert rdm.n_domains == 3
    assert adjusted_rand_score(y_tma, rdm.domains) > 0.98

    # 3. Structureless Poisson noise in >=32-cell fragments (2x400 and 20x35) MUST return K=1
    for nf, sz in [(2, 400), (20, 35)]:
        cfl, xfl = [], []
        for bi in range(nf):
            ox, oy = (bi % 5) * 200.0, (bi // 5) * 200.0
            cfl.append(np.column_stack([ox + rng.uniform(0, 10, sz), oy + rng.uniform(0, 10, sz)]))
            xfl.append(rng.poisson(2.0, (sz, 40)))
        mf = SOLSTICE(device="cpu", seed=0)
        rdf = mf.fit(sp.csr_matrix(np.vstack(xfl).astype(np.float32)), np.vstack(cfl), n_domains=None)
        assert rdf.n_domains == 1

    # 4. 25-domain block tissue must resolve K=25 at ARI >= 0.95 (guards against early auto-K cutoff)
    n_cell = 25 * 144
    s_grid = 60
    g5x, g5y = np.meshgrid(np.arange(s_grid, dtype=float), np.arange(s_grid, dtype=float))
    c25 = np.column_stack([g5x.ravel(), g5y.ravel()])
    y25 = np.minimum((c25[:, 0] / 12.0).astype(int), 4) * 5 + np.minimum((c25[:, 1] / 12.0).astype(int), 4)
    rt25 = np.full((n_cell, 160), 0.4)
    for k in range(25):
        rt25[y25 == k, k * 6 : (k + 1) * 6] = 4.5
    X25 = sp.csr_matrix(rng.poisson(rt25).astype(np.float32))
    rd25 = SOLSTICE(device="cpu", seed=0).fit(X25, c25, n_domains=None)
    assert rd25.n_domains == 25 and adjusted_rand_score(y25, rd25.domains) >= 0.95

    # 5. Skewed 20-gene 10x depth gradient null: linear count cross-fit null gate keeps K=1
    gsk_x, gsk_y = np.meshgrid(np.arange(80, dtype=float), np.arange(80, dtype=float))
    c_sk = np.column_stack([gsk_x.ravel(), gsk_y.ravel()]) + rng.uniform(-0.1, 0.1, (6400, 2))
    dep_sk = 100.0 + 900.0 * (c_sk[:, 0] / 80.0)
    p20 = rng.dirichlet(np.full(20, 0.3))
    X_sk = sp.csr_matrix(rng.poisson(dep_sk[:, None] * p20[None, :]).astype(np.float32))
    rd_sk = SOLSTICE(device="cpu", seed=0).fit(X_sk, c_sk, n_domains=None)
    assert rd_sk.n_domains == 1


def test_counts_are_recovered_from_seven_forms():
    """Counts, depth-normalized values and their logarithms to three bases give the counts back; binary and negative values do not."""
    from solstice.canonical import maybe_recover_counts
    rng = np.random.default_rng(404)
    C0 = sp.csr_matrix(rng.poisson(1.5, size=(300, 60)).astype(np.int32))
    rs = np.maximum(np.asarray(C0.sum(1)).ravel(), 1.0)
    med = float(np.median(rs))
    cp10 = (sp.diags(1e4 / rs) @ C0).toarray()
    for fm in (
        C0,
        C0.astype(np.float32),
        sp.csr_matrix(cp10.astype(np.float32)),
        (sp.diags(med / rs) @ C0).astype(np.float32),
        sp.csr_matrix(np.log1p(cp10).astype(np.float32)),
        sp.csr_matrix(np.log2(1.0 + cp10).astype(np.float32)),
        sp.csr_matrix(np.log10(1.0 + cp10).astype(np.float32)),
    ):
        counts, found = maybe_recover_counts(fm)
        assert found and np.array_equal(counts.toarray(), C0.toarray())
    Xb = C0.copy().astype(np.float32)
    Xb.data[:] = 1.0
    assert not maybe_recover_counts(Xb)[1]
    assert not maybe_recover_counts(C0.toarray().astype(np.float64) - 1.0)[1]


def test_v080_svg_singleton_nnz1_guard():
    """Verify mathematically degenerate singleton/anti-singleton genes (< 2 spots strictly above min
    or < 2 strictly below max) are excluded identically to all-zero genes in both count and continuous
    SVG paths, while all-nonzero expressed genes and weak focal clusters remain unaffected."""
    from solstice import find_svgs

    rng = np.random.default_rng(505)
    coords = _jittered_grid(20, 20, 10.0, rng)
    N = len(coords)
    X = rng.poisson(2.0, size=(N, 12)).astype(np.float64)
    X[:, 0] = 0.0                    # all-zero reference
    X[:, 1] = 0.0; X[17, 1] = 1.0    # single UMI singleton (nnz == 1)
    X[:, 2] = 0.0; X[17, 2] = 9.0    # single-spot spike (nnz == 1, high count)
    X[:, 3] = 5.0; X[17, 3] = 0.0    # anti-singleton (399 copies of 5, 1 copy of 0)
    X[:, 4] = rng.poisson(10.0, size=N).astype(np.float64) + 1.0  # all-nonzero (nnz == N, variable)
    disk = np.hypot(coords[:, 0] - 100.0, coords[:, 1] - 100.0) < 35.0
    X[disk, 4] += 15.0               # strong true SVG on an all-nonzero gene (like MALAT1)
    dec = SpatialComplex(coords, device="cpu", seed=0)

    # Count model path
    tb_c = find_svgs(dec, sp.csr_matrix(X), seed=0).table
    p_zero = float(tb_c.loc[0, "p_val"])
    for j in (1, 2, 3):
        assert float(tb_c.loc[j, "p_global"]) == 1.0
        assert float(tb_c.loc[j, "p_val"]) == p_zero
    assert float(tb_c.loc[4, "q_val"]) < 0.01

    # Continuous / log1p (depth-model off) path
    Xc = X.copy()
    Xc[:, 5:] = rng.standard_normal((N, 7))
    Xc[:, 0] = 0.0
    Xc[:, 1] = -1.0; Xc[17, 1] = 8.0
    Xc[:, 3] = 4.0; Xc[17, 3] = -2.0
    tb_f = find_svgs(dec, Xc, seed=0).table
    pf_zero = float(tb_f.loc[0, "p_val"])
    for j in (1, 3):
        assert float(tb_f.loc[j, "p_global"]) == 1.0
        assert float(tb_f.loc[j, "p_val"]) == pf_zero


def test_v080_transform_anndata_count_mode_rejects_negative_and_warns_continuous():
    """Verify transform_anndata() raises ValueError on negative z-scored data and warns on unrecoverable continuous data when fit in count mode."""
    import warnings
    ad = pytest.importorskip("anndata")

    rng = np.random.default_rng(8011)
    gx, gy = np.meshgrid(np.arange(15, dtype=float), np.arange(15, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    X_int = sp.csr_matrix(rng.poisson(3.0, size=(len(coords), 40)).astype(np.float32))
    gnames = [f"G{i}" for i in range(40)]
    a_fit = ad.AnnData(X=X_int.copy(), obsm={"spatial": coords.copy()})
    a_fit.var_names = gnames
    m = SOLSTICE(device="cpu", seed=0)
    m.fit_anndata(a_fit, n_domains=2, run_svgs=False)
    assert m._anndata_count_model_ is True

    Xd = X_int.toarray().astype(np.float64)
    X_z = ((Xd - Xd.mean(0)) / np.maximum(Xd.std(0), 1e-8)).astype(np.float32)
    a_neg = ad.AnnData(X=X_z, obsm={"spatial": coords.copy()})
    a_neg.var_names = gnames
    with pytest.raises(ValueError, match="negative values"):
        m.transform_anndata(a_neg)

    X_pos_cont = rng.gamma(2.0, 1.5, size=(len(coords), 40)).astype(np.float32)
    a_cont = ad.AnnData(X=X_pos_cont, obsm={"spatial": coords.copy()})
    a_cont.var_names = gnames
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        m.transform_anndata(a_cont)
    assert any("could not resolve" in str(w.message) for w in ws)

    # NaN in count mode must raise ValueError
    X_nan = X_pos_cont.copy()
    X_nan[0, 0] = np.nan
    a_nan = ad.AnnData(X=X_nan, obsm={"spatial": coords.copy()})
    a_nan.var_names = gnames
    with pytest.raises(ValueError, match="non-finite"):
        m.transform_anndata(a_nan)

    # Binary-fit -> valid binary-new transform_anndata() must emit ZERO warnings
    X_bin = sp.csr_matrix((rng.random((len(coords), 40)) < 0.3).astype(np.float32))
    a_b1 = ad.AnnData(X=X_bin.copy(), obsm={"spatial": coords.copy()})
    a_b1.var_names = gnames
    mb = SOLSTICE(device="cpu", seed=0)
    mb.fit_anndata(a_b1, n_domains=2, run_svgs=False)
    assert mb.domain_model_._binary_model_pg is not None
    with warnings.catch_warnings(record=True) as w_bin_tr:
        warnings.simplefilter("always")
        mb.transform_anndata(a_b1.copy())
    assert len(w_bin_tr) == 0, f"Unexpected warnings on binary transform_anndata: {[str(w.message) for w in w_bin_tr]}"


def test_v090_duplicate_coords_h0_and_svg_recall():
    """Duplicate coordinates must not collapse h0 or r_char to zero or destroy SVG recall."""
    rng = np.random.default_rng(901)
    gx, gy = np.meshgrid(np.arange(24, dtype=float), np.arange(24, dtype=float))
    c0 = np.column_stack([gx.ravel(), gy.ravel()])
    c_dup = np.vstack([c0, c0])
    dec_u = SpatialComplex(c0, device="cpu", seed=0)
    dec_d = SpatialComplex(c_dup, device="cpu", seed=0)
    assert dec_d.h0 > 0.5 * dec_u.h0 and np.isfinite(dec_d.h0)
    disk = np.hypot(c_dup[:, 0] - 11.5, c_dup[:, 1] - 11.5) <= 6.0
    rt = np.full((len(c_dup), 120), 2.0)
    rt[disk, :6] = 6.0
    rt[~disk, 6:12] = 6.0
    X = sp.csr_matrix(rng.poisson(rt).astype(np.float32))
    from solstice import find_svgs
    res = find_svgs(dec_d, X, seed=0)
    assert int(np.sum(res.table.iloc[:12]["q_val"] < 0.05)) == 12
    assert int(np.sum(res.table.iloc[12:]["q_val"] < 0.05)) <= 3


def test_v090_inf_transform_anndata_zero_warning_value_error():
    """Non-finite +Inf/-Inf in transform_anndata must raise ValueError with zero NumPy warnings."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(902)
    X = rng.poisson(2.0, (120, 12)).astype(np.float64)
    c = rng.uniform(0.0, 20.0, (120, 2))
    a = ad.AnnData(X.copy())
    a.obsm["spatial"] = c
    m = SOLSTICE(device="cpu", seed=0)
    m.fit_anndata(a, n_domains=2, run_svgs=False)
    for bad_v in (np.inf, -np.inf, np.nan):
        X2 = X.copy()
        X2[0, 0] = bad_v
        a2 = ad.AnnData(X2)
        a2.obsm["spatial"] = c
        import warnings as _w
        with _w.catch_warnings(record=True) as w:
            _w.simplefilter("always")
            with pytest.raises(ValueError):
                m.transform_anndata(a2)
            assert len(w) == 0, f"Unexpected warning for {bad_v}: {[str(x.message) for x in w]}"


def test_v090_canonical_sparse_duplicates_and_gini_autok_weak2():
    """Un-summed duplicate sparse entries are canonicalized; Gini self-doubling Kneedle keeps weak 2-domain at K=2."""
    # Mutant-killing sparse duplicate checks: 0.5 + 0.5 = 1.0 (integer after sum) and 1 + 1 = 2 (NOT binary!)
    X_half = sp.csr_matrix(([0.5, 0.5, 2.0], ([0, 0, 1], [0, 0, 1])), shape=(4, 4))
    X_half.has_canonical_format = False
    X_two = sp.csr_matrix(([1.0, 1.0], ([0, 0], [0, 0])), shape=(4, 4))
    X_two.has_canonical_format = False
    from solstice.canonical import is_raw_integer_counts, is_binary_count_matrix
    assert is_raw_integer_counts(X_half)
    assert not is_binary_count_matrix(X_two)
    # Seed 103 over-split under v0.8.0's 0.15*base_jump rule; Gini self-doubling keeps K=2
    rng = np.random.default_rng(103)
    gx, gy = np.meshgrid(np.arange(40, dtype=float), np.arange(40, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()])
    y = (c[:, 1] >= 20.0).astype(int)
    dep = 1.0 + 4.0 * (c[:, 0] / 39.0)
    p = np.full((len(c), 60), 1.0 / 60.0)
    p[y == 0, :6] *= 1.45
    p[y == 1, 6:12] *= 1.45
    p /= p.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(dep[:, None] * 120.0 * p).astype(np.float32))
    res = SOLSTICE(device="cpu", seed=0).fit(X, c, n_domains=None)
    assert res.n_domains == 2
    assert adjusted_rand_score(y, res.domains) > 0.95


def test_islets_organoids_and_strays_keep_their_spacing():
    """300x12-cell islets, distant organoids, and stray cells keep true h0."""
    rng = np.random.default_rng(1001)
    # Permanent regression guards: 300 x 12-cell islets (spacing ~0.54, gap 151), two 200-um organoids, stray 1e9 cell!
    ix, iy = np.meshgrid(np.arange(15, dtype=float) * 151.0, np.arange(20, dtype=float) * 151.0)
    centers = np.column_stack([ix.ravel(), iy.ravel()])  # 300 islets
    islets = np.vstack([ctr[None, :] + rng.uniform(0.0, 2.5, (12, 2)) for ctr in centers])
    dec_isl = SpatialComplex(islets, device="cpu", seed=0)
    assert 0.2 <= dec_isl.h0 <= 1.2, f"300x12-cell islets corrupted h0={dec_isl.h0}"
    org1 = rng.uniform(0.0, 200.0, (250, 2))
    org2 = rng.uniform(0.0, 200.0, (250, 2)) + np.array([22000.0, 10000.0])
    dec_org = SpatialComplex(np.vstack([org1, org2]), device="cpu", seed=0)
    assert 2.0 <= dec_org.h0 <= 25.0, f"Distant organoids corrupted h0={dec_org.h0}"
    dec_st = SpatialComplex(np.vstack([org1, np.array([[1e9, 1e9]])]), device="cpu", seed=0)
    assert 2.0 <= dec_st.h0 <= 25.0, f"Stray 1e9 cell corrupted h0={dec_st.h0}"


def test_v0100_multisample_noncount_bennett_nnz1_and_3d_coarsen_warning():
    """Multi-sample non-count Bennett masks single-cell sample spikes; 3D NyquistGrid warns on coarsening."""
    import warnings as _w
    from solstice import find_svgs
    from solstice.geometry import NyquistGrid
    rng = np.random.default_rng(1002)
    gx, gy = np.meshgrid(np.arange(25, dtype=float), np.arange(25, dtype=float))
    c_s = np.column_stack([gx.ravel(), gy.ravel()])
    coords = np.vstack([c_s, c_s])
    samples = np.array([0] * len(c_s) + [1] * len(c_s))
    X = rng.normal(0.0, 0.05, size=(len(coords), 20)).astype(np.float32)
    X[:len(c_s), 0] = 0.0; X[312, 0] = 25.0
    dec = SpatialComplex(coords, samples=samples, device="cpu", seed=0)
    res = find_svgs(dec, X, seed=0)
    assert float(res.pvals[0]) > 0.10
    c3 = rng.uniform(0.0, 200.0, size=(120, 3))
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        ng = NyquistGrid(c3, h0=1.0, L_omega=300.0, max_dim=64)
        assert ng.dx > 1.0
        assert any(issubclass(x.category, UserWarning) and "coarsening" in str(x.message) for x in caught)


def test_v0100_depth_invariant_x_solstice_and_zero_drift_transform():
    """BV exposure-ratio X_solstice eliminates 3x-thinning batch separation and preserves exact zero-drift transform()."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    rng = np.random.default_rng(1012)
    gx, gy = np.meshgrid(np.arange(20, dtype=float), np.arange(20, dtype=float))
    c_s = np.column_stack([gx.ravel(), gy.ravel()])
    y_dom = (c_s[:, 0] >= 10.0).astype(int) + 2 * (c_s[:, 1] >= 10.0).astype(int)
    rates = np.full((len(c_s), 60), 1.5)
    for k in range(4):
        rates[y_dom == k, k * 10 : (k + 1) * 10] = 6.0
    X_A = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    X_B = sp.csr_matrix(rng.binomial(X_A.toarray().astype(np.int64), 1.0 / 3.0).astype(np.float32))
    X_2 = sp.vstack([X_A, X_B]).tocsr(); c_2 = np.vstack([c_s, c_s]); samp = np.array([0] * len(c_s) + [1] * len(c_s))
    m = SOLSTICE(device="cpu", seed=0)
    dr = m.fit(X_2, c_2, samples=samp, n_domains=4)
    En = dr.embedding_bv / np.maximum(np.linalg.norm(dr.embedding_bv, axis=1, keepdims=True), 1e-12)
    auc = float(np.mean(cross_val_score(LogisticRegression(max_iter=300), En, samp, cv=5, scoring="roc_auc")))
    assert auc < 0.65, f"X_solstice leaked 3x depth thinning: auc={auc:.4f}"
    tr = m.transform(X_2, c_2, samples_new=samp)
    assert np.max(np.abs(tr.embedding_bv - dr.embedding_bv)) < 1e-6
    assert np.max(np.abs(tr.embedding_h1 - dr.embedding_h1)) < 1e-6
    assert np.array_equal(tr.domains, dr.domains)


def test_v0100_multithreaded_transform_and_empty_cell_zero_everywhere():
    """Concurrent transform() across 8 threads is bit-identical; zero-count cells map to 0 both isolated and inside a slide."""
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(1020)
    gx, gy = np.meshgrid(np.arange(16, dtype=float), np.arange(16, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()])
    rates = np.full((len(c), 40), 1.5); rates[c[:, 0] >= 8.0, :10] = 6.0
    X0 = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    m = SOLSTICE(device="cpu", seed=0)
    m.fit(X0, c, n_domains=2)
    assert not hasattr(m.domain_model_, "_last_U_bv_raw")
    slides = [sp.csr_matrix(rng.poisson(rates * (0.5 + 0.3 * i)).astype(np.float32)) for i in range(4)]
    refs = [m.transform(Xs, c).embedding_bv.copy() for Xs in slides]
    def _worker(idx):
        return idx % 4, m.transform(slides[idx % 4], c).embedding_bv
    with ThreadPoolExecutor(max_workers=8) as ex:
        for s_id, emb in ex.map(_worker, range(24)):
            assert np.max(np.abs(emb - refs[s_id])) == 0.0
    tr_z1 = m.transform(sp.csr_matrix((1, 40), dtype=np.float32), np.array([[0.0, 0.0]]))
    assert float(np.linalg.norm(tr_z1.embedding_bv)) == 0.0
    c25 = np.column_stack([g.ravel() for g in np.meshgrid(np.arange(5, dtype=float), np.arange(5, dtype=float))])
    tr_z25 = m.transform(sp.csr_matrix((25, 40), dtype=np.float32), c25)
    assert float(np.max(np.abs(tr_z25.embedding_bv))) == 0.0
    X_patch = X0.tolil(); X_patch[:10, :] = 0.0; X_patch = X_patch.tocsr()
    tr_p = m.transform(X_patch, c)
    assert float(np.max(np.abs(tr_p.embedding_bv[:10]))) == 0.0


def test_v0100_single_csr_count_and_noncount_float64_parity_and_tiny_sparse_crossfit():
    """Single-CSR moments match X_csc to <1e-11 for both count and float32 non-count matrices; tiny sparse returns K=1."""
    from solstice.domains import DomainModel, _NullCenteredLog1pMatrix
    gx, gy = np.meshgrid(np.arange(72, dtype=float), np.arange(72, dtype=float))
    c = np.column_stack([gx.ravel(), gy.ravel()])
    dec = SpatialComplex(c, device="cpu", seed=0)
    dm = DomainModel(seed=0)
    X_sp = sp.random(len(c), 20, density=0.3, format="csr", random_state=42, dtype=np.float32)
    X_sp.data[:] = (X_sp.data * 100.0 + 500.0).astype(np.float32)
    mu_csr, _, w_csr = dm._compute_spatial_gene_weights(dec, X_sp, X_csc=None)
    mu_csc, _, w_csc = dm._compute_spatial_gene_weights(dec, X_sp, X_csc=X_sp.tocsc())
    assert np.max(np.abs(mu_csr - mu_csc)) < 1e-11
    assert np.max(np.abs(w_csr - w_csc)) < 1e-11
    rng = np.random.default_rng(1041)
    X_cnt = sp.csr_matrix(rng.poisson(1.2, (len(c), 24)).astype(np.float32))
    Xp_csr = _NullCenteredLog1pMatrix(X_cnt, dec.sample_indices, dec=dec, section_of_cell=dec.sample_codes)
    assert Xp_csr.S_csc is None
    mu_c1, _, w_c1 = dm._compute_spatial_gene_weights(dec, Xp_csr)
    Xp_csc = _NullCenteredLog1pMatrix(X_cnt, dec.sample_indices, dec=dec, section_of_cell=dec.sample_codes)
    Xp_csc.S_csc = Xp_csc.X_csc = Xp_csc.S_csr.tocsc()
    mu_c2, _, w_c2 = dm._compute_spatial_gene_weights(dec, Xp_csc)
    assert np.max(np.abs(mu_c1 - mu_c2)) < 1e-11
    assert np.max(np.abs(w_c1 - w_c2)) < 1e-11
    c_sm = c[:80]
    X_tiny = sp.lil_matrix((80, 10), dtype=np.float32); X_tiny[0, 0] = 3.0; X_tiny[1, 1] = 3.0
    assert SOLSTICE(device="cpu", seed=0).fit(X_tiny.tocsr(), c_sm, n_domains=None).n_domains == 1


def test_e2_loop2_binary_iv_cloglog_depth_block_null_and_signal():
    """IV monotone-concave cloglog achieves K=1 & 0 SVG FPs under 5x NB-overdispersed binary depth block while preserving true spatial signal."""
    from solstice import DomainModel, find_svgs
    rng = np.random.default_rng(2026)
    gx, gy = np.meshgrid(np.arange(30, dtype=float), np.arange(30, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    N, G = len(coords), 120
    # NB-overdispersed counts with strong cell-level biological size L_orig AND 5x spatial capture step
    L_orig = rng.lognormal(mean=0.0, sigma=0.6, size=N)
    p_gene = rng.uniform(0.5, 4.0, size=G)
    alpha_g = rng.uniform(1.0, 3.0, size=G)
    capture = np.where(coords[:, 0] < 15.0, 0.20, 1.0)
    mu = (L_orig * capture)[:, None] * p_gene[None, :]
    # Gamma-Poisson NB draw -> binarize to {0, 1}
    rate = rng.gamma(shape=1.0 / alpha_g[None, :], scale=mu * alpha_g[None, :])
    X_bin = (rng.poisson(rate) > 0).astype(np.float32)
    X_sp = sp.csr_matrix(X_bin)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dom = DomainModel(seed=0).fit(dec, X_sp, n_domains=None)
    svg = find_svgs(dec, X_sp, seed=0)
    assert dom.n_domains == 1
    assert int((svg.qvals < 0.05).sum()) == 0
    # Add 4 true spatial binary genes (orthogonal y-gradient, strong contrast) and verify recovery
    X_sig = X_bin.copy()
    for g_idx in range(4):
        prob_s = np.where(coords[:, 1] < 15.0, 0.05, 0.70) * np.where(coords[:, 0] < 15.0, 0.5, 1.0)
        X_sig[:, g_idx] = (rng.random(N) < prob_s).astype(np.float32)
    svg_s = find_svgs(dec, sp.csr_matrix(X_sig), seed=0)
    assert int((svg_s.qvals[:4] < 0.05).sum()) == 4
    assert int((svg_s.qvals[4:] < 0.05).sum()) <= 1


def test_e2_loop2_binary_iv_cloglog_saturated_guard_and_transform():
    """All-ones rows/columns and all-zero rows in binary matrices never produce NaN/-inf and keep exact transform parity."""
    from solstice import DomainModel, find_svgs
    rng = np.random.default_rng(368)
    gx, gy = np.meshgrid(np.arange(20, dtype=float), np.arange(15, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    B = (rng.random((len(coords), 40)) < 0.35).astype(np.float32)
    B[:15, :] = 1.0
    B[:, :4] = 1.0
    B[15:20, :] = 0.0
    B_sp = sp.csr_matrix(B)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dom = DomainModel(seed=0).fit(dec, B_sp, n_domains=None)
    svg = find_svgs(dec, B_sp, seed=0)
    assert dom.n_domains == 1
    assert int((svg.qvals < 0.05).sum()) == 0
    assert bool(np.all(np.isfinite(svg.pvals)))
    assert bool(np.all(np.isfinite(dom.embedding_bv)))
    # Non-null transform parity on saturated binary matrix
    B_sig = B.copy()
    B_sig[coords[:, 0] < 10.0, 4:20] = (rng.random(((coords[:, 0] < 10.0).sum(), 16)) < 0.80).astype(np.float32)
    B_sig[coords[:, 0] >= 10.0, 4:20] = (rng.random(((coords[:, 0] >= 10.0).sum(), 16)) < 0.10).astype(np.float32)
    dm = DomainModel(seed=0)
    fit_b = dm.fit(dec, sp.csr_matrix(B_sig), n_domains=2)
    tr = dm.transform(dec, sp.csr_matrix(B_sig))
    assert bool(np.all(np.isfinite(tr.embedding_bv)))
    assert float(np.max(np.abs(fit_b.embedding_bv - tr.embedding_bv))) < 1e-8
    assert np.array_equal(fit_b.domains, tr.domains)


def test_e2_loop2_ltz_3moment_skewed_spatperm_zero_fp():
    """3-moment Liu-Tang-Zhang quadratic form calibration achieves zero false positives on heavy-tailed spatially permuted counts."""
    from solstice import find_svgs
    rng = np.random.default_rng(77)
    gx, gy = np.meshgrid(np.arange(24, dtype=float), np.arange(24, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    N, G = len(coords), 150
    # Heavy-tailed skewed NB(alpha=4.0) counts -> spatially permuted across 3 seeds
    mu = rng.uniform(0.05, 1.5, size=(1, G)) * rng.lognormal(0.0, 0.5, size=(N, 1))
    rate = rng.gamma(shape=0.25, scale=4.0 * mu)
    X_base = sp.csr_matrix(rng.poisson(rate).astype(np.float32))
    dec = SpatialComplex(coords, device="cpu", seed=0)
    total_fp = 0
    for sd in range(3):
        rp = np.random.default_rng(100 + sd).permutation(N)
        sv = find_svgs(dec, X_base[rp], seed=0)
        total_fp += int((sv.qvals < 0.05).sum())
    assert total_fp == 0


def test_e2_loop2_cuda_cpu_svg_fastpath_parity():
    """When CUDA is available, GPU fast-paths (EB-IVW, resolvent loop, batched Welch FFT) match CPU find_svgs."""
    torch = pytest.importorskip("torch")
    from solstice import find_svgs
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    rng = np.random.default_rng(99)
    gx, gy = np.meshgrid(np.arange(25, dtype=float), np.arange(25, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    N, G = len(coords), 60
    mu = np.full((N, G), 0.6, dtype=np.float64)
    mu[coords[:, 0] < 12.0, :15] = 2.5
    X = sp.csr_matrix(rng.poisson(mu).astype(np.float32))
    sv_cpu = find_svgs(SpatialComplex(coords, device="cpu", seed=0), X, seed=0)
    sv_gpu = find_svgs(SpatialComplex(coords, device="cuda", seed=0), X, seed=0)
    assert np.array_equal(sv_cpu.qvals < 0.05, sv_gpu.qvals < 0.05)
    lp_c = -np.log10(np.clip(sv_cpu.pvals, 1e-300, 1.0))
    lp_g = -np.log10(np.clip(sv_gpu.pvals, 1e-300, 1.0))
    assert float(np.corrcoef(lp_c, lp_g)[0, 1]) > 0.9999


def test_direct_solstice_fit_recovers_cp10k_log1p_depth_null():
    """Direct SOLSTICE.fit() and find_svgs() recover verified CP10k+log1p float32 counts so depth gradients yield K=1 and 0 SVGs."""
    rng = np.random.default_rng(919)
    gx, gy = np.meshgrid(np.arange(24.0), np.arange(24.0))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (24 * 24, 2))
    depth = np.where(c[:, 0] >= 12.0, 150.0, 30.0)
    p = rng.dirichlet(np.ones(80))
    C = rng.poisson(np.outer(depth, p)).astype(np.float32)
    rs = np.maximum(C.sum(axis=1, keepdims=True), 1.0)
    X_log1p = sp.csr_matrix(np.log1p(C / rs * 1e4).astype(np.float32))
    m = SOLSTICE(device="cpu", seed=0)
    r = m.fit(X_log1p, c, n_domains=None)
    assert r.n_domains == 1, f"Direct SOLSTICE.fit(CP10k+log1p) leaked depth into K={r.n_domains}"
    assert np.array_equal(m.transform(X_log1p, c).domains, r.domains)
    sv = m.find_svgs(X_log1p)
    assert int((sv.table["q_val"] < 0.05).sum()) == 0


def test_maybe_recover_counts_empty_and_shallow_prefix_dense_sparse_shuffle():
    """maybe_recover_counts is mathematically equivalent to recover_exact_counts across empty/1-UMI prefixes, dense/sparse layouts, and row shuffles."""
    rng = np.random.default_rng(2026)
    gx, gy = np.meshgrid(np.arange(50.0), np.arange(40.0))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.05, (2000, 2))
    ord_x = np.argsort(c[:, 0], kind="stable")
    c = c[ord_x]

    # Case 1: empty600_dense vs empty600_sparse (600 empty left spots + 30/200 depth step)
    dep1 = np.where(c[:, 0] >= 35.0, 200.0, 30.0)
    C1 = rng.poisson(np.outer(dep1, rng.dirichlet(np.ones(120)))).astype(np.float32)
    C1[:600] = 0.0
    Xl1_d = np.log1p(C1 / np.maximum(C1.sum(1, keepdims=True), 1.0) * 1e4).astype(np.float32)
    Xl1_s = sp.csr_matrix(Xl1_d)
    perm1 = rng.permutation(len(c))
    m1d = SOLSTICE(device="cpu", seed=0); r1d = m1d.fit(Xl1_d, c, n_domains=None); sv1d = m1d.find_svgs(Xl1_d)
    m1s = SOLSTICE(device="cpu", seed=0); r1s = m1s.fit(Xl1_s, c, n_domains=None); sv1s = m1s.find_svgs(Xl1_s)
    m1p = SOLSTICE(device="cpu", seed=0); r1p = m1p.fit(Xl1_d[perm1], c[perm1], n_domains=None); sv1p = m1p.find_svgs(Xl1_d[perm1])
    assert r1d.n_domains == 1 and r1s.n_domains == 1 and r1p.n_domains == 1
    assert int((sv1d.table["q_val"] < 0.05).sum()) == 0
    assert int((sv1s.table["q_val"] < 0.05).sum()) == 0
    assert int((sv1p.table["q_val"] < 0.05).sum()) == 0

    # Case 2: shallow600_max1_sparse (600 low-x 1-UMI spots + 30/200 depth step, unshuffled & row-shuffled)
    dep2 = np.where(c[:, 0] >= 35.0, 200.0, 30.0)
    C2 = rng.poisson(np.outer(dep2, rng.dirichlet(np.ones(200)))).astype(np.float32)
    C2[:600] = 0.0
    C2[np.arange(600), rng.integers(0, 200, size=600)] = 1.0
    Xl2_s = sp.csr_matrix(np.log1p(C2 / np.maximum(C2.sum(1, keepdims=True), 1.0) * 1e4).astype(np.float32))
    perm2 = rng.permutation(len(c))
    m2 = SOLSTICE(device="cpu", seed=0); r2 = m2.fit(Xl2_s, c, n_domains=None); sv2 = m2.find_svgs(Xl2_s)
    m2p = SOLSTICE(device="cpu", seed=0); r2p = m2p.fit(Xl2_s[perm2], c[perm2], n_domains=None); sv2p = m2p.find_svgs(Xl2_s[perm2])
    assert r2.n_domains == 1 and r2p.n_domains == 1
    assert int((sv2.table["q_val"] < 0.05).sum()) == 0
    assert int((sv2p.table["q_val"] < 0.05).sum()) == 0


def test_maybe_recover_counts_r3_diffuse1umi_visiumhd_linear_and_explicit_zero_csr():
    """maybe_recover_counts matches recover_exact_counts on diffuse 1-UMI, Visium HD 2um, linear CP10k ties, and explicit-zero CSR."""
    from solstice.canonical import maybe_recover_counts, recover_exact_counts

    rng = np.random.default_rng(20261226)
    gx, gy = np.meshgrid(np.arange(50.0), np.arange(40.0))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.05, (2000, 2))
    c = c[np.argsort(c[:, 0], kind="stable")]

    # Case A: 600 diffuse 1-UMI rows (nnz=15) + 1400 multi-level rows (nnz=8) under spatial depth gradient
    C_a = np.zeros((2000, 120), dtype=np.float32)
    for i in range(600):
        C_a[i, rng.choice(120, size=15, replace=False)] = 1.0
    for i in range(600, 2000):
        cols = rng.choice(120, size=8, replace=False)
        C_a[i, cols] = 1.0
        C_a[i, cols[:2]] = rng.integers(2, 6, size=2)
    Xl_a = np.log1p(C_a / np.maximum(C_a.sum(1, keepdims=True), 1.0) * 1e4).astype(np.float32)
    assert recover_exact_counts(Xl_a)[1].get("verified", False)
    assert maybe_recover_counts(Xl_a)[1] is True
    assert maybe_recover_counts(sp.csr_matrix(Xl_a))[1] is True
    assert SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(Xl_a), c, n_domains=None).n_domains == 1

    # Case B: Visium HD 2um-like sparse Poisson depth null (0.4 -> 1.8 UMIs/bin across 1,500 genes)
    rng_hd = np.random.default_rng(31415)
    gxh, gyh = np.meshgrid(np.arange(100.0), np.arange(80.0))
    ch = np.column_stack([gxh.ravel(), gyh.ravel()])
    dep_h = np.where(ch[:, 0] >= 50.0, 1.8, 0.4)
    p_h = rng_hd.dirichlet(np.ones(1500))
    C_hd = rng_hd.poisson(np.outer(dep_h, p_h)).astype(np.float32)
    Xl_hd = sp.csr_matrix(np.log1p(C_hd / np.maximum(C_hd.sum(1, keepdims=True), 1.0) * 1e4).astype(np.float32))
    assert recover_exact_counts(Xl_hd)[1].get("verified", False)
    assert maybe_recover_counts(Xl_hd)[1] is True

    # Case C: Exact linear CP10k tie (rsum == 10000.0, nnz == 8) row-shuffle invariance
    C_c = np.zeros((2000, 80), dtype=np.float32)
    for i in range(600):
        C_c[i, rng.choice(80, size=8, replace=False)] = 1.0
    for i in range(600, 2000):
        cols = rng.choice(80, size=8, replace=False)
        C_c[i, cols] = np.array([4, 4, 2, 2, 1, 1, 1, 1], dtype=np.float32)
    Xlin = sp.csr_matrix((C_c / C_c.sum(1, keepdims=True) * 1e4).astype(np.float32))
    perm = rng.permutation(2000)
    assert maybe_recover_counts(Xlin)[1] is True
    assert maybe_recover_counts(Xlin[perm].tocsr())[1] is True

    # Case D: Dense vs unpruned explicit-zero CSR parity on bit-identical matrix
    dep_d = np.where(c[:, 0] >= 25.0, 200.0, 30.0)
    C_d = rng.poisson(np.outer(dep_d, rng.dirichlet(np.ones(200)))).astype(np.float32)
    C_d[:520] = 0.0
    C_d[np.arange(520), rng.integers(0, 200, size=520)] = 1.0
    Xl_d = np.log1p(C_d / np.maximum(C_d.sum(1, keepdims=True), 1.0) * 1e4).astype(np.float32)
    rows_z = np.repeat(np.arange(520, dtype=np.int32), 40)
    cols_z = np.tile(np.arange(40, dtype=np.int32), 520)
    Xl_ez = sp.csr_matrix(Xl_d)
    Xl_ez = sp.csr_matrix(
        (np.concatenate([Xl_ez.data, np.zeros(len(rows_z), dtype=np.float32)]), (np.concatenate([Xl_ez.tocoo().row, rows_z]), np.concatenate([Xl_ez.tocoo().col, cols_z]))),
        shape=Xl_d.shape,
    )
    assert np.array_equal(Xl_ez.toarray(), Xl_d)
    assert maybe_recover_counts(Xl_d)[1] is True
    assert maybe_recover_counts(Xl_ez)[1] is True
    assert SOLSTICE(device="cpu", seed=0).fit(Xl_ez, c, n_domains=None).n_domains == 1


def test_recover_exact_counts_f32_promoted_to_f64_depth_null():
    """A float32 CP10k+log1p matrix promoted to float64 still recovers exact counts (K=1), while genuine continuous float64 does not."""
    from solstice.canonical import maybe_recover_counts

    rng = np.random.default_rng(851232)
    gx, gy = np.meshgrid(np.arange(40.0), np.arange(40.0))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (1600, 2))
    dep = np.where(c[:, 0] >= 20.0, 250.0, 25.0)
    C = rng.poisson(np.outer(dep, rng.dirichlet(np.ones(120)))).astype(np.float32)
    X_f32 = sp.csr_matrix(np.log1p(C / np.maximum(C.sum(1, keepdims=True), 1.0) * 1e4).astype(np.float32))
    X_f64_promoted = X_f32.astype(np.float64)
    assert maybe_recover_counts(X_f32)[1] is True
    assert maybe_recover_counts(X_f64_promoted)[1] is True
    assert SOLSTICE(device="cpu", seed=0).fit(X_f64_promoted, c, n_domains=None).n_domains == 1
    # Genuine full-precision float64 continuous data must NOT falsely recover as counts
    X_cont_f64 = np.abs(rng.normal(2.0, 0.5, (1600, 60))).astype(np.float64)
    assert maybe_recover_counts(X_cont_f64)[1] is False


def test_dual_krylov_subspace_parity_and_g2_edge():
    """Gene-side dual block-Krylov invokes gene-side path, spans 1_G, preserves cond=1e8, Vt orthonormality, rank-1 zeroing, column-perm invariance, and g=2."""
    from solstice.domains import _block_krylov_svd

    rng = np.random.default_rng(42)
    U_f, _ = np.linalg.qr(rng.standard_normal((20_000, 200)))
    v_const = np.ones(200) / np.sqrt(200.0)
    V_raw = rng.standard_normal((200, 200))
    V_raw[:, 0] = v_const
    V_f, _ = np.linalg.qr(V_raw)
    s_f = np.concatenate([[100.0], np.linspace(50.0, 1.0, 199)])
    rmat_calls = []
    def mm_f(V): return U_f @ (s_f[:, None] * (V_f.T @ V))
    def rmm_f(W):
        rmat_calls.append(W.shape)
        return V_f @ (s_f[:, None] * (U_f.T @ W))
    _, sf, Vtf = _block_krylov_svd(mm_f, rmm_f, 20_000, 200, 5, n_steps=6, extra=8)
    assert max(cols for _, cols in rmat_calls) <= 5 + 8
    assert abs(sf[0] - 100.0) < 1e-10
    assert abs(float(Vtf[0] @ v_const)) > 1.0 - 1e-10

    U_c, _ = np.linalg.qr(rng.standard_normal((20_000, 24)))
    V_c, _ = np.linalg.qr(rng.standard_normal((80, 24)))
    s_c10 = np.geomspace(1.0, 1e-8, 10)
    _, sc10, Vtc10 = _block_krylov_svd(
        lambda V: U_c[:, :10] @ (s_c10[:, None] * (V_c[:, :10].T @ V)),
        lambda W: V_c[:, :10] @ (s_c10[:, None] * (U_c[:, :10].T @ W)),
        20_000, 80, 10, n_steps=6, extra=8,
    )
    assert np.max(np.abs(sc10 - s_c10) / s_c10) < 1e-12
    assert np.linalg.norm(Vtc10 @ Vtc10.T - np.eye(10), ord=2) < 1e-12

    s_c24 = np.geomspace(1e3, 1e-6, 24)
    _, sc24, Vtc24 = _block_krylov_svd(
        lambda V: U_c @ (s_c24[:, None] * (V_c.T @ V)),
        lambda W: V_c @ (s_c24[:, None] * (U_c.T @ W)),
        20_000, 80, 16, n_steps=6, extra=8,
    )
    assert np.max(np.abs(sc24 - s_c24[:16]) / s_c24[:16]) < 1e-12
    assert np.linalg.norm(Vtc24 @ Vtc24.T - np.eye(16), ord=2) < 1e-12

    U_fr, _ = np.linalg.qr(rng.standard_normal((20_000, 80)))
    V_fr, _ = np.linalg.qr(rng.standard_normal((80, 80)))
    s_fr = np.concatenate([np.geomspace(1.0, 1e-8, 10), np.geomspace(1e-11, 1e-13, 70)])
    _, sfr, Vtfr = _block_krylov_svd(
        lambda V: U_fr @ (s_fr[:, None] * (V_fr.T @ V)),
        lambda W: V_fr @ (s_fr[:, None] * (U_fr.T @ W)),
        20_000, 80, 10, n_steps=6, extra=8,
    )
    assert np.max(np.abs(sfr - s_fr[:10]) / s_fr[:10]) < 1e-12
    assert np.linalg.norm(Vtfr @ Vtfr.T - np.eye(10), ord=2) < 1e-12

    u1 = rng.standard_normal(16_385); u1 /= np.linalg.norm(u1)
    v1 = rng.standard_normal(50); v1 /= np.linalg.norm(v1)
    _, s_r1, _ = _block_krylov_svd(
        lambda V: np.outer(u1, 7.5 * (v1 @ V)),
        lambda W: np.outer(v1, 7.5 * (u1 @ W)),
        16_385, 50, 4, n_steps=6, extra=8,
    )
    assert abs(s_r1[0] - 7.5) < 1e-12 and int(np.sum(s_r1 > 1e-9 * s_r1[0])) == 1

    An = rng.standard_normal((20_000, 120))
    perm = rng.permutation(120)
    Ap = An[:, perm]
    Un1, sn1, _ = _block_krylov_svd(lambda V: An @ V, lambda W: An.T @ W, 20_000, 120, 8, n_steps=6, extra=8)
    Un2, sn2, _ = _block_krylov_svd(lambda V: Ap @ V, lambda W: Ap.T @ W, 20_000, 120, 8, n_steps=6, extra=8)
    assert float(np.max(np.abs(sn1 - sn2))) < 1e-11
    assert float(np.linalg.norm(Un1 - Un2 @ (Un2.T @ Un1), ord=2)) < 1e-10

    A2 = rng.standard_normal((20_000, 2))
    _, s2, _ = _block_krylov_svd(lambda V: A2 @ V, lambda W: A2.T @ W, 20_000, 2, 2, n_steps=4, extra=4)
    _, s2_ref, _ = np.linalg.svd(A2, full_matrices=False)
    assert s2.shape == (2,)
    assert np.max(np.abs(s2 - s2_ref) / s2_ref) < 1e-12
