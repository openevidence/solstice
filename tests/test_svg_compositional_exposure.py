"""Regression tests for unbalanced compositional exposure calibration in count-model find_svgs."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp

from solstice import SpatialComplex, find_svgs


def test_unbalanced_compositional_svg_exposure_controls_null_genes():
    """Strong unbalanced spatial upregulation in 10 true genes must not trigger false SVG calls on unchanged background."""
    for tag, lt1, lb1 in [
        ("half_5_vs_1.5", 5.0, 5.0),
        ("half_10_vs_1.5", 10.0, 10.0),
        ("quad_5_vs_1.5", 5.0, 1.5),
    ]:
        rng = np.random.default_rng(42)
        N, G = 4000, 200
        coords = np.column_stack([rng.uniform(0.0, 100.0, N), rng.uniform(0.0, 50.0, N)])
        left = coords[:, 0] < 50.0
        top = coords[:, 1] >= 25.0
        rates = np.full((N, G), 1.5, dtype=np.float64)
        rates[left & top, 0:10] = lt1
        rates[left & (~top), 0:10] = lb1
        X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
        dec = SpatialComplex(coords, device="cpu", seed=0)
        res = find_svgs(dec, X, seed=0)
        tp = int(np.sum(res.qvals[:10] < 0.05))
        fp = int(np.sum(res.qvals[10:] < 0.05))
        assert res.exposure_mode == "null_genes", f"{tag}: expected null_genes exposure, got {res.exposure_mode}"
        assert tp == 10, f"{tag}: missed true SVGs: {tp}/10"
        assert fp <= 2, f"{tag}: compositional recoil inflated false SVGs: {fp}/190"


def test_pure_null_stays_raw_and_column_order_invariant():
    """Pure depth nulls leave exposure_mode='raw' and unbalanced exposure refinement is column-permutation invariant."""
    rng = np.random.default_rng(7320)
    N, G = 1600, 120
    xs, ys = np.meshgrid(np.arange(40, dtype=float) * 10.0, np.arange(40, dtype=float) * 10.0)
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    dep = np.where(coords[:, 0] < 200.0, 500.0, 2000.0)
    pg = rng.dirichlet(np.full(G, 1.0))
    X_null = sp.csr_matrix(rng.poisson(dep[:, None] * pg[None, :]).astype(np.float32))
    dec = SpatialComplex(coords, device="cpu", seed=0)
    res_null = find_svgs(dec, X_null, seed=0)
    assert res_null.exposure_mode == "raw"
    assert int(np.sum(res_null.qvals < 0.05)) == 0

    rates = np.full((N, G), 1.5, dtype=np.float64)
    rates[coords[:, 0] < 200.0, :12] = 10.0
    X_unb = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    perm = rng.permutation(G)
    r0 = find_svgs(dec, X_unb, seed=0)
    rp = find_svgs(dec, X_unb[:, perm], seed=0)
    inv_perm = np.argsort(perm)
    assert r0.exposure_mode == "null_genes"
    assert float(np.max(np.abs(r0.pvals - rp.pvals[inv_perm]))) < 1e-10
    assert int(np.sum(r0.qvals[:12] < 0.05)) == 12
    assert int(np.sum(r0.qvals[12:] < 0.05)) <= 2


def test_dense_input_sparse_finiteness_and_svg_dense_panel():
    """Verify dense ndarray parity, finite p-values when lib_null==0 on SVG-positive cells, and dense SVG panel boundaries."""
    rng = np.random.default_rng(7321)
    xs, ys = np.meshgrid(np.arange(30, dtype=float) * 10.0, np.arange(30, dtype=float) * 10.0)
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    N, G = len(coords), 100
    dec = SpatialComplex(coords, device="cpu", seed=0)

    # 1. Dense ndarray matches sparse CSR exactly on unbalanced shift
    rates = np.full((N, G), 1.5, dtype=np.float64)
    rates[coords[:, 0] < 150.0, :10] = 8.0
    X_dn = rng.poisson(rates).astype(np.float32)
    r_sp = find_svgs(dec, sp.csr_matrix(X_dn), seed=0)
    r_dn = find_svgs(dec, X_dn, seed=0)
    assert r_dn.exposure_mode == "null_genes"
    assert np.allclose(r_sp.pvals, r_dn.pvals, atol=1e-12)

    # 2. Sparse SVG-heavy matrix with cells having counts only in SVG genes (lib_null == 0) stays finite
    rates_z = np.full((N, 60), 0.02, dtype=np.float64)
    rates_z[coords[:, 0] < 150.0, :15] = 0.8
    X_z = sp.csr_matrix(rng.poisson(rates_z).astype(np.float32))
    r_z = find_svgs(dec, X_z, seed=0)
    assert np.all(np.isfinite(r_z.pvals)) and np.all(np.isfinite(r_z.qvals))

    # 3. Balanced SVG-dense panel (70% SVGs split 28 left / 28 right + 24 nulls) stays on 'raw' without absorbing signal
    rates_bal = np.full((N, 80), 1.5, dtype=np.float64)
    rates_bal[coords[:, 0] < 150.0, :28] = 5.0
    rates_bal[coords[:, 0] >= 150.0, 28:56] = 5.0
    r_bal = find_svgs(dec, sp.csr_matrix(rng.poisson(rates_bal).astype(np.float32)), seed=0)
    assert r_bal.exposure_mode == "raw", f"Balanced 70% panel unexpectedly committed {r_bal.exposure_mode}"
    assert int(np.sum(r_bal.qvals[:56] < 0.05)) >= 50
    assert int(np.sum(r_bal.qvals[56:] < 0.05)) <= 4

    # 4. Co-directional 25% panel recovers 20/20 TP with <= 2/60 FP (vs 60/60 FP on raw)
    rates_25 = np.full((N, 80), 1.5, dtype=np.float64)
    rates_25[coords[:, 0] < 150.0, :20] = 5.0
    r_25 = find_svgs(dec, sp.csr_matrix(rng.poisson(rates_25).astype(np.float32)), seed=0)
    assert r_25.exposure_mode == "null_genes"
    assert int(np.sum(r_25.qvals[:20] < 0.05)) == 20
    assert int(np.sum(r_25.qvals[20:] < 0.05)) <= 2
