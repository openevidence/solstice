"""Regression tests verifying singleton (nnz <= 1) genes cannot trigger false focal SVG calls."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp

from solstice import SpatialComplex, find_svgs


def test_singleton_genes_on_unequal_area_cell_return_null_pvalues():
    """Single-spot genes (nnz=1) have exact permutation floor 1/N and return sentinel 0.95 instead of arcsinh GKF spikes."""
    rng = np.random.default_rng(7310)
    # Build a 2-density sheet (left spacing=10, right spacing=18, N ~ 3550) so the largest-area cell
    # carries >= 2x median M_diag (mirroring DLPFC 151673 row 1346 at 35,790 vs median 16,500).
    x1, y1 = np.meshgrid(np.arange(45, dtype=float) * 10.0, np.arange(60, dtype=float) * 10.0)
    x2, y2 = np.meshgrid(450.0 + np.arange(25, dtype=float) * 18.0, np.arange(34, dtype=float) * 18.0)
    c1 = np.column_stack([x1.ravel(), y1.ravel()])
    c2 = np.column_stack([x2.ravel(), y2.ravel()])
    coords = np.vstack([c1, c2]) + rng.uniform(-0.8, 0.8, (len(c1) + len(c2), 2))
    N = len(coords)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    big_row = int(np.argmax(dec.M_diag))
    assert dec.M_diag[big_row] >= 2.0 * float(np.median(dec.M_diag))

    X_bg = rng.poisson(2.0, size=(N, 50)).astype(np.float32)
    X_sing = np.zeros((N, 10), dtype=np.float32)
    X_sing[big_row, :] = 1.0
    X_cnt = sp.csr_matrix(np.hstack([X_bg, X_sing]))

    res_cnt = find_svgs(dec, X_cnt, seed=0)
    # Combined ACAT pvals and focal pk are both capped at SOLSTICE's 0.95 inactive sentinel
    assert np.allclose(res_cnt.pvals[50:], 0.95, atol=1e-12), f"Singleton count genes escaped guard: {res_cnt.pvals[50:]}"
    assert np.all(res_cnt.qvals[50:] >= 0.95)
    assert np.allclose(res_cnt.table["p_focal_gkf"].to_numpy()[50:], 0.95, atol=1e-12)

    # Same guard on continuous/log1p non-count input with single non-zero cell
    res_cont = find_svgs(dec, sp.csr_matrix(np.log1p(X_cnt.toarray())), seed=0)
    assert np.allclose(res_cont.pvals[50:], 0.95, atol=1e-12), f"Singleton continuous genes escaped guard: {res_cont.pvals[50:]}"
    assert np.all(res_cont.qvals[50:] >= 0.95)


def test_multisample_singleton_guard_and_nnz2_boundary():
    """Per-sample guard excludes nnz=1 per sample without suppressing true signal in another sample or returning NaN."""
    rng = np.random.default_rng(7312)
    xs, ys = np.meshgrid(np.arange(25, dtype=float) * 10.0, np.arange(25, dtype=float) * 10.0)
    c0 = np.column_stack([xs.ravel(), ys.ravel()])
    coords = np.vstack([c0, c0])
    samples = np.array(["A"] * len(c0) + ["B"] * len(c0))
    dec = SpatialComplex(coords, samples=samples, device="cpu", seed=0)

    X = rng.poisson(1.5, size=(len(coords), 24)).astype(np.float32)
    # Col 20: nnz=1 in sample A, real focal hotspot in sample B (must still be detected via B)
    X[: len(c0), 20] = 0.0
    X[0, 20] = 1.0
    hot_b = np.hypot(c0[:, 0] - 120.0, c0[:, 1] - 120.0) <= 30.0
    X[len(c0) :, 20] = 0.0
    X[len(c0) + np.flatnonzero(hot_b), 20] = 3.0
    # Col 21: nnz=1 in A and nnz=1 in B (per-sample nnz=1 -> excluded everywhere, finite sentinel 0.95)
    X[:, 21] = 0.0
    X[0, 21] = 1.0
    X[len(c0), 21] = 1.0
    # Col 22: nnz=2 in A (boundary case: stays active and finite)
    X[:, 22] = 0.0
    X[0, 22] = 1.0
    X[1, 22] = 1.0

    for label, X_in in [("count", sp.csr_matrix(X)), ("log1p", sp.csr_matrix(np.log1p(X)))]:
        res = find_svgs(dec, X_in, seed=0)
        assert np.all(np.isfinite(res.pvals)), f"{label}: non-finite pvals"
        assert float(res.qvals[20]) < 0.05, f"{label}: missed sample-B hotspot when A had nnz=1"
        assert np.isclose(res.pvals[21], 0.95, atol=1e-12), f"{label}: per-sample singleton escaped: {res.pvals[21]}"


def test_focal_multicell_hotspot_power_unaffected():
    """Positive control: true sparse multi-cell focal hotspot (nnz >= 2) remains detected."""
    rng = np.random.default_rng(7311)
    xs, ys = np.meshgrid(np.arange(30, dtype=float) * 10.0, np.arange(30, dtype=float) * 10.0)
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    N = len(coords)
    hot = np.hypot(coords[:, 0] - 150.0, coords[:, 1] - 150.0) <= 30.0
    rates = np.full((N, 30), 1.5, dtype=np.float64)
    rates[:, :3] = 0.01
    rates[hot, :3] = 0.6
    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    dec = SpatialComplex(coords, device="cpu", seed=0)
    res = find_svgs(dec, X, seed=0)
    assert int(np.sum(res.qvals[:3] < 0.05)) == 3
    assert int(np.sum(res.qvals[3:] < 0.05)) == 0
