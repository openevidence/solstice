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


def _inject_csc_edge_cases(
    mat_csc: sp.csc_matrix,
    col_zero: int,
    zero_rows: list[int],
    col_dup: int,
    dup_rows: list[int],
    dup_half_val: float,
) -> sp.csc_matrix:
    d_parts, i_parts = [], []
    indptr = [0]
    for j in range(mat_csc.shape[1]):
        s0, s1 = int(mat_csc.indptr[j]), int(mat_csc.indptr[j + 1])
        dj = mat_csc.data[s0:s1].copy()
        ij = mat_csc.indices[s0:s1].copy()
        if j == col_zero:
            ij = np.concatenate([ij, np.asarray(zero_rows, dtype=ij.dtype)])
            dj = np.concatenate([dj, np.zeros(len(zero_rows), dtype=dj.dtype)])
        elif j == col_dup:
            for rr in dup_rows:
                dj[ij == rr] = dup_half_val
            ij = np.concatenate([ij, np.asarray(dup_rows, dtype=ij.dtype)])
            dj = np.concatenate([dj, np.full(len(dup_rows), dup_half_val, dtype=dj.dtype)])
        d_parts.append(dj)
        i_parts.append(ij)
        indptr.append(indptr[-1] + len(dj))
    out = sp.csc_matrix(
        (np.concatenate(d_parts), np.concatenate(i_parts), np.asarray(indptr, dtype=np.int32)),
        shape=mat_csc.shape,
    )
    out.has_canonical_format = False
    return out


def test_sparse_explicit_zeros_duplicates_and_dense_parity():
    """Verify explicit stored zeros, duplicate CSC coords, and dense/sparse parity (including >256-row chunking)."""
    rng = np.random.default_rng(7313)
    xs, ys = np.meshgrid(np.arange(20, dtype=float) * 10.0, np.arange(20, dtype=float) * 10.0)
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    N = len(coords)
    dec = SpatialComplex(coords, device="cpu", seed=0)

    X_bg = rng.poisson(2.0, size=(N, 20)).astype(np.float32)
    X_extra = np.zeros((N, 2), dtype=np.float32)
    X_extra[0, 0] = 1.0  # col 20: singleton with explicit stored zeros
    X_extra[0, 1] = 1.0  # col 21: singleton written as duplicate (0, 21) entries summing to 1.0
    X_dn = np.hstack([X_bg, X_extra])

    from solstice.svg import _col_nnz_from_csc

    X_sp = _inject_csc_edge_cases(sp.csc_matrix(X_dn), 20, [1, 2], 21, [0], 0.5)
    assert int(X_sp.indptr[21] - X_sp.indptr[20]) == 3
    assert int(X_sp.indptr[22] - X_sp.indptr[21]) == 2
    assert not X_sp.has_canonical_format
    nnz_direct = _col_nnz_from_csc(X_sp)
    assert int(nnz_direct[20]) == 1 and int(nnz_direct[21]) == 1
    assert int(X_sp.indptr[22] - X_sp.indptr[21]) == 2

    X_log_dn = np.log1p(X_dn)
    X_log_sp = _inject_csc_edge_cases(sp.csc_matrix(X_log_dn), 20, [1, 2], 21, [0], 0.5 * float(np.log1p(1.0)))

    # Single-sample: explicit zeros, duplicate coords, CSR path, multi-batch (batch_genes=7), and sparse/dense parity
    for label, X_cur_sp, X_cur_dn in [
        ("count", X_sp, X_dn),
        ("count_csr", X_sp.tocsr(), X_dn),
        ("log1p", X_log_sp, X_log_dn),
    ]:
        r_sp = find_svgs(dec, X_cur_sp, batch_genes=7, seed=0)
        r_dn = find_svgs(dec, X_cur_dn, batch_genes=7, seed=0)
        assert np.allclose(r_sp.pvals[20:], 0.95, atol=1e-12), f"{label} sparse escaped: {r_sp.pvals[20:]}"
        assert np.allclose(r_dn.pvals[20:], 0.95, atol=1e-12), f"{label} dense escaped: {r_dn.pvals[20:]}"
        assert np.allclose(r_sp.pvals, r_dn.pvals, atol=1e-12), f"{label} sparse/dense pval mismatch"
        assert np.allclose(r_sp.qvals, r_dn.qvals, atol=1e-12), f"{label} sparse/dense qval mismatch"

    # Multi-sample with non-sorted sample order (["B"]*200 + ["A"]*200) to verify sample_codes/sample_indices alignment
    samples = np.array(["B"] * 200 + ["A"] * 200)
    dec_ms = SpatialComplex(coords, samples=samples, device="cpu", seed=0)
    X_ms_dn = X_dn.copy()
    X_ms_dn[200:, 20:] = 0.0
    X_ms_dn[200, 20] = 1.0  # col 20: nnz=1 in B and nnz=1 in A
    X_ms_dn[200, 21] = 1.0  # col 21: nnz=1 in B and nnz=1 in A
    X_ms_sp = _inject_csc_edge_cases(sp.csc_matrix(X_ms_dn), 20, [1, 201], 21, [0, 200], 0.5)
    X_ms_log_dn = np.log1p(X_ms_dn)
    X_ms_log_sp = _inject_csc_edge_cases(
        sp.csc_matrix(X_ms_log_dn), 20, [1, 201], 21, [0, 200], 0.5 * float(np.log1p(1.0))
    )
    for label, X_cur_sp, X_cur_dn in [("ms_count", X_ms_sp, X_ms_dn), ("ms_log1p", X_ms_log_sp, X_ms_log_dn)]:
        r_sp = find_svgs(dec_ms, X_cur_sp, batch_genes=7, seed=0)
        r_dn = find_svgs(dec_ms, X_cur_dn, batch_genes=7, seed=0)
        assert np.allclose(r_sp.pvals[20:], 0.95, atol=1e-12), f"{label} sparse escaped: {r_sp.pvals[20:]}"
        assert np.allclose(r_dn.pvals[20:], 0.95, atol=1e-12), f"{label} dense escaped: {r_dn.pvals[20:]}"
        assert np.allclose(r_sp.pvals, r_dn.pvals, atol=1e-12), f"{label} sparse/dense pval mismatch"
        assert np.allclose(r_sp.qvals, r_dn.qvals, atol=1e-12), f"{label} sparse/dense qval mismatch"
