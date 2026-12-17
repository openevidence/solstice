"""Regression tests for matrix-free sparse CCC and AnnData I/O fixes."""
from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from solstice import SOLSTICE, SpatialComplex
from solstice.anndata_io import _is_raw_integer_counts
from solstice.canonical import exact_mp_subspace, gcv_ridge_residual
from solstice.ccc import find_signaling


def _grid_coords(nx: int, ny: int, spacing: float = 10.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(nx) * spacing, np.arange(ny) * spacing)
    c = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    c += rng.uniform(-0.2 * spacing, 0.2 * spacing, size=c.shape)
    return c


def test_sparse_matrix_free_ccc_parity_with_dense():
    """Verify matrix-free sparse CCC transcriptome preparation matches dense reference."""
    from solstice.ccc import _prepare_sparse_transcriptome_state
    rng = np.random.default_rng(17)
    coords = _grid_coords(18, 18, seed=17)
    N, G = len(coords), 80
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dom = (coords[:, 0] > 90.0).astype(int)
    D_oh = np.eye(2, dtype=np.float64)[dom]
    W_geo = np.hstack([D_oh, (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-8)])

    X_raw = rng.poisson(0.4, size=(N, G)).astype(np.float64)
    X_raw[dom == 1, :15] += rng.poisson(2.5, size=(int(np.sum(dom == 1)), 15))
    X_raw[:, 15:25] += (coords[:, 0:1] / 180.0) * 1.5
    # Add non-spatial cell-type/program low-rank covariance so top PCs & MP subspace are well-conditioned
    Z_lat = rng.normal(0.0, 1.0, size=(N, 10))
    W_lat = rng.normal(0.0, 1.0, size=(10, G))
    X_raw = np.maximum(0.0, X_raw + np.maximum(0.0, Z_lat @ W_lat))
    X_csc = sp.csc_matrix(X_raw)

    st = _prepare_sparse_transcriptome_state(
        X_csc, W_geo, any_untargeted=True, control_neighborhood_composition=True, discover_downstream_program=True, seed=0
    )

    Y_res_dense, _ = gcv_ridge_residual(W_geo, X_raw, device="cpu")
    sd_dense = np.std(Y_res_dense, axis=0)
    Y_res_norm = np.where(sd_dense[None, :] > 1e-8, Y_res_dense / np.maximum(sd_dense[None, :], 1e-8), 0.0)

    # Check exact downstream projection parity for an arbitrary unit-variance instrument vector
    wn = rng.normal(0.0, 1.0, size=N)
    wn = (wn - wn.mean()) / wn.std()
    ds_dense = (wn @ Y_res_norm) / N
    wn_X = np.asarray(wn @ st["X_f64"], dtype=np.float64).ravel()
    ds_sparse = ((wn_X - (wn @ st["Wa"]) @ st["Beta"]) * st["inv_sd"]) / N
    assert np.allclose(ds_sparse, ds_dense, atol=1e-10, rtol=1e-10)

    # Check subspace singular value and OOF pool parity
    _, s_d, _ = np.linalg.svd(Y_res_norm, full_matrices=False)
    s_sp = np.linalg.svd(st["Y_pc_top"], compute_uv=False)
    assert np.allclose(s_sp, s_d[: len(s_sp)], rtol=1e-3, atol=1e-3)
    assert np.allclose(st["Y_pool_raw"], Y_res_norm[:, st["oof_pool_idx"]], atol=1e-10, rtol=1e-10)

    Z_dense, _ = exact_mp_subspace(X_raw, k_max=36, min_rank=8, max_rank=28, seed=0)
    assert st["Z_state"].shape == Z_dense.shape
    s_ang = np.linalg.svd(
        np.linalg.qr(st["Z_state"])[0].T @ np.linalg.qr(Z_dense)[0],
        compute_uv=False,
    )
    assert float(np.min(s_ang)) > 0.99


def test_large_sparse_ccc_avoids_full_densification(monkeypatch):
    """Ensure N * G > 1.2e8 sparse prior_free CCC never calls .toarray() on full (N, G)."""
    rng = np.random.default_rng(23)
    N, G = 5000, 25000  # 1.25e8 > 1.2e8 threshold
    coords = rng.uniform(0.0, 500.0, size=(N, 2)).astype(np.float32)
    dom = (coords[:, 0] > 250.0).astype(int)

    nnz_per_row = 12
    rows = np.repeat(np.arange(N, dtype=np.int32), nnz_per_row)
    cols = rng.integers(0, G, size=N * nnz_per_row, dtype=np.int32)
    vals = rng.exponential(1.0, size=N * nnz_per_row).astype(np.float32)
    X_sp = sp.csr_matrix((vals, (rows, cols)), shape=(N, G))

    orig_csr_toarray = sp.csr_matrix.toarray
    orig_csc_toarray = sp.csc_matrix.toarray
    large_densify_calls = []

    def guarded_csr_toarray(self, *args, **kwargs):
        if self.shape[0] * self.shape[1] > 50_000_000:
            large_densify_calls.append(self.shape)
            raise MemoryError(f"Attempted full densification of shape {self.shape}")
        return orig_csr_toarray(self, *args, **kwargs)

    def guarded_csc_toarray(self, *args, **kwargs):
        if self.shape[0] * self.shape[1] > 50_000_000:
            large_densify_calls.append(self.shape)
            raise MemoryError(f"Attempted full densification of shape {self.shape}")
        return orig_csc_toarray(self, *args, **kwargs)

    monkeypatch.setattr(sp.csr_matrix, "toarray", guarded_csr_toarray)
    monkeypatch.setattr(sp.csc_matrix, "toarray", guarded_csc_toarray)

    dec = SpatialComplex(coords, device="cpu", seed=0)
    res = find_signaling(
        dec,
        X_sp,
        dom,
        lr_pairs=[(0, 1, None)],
        prior_free=True,
        include_nonlinear=False,
        seed=0,
    )
    assert large_densify_calls == []
    assert res.downstream_matrix is not None
    assert res.downstream_matrix.shape == (1, G)
    assert np.all(np.isfinite(res.downstream_matrix))
    assert np.isfinite(float(res.table.loc[0, "p_val"]))


def test_is_raw_integer_counts_strided_sampling():
    """Low counts in the first few rows must not mask integer counts in later rows."""
    X = np.zeros((200, 20_000), dtype=np.float32)
    X[:3, :10] = 5.0
    X[10:, :100] = 200.0
    assert _is_raw_integer_counts(X) is True

    X_log = np.log1p(X)
    assert _is_raw_integer_counts(X_log) is False


def test_transform_anndata_missing_genes_and_lightweight_norm(monkeypatch):
    """Verify transform_anndata handles missing genes cleanly and fit_anndata avoids full adata.copy()."""
    rng = np.random.default_rng(5)
    coords = _grid_coords(20, 20, seed=5)
    N, G = len(coords), 40
    X = rng.poisson(2.0, size=(N, G)).astype(np.float32)
    X[coords[:, 0] > 100.0, :10] += 40.0
    adata = ad.AnnData(X=sp.csr_matrix(X))
    adata.obsm["spatial"] = coords
    adata.var_names = [f"G{i}" for i in range(G)]
    adata.uns["heavy_payload"] = "sentinel"

    copy_calls = []
    orig_copy = ad.AnnData.copy

    def tracked_copy(self, *args, **kwargs):
        if "heavy_payload" in self.uns:
            copy_calls.append("full_copy")
        return orig_copy(self, *args, **kwargs)

    monkeypatch.setattr(ad.AnnData, "copy", tracked_copy)

    m = SOLSTICE(device="cpu", seed=0)
    m.fit_anndata(adata, n_domains=2, run_svgs=False)
    assert copy_calls == []

    # Subset missing 5 genes (sparse and dense)
    keep_genes = [f"G{i}" for i in range(5, G)]
    adata_sub_sp = adata[:, keep_genes].copy()
    with pytest.warns(UserWarning, match="missing 5/40"):
        res_sp = m.transform_anndata(adata_sub_sp)
    assert len(res_sp.domains) == N

    adata_sub_dense = ad.AnnData(X=adata_sub_sp.X.toarray())
    adata_sub_dense.var_names = adata_sub_sp.var_names
    adata_sub_dense.obsm["spatial"] = coords.copy()
    with pytest.warns(UserWarning, match="missing 5/40"):
        res_dense = m.transform_anndata(adata_sub_dense)
    assert np.array_equal(res_sp.domains, res_dense.domains)

    with pytest.raises(KeyError, match="missing 5/40"):
        m.transform_anndata(adata_sub_sp, fill_missing_genes=False)

    adata_disjoint = ad.AnnData(X=np.ones((N, 5), dtype=np.float32))
    adata_disjoint.var_names = [f"OTHER_{i}" for i in range(5)]
    adata_disjoint.obsm["spatial"] = coords.copy()
    with pytest.raises(ValueError, match="shares 0 genes"):
        m.transform_anndata(adata_disjoint)
