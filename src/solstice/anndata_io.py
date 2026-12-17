"""
High-level SOLSTICE estimator and seamless AnnData / Scanpy interface.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from .geometry import SpatialComplex
from .domains import DomainModel, DomainResult
from .svg import find_svgs, SVGResult
from .ccc import find_signaling, CCCResult


def _is_raw_integer_counts(X: np.ndarray | sp.spmatrix) -> bool:
    """Detect non-negative raw UMI integer counts cleanly across all rows."""
    vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
    if len(vals) == 0:
        return False
    step = max(1, len(vals) // 50_000)
    sample = vals[::step][:50_000]
    if float(np.min(sample)) < 0.0:
        return False
    is_int = bool(np.all(np.abs(sample - np.rint(sample)) <= 1e-6))
    if not is_int:
        return False
    max_val = float(np.max(vals)) if len(vals) <= 5_000_000 else float(np.max(sample))
    min_val = float(np.min(vals)) if len(vals) <= 5_000_000 else float(np.min(sample))
    return (min_val >= 0.0) and (max_val > 30.0)


class SOLSTICE:
    """Unified zero-tuning spatial transcriptomics framework (domains, SVGs, causal CCC)."""

    def __init__(self, device: str = "auto", operator: str = "auto", seed: int = 0):
        self.device = device
        self.operator = operator
        self.seed = seed
        self.complex_: SpatialComplex | None = None
        self.domain_model_: DomainModel | None = None
        self.domain_result_: DomainResult | None = None
        self.gene_names_: np.ndarray | None = None
        self._anndata_normalized_: bool = False

    def fit(
        self,
        X: np.ndarray | sp.spmatrix,
        coords: np.ndarray,
        n_domains: int | None = None,
        gene_names: list[str] | np.ndarray | None = None,
    ) -> DomainResult:
        self.complex_ = SpatialComplex(coords, device=self.device, operator=self.operator, seed=self.seed)
        self.domain_model_ = DomainModel(seed=self.seed)
        self.domain_result_ = self.domain_model_.fit(self.complex_, X, n_domains=n_domains)
        self.gene_names_ = np.asarray(gene_names) if gene_names is not None else None
        return self.domain_result_

    def transform(
        self, X_new: np.ndarray | sp.spmatrix, coords_new: np.ndarray
    ) -> DomainResult:
        if self.domain_model_ is None or not self.domain_model_.fitted:
            raise RuntimeError("Call fit() before transform().")
        c_arr = np.asarray(coords_new, dtype=np.float64)
        min_pts = 5 if (c_arr.ndim == 2 and c_arr.shape[1] >= 3) else 4
        dec_new = SpatialComplex(c_arr, device=self.device, operator=self.operator, seed=self.seed) if len(c_arr) >= min_pts else None
        return self.domain_model_.transform(dec_new, X_new)

    def find_svgs(
        self,
        X: np.ndarray | sp.spmatrix,
        coords: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        n_probes: int = 96,
    ) -> SVGResult:
        if coords is not None:
            dec = SpatialComplex(coords, device=self.device, operator=self.operator, seed=self.seed)
            self.complex_ = dec
        elif self.complex_ is not None:
            dec = self.complex_
        else:
            raise ValueError("Provide coords or call fit() first.")
        edge_int = self.domain_result_.edge_integrity if (self.domain_result_ is not None and coords is None) else None
        gnames = gene_names if gene_names is not None else self.gene_names_
        return find_svgs(dec, X, gene_names=gnames, edge_integrity=edge_int, n_probes=n_probes, seed=self.seed)

    def find_signaling(
        self,
        X: np.ndarray | sp.spmatrix,
        lr_pairs: list[dict | tuple],
        coords: np.ndarray | None = None,
        domains: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        prior_free: bool = False,
        include_nonlinear: bool = True,
        discover_downstream_program: bool = True,
        test_born_shadowing: bool = False,
    ) -> CCCResult:
        if self.complex_ is None:
            if coords is None:
                raise ValueError("Provide coords or call fit() first.")
            self.fit(X, coords, gene_names=gene_names)
        dom = domains if domains is not None else self.domain_result_.domains
        gnames = gene_names if gene_names is not None else self.gene_names_
        return find_signaling(
            self.complex_, X, dom, lr_pairs,
            gene_names=gnames,
            prior_free=prior_free,
            include_nonlinear=include_nonlinear,
            discover_downstream_program=discover_downstream_program,
            test_born_shadowing=test_born_shadowing,
            seed=self.seed,
        )

    def fit_anndata(
        self,
        adata,
        spatial_key: str = "spatial",
        n_domains: int | None = None,
        run_svgs: bool = True,
        lr_pairs: list[dict | tuple] | None = None,
        prior_free: bool = True,
        include_nonlinear: bool = True,
        discover_downstream_program: bool = True,
        normalize: bool | None = None,
        auto_normalize: bool | None = None,
    ):
        """Fit SOLSTICE end-to-end on an AnnData object (persisting exact normalization state for transform)."""
        if spatial_key not in adata.obsm:
            raise KeyError(f"adata.obsm[{spatial_key!r}] not found.")
        coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
        X = adata.X
        norm_opt = normalize if normalize is not None else auto_normalize
        if norm_opt is True:
            do_norm = True
        elif norm_opt is False:
            do_norm = False
        else:
            do_norm = _is_raw_integer_counts(X)
        self._anndata_normalized_ = bool(do_norm)

        if do_norm:
            import anndata as ad
            import scanpy as sc
            ad_tmp = ad.AnnData(X=adata.X.copy())
            sc.pp.normalize_total(ad_tmp, target_sum=1e4)
            sc.pp.log1p(ad_tmp)
            X = ad_tmp.X

        gene_names = np.asarray(adata.var_names)
        dom_res = self.fit(X, coords, n_domains=n_domains, gene_names=gene_names)
        adata.obs["solstice_domain"] = pd.Categorical(dom_res.domains.astype(str))
        adata.obs["solstice_niche_score"] = dom_res.niche_score.astype(np.float32)
        adata.obsm["X_solstice"] = dom_res.embedding_bv.astype(np.float32)
        adata.obsm["X_solstice_h1"] = dom_res.embedding_h1.astype(np.float32)
        adata.uns["solstice_meta"] = {
            "h0": float(self.complex_.h0),
            "operator_mode": self.complex_.operator_mode,
            "lam_ratio": float(dom_res.lam_ratio),
            "lag1_coherence": float(dom_res.lag1_coherence),
            "n_spatial_genes": int(dom_res.n_spatial_genes),
            "normalized": bool(self._anndata_normalized_),
        }

        if run_svgs:
            svg_res = self.find_svgs(X, gene_names=gene_names)
            adata.var["solstice_svg_pval"] = svg_res.pvals
            adata.var["solstice_svg_qval"] = svg_res.qvals
            adata.var["solstice_svg_category"] = svg_res.categories

        if lr_pairs is not None and len(lr_pairs) > 0:
            ccc = self.find_signaling(
                X, lr_pairs,
                gene_names=gene_names,
                prior_free=prior_free,
                include_nonlinear=include_nonlinear,
                discover_downstream_program=discover_downstream_program,
            )
            adata.uns["solstice_ccc"] = ccc.table
            if ccc.downstream_matrix is not None:
                adata.uns["solstice_ccc_downstream"] = ccc.downstream_matrix
        return adata

    def transform_anndata(self, adata_new, spatial_key: str = "spatial", fill_missing_genes: bool = True):
        """Exact zero-drift out-of-sample projection onto a new AnnData slide using persisted fit normalization."""
        if self.gene_names_ is None:
            raise RuntimeError("Call fit_anndata() before transform_anndata().")
        if spatial_key not in adata_new.obsm:
            raise KeyError(f"adata_new.obsm[{spatial_key!r}] not found.")
        fit_genes = pd.Index(self.gene_names_)
        new_vars = pd.Index(adata_new.var_names)
        missing = fit_genes.difference(new_vars)
        if len(missing) == 0:
            X = adata_new[:, self.gene_names_].X.copy()
        else:
            if not fill_missing_genes:
                raise KeyError(
                    f"adata_new is missing {len(missing)}/{len(fit_genes)} fitted genes "
                    f"(first 5: {list(missing[:5])})."
                )
            overlap_pos = new_vars.get_indexer(fit_genes)
            valid_mask = overlap_pos >= 0
            if int(np.sum(valid_mask)) == 0:
                raise ValueError("adata_new shares 0 genes with the fitted model.")
            warnings.warn(
                f"adata_new is missing {len(missing)}/{len(fit_genes)} fitted genes; zero-filling missing columns.",
                UserWarning,
                stacklevel=2,
            )
            X_src = adata_new.X
            src_cols = overlap_pos[valid_mask]
            dst_cols = np.where(valid_mask)[0]
            if sp.issparse(X_src):
                X_sub = X_src.tocsc()[:, src_cols]
                col_counts = np.zeros(len(fit_genes), dtype=np.int64)
                col_counts[dst_cols] = np.diff(X_sub.indptr)
                indptr = np.concatenate([[0], np.cumsum(col_counts)])
                X = sp.csc_matrix(
                    (X_sub.data.copy(), X_sub.indices.copy(), indptr),
                    shape=(adata_new.n_obs, len(fit_genes)),
                ).tocsr()
            else:
                X_arr = np.asarray(X_src)
                X = np.zeros((adata_new.n_obs, len(fit_genes)), dtype=X_arr.dtype)
                X[:, dst_cols] = X_arr[:, src_cols]

        if self._anndata_normalized_:
            import anndata as ad
            import scanpy as sc
            ad_tmp = ad.AnnData(X=X)
            sc.pp.normalize_total(ad_tmp, target_sum=1e4)
            sc.pp.log1p(ad_tmp)
            X = ad_tmp.X
        coords = np.asarray(adata_new.obsm[spatial_key], dtype=np.float64)
        res = self.transform(X, coords)
        adata_new.obs["solstice_domain"] = pd.Categorical(res.domains.astype(str))
        adata_new.obs["solstice_niche_score"] = res.niche_score.astype(np.float32)
        adata_new.obsm["X_solstice"] = res.embedding_bv.astype(np.float32)
        adata_new.obsm["X_solstice_h1"] = res.embedding_h1.astype(np.float32)
        return res
