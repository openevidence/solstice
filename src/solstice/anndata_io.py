"""
High-level SOLSTICE estimator and seamless AnnData / Scanpy interface (v0.7.0, multi-sample & flagship-scale ready).
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from .canonical import is_binary_count_matrix, is_raw_integer_counts, recover_exact_counts
from .geometry import SpatialComplex
from .domains import DomainModel, DomainResult
from .svg import find_svgs, SVGResult
from .ccc import find_signaling, CCCResult

_is_raw_integer_counts = is_raw_integer_counts



def _resolve_anndata_counts(adata) -> tuple[np.ndarray | sp.spmatrix, bool, str, int]:
    """Resolve raw integer counts from AnnData (E6a: X -> layers['counts'] -> raw.X; E6b: exact verified recovery).

    Returns (X_resolved, is_count_matrix, count_source, n_rows_scale_ambiguous).
    Never accepts binary 0/1 or unverified continuous inputs into the count model.
    """
    X_in = adata.X
    if _is_raw_integer_counts(X_in):
        return X_in, True, "X", 0
    # E6a(1): adata.layers["counts"]
    if "counts" in adata.layers:
        X_lay = adata.layers["counts"]
        if X_lay.shape == X_in.shape and _is_raw_integer_counts(X_lay):
            return X_lay, True, "layers['counts']", 0
    # E6a(2): adata.raw.X (exact same shape and var_names)
    if adata.raw is not None:
        try:
            X_raw = adata.raw.X
            if X_raw.shape == X_in.shape and np.array_equal(np.asarray(adata.raw.var_names), np.asarray(adata.var_names)):
                if _is_raw_integer_counts(X_raw):
                    return X_raw, True, "raw.X", 0
        except Exception:
            pass
    # E6b: exact verified recovery from log1p(scale_i * C_ij) or linear (scale_i * C_ij)
    log_base = None
    if "log1p" in adata.uns and isinstance(adata.uns["log1p"], dict):
        log_base = adata.uns["log1p"].get("base", None)
    C_rec, info = recover_exact_counts(X_in, log_base=log_base)
    if C_rec is not None and info.get("verified", False):
        return C_rec, True, f"recovered_{info['mode']}", int(info.get("n_rows_scale_ambiguous", 0))
    if is_binary_count_matrix(X_in):
        return X_in, False, "binary_01", 0
    return X_in, False, "X_unverified", 0


def _normalize_cp10k_log1p(X: np.ndarray | sp.spmatrix) -> np.ndarray | sp.spmatrix:
    """Zero-AnnData-copy CP10k + log1p normalization directly on sparse or dense X (no scanpy import overhead)."""
    if sp.issparse(X):
        X_csr = X.tocsr().astype(np.float64, copy=True)
        rs = np.asarray(X_csr.sum(axis=1)).ravel()
        scale = np.where(rs > 0.0, 1e4 / np.maximum(rs, 1e-12), 0.0)
        X_csr = sp.diags(scale) @ X_csr
        X_csr.data = np.log1p(np.maximum(X_csr.data, 0.0))
        return X_csr
    Xd = np.asarray(X, dtype=np.float64)
    rs = np.sum(Xd, axis=1)
    scale = np.where(rs > 0.0, 1e4 / np.maximum(rs, 1e-12), 0.0)
    return np.log1p(np.maximum(Xd * scale[:, None], 0.0))


class SOLSTICE:
    """Unified zero-tuning spatial transcriptomics framework (domains, SVGs, causal CCC; 2D, 3D & multi-sample)."""

    def __init__(self, device: str = "auto", operator: str = "auto", seed: int = 0):
        self.device = device
        self.operator = operator
        self.seed = seed
        self.complex_: SpatialComplex | None = None
        self.domain_model_: DomainModel | None = None
        self.domain_result_: DomainResult | None = None
        self.gene_names_: np.ndarray | None = None
        self._anndata_normalized_: bool = False
        self._anndata_count_model_: bool = False

    def fit(
        self,
        X: np.ndarray | sp.spmatrix,
        coords: np.ndarray,
        n_domains: int | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
    ) -> DomainResult:
        self.complex_ = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
        self.domain_model_ = DomainModel(seed=self.seed)
        self.domain_result_ = self.domain_model_.fit(self.complex_, X, n_domains=n_domains)
        self.gene_names_ = np.asarray(gene_names) if gene_names is not None else None
        return self.domain_result_

    def transform(
        self,
        X_new: np.ndarray | sp.spmatrix,
        coords_new: np.ndarray,
        samples_new: np.ndarray | None = None,
    ) -> DomainResult:
        if self.domain_model_ is None or not self.domain_model_.fitted:
            raise RuntimeError("Call fit() before transform().")
        c_arr = np.asarray(coords_new, dtype=np.float64)
        min_pts = 5 if (c_arr.ndim == 2 and c_arr.shape[1] >= 3) else 4
        dec_new = (
            SpatialComplex(c_arr, device=self.device, operator=self.operator, samples=samples_new, seed=self.seed)
            if len(c_arr) >= min_pts else None
        )
        return self.domain_model_.transform(dec_new, X_new, center_samples=samples_new is not None)

    def find_svgs(
        self,
        X: np.ndarray | sp.spmatrix,
        coords: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
        n_probes: int = 192,
        batch_genes: int | None = None,
    ) -> SVGResult:
        if coords is not None:
            dec = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
            self.complex_ = dec
        elif self.complex_ is not None:
            dec = self.complex_
        else:
            raise ValueError("Provide coords or call fit() first.")
        edge_int = self.domain_result_.edge_integrity if (self.domain_result_ is not None and coords is None) else None
        gnames = gene_names if gene_names is not None else self.gene_names_
        return find_svgs(
            dec, X, gene_names=gnames, edge_integrity=edge_int,
            n_probes=n_probes, batch_genes=batch_genes, seed=self.seed,
        )

    def find_signaling(
        self,
        X: np.ndarray | sp.spmatrix,
        lr_pairs: list[dict | tuple],
        coords: np.ndarray | None = None,
        domains: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
        prior_free: bool = False,
        include_nonlinear: bool = True,
        discover_downstream_program: bool = True,
        test_born_shadowing: bool = False,
    ) -> CCCResult:
        if self.complex_ is None:
            if coords is None:
                raise ValueError("Provide coords or call fit() first.")
            self.fit(X, coords, gene_names=gene_names, samples=samples)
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
        sample_key: str | None = None,
        n_domains: int | None = None,
        run_svgs: bool = True,
        lr_pairs: list[dict | tuple] | None = None,
        prior_free: bool = True,
        include_nonlinear: bool = True,
        discover_downstream_program: bool = True,
        normalize: bool | None = None,
        auto_normalize: bool | None = None,
        batch_genes: int | None = None,
    ):
        """Fit SOLSTICE end-to-end on an AnnData object without copying adata metadata (persists exact normalization)."""
        if spatial_key not in adata.obsm:
            raise KeyError(f"adata.obsm[{spatial_key!r}] not found.")
        coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
        samples = None
        if sample_key is not None:
            if sample_key not in adata.obs:
                raise KeyError(f"adata.obs[{sample_key!r}] not found.")
            samples = np.asarray(adata.obs[sample_key])

        X_in = adata.X
        norm_opt = normalize if normalize is not None else auto_normalize
        if norm_opt is False:
            X_counts = X_in
            is_raw = False
            count_source = "X_raw_disabled"
            n_ambig_rows = 0
            do_norm = False
        else:
            X_counts, is_raw, count_source, n_ambig_rows = _resolve_anndata_counts(adata)
            do_norm = True if norm_opt is True else is_raw
        use_count_model = bool(do_norm and is_raw)
        use_binary_model = bool((norm_opt is not False) and (not use_count_model) and count_source == "binary_01")
        allow_dm = bool(do_norm or use_binary_model)
        self._anndata_normalized_ = bool(do_norm)
        self._anndata_count_model_ = bool(use_count_model or use_binary_model)
        self._anndata_count_source_ = count_source
        self._anndata_depth_model_ = "count" if use_count_model else ("binary" if use_binary_model else "off")

        if (not use_count_model) and (not use_binary_model):
            warnings.warn(
                "SOLSTICE depth model is OFF (input is not raw integer counts, could not be exactly recovered "
                "from layers['counts'], raw.X, or log1p/linear per-cell normalization, and is not binary 0/1). "
                "Domain and SVG calls may follow sequencing-depth variation; pass raw integer counts for "
                "depth-calibrated inference.",
                UserWarning,
                stacklevel=2,
            )

        X_dom_svg = X_counts if (use_count_model or use_binary_model) else (X_in if not do_norm else _normalize_cp10k_log1p(X_in))
        X_ccc = None if (lr_pairs is None or len(lr_pairs) == 0) else (_normalize_cp10k_log1p(X_counts) if use_count_model else (_normalize_cp10k_log1p(X_in) if do_norm else X_in))

        gene_names = np.asarray(adata.var_names)
        self.complex_ = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
        self.domain_model_ = DomainModel(seed=self.seed)
        dom_res = self.domain_model_.fit(self.complex_, X_dom_svg, n_domains=n_domains, _allow_count_model=allow_dm)
        self.domain_result_ = dom_res
        self.gene_names_ = np.asarray(gene_names)
        adata.obs["solstice_domain"] = pd.Categorical(dom_res.domains.astype(str))
        adata.obs["solstice_niche_score"] = dom_res.niche_score.astype(np.float32)
        adata.obsm["X_solstice"] = dom_res.embedding_bv.astype(np.float32)
        adata.obsm["X_solstice_h1"] = dom_res.embedding_h1.astype(np.float32)
        adata.uns["solstice_meta"] = {
            "h0": float(self.complex_.h0),
            "operator_mode": self.complex_.operator_mode,
            "n_samples": int(self.complex_.n_samples),
            "lam_ratio": float(dom_res.lam_ratio),
            "lag1_coherence": float(dom_res.lag1_coherence),
            "n_spatial_genes": int(dom_res.n_spatial_genes),
            "normalized": bool(self._anndata_normalized_),
            "depth_model": self._anndata_depth_model_,
            "count_source": self._anndata_count_source_,
            "n_rows_scale_ambiguous": int(n_ambig_rows),
        }

        if run_svgs:
            svg_res = find_svgs(
                self.complex_, X_dom_svg, gene_names=gene_names,
                edge_integrity=dom_res.edge_integrity, batch_genes=batch_genes,
                seed=self.seed, _allow_count_model=allow_dm,
            )
            adata.var["solstice_svg_pval"] = svg_res.pvals
            adata.var["solstice_svg_qval"] = svg_res.qvals
            adata.var["solstice_svg_category"] = svg_res.categories
            adata.uns["solstice_meta"]["svg_exposure_mode"] = svg_res.exposure_mode
            adata.uns["solstice_meta"]["svg_exposure_max_log"] = float(svg_res.exposure_max_log)
            adata.uns["solstice_meta"]["svg_exposure_rms_log"] = float(svg_res.exposure_rms_log)
            adata.uns["solstice_meta"]["svg_n_half"] = int(svg_res.n_half)
            adata.uns["solstice_meta"]["svg_achieved_rel_se"] = svg_res.achieved_rel_se

        if lr_pairs is not None and len(lr_pairs) > 0:
            ccc = self.find_signaling(
                X_ccc, lr_pairs,
                gene_names=gene_names,
                prior_free=prior_free,
                include_nonlinear=include_nonlinear,
                discover_downstream_program=discover_downstream_program,
            )
            adata.uns["solstice_ccc"] = ccc.table
            if ccc.downstream_matrix is not None:
                adata.uns["solstice_ccc_downstream"] = ccc.downstream_matrix
        return adata

    def transform_anndata(
        self,
        adata_new,
        spatial_key: str = "spatial",
        sample_key: str | None = None,
        fill_missing_genes: bool = False,
    ):
        """Exact zero-drift out-of-sample projection onto a new AnnData slide using persisted fit normalization."""
        if self.gene_names_ is None:
            raise RuntimeError("Call fit_anndata() before transform_anndata().")
        samples_new = None
        if sample_key is not None:
            if sample_key not in adata_new.obs:
                raise KeyError(f"adata_new.obs[{sample_key!r}] not found.")
            samples_new = np.asarray(adata_new.obs[sample_key])

        var_new = pd.Index(adata_new.var_names)
        missing = [g for g in self.gene_names_ if g not in var_new]
        if missing and not fill_missing_genes:
            raise KeyError(
                f"{len(missing)} fit genes missing from adata_new (first 5: {missing[:5]}). "
                "Pass fill_missing_genes=True to zero-fill missing genes."
            )
        X_src_all = adata_new.X
        if self._anndata_count_model_:
            X_res_new, ok_new, src_new, _ = _resolve_anndata_counts(adata_new)
            if ok_new or src_new == "binary_01":
                X_src_all = X_res_new
            else:
                _vals = X_src_all.data if sp.issparse(X_src_all) else np.asarray(X_src_all)
                if bool(np.any(~np.isfinite(_vals))):
                    raise ValueError(
                        "SOLSTICE was fit in count/binary depth mode, but transform_anndata() received non-finite "
                        "(NaN/Inf) values in adata_new.X."
                    )
                if bool(np.any(_vals < 0.0)):
                    raise ValueError(
                        "SOLSTICE was fit in count/binary depth mode, but transform_anndata() received negative "
                        "values in adata_new.X (e.g., z-scored or centered data). Pass raw counts in adata_new.X, "
                        "layers['counts'], or raw.X, or unperturbed log1p/linear per-cell normalized counts."
                    )
                warnings.warn(
                    "SOLSTICE was fit in count/binary depth mode, but transform_anndata() could not resolve "
                    "raw integer or binary counts from adata_new; projecting adata_new.X without count-scale matching.",
                    UserWarning,
                    stacklevel=2,
                )
        if not missing:
            col_idx = [int(var_new.get_loc(g)) for g in self.gene_names_]
            X = X_src_all[:, col_idx] if sp.issparse(X_src_all) else np.asarray(X_src_all)[:, col_idx]
        else:
            warnings.warn(
                f"Zero-filling {len(missing)}/{len(self.gene_names_)} missing genes in transform_anndata().",
                UserWarning,
                stacklevel=2,
            )
            X_src = X_src_all
            N_new = adata_new.shape[0]
            G_fit = len(self.gene_names_)
            present_idx = [i for i, g in enumerate(self.gene_names_) if g in var_new]
            src_idx = [int(var_new.get_loc(self.gene_names_[i])) for i in present_idx]
            if sp.issparse(X_src):
                X_sub = X_src.tocsc()[:, src_idx]
                coo = X_sub.tocoo()
                col_map = np.asarray(present_idx, dtype=np.int64)
                X = sp.csr_matrix((coo.data, (coo.row, col_map[coo.col])), shape=(N_new, G_fit))
            else:
                X = np.zeros((N_new, G_fit), dtype=np.float64)
                X[:, present_idx] = np.asarray(X_src[:, src_idx], dtype=np.float64)

        if self._anndata_normalized_ and not self._anndata_count_model_:
            X = _normalize_cp10k_log1p(X)

        coords = np.asarray(adata_new.obsm[spatial_key], dtype=np.float64)
        res = self.transform(X, coords, samples_new=samples_new)
        adata_new.obs["solstice_domain"] = pd.Categorical(res.domains.astype(str))
        adata_new.obs["solstice_niche_score"] = res.niche_score.astype(np.float32)
        adata_new.obsm["X_solstice"] = res.embedding_bv.astype(np.float32)
        adata_new.obsm["X_solstice_h1"] = res.embedding_h1.astype(np.float32)
        return res
