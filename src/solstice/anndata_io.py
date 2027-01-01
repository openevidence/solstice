"""
High-level SOLSTICE estimator and seamless AnnData / Scanpy interface (multi-sample & flagship-scale ready).
"""
from __future__ import annotations
from collections.abc import Mapping
import os
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from .canonical import is_binary_count_matrix, is_raw_integer_counts, recover_exact_counts
from .units import GeneUnits, find_gene_units
from .geometry import SpatialComplex
from .domains import DomainModel, DomainResult
from .svg import find_svgs, SVGResult
from .signaling import _COMPLEX_SPLIT, find_signaling, CCCResult
from ._lr_resources import get_lr_resource
from ._pbx import PbxReader, is_pbx_source, load_pbx
from ._persist import load_solstice_model, save_solstice_model
from .solver import use_threads

_is_raw_integer_counts = is_raw_integer_counts


def _is_spatialdata(obj) -> bool:
    """Duck-type SpatialData container without importing spatialdata."""
    return (
        hasattr(obj, "tables")
        and isinstance(getattr(obj, "tables", None), Mapping)
        and not hasattr(obj, "obsm")
    )


def _extract_table(obj, table_key: str | None = None):
    if not _is_spatialdata(obj):
        return obj, None
    tables = obj.tables
    if not tables:
        raise KeyError("SpatialData object has no tables.")
    if table_key is None:
        table_key = "table" if "table" in tables else next(iter(tables))
    if table_key not in tables:
        raise KeyError(f"table_key={table_key!r} not found in SpatialData.tables ({list(tables.keys())}).")
    return tables[table_key], table_key


def _materialize_if_backed(adata, layer: str | None = None):
    """If adata is backed read-only ('r'), materialize an in-memory AnnData without mutating the HDF5 file."""
    if not getattr(adata, "isbacked", False):
        return adata
    import anndata as ad
    X_mem = adata.X[:]
    if sp.issparse(X_mem):
        X_mem = X_mem.tocsr()
    else:
        X_mem = np.asarray(X_mem)
    layers_mem = {}
    if layer is not None and layer in adata.layers:
        ly = adata.layers[layer][:]
        layers_mem[layer] = ly.tocsr() if sp.issparse(ly) else np.asarray(ly)
    elif "counts" in adata.layers:
        ly = adata.layers["counts"][:]
        layers_mem["counts"] = ly.tocsr() if sp.issparse(ly) else np.asarray(ly)
    obsm_mem = {k: np.asarray(adata.obsm[k][:]) for k in adata.obsm.keys()}
    uns_mem = {k: v for k, v in adata.uns.items()}
    return ad.AnnData(
        X=X_mem,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
        obsm=obsm_mem,
        layers=layers_mem,
        uns=uns_mem,
    )


def _prefer_gene_symbol_column(var_names: np.ndarray, gene_name_col, eff_pairs: list) -> np.ndarray:
    """Select adata.var['gene_name'] over Ensembl var_names when L-R pairs (incl. heteromeric subunits) match symbols better."""
    if not eff_pairs:
        return var_names
    var_set = set(map(str, var_names))
    sym_arr = np.asarray(gene_name_col, dtype=str)
    sym_set = set(sym_arr.tolist())
    req: list[str] = []
    for it in eff_pairs:
        if isinstance(it, dict):
            vals = [it.get("L"), it.get("R")] + (
                list(it.get("targets") or []) if not np.isscalar(it.get("targets")) else [it.get("targets")]
            )
        else:
            vals = [it[0], it[1]] + (
                list(it[2]) if len(it) > 2 and it[2] is not None and not np.isscalar(it[2])
                else ([it[2]] if len(it) > 2 and it[2] is not None else [])
            )
        for v in vals:
            if isinstance(v, str):
                if v in var_set or v in sym_set:
                    req.append(v)
                else:
                    parts = [p for p in _COMPLEX_SPLIT.split(v) if p]
                    req.extend(parts if len(parts) > 1 else [v])
    n_var = sum(1 for v in req if v in var_set)
    n_sym = sum(1 for v in req if v in sym_set)
    return sym_arr if (req and n_sym > n_var) else var_names


def _resolve_spatial_coords(adata, spatial_key: str = "spatial") -> np.ndarray:
    """Resolve spatial coordinates from obsm[spatial_key] with clean fallbacks to X_spatial or centroid obs columns."""
    if spatial_key in adata.obsm:
        return np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    if spatial_key == "spatial":
        if "X_spatial" in adata.obsm:
            return np.asarray(adata.obsm["X_spatial"], dtype=np.float64)
        for cols in (
            ("x_centroid", "y_centroid", "z_centroid"),
            ("x_centroid", "y_centroid"),
            ("x", "y", "z"),
            ("x", "y"),
        ):
            if all(c in adata.obs.columns for c in cols):
                return adata.obs[list(cols)].to_numpy(dtype=np.float64)
    raise KeyError(
        f"adata.obsm[{spatial_key!r}] not found (available obsm keys: {list(adata.obsm.keys())}; "
        "pass spatial_key=... or provide obs[['x_centroid', 'y_centroid']] / obs[['x', 'y']])."
    )


def _write_spatial_graph(adata, dec: SpatialComplex) -> None:
    """Write standard squidpy / LIANA+ / Scanpy spatial graph slots from SOLSTICE's DEC tissue mesh."""
    if dec is None:
        return
    W = dec.G0.tocsr()
    conn = (0.5 * (W + W.T)).tocsr().astype(np.float64)
    conn.setdiag(0.0)
    conn.eliminate_zeros()
    conn.sort_indices()
    u, v = conn.nonzero()
    if len(u):
        dists = np.linalg.norm(dec.coords[u] - dec.coords[v], axis=1).astype(np.float64)
        dist_mat = sp.csr_matrix((dists, (u, v)), shape=conn.shape)
        dist_mat.sort_indices()
    else:
        dist_mat = sp.csr_matrix(conn.shape, dtype=np.float64)
    adata.obsp["spatial_connectivities"] = conn
    adata.obsp["spatial_distances"] = dist_mat
    adata.uns["spatial_neighbors"] = {
        "connectivities_key": "spatial_connectivities",
        "distances_key": "spatial_distances",
        "params": {"coord_type": "generic", "delaunay": True, "source": "solstice"},
    }


def _resolve_anndata_units(adata, layer: str | None = None, scaled: bool = True) -> tuple[np.ndarray | sp.spmatrix, bool, str, int, GeneUnits | None]:
    """Resolve raw integer counts from AnnData (layer -> X -> layers['counts'] -> raw.X -> exact verified recovery).

    Returns (X_resolved, is_count_matrix, count_source, n_rows_scale_ambiguous, gene_units); gene_units: how genes were scaled, if counts were found behind that (scaled=False: do not look).
    Never accepts binary 0/1 or unverified continuous inputs into the count model.
    """
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"adata.layers[{layer!r}] not found (available layers: {list(adata.layers.keys())}).")
        X_in = adata.layers[layer]
        if _is_raw_integer_counts(X_in):
            return X_in, True, f"layers[{layer!r}]", 0, None
        if is_binary_count_matrix(X_in):
            return X_in, False, "binary_01", 0, None
        log_base = adata.uns["log1p"].get("base", None) if ("log1p" in adata.uns and isinstance(adata.uns["log1p"], dict)) else None
        C_rec, info = recover_exact_counts(X_in, log_base=log_base)
        if C_rec is not None and info.get("verified", False):
            return C_rec, True, f"recovered_{info['mode']}", int(info.get("n_rows_scale_ambiguous", 0)), None
        found = find_gene_units(X_in) if scaled else None
        if found is not None:
            return found[0], True, "recovered_scaled", 0, found[1]
        return X_in, False, f"layers[{layer!r}]_unverified", 0, None
    X_in = adata.X
    if _is_raw_integer_counts(X_in):
        return X_in, True, "X", 0, None
    # adata.layers["counts"]
    if "counts" in adata.layers:
        X_lay = adata.layers["counts"]
        if X_lay.shape == X_in.shape and _is_raw_integer_counts(X_lay):
            return X_lay, True, "layers['counts']", 0, None
    # adata.raw.X (exact same shape and var_names)
    if adata.raw is not None:
        try:
            X_raw = adata.raw.X
            if X_raw.shape == X_in.shape and np.array_equal(np.asarray(adata.raw.var_names), np.asarray(adata.var_names)):
                if _is_raw_integer_counts(X_raw):
                    return X_raw, True, "raw.X", 0, None
        except Exception:
            pass
    # Exact verified recovery from log1p(scale_i * C_ij) or linear (scale_i * C_ij)
    log_base = None
    if "log1p" in adata.uns and isinstance(adata.uns["log1p"], dict):
        log_base = adata.uns["log1p"].get("base", None)
    C_rec, info = recover_exact_counts(X_in, log_base=log_base)
    if C_rec is not None and info.get("verified", False):
        return C_rec, True, f"recovered_{info['mode']}", int(info.get("n_rows_scale_ambiguous", 0)), None
    if is_binary_count_matrix(X_in):
        return X_in, False, "binary_01", 0, None
    found = find_gene_units(X_in) if scaled else None
    if found is not None:
        return found[0], True, "recovered_scaled", 0, found[1]
    return X_in, False, "X_unverified", 0, None


def _resolve_anndata_counts(adata, layer: str | None = None) -> tuple[np.ndarray | sp.spmatrix, bool, str, int]:
    """_resolve_anndata_units(), without how genes were scaled."""
    return _resolve_anndata_units(adata, layer=layer)[:4]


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

    def __init__(
        self,
        device: str = "auto",
        operator: str = "auto",
        seed: int = 0,
        n_threads: int | None = None,
    ):
        self.device = device
        self.operator = operator
        self.seed = seed
        self.n_threads = n_threads
        self.complex_: SpatialComplex | None = None
        self.domain_model_: DomainModel | None = None
        self.domain_result_: DomainResult | None = None
        self.gene_names_: np.ndarray | None = None
        self._anndata_normalized_: bool = False
        self._anndata_count_model_: bool = False

    def save(self, path: str | os.PathLike) -> str:
        """Save the fitted SOLSTICE model to a portable, pickle-free .solstice archive for zero-drift transfer."""
        return save_solstice_model(self, path)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "SOLSTICE":
        """Load a fitted SOLSTICE model saved by SOLSTICE.save()."""
        return load_solstice_model(cls, path)

    def fit(
        self,
        X: np.ndarray | sp.spmatrix | str | os.PathLike | PbxReader,
        coords: np.ndarray | None = None,
        n_domains: int | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
    ) -> DomainResult:
        with use_threads(self.n_threads):
            if is_pbx_source(X):
                X_p, c_p, s_p, g_p = load_pbx(X, require_spatial=(coords is None))
                X = X_p
                if coords is None:
                    coords = c_p
                if samples is None:
                    samples = s_p
                if gene_names is None:
                    gene_names = g_p
            if coords is None:
                raise ValueError("coords is required unless X is a .pbx spatial source.")
            self.complex_ = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
            self.domain_model_ = DomainModel(seed=self.seed)
            self.domain_result_ = self.domain_model_.fit(self.complex_, X, n_domains=n_domains)
            self.gene_names_ = np.asarray(gene_names) if gene_names is not None else None
            return self.domain_result_

    def fit_pbx(
        self,
        source: str | os.PathLike | PbxReader,
        n_domains: int | None = None,
        samples: np.ndarray | None = None,
    ) -> DomainResult:
        """Fit SOLSTICE spatial domains directly from a `.pbx` file path, HTTP(S) URL, or `PbxReader`."""
        return self.fit(source, coords=None, n_domains=n_domains, samples=samples)

    def transform(
        self,
        X_new: np.ndarray | sp.spmatrix | str | os.PathLike | PbxReader,
        coords_new: np.ndarray | None = None,
        samples_new: np.ndarray | None = None,
        center_samples: bool = False,
    ) -> DomainResult:
        if self.domain_model_ is None or not self.domain_model_.fitted:
            raise RuntimeError("Call fit() before transform().")
        if is_pbx_source(X_new):
            X_p, c_p, s_p, _ = load_pbx(X_new, require_spatial=(coords_new is None))
            X_new = X_p
            if coords_new is None:
                coords_new = c_p
            if samples_new is None:
                samples_new = s_p
        if coords_new is None:
            raise ValueError("coords_new is required unless X_new is a .pbx spatial source.")
        with use_threads(self.n_threads):
            c_arr = np.asarray(coords_new, dtype=np.float64)
            min_pts = 5 if (c_arr.ndim == 2 and c_arr.shape[1] >= 3) else 4
            dec_new = (
                SpatialComplex(c_arr, device=self.device, operator=self.operator, samples=samples_new, seed=self.seed)
                if len(c_arr) >= min_pts else None
            )
            self._last_transform_complex_ = dec_new
            return self.domain_model_.transform(dec_new, X_new, center_samples=center_samples)

    def _matches_fitted_geometry(self, coords: np.ndarray | None, samples: np.ndarray | None) -> bool:
        if self.complex_ is None or coords is None:
            return False
        c_arr = np.asarray(coords, dtype=np.float64)
        if c_arr.ndim == 2 and c_arr.shape[1] == 3 and self.complex_.ndim == 2:
            xy_scale = max(float(np.std(c_arr[:, 0])), float(np.std(c_arr[:, 1])), 1e-300)
            if float(np.std(c_arr[:, 2])) <= 1e-6 * xy_scale:
                c_arr = c_arr[:, :2]
            else:
                c0 = c_arr - c_arr.mean(axis=0, keepdims=True)
                ev3, evec3 = np.linalg.eigh(c0.T @ c0)
                s_val = np.sqrt(np.maximum(ev3[::-1], 0.0))
                if s_val[0] > 0.0 and s_val[2] <= 1e-6 * s_val[0]:
                    c_arr = c0 @ evec3[:, [2, 1]]
        if c_arr.shape != self.complex_.coords.shape or not np.array_equal(c_arr, self.complex_.coords):
            return False
        if samples is None:
            return self.complex_.n_samples == 1
        s_arr = np.asarray(samples)
        if s_arr.ndim != 1 or len(s_arr) != self.complex_.N:
            return False
        s_codes = np.unique(
            s_arr.astype(str) if s_arr.dtype.kind in ("O", "U", "S") else s_arr,
            return_inverse=True,
        )[1].astype(np.int64)
        return np.array_equal(s_codes, self.complex_.sample_codes)

    def find_svgs(
        self,
        X: np.ndarray | sp.spmatrix | str | os.PathLike | PbxReader,
        coords: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
        n_probes: int = 192,
        batch_genes: int | None = None,
    ) -> SVGResult:
        reuse_fitted = coords is None and self.complex_ is not None
        if is_pbx_source(X):
            X_p, c_p, s_p, g_p = load_pbx(X, require_spatial=(coords is None))
            X = X_p
            if samples is None:
                samples = s_p
            if gene_names is None:
                gene_names = g_p
            if coords is None:
                if self._matches_fitted_geometry(c_p, samples):
                    reuse_fitted = True
                else:
                    coords = c_p
                    reuse_fitted = False
        if coords is not None:
            with use_threads(self.n_threads):
                dec = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
            if self.complex_ is None:
                self.complex_ = dec
        elif self.complex_ is not None:
            dec = self.complex_
        else:
            raise ValueError("Provide coords or call fit() first.")
        edge_int = self.domain_result_.edge_integrity if (self.domain_result_ is not None and reuse_fitted) else None
        gnames = gene_names if gene_names is not None else self.gene_names_
        return find_svgs(
            dec, X, gene_names=gnames, edge_integrity=edge_int,
            n_probes=n_probes, batch_genes=batch_genes, seed=self.seed,
            n_threads=self.n_threads,
        )

    def find_signaling(
        self,
        X: np.ndarray | sp.spmatrix | str | os.PathLike | PbxReader,
        lr_pairs: list[dict | tuple] | str | None = None,
        coords: np.ndarray | None = None,
        domains: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
        *,
        resource: str | None = None,
        skip_missing: bool = True,
        cell_types: np.ndarray | None = None,
    ) -> CCCResult:
        with use_threads(self.n_threads):
            pbx_new_slide, from_pbx = False, is_pbx_source(X)
            if from_pbx:
                X_p, c_p, s_p, g_p = load_pbx(X, require_spatial=(coords is None))
                X = X_p
                if samples is None:
                    samples = s_p
                if gene_names is None:
                    gene_names = g_p
                if coords is None and not self._matches_fitted_geometry(c_p, samples):
                    coords = c_p
                    pbx_new_slide = self.complex_ is not None
            elif _is_spatialdata(X) or (hasattr(X, "X") and hasattr(X, "obsm") and hasattr(X, "var_names")):
                adata_sig, _ = _extract_table(X)
                adata_sig = _materialize_if_backed(adata_sig)
                if coords is None:
                    c_a = _resolve_spatial_coords(adata_sig, "spatial")
                    if self.complex_ is None or not self._matches_fitted_geometry(c_a, samples):
                        coords = c_a
                        pbx_new_slide = self.complex_ is not None
                if gene_names is None:
                    gene_names = np.asarray(adata_sig.var_names)
                    if "gene_name" in adata_sig.var.columns:
                        eff_chk = get_lr_resource(lr_pairs) if isinstance(lr_pairs, str) else list(lr_pairs or [])
                        if resource is not None:
                            eff_chk = eff_chk + get_lr_resource(resource)
                        gene_names = _prefer_gene_symbol_column(gene_names, adata_sig.var["gene_name"], eff_chk)
                if domains is None and "solstice_domain" in adata_sig.obs:
                    domains = np.asarray(adata_sig.obs["solstice_domain"])
                X_cnt, is_raw, _, _ = _resolve_anndata_counts(adata_sig)
                X = _normalize_cp10k_log1p(X_cnt) if is_raw else adata_sig.X
            if self.complex_ is None:
                if coords is None:
                    raise ValueError("Provide coords or call fit() first.")
                self.fit(X, coords, gene_names=gene_names, samples=samples)
                dec = self.complex_
                dom = domains if domains is not None else self.domain_result_.domains
            elif pbx_new_slide or (coords is not None and not self._matches_fitted_geometry(coords, samples)):
                dec = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
                dom = domains if domains is not None else DomainModel(seed=self.seed).fit(dec, X).domains
            else:
                dec = self.complex_
                dom = domains if domains is not None else self.domain_result_.domains
            gnames = gene_names if gene_names is not None else self.gene_names_
            if from_pbx and is_raw_integer_counts(X):
                X = _normalize_cp10k_log1p(X)                                               # such files hold counts
            return find_signaling(
                dec, X, dom, lr_pairs, gene_names=gnames,
                resource=resource, skip_missing=skip_missing, cell_types=cell_types,
            )

    def fit_anndata(
        self,
        adata,
        spatial_key: str = "spatial",
        sample_key: str | None = None,
        n_domains: int | None = None,
        run_svgs: bool = True,
        lr_pairs: list[dict | tuple] | str | None = None,
        normalize: bool | None = None,
        auto_normalize: bool | None = None,
        batch_genes: int | None = None,
        *,
        find_svgs: bool | None = None,
        layer: str | None = None,
        lr_resource: str | None = None,
        cell_type_key: str | None = None,
        table_key: str | None = None,
    ):
        """Fit SOLSTICE end-to-end on an AnnData, SpatialData, backed .h5ad, or .pbx source."""
        if find_svgs is not None:
            run_svgs = bool(find_svgs)
        with use_threads(self.n_threads):
            return self._fit_anndata_impl(
                adata, spatial_key=spatial_key, sample_key=sample_key, n_domains=n_domains,
                run_svgs=run_svgs, lr_pairs=lr_pairs, normalize=normalize,
                auto_normalize=auto_normalize, batch_genes=batch_genes,
                layer=layer, lr_resource=lr_resource, cell_type_key=cell_type_key,
                table_key=table_key,
            )

    def _fit_anndata_impl(
        self,
        adata,
        spatial_key: str = "spatial",
        sample_key: str | None = None,
        n_domains: int | None = None,
        run_svgs: bool = True,
        lr_pairs: list[dict | tuple] | str | None = None,
        normalize: bool | None = None,
        auto_normalize: bool | None = None,
        batch_genes: int | None = None,
        layer: str | None = None,
        lr_resource: str | None = None,
        cell_type_key: str | None = None,
        table_key: str | None = None,
    ):
        sdata_container = None
        if _is_spatialdata(adata):
            sdata_container = adata
            adata, _ = _extract_table(adata, table_key=table_key)
        elif is_pbx_source(adata):
            if isinstance(adata, PbxReader):
                adata = adata.to_anndata(load_counts=True)
            else:
                with PbxReader(adata) as _pbx_r:
                    adata = _pbx_r.to_anndata(load_counts=True)
            if sample_key is None and "slice" in adata.obs.columns:
                sample_key = "slice"
        adata = _materialize_if_backed(adata, layer=layer)
        coords = _resolve_spatial_coords(adata, spatial_key=spatial_key)
        samples = None
        if sample_key is not None:
            if sample_key not in adata.obs:
                raise KeyError(f"adata.obs[{sample_key!r}] not found.")
            samples = np.asarray(adata.obs[sample_key])

        if layer is not None and layer not in adata.layers:
            raise KeyError(f"adata.layers[{layer!r}] not found (available layers: {list(adata.layers.keys())}).")
        X_in = adata.layers[layer] if layer is not None else adata.X
        norm_opt = normalize if normalize is not None else auto_normalize
        if norm_opt is False:
            X_counts = X_in
            is_raw = False
            count_source = "X_raw_disabled"
            n_ambig_rows, gene_units = 0, None
            do_norm = False
        else:
            X_counts, is_raw, count_source, n_ambig_rows, gene_units = _resolve_anndata_units(adata, layer=layer)
            do_norm = True if norm_opt is True else is_raw
        use_count_model = bool(do_norm and is_raw)
        use_binary_model = bool((norm_opt is not False) and (not use_count_model) and count_source == "binary_01")
        allow_dm = norm_opt is not False and (use_count_model or use_binary_model or not do_norm)      # logarithms that were asked for are not taken back
        self._anndata_normalized_ = bool(do_norm)
        self._anndata_count_model_ = bool(use_count_model or use_binary_model)
        self._anndata_count_source_ = count_source
        self._anndata_depth_model_ = "count" if use_count_model else ("binary" if use_binary_model else "off")

        if (not use_count_model) and (not use_binary_model):
            values = X_in.data if sp.issparse(X_in) else np.asarray(X_in)
            how = "are divided by the total of the cell" if do_norm or (allow_dm and float(np.min(values, initial=0.0)) >= 0.0) else "are taken as they are"
            warnings.warn(
                "SOLSTICE depth model is OFF (input is not raw integer counts, could not be exactly recovered "
                "from layers['counts'], raw.X, log1p/linear per-cell normalization, or scaled log values, and is not binary 0/1). "
                f"Values {how}; still, domain and SVG calls may follow "
                "sequencing-depth variation. Pass raw integer counts for depth-calibrated inference.",
                UserWarning,
                stacklevel=2,
            )

        has_ccc = (lr_resource is not None) or (isinstance(lr_pairs, str)) or (lr_pairs is not None and len(lr_pairs) > 0)
        X_dom_svg = X_counts if (use_count_model or use_binary_model) else (X_in if not do_norm else _normalize_cp10k_log1p(X_in))
        X_ccc = None if not has_ccc else (_normalize_cp10k_log1p(X_counts) if use_count_model else (_normalize_cp10k_log1p(X_in) if do_norm else X_in))

        gene_names = np.asarray(adata.var_names)
        self.complex_ = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
        self.domain_model_ = DomainModel(seed=self.seed)
        dom_res = self.domain_model_.fit(self.complex_, X_dom_svg, n_domains=n_domains, _allow_count_model=allow_dm)
        if gene_units is not None:
            self.domain_model_._gene_units = gene_units                     # a few new cells scaled alike cannot tell this by themselves
        self.domain_result_ = dom_res
        self.gene_names_ = np.asarray(gene_names)
        adata.obs["solstice_domain"] = pd.Categorical(dom_res.domains.astype(str))
        adata.obs["solstice_niche_score"] = dom_res.niche_score.astype(np.float32)
        adata.obs["solstice_domain_confidence"] = dom_res.confidence.astype(np.float32)
        adata.obsm["X_solstice"] = dom_res.embedding_bv.astype(np.float32)
        adata.obsm["X_solstice_h1"] = dom_res.embedding_h1.astype(np.float32)
        _write_spatial_graph(adata, self.complex_)
        adata.uns["solstice_meta"] = {
            "h0": float(self.complex_.h0),
            "operator_mode": self.complex_.operator_mode,
            "n_samples": int(self.complex_.n_samples),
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

        if has_ccc:
            eff_pairs = get_lr_resource(lr_pairs) if isinstance(lr_pairs, str) else list(lr_pairs or [])
            if lr_resource is not None:
                eff_pairs = eff_pairs + get_lr_resource(lr_resource)
            ccc_gnames = gene_names
            if "gene_name" in adata.var.columns:
                ccc_gnames = _prefer_gene_symbol_column(gene_names, adata.var["gene_name"], eff_pairs)
            ct_arr = None
            if cell_type_key is not None:
                if cell_type_key not in adata.obs:
                    raise KeyError(f"adata.obs[{cell_type_key!r}] not found.")
                ct_arr = np.asarray(adata.obs[cell_type_key])
            signaling = self.find_signaling(X_ccc, eff_pairs, gene_names=ccc_gnames, cell_types=ct_arr)
            adata.uns["solstice_ccc"] = signaling.table
            if signaling.responses is not None:
                adata.uns["solstice_ccc_responses"] = signaling.responses
            if signaling.by_cell_type is not None:
                adata.uns["solstice_ccc_by_cell_type"] = signaling.by_cell_type
        return sdata_container if sdata_container is not None else adata

    def transform_anndata(
        self,
        adata_new,
        spatial_key: str = "spatial",
        sample_key: str | None = None,
        fill_missing_genes: bool = False,
        center_samples: bool = False,
        *,
        layer: str | None = None,
        table_key: str | None = None,
    ):
        """Exact zero-drift out-of-sample projection onto a new AnnData, SpatialData, backed .h5ad, or .pbx slide."""
        if _is_spatialdata(adata_new):
            adata_new, _ = _extract_table(adata_new, table_key=table_key)
        elif is_pbx_source(adata_new):
            if isinstance(adata_new, PbxReader):
                adata_new = adata_new.to_anndata(load_counts=True)
            else:
                with PbxReader(adata_new) as _pbx_r:
                    adata_new = _pbx_r.to_anndata(load_counts=True)
            if sample_key is None and "slice" in adata_new.obs.columns:
                sample_key = "slice"
        adata_new = _materialize_if_backed(adata_new, layer=layer)
        if self.gene_names_ is None:
            raise RuntimeError("Call fit_anndata() before transform_anndata().")
        samples_new = None
        if sample_key is not None:
            if sample_key not in adata_new.obs:
                raise KeyError(f"adata_new.obs[{sample_key!r}] not found.")
            samples_new = np.asarray(adata_new.obs[sample_key])

        var_list = [str(g) for g in adata_new.var_names]
        first_pos: dict[str, int] = {}
        has_dups = False
        for idx_g, g_s in enumerate(var_list):
            if g_s not in first_pos:
                first_pos[g_s] = idx_g
            else:
                has_dups = True
        if has_dups:
            warnings.warn(
                "adata_new.var_names contains duplicate gene names; using the first occurrence of each gene.",
                UserWarning,
                stacklevel=2,
            )
        missing = [g for g in self.gene_names_ if str(g) not in first_pos]
        if missing and not fill_missing_genes:
            raise KeyError(
                f"{len(missing)} fit genes missing from adata_new (first 5: {missing[:5]}). "
                "Pass fill_missing_genes=True to zero-fill missing genes."
            )
        if layer is not None and layer not in adata_new.layers:
            raise KeyError(f"adata_new.layers[{layer!r}] not found (available layers: {list(adata_new.layers.keys())}).")
        X_src_all = adata_new.layers[layer] if layer is not None else adata_new.X
        absent = np.zeros(len(self.gene_names_))                            # what a gene has where none of it is
        if self._anndata_count_model_:
            units = self.domain_model_._gene_units
            X_res_new, ok_new, src_new, *_ = _resolve_anndata_units(adata_new, layer=layer, scaled=units is None)
            if ok_new or src_new == "binary_01":
                X_src_all = X_res_new
            elif units is not None:
                absent = units.zero                                         # transform() takes it back as it was done to the fit, or refuses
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
            col_idx = [first_pos[str(g)] for g in self.gene_names_]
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
            present_idx = [i for i, g in enumerate(self.gene_names_) if str(g) in first_pos]
            src_idx = [first_pos[str(self.gene_names_[i])] for i in present_idx]
            if sp.issparse(X_src) and not absent.any():
                X_sub = X_src.tocsc()[:, src_idx]
                coo = X_sub.tocoo()
                col_map = np.asarray(present_idx, dtype=np.int64)
                X = sp.csr_matrix((coo.data, (coo.row, col_map[coo.col])), shape=(N_new, G_fit))
            else:
                X = np.tile(absent.astype(np.float64), (N_new, 1))
                X[:, present_idx] = X_src.tocsc()[:, src_idx].toarray() if sp.issparse(X_src) else np.asarray(X_src[:, src_idx])

        if self._anndata_normalized_ and not self._anndata_count_model_:
            X = _normalize_cp10k_log1p(X)

        coords = _resolve_spatial_coords(adata_new, spatial_key=spatial_key)
        res = self.transform(X, coords, samples_new=samples_new, center_samples=center_samples)
        adata_new.obs["solstice_domain"] = pd.Categorical(res.domains.astype(str))
        adata_new.obs["solstice_niche_score"] = res.niche_score.astype(np.float32)
        adata_new.obs["solstice_domain_confidence"] = res.confidence.astype(np.float32)
        adata_new.obsm["X_solstice"] = res.embedding_bv.astype(np.float32)
        adata_new.obsm["X_solstice_h1"] = res.embedding_h1.astype(np.float32)
        _write_spatial_graph(adata_new, getattr(self, "_last_transform_complex_", None))
        return res
