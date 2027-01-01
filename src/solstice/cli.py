"""Minimal command-line interface for SOLSTICE spatial domains, SVGs, signaling, and transfer."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

from . import SOLSTICE, __version__
from ._pbx import is_pbx_source


def _load_input(path: str):
    if is_pbx_source(path):
        return path
    import anndata as ad

    return ad.read_h5ad(path)


def _positive(text: str) -> int:
    if not text.strip().isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of at least 1")
    return int(text)


def _new_file(text: str) -> str:
    """A path that a file can be written to, as is known before anything is computed."""
    folder = os.path.dirname(os.path.abspath(text))
    if text == "-":
        raise argparse.ArgumentTypeError("the result is a file, it cannot be written to the standard output")
    if text.lower().endswith(".gz"):
        raise argparse.ArgumentTypeError(f"{text!r}: the result is not compressed; name it .h5ad")
    if os.path.isdir(text):
        raise argparse.ArgumentTypeError(f"{text!r} is a folder")
    if not os.path.isdir(folder):
        raise argparse.ArgumentTypeError(f"there is no folder {folder!r}")
    if not os.access(text if os.path.exists(text) else folder, os.W_OK):
        raise argparse.ArgumentTypeError(f"{text!r} cannot be written")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="solstice", description="SOLSTICE zero-tuning spatial transcriptomics CLI.")
    parser.add_argument("--version", action="version", version=f"solstice-spatial {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fit = sub.add_parser("fit", help="Fit spatial domains (and optionally SVGs & signaling) on .h5ad or .pbx.")
    p_fit.add_argument("input", help="Input .h5ad file or .pbx path / HTTPS URL.")
    p_fit.add_argument("--out", "-o", required=True, type=_new_file, help="Output .h5ad path.")
    p_fit.add_argument("--spatial-key", default="spatial", help="Coordinate key in adata.obsm (default: spatial).")
    p_fit.add_argument("--sample-key", default=None, help="Multi-section column in adata.obs.")
    p_fit.add_argument("--layer", default=None, help="AnnData layer containing expression/counts.")
    p_fit.add_argument("--n-domains", type=_positive, default=None, help="Fixed domain count (default: auto-K).")
    p_fit.add_argument("--svgs", action="store_true", help="Compute spatially variable genes.")
    p_fit.add_argument("--signaling", default=None, help="Built-in L-R resource ('human' or 'mouse').")
    p_fit.add_argument("--cell-type-key", default=None, help="obs column for sender x receiver signaling breakdown.")
    p_fit.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Compute device.")
    p_fit.add_argument("--threads", type=int, default=None, help="Maximum CPU worker threads.")
    p_fit.add_argument("--seed", type=int, default=0, help="Deterministic seed (default: 0).")
    p_fit.add_argument("--save-model", default=None, type=_new_file, help="Optional .solstice path to save the fitted model.")

    p_tr = sub.add_parser("transform", help="Project a saved .solstice model onto an unseen .h5ad or .pbx slide.")
    p_tr.add_argument("model", help="Saved .solstice model archive.")
    p_tr.add_argument("input", help="Unseen .h5ad file or .pbx path / HTTPS URL.")
    p_tr.add_argument("--out", "-o", required=True, type=_new_file, help="Output .h5ad path.")
    p_tr.add_argument("--spatial-key", default="spatial", help="Coordinate key in adata.obsm (default: spatial).")
    p_tr.add_argument("--sample-key", default=None, help="Multi-section column in adata.obs.")
    p_tr.add_argument("--layer", default=None, help="AnnData layer containing expression/counts.")
    p_tr.add_argument("--fill-missing-genes", action="store_true", help="Zero-fill genes absent from unseen slide.")
    p_tr.add_argument("--threads", type=int, default=None, help="Maximum CPU worker threads.")

    args = parser.parse_args(argv)
    if importlib.util.find_spec("anndata") is None:
        parser.exit(1, "solstice: this command reads or writes .h5ad files, which needs anndata: pip install 'solstice-spatial[anndata]'\n")
    if args.cmd == "fit":
        model = SOLSTICE(device=args.device, seed=args.seed, n_threads=args.threads)
        adata = _load_input(args.input)
        adata = model.fit_anndata(
            adata,
            spatial_key=args.spatial_key,
            sample_key=args.sample_key,
            n_domains=args.n_domains,
            run_svgs=bool(args.svgs),
            lr_resource=args.signaling,
            cell_type_key=args.cell_type_key,
            layer=args.layer,
        )
        adata.write_h5ad(args.out)
        if args.save_model:
            model.save(args.save_model)
        return 0

    model = SOLSTICE.load(args.model)
    if args.threads is not None:
        model.n_threads = args.threads
    adata = _load_input(args.input)
    if is_pbx_source(adata):
        from ._pbx import PbxReader
        with PbxReader(adata) as r:
            adata = r.to_anndata(load_counts=True)
    model.transform_anndata(
        adata,
        spatial_key=args.spatial_key,
        sample_key=args.sample_key,
        fill_missing_genes=bool(args.fill_missing_genes),
        layer=args.layer,
    )
    adata.write_h5ad(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
