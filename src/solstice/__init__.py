"""
SOLSTICE: Unified Zero-Tuning Spatial Operator Learning for Signaling,
Tissue Interfaces & Cellular Ecosystems.
"""
from .geometry import SpatialComplex, NyquistGrid
from .domains import DomainModel, DomainResult
from .svg import find_svgs, SVGResult
from .signaling import find_signaling, CCCResult
from .anndata_io import SOLSTICE
from ._lr_resources import get_lr_resource
from ._pbx import PbxReader, PbxError, is_pbx_source, read_pbx, load_pbx

__version__ = "0.28.0"
__all__ = [
    "SOLSTICE",
    "SpatialComplex",
    "NyquistGrid",
    "DomainModel",
    "DomainResult",
    "SVGResult",
    "CCCResult",
    "find_svgs",
    "find_signaling",
    "PbxReader",
    "get_lr_resource",
    "PbxError",
    "is_pbx_source",
    "read_pbx",
    "load_pbx",
]
