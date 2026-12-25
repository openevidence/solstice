"""
SOLSTICE: Unified Zero-Tuning Spatial Operator Learning for Signaling,
Tissue Interfaces & Cellular Ecosystems.
"""
from .geometry import SpatialComplex, NyquistGrid
from .domains import DomainModel, DomainResult
from .svg import find_svgs, SVGResult
from .ccc import find_signaling, CCCResult
from .anndata_io import SOLSTICE

__version__ = "0.14.0"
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
]
