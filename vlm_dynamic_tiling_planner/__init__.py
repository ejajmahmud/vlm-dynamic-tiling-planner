"""VLM Dynamic Tiling Planner: aspect-preserving image tiling and visual token budgeter."""
from .core import (
    BatchTilingPlan,
    ImageSpec,
    TileCropBox,
    TilingError,
    TilingPlan,
    VlmTilingConfig,
    VlmTilingPlanner,
)

__version__ = "0.1.0"
__all__ = [
    "BatchTilingPlan",
    "ImageSpec",
    "TileCropBox",
    "TilingError",
    "TilingPlan",
    "VlmTilingConfig",
    "VlmTilingPlanner",
]
