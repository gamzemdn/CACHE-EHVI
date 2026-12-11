"""Isolated Track B experimental acquisition strategies for CACHE-EHVI.

Strictly isolated from frozen Track A scientific sources and outputs.
"""

from .b1_reference import B1ReferenceSelector
from .b2_pairwise import B2PairwiseSelector
from .b3_adaptive import B3AdaptiveSelector
from .b4_pruning import B4PrunedSelector, PruningTier

__all__ = [
    "B1ReferenceSelector",
    "B2PairwiseSelector",
    "B3AdaptiveSelector",
    "B4PrunedSelector",
    "PruningTier",
]
