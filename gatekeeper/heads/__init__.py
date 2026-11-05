"""Classification heads for Gatekeeper."""

from .base import Head
from .svm import SVMHead
from .mahalanobis import MahalanobisHead
from .nystrom import NystromHead
from .knn import KNNHead
from .registry import REGISTRY, get_head

__all__ = [
    "Head",
    "SVMHead",
    "MahalanobisHead",
    "NystromHead",
    "KNNHead",
    "REGISTRY",
    "get_head",
]

