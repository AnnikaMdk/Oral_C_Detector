"""Head registry for plug-in classifiers."""

from typing import Dict, Type
from .base import Head
from .svm import SVMHead
from .mahalanobis import MahalanobisHead
from .nystrom import NystromHead
from .knn import KNNHead

REGISTRY: Dict[str, Type[Head]] = {
    "svm": SVMHead,
    "mahalanobis": MahalanobisHead,
    "nystrom": NystromHead,
    "knn": KNNHead,
}


def get_head(name: str, **kwargs) -> Head:
    name_clean = name.lower().strip()
    if name_clean not in REGISTRY:
        raise ValueError(f"Unknown head '{name}'. Available: {list(REGISTRY.keys())}")
    return REGISTRY[name_clean](**kwargs)

