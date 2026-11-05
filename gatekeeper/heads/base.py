"""Abstract base class and protocol for classification heads."""

from abc import ABC, abstractmethod
import numpy as np


class Head(ABC):
    """Abstract plug-in head for the Gatekeeper model.

    Downstream stages (fit, calibrate, evaluate, predictor, ONNX export) interact
    only through these four methods.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the head."""
        pass

    @abstractmethod
    def fit(self, Z: np.ndarray) -> "Head":
        """Fit the head on training oral features Z (already scaled and feature-selected)."""
        pass

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        """Score features X (higher score = more mouth-like)."""
        pass

    @abstractmethod
    def size_bytes(self) -> int:
        """Memory / on-disk footprint of the fitted head parameters in bytes."""
        pass

    @abstractmethod
    def to_torch(self):
        """Returns a torch.nn.Module implementing the head score for ONNX export."""
        pass

