"""Mahalanobis head (Ledoit-Wolf shrunk covariance)."""

import numpy as np
from sklearn.covariance import LedoitWolf
from .base import Head


class MahalanobisHead(Head):
    def __init__(self, k_features=64):
        self.k_features = k_features
        self.lw = None
        self.mean_ = None
        self.precision_ = None

    @property
    def name(self) -> str:
        return "mahalanobis"

    def fit(self, Z: np.ndarray) -> "MahalanobisHead":
        # Ledoit-Wolf closed-form shrinkage
        lw = LedoitWolf().fit(Z)
        self.lw = lw
        self.mean_ = lw.location_
        self.precision_ = lw.get_precision()
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.lw is None:
            raise RuntimeError("MahalanobisHead is not fitted yet.")
        # Returns negative squared Mahalanobis distance
        return -self.lw.mahalanobis(X)

    def size_bytes(self) -> int:
        if self.mean_ is None:
            return 0
        d = self.mean_.shape[0]
        return int((d + d * d) * 4)

    def to_torch(self):
        import torch

        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("MahalanobisHead is not fitted yet.")

        # Eigendecomposition of symmetric precision matrix P = V * diag(S) * V^T
        # M = V * diag(sqrt(S))  so that M @ M.T = P
        eigvals, eigvecs = np.linalg.eigh(self.precision_)
        eigvals = np.clip(eigvals, a_min=1e-12, a_max=None)
        M = eigvecs @ np.diag(np.sqrt(eigvals))

        f32 = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))

        class TorchMahalanobisHead(torch.nn.Module):
            def __init__(self, mu, proj_matrix):
                super().__init__()
                self.register_buffer("mu", mu)
                self.register_buffer("M", proj_matrix)

            def forward(self, z):
                diff = z - self.mu
                proj = diff @ self.M
                # Negative squared distance
                return -(proj ** 2).sum(dim=1)

        return TorchMahalanobisHead(
            mu=f32(self.mean_),
            proj_matrix=f32(M)
        )

