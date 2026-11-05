"""Coreset k-Nearest-Neighbors head."""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from .base import Head


def kcenter_greedy(X, m, seed=42):
    """Greedy k-centre subset selection."""
    n = len(X)
    m = min(m, n)
    sq = (X * X).sum(1)
    chosen = np.empty(m, dtype=int)
    chosen[0] = int(np.random.default_rng(seed).integers(n))
    d = sq + sq[chosen[0]] - 2.0 * (X @ X[chosen[0]])
    for i in range(1, m):
        chosen[i] = int(np.argmax(d))
        np.minimum(d, sq + sq[chosen[i]] - 2.0 * (X @ X[chosen[i]]), out=d)
    return chosen


class KNNHead(Head):
    def __init__(self, n_neighbors=5, coreset_size=256, seed=42):
        self.n_neighbors = n_neighbors
        self.coreset_size = coreset_size
        self.seed = seed
        self.core = None
        self.nn = None

    @property
    def name(self) -> str:
        return "knn"

    def fit(self, Z: np.ndarray) -> "KNNHead":
        idx = kcenter_greedy(Z, self.coreset_size, self.seed)
        self.core = Z[idx]
        k = min(self.n_neighbors, len(self.core))
        self.nn = NearestNeighbors(n_neighbors=k).fit(self.core)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.nn is None:
            raise RuntimeError("KNNHead is not fitted yet.")
        dists, _ = self.nn.kneighbors(X, n_neighbors=min(self.n_neighbors, len(self.core)))
        return -dists.mean(axis=1)

    def size_bytes(self) -> int:
        if self.core is None:
            return 0
        return int(self.core.size * 4)

    def to_torch(self):
        import torch

        if self.core is None:
            raise RuntimeError("KNNHead is not fitted yet.")

        core = torch.tensor(np.asarray(self.core, dtype=np.float32))
        k = min(self.n_neighbors, len(self.core))

        class TorchKNNHead(torch.nn.Module):
            def __init__(self, core_pts, k_val):
                super().__init__()
                self.register_buffer("core", core_pts)
                self.register_buffer("core_sq", (core_pts ** 2).sum(1))
                self.k = k_val

            def forward(self, z):
                d2 = (z ** 2).sum(1, keepdim=True) - 2 * z @ self.core.T + self.core_sq[None]
                dist = torch.sqrt(d2.clamp_min(1e-12))
                topk_dists, _ = torch.topk(dist, k=self.k, dim=1, largest=False)
                return -topk_dists.mean(dim=1)

        return TorchKNNHead(core, k)

