"""Nystroem kernel approximation + linear One-Class SVM head."""

import numpy as np
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from .base import Head


def resolve_gamma(gamma, X):
    if gamma == "scale":
        var = X.var()
        return 1.0 / (X.shape[1] * var) if var > 0 else 1.0
    return float(gamma)


class NystromHead(Head):
    def __init__(self, n_components=256, nu=0.4, gamma=0.001, seed=42):
        self.n_components = n_components
        self.nu = nu
        self.gamma = gamma
        self.seed = seed
        self.ny = None
        self.svm = None

    @property
    def name(self) -> str:
        return "nystrom"

    def fit(self, Z: np.ndarray) -> "NystromHead":
        m = min(self.n_components, len(Z))
        g = resolve_gamma(self.gamma, Z)
        self.ny = Nystroem(kernel="rbf", gamma=g, n_components=m, random_state=self.seed).fit(Z)
        Z_trans = self.ny.transform(Z)
        self.svm = SGDOneClassSVM(nu=self.nu, random_state=self.seed).fit(Z_trans)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.ny is None or self.svm is None:
            raise RuntimeError("NystromHead is not fitted yet.")
        return self.svm.decision_function(self.ny.transform(X))

    def size_bytes(self) -> int:
        if self.ny is None or self.svm is None:
            return 0
        m, d = self.ny.components_.shape
        # landmarks (m x d) + effective linear weights (m) + bias (1)
        return int((m * d + m + 1) * 4)

    def to_torch(self):
        import torch

        if self.ny is None or self.svm is None:
            raise RuntimeError("NystromHead is not fitted yet.")

        # w_eff = normalization_.T @ coef_.T
        w = self.svm.coef_.ravel()
        norm_mat = self.ny.normalization_
        w_eff = norm_mat.T @ w
        intercept = float(self.svm.intercept_[0])
        components = self.ny.components_
        gamma = float(self.ny._gamma)

        f32 = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))

        class TorchNystromHead(torch.nn.Module):
            def __init__(self, comp, w_eff, gamma, bias):
                super().__init__()
                self.register_buffer("comp", comp)
                self.register_buffer("comp_sq", (comp ** 2).sum(1))
                self.register_buffer("w", w_eff)
                self.gamma = gamma
                self.bias = bias

            def forward(self, z):
                d2 = (z ** 2).sum(1, keepdim=True) - 2 * z @ self.comp.T + self.comp_sq[None]
                k = torch.exp(-self.gamma * d2.clamp_min(0))
                return k @ self.w + self.bias

        return TorchNystromHead(
            comp=f32(components),
            w_eff=f32(w_eff),
            gamma=gamma,
            bias=intercept
        )

