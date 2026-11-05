"""One-Class SVM head (shipped default)."""

import numpy as np
from sklearn.svm import OneClassSVM
from .base import Head


class SVMHead(Head):
    def __init__(self, nu=0.4, gamma=0.001, model=None):
        self.nu = nu
        self.gamma = gamma
        self.model = model

    @property
    def name(self) -> str:
        return "svm"

    def fit(self, Z: np.ndarray) -> "SVMHead":
        clf = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma)
        clf.fit(Z)
        self.model = clf
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("SVMHead is not fitted yet.")
        return self.model.decision_function(X)

    def size_bytes(self) -> int:
        if self.model is None:
            return 0
        sv = self.model.support_vectors_
        # support vectors (n_sv x d) + dual_coef_ (n_sv) + intercept (1)
        return int((sv.size + sv.shape[0] + 1) * 4)

    def to_torch(self):
        import torch

        if self.model is None:
            raise RuntimeError("SVMHead is not fitted yet.")

        svm = self.model
        f32 = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))

        class TorchSVMHead(torch.nn.Module):
            def __init__(self, sv, alpha, gamma, bias):
                super().__init__()
                self.register_buffer("sv", sv)
                self.register_buffer("sv_sq", (sv ** 2).sum(1))
                self.register_buffer("alpha", alpha)
                self.gamma = float(gamma)
                self.bias = float(bias)

            def forward(self, z):
                d2 = (z ** 2).sum(1, keepdim=True) - 2 * z @ self.sv.T + self.sv_sq[None]
                return (torch.exp(-self.gamma * d2.clamp_min(0)) @ self.alpha + self.bias)

        return TorchSVMHead(
            sv=f32(svm.support_vectors_),
            alpha=f32(svm.dual_coef_.ravel()),
            gamma=svm._gamma,
            bias=svm.intercept_[0]
        )

