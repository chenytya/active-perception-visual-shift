"""Optional evidential (EDL) head on frozen 512-d embeddings for H3 (docs/r1_fusion.md).

A linear head outputs evidence = softplus(fc(e)); alpha = evidence + 1 parameterizes a Dirichlet. The
loss is the expected squared error of Sensoy et al. (2018) plus an annealed KL term that pulls the
evidence of wrong classes towards zero. It runs on a CPU in seconds to minutes.

Valid only if the Step 1 gate shows a frozen backbone (cached embeddings equal across recognizers).
The banks hold no ``calibration``-split embeddings, so the head is not temperature-scaled.
"""
from __future__ import annotations

import hashlib

import numpy as np

CLASSES = 6


def _kl_to_uniform(alpha):
    import torch

    k = alpha.shape[-1]
    s = alpha.sum(-1)
    return (torch.lgamma(s) - torch.lgamma(torch.tensor(float(k))) - torch.lgamma(alpha).sum(-1)
            + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(s)[..., None])).sum(-1))


def edl_loss(alpha, target, kl_weight: float):
    """Sensoy et al. expected MSE + kl_weight * KL(Dir(alpha_tilde) || Dir(1)), averaged over rows."""
    import torch

    s = alpha.sum(-1, keepdim=True)
    p = alpha / s
    mse = ((target - p) ** 2 + p * (1 - p) / (s + 1)).sum(-1)
    alpha_tilde = target + (1 - target) * alpha
    return (mse + kl_weight * _kl_to_uniform(alpha_tilde)).mean()


class EDLHead:
    """Linear evidential head; ``fit`` trains it, ``alpha`` returns Dirichlet parameters [..., 6]."""

    def __init__(self, dim: int = 512, seed: int = 0) -> None:
        import torch

        torch.manual_seed(seed)
        self.seed = seed
        self.layer = torch.nn.Linear(dim, CLASSES).double()
        self.history: list[float] = []

    def fit(self, embeddings, labels, *, epochs: int = 40, anneal_epochs: int = 20, lr: float = 1e-3,
            batch_size: int = 256, weight_decay: float = 1e-4) -> "EDLHead":
        import torch

        x = torch.as_tensor(np.asarray(embeddings, dtype=np.float64))
        y = torch.as_tensor(np.asarray(labels, dtype=np.int64))
        if x.ndim != 2 or y.shape != (len(x),) or anneal_epochs < 1 or epochs < 1:
            raise ValueError("expected [N, D] embeddings, N labels and positive epoch counts")
        target = torch.nn.functional.one_hot(y, CLASSES).double()
        generator = torch.Generator().manual_seed(self.seed)
        optimizer = torch.optim.Adam(self.layer.parameters(), lr=lr, weight_decay=weight_decay)
        for epoch in range(epochs):
            kl_weight = min(1.0, epoch / anneal_epochs)
            order = torch.randperm(len(x), generator=generator)
            total = 0.0
            for start in range(0, len(x), batch_size):
                batch = order[start:start + batch_size]
                alpha = torch.nn.functional.softplus(self.layer(x[batch])) + 1
                loss = edl_loss(alpha, target[batch], kl_weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            self.history.append(total / len(x))
        return self

    def alpha(self, embeddings) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = torch.as_tensor(np.asarray(embeddings, dtype=np.float64))
            return (torch.nn.functional.softplus(self.layer(x)) + 1).numpy()

    def __call__(self, rows, view_ids, features) -> np.ndarray:
        """Alpha source for EvidentialFuser: ``features`` are the observed views' embeddings [k, 512]."""
        return self.alpha(features)

    def sha256(self) -> str:
        weight = self.layer.weight.detach().numpy().tobytes() + self.layer.bias.detach().numpy().tobytes()
        return hashlib.sha256(weight).hexdigest()

    def save(self, path) -> None:
        import torch

        torch.save(dict(state=self.layer.state_dict(), seed=self.seed, history=self.history,
                        dim=self.layer.in_features), path)

    @classmethod
    def load(cls, path) -> "EDLHead":
        import torch

        data = torch.load(path, map_location="cpu", weights_only=True)
        head = cls(int(data["dim"]), int(data["seed"]))
        head.layer.load_state_dict(data["state"])
        head.history = list(data["history"])
        return head


def vacuity(alpha) -> np.ndarray:
    """u = K / S of Dirichlet parameters [..., K]."""
    alpha = np.asarray(alpha, dtype=np.float64)
    return alpha.shape[-1] / alpha.sum(axis=-1)
