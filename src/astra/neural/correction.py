"""Learned corrections between a cheap and an expensive model of the same objective.

Multi-fidelity setting: ``f_high(z)`` is accurate but expensive (for example a
trajectory propagated under Sun + planet gravity, ~1.6 s), ``f_low(z)`` is a cheap
physical approximation of it (patched conics, ~1 ms). The models here learn the
discrepancy ``delta(z) = f_high(z) - f_low(z)`` from a small number of expensive
evaluations, so that ``f_low + delta`` can be searched at the cheap model's cost.

The learned part only has to represent the *difference* between two physical
models, never the objective itself: all of the structure the cheap model already
captures (resonances, launch geometry, flyby turning) comes from physics.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class CorrectionModel(Protocol):
    """A regression model of ``delta(z)`` with an uncertainty estimate."""

    def fit(self, z: np.ndarray, delta: np.ndarray) -> None: ...

    def predict(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of ``delta`` at each row of ``z``."""
        ...


class _Standardizer:
    def __init__(self, data: np.ndarray, floor: float) -> None:
        self.mean = data.mean(axis=0)
        self.scale = np.maximum(data.std(axis=0), floor)

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return np.asarray((data - self.mean) / self.scale, dtype=np.float64)


class NeuralCorrection:
    """Bootstrap ensemble of small multilayer perceptrons.

    Each member is trained (full-batch Adam with weight decay) on a bootstrap
    resample of the data from its own random initialization; the spread of the
    members' predictions is the uncertainty used by the optimizer to explore.
    Later fits continue from the previous weights (``refit_epochs``), because the
    data set only grows by a few points between fits.
    Training is done in PyTorch; prediction uses the trained weights in NumPy,
    which is much faster for the many single-point calls made by a local search.
    """

    def __init__(
        self,
        n_members: int = 5,
        hidden: int = 64,
        epochs: int = 400,
        refit_epochs: int = 100,
        lr: float = 5.0e-3,
        weight_decay: float = 1.0e-4,
        seed: int = 0,
    ) -> None:
        self.n_members = n_members
        self.hidden = hidden
        self.epochs = epochs
        self.refit_epochs = refit_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.rng = np.random.default_rng(seed)
        self._weights: list[list[tuple[np.ndarray, np.ndarray]]] = []
        self._nets: list[object] = []
        self._zs: _Standardizer | None = None
        self._ys: _Standardizer | None = None

    def fit(self, z: np.ndarray, delta: np.ndarray) -> None:
        import torch

        z = np.asarray(z, dtype=np.float64)
        y = np.asarray(delta, dtype=np.float64).reshape(-1, 1)
        self._zs = _Standardizer(z, floor=1.0e-6)
        self._ys = _Standardizer(y, floor=1.0e-9)
        zt_all = self._zs(z)
        yt_all = self._ys(y)
        n = len(z)
        warm = len(self._nets) == self.n_members
        if not warm:
            self._nets = []
        self._weights = []
        for member in range(self.n_members):
            torch.manual_seed(int(self.rng.integers(2**31)))
            idx = self.rng.integers(0, n, size=n) if n > 1 else np.zeros(1, dtype=int)
            zt = torch.tensor(zt_all[idx], dtype=torch.float64)
            yt = torch.tensor(yt_all[idx], dtype=torch.float64)
            if warm:
                net = self._nets[member]
            else:
                net = torch.nn.Sequential(
                    torch.nn.Linear(z.shape[1], self.hidden),
                    torch.nn.Tanh(),
                    torch.nn.Linear(self.hidden, self.hidden),
                    torch.nn.Tanh(),
                    torch.nn.Linear(self.hidden, 1),
                ).double()
                self._nets.append(net)
            assert isinstance(net, torch.nn.Sequential)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            for _ in range(self.refit_epochs if warm else self.epochs):
                opt.zero_grad()
                loss = torch.mean((net(zt) - yt) ** 2)
                loss.backward()  # type: ignore[no-untyped-call]
                opt.step()
            layers = [m for m in net if isinstance(m, torch.nn.Linear)]
            self._weights.append(
                [
                    (m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                    for m in layers
                ]
            )

    def predict(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._zs is None or self._ys is None:
            raise RuntimeError("NeuralCorrection.predict called before fit")
        h0 = self._zs(np.atleast_2d(np.asarray(z, dtype=np.float64)))
        outs = []
        for layers in self._weights:
            h = h0
            for i, (w, b) in enumerate(layers):
                h = h @ w + b
                if i < len(layers) - 1:
                    h = np.tanh(h)
            outs.append(h[:, 0])
        stacked = np.stack(outs) * self._ys.scale[0] + self._ys.mean[0]
        return stacked.mean(axis=0), stacked.std(axis=0)


class LinearCorrection:
    """Ridge regression on ``[1, z]``: the non-neural ablation of :class:`NeuralCorrection`.

    It predicts no uncertainty (standard deviation 0).
    """

    def __init__(self, ridge: float = 1.0e-6) -> None:
        self.ridge = ridge
        self._coef: np.ndarray | None = None
        self._zs: _Standardizer | None = None

    def fit(self, z: np.ndarray, delta: np.ndarray) -> None:
        z = np.asarray(z, dtype=np.float64)
        self._zs = _Standardizer(z, floor=1.0e-6)
        a = np.hstack([np.ones((len(z), 1)), self._zs(z)])
        reg = self.ridge * np.eye(a.shape[1])
        reg[0, 0] = 0.0
        self._coef = np.linalg.solve(a.T @ a + reg, a.T @ np.asarray(delta, dtype=np.float64))

    def predict(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._coef is None or self._zs is None:
            raise RuntimeError("LinearCorrection.predict called before fit")
        zz = np.atleast_2d(np.asarray(z, dtype=np.float64))
        mean = np.hstack([np.ones((len(zz), 1)), self._zs(zz)]) @ self._coef
        return mean, np.zeros(len(zz))
