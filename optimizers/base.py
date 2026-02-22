"""Abstract base class for optimizers."""

import numpy as np
from abc import ABC, abstractmethod


class Optimizer(ABC):
    def __init__(self, lr=0.01):
        self.lr = lr
        self.path = []

    @abstractmethod
    def step(self, params, grads):
        """Update parameters given gradients. Returns updated params."""
        pass

    def optimize(self, func, grad_func, x0, n_iters=200):
        """Run optimization and track the path."""
        x = np.array(x0, dtype=float)
        self.path = [x.copy()]
        self.loss_history = [func(x)]

        for _ in range(n_iters):
            g = grad_func(x)
            x = self.step(x, g)
            self.path.append(x.copy())
            self.loss_history.append(func(x))

        self.path = np.array(self.path)
        return x
