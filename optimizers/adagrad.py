"""AdaGrad: per-parameter adaptive learning rate using accumulated squared gradients."""
import numpy as np
from .base import Optimizer

class AdaGrad(Optimizer):
    def __init__(self, lr=0.1, eps=1e-8):
        super().__init__(lr)
        self.eps = eps
        self.G = None

    def step(self, params, grads):
        if self.G is None:
            self.G = np.zeros_like(params)
        self.G += grads ** 2
        return params - self.lr * grads / (np.sqrt(self.G) + self.eps)
