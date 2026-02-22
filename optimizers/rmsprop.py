"""RMSProp: exponential moving average of squared gradients."""
import numpy as np
from .base import Optimizer

class RMSProp(Optimizer):
    def __init__(self, lr=0.01, beta=0.9, eps=1e-8):
        super().__init__(lr)
        self.beta = beta
        self.eps = eps
        self.v = None

    def step(self, params, grads):
        if self.v is None:
            self.v = np.zeros_like(params)
        self.v = self.beta * self.v + (1 - self.beta) * grads ** 2
        return params - self.lr * grads / (np.sqrt(self.v) + self.eps)
