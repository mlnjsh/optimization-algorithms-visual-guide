"""Stochastic Gradient Descent with optional noise to simulate mini-batch."""
import numpy as np
from .base import Optimizer

class SGD(Optimizer):
    def __init__(self, lr=0.01, noise_scale=0.1):
        super().__init__(lr)
        self.noise_scale = noise_scale

    def step(self, params, grads):
        noisy_grad = grads + self.noise_scale * np.random.randn(*grads.shape)
        return params - self.lr * noisy_grad
