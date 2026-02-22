"""Nesterov Accelerated Gradient: look-ahead gradient computation."""
import numpy as np
from .base import Optimizer

class Nesterov(Optimizer):
    def __init__(self, lr=0.01, beta=0.9):
        super().__init__(lr)
        self.beta = beta
        self.v = None

    def step(self, params, grads):
        if self.v is None:
            self.v = np.zeros_like(params)
        v_prev = self.v.copy()
        self.v = self.beta * self.v + self.lr * grads
        return params - (1 + self.beta) * self.v + self.beta * v_prev
