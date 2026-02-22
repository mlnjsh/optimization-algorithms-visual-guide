"""Vanilla Gradient Descent: theta = theta - lr * grad"""
import numpy as np
from .base import Optimizer

class GradientDescent(Optimizer):
    def __init__(self, lr=0.01):
        super().__init__(lr)

    def step(self, params, grads):
        return params - self.lr * grads
