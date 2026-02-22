"""Simplified L-BFGS: Limited-memory BFGS quasi-Newton method."""
import numpy as np
from .base import Optimizer

class LBFGS(Optimizer):
    def __init__(self, lr=1.0, history_size=10):
        super().__init__(lr)
        self.history_size = history_size
        self.s_hist = []
        self.y_hist = []
        self.prev_params = None
        self.prev_grads = None

    def _two_loop_recursion(self, grads):
        q = grads.copy()
        m = len(self.s_hist)
        alphas = np.zeros(m)

        for i in range(m - 1, -1, -1):
            rho = 1.0 / (self.y_hist[i] @ self.s_hist[i] + 1e-10)
            alphas[i] = rho * (self.s_hist[i] @ q)
            q = q - alphas[i] * self.y_hist[i]

        if m > 0:
            gamma = (self.s_hist[-1] @ self.y_hist[-1]) / (self.y_hist[-1] @ self.y_hist[-1] + 1e-10)
            r = gamma * q
        else:
            r = q

        for i in range(m):
            rho = 1.0 / (self.y_hist[i] @ self.s_hist[i] + 1e-10)
            beta = rho * (self.y_hist[i] @ r)
            r = r + (alphas[i] - beta) * self.s_hist[i]

        return r

    def step(self, params, grads):
        if self.prev_params is not None:
            s = params - self.prev_params
            y = grads - self.prev_grads
            if y @ s > 1e-10:
                self.s_hist.append(s)
                self.y_hist.append(y)
                if len(self.s_hist) > self.history_size:
                    self.s_hist.pop(0)
                    self.y_hist.pop(0)

        direction = self._two_loop_recursion(grads)
        self.prev_params = params.copy()
        self.prev_grads = grads.copy()
        return params - self.lr * direction
