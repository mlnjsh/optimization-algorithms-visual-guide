"""Plot convergence curves for all optimizers on Rosenbrock."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from benchmarks.functions import rosenbrock, rosenbrock_grad
from optimizers import GradientDescent, Momentum, AdaGrad, RMSProp, Adam, AdamW

optimizers = {
    "GD": GradientDescent(lr=0.001),
    "Momentum": Momentum(lr=0.001),
    "AdaGrad": AdaGrad(lr=0.1),
    "RMSProp": RMSProp(lr=0.01),
    "Adam": Adam(lr=0.05),
    "AdamW": AdamW(lr=0.05),
}

x0 = [-1.5, 1.5]
n_iters = 500

plt.figure(figsize=(10, 6))
for name, opt in optimizers.items():
    opt.optimize(rosenbrock, rosenbrock_grad, x0, n_iters)
    plt.semilogy(opt.loss_history, label=name, linewidth=1.5)

plt.xlabel("Iteration")
plt.ylabel("Loss (log scale)")
plt.title("Optimizer Convergence on Rosenbrock Function")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("convergence.png", dpi=150)
print("Saved convergence.png")
