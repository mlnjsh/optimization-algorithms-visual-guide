"""Compare all optimizers on the Rosenbrock function."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from benchmarks.functions import rosenbrock, rosenbrock_grad
from optimizers import GradientDescent, SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW, LBFGS

optimizers = {
    "Gradient Descent": GradientDescent(lr=0.001),
    "SGD": SGD(lr=0.001, noise_scale=0.05),
    "Momentum": Momentum(lr=0.001, beta=0.9),
    "Nesterov": Nesterov(lr=0.001, beta=0.9),
    "AdaGrad": AdaGrad(lr=0.1),
    "RMSProp": RMSProp(lr=0.01),
    "Adam": Adam(lr=0.05),
    "AdamW": AdamW(lr=0.05),
    "L-BFGS": LBFGS(lr=0.01),
}

x0 = [-1.5, 1.5]
n_iters = 500

print("Optimizer Comparison on Rosenbrock Function")
print(f"Start: {x0}, Minimum: [1, 1], f(min) = 0")
print("=" * 60)

for name, opt in optimizers.items():
    x_final = opt.optimize(rosenbrock, rosenbrock_grad, x0, n_iters)
    final_loss = rosenbrock(x_final)
    print(f"{name:20s} | Final: [{x_final[0]:+.4f}, {x_final[1]:+.4f}] | Loss: {final_loss:.6f}")

print("=" * 60)
