"""2D contour plots showing optimization paths on Rosenbrock."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from benchmarks.functions import rosenbrock, rosenbrock_grad
from optimizers import GradientDescent, Momentum, Adam, RMSProp

optimizers = {
    "GD": GradientDescent(lr=0.001),
    "Momentum": Momentum(lr=0.001),
    "RMSProp": RMSProp(lr=0.01),
    "Adam": Adam(lr=0.05),
}

x0 = [-1.5, 1.5]
n_iters = 500

# Create contour grid
x_range = np.linspace(-2, 2, 200)
y_range = np.linspace(-1, 3, 200)
X, Y = np.meshgrid(x_range, y_range)
Z = np.zeros_like(X)
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        Z[i, j] = rosenbrock(np.array([X[i, j], Y[i, j]]))

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]

for ax, (name, opt), color in zip(axes.flat, optimizers.items(), colors):
    opt.optimize(rosenbrock, rosenbrock_grad, x0, n_iters)
    path = opt.path

    ax.contour(X, Y, Z, levels=np.logspace(-1, 3.5, 20), cmap="viridis", alpha=0.6)
    ax.plot(path[:, 0], path[:, 1], color=color, linewidth=1.5, alpha=0.8)
    ax.plot(path[0, 0], path[0, 1], "ko", markersize=6)
    ax.plot(1, 1, "r*", markersize=12)
    ax.set_title(name, fontsize=14)
    ax.set_xlim(-2, 2)
    ax.set_ylim(-1, 3)

plt.suptitle("Optimization Paths on Rosenbrock Function", fontsize=16)
plt.tight_layout()
plt.savefig("contour_paths.png", dpi=150)
print("Saved contour_paths.png")
