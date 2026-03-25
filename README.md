# Optimization Algorithms: A Visual Guide

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> From gradient descent to Adam — every optimizer explained with math, code, and visualizations.

This repository provides clean Python implementations of the most important optimization algorithms used in machine learning and deep learning, along with visual comparisons on benchmark functions.

---

## Optimizers Implemented

| Optimizer | Update Rule | Key Idea |
|-----------|-------------|----------|
| **Gradient Descent** | $\theta = \theta - \alpha \nabla L$ | Vanilla full-batch gradient descent |
| **SGD** | $\theta = \theta - \alpha \nabla L_i$ | Stochastic updates with mini-batches |
| **Momentum** | $v = \beta v + \nabla L; \quad \theta = \theta - \alpha v$ | Accelerate with exponential moving average of gradients |
| **Nesterov (NAG)** | Look-ahead gradient + momentum | Corrected momentum with anticipatory update |
| **AdaGrad** | Per-parameter adaptive learning rates (accumulate squared gradients) | Good for sparse features |
| **RMSProp** | Exponential decay of squared gradient history | Fixes AdaGrad's diminishing learning rate |
| **Adam** | Momentum + RMSProp with bias correction | Most popular default optimizer |
| **AdamW** | Adam with decoupled weight decay | Better generalization than L2 regularization |
| **L-BFGS** | Quasi-Newton using curvature approximation | Fast convergence for smooth problems |

---

## Benchmark Functions

| Function | Formula | Properties |
|----------|---------|------------|
| Sphere | $f(x) = \sum x_i^2$ | Convex, smooth, easy |
| Rosenbrock | $f(x,y) = (1-x)^2 + 100(y-x^2)^2$ | Narrow curved valley |
| Rastrigin | $f(x) = 10n + \sum [x_i^2 - 10\cos(2\pi x_i)]$ | Many local minima |
| Ackley | Complex multimodal surface | Nearly flat outer region |
| Beale | Flat regions with sharp minimum | Tests precision |
| Himmelblau | Four identical local minima | Multi-modal |

---

## Quick Start

```bash
git clone https://github.com/mlnjsh/optimization-algorithms-visual-guide.git
cd optimization-algorithms-visual-guide
pip install numpy matplotlib

# Compare all optimizers on Rosenbrock function
python visualizations/comparison.py

# See convergence curves
python visualizations/convergence_plot.py

# 2D contour plots with optimization paths
python visualizations/contour_plot.py
```

## Project Structure

```
optimization-algorithms-visual-guide/
  optimizers/
    __init__.py
    base.py            # Abstract base optimizer
    gradient_descent.py
    sgd.py
    momentum.py
    nesterov.py
    adagrad.py
    rmsprop.py
    adam.py
    adamw.py
    lbfgs.py
  benchmarks/
    __init__.py
    functions.py       # Test functions (Rosenbrock, Rastrigin, etc.)
  visualizations/
    comparison.py      # Side-by-side optimizer comparison
    convergence_plot.py
    contour_plot.py
  README.md
  requirements.txt
```

## References

- Kingma & Ba, 2014 — [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- Loshchilov & Hutter, 2017 — [Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101)
- Ruder, 2016 — [An Overview of Gradient Descent Optimization Algorithms](https://arxiv.org/abs/1609.04747)

## License

MIT


---

## Contributors & Domain Experts

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/mlnjsh">
        <img src="https://github.com/mlnjsh.png" width="80px;" alt="Milan Amrut Joshi"/><br />
        <sub><b>Milan Amrut Joshi</b></sub>
      </a><br />
      <sub>Project Author</sub>
    </td>
    <td align="center">
      <a href="https://github.com/sagarvegad">
        <img src="https://github.com/sagarvegad.png" width="80px;" alt="Sagar Vegad"/><br />
        <sub><b>Sagar Vegad</b></sub>
      </a><br />
      <sub>Optimization visualization</sub>
    </td>
    <td align="center">
      <a href="https://github.com/jettify">
        <img src="https://github.com/jettify.png" width="80px;" alt="jettify"/><br />
        <sub><b>jettify</b></sub>
      </a><br />
      <sub>pytorch-optimizer library</sub>
    </td>
  </tr>
</table>
