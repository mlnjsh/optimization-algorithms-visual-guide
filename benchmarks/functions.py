"""Benchmark optimization test functions and their gradients."""
import numpy as np


def sphere(x):
    return np.sum(x ** 2)

def sphere_grad(x):
    return 2 * x


def rosenbrock(x):
    return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2

def rosenbrock_grad(x):
    dx = -2 * (1 - x[0]) + 200 * (x[1] - x[0] ** 2) * (-2 * x[0])
    dy = 200 * (x[1] - x[0] ** 2)
    return np.array([dx, dy])


def rastrigin(x):
    n = len(x)
    return 10 * n + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

def rastrigin_grad(x):
    return 2 * x + 20 * np.pi * np.sin(2 * np.pi * x)


def ackley(x):
    n = len(x)
    sum_sq = np.sum(x ** 2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    return -20 * np.exp(-0.2 * np.sqrt(sum_sq / n)) - np.exp(sum_cos / n) + 20 + np.e

def ackley_grad(x):
    n = len(x)
    sum_sq = np.sum(x ** 2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    sqrt_term = np.sqrt(sum_sq / n) + 1e-10
    d1 = 20 * 0.2 * x / (n * sqrt_term) * np.exp(-0.2 * sqrt_term)
    d2 = 2 * np.pi * np.sin(2 * np.pi * x) / n * np.exp(sum_cos / n)
    return d1 + d2


def beale(x):
    return ((1.5 - x[0] + x[0]*x[1])**2 +
            (2.25 - x[0] + x[0]*x[1]**2)**2 +
            (2.625 - x[0] + x[0]*x[1]**3)**2)


def himmelblau(x):
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2
