"""Gradient checks: central finite differences, the complex-step trick, and a comparison helper.

Analytic gradients are easy to get subtly wrong, and a wrong gradient still trains, just worse.
These helpers compare a hand-written gradient against a numerical one and report the relative error.
"""
from __future__ import annotations

import numpy as np


def central_difference(fn, x, h: float = 1e-5):
    """df/dx_i ~ (f(x + h e_i) - f(x - h e_i)) / 2h, one coordinate at a time."""
    x = np.asarray(x, dtype=float)
    if h <= 0:
        raise ValueError("h must be positive")
    gradient = np.zeros_like(x)
    for index in range(x.size):
        forward = x.copy()
        backward = x.copy()
        forward.flat[index] += h
        backward.flat[index] -= h
        gradient.flat[index] = (fn(forward) - fn(backward)) / (2 * h)
    return gradient


def complex_step(fn, x, h: float = 1e-20):
    """Im(f(x + i h)) / h, which has no subtractive cancellation when fn takes complex input."""
    x = np.asarray(x, dtype=float)
    if h <= 0:
        raise ValueError("h must be positive")
    gradient = np.zeros_like(x)
    for index in range(x.size):
        probe = x.astype(complex)
        probe.flat[index] += 1j * h
        value = fn(probe)
        if np.iscomplexobj(value) and abs(np.imag(value)) > 0:
            gradient.flat[index] = float(np.imag(value)) / h
        else:
            raise ValueError("the function did not return a complex value; complex-step needs one")
    return gradient


def relative_error(analytic, numerical):
    analytic = np.asarray(analytic, dtype=float)
    numerical = np.asarray(numerical, dtype=float)
    denominator = np.maximum(np.abs(analytic) + np.abs(numerical), 1e-12)
    return float(np.max(np.abs(analytic - numerical) / denominator))


def check_gradient(fn, gradient_fn, x, tolerance: float = 1e-6, method: str = "central"):
    """Compare a gradient function with a numerical one. Returns (error, passed)."""
    x = np.asarray(x, dtype=float)
    analytic = np.asarray(gradient_fn(x), dtype=float)
    if analytic.shape != x.shape:
        raise ValueError("gradient shape does not match the parameter shape")
    numerical = central_difference(fn, x) if method == "central" else complex_step(fn, x)
    error = relative_error(analytic, numerical)
    return error, bool(error <= tolerance)
