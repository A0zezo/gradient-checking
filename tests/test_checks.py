import numpy as np
import pytest

from gradcheck import central_difference, check_gradient, complex_step, relative_error


def quadratic(x):
    return float(np.sum(x ** 2))


def quadratic_grad(x):
    return 2 * x


def quadratic_complex(x):
    return np.sum(x ** 2)


def test_central_difference_on_a_quadratic():
    x = np.array([1.0, -2.0, 3.5])
    assert np.allclose(central_difference(quadratic, x), 2 * x, atol=1e-8)


def test_complex_step_is_more_accurate_than_finite_differences():
    x = np.array([0.1, 0.2, 0.3])
    exact = 2 * x
    complex_error = relative_error(exact, complex_step(quadratic_complex, x))
    central_error = relative_error(exact, central_difference(quadratic, x))
    assert complex_error < central_error
    assert complex_error < 1e-12


def test_check_gradient_accepts_a_correct_gradient():
    x = np.array([0.5, -1.5, 2.0])
    error, passed = check_gradient(quadratic, quadratic_grad, x)
    assert passed and error < 1e-8


def test_check_gradient_rejects_a_wrong_gradient():
    x = np.array([0.5, -1.5, 2.0])
    error, passed = check_gradient(quadratic, lambda v: 3 * v, x)
    assert not passed and error > 0.1


def test_relative_error_handles_zero_entries():
    assert relative_error(np.array([0.0]), np.array([0.0])) == 0.0
    assert relative_error(np.array([1.0]), np.array([1.0 + 1e-9])) < 1e-8


def test_gradient_of_a_softmax_cross_entropy():
    def loss(w):
        logits = np.array([w[0] * 2 + w[1], w[0] - w[1] * 3, w[2]])
        shifted = logits - logits.max()
        log_probs = shifted - np.log(np.exp(shifted).sum())
        return float(-log_probs[1])

    def grad(w):
        logits = np.array([w[0] * 2 + w[1], w[0] - w[1] * 3, w[2]])
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        d_logits = probs.copy()
        d_logits[1] -= 1.0
        return np.array([d_logits[0] * 2 + d_logits[1], d_logits[0] - d_logits[1] * 3, d_logits[2]])

    w = np.array([0.3, -0.7, 0.2])
    error, passed = check_gradient(loss, grad, w, tolerance=1e-6)
    assert passed, error


def test_validation():
    with pytest.raises(ValueError):
        central_difference(quadratic, np.zeros(2), h=0)
    with pytest.raises(ValueError):
        complex_step(quadratic, np.zeros(2))
    with pytest.raises(ValueError):
        check_gradient(quadratic, lambda v: np.zeros(5), np.zeros(3))
