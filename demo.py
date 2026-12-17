"""What a wrong gradient looks like, and how the two checks compare."""
import numpy as np

from gradcheck import central_difference, check_gradient, complex_step, relative_error


def make_problem(d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(50, d))
    y = (X @ rng.normal(size=d) > 0).astype(float)

    def loss(w):
        z = X @ w
        return float(np.mean(np.logaddexp(0, -y * z)) + 1e-3 * np.sum(w ** 2))

    def grad(w):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(y * z, -30, 30)))
        return -(X * (y * (1 - p))[:, None]).mean(axis=0) + 2e-3 * w

    def loss_complex(w):
        # log(1 + exp(-y z)) written so it accepts complex input, which logaddexp does not
        z = X @ w
        return np.mean(np.log(1 + np.exp(-y * z))) + 1e-3 * np.sum(w ** 2)

    return loss, grad, loss_complex, rng.normal(size=d)


loss, grad, loss_complex, w = make_problem()

print("the same loss, four gradients: one right and three subtly wrong")
print(f"{'gradient':<34}{'relative error':>16}{'passes 1e-6':>13}")
variants = [
    ("correct", grad),
    ("missing the L2 term", lambda v: grad(v) - 2e-3 * v),
    ("sign flipped", lambda v: -grad(v)),
    ("one feature's factor dropped", lambda v: np.where(np.arange(len(v)) == 3, 0.0, grad(v))),
]
for label, candidate in variants:
    error, passed = check_gradient(loss, candidate, w, tolerance=1e-6)
    print(f"{label:<34}{error:>16.3e}{str(passed):>13}")

print()
print("step size against accuracy, for the two numerical methods")
print(f"{'h':>10}{'central error':>16}{'complex-step error':>20}")
exact = grad(w)
for h in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
    central = relative_error(exact, central_difference(loss, w, h=h))
    try:
        complex_error = relative_error(exact, complex_step(loss_complex, w, h=h))
        shown = f"{complex_error:.3e}"
    except ValueError as exc:
        shown = f"n/a ({exc})"
    print(f"{h:>10.0e}{central:>16.3e}{shown:>20}")

print()
print("cost: finite differences need 2 evaluations per parameter")
for d in (8, 64, 256):
    loss_d, grad_d, _, w_d = make_problem(d=d, seed=d)
    error, passed = check_gradient(loss_d, grad_d, w_d, tolerance=1e-6)
    print(f"  {d:>4} parameters: {2 * d} extra loss evaluations, error {error:.2e}, passes: {passed}")
