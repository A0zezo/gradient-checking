# gradient-checking

Numerical gradient checks: central finite differences, the complex-step trick, and a helper that
reports the relative error between a hand-written gradient and a numerical one. The demo feeds it one
correct gradient and three subtly wrong ones.

## Layout

```
gradcheck/checks.py    central_difference, complex_step, relative_error, check_gradient
tests/test_checks.py   7 tests: quadratic, softmax cross-entropy, wrong gradient, validation
demo.py                the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
the same loss, four gradients: one right and three subtly wrong
gradient                            relative error  passes 1e-6
correct                                  1.370e-10         True
missing the L2 term                      3.930e-02        False
sign flipped                             1.000e+00        False
one feature's factor dropped             1.000e+00        False

step size against accuracy, for the two numerical methods
         h   central error  complex-step error
     1e-02       8.188e-06           8.188e-06
     1e-04       8.139e-10           8.188e-10
     1e-06       1.388e-09           8.175e-14
     1e-08       1.253e-07           1.192e-16
     1e-10       1.332e-05           4.171e-16

cost: finite differences need 2 evaluations per parameter
     8 parameters: 16 extra loss evaluations, error 3.81e-10, passes: True
    64 parameters: 128 extra loss evaluations, error 1.33e-08, passes: True
   256 parameters: 512 extra loss evaluations, error 1.22e-07, passes: True
```

`python -m pytest -q`:

```
7 passed, 1 warning in 0.05s
```

## What the numbers say

- The correct gradient gives a relative error of 1.37e-10. Dropping the L2 term gives 3.93e-2, a
  flipped sign gives 1.0, and zeroing one feature gives 1.0: each failure mode has its own signature,
  which is what makes the check worth running.
- Step size decides accuracy for finite differences: 8.2e-6 at h=1e-2, 8.1e-10 at 1e-4, then worse
  again at 1e-8 and 1e-10 as cancellation takes over. Complex-step keeps improving, to 4.2e-16.
- Cost is the argument for complex-step: finite differences need two loss evaluations per parameter,
  so 256 parameters means 512 extra passes. Complex-step needs one per parameter and is exact to
  machine precision.
- The 256-parameter check still passes at 1.22e-7 relative error, close to the 1e-6 default tolerance,
  which is a warning that finite differences get shakier as models grow.

## Limits

- Complex-step needs a loss that accepts complex input, which rules out anything calling
  `np.logaddexp`, comparisons, or a library that casts to float. The demo shows the fix: rewrite the
  expression.
- One-directional checks only. A gradient can pass along every coordinate and still be wrong in a
  correlated direction; random projections help and are not implemented.
- No batching or vectorised perturbations, so each check costs 2n forward passes.
- Relative error is a heuristic threshold. The right tolerance depends on the loss magnitude and the
  dtype, and 1e-6 is a starting point rather than a rule.
