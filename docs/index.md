# daskr

`daskr` provides Python bindings for [daskr-fortran], a modern Fortran library based on
DASKR, a solver of systems of differential-algebraic equations (DAEs) of the form

$$
G(t, y, \dot{y}) = 0, \qquad y(t_0) = y_0, \quad \dot{y}(t_0) = \dot{y}_0 .
$$

It uses variable-order, variable-step BDF methods (orders 1 to 5). The linear systems of
the Newton iteration are solved with dense or banded direct methods, or with the
preconditioned Krylov method GMRES. The solver can also compute consistent initial values
and find roots of user functions during the integration.

[daskr-fortran]: https://github.com/HugoMVale/daskr

## Installation

`daskr` requires Python >= 3.12 and `numpy`. Install the latest release from PyPI:

```bash
pip install daskr
```

or the latest code from the repository (a Fortran compiler and Meson are needed):

```bash
pip install git+https://github.com/HugoMVale/daskr-python.git
```

## Quickstart

Exponential decay, $y' = -y$, written in the form $y' + y = 0$:

```python
import numpy as np

import daskr


def res(t, y, ydot):
    return ydot + y  # G(t, y, y')


result = daskr.solve_dae(
    res, (0.0, 5.0), y0=[1.0], ydot0=[-1.0], t_eval=[1.0, 2.0, 5.0], rtol=1e-8, atol=1e-10
)
print(result.success)  # True
print(np.allclose(result.y[0], np.exp(-result.t), rtol=1e-6))  # True
```

`result.y` has shape `(neq, nt)`, as in `scipy.integrate.solve_ivp`. Without `t_eval`, the
solution is returned at every internal step.

## Next

- The [user guide](guide.md) explains how to write the callbacks, choose a linear solver,
  handle initial conditions and roots, and control the solver step by step.
- [Robertson's problem](examples/robertson.ipynb): a stiff DAE with roots.
- [Heat equation](examples/heat.ipynb): Krylov methods and built-in preconditioners.
- The [API reference](reference.md).

## License

`daskr` is MIT licensed. The package bundles the DASKR library (Lawrence Livermore National
Laboratory) and the Reference BLAS; their licenses are installed next to the shared library
(`LICENSE-DASKR`, `LICENSE-BLAS`).
