# daskr (-python)

[![Test-Linux](https://github.com/HugoMVale/daskr-python/actions/workflows/test-linux.yml/badge.svg)](https://github.com/HugoMVale/daskr-python/actions)
[![codecov](https://codecov.io/gh/HugoMVale/daskr-python/graph/badge.svg?token=B9sFyJiweC)](https://codecov.io/gh/HugoMVale/daskr-python)
[![Latest Commit](https://img.shields.io/github/last-commit/HugoMVale/daskr-python)](https://img.shields.io/github/last-commit/HugoMVale/odrpack-python)
![PyPI - Downloads](https://img.shields.io/pypi/dm/daskr?label=PyPI%20downloads)

## Description

This Python package provides bindings to [daskr](https://github.com/HugoMVale/daskr), a
modern Fortran library, derived from DASKR, for solving systems of differential-algebraic
equations (DAEs)

$$G(t, y, \dot y) = 0, \qquad y(t_0) = y_0, \quad \dot y(t_0) = \dot y_0,$$

with variable-order, variable-step BDF methods. The bindings use the C API of daskr through
`ctypes`; the shared library is bundled in the wheels.

Features:

- Linear solvers: dense, banded, or preconditioned Krylov (GMRES), with a built-in banded
  or incomplete-LU (ILU) preconditioner, or one written in Python.
- Analytic Jacobians (dense or banded, optional: otherwise finite differences).
- Computation of consistent initial values.
- Root finding while integrating, with optional stop at the first root.
- Sign constraints, non-negativity, vector tolerances, step-by-step control (`DAESolver`).
- Exceptions raised in callbacks are re-raised as they are; `RecoverableError` asks the
  solver to retry with a smaller step.
- Independent solvers can be used from several threads.

## Installation

```sh
pip install daskr
```

From the source code (a Fortran compiler and [Meson](https://mesonbuild.com) are needed):

```sh
pip install git+https://github.com/HugoMVale/daskr-python.git
```

## Usage

Exponential decay, $y' = -y$, written as $G = y' + y = 0$:

```python
import numpy as np

import daskr


def res(t, y, ydot):
    return ydot + y


result = daskr.solve_dae(
    res, (0.0, 5.0), y0=[1.0], ydot0=[-1.0], t_eval=[1.0, 2.0, 5.0], rtol=1e-8, atol=1e-10
)
print(result.success)  # True
print(np.allclose(result.y[0], np.exp(-result.t), rtol=1e-6))  # True
```

See the [documentation](https://hugomvale.github.io/daskr-python/) for the user guide,
examples (Robertson's problem with roots; a heat equation with Krylov methods and
preconditioners) and the API reference.

## License

The Python code is under the [MIT license](LICENSE). The package also contains the compiled
library [daskr](https://github.com/HugoMVale/daskr), whose parts have these licenses:

- daskr itself: the MIT license, `LICENSE` in the package.
- DASKR (University of California): a BSD-type license, `LICENSE-DASKR` in the package.
- SPARSKIT, by Yousef Saad (University of Minnesota), which the ILU preconditioner uses: LGPL,
  version 2.1 or later, `LICENSE-SPARSKIT` in the package.

`NOTICE.md` in the package has the details, and says what to do if you distribute a program
with it. The source code is in the repository of daskr, at the version that
[`subprojects/daskr.wrap`](https://github.com/HugoMVale/daskr-python/blob/main/subprojects/daskr.wrap)
names, and in the source distribution (sdist) of this package. The library is a separate file,
which you can replace by a modified one.
