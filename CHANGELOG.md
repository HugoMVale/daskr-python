# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/). Before 1.0.0 the API may still
change.

## [0.1.0] - 2026-12-21

First release: Python bindings to [daskr](https://github.com/HugoMVale/daskr) 0.2.0, a
solver of differential-algebraic equations `G(t, y, y') = 0` with variable-order BDF
methods. The bindings call the C API of daskr through `ctypes`; the shared library is
bundled in the wheels.

### Added

- `solve_dae`: integration over `t_span`, at the points of `t_eval` or at every step,
  with a `Result` in the layout of SciPy's `solve_ivp` (`t`, `y`, `ydot`, the roots found,
  `status`, `message`, `success`, `stats`). The solver never evaluates beyond the end of
  `t_span`.
- `DAESolver`: one solver and its life cycle, for step-by-step control: `step`, `solve`,
  `correct_initial`, `restart`, the `max_step` and `max_order` properties, `statistics`,
  `tolerances`, `close` (or a `with` block).
- Linear solvers: `Dense`, `Banded(ml, mu)` and `Krylov` (GMRES), with the built-in
  `BandedPreconditioner` or `ILUPreconditioner`, or a `UserPreconditioner` written in
  Python.
- Optional analytic Jacobians, dense or banded (in the format of
  `scipy.linalg.solve_banded`); otherwise they are approximated by finite differences.
- Consistent initial values (`initial_conditions="algebraic"` or `"y"`), with
  `InitialConditionOptions`.
- Root finding during the integration, with the direction of each zero, and an optional
  stop at the first root (`stop_at_root`).
- Scalar or vector tolerances, sign `constraints`, `nonnegative`, `exclude_algebraic` for
  systems of index 2 or 3.
- Errors: `IllegalInputError` (a `ValueError`) for illegal input, with the reason given
  by the library; `IntegrationError` (a `RuntimeError`) for a failed integration;
  `ToleranceWarning` when the solver increases the tolerances. An exception raised in a
  user function is re-raised unchanged; `RecoverableError` asks the solver to retry with
  a smaller step. Ctrl+C interrupts a solve.
- Separate solvers can be used from different threads; a solver that is running refuses
  any other call with a `RuntimeError`.
- Wheels for Linux, macOS and Windows; documentation with a user guide and two example
  notebooks.

[0.1.0]: https://github.com/HugoMVale/daskr-python/releases/tag/v0.1.0
