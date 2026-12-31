# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/). Before 1.0.0 the API may still
change.

## [0.4.0] - 2026-12-31

Update to [daskr 0.4.0](https://github.com/HugoMVale/daskr/releases/tag/v0.4.0). The version
number is now that of daskr; there is no version 0.3.0 of this package.

### Migration from 0.2.0

- **`ILUPreconditioner` has a new default for `lfil`:** `(lenpfac + lenplufac)/2`, which is 10
  with the other default values; it was 5. The step counts can change. For the old value, give
  `lfil=5`.
- **`max_order` cannot be raised above the value given to `DAESolver`.** With `Dense` and
  `Banded`, 3 was always accepted. To raise the order later, give the highest one to the
  constructor, and lower it with the property.
- **`IllegalReason.PRECONDITIONER` is 47**, instead of 53. This matters only if you use the
  number instead of the name.
- **Step counts and the last digits of the results can change**, also with `Dense` and
  `Banded`. Do not compare them exactly with those of 0.2.0.

### Added

- `library_version`: the version of the library daskr that the package contains.

### Changed

- `ILUPreconditioner`: `lfil` can be `None`, the new default. `lfil=0` means the same; it left
  only the diagonal of the factors, a weak preconditioner.
- The error norm is calculated in one pass, which takes less time.

### Fixed

- `nonnegative`: the solution between two steps, that of the last step, and the `y` that
  `roots` receives could have negative components, smaller than the tolerances.
- `BandedPreconditioner` and `ILUPreconditioner`: with a small `atol`, the integration could
  fail at the start with `Status.PRECONDITIONER_FAILED`, if a component and its derivative
  were zero.
- After `max_order` was raised, the solver could choose the order of the next step with an
  error estimate from values that no step had computed.
- `ILUPreconditioner` with `scale_columns`: a part of the scaling was in single precision.
- The documentation of `lfil` was wrong: it limits all the elements in each row of the factors,
  not only those in addition to the elements of the matrix.
- The other changes of daskr 0.4.0: see its
  [changelog](https://github.com/HugoMVale/daskr/blob/v0.4.0/CHANGELOG.md).

## [0.2.0] - 2026-12-24

Update to [daskr 0.3.0](https://github.com/HugoMVale/daskr/releases/tag/v0.3.0), with its new
C interface. All function signatures are those of 0.1.0.

### Migration from 0.1.0

- **After a failure, call `restart`.** A failure is an `IntegrationError`, an exception from
  one of your functions, or Ctrl+C. Until `restart`, the other calls that continue the
  integration raise `IllegalInputError`. If you called `solve` again after such an error,
  call `restart` first. Nothing changes after `TOO_MANY_STEPS` and `TOO_MUCH_ACCURACY`: call
  again.
- **`ILUPreconditioner` reserves more space:** `lenpfac=8` and `lenplufac=12` (both were 5).
  The results do not change. To save memory, give the old values.
- **If you test for `Status.CALLBACK_STOP`** to find out that the ILU preconditioner had too
  little space, test for `Status.PRECONDITIONER_SPACE` now.
- **With `Krylov`, step counts can change slightly**, and results by rounding errors. Do not
  compare them exactly with those of 0.1.0. With `Dense` and `Banded`, nothing changes.

### Added

- `Status.PRECONDITIONER_SPACE` and `Status.ROOTS_FAILED`.
- `IllegalReason.H0`, `LINEAR_SOLVER`, `AFTER_FAILURE`, `NOT_FINITE` and `ORDER_CHANGE`.

### Changed

- After a failure, `solve`, `step`, `correct_initial`, and changes of `max_step` and
  `max_order` are refused until `restart` (`IllegalReason.AFTER_FAILURE`).
- NaN and infinite input is refused with a `ValueError` (an `IllegalInputError` if the library
  finds it). An infinite `tstop` is allowed.
- A NaN from `roots` ends the integration with `Status.ROOTS_FAILED`. It was reported as a
  root.
- A change of `max_order` that the solver cannot make has the reason `ORDER_CHANGE`; it was
  `MAX_ORDER`.
- With a large `t0`, such as a Unix time, a step always advances `t`. If the tolerances need
  smaller steps, the integration fails with `Status.ERROR_TEST_FAILED`; before, the same `t`
  was returned several times, and the errors could be large.
- An exception in `roots` stops the integration at once, without another call of `res`.
- New defaults of `ILUPreconditioner`: `lenpfac=8`, `lenplufac=12`. With the old ones, a 3D
  heat equation failed at the first step.
- The package has no `LICENSE-BLAS` any more, because the library contains no BLAS code.

### License

- The ILU preconditioner uses routines of SPARSKIT, which are under the LGPL, version 2.1 or
  later. The package now says so, and contains the licenses of all parts of the library
  (`LICENSE`, `LICENSE-DASKR`, `LICENSE-SPARSKIT`) and a `NOTICE.md`. Version
  0.1.0 has the same routines, but did not mention this license. The Python code stays under
  the MIT license.

### Fixed

- A NaN from `res` or `jac` could give a solution of NaN that was reported as a success. Now
  the solver tries a smaller step, and then fails with an `IntegrationError`.
- `solve_dae` raised an `IllegalInputError`, and lost the solution, if a root was exactly at
  the end of `t_span` or at a point of `t_eval`. `DAESolver.solve`, called again with the
  same `tout`, was refused; now it returns `TOUT_REACHED` or `TSTOP_REACHED`.
- After a root at a small `t`, the integration often ended with an `IllegalInputError`
  (`ROOTS_TOO_CLOSE`), although there was only one simple root.
- `solve_dae` with `initial_conditions` was refused for some spans because of a rounding
  error, for example `t_span=(0.3, 0.9)`.
- `IntegrationError.__cause__` is the last `RecoverableError` also if the calculation of the
  initial values or the preconditioner failed.
- `DAESolver.t` is the point reached also after a failure, and does not change if `restart` is
  refused.
- A solver could be used after its memory was released, which could crash Python: in a
  `__del__` or `atexit` function, or in a copy of the solver. Now it raises a `ValueError`.
- `solve_dae` with `t_eval` and very small tolerances could stop with `TOO_MUCH_ACCURACY`,
  although the integration advanced.
- `solve_dae` failed at the end if `y0` and `ydot0` were scalars.
- Ctrl+C raises `KeyboardInterrupt` also if a user function was running a solver of its own.
- Integers above `2**31 - 1` are refused. They were changed silently.
- The fixes of daskr 0.3.0: see its
  [changelog](https://github.com/HugoMVale/daskr/blob/v0.3.0/CHANGELOG.md). Several concern
  other cases of roots near the start, and `tstop`.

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

[0.4.0]: https://github.com/HugoMVale/daskr-python/releases/tag/v0.4.0
[0.2.0]: https://github.com/HugoMVale/daskr-python/releases/tag/v0.2.0
[0.1.0]: https://github.com/HugoMVale/daskr-python/releases/tag/v0.1.0
