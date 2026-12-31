# User guide

## Two interfaces

- `daskr.solve_dae` integrates over an interval `t_span` in one call and returns a
  `Result`.
- `daskr.DAESolver` is the object behind it. It lets you advance the solution step by step,
  inspect it, change limits and restart (see [below](#step-by-step-control)).

Both take the same options. All arrays are `float64` and are copied on input; returned
arrays are new and owned by you.

## Writing the residual

The system is written as $G(t, y, \dot y) = 0$, and `res(t, y, ydot)` returns
$G$ as an array of shape `(neq,)`. There is no distinction between differential and
algebraic equations in the residual:

```python
def res(t, y, ydot):
    return np.array([
        ydot[0] + 0.04 * y[0] - 1e4 * y[1] * y[2],   # differential
        ydot[1] - 0.04 * y[0] + 1e4 * y[1] * y[2] + 3e7 * y[1] ** 2,
        y[0] + y[1] + y[2] - 1.0,                    # algebraic
    ])
```

The arguments `y` and `ydot` are copies: you may modify or keep them.

## Jacobian

The optional `jac(t, y, ydot, cj)` returns the *iteration matrix*

$$
\frac{\partial G}{\partial y} + c_j \frac{\partial G}{\partial \dot y},
$$

where `cj` is a scalar chosen by the solver at each step. For an ODE $y' = f(y)$ written as
$y' - f(y) = 0$ this is $c_j I - \partial f/\partial y$. Without `jac`, the matrix is
approximated by finite differences (costly for large systems). `jac` is not allowed with
`Krylov`.

For `Dense()` it returns an array of shape `(neq, neq)`. For `Banded(ml, mu)` it returns
the matrix in the "ab" format of `scipy.linalg.solve_banded`, an array of shape
`(ml + mu + 1, neq)` with

```
ab[mu + i - j, j] == a[i, j]
```

For example, for a tridiagonal matrix (`ml = mu = 1`): row 0 holds the superdiagonal
(`ab[0, 1:] = a[i, i+1]`), row 1 the diagonal, row 2 the subdiagonal (`ab[2, :-1] =
a[i+1, i]`). The binding converts it to the internal storage of the library.

## Choosing a linear solver

| `linear_solver`               | Use it when                                            |
|-------------------------------|--------------------------------------------------------|
| `Dense()` (default)           | Small or moderate systems (up to a few hundred).       |
| `Banded(ml, mu)`              | The iteration matrix is banded.                        |
| `Krylov(preconditioner=...)`  | Large, sparse systems; no matrix is stored.            |

`Krylov` accepts a preconditioner, which is critical for performance:

- `BandedPreconditioner(ml, mu)`: a banded approximation of the iteration matrix, built by
  finite differences of `res`.
- `ILUPreconditioner(ml, mu, ...)`: an incomplete LU factorization (SPARSKIT) of a sparse
  approximation built the same way. See [below](#options-of-the-ilu-preconditioner).
- `UserPreconditioner(setup, solve)`: your own. `setup(t, y, ydot, savr, rwt, h, cj)` is
  called when the preconditioner must be refreshed (it may be `None`); `solve(t, y, ydot,
  savr, rwt, cj, epslin, b)` returns the solution `x` of `P x = b`. `savr` is the residual
  and `rwt` holds the reciprocal error weights (in `solve`, divided by `sqrt(neq)`).

`Krylov(max_dimension=..., max_restarts=..., tolerance=...)` tunes GMRES. The
[heat equation example](examples/heat.ipynb) compares the options. The counters in
`Result.stats` / `DAESolver.statistics` (`linear_iterations`, `precond_solves`,
`precond_res_evals`, ...) tell you what each choice costs.

!!! warning "Check the preconditioner"
    With a weak preconditioner, the integration can succeed and the error can still be much
    larger than the tolerance. Signs are many more steps than with a direct solver, many
    `linear_convergence_failures`, and many linear iterations for each nonlinear iteration
    (1 to 3 is good). To be sure, repeat the integration with `Krylov(tolerance=0.005)`. If
    the solution changes by more than your tolerance, improve the preconditioner.

The guide of the Fortran library, [Choosing a linear
solver](https://hugomvale.github.io/daskr/page/linear-solvers.html), has more advice and
measured times. Some solvers described there (LAPACK, KLU, SuperLU) are not part of this package.

### Options of the ILU preconditioner

| Option         | Start with                                            |
|----------------|-------------------------------------------------------|
| `ml`, `mu`     | The half-bandwidths of the iteration matrix.          |
| `lenpfac`      | Nonzeros in a row of the matrix, plus 1. The default, 8, is for one unknown at each point of a 2D or 3D grid. With several, add the couplings between them. |
| `lenplufac`    | 12, the default. With the default `lfil`, the factors always fit. |
| `lfil`         | The default, `(lenpfac + lenplufac)/2`. It is the largest number of elements in each row of the factors: `lfil` in L, `lfil - 1` in U, and the diagonal. A larger value gives a better, but more expensive preconditioner. |
| `tolilut`      | 0.001, the default. A smaller value also gives a better, but more expensive preconditioner. |

`lenpfac` and `lenplufac` reserve space. They also set the default of `lfil`; if you give
`lfil`, more space than needed does not change the results. If the space is too small, the
integration fails with `Status.PRECONDITIONER_SPACE`, possibly late. Then increase `lenpfac`
(or `lenplufac`, if you gave `lfil`).

## Tolerances

`rtol` and `atol` are scalars or arrays of shape `(neq,)`. Use a vector `atol` when the
components have very different scales.

!!! note "Large `t`"
    Prefer a time that begins near zero. The numbers near `t = 1.7e9` (seconds since 1970)
    are 2.4e-7 apart, and the solver cannot take smaller steps. If the tolerances need them,
    the integration fails with `Status.ERROR_TEST_FAILED`.

## Initial conditions

The initial values `y0`, `ydot0` must be consistent: they must satisfy $G(t_0, y_0,
\dot y_0) = 0$. If you do not know consistent values, ask the solver to compute them with
`initial_conditions`:

- `"algebraic"`: you give the differential components of `y0` and the algebraic ones of
  `ydot0` are irrelevant. The solver computes the algebraic components of `y` and the
  differential components of `ydot`. Flag the algebraic components with `algebraic=[...]`
  (True for algebraic).
- `"y"`: `ydot0` is given and `y` is computed (`dG/dy` must be nonsingular).

`ic_options=InitialConditionOptions(...)` tunes the calculation, and `constraints` imposes
sign constraints on `y` during it. In `solve_dae`, the corrected values are the first point
of the result, unless `t_eval` begins after `t0`. The calculation uses an artificial step towards the first point of `t_eval`
(or `min(|tf - t0|, 1)`); if the time scale of your problem is very different, pass `t_eval`
or use `DAESolver.correct_initial`. For DAEs of index 2 or 3, use
`exclude_algebraic=True` to exclude the algebraic components from the error test.

## Roots

`roots(t, y, ydot)` returns an array of root functions; the solver locates their zeros.
The number of functions is determined by one call at the initial point. In `solve_dae`, the
roots found are in `t_roots`, `y_roots`, `ydot_roots` and `root_directions` (+1 if the
function increases through zero in the direction of integration, -1 if it decreases, 0 for
those without a zero); the integration continues after a root, unless `stop_at_root=True`.
With `t_eval`, the integration ends at its last point, and later roots are not found. A root function must not return
a NaN: that ends the integration with `Status.ROOTS_FAILED`. With `DAESolver.solve` or
`step`, the status `Status.ROOT_FOUND` is returned and `Output.roots` holds the directions;
call again to continue.

## Step-by-step control

```python
with daskr.DAESolver(res, 0.0, y0, ydot0, rtol=1e-6, atol=1e-8, roots=roots) as solver:
    solver.max_step = 0.1
    while solver.t < 10.0:
        out = solver.step(10.0, tstop=10.0)
        if out.status == daskr.Status.ROOT_FOUND:
            ...
        if out.status in (daskr.Status.TOO_MANY_STEPS, daskr.Status.TOO_MUCH_ACCURACY):
            ...  # continuable, see below
```

- `solve(tout)` integrates until `tout` and interpolates; `step(tout)` returns after each
  internal step (`Status.STEP_TAKEN`).
- `tstop` is a point that the solver never evaluates beyond (e.g. the end of the domain
  of `G`). It must not be before `tout`. If both are the same, the status is
  `Status.TSTOP_REACHED`; to go on, give a later `tstop`, or none.
- `restart(t0, y0, ydot0)` begins again, for example after a discontinuity, or [after a
  failure](#after-a-failure).
- `statistics`, `tolerances` (they can be increased by the solver) and `t` are available at
  any time.
- Release native memory with `close()` or a `with` block.

`Status.TOO_MANY_STEPS` (more than `max_steps` steps in one call) and
`Status.TOO_MUCH_ACCURACY` (tolerances too small for the machine precision; the solver
increased them) are returned, not raised: you may call again to continue. `solve_dae`
continues after the second one and emits a `ToleranceWarning`, and stops with
`success=False` after the first one.

## Errors

- `daskr.IllegalInputError` (a `ValueError`, and a `daskr.DaskrError`): the library found an
  illegal input; its `reason` (`IllegalReason`) and `message` say which. NaN and infinite
  numbers are illegal input (only `tstop` can be infinite); Python finds some of them, and
  raises an ordinary `ValueError`. Nothing has changed: correct the
  argument and call again.
- `daskr.IntegrationError` (a `RuntimeError`, and a `DaskrError`): the integration failed
  (repeated error test or convergence failures, singular iteration matrix...). `status` and
  `t` say what and where. `solve_dae` does not raise it: it returns `success=False` and the
  solution computed so far.
- `MemoryError` if the library runs out of memory; ordinary `ValueError`/`TypeError` for
  arguments that Python can check.
- Any exception raised in a callback stops the integration at once and is re-raised
  unchanged.
- `daskr.RecoverableError`: raise it from `res`, `jac` or a preconditioner function to say
  "this `y` is not acceptable here" (for example outside the domain of a function). The
  solver retries with a smaller step. If it keeps failing, an `IntegrationError` is raised
  whose `__cause__` is the last `RecoverableError`. In `roots` it is treated as any other
  exception.
- A `DAESolver` that is already running (called again from one of its callbacks, or from
  another thread) raises `RuntimeError`.
- Ctrl+C is honored at the next callback call (main thread only), and raises
  `KeyboardInterrupt`.

### After a failure

After an `IntegrationError`, an exception from one of your functions, or Ctrl+C, the
integration cannot go on. Until you call `restart`, `solve`, `step` and `correct_initial`
raise an `IllegalInputError` with the reason `IllegalReason.AFTER_FAILURE`, and `max_step`
and `max_order` cannot be changed. `t`, `statistics`, `tolerances` and `message` still work:

```python
try:
    out = solver.solve(10.0)
except daskr.IntegrationError as error:
    print(error.status, error.t)
    solver.restart(t0, y0, ydot0)  # from values that you trust
```

If Ctrl+C comes at the very end of a call, the library has finished, and the integration can
still go on. `restart` is always possible.

## Thread safety

The library has no global state: **different solvers can be used concurrently** from
different threads. One `DAESolver` must not be used by two threads at the same time. The
callbacks are Python functions and run with the interpreter lock held, so the gain from
threads is limited by what your callbacks release. A callback must not call the solver that
is calling it.
