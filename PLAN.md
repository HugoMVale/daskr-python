# daskr-python — plan

Python bindings for the Fortran library [daskr](https://github.com/HugoMVale/daskr) (DAE
solver, `G(t, y, ydot) = 0`), through its C API (`c/include/daskr/daskr.h`, ABI version 1)
and `ctypes`, packaged with meson-python. Model project: `~/projects/hompack-python`.

Local copy of the library: `~/projects/daskr` (tag `v0.2.0`). Read `c/README.md` and
`c/include/daskr/daskr.h` there: they are the contract.

## Status

| Phase | Content                                          | Owner (model) | Status  |
|:-----:|--------------------------------------------------|---------------|---------|
|   1   | Scaffold, build, `ctypes` declarations, smoke test | Sonnet        | done    |
|   2   | `DAESolver`, callbacks, options, `solve_dae`, tests | Sonnet        | todo    |
|  3a   | Documentation (MkDocs, examples)                  | Sonnet        | todo    |
|  3b   | CI and wheels (GitHub Actions, cibuildwheel)      | Haiku         | todo    |
|   4   | Review, fixes, feedback report                    | Opus + Sonnet | todo    |

Phases 3a and 3b run in parallel, after phase 2. Each phase ends with its log entry below.

### Log

Newest first. What the next phase needs to know; deviations from this plan, with the reason.

**2026-12-21 — phase 1 (Sonnet).** Scaffold done: `pyproject.toml`, `meson.build`,
`subprojects/daskr.wrap` (v0.2.0), `.gitignore`, `AGENTS.md`, pre-commit, README stub,
`_native.py`, `_codes.py`, `tests/test_native.py`, `tests/test_package.py`; 33 tests pass,
ruff and pyrefly clean. For phase 2:
- `_native.load_library()` returns a `CDLL` with `argtypes`/`restype` set for all 16
  functions (table `_SIGNATURES`). Handle is `c_void_p`; `daskr_message` / `daskr_status_string`
  return `bytes`. Pointer-to-array arguments are `POINTER(c_double)`/`POINTER(c_int)`:
  pass ctypes arrays (or `arr.ctypes.data_as(...)`). Structures: `Config`, `Callbacks`,
  `Statistics`; callback types `RES_FN`, `JAC_FN`, `PSETUP_FN`, `PSOLVE_FN`, `ROOTS_FN`;
  `MESSAGE_LEN`. Keep references to callbacks and to the config's arrays while in use.
- `_codes.py`: public `Status`, `IllegalReason`; private `_LinearSolver`,
  `_InitialConditions`, `_Preconditioner`, `_ILUMethod`.
- The package library has the stable name `libdaskr.so` (`daskr.dll`, `libdaskr.dylib`);
  licenses `LICENSE-DASKR` (= `original/LICENSE`) and `LICENSE-BLAS` (= `external/LICENSE`)
  are installed beside it. New modules must be added to `python.install_sources` in
  `meson.build`; `__init__.py` exports only `Status`, `IllegalReason`, `__version__` so far.
- Package version is `0.1.0` (meson.build `version`), not tied to the daskr tag.
- `uv sync` already builds and installs the editable package (the project is a member of
  the sync), so the separate `uv pip install -ve .` is only needed to rebuild.
- Python in `.venv` is 3.14 (uv picked it; `.python-version` is git-ignored).
- pytest `addopts` is `-v` (hompack's `-s` was dropped).

## Rules for every phase

- Work only in `~/projects/daskr-python`. Never edit `~/projects/daskr`,
  `~/projects/hompack-python` or `subprojects/daskr/`.
- Do not commit, push or switch branches; the orchestrator does.
- Report failures and skipped steps as they are, with the output.
- hompack-python is a model, not a template: if a pattern there looks wrong or needlessly
  complicated, do it better here and list it under "Feedback for hompack-python" in your
  report (file and line, what and why).
- Likewise, report anything in the daskr C API that makes the bindings harder ("Feedback
  for daskr").

## Architecture

```
src/daskr/
  __init__.py      public names, __version__
  _native.py       loading of the library, ABI check, ctypes Structures/CFUNCTYPEs,
                   argtypes/restype of every function in daskr.h
  _codes.py        IntEnums: Status (daskr_status_code), IllegalReason
  _errors.py       DaskrError, IntegrationError, RecoverableError, ToleranceWarning
  _options.py      frozen dataclasses: Dense, Banded, Krylov, BandedPreconditioner,
                   ILUPreconditioner, UserPreconditioner, InitialConditionOptions
  _callbacks.py    Bridge: Python functions -> C callbacks; exception capture
  _solver.py       DAESolver: one handle, its life cycle
  _solve.py        solve_dae, Result, Statistics
tests/
```

Layering: `_native` knows only C; `DAESolver` is the faithful object form of the handle;
`solve_dae` is a convenience on top of `DAESolver` and contains no `ctypes`.

## Public API (spec)

Arrays: `float64`, 1-D of length `neq`, copied on input; returned arrays are new and owned
by the caller (never views of C memory).

### Callbacks (Python signatures)

- `res(t, y, ydot) -> delta` (shape `(neq,)`). Required.
- `jac(t, y, ydot, cj) -> pd`, the iteration matrix `dG/dy + cj*dG/dydot`.
  Dense: shape `(neq, neq)`. Banded: shape `(ml + mu + 1, neq)` in the "ab" format of
  `scipy.linalg.solve_banded` (`ab[mu + i - j, j] == a[i, j]`); the binding writes it into
  the LINPACK band storage (whose first `ml` rows are work space). Optional (finite
  differences without it). Not allowed with `Krylov`.
- `roots(t, y, ydot) -> g` (shape `(nroots,)`). `nroots` is inferred by one call at the
  initial point, before `daskr_initialize`.
- `UserPreconditioner(setup, solve)`:
  `setup(t, y, ydot, savr, rwt, h, cj) -> None`,
  `solve(t, y, ydot, savr, rwt, cj, epslin, b) -> x` (shape `(neq,)`, solution of `P x = b`).
- Any callback may raise `daskr.RecoverableError` to signal a recoverable failure (C return
  value 1: the solver retries with a smaller step). Any other exception stops the
  integration (C return -1) and is re-raised, unchanged, after the C call returns. For
  `roots` (C `void`) the exception is stored and the next `res` call returns -1. Validate
  shapes and dtypes of returned values (as hompack `_callbacks._store`); a wrong shape is a
  `ValueError` raised to the user, through the same mechanism.
- KeyboardInterrupt during a long solve must work (see how hompack does it; simplify if
  possible).

### Options

```python
Dense()
Banded(ml: int, mu: int)
Krylov(max_dimension=None, orthogonalization=None, max_restarts=None, tolerance=None,
       preconditioner: None | BandedPreconditioner | ILUPreconditioner | UserPreconditioner = None)
BandedPreconditioner(ml: int, mu: int)
ILUPreconditioner(ml, mu, lenpfac, lenplufac, method: Literal["ilut", "ilutp"] = "ilut",
                  lfil, tolilut, permtol, reorder, row_norm, norm_type, scale_columns)
    # defaults: take those of daskr's heat_ilu example and say so in the docstring
UserPreconditioner(setup: Callable | None, solve: Callable)
InitialConditionOptions(max_iterations=None, max_jacobians=None, max_h=None,
                        line_search=True, newton_factor=None, step_tolerance=None)
```
`None` means "the solver's default" (0 in `daskr_config`). Validate types and ranges that
Python can check cheaply; leave the rest to the library (its message is good).

### `DAESolver`

```python
s = daskr.DAESolver(res, t0, y0, ydot0, *, rtol=1e-6, atol=1e-6, jac=None,
                    linear_solver=Dense(), roots=None,
                    initial_conditions: None | Literal["algebraic", "y"] = None,
                    algebraic=None, exclude_algebraic=False, constraints=None,
                    nonnegative=False, max_step=None, first_step=None, max_order=5,
                    max_steps=500, ic_options=None)
s.correct_initial(tout, tstop=None) -> Output          # status INITIAL_CONDITIONS
s.solve(tout, tstop=None) -> Output                    # daskr_solve
s.step(tout, tstop=None) -> Output                     # daskr_step
s.restart(t0, y0, ydot0)                               # daskr_start
s.max_step / s.max_order                               # settable properties
s.statistics -> Statistics
s.tolerances -> (rtol, atol)    # current, may have been increased by the solver
s.neq, s.nroots, s.t
s.close(); context manager; weakref.finalize for daskr_destroy
```
`Output`: frozen dataclass `status: Status, t: float, y, ydot, roots: NDArray[int8] | None`
(direction per root function, only for `ROOT_FOUND`).
Errors: `DASKR_ILLEGAL_INPUT` -> `DaskrError` (subclass of `ValueError`) with `status`,
`reason: IllegalReason`, `message` (from `daskr_message`); `DASKR_OUT_OF_MEMORY` ->
`MemoryError`; `TOO_MANY_STEPS` and `TOO_MUCH_ACCURACY` are returned (continuable); other
negative codes raise `IntegrationError(DaskrError)` with `t` where it stopped. A pending
callback exception takes precedence over all of these.

### `solve_dae`

```python
daskr.solve_dae(res, t_span, y0, ydot0, *, t_eval=None, stop_at_root=False,
                <all keyword options of DAESolver>) -> Result
```
- `tstop = t_span[1]`: the solver never evaluates beyond the end.
- `t_eval=None`: every internal step (with `daskr_step`); otherwise the points of `t_eval`
  (sorted in the direction of integration, inside `t_span`).
- Roots: recorded in `t_roots`, `y_roots`, `ydot_roots`, `root_directions` (`(nfound,
  nroots)` int8). After a root, continue unless `stop_at_root`.
- `TOO_MUCH_ACCURACY`: continue, and emit a `ToleranceWarning` once.
- `TOO_MANY_STEPS` and `IntegrationError`: stop; `success=False`, partial solution kept.
- `Result`: `t (nt,)`, `y (neq, nt)`, `ydot (neq, nt)` (scipy `solve_ivp` layout), root
  fields, `status: Status`, `message: str`, `success: bool`, `stats: Statistics`.
- `Statistics`: frozen dataclass of `daskr_statistics`, field names spelled out
  (`steps`, `res_evals`, `jac_evals`, `error_test_failures`, ... with the C name in each
  docstring).

## Phase details

### 1. Scaffold (Sonnet)
`pyproject.toml`, `meson.build`, `subprojects/daskr.wrap` (git, `v0.2.0`; options
`build_shared=true`, `blas_option=refblas`, no tests/examples), `.gitignore`, `AGENTS.md`,
`.pre-commit-config.yaml`, `README.md` (stub), `src/daskr/__init__.py`, `_native.py`,
`_codes.py`; `uv sync`, editable build. Tests: `tests/test_native.py` — ABI version; layout
of `daskr_config` (call `daskr_config_defaults` on a Structure placed in a larger buffer
filled with a sentinel: the tail must be untouched and the documented defaults must be
read back: `max_order 5`, `max_steps 500`, `krylov_max_restarts 5`,
`krylov_tolerance 0.05`, `initial_line_search 1`, `ilu_method 1`); `daskr_status_string`
for every `Status` member; the minimal program of `c/README.md` through raw `ctypes`.
Licenses: install `LICENSE-BLAS` and `LICENSE-DASKR` next to the library (DASKR license
clause 2).

### 2. Core (Sonnet)
Everything in "Public API". Tests (pytest): Robertson (dense, analytic and FD Jacobian,
`initial_conditions="algebraic"`, roots, compare with the values checked by
`~/projects/daskr/c/example/robertson.c`); a banded problem with an analytic banded `jac`
(compare with `Dense` to 1e-10 and the same step counts as FD-free dense where expected);
2-D heat with `Krylov` + each built-in preconditioner and a `UserPreconditioner` (port of
`c/example/heat.c` / `heat_ilu.c` and their checks); `y' = -y` against `exp(-t)`; every
error path (illegal input -> `DaskrError` with reason, callback exception re-raised,
`RecoverableError`, wrong return shape, KeyboardInterrupt if feasible); `t_eval`, backwards
integration, `stop_at_root`, `restart`, context manager / close, two solvers in two threads.
Coverage target 95 %. Ruff and pyrefly clean.

### 3a. Docs (Sonnet)
MkDocs Material + mkdocstrings as in hompack-python: index, quickstart, API reference,
two notebooks (Robertson with roots; heat equation with Krylov/ILU), GitHub Pages workflow.

### 3b. CI and wheels (Haiku)
Adapt `test-linux.yml`, `build-wheels.yml`, `build-deploy-pages.yml`, `codecov.yml`,
`cibw-scripts/` from hompack-python. Check the shared-library file names that daskr's
meson produces on each OS (versioned names: `libdaskr.so.0.2.0`, `daskr-0.dll`?).

### 4. Review (Opus) and fixes (Sonnet)
Review of the diff against this spec; fixes delegated; final feedback report for the user.
