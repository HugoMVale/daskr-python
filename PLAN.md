# daskr-python — plan

Python bindings for the Fortran library [daskr](https://github.com/HugoMVale/daskr) (DAE
solver, `G(t, y, ydot) = 0`), through its C API (`c/include/daskr/daskr.h`, ABI version 3)
and `ctypes`, packaged with meson-python. Model project: `~/projects/hompack-python`.

Read `c/README.md` and `c/include/daskr/daskr.h` of the version of daskr that
`subprojects/daskr.wrap` names: they are the contract.

## Status

| Phase | Content                                          | Owner (model) | Status  |
|:-----:|--------------------------------------------------|---------------|---------|
|   1   | Scaffold, build, `ctypes` declarations, smoke test | Sonnet        | done    |
|   2   | `DAESolver`, callbacks, options, `solve_dae`, tests | Sonnet        | done    |
|  3a   | Documentation (MkDocs, examples)                  | Sonnet        | done    |
|  3b   | CI and wheels (GitHub Actions, cibuildwheel)      | Haiku         | done    |
|   4   | Review, fixes, feedback report                    | Opus + Sonnet | done    |

Phases 3a and 3b run in parallel, after phase 2. Each phase ends with its log entry below.

### Log

Newest first. What the next phase needs to know; deviations from this plan, with the reason.
The parts below the log describe version 0.1.0; where they differ, the log is right.

- 2026-12-29: update to the C API of daskr 0.4.0 (ABI version 3). `KrylovOptions`, `ILUOptions`
  and `PreconditionerFunctions` begin with `size`; the first two get it from the `*_defaults`
  functions, the third from `Bridge`. `IllegalReason.PRECONDITIONER` is 47. Decisions of the
  user: the version of the package is now that of daskr (0.3.0 is skipped); the default `lfil`
  is that of the library (`None`, passed as 0); `library_version()` is public. The sparse
  solvers of the C API stay undeclared (`UNUSED_FUNCTIONS` in `tests/test_native.py`). Before
  the release: pin `subprojects/daskr.wrap` to the tag `v0.4.0` (it names the branch
  `release-0.4.0` until then), and set the date in `CHANGELOG.md`.
- 2026-12-24: update to the C API of daskr 0.3.0 (ABI version 2). `_native.py` declares only
  the functions that the package uses; `tests/test_native.py` compares the declarations with
  the header (members, functions, codes) and the layout with a C compiler. The linear solver
  and the preconditioner are native objects, which `_solver._native_linear_solver` creates
  for `daskr_initialize` and releases right after it. `Bridge` holds the callback objects as
  long as the solver lives; the finalizer releases the handle first, and must not refer to
  the bridge (a user function that refers to its solver would keep it alive). `roots` returns
  a status, so its exceptions stop at once. After a failure, the library refuses all calls
  but `restart` and the getters; the binding replaces the message by one that names
  `restart`. Kept: the signatures of `UserPreconditioner`, although the C functions receive a
  structure now. New defaults of `ILUPreconditioner`: `lenpfac=8`, `lenplufac=12` (with 5
  and 5, a 3D grid fails). The step counts of the direct methods are those of 0.1.0; those of
  `Krylov` differ within the scatter that a perturbation of 2e-16 of `y0` causes.
  Pinned to the tag `v0.3.0`: daskr fixed the points that the first round found (roots near the start,
  a root exactly at `tout`, repeated `t`, two messages). So `solve_dae` just calls again after
  a root at `tout`, and does not record the same point twice. The package contains the
  licenses of all parts of the library; `cibw-scripts/check_licenses.py` checks them in CI.
- 2026-12-21: phase 4 (review) done. Fixed: a per-solver lock (`RuntimeError` for a
  re-entrant call from a callback, a second thread, or `close` while running; the getters
  too, as the C library refuses every call on a running handle); exception hierarchy
  `DaskrError(Exception)` > `IllegalInputError(ValueError)`, `IntegrationError(RuntimeError)`
  (supersedes the spec below); return values of callbacks checked with `casting="safe"`.
  181 tests, 98 % coverage, `mkdocs build --strict` passes. Open, for the user: NaN
  residuals are not detected (as in C); the artificial `tout` of the initial-condition
  calculation in `solve_dae`; Windows wheel (DLL directory of the bundled runtime) not
  verified on CI. Decision of the user: macOS wheels keep the runner's OS version as
  minimum.
- 2026-12-21: phase 3b done (CI). Corrected by the orchestrator: no compiler installation
  in the Linux containers or on Windows (hompack's identical setup builds on all OSes);
  `uv pip install -ve . --no-build-isolation` after `uv sync` is required (the editable
  build of `uv sync` is isolated, and the rebuild on import fails).

**2026-12-21 — phase 3a (Sonnet).** Docs done: `mkdocs.yml`, `docs/{index,guide,reference}.md`,
`docs/examples/{robertson,heat}.ipynb` (executed at build, ~7 s total), `docs/hooks/copyright.py`,
`docs/css`, `docs/javascripts`, README, `docs` dependency group (no `black`, no `scipy`: not needed
by the notebooks). `mkdocs build --strict` passes. The guide and README use the new exception
names (`IllegalInputError`, `IntegrationError(RuntimeError)`, re-entrancy `RuntimeError`);
`reference.md` lists `IllegalInputError`; re-check after the rename lands.

**2026-12-21 — phase 2 (Sonnet).** Core done: `_errors.py`, `_options.py`, `_callbacks.py`,
`_solver.py`, `_solve.py`, `__init__.py`; tests `test_solver.py`, `test_solve.py`,
`test_callbacks.py`, `test_options.py`, `problems.py`, doctests in `test_package.py`. 177 tests
pass, 98 % line+branch coverage, ruff and pyrefly clean. For phase 3 (docs):
- Public names: `solve_dae, DAESolver, Result, Output, Statistics, Status, IllegalReason,
  Dense, Banded, Krylov, BandedPreconditioner, ILUPreconditioner, UserPreconditioner,
  InitialConditionOptions, DaskrError, IntegrationError, RecoverableError, ToleranceWarning`.
  All have NumPy docstrings; `solve_dae` and `DAESolver` have doctested examples.
- `Output`, `Statistics` live in `_solver.py` (not `_solve.py`: avoids a circular import).
  `DAESolver` also has `.message` (`daskr_message`), not in the spec.
- Callback arguments are *copies* (writable, owned): views could outlive the call and dangle.
  Callback return values are copied into C memory (`_check` validates shape and dtype kind).
- Exceptions: any callback exception stops the integration (C -1) and is re-raised unchanged
  after the call; `RecoverableError` -> C 1 (retry), final failure is an `IntegrationError`
  with `__cause__` = last `RecoverableError`; in `roots` (void) it is an ordinary exception.
  After an error every further callback returns -1 at once. Ctrl+C: during the C call a
  SIGINT handler only sets a flag; the next callback returns -1 and `KeyboardInterrupt` is
  raised after the call (a user-installed Python handler is called instead, and the solve ends
  with `IntegrationError(CALLBACK_STOP)`). It acts at the next callback, not inside a long user
  function. Main thread only.
- `solve_dae`: `y_roots`, `ydot_roots` have shape `(neq, nfound)` (like `y`), `root_directions`
  `(nfound, nroots)`. With `t_eval` roots are not output points, except the last one with
  `stop_at_root`. `first_step` is an absolute value there (sign from the direction); in
  `DAESolver` it is signed like in C. With `initial_conditions`, `solve_dae` first calls
  `correct_initial` (artificial step towards `t_eval[0]`, or `min(|tf-t0|, 1)`), and the
  corrected values are the first point. `tolerances` are floats if given as scalars.
- `daskr.DaskrError` subclasses `ValueError` as in the spec, hence so does `IntegrationError`
  (questionable, see the report).
- The solver in `solve_dae` runs with `max_steps` per call of `step`/`solve`; `TOO_MANY_STEPS`
  stops with `success=False`.
- Test helpers need scipy only in `tests/` (`solve_ivp` comparison).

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
Errors (superseded in phase 4, see Log): `DASKR_ILLEGAL_INPUT` -> `DaskrError` (subclass of `ValueError`) with `status`,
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
