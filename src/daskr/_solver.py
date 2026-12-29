"""`DAESolver`: the object form of a daskr handle."""

import contextlib
import ctypes
import threading
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from daskr import _native
from daskr._callbacks import Bridge
from daskr._codes import (
    IllegalReason,
    Status,
    _ILUMethod,
    _InitialConditions,
)
from daskr._errors import IllegalInputError, IntegrationError
from daskr._options import (
    _INT_MAX,
    Banded,
    BandedPreconditioner,
    Dense,
    ILUPreconditioner,
    InitialConditionOptions,
    Krylov,
    UserPreconditioner,
)

_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_CONTINUABLE = (Status.TOO_MANY_STEPS, Status.TOO_MUCH_ACCURACY)
# The failures that repeated `RecoverableError`s can cause
_RECOVERABLE = (
    Status.CALLBACK_RECOVERABLE,
    Status.INITIAL_CONDITIONS_FAILED,
    Status.PRECONDITIONER_FAILED,
    Status.KRYLOV_FAILED,
)


@dataclass(frozen=True)
class Statistics:
    """Counters, step sizes and orders of the integration since the last start.

    The counters begin again after the calculation of the initial values, which is
    therefore not included.

    The name of the member of `daskr_statistics` is given for each field.

    Attributes
    ----------
    steps : int
        Steps taken (`nst`).
    res_evals : int
        Calls of `res`, not counting those of a built-in preconditioner (`nre`).
    jac_evals : int
        Evaluations of the iteration matrix (`nje`); with `Krylov`, preconditioner
        setups.
    error_test_failures : int
        Error test failures (`netf`).
    nonlinear_convergence_failures : int
        Convergence failures of the Newton iteration (`ncfn`).
    linear_convergence_failures : int
        Convergence failures of the Krylov iteration (`ncfl`).
    nonlinear_iterations : int
        Newton iterations (`nni`).
    linear_iterations : int
        Krylov iterations (`nli`).
    precond_solves : int
        Preconditioner solves (`nps`).
    root_evals : int
        Calls of `roots` (`nrte`).
    precond_res_evals : int
        Calls of `res` by a built-in preconditioner (`nre_precond`); the total is
        `res_evals + precond_res_evals`.
    last_step_size : float
        Step size of the last successful step (`h_last`).
    next_step_size : float
        Step size of the next step (`h_next`).
    t_internal : float
        Point reached internally, beyond `t` after an interpolation (`tn`).
    last_order : int
        Order of the last successful step (`order_last`).
    next_order : int
        Order of the next step (`order_next`).
    """

    steps: int
    res_evals: int
    jac_evals: int
    error_test_failures: int
    nonlinear_convergence_failures: int
    linear_convergence_failures: int
    nonlinear_iterations: int
    linear_iterations: int
    precond_solves: int
    root_evals: int
    precond_res_evals: int
    last_step_size: float
    next_step_size: float
    t_internal: float
    last_order: int
    next_order: int


@dataclass(frozen=True, eq=False)
class Output:
    """Result of a call of `DAESolver.solve`, `step` or `correct_initial`.

    Attributes
    ----------
    status : Status
        Why the call returned. Besides `STEP_TAKEN`, `TSTOP_REACHED`, `TOUT_REACHED`,
        `INITIAL_CONDITIONS` and `ROOT_FOUND`, the continuable `TOO_MANY_STEPS` and
        `TOO_MUCH_ACCURACY` are returned (not raised).
    t : float
        Point reached.
    y, ydot : ndarray of shape (neq,)
        Solution and its derivative at `t`; new arrays owned by the caller.
    roots : ndarray of int8, shape (nroots,), or None
        After `ROOT_FOUND`: for each root function, 1 if it has a zero and increases in
        the direction of integration, -1 if it has a zero and decreases, 0 if it has no
        zero. `None` otherwise.
    """

    status: Status
    t: float
    y: NDArray[np.float64]
    ydot: NDArray[np.float64]
    roots: NDArray[np.int8] | None = None


def _vector(name: str, value: ArrayLike, size: int | None = None) -> NDArray[np.float64]:
    """Copy `value` to a contiguous, 1-D `float64` array (of a given size)."""
    try:
        array = np.array(value, dtype=np.float64, ndmin=1, order="C")
    except (TypeError, ValueError) as error:
        raise TypeError(f"`{name}` must be an array of real numbers.") from error
    if array.ndim != 1 or array.size == 0 or (size is not None and array.size != size):
        expected = f"({size},)" if size is not None else "(neq,) with neq >= 1"
        raise ValueError(f"`{name}` must have shape {expected}, but got {array.shape}.")
    return array


def _flags(name: str, value: ArrayLike, size: int) -> NDArray[np.int32]:
    """Copy `value` to an `int32` array of `size` elements."""
    array = np.array(value, ndmin=1, order="C")
    if array.shape != (size,):
        raise ValueError(f"`{name}` must have shape ({size},), but got {array.shape}.")
    if array.dtype.kind not in "biu" and not (
        array.dtype.kind == "f" and np.all(array == np.round(array))
    ):
        raise TypeError(f"`{name}` must be an array of integers or booleans.")
    if np.any(np.abs(array.astype(np.float64)) > _INT_MAX):
        raise ValueError(f"`{name}` has a value out of range.")
    return array.astype(np.int32)


def _ptr(array: NDArray[Any], ctype: Any = ctypes.c_double) -> Any:
    return array.ctypes.data_as(ctypes.POINTER(ctype))


def _set_if(config: Any, name: str, value: Any) -> None:
    if value is not None:
        setattr(config, name, value)


@contextlib.contextmanager
def _native_linear_solver(
    library: Any, linear_solver: Dense | Banded | Krylov, bridge: Bridge
) -> Iterator[int]:
    """Yield a `daskr_linear_solver` for the options `linear_solver`, and release it.

    `daskr_initialize` copies it. The constructors return NULL if the memory runs out;
    this must be checked, because NULL is also a legal argument with another meaning.
    """
    preconditioner = result = None
    try:
        if isinstance(linear_solver, Dense):
            result = library.daskr_dense_solver(bridge.jac)
        elif isinstance(linear_solver, Banded):
            result = library.daskr_banded_solver(
                linear_solver.ml, linear_solver.mu, bridge.jac
            )
        else:
            if linear_solver.preconditioner is not None:
                preconditioner = _native_preconditioner(
                    library, linear_solver.preconditioner, bridge
                )
                if preconditioner is None:
                    raise MemoryError("daskr: out of memory for the preconditioner.")
            options = _native.KrylovOptions()
            library.daskr_krylov_options_defaults(
                ctypes.byref(options), ctypes.sizeof(options)
            )
            for name in (
                "max_dimension", "orthogonalization", "max_restarts", "tolerance"
            ):  # fmt: skip
                _set_if(options, name, getattr(linear_solver, name))
            result = library.daskr_krylov_solver(preconditioner, ctypes.byref(options))
        if result is None:
            raise MemoryError("daskr: out of memory for the linear solver.")
        yield result
    finally:
        library.daskr_linear_solver_destroy(result)  # NULL is ignored
        library.daskr_preconditioner_destroy(preconditioner)


def _native_preconditioner(
    library: Any,
    preconditioner: BandedPreconditioner | ILUPreconditioner | UserPreconditioner,
    bridge: Bridge,
) -> int | None:
    """Return a new `daskr_preconditioner`, or None if the memory runs out."""
    if isinstance(preconditioner, UserPreconditioner):
        assert bridge.preconditioner is not None
        return library.daskr_user_preconditioner(
            ctypes.byref(bridge.preconditioner), None
        )
    if isinstance(preconditioner, BandedPreconditioner):
        return library.daskr_banded_preconditioner(preconditioner.ml, preconditioner.mu)
    options = _native.ILUOptions()
    library.daskr_ilu_options_defaults(ctypes.byref(options), ctypes.sizeof(options))
    for name in (
        "ml", "mu", "lenpfac", "lenplufac", "reorder", "row_norm", "norm_type",
        "scale_columns", "tolilut", "permtol",
    ):  # fmt: skip
        setattr(options, name, getattr(preconditioner, name))
    _set_if(options, "lfil", preconditioner.lfil)
    options.method = (
        _ILUMethod.ILUT if preconditioner.method == "ilut" else _ILUMethod.ILUTP
    )
    return library.daskr_ilu_preconditioner(ctypes.byref(options))


def _check_int(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"`{name}` must be an integer, but got {value!r}.")
    if value < minimum:
        raise ValueError(f"`{name}` must be >= {minimum}, but got {value}.")
    if value > _INT_MAX:
        raise ValueError(f"`{name}` must be <= {_INT_MAX}, but got {value}.")


def _check_real(name: str, value: float | None, *, sign: bool = False) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating):
        raise TypeError(f"`{name}` must be a real number, but got {value!r}.")
    if not np.isfinite(value) or (value <= 0 and not sign) or (value == 0 and sign):
        raise ValueError(f"`{name}` must be {'nonzero' if sign else 'positive'}.")
    return float(value)


class DAESolver:
    """Solver of the differential-algebraic system `G(t, y, y') = 0`.

    Object form of a daskr handle: it is created at the initial point, and advanced with
    `solve` or `step`. For a one-call interface, see `solve_dae`. A solver must not be
    used by two threads at the same time (different solvers can). It holds native memory:
    release it with `close` or a `with` block (otherwise, the garbage collector does it).

    The arrays that the solver hands to your functions (`y`, `ydot`, ...) are copies,
    which you can keep. The functions must return real arrays of the stated shape; the
    solver copies them.

    Parameters
    ----------
    res : callable
        `res(t, y, ydot) -> delta`, the residual `G(t, y, ydot)`, shape `(neq,)`.
    t0 : float
        Initial point.
    y0, ydot0 : array_like, shape (neq,)
        Initial values of the solution and its derivative (copied). They must be
        consistent, or be made so with `initial_conditions`.
    rtol, atol : float or array_like, default 1e-6
        Relative and absolute tolerances: scalars, or arrays of shape `(neq,)`. The error
        test is `|e_i| <= rtol_i |y_i| + atol_i` in a weighted RMS norm.
    jac : callable, optional
        `jac(t, y, ydot, cj) -> pd`, the iteration matrix `dG/dy + cj*dG/dydot`: shape
        `(neq, neq)` for `Dense`, `(ml + mu + 1, neq)` ("ab" format of
        `scipy.linalg.solve_banded`) for `Banded`. Without it, the matrix is approximated
        by finite differences. Not allowed with `Krylov`.
    linear_solver : Dense or Banded or Krylov, default Dense()
        The method for the linear systems of the Newton iteration.
    roots : callable, optional
        `roots(t, y, ydot) -> g`, root functions whose zeros are located; shape
        `(nroots,)`. `nroots` is the size of the value returned by one call at the
        initial point (made by the constructor).
    initial_conditions : {"algebraic", "y"}, optional
        Compute consistent initial values: `"algebraic"` computes the algebraic components
        of `y` and the differential components of `ydot` (needs `algebraic`); `"y"`
        computes `y` from `ydot` (needs a nonsingular `dG/dy`). They are computed by
        `correct_initial`, or at the first call of `solve` or `step`.
    algebraic : array_like of bool, shape (neq,), optional
        True for the algebraic components, False for the differential ones.
    exclude_algebraic : bool, default False
        Exclude the algebraic components from the error test (needed for DAEs of index 2
        or 3; needs `algebraic`).
    constraints : array_like of int, shape (neq,), optional
        Sign constraints of `y`: 0 none, 1 `y >= 0`, 2 `y > 0`, -1 `y <= 0`, -2 `y < 0`.
        They act only on the calculation of the initial values and on the check of the
        initial `y`.
    nonnegative : bool, default False
        Keep all components of the solution non-negative during the integration, also
        between two steps. It does not apply to `ydot`.
    max_step : float, optional
        Maximum absolute step size; default no limit.
    first_step : float, optional
        Initial step size, with the sign of the direction of integration (positive to go
        forward); default automatic.
    max_order : int, default 5
        Maximum order of the method, 1 to 5.
    max_steps : int, default 500
        Maximum number of steps in one call of `solve` or `step`.
    ic_options : InitialConditionOptions, optional
        Controls of the calculation of the initial conditions.

    Attributes
    ----------
    neq : int
        Number of equations.
    nroots : int
        Number of root functions.
    t : float
        Point reached by the last call (initially, `t0`).
    message : str
        Description of the last status of the solver (`daskr_message`).

    Raises
    ------
    IllegalInputError
        If the library finds an illegal input (`reason` tells which).
    ValueError, TypeError
        If an argument is wrong in a way that Python checks.
    MemoryError
        If the memory runs out.

    Examples
    --------
    Exponential decay, `y' = -y`, written as `y' + y = 0`:

    >>> import daskr
    >>> def res(t, y, ydot):
    ...     return ydot + y
    >>> with daskr.DAESolver(res, 0.0, [1.0], [-1.0], rtol=1e-8, atol=1e-10) as solver:
    ...     out = solver.solve(1.0)
    >>> out.status
    <Status.TOUT_REACHED: 3>
    >>> round(float(out.y[0]), 6)
    0.367879
    """

    def __init__(
        self,
        res: Callable,
        t0: float,
        y0: ArrayLike,
        ydot0: ArrayLike,
        *,
        rtol: float | ArrayLike = 1e-6,
        atol: float | ArrayLike = 1e-6,
        jac: Callable | None = None,
        linear_solver: Dense | Banded | Krylov = Dense(),  # noqa: B008
        roots: Callable | None = None,
        initial_conditions: Literal["algebraic", "y"] | None = None,
        algebraic: ArrayLike | None = None,
        exclude_algebraic: bool = False,
        constraints: ArrayLike | None = None,
        nonnegative: bool = False,
        max_step: float | None = None,
        first_step: float | None = None,
        max_order: int = 5,
        max_steps: int = 500,
        ic_options: InitialConditionOptions | None = None,
    ) -> None:
        if not callable(res):
            raise TypeError("`res` must be callable.")
        for name, function in (("jac", jac), ("roots", roots)):
            if function is not None and not callable(function):
                raise TypeError(f"`{name}` must be callable or None.")
        self._t = float(t0)
        y = _vector("y0", y0)
        ydot = _vector("ydot0", ydot0, y.size)
        neq = y.size
        self._neq = neq

        config = _native.Config()
        library = _native.load_library()
        library.daskr_config_defaults(ctypes.byref(config), ctypes.sizeof(config))
        keep: list[Any] = []  # arrays pointed to by the configuration, until it is used

        # tolerances
        rtol_a, atol_a = (np.array(x, dtype=np.float64, ndmin=1) for x in (rtol, atol))
        for name, array in (("rtol", rtol_a), ("atol", atol_a)):
            if array.ndim != 1 or array.size not in (1, neq):
                raise ValueError(f"`{name}` must be a scalar or have shape ({neq},).")
        if rtol_a.size != atol_a.size:
            rtol_a, atol_a = (np.broadcast_to(a, (neq,)).copy() for a in (rtol_a, atol_a))
        rtol_a, atol_a = np.ascontiguousarray(rtol_a), np.ascontiguousarray(atol_a)
        self._scalar_tol = rtol_a.size == 1
        config.ntol = rtol_a.size
        config.rtol, config.atol = _ptr(rtol_a), _ptr(atol_a)
        keep += [rtol_a, atol_a]

        # linear solver and preconditioner
        psetup = psolve = None
        band = None
        if isinstance(linear_solver, Banded):
            band = (linear_solver.ml, linear_solver.mu)
        elif isinstance(linear_solver, Krylov):
            if jac is not None:
                raise ValueError("`jac` is not allowed with the `Krylov` linear solver.")
            if isinstance(linear_solver.preconditioner, UserPreconditioner):
                psetup = linear_solver.preconditioner.setup
                psolve = linear_solver.preconditioner.solve
        elif not isinstance(linear_solver, Dense):
            raise TypeError(
                "`linear_solver` must be `Dense()`, `Banded(...)` or `Krylov(...)`, "
                f"but got {linear_solver!r}."
            )

        # initial conditions, algebraic components, constraints
        if initial_conditions not in (None, "algebraic", "y"):
            raise ValueError("`initial_conditions` must be None, 'algebraic' or 'y'.")
        if initial_conditions is not None:
            config.initial_conditions = (
                _InitialConditions.ALGEBRAIC
                if initial_conditions == "algebraic"
                else _InitialConditions.Y
            )
        if algebraic is None and (initial_conditions == "algebraic" or exclude_algebraic):
            raise ValueError(
                "`algebraic` is required with `initial_conditions='algebraic'` or "
                "`exclude_algebraic=True`."
            )
        if algebraic is not None:
            algebraic_a = _flags("algebraic", algebraic, neq)
            config.algebraic = _ptr(algebraic_a, ctypes.c_int)
            keep.append(algebraic_a)
        config.exclude_algebraic = bool(exclude_algebraic)
        if constraints is not None:
            constraints_a = _flags("constraints", constraints, neq)
            config.constraints = _ptr(constraints_a, ctypes.c_int)
            keep.append(constraints_a)
        if ic_options is not None:
            if not isinstance(ic_options, InitialConditionOptions):
                raise TypeError("`ic_options` must be an `InitialConditionOptions`.")
            _set_if(config, "initial_max_iterations", ic_options.max_iterations)
            _set_if(config, "initial_max_jacobians", ic_options.max_jacobians)
            _set_if(config, "initial_max_h", ic_options.max_h)
            config.initial_line_search = bool(ic_options.line_search)
            _set_if(config, "initial_newton_factor", ic_options.newton_factor)
            _set_if(config, "initial_step_tolerance", ic_options.step_tolerance)

        # step controls
        config.hmax = _check_real("max_step", max_step)
        config.h0 = _check_real("first_step", first_step, sign=True)
        _check_int("max_order", max_order, 1)
        _check_int("max_steps", max_steps, 1)
        config.max_order, config.max_steps = max_order, max_steps
        config.nonnegative = bool(nonnegative)
        self._config_max_step = max_step
        self._config_max_order = max_order
        self._max_step = max_step
        self._max_order = max_order

        # root functions: their number is the size of one evaluation
        nroots = 0
        if roots is not None:
            g = np.asarray(roots(self._t, y.copy(), ydot.copy()))
            if g.ndim != 1 or g.size == 0:
                raise ValueError(
                    f"`roots` must return a non-empty 1-D array, but got shape {g.shape}."
                )
            nroots = g.size
        self._nroots = nroots

        self._bridge = Bridge(
            neq,
            nroots,
            res,
            jac,
            psetup,
            psolve,
            roots,
            band=band if jac is not None else None,
        )

        # the handle
        self._closed = False
        self._lock = threading.Lock()
        handle = library.daskr_create()
        if handle is None:
            raise MemoryError("daskr_create failed: out of memory.")
        self._handle = handle
        # It runs before the attributes of the solver are released, among them the bridge
        # with the callback objects, whose addresses the handle has. It must not refer to
        # the bridge: a user function that refers to the solver would keep it alive.
        self._finalizer = weakref.finalize(self, library.daskr_destroy, handle)
        # At exit, the system frees the memory; a daemon thread can still use the handle
        self._finalizer.atexit = False
        try:
            with _native_linear_solver(library, linear_solver, self._bridge) as native:
                code = library.daskr_initialize(
                    handle, self._bridge.res, neq, ctypes.byref(config),
                    self._bridge.roots, nroots, native, None,
                )  # fmt: skip
            self._check(code)
            self._start(self._t, y, ydot)
        except BaseException:
            self.close()
            raise

    # --- life cycle ---

    def close(self) -> None:
        """Release the native memory of the solver. Closing twice is harmless.

        Any other method raises `ValueError` after `close`. It raises `RuntimeError` if
        the solver is running (for example, if called from a callback).
        """
        if self._closed:
            return
        with self._guard():
            self._closed = True
            self._finalizer()

    def __enter__(self) -> "DAESolver":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @contextlib.contextmanager
    def _guard(self) -> Iterator[Any]:
        """Yield the library, with exclusive use of the handle.

        The lock is not waited for: if it is held, the solver is running a library call
        of another thread, or of the same thread (a callback that calls the solver).
        The C library refuses every call on a running handle, the getters included.
        """
        # The finalizer can have run although this object is still in use: in a `__del__`
        # of a reference cycle, or in a copy of the solver (which has the same handle)
        if self._closed or not self._finalizer.alive:
            raise ValueError("The solver is closed.")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError(
                "The solver is running: it cannot be used by a callback of its own, or "
                "by two threads at the same time."
            )
        try:
            yield _native.load_library()
        finally:
            self._lock.release()

    # --- errors ---

    @property
    def message(self) -> str:
        """Description of the last status of the solver (`daskr_message`)."""
        with self._guard() as library:
            return library.daskr_message(self._handle).decode(errors="replace")

    def _check(self, code: int, t: float | None = None) -> None:
        """Raise the exception of an error code of the library."""
        if code >= 0 or code in _CONTINUABLE:
            return
        library = _native.load_library()
        message = library.daskr_message(self._handle).decode(errors="replace")
        status = Status(code)
        if status == Status.ILLEGAL_INPUT:
            reason = IllegalReason(library.daskr_status_detail(self._handle))
            if reason == IllegalReason.AFTER_FAILURE:
                message = (
                    "The integration failed or was stopped, and cannot go on: call "
                    "`restart` first."
                )
            raise IllegalInputError(message, status, reason)
        if status == Status.OUT_OF_MEMORY:
            raise MemoryError(message)
        error = IntegrationError(message, status, self._t if t is None else t)
        if status in _RECOVERABLE:
            error.__cause__ = self._bridge.recoverable
        raise error

    # --- integration ---

    def _start(
        self, t0: float, y0: NDArray[np.float64], ydot0: NDArray[np.float64]
    ) -> None:
        """Start the integration (the caller holds the guard)."""
        library = _native.load_library()
        code = self._bridge.call(
            library.daskr_start, self._handle, t0, _ptr(y0), _ptr(ydot0)
        )
        self._check(code)
        self._t = t0
        self._max_step, self._max_order = self._config_max_step, self._config_max_order

    def restart(self, t0: float, y0: ArrayLike, ydot0: ArrayLike) -> None:
        """Begin a new integration of the same problem at `t0` (counters are reset).

        Needed after an `IntegrationError`, after an exception of a user function, and
        after Ctrl+C. Until then, the calls that continue the integration or change its
        options raise `IllegalInputError` (`IllegalReason.AFTER_FAILURE`).

        The tolerances, `max_step` and `max_order` go back to the values given to the
        constructor.

        Parameters
        ----------
        t0 : float
            New initial point.
        y0, ydot0 : array_like, shape (neq,)
            Initial values (copied).
        """
        with self._guard():
            y = _vector("y0", y0, self._neq)
            ydot = _vector("ydot0", ydot0, self._neq)
            self._start(float(t0), y, ydot)

    def _run(
        self,
        function_name: str,
        tout: float,
        tstop: float | None,
        *,
        correct: bool = False,
    ) -> Output:
        with self._guard() as library:
            function = getattr(library, function_name)
            tstop_c = (
                None if tstop is None else ctypes.byref(ctypes.c_double(float(tstop)))
            )
            y = np.empty(self._neq)
            ydot = np.empty(self._neq)
            if correct:
                code = self._bridge.call(
                    function, self._handle, float(tout), tstop_c, _ptr(y), _ptr(ydot)
                )
                self._check(code)
                return Output(Status(code), self._t, y, ydot)

            t = ctypes.c_double(self._t)
            found = (ctypes.c_int * self._nroots)() if self._nroots else None
            try:
                code = self._bridge.call(
                    function, self._handle, float(tout), tstop_c, ctypes.byref(t),
                    _ptr(y), _ptr(ydot), found,
                )  # fmt: skip
            finally:
                self._t = t.value  # unchanged by illegal input
            self._check(code, t.value)
            status = Status(code)
            directions = None
            if status == Status.ROOT_FOUND and found is not None:
                directions = np.array(found, dtype=np.int8)
            return Output(status, t.value, y, ydot, directions)

    def correct_initial(self, tout: float, tstop: float | None = None) -> Output:
        """Compute consistent initial values (needs `initial_conditions`).

        It must be called before the first step. Otherwise, `solve` and `step` do it at
        the first call.

        Parameters
        ----------
        tout : float
            Point towards which the integration will go: it gives the direction.
        tstop : float, optional
            A point that the integration must not pass; not before `tout`.

        Returns
        -------
        Output
            With status `INITIAL_CONDITIONS`, the point `t0`, and the computed `y` and
            `ydot`.

        Raises
        ------
        DaskrError
            For illegal input (for example, no `initial_conditions` option).
        IntegrationError
            If the calculation failed.
        """
        return self._run("daskr_correct_initial", tout, tstop, correct=True)

    def solve(self, tout: float, tstop: float | None = None) -> Output:
        """Integrate towards `tout`, with interpolation at `tout`.

        It returns at `tout`, at `tstop`, when a root is found (call it again with the
        same `tout` to go on), or when a continuable problem occurs.

        Parameters
        ----------
        tout : float
            Point where the solution is wanted. Its position relative to `t` gives the
            direction of integration.
        tstop : float, optional
            A point that the integration must not pass (for example, the end of the
            domain of `G`). It must not be before `tout`. If both are the same, the status
            is `TSTOP_REACHED`; to go on, give a later `tstop`, or none. Give it from the
            first call on: without it, the solver can already be beyond that point
            internally (`statistics.t_internal`), and then refuses it.

        Returns
        -------
        Output
            Its `status` is `TOUT_REACHED`, `TSTOP_REACHED`, `ROOT_FOUND`, or one of the
            continuable `TOO_MANY_STEPS` and `TOO_MUCH_ACCURACY` (the solver increased the
            tolerances: see `tolerances`; call again to continue).

        Raises
        ------
        DaskrError
            For illegal input; `reason` tells which.
        IntegrationError
            If the integration failed; use `restart` to begin again.
        RuntimeError
            If the solver is running (a callback calls it, or another thread uses it).
        Exception
            Any exception raised by a callback, unchanged.
        KeyboardInterrupt
            After Ctrl+C, at the next callback.
        """
        return self._run("daskr_solve", tout, tstop)

    def step(self, tout: float, tstop: float | None = None) -> Output:
        """As `solve`, but return after every internal step (status `STEP_TAKEN`).

        Parameters
        ----------
        tout : float
            Point towards which the integration goes; as in `solve`.
        tstop : float, optional
            A point that the integration must not pass; as in `solve`.

        Returns
        -------
        Output
            As for `solve`, with status `STEP_TAKEN` if none of `tout`, `tstop` or a root
            was reached. The solution is at the end of the step.

        Raises
        ------
        IllegalInputError, IntegrationError, RuntimeError, Exception, KeyboardInterrupt
            As for `solve`.
        """
        return self._run("daskr_step", tout, tstop)

    # --- state ---

    @property
    def neq(self) -> int:
        """Number of equations."""
        return self._neq

    @property
    def nroots(self) -> int:
        """Number of root functions."""
        return self._nroots

    @property
    def t(self) -> float:
        """Point reached by the last call (initially, `t0`)."""
        return self._t

    @property
    def max_step(self) -> float | None:
        """Maximum absolute step size (None: no limit); settable between calls."""
        return self._max_step

    @max_step.setter
    def max_step(self, value: float | None) -> None:
        hmax = _check_real("max_step", value)
        with self._guard() as library:
            self._check(library.daskr_set_max_step(self._handle, hmax))
            self._max_step = value

    @property
    def max_order(self) -> int:
        """Maximum order of the method; it can be changed between calls.

        It cannot be lower than the order of the next step (`statistics.next_order`), nor
        higher than the value given to the constructor. Otherwise, the reason is
        `IllegalReason.ORDER_CHANGE`.
        """
        return self._max_order

    @max_order.setter
    def max_order(self, value: int) -> None:
        _check_int("max_order", value, 1)
        with self._guard() as library:
            self._check(library.daskr_set_max_order(self._handle, value))
            self._max_order = value

    @property
    def statistics(self) -> Statistics:
        """Counters, step sizes and orders since the last start."""
        c = _native.Statistics()
        with self._guard() as library:
            self._check(
                library.daskr_get_statistics(
                    self._handle, ctypes.byref(c), ctypes.sizeof(c)
                )
            )
        return Statistics(
            steps=c.nst,
            res_evals=c.nre,
            jac_evals=c.nje,
            error_test_failures=c.netf,
            nonlinear_convergence_failures=c.ncfn,
            linear_convergence_failures=c.ncfl,
            nonlinear_iterations=c.nni,
            linear_iterations=c.nli,
            precond_solves=c.nps,
            root_evals=c.nrte,
            precond_res_evals=c.nre_precond,
            last_step_size=c.h_last,
            next_step_size=c.h_next,
            t_internal=c.tn,
            last_order=c.order_last,
            next_order=c.order_next,
        )

    @property
    def tolerances(self) -> tuple[Any, Any]:
        """Current `(rtol, atol)`: those given, or increased by the solver.

        Floats if the given tolerances were scalars, otherwise arrays of shape `(neq,)`.
        """
        size = 1 if self._scalar_tol else self._neq
        rtol, atol = np.empty(size), np.empty(size)
        with self._guard() as library:
            self._check(
                library.daskr_get_tolerances(self._handle, _ptr(rtol), _ptr(atol))
            )
        if self._scalar_tol:
            return float(rtol[0]), float(atol[0])
        return rtol, atol
