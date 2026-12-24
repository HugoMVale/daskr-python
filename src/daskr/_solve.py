"""`solve_dae`: solve a DAE over an interval with one call."""

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from daskr._codes import Status
from daskr._errors import IntegrationError, ToleranceWarning
from daskr._options import Banded, Dense, InitialConditionOptions, Krylov
from daskr._solver import DAESolver, Statistics

# Consecutive returns of `TOO_MUCH_ACCURACY` allowed at the same `t` (each increases the
# tolerances)
_MAX_TOLERANCE_INCREASES = 50


@dataclass(frozen=True, eq=False)
class Result:
    """Result of `solve_dae`.

    Attributes
    ----------
    t : ndarray, shape (nt,)
        Points of the solution: the internal steps (with the initial point), or `t_eval`.
    y, ydot : ndarray, shape (neq, nt)
        Solution and derivative at `t` (the layout of `scipy.integrate.solve_ivp`).
    t_roots : ndarray, shape (nfound,)
        Points where a root was found.
    y_roots, ydot_roots : ndarray, shape (neq, nfound)
        Solution and derivative at the roots.
    root_directions : ndarray of int8, shape (nfound, nroots)
        At each root found: 1 for the root functions that have a zero and increase in the
        direction of integration, -1 for those that decrease, 0 for those without a zero.
    status : Status
        Last status of the solver: `TSTOP_REACHED` or `TOUT_REACHED` (the end was
        reached), `ROOT_FOUND` (with `stop_at_root`, or if a root is at the end),
        `TOO_MANY_STEPS`, or the negative code of an `IntegrationError`.
    message : str
        Description of the last status.
    success : bool
        True if the integration reached the end, which is the last point of `t_eval` if it
        is given (or a root with `stop_at_root`). If False, the solution up to the last
        point reached is kept.
    stats : Statistics
        Counters of the integration (without the calculation of the initial values).
    """

    t: NDArray[np.float64]
    y: NDArray[np.float64]
    ydot: NDArray[np.float64]
    t_roots: NDArray[np.float64]
    y_roots: NDArray[np.float64]
    ydot_roots: NDArray[np.float64]
    root_directions: NDArray[np.int8]
    status: Status
    message: str
    success: bool
    stats: Statistics


def _check_t_eval(t_eval: ArrayLike, t0: float, tf: float) -> NDArray[np.float64]:
    points = np.array(t_eval, dtype=np.float64, ndmin=1)
    if points.ndim != 1 or points.size == 0 or not np.all(np.isfinite(points)):
        raise ValueError("`t_eval` must be a non-empty 1-D array of finite numbers.")
    direction = 1.0 if tf > t0 else -1.0
    if np.any(np.diff(points) * direction <= 0):
        raise ValueError(
            "`t_eval` must be strictly monotonic, in the direction of `t_span`."
        )
    if np.any((points - t0) * direction < 0) or np.any((points - tf) * direction > 0):
        raise ValueError("`t_eval` must lie within `t_span`.")
    return points


def solve_dae(
    res: Callable,
    t_span: tuple[float, float],
    y0: ArrayLike,
    ydot0: ArrayLike,
    *,
    t_eval: ArrayLike | None = None,
    stop_at_root: bool = False,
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
) -> Result:
    """Solve the differential-algebraic system `G(t, y, y') = 0` over an interval.

    The integration never goes beyond the end of `t_span`. To control the integration
    step by step, use `DAESolver`.

    Parameters
    ----------
    res : callable
        `res(t, y, ydot) -> delta`, the residual `G(t, y, ydot)`, shape `(neq,)`.
    t_span : tuple of float
        `(t0, tf)`, the initial and final points; `tf < t0` integrates backwards.
    y0, ydot0 : array_like, shape (neq,)
        Initial values of the solution and its derivative; they must be consistent, or be
        made so with `initial_conditions`. The corrected values are the first point of the
        result, unless `t_eval` begins after `t0`. They are computed for an artificial
        step towards the first point of `t_eval`, or, by default, of size
        `min(|tf - t0|, 1)`; for a problem with another time scale, give `t_eval`, or
        correct them with `DAESolver.correct_initial`.
    t_eval : array_like, optional
        Points where the solution is wanted, strictly monotonic in the direction of
        `t_span` and inside it (interpolated). The integration ends at the last of them,
        and roots after it are not searched. By default, the solution is given at every
        internal step of the solver.
    stop_at_root : bool, default False
        Stop at the first root found (which is then the last point of the solution);
        otherwise, continue.
    rtol, atol, jac, linear_solver, roots, initial_conditions, algebraic,
    exclude_algebraic, constraints, nonnegative, max_step, max_order, max_steps,
    ic_options
        As in `DAESolver`; see there. The Jacobian `jac` and the preconditioner functions
        are called with copies of the arrays.
    first_step : float, optional
        Absolute value of the initial step size; its sign is that of the direction of
        integration. Default automatic.

    Returns
    -------
    Result
        The solution, the roots found, and the status. An `IntegrationError` or too many
        steps (more than `max_steps` between two points of `t_eval`) do not raise: they
        give `success=False` and keep the solution computed so far. If the solver had to
        increase the tolerances (`TOO_MUCH_ACCURACY`), the integration goes on and a
        `ToleranceWarning` is emitted once.

    Raises
    ------
    IllegalInputError
        For illegal input (`reason` tells which).
    ValueError
        For wrong `t_span` or `t_eval`.
    Exception
        Any exception raised by a callback, unchanged.

    See Also
    --------
    DAESolver : The solver as an object.

    Examples
    --------
    Exponential decay, `y' = -y`, written as `y' + y = 0`:

    >>> import numpy as np
    >>> import daskr
    >>> def res(t, y, ydot):
    ...     return ydot + y
    >>> result = daskr.solve_dae(
    ...     res, (0.0, 2.0), [1.0], [-1.0], t_eval=[0.5, 1.0, 2.0], rtol=1e-8, atol=1e-10
    ... )
    >>> result.success, result.y.shape
    (True, (1, 3))
    >>> bool(np.allclose(result.y[0], np.exp(-result.t), rtol=1e-6))
    True
    """
    try:
        t0, tf = (float(t) for t in t_span)
    except (TypeError, ValueError) as error:
        raise ValueError("`t_span` must be a pair of numbers `(t0, tf)`.") from error
    if not (np.isfinite(t0) and np.isfinite(tf)) or t0 == tf:
        raise ValueError("`t_span` must be two different finite numbers.")
    direction = 1.0 if tf > t0 else -1.0
    points = None if t_eval is None else _check_t_eval(t_eval, t0, tf)
    if first_step is not None:
        first_step = float(np.copysign(first_step, direction))

    t_list: list[float] = []
    y_list: list[NDArray[np.float64]] = []
    ydot_list: list[NDArray[np.float64]] = []
    t_roots: list[float] = []
    y_roots: list[NDArray[np.float64]] = []
    ydot_roots: list[NDArray[np.float64]] = []
    directions: list[NDArray[np.int8]] = []
    warned = False
    success = True

    with DAESolver(
        res, t0, y0, ydot0, rtol=rtol, atol=atol, jac=jac, linear_solver=linear_solver,
        roots=roots, initial_conditions=initial_conditions, algebraic=algebraic,
        exclude_algebraic=exclude_algebraic, constraints=constraints,
        nonnegative=nonnegative, max_step=max_step, first_step=first_step,
        max_order=max_order, max_steps=max_steps, ic_options=ic_options,
    ) as solver:  # fmt: skip
        y_start = np.array(y0, dtype=np.float64, ndmin=1)
        ydot_start = np.array(ydot0, dtype=np.float64, ndmin=1)
        targets = [tf] if points is None else [float(p) for p in points if p != t0]
        status = Status.TOUT_REACHED
        try:
            if initial_conditions is not None:
                # `tout` only gives the direction and the scale of the artificial step. It
                # must not pass `tf`, not even by a rounding error.
                if points is not None and targets:
                    tout_ic = targets[0]
                elif abs(tf - t0) <= 1.0:
                    tout_ic = tf
                else:
                    tout_ic = t0 + direction
                corrected = solver.correct_initial(tout_ic, tf)
                y_start, ydot_start = corrected.y, corrected.ydot
            if points is None or points[0] == t0:
                t_list.append(t0)
                y_list.append(y_start)
                ydot_list.append(ydot_start)

            advance = solver.step if points is None else solver.solve
            stop = False
            for tout in targets:
                increases = 0
                while not stop:
                    t_before = solver.t
                    out = advance(tout, tf)
                    status = out.status
                    if status == Status.TOO_MUCH_ACCURACY:
                        if not warned:
                            warned = True
                            rtol_now, atol_now = solver.tolerances
                            warnings.warn(
                                "The tolerances are too small for the machine precision; "
                                f"the solver increased them to rtol={rtol_now}, "
                                f"atol={atol_now}.",
                                ToleranceWarning,
                                stacklevel=2,
                            )
                        increases = 1 if out.t != t_before else increases + 1
                        if increases > _MAX_TOLERANCE_INCREASES:
                            success = False
                            stop = True
                            break
                        continue
                    increases = 0
                    if status == Status.TOO_MANY_STEPS:
                        success = False
                        stop = True
                        if not t_list or out.t != t_list[-1]:
                            t_list.append(out.t)
                            y_list.append(out.y)
                            ydot_list.append(out.ydot)
                        break
                    # A root can be exactly at `tout`: then `tout` is reached, too, and
                    # the library refuses another call with it (`tout = t`)
                    reached = status in (Status.TOUT_REACHED, Status.TSTOP_REACHED) or (
                        status == Status.ROOT_FOUND and out.t == tout
                    )
                    record = points is None or reached
                    if status == Status.ROOT_FOUND:
                        assert out.roots is not None
                        t_roots.append(out.t)
                        y_roots.append(out.y)
                        ydot_roots.append(out.ydot)
                        directions.append(out.roots)
                        stop = stop_at_root
                        record = record or stop_at_root
                    if record:
                        t_list.append(out.t)
                        y_list.append(out.y)
                        ydot_list.append(out.ydot)
                    if reached:
                        break
                if stop:
                    break
            message = solver.message
        except IntegrationError as error:
            success = False
            status = error.status
            message = error.message
        stats = solver.statistics
        neq = solver.neq
        nroots = solver.nroots

    if not t_list:  # a failure before the first point
        t_list, y_list, ydot_list = [t0], [y_start], [ydot_start]
    return Result(
        t=np.array(t_list),
        y=np.stack(y_list, axis=1),
        ydot=np.stack(ydot_list, axis=1),
        t_roots=np.array(t_roots, dtype=np.float64),
        y_roots=np.stack(y_roots, axis=1) if y_roots else np.empty((neq, 0)),
        ydot_roots=np.stack(ydot_roots, axis=1) if ydot_roots else np.empty((neq, 0)),
        root_directions=(
            np.stack(directions) if directions else np.empty((0, nroots), dtype=np.int8)
        ),
        status=status,
        message=message,
        success=success,
        stats=stats,
    )
