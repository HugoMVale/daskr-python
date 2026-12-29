"""Tests of `DAESolver`."""

import copy
import gc
import threading
from typing import Any

import numpy as np
import pytest
from problems import (
    HEAT_ATOL,
    HEAT_NEQ,
    ROBERTSON_ALGEBRAIC,
    ROBERTSON_ATOL,
    ROBERTSON_RTOL,
    banded_matrix,
    decay_res,
    heat_initial,
    heat_res,
    heat_roots,
    heat_user_preconditioner,
    robertson_jac,
    robertson_res,
    robertson_roots,
    to_ab,
)

import daskr
from daskr import _native


def decay_solver(**kwargs):
    """Return a solver of `y' = -y` from `t = 0`."""
    kwargs.setdefault("rtol", 1e-8)
    kwargs.setdefault("atol", 1e-10)
    return daskr.DAESolver(decay_res, 0.0, [1.0], [-1.0], **kwargs)


def robertson_solver(**kwargs):
    """Return a solver of Robertson's problem with a wrong `ydot0`."""
    kwargs.setdefault("rtol", ROBERTSON_RTOL)
    kwargs.setdefault("atol", ROBERTSON_ATOL)
    kwargs.setdefault("initial_conditions", "algebraic")
    kwargs.setdefault("algebraic", ROBERTSON_ALGEBRAIC)
    return daskr.DAESolver(robertson_res, 0.0, [1.0, 0.0, 0.0], [0.0] * 3, **kwargs)


# --- basic integration ---


def test_decay_matches_exponential():
    """Check `y' = -y` against `exp(-t)`."""
    with decay_solver() as solver:
        out = solver.solve(1.0)
        assert out.status == daskr.Status.TOUT_REACHED
        assert out.t == 1.0 == solver.t
        assert out.y[0] == pytest.approx(np.exp(-1.0), rel=1e-6)
        assert out.ydot[0] == pytest.approx(-np.exp(-1.0), rel=1e-6)
        assert out.roots is None
        assert (solver.neq, solver.nroots) == (1, 0)
        assert solver.statistics.steps > 0


def test_output_arrays_are_independent():
    """Check that each `Output` owns its arrays."""
    with decay_solver() as solver:
        first = solver.solve(0.5)
        saved = first.y.copy()
        second = solver.solve(1.0)
        assert first.y is not second.y
        np.testing.assert_array_equal(first.y, saved)
        assert first.y.flags.owndata and first.y.flags.writeable


def test_step_and_tstop():
    """Check `step` (one step at a time) and `tstop`."""
    with decay_solver() as solver:
        out = solver.step(0.3, tstop=0.3)
        assert out.status == daskr.Status.STEP_TAKEN
        assert 0 < out.t < 0.3
        while out.status == daskr.Status.STEP_TAKEN:
            out = solver.step(0.3, tstop=0.3)
        assert out.status == daskr.Status.TSTOP_REACHED
        assert out.t == 0.3


def test_tstop_equal_to_tout():
    """Check that the status is always `TSTOP_REACHED`, and how to go on."""
    with decay_solver() as solver:
        assert solver.solve(0.5, tstop=1.0).status == daskr.Status.TOUT_REACHED
        out = solver.solve(1.0, tstop=1.0)
        assert (out.status, out.t) == (daskr.Status.TSTOP_REACHED, 1.0)
        assert solver.solve(2.0, tstop=3.0).status == daskr.Status.TOUT_REACHED


def test_solve_never_passes_tout():
    """Check that `solve` stops at `tout`, also if the step ends at a near `tstop`."""
    with decay_solver(rtol=1e-3, atol=1e-3) as solver:
        for tout in np.linspace(0.1, 5.0, 50):
            out = solver.solve(tout, tstop=tout + 1e-3)
            assert (out.status, out.t) == (daskr.Status.TOUT_REACHED, tout)


def test_backward_integration():
    """Check the integration towards smaller `t`."""
    with daskr.DAESolver(decay_res, 1.0, [np.exp(-1.0)], [-np.exp(-1.0)], rtol=1e-8) as s:
        out = s.solve(0.0, tstop=0.0)
    assert out.y[0] == pytest.approx(1.0, rel=1e-5)


def test_scalar_and_vector_tolerances():
    """Check the format of `tolerances`."""
    with decay_solver() as solver:
        assert solver.tolerances == (1e-8, 1e-10)
    with daskr.DAESolver(
        decay_res, 0.0, [1.0, 1.0], [-1.0, -1.0], rtol=1e-6, atol=[1e-8, 1e-9]
    ) as solver:
        rtol, atol = solver.tolerances
        np.testing.assert_array_equal(rtol, [1e-6, 1e-6])
        np.testing.assert_array_equal(atol, [1e-8, 1e-9])


def test_first_step_and_max_step_and_max_order():
    """Check the step controls, and that the properties are settable."""
    with decay_solver(max_step=0.01, first_step=1e-4, max_order=2) as solver:
        assert (solver.max_step, solver.max_order) == (0.01, 2)
        solver.solve(0.5)
        assert solver.statistics.steps >= 50
        assert solver.statistics.last_order <= 2
        solver.max_step = None
        assert solver.max_step is None
        with pytest.raises(daskr.IllegalInputError, match="order") as refused:
            solver.max_order = 1  # below the order of the next step
        assert refused.value.reason == daskr.IllegalReason.ORDER_CHANGE
        solver.restart(0.0, [1.0], [-1.0])
        solver.max_order = 1
        assert solver.max_order == 1
        solver.restart(0.0, [1.0], [-1.0])
        assert (solver.max_step, solver.max_order) == (0.01, 2)
        with pytest.raises(daskr.IllegalInputError) as refused:
            solver.max_order = 3  # above the value given to the constructor
        assert refused.value.reason == daskr.IllegalReason.ORDER_CHANGE
        assert solver.max_order == 2
        solver.max_step = 0.5
        assert solver.max_step == 0.5
        with pytest.raises(ValueError, match="positive"):
            solver.max_step = -1.0
        with pytest.raises(daskr.IllegalInputError) as info:
            solver.max_order = 6
        assert info.value.status == daskr.Status.ILLEGAL_INPUT


def test_restart():
    """Check that `restart` begins a new integration with fresh counters."""
    with decay_solver() as solver:
        solver.solve(1.0)
        assert solver.statistics.steps > 0
        solver.restart(0.0, [2.0], [-2.0])
        assert solver.t == 0.0
        assert solver.statistics.steps == 0
        assert solver.solve(1.0).y[0] == pytest.approx(2 * np.exp(-1.0), rel=1e-6)
        with pytest.raises(ValueError, match="shape"):
            solver.restart(0.0, [1.0, 2.0], [0.0, 0.0])


# --- initial conditions, constraints ---


def test_correct_initial_algebraic():
    """Check the consistent initial values of Robertson's problem."""
    with robertson_solver() as solver:
        out = solver.correct_initial(0.4)
        assert out.status == daskr.Status.INITIAL_CONDITIONS
        assert out.t == 0.0
        np.testing.assert_allclose(out.y, [1.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(out.ydot, [-0.04, 0.04, 0.0], atol=1e-10)


def test_correct_initial_y():
    """Check `initial_conditions="y"`: `y` from `ydot`."""
    with daskr.DAESolver(
        decay_res, 0.0, [5.0], [-1.0], initial_conditions="y", ic_options=None
    ) as solver:
        out = solver.correct_initial(1.0)
        assert out.y[0] == pytest.approx(1.0)


def test_ic_options_and_constraints():
    """Check that the options of the initial conditions reach the solver."""
    options = daskr.InitialConditionOptions(
        max_iterations=10,
        max_jacobians=4,
        max_h=3,
        line_search=False,
        newton_factor=0.02,
        step_tolerance=1e-8,
    )
    with robertson_solver(ic_options=options, constraints=[1, 1, 0]) as solver:
        assert solver.solve(0.4).status == daskr.Status.TOUT_REACHED


def test_exclude_algebraic_and_nonnegative():
    """Check `exclude_algebraic` and `nonnegative`."""
    with robertson_solver(exclude_algebraic=True, nonnegative=True) as solver:
        assert solver.solve(0.4).status == daskr.Status.TOUT_REACHED


@pytest.mark.parametrize("linear_solver", [daskr.Dense(), daskr.Krylov()])
@pytest.mark.parametrize("t_eval", [None, np.linspace(0.05, 10.0, 200)])
def test_nonnegative_output(linear_solver, t_eval):
    """Check that `nonnegative` holds in the output and in `roots`, also between steps."""
    rates = np.array([1.0, 100.0, 10.0])
    lowest = {}
    for nonnegative in (False, True):
        in_roots = []

        def roots(t, y, ydot, seen=in_roots):
            seen.append(y.min())
            return [y[0] - 0.5]

        result = daskr.solve_dae(
            lambda t, y, ydot: ydot + rates * y,
            (0.0, 10.0), np.ones(3), -rates, t_eval=t_eval, roots=roots,
            rtol=1e-4, atol=1e-4, linear_solver=linear_solver, nonnegative=nonnegative,
        )  # fmt: skip
        assert result.success
        lowest[nonnegative] = (result.y.min(), min(in_roots))
    assert max(lowest[False]) < 0  # otherwise, the test proves nothing
    assert min(lowest[True]) >= 0


def test_missing_algebraic():
    """Check that `algebraic` is required where the library needs it."""
    args = (decay_res, 0.0, [1.0], [-1.0])
    with pytest.raises(ValueError, match="algebraic"):
        daskr.DAESolver(*args, initial_conditions="algebraic")
    with pytest.raises(ValueError, match="algebraic"):
        daskr.DAESolver(*args, exclude_algebraic=True)


# --- roots ---


def test_roots_of_robertson():
    """Check the three roots found by `c/example/robertson.c`."""
    found = []
    with robertson_solver(roots=robertson_roots) as solver:
        assert solver.nroots == 2
        solver.correct_initial(0.4)
        tout = 0.4
        for k in range(11):
            while True:
                out = solver.solve(tout)
                if out.status != daskr.Status.ROOT_FOUND:
                    break
                assert out.roots is not None and out.roots.dtype == np.int8
                found.append(tuple(out.roots))
            if k == 0:
                assert out.y[0] == pytest.approx(0.98517, abs=1e-4)
            tout *= 10
        assert out.y.sum() == pytest.approx(1.0, abs=1e-6)
    assert found == [(0, 1), (0, -1), (-1, 0)]  # y2 up, y2 down, y1 down


def test_root_exactly_at_tout():
    """Check that the same call again returns that `tout`, or `tstop`, is reached."""
    for tstop, status in (
        (None, daskr.Status.TOUT_REACHED),
        (1.0, daskr.Status.TSTOP_REACHED),
    ):
        with decay_solver(roots=lambda t, y, ydot: [t - 1.0]) as solver:
            out = solver.solve(1.0, tstop)
            assert (out.status, out.t) == (daskr.Status.ROOT_FOUND, 1.0)
            out = solver.solve(1.0, tstop)
            assert (out.status, out.t) == (status, 1.0)
            assert solver.solve(2.0).status == daskr.Status.TOUT_REACHED


def test_roots_must_return_an_array():
    """Check the inference of `nroots`."""
    with pytest.raises(ValueError, match="non-empty 1-D"):
        daskr.DAESolver(decay_res, 0.0, [1.0], [-1.0], roots=lambda t, y, yd: 1.0)
    with pytest.raises(ValueError, match="non-empty 1-D"):
        daskr.DAESolver(decay_res, 0.0, [1.0], [-1.0], roots=lambda t, y, yd: [])


# --- continuable statuses and failures ---


def test_too_many_steps_is_returned_and_continuable():
    """Check that `TOO_MANY_STEPS` is returned and the integration can go on."""
    with decay_solver(max_steps=5) as solver:
        out = solver.solve(1.0)
        assert out.status == daskr.Status.TOO_MANY_STEPS
        assert 0 < out.t < 1.0 == 1.0
        assert solver.t == out.t
        while out.status == daskr.Status.TOO_MANY_STEPS:
            out = solver.solve(1.0)
        assert out.status == daskr.Status.TOUT_REACHED


def test_too_much_accuracy_is_returned_and_raises_tolerances():
    """Check that `TOO_MUCH_ACCURACY` is returned and the tolerances increased."""
    with decay_solver(rtol=1e-15, atol=1e-18) as solver:
        out = solver.solve(1.0)
        while out.status == daskr.Status.TOO_MANY_STEPS:
            out = solver.solve(1.0)
        assert out.status == daskr.Status.TOO_MUCH_ACCURACY
        rtol, atol = solver.tolerances
        assert rtol > 1e-15 or atol > 1e-18


def test_integration_error():
    """Check that a failed integration raises `IntegrationError` with `t`."""

    def res(t, y, ydot):
        if t > 0.2:
            raise daskr.RecoverableError("outside the domain")
        return ydot + y

    with daskr.DAESolver(res, 0.0, [1.0], [-1.0]) as solver:
        with pytest.raises(daskr.IntegrationError) as info:
            solver.solve(1.0)
        error = info.value
        assert (
            isinstance(error, daskr.DaskrError)
            and isinstance(error, RuntimeError)
            and not isinstance(error, ValueError)
        )
        assert error.status < 0 and error.status != daskr.Status.ILLEGAL_INPUT
        assert 0 < error.t < 1.0
        assert error.message and str(error) == error.message
        assert error.status == daskr.Status.CALLBACK_RECOVERABLE
        assert isinstance(error.__cause__, daskr.RecoverableError)
        assert solver.message == error.message
        solver.restart(0.0, [1.0], [-1.0])
        assert solver.solve(0.1).status == daskr.Status.TOUT_REACHED


def test_calls_after_a_failure_are_refused():
    """Check that only `restart` and the getters are possible after a failure."""

    def res(t, y, ydot):
        if t > 0.2:
            raise daskr.RecoverableError("outside the domain")
        return ydot + y

    with daskr.DAESolver(res, 0.0, [1.0], [-1.0]) as solver:
        with pytest.raises(daskr.IntegrationError) as info:
            solver.solve(1.0)
        assert solver.t == info.value.t
        for call in (
            lambda: solver.solve(1.0),
            lambda: solver.step(1.0),
            lambda: solver.correct_initial(1.0),
            lambda: setattr(solver, "max_step", 0.1),
            lambda: setattr(solver, "max_order", 5),
        ):
            with pytest.raises(
                daskr.IllegalInputError, match="call `restart`"
            ) as refused:
                call()
            assert refused.value.reason == daskr.IllegalReason.AFTER_FAILURE
        assert solver.statistics.steps > 0
        assert solver.tolerances == (1e-6, 1e-6)
        solver.restart(0.0, [1.0], [-1.0])
        solver.max_step = 0.1
        assert solver.solve(0.1).status == daskr.Status.TOUT_REACHED


def test_illegal_input_is_not_a_failure():
    """Check that the integration goes on after an illegal argument."""
    with decay_solver() as solver:
        t = solver.solve(0.5).t
        with pytest.raises(daskr.IllegalInputError):
            solver.solve(np.nan)
        with pytest.raises(daskr.IllegalInputError):
            solver.restart(0.0, [np.nan], [-1.0])
        assert solver.t == t
        assert solver.solve(1.0).y[0] == pytest.approx(np.exp(-1.0), rel=1e-6)


# --- illegal input ---


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"rtol": -1.0}, daskr.IllegalReason.RTOL),
        ({"atol": -1.0}, daskr.IllegalReason.ATOL),
        ({"max_order": 6}, daskr.IllegalReason.MAX_ORDER),
        ({"linear_solver": daskr.Banded(ml=1, mu=0)}, daskr.IllegalReason.ML),
        ({"rtol": np.nan}, daskr.IllegalReason.RTOL),
        ({"atol": np.inf}, daskr.IllegalReason.ATOL),
        ({"constraints": [3]}, daskr.IllegalReason.CONSTRAINTS),
        ({"linear_solver": daskr.Krylov(tolerance=0.5, max_restarts=0)}, None),
    ],
)
def test_illegal_input_at_construction(kwargs, reason):
    """Check `DaskrError` with its `reason`, and the valid cases."""
    if reason is None:
        decay_solver(**kwargs).close()
        return
    with pytest.raises(daskr.IllegalInputError) as info:
        decay_solver(**kwargs)
    assert isinstance(info.value, ValueError)
    assert info.value.status == daskr.Status.ILLEGAL_INPUT
    assert info.value.reason == reason
    assert info.value.message


def test_illegal_input_at_solve():
    """Check illegal `tout`, and that the exception carries the library message."""
    with decay_solver() as solver:
        with pytest.raises(daskr.IllegalInputError) as info:
            solver.solve(0.0)
        assert info.value.reason == daskr.IllegalReason.TOUT_EQUAL_T
        with pytest.raises(daskr.IllegalInputError) as info:
            solver.solve(1.0, tstop=-1.0)
        assert info.value.reason == daskr.IllegalReason.TSTOP_BEHIND_T
        with pytest.raises(daskr.IllegalInputError) as info:
            solver.solve(1.0, tstop=0.5)
        assert info.value.reason == daskr.IllegalReason.TSTOP_BEHIND_TOUT


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_not_finite_arguments(value):
    """Check NaN and infinite values of the arguments."""
    for args in (
        (value, [1.0], [-1.0]),
        (0.0, [value], [-1.0]),
        (0.0, [1.0], [value]),
    ):
        with pytest.raises(daskr.IllegalInputError) as info:
            daskr.DAESolver(decay_res, *args)
        assert info.value.reason == daskr.IllegalReason.NOT_FINITE
    with decay_solver() as solver:
        with pytest.raises(daskr.IllegalInputError) as info:
            solver.solve(value)
        assert info.value.reason == daskr.IllegalReason.NOT_FINITE
        if np.isnan(value):
            with pytest.raises(daskr.IllegalInputError) as info:
                solver.solve(1.0, tstop=value)
            assert info.value.reason == daskr.IllegalReason.NOT_FINITE
    if value > 0:  # an infinite `tstop` is no limit
        with decay_solver() as solver:
            assert solver.solve(1.0, tstop=value).status == daskr.Status.TOUT_REACHED


def test_correct_initial_without_option():
    """Check that `correct_initial` needs `initial_conditions`."""
    with decay_solver() as solver, pytest.raises(daskr.IllegalInputError) as info:
        solver.correct_initial(1.0)
    assert info.value.reason == daskr.IllegalReason.OPTION


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"rtol": [1.0, 2.0]}, ValueError),
        ({"rtol": np.ones((1, 1))}, ValueError),
        ({"linear_solver": "dense"}, TypeError),
        ({"jac": 3}, TypeError),
        ({"roots": 3}, TypeError),
        ({"initial_conditions": "other"}, ValueError),
        ({"algebraic": [0, 1]}, ValueError),
        ({"algebraic": [0.5]}, TypeError),
        ({"constraints": [[0]]}, ValueError),
        ({"ic_options": {}}, TypeError),
        ({"max_step": -1.0}, ValueError),
        ({"max_step": True}, TypeError),
        ({"max_order": 2.5}, TypeError),
        ({"max_steps": 0}, ValueError),
        ({"max_steps": 2**32 + 1}, ValueError),
        ({"constraints": [2**32 + 1]}, ValueError),
        (
            {"jac": lambda t, y, yd, cj: [[1.0]], "linear_solver": daskr.Krylov()},
            ValueError,
        ),
    ],
)
def test_wrong_arguments(kwargs, error):
    """Check the arguments validated by Python."""
    with pytest.raises(error):
        decay_solver(**kwargs)


def test_wrong_initial_values():
    """Check the validation of `res`, `y0` and `ydot0`."""
    with pytest.raises(TypeError, match="callable"):
        daskr.DAESolver("res", 0.0, [1.0], [0.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ydot0"):
        daskr.DAESolver(decay_res, 0.0, [1.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="y0"):
        daskr.DAESolver(decay_res, 0.0, [], [])
    with pytest.raises(TypeError, match="y0"):
        daskr.DAESolver(decay_res, 0.0, ["a"], [0.0])


# --- life cycle ---


def test_close_and_context_manager():
    """Check `close`, its idempotence, and the use of a closed solver."""
    with decay_solver() as solver:
        assert solver.solve(0.5).status == daskr.Status.TOUT_REACHED
    solver.close()
    for call in (
        lambda: solver.solve(1.0),
        lambda: solver.step(1.0),
        lambda: solver.correct_initial(1.0),
        lambda: solver.restart(0.0, [1.0], [-1.0]),
        lambda: solver.statistics,
        lambda: solver.tolerances,
        lambda: solver.message,
        lambda: setattr(solver, "max_step", 1.0),
        lambda: setattr(solver, "max_order", 2),
    ):
        with pytest.raises(ValueError, match="closed"):
            call()
    assert solver.neq == 1 and solver.t == 0.5


def test_failed_construction_releases_the_handle():
    """Check that nothing is left after a failure in the constructor."""
    with pytest.raises(daskr.IllegalInputError):
        decay_solver(rtol=-1.0)


@pytest.fixture
def native_objects(monkeypatch):
    """Count the native objects that are created and released."""
    library = _native.load_library()
    alive: dict[str, set[int]] = {"solver": set(), "linear": set(), "precond": set()}
    created = dict.fromkeys(alive, 0)

    def constructor(name, kind):
        function = getattr(library, name)

        def wrapper(*args):
            result = function(*args)
            alive[kind].add(result)
            created[kind] += 1
            return result

        monkeypatch.setattr(library, name, wrapper)

    def destructor(name, kind):
        function = getattr(library, name)

        def wrapper(pointer):
            if pointer is not None:
                alive[kind].remove(pointer)  # fails if it is released twice
            function(pointer)

        monkeypatch.setattr(library, name, wrapper)

    constructor("daskr_create", "solver")
    destructor("daskr_destroy", "solver")
    for name in ("dense", "banded", "krylov"):
        constructor(f"daskr_{name}_solver", "linear")
    destructor("daskr_linear_solver_destroy", "linear")
    for name in ("user", "banded", "ilu"):
        constructor(f"daskr_{name}_preconditioner", "precond")
    destructor("daskr_preconditioner_destroy", "precond")
    return alive, created


LINEAR_SOLVERS = {
    "dense": daskr.Dense(),
    "banded": daskr.Banded(0, 0),
    "krylov": daskr.Krylov(),
    "krylov-banded": daskr.Krylov(preconditioner=daskr.BandedPreconditioner(0, 0)),
    "krylov-ilu": daskr.Krylov(preconditioner=daskr.ILUPreconditioner(1, 1)),
    "krylov-user": daskr.Krylov(
        preconditioner=daskr.UserPreconditioner(None, lambda *args: args[-1])
    ),
}


@pytest.mark.parametrize("name", LINEAR_SOLVERS)
def test_native_objects_are_released(native_objects, name):
    """Check that nothing leaks, also if the options are illegal."""
    alive, created = native_objects
    solver = decay_solver(linear_solver=LINEAR_SOLVERS[name])
    # the linear solver and the preconditioner are copied by `daskr_initialize`
    assert {k: len(v) for k, v in alive.items()} == {
        "solver": 1,
        "linear": 0,
        "precond": 0,
    }
    solver.close()
    with pytest.raises(daskr.IllegalInputError):
        decay_solver(linear_solver=LINEAR_SOLVERS[name], rtol=-1.0)
    assert not any(alive.values())
    assert created["solver"] == created["linear"] == 2
    assert created["precond"] == (2 if "-" in name else 0)


@pytest.mark.parametrize(
    "name", ["daskr_create", "daskr_krylov_solver", "daskr_ilu_preconditioner"]
)
def test_null_from_a_constructor_is_a_memory_error(native_objects, monkeypatch, name):
    """Check that NULL is not taken for the default, and that the rest is released."""
    alive, _ = native_objects
    monkeypatch.setattr(_native.load_library(), name, lambda *args: None)
    with pytest.raises(MemoryError):
        decay_solver(linear_solver=LINEAR_SOLVERS["krylov-ilu"])
    assert not any(alive.values())


@pytest.mark.parametrize("cycle", [False, True])
def test_callbacks_outlive_the_handle(monkeypatch, cycle):
    """Check that the handle is released before the functions that it can call."""
    events = []
    library = _native.load_library()
    destroy = library.daskr_destroy

    def recording_destroy(pointer):
        events.append("handle")
        destroy(pointer)

    monkeypatch.setattr(library, "daskr_destroy", recording_destroy)

    class Residual:
        solver = None

        def __call__(self, t, y, ydot):
            return ydot + y

        def __del__(self):
            events.append("function")

    res = Residual()
    solver = daskr.DAESolver(res, 0.0, [1.0], [-1.0])
    if cycle:  # a function that refers to its own solver must not keep it alive
        res.solver = solver
    solver.solve(1.0)
    del res, solver
    gc.collect()
    assert events == ["handle", "function"]


def test_callbacks_are_kept_by_the_solver():
    """Check that the user need not keep the functions (they would be collected)."""
    u0, udot0 = heat_initial()
    solver = daskr.DAESolver(
        lambda t, u, udot: heat_res(t, u, udot), 0.0, u0, udot0, rtol=0.0, atol=HEAT_ATOL,
        roots=lambda t, u, udot: heat_roots(t, u, udot),
        linear_solver=daskr.Krylov(
            preconditioner=daskr.UserPreconditioner(*heat_user_preconditioner())
        ),
    )  # fmt: skip
    gc.collect()
    with solver:
        assert solver.solve(1e-3).status == daskr.Status.TOUT_REACHED
        solver.restart(0.0, u0, udot0)  # makes a new copy of the preconditioner
        gc.collect()
        assert solver.solve(1e-3).status == daskr.Status.TOUT_REACHED


@pytest.mark.parametrize("how", ["copy", "del"])
def test_no_use_after_the_finalizer(how):
    """Check that a solver whose handle was released refuses all calls."""
    results = []

    def try_all(solver):
        for call in (
            lambda: solver.solve(2.0),
            lambda: solver.statistics,
            lambda: solver.message,
        ):
            with pytest.raises(ValueError, match="closed"):
                call()
            results.append(True)

    if how == "copy":
        solver = decay_solver()
        other = copy.copy(solver)
        del solver
        gc.collect()
        try_all(other)
    else:

        class Owner:
            def __init__(self):
                self.solver = daskr.DAESolver(self.res, 0.0, [1.0], [-1.0])

            def res(self, t, y, ydot):
                return ydot + y

            def __del__(self):
                try_all(self.solver)

        owner = Owner()
        del owner
        gc.collect()
    assert results == [True] * 3


def test_garbage_collection():
    """Check that a solver that goes out of scope does not crash."""
    solver = decay_solver()
    solver.solve(1.0)
    del solver
    gc.collect()


def test_solvers_in_threads():
    """Check that different solvers can run at the same time in different threads."""
    results = {}

    def work(k):
        with daskr.DAESolver(decay_res, 0.0, [1.0], [-1.0], rtol=1e-8, atol=1e-10) as s:
            results[k] = s.solve(1.0 + k).y[0]

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for k in range(4):
        assert results[k] == pytest.approx(np.exp(-1.0 - k), rel=1e-6, abs=1e-9)


def test_preconditioners_in_threads():
    """Check that concurrent solvers do not mix their preconditioners and exceptions."""
    u0, udot0 = heat_initial()
    results: dict[int, Any] = {}
    barrier = threading.Barrier(4)

    def work(k):
        setup, solve = heat_user_preconditioner()

        def failing_solve(*args):
            if k % 2 and args[0] > 0.01:
                raise KeyError(k)
            return solve(*args)

        with daskr.DAESolver(
            heat_res, 0.0, u0, udot0, rtol=0.0, atol=HEAT_ATOL,
            linear_solver=daskr.Krylov(
                preconditioner=daskr.UserPreconditioner(setup, failing_solve)
            ),
        ) as solver:  # fmt: skip
            barrier.wait(10)
            try:
                results[k] = solver.solve(0.1).y
            except KeyError as error:
                results[k] = error.args[0]

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert (results[1], results[3]) == (1, 3)
    np.testing.assert_array_equal(results[0], results[2])


# --- linear solvers ---


def banded_problem(ml, mu, n=12):
    """Return a linear problem `y' = M y` and its Jacobians, for the banded solver."""
    matrix = banded_matrix(n, ml, mu)
    y0 = np.linspace(1.0, 2.0, n)

    def res(t, y, ydot):
        return ydot - matrix @ y

    def dense_jac(t, y, ydot, cj):
        return cj * np.eye(n) - matrix

    def banded_jac(t, y, ydot, cj):
        return to_ab(cj * np.eye(n) - matrix, ml, mu)

    return res, y0, matrix @ y0, dense_jac, banded_jac


@pytest.mark.parametrize(("ml", "mu"), [(1, 1), (2, 1), (1, 3), (0, 2), (3, 0)])
def test_banded_analytic_jac_matches_dense(ml, mu):
    """Check that the banded Jacobian gives the result of the dense one."""
    res, y0, ydot0, dense_jac, banded_jac = banded_problem(ml, mu)
    outputs = {}
    cases: dict[str, dict[str, Any]] = {
        "dense": {"jac": dense_jac},
        "banded": {"jac": banded_jac, "linear_solver": daskr.Banded(ml, mu)},
        "banded_fd": {"linear_solver": daskr.Banded(ml, mu)},
    }
    for name, solver_args in cases.items():
        with daskr.DAESolver(
            res, 0.0, y0, ydot0, rtol=1e-8, atol=1e-10, **solver_args
        ) as s:
            outputs[name] = (s.solve(1.0), s.statistics)
    np.testing.assert_allclose(outputs["banded"][0].y, outputs["dense"][0].y, atol=1e-10)
    assert outputs["banded"][1].steps == outputs["dense"][1].steps
    assert outputs["banded"][1].jac_evals == outputs["dense"][1].jac_evals
    np.testing.assert_allclose(
        outputs["banded_fd"][0].y, outputs["dense"][0].y, atol=1e-6
    )


def test_banded_jac_wrong_shape():
    """Check that a dense matrix returned for a banded problem is refused."""
    res, y0, ydot0, dense_jac, _ = banded_problem(1, 1)
    with (
        daskr.DAESolver(
            res, 0.0, y0, ydot0, jac=dense_jac, linear_solver=daskr.Banded(1, 1)
        ) as solver,
        pytest.raises(ValueError, match=r"shape \(3, 12\)"),
    ):
        solver.solve(1.0)


def test_robertson_dense_analytic_and_finite_difference_jac():
    """Check Robertson with an analytic and a finite-difference Jacobian."""
    stats = {}
    for name, jac in (("analytic", robertson_jac), ("fd", None)):
        with robertson_solver(jac=jac) as solver:
            solver.correct_initial(0.4)
            out = solver.solve(0.4)
            assert out.y[0] == pytest.approx(0.98517, abs=1e-4)
            stats[name] = solver.statistics
    assert stats["analytic"].res_evals < stats["fd"].res_evals


def heat_integrate(linear_solver):
    """Integrate the heat problem to `t = 10.24`; return statistics, `umax`, roots."""
    u0, udot0 = heat_initial()
    with daskr.DAESolver(
        heat_res, 0.0, u0, udot0, rtol=0.0, atol=HEAT_ATOL, roots=heat_roots,
        linear_solver=linear_solver,
    ) as solver:  # fmt: skip
        tout, roots_found, out = 0.01, 0, None
        for _ in range(11):
            while True:
                out = solver.solve(tout)
                if out.status != daskr.Status.ROOT_FOUND:
                    break
                roots_found += 1
            tout *= 2
        assert out is not None
        return solver.statistics, np.abs(out.y).max(), roots_found


@pytest.mark.parametrize(
    "preconditioner",
    [
        daskr.BandedPreconditioner(1, 1),
        daskr.ILUPreconditioner(1, 1),
        daskr.ILUPreconditioner(
            1,
            1,
            method="ilutp",
            reorder=False,
            row_norm=False,
            norm_type=1,
            scale_columns=False,
            lfil=3,
            tolilut=0.01,
            permtol=0.05,
        ),  # fmt: skip
        daskr.UserPreconditioner(*heat_user_preconditioner()),
        daskr.UserPreconditioner(None, heat_user_preconditioner()[1]),
        None,
    ],
    ids=["banded", "ilu", "ilutp", "user", "user-without-setup", "none"],
)
def test_heat_krylov_preconditioners(preconditioner):
    """Check the heat problem (`heat.c`, `heat_ilu.c`) with each preconditioner."""
    stats, umax, roots_found = heat_integrate(daskr.Krylov(preconditioner=preconditioner))
    assert umax < 0.01  # decays below the lowest root level
    assert roots_found == 2  # max(u) crosses 0.1 and 0.01
    assert stats.linear_iterations > 0
    if isinstance(preconditioner, daskr.BandedPreconditioner | daskr.ILUPreconditioner):
        assert stats.precond_res_evals > 0
    else:
        assert stats.precond_res_evals == 0
    if preconditioner is not None:
        assert stats.precond_solves > 0
    assert HEAT_NEQ == 144


def laplacian_problem(dim, n):
    """Return the heat equation on `n**dim` interior points, with a smooth start."""
    shape = (n,) * dim

    def res(t, u, udot):
        grid = np.pad(u.reshape(shape), 1)
        inner = (slice(1, -1),) * dim
        lap = -2.0 * dim * grid[inner]
        for axis in range(dim):
            for shift in (1, -1):
                lap = lap + np.roll(grid, shift, axis)[inner]
        return udot - (n + 1) ** 2 * lap.ravel()

    x = np.arange(1, n + 1) / (n + 1)
    u0 = np.sin(np.pi * x)
    for _ in range(dim - 1):
        u0 = np.multiply.outer(u0, np.sin(np.pi * x))
    u0 = u0.ravel()
    return res, u0, -res(0.0, u0, np.zeros_like(u0))


def assert_same_ilu(dim, n, *options):
    """Check that the options of `ILUPreconditioner` all give identical results."""
    res, u0, udot0 = laplacian_problem(dim, n)
    band = n ** (dim - 1)
    results = []
    for kwargs in options:
        ilu = daskr.ILUPreconditioner(band, band, **kwargs)
        with daskr.DAESolver(
            res, 0.0, u0, udot0, linear_solver=daskr.Krylov(preconditioner=ilu)
        ) as solver:
            results.append((solver.solve(0.05).y, solver.statistics))
    for y, statistics in results[1:]:
        np.testing.assert_array_equal(y, results[0][0])
        assert statistics == results[0][1]


@pytest.mark.parametrize(("dim", "n"), [(2, 12), (3, 6)])
def test_ilu_default_lfil(dim, n):
    """Check the default `lfil`, `(lenpfac + lenplufac)/2`, in 2D and 3D."""
    assert_same_ilu(dim, n, {}, {"lfil": 0}, {"lfil": 10})


@pytest.mark.parametrize(("dim", "n"), [(2, 12), (3, 6)])
def test_ilu_space_with_lfil(dim, n):
    """Check that, for a given `lfil`, more space than needed changes no result."""
    assert_same_ilu(dim, n, {"lfil": 5}, {"lfil": 5, "lenpfac": 20, "lenplufac": 30})


def test_ilu_without_enough_space():
    """Check the status `PRECONDITIONER_SPACE`."""
    res, u0, udot0 = laplacian_problem(3, 6)
    ilu = daskr.ILUPreconditioner(36, 36, lenpfac=2, lenplufac=2)
    with (
        daskr.DAESolver(
            res, 0.0, u0, udot0, linear_solver=daskr.Krylov(preconditioner=ilu)
        ) as solver,
        pytest.raises(daskr.IntegrationError, match="lenpfac or lenplufac") as info,
    ):
        solver.solve(0.05)
    assert info.value.status == daskr.Status.PRECONDITIONER_SPACE


def test_heat_krylov_options():
    """Check the Krylov options."""
    krylov = daskr.Krylov(
        max_dimension=8, orthogonalization=8, max_restarts=3, tolerance=0.02,
        preconditioner=daskr.BandedPreconditioner(1, 1),
    )  # fmt: skip
    _, umax, _ = heat_integrate(krylov)
    assert umax < 0.01


def test_heat_dense_matches_krylov():
    """Check that the direct and the iterative method agree on the heat problem."""
    _, umax_dense, _ = heat_integrate(daskr.Dense())
    _, umax_krylov, _ = heat_integrate(
        daskr.Krylov(preconditioner=daskr.BandedPreconditioner(1, 1))
    )
    assert umax_dense == pytest.approx(umax_krylov, abs=1e-4)


def test_illegal_preconditioner_option_is_reported_by_the_library():
    """Check that an option that Python does not check (`ml < neq`) is reported."""
    u0, udot0 = heat_initial()
    with pytest.raises(daskr.IllegalInputError) as info:
        daskr.DAESolver(
            heat_res, 0.0, u0, udot0, atol=1e-5,
            linear_solver=daskr.Krylov(preconditioner=daskr.BandedPreconditioner(500, 1)),
        )  # fmt: skip
    assert info.value.reason == daskr.IllegalReason.PRECONDITIONER
    assert "ml" in info.value.message


def test_reentrant_solve_from_callback():
    """Check that a callback cannot use its own solver."""
    holder: list[daskr.DAESolver] = []

    def res(t, y, ydot):
        holder[0].solve(1.0)
        return ydot + y

    with daskr.DAESolver(res, 0.0, [1.0], [-1.0]) as solver:
        holder.append(solver)
        with pytest.raises(RuntimeError, match="solver is running"):
            solver.solve(1.0)


def test_getters_in_callback():
    """Check that a callback cannot read its own solver (as in the C library)."""
    holder: list[daskr.DAESolver] = []

    def res(t, y, ydot):
        if holder:
            holder[0].statistics  # noqa: B018
        return ydot + y

    with daskr.DAESolver(res, 0.0, [1.0], [-1.0]) as solver:
        holder.append(solver)
        with pytest.raises(RuntimeError, match="solver is running"):
            solver.solve(1.0)


def test_close_from_callback():
    """Check that `close` in a callback fails and leaves the solver usable."""
    holder: list[daskr.DAESolver] = []
    calls = []

    def res(t, y, ydot):
        if not calls:
            calls.append(1)
            holder[0].close()
        return ydot + y

    with daskr.DAESolver(res, 0.0, [1.0], [-1.0]) as solver:
        holder.append(solver)
        with pytest.raises(RuntimeError, match="solver is running"):
            solver.solve(1.0)
        solver.restart(0.0, [1.0], [-1.0])
        assert solver.solve(1.0).status == daskr.Status.TOUT_REACHED


def test_two_threads_one_solver():
    """Check that a second thread cannot use a running solver."""
    inside, release = threading.Event(), threading.Event()

    def res(t, y, ydot):
        inside.set()
        assert release.wait(10)
        return ydot + y

    with daskr.DAESolver(res, 0.0, [1.0], [-1.0]) as solver:
        outcome: list[Any] = []
        thread = threading.Thread(target=lambda: outcome.append(solver.solve(1.0)))
        thread.start()
        try:
            assert inside.wait(10)
            with pytest.raises(RuntimeError, match="solver is running"):
                solver.solve(1.0)
            with pytest.raises(RuntimeError, match="solver is running"):
                solver.close()
            with pytest.raises(RuntimeError, match="solver is running"):
                solver.statistics  # noqa: B018
        finally:
            release.set()
            thread.join()
        assert outcome[0].status == daskr.Status.TOUT_REACHED
