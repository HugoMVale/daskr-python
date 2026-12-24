"""Tests of the callbacks: values, exceptions, interrupts."""

import signal
import threading
from typing import Any

import numpy as np
import pytest
from problems import (
    HEAT_ATOL,
    decay_res,
    heat_initial,
    heat_res,
    heat_user_preconditioner,
)

import daskr
from daskr._callbacks import _check
from daskr._codes import IllegalReason, Status


def decay_solver(res=decay_res, **kwargs):
    """Return a solver of `y' = -y` with the residual `res`."""
    return daskr.DAESolver(res, 0.0, [1.0], [-1.0], **kwargs)


def heat_solver(setup, solve, **kwargs):
    """Return the solver of the heat problem with a user preconditioner."""
    u0, udot0 = heat_initial()
    return daskr.DAESolver(
        heat_res, 0.0, u0, udot0, rtol=0.0, atol=HEAT_ATOL,
        linear_solver=daskr.Krylov(preconditioner=daskr.UserPreconditioner(setup, solve)),
        **kwargs,
    )  # fmt: skip


# --- arguments handed to the user ---


def test_arguments_are_writable_copies():
    """Check that the arrays given to the callbacks are copies that can be kept."""
    seen = []

    def res(t, y, ydot):
        seen.append((y, ydot))
        assert y.flags.owndata and y.flags.writeable and y.dtype == np.float64
        y_before = y.copy()
        y[:] = 1e9  # must not disturb the solver
        np.testing.assert_array_equal(y_before.shape, (1,))
        return ydot + y_before

    with decay_solver(res, rtol=1e-8, atol=1e-10) as solver:
        out = solver.solve(1.0)
    assert out.y[0] == pytest.approx(np.exp(-1.0), rel=1e-6)
    assert len(seen) > 10
    assert len({id(y) for y, _ in seen}) == len(seen)  # a new array at each call


def test_callback_receives_python_floats():
    """Check the scalar arguments of every callback."""
    seen: dict[str, Any] = {}

    def jac(t, y, ydot, cj):
        seen["jac"] = (type(t), type(cj))
        return np.array([[cj + 1.0]])

    def roots(t, y, ydot):
        seen["roots"] = type(t)
        return np.array([y[0] - 0.5])

    with decay_solver(jac=jac, roots=roots) as solver:
        solver.solve(0.2)
    assert seen == {"jac": (float, float), "roots": float}


def test_user_preconditioner_arguments():
    """Check the arguments of `setup` and `solve` and the use of the result."""
    shapes = {}
    setup, solve = heat_user_preconditioner()

    def checked_setup(t, u, udot, savr, rwt, h, cj):
        shapes["setup"] = (u.shape, udot.shape, savr.shape, rwt.shape)
        assert isinstance(h, float) and isinstance(cj, float) and h != 0
        return setup(t, u, udot, savr, rwt, h, cj)

    def checked_solve(t, u, udot, savr, rwt, cj, epslin, b):
        shapes["solve"] = (u.shape, savr.shape, rwt.shape, b.shape)
        assert epslin > 0
        return solve(t, u, udot, savr, rwt, cj, epslin, b)

    with heat_solver(checked_setup, checked_solve) as solver:
        assert solver.solve(0.1).status == daskr.Status.TOUT_REACHED
    assert shapes["setup"] == ((144,),) * 4
    assert shapes["solve"] == ((144,),) * 4


# --- wrong return values ---


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (np.zeros(2), ValueError, r"`res` must return an array of shape \(1,\)"),
        (np.zeros((1, 1)), ValueError, "shape"),
        (1j * np.ones(1), TypeError, "real"),
        (np.array(["a"]), TypeError, "real"),
    ],
)
def test_res_wrong_value(value, error, match):
    """Check the validation of the value returned by `res`."""
    calls = []

    def res(t, y, ydot):
        calls.append(t)
        return value if len(calls) > 3 else ydot + y

    with decay_solver(res) as solver, pytest.raises(error, match=match):
        solver.solve(1.0)


def test_res_returning_a_list_and_an_int_array():
    """Check that lists and integer arrays are accepted."""
    with decay_solver(lambda t, y, ydot: list(ydot + y)) as solver:
        assert solver.solve(0.1).status == daskr.Status.TOUT_REACHED
    # integer and boolean arrays can be cast safely to float; floats are not narrowed
    assert _check(np.array([1, 2]), (2,), "x").dtype.kind == "i"
    assert _check(np.array([True]), (1,), "x").dtype.kind == "b"
    assert _check(np.array([1.0], dtype=np.float32), (1,), "x").dtype == np.float32


def test_jac_wrong_shape_dense():
    """Check the validation of the dense Jacobian."""
    with decay_solver(jac=lambda t, y, ydot, cj: np.ones(1)) as solver:
        with pytest.raises(
            ValueError, match=r"`jac` must return an array of shape \(1, 1\)"
        ):
            solver.solve(1.0)


def test_roots_wrong_shape():
    """Check the validation of the value returned by `roots`, after the first call."""
    calls = []

    def roots(t, y, ydot):
        calls.append(t)
        return np.zeros(1) if len(calls) == 1 else np.zeros(3)

    with decay_solver(roots=roots) as solver, pytest.raises(ValueError, match="roots"):
        solver.solve(1.0)


def test_psolve_wrong_shape():
    """Check the validation of the value returned by the preconditioner solve."""
    with heat_solver(None, lambda *args: np.zeros(3)) as solver:
        with pytest.raises(ValueError, match="`solve` must return"):
            solver.solve(0.1)


# --- exceptions ---


class Boom(Exception):
    """An exception of the tests."""


def failing_after(n, exception):
    """Return a residual of `y' = -y` that raises after `n` calls."""
    calls = []

    def res(t, y, ydot):
        calls.append(t)
        if len(calls) > n:
            raise exception
        return ydot + y

    setattr(res, "calls", calls)
    return res


def test_res_exception_is_reraised_unchanged():
    """Check that the exception of `res` is the one the user sees."""
    exception = Boom("boom")
    res = failing_after(30, exception)
    with decay_solver(res) as solver:
        with pytest.raises(Boom) as info:
            solver.solve(1.0)
        assert info.value is exception
        # the solver is still usable after a restart (the exception is not repeated)
        getattr(res, "calls").clear()
        solver.restart(0.0, [1.0], [-1.0])
        assert solver.solve(1e-4).status == daskr.Status.TOUT_REACHED


def test_exception_in_first_residual_call():
    """Check the exception raised by the very first call of the library."""
    with decay_solver(failing_after(0, Boom("first"))) as solver:
        with pytest.raises(Boom, match="first"):
            solver.solve(1.0)


def test_jac_exception():
    """Check the exception of `jac`."""

    def jac(t, y, ydot, cj):
        raise Boom("jac")

    with decay_solver(jac=jac) as solver, pytest.raises(Boom, match="jac"):
        solver.solve(1.0)


def test_roots_exception_stops_the_integration():
    """Check that an exception of `roots` stops at once, without another call of `res`."""
    calls = []

    def roots(t, y, ydot):
        calls.append(t)
        if len(calls) > 3:
            res_calls.append("roots failed")
            raise Boom("roots")
        return np.array([y[0] - 0.01])

    res_calls = []

    def res(t, y, ydot):
        res_calls.append(t)
        return ydot + y

    with decay_solver(res, roots=roots) as solver:
        with pytest.raises(Boom, match="roots"):
            solver.solve(10.0)
    assert len(calls) == 4  # the first one is the inference of `nroots`
    assert res_calls[-1] == "roots failed" and len(res_calls) < 100


def test_recoverable_error_in_roots_is_an_ordinary_exception():
    """Check that `roots` cannot ask for a retry."""
    calls = []

    def roots(t, y, ydot):
        calls.append(t)
        if len(calls) > 2:
            raise daskr.RecoverableError("roots")
        return np.array([y[0] - 0.01])

    with decay_solver(roots=roots) as solver, pytest.raises(daskr.RecoverableError):
        solver.solve(10.0)


def test_psetup_and_psolve_exceptions():
    """Check the exceptions of the preconditioner functions."""
    setup, solve = heat_user_preconditioner()

    def bad_setup(*args):
        raise Boom("setup")

    def bad_solve(*args):
        raise Boom("solve")

    with heat_solver(bad_setup, solve) as solver, pytest.raises(Boom, match="setup"):
        solver.solve(0.1)
    with heat_solver(setup, bad_solve) as solver, pytest.raises(Boom, match="solve"):
        solver.solve(0.1)


def raising(exception):
    """Return a function that raises `exception`, whatever its arguments."""

    def function(*args):
        raise exception

    return function


def failing_problem(where, exception, initial):
    """Return a solver whose function `where` raises; `initial`: with initial values."""
    if where in ("setup", "solve"):
        functions: dict[str, Any] = dict(
            zip(("setup", "solve"), heat_user_preconditioner(), strict=True)
        )
        functions[where] = raising(exception)
        kwargs: dict[str, Any] = {}
        if initial:
            interior = np.zeros((12, 12), dtype=bool)
            interior[1:-1, 1:-1] = True
            kwargs = {
                "initial_conditions": "algebraic",
                "algebraic": ~interior.ravel(),
            }
        return heat_solver(functions["setup"], functions["solve"], **kwargs)
    return decay_solver(
        raising(exception) if where == "res" else decay_res,
        jac=raising(exception) if where == "jac" else None,
        initial_conditions="y" if initial else None,
    )


@pytest.mark.parametrize("initial", [False, True], ids=["solve", "initial"])
@pytest.mark.parametrize("where", ["res", "jac", "setup", "solve"])
def test_exception_in_every_callback(where, initial):
    """Check the exceptions in a solve and in the calculation of initial values."""
    exception = Boom(where)
    with failing_problem(where, exception, initial) as solver:
        function = solver.correct_initial if initial else solver.solve
        with pytest.raises(Boom) as info:
            function(0.1)
        assert info.value is exception
        with pytest.raises(daskr.IllegalInputError, match="restart") as refused:
            solver.solve(0.1)
        assert refused.value.reason == IllegalReason.AFTER_FAILURE


@pytest.mark.parametrize(
    ("where", "initial", "status"),
    [
        ("res", False, Status.CALLBACK_RECOVERABLE),
        ("jac", False, Status.CALLBACK_RECOVERABLE),
        ("setup", False, Status.PRECONDITIONER_FAILED),
        ("solve", False, Status.KRYLOV_FAILED),
        ("res", True, Status.INITIAL_CONDITIONS_FAILED),
        ("jac", True, Status.INITIAL_CONDITIONS_FAILED),
        ("setup", True, Status.INITIAL_CONDITIONS_FAILED),
        ("solve", True, Status.INITIAL_CONDITIONS_FAILED),
    ],
)
def test_repeated_recoverable_error_is_the_cause(where, initial, status):
    """Check that the `IntegrationError` has the last `RecoverableError` as its cause."""
    exception = daskr.RecoverableError(where)
    with failing_problem(where, exception, initial) as solver:
        function = solver.correct_initial if initial else solver.solve
        with pytest.raises(daskr.IntegrationError) as info:
            function(0.1)
    assert info.value.status == status
    assert info.value.__cause__ is exception


def test_nan_in_roots_ends_the_integration():
    """Check the status of a root function that is a NaN."""

    def roots(t, y, ydot):
        return [1.0 if t < 0.3 else np.nan]

    with decay_solver(roots=roots) as solver:
        with pytest.raises(daskr.IntegrationError, match="NaN") as info:
            solver.solve(1.0)
        assert info.value.status == Status.ROOTS_FAILED
        assert info.value.t >= 0.3
        with pytest.raises(daskr.IllegalInputError, match="restart"):
            solver.solve(1.0)


def test_nan_in_res_is_a_failure():
    """Check that a NaN from `res` never gives a solution of NaN."""
    with decay_solver(lambda t, y, ydot: ydot * np.nan) as solver:
        with pytest.raises(daskr.IntegrationError) as info:
            solver.solve(1.0)
    assert info.value.status == Status.CONVERGENCE_FAILED


def test_recoverable_error_is_retried():
    """Check that a `RecoverableError` makes the solver retry with a smaller step."""
    failures = []

    def res(t, y, ydot):
        if t > 0.1 and len(failures) < 2:
            failures.append(t)
            raise daskr.RecoverableError("try a smaller step")
        return ydot + y

    with decay_solver(res, rtol=1e-8, atol=1e-10) as solver:
        out = solver.solve(1.0)
        assert out.status == daskr.Status.TOUT_REACHED
        assert out.y[0] == pytest.approx(np.exp(-1.0), rel=1e-6)
    assert len(failures) == 2


def test_recoverable_error_in_jac_and_psolve():
    """Check the retry for the other callbacks (`jac`, `psolve`)."""
    failed = []

    def jac(t, y, ydot, cj):
        if not failed:
            failed.append(1)
            raise daskr.RecoverableError("jac")
        return np.array([[cj + 1.0]])

    with decay_solver(jac=jac) as solver:
        assert solver.solve(1.0).status == daskr.Status.TOUT_REACHED
    assert failed

    setup, solve = heat_user_preconditioner()
    failed.clear()

    def flaky_solve(*args):
        if not failed:
            failed.append(1)
            raise daskr.RecoverableError("psolve")
        return solve(*args)

    with heat_solver(setup, flaky_solve) as solver:
        assert solver.solve(0.1).status == daskr.Status.TOUT_REACHED
    assert failed


def test_unrecoverable_recoverable_error_becomes_integration_error():
    """Check the result of repeated `RecoverableError`s."""
    error = daskr.RecoverableError("never")
    with decay_solver(failing_after(5, error)) as solver:
        with pytest.raises(daskr.IntegrationError) as info:
            solver.solve(1.0)
    assert info.value.__cause__ is error
    assert info.value.status == daskr.Status.CALLBACK_RECOVERABLE


def test_base_exceptions_pass_through():
    """Check that `BaseException`s (here `SystemExit`) are also re-raised."""
    with decay_solver(failing_after(3, SystemExit(3))) as solver:
        with pytest.raises(SystemExit):
            solver.solve(1.0)


# --- keyboard interrupt ---


def interrupting_residual(after):
    """Return a residual that raises SIGINT at its `after`-th call."""
    calls = []

    def res(t, y, ydot):
        calls.append(t)
        if len(calls) == after:
            signal.raise_signal(signal.SIGINT)
        return ydot + y

    return res, calls


def test_keyboard_interrupt_stops_the_solver():
    """Check that Ctrl+C during a solve raises `KeyboardInterrupt`."""
    res, calls = interrupting_residual(8)
    handler = signal.getsignal(signal.SIGINT)
    with decay_solver(res) as solver:
        with pytest.raises(KeyboardInterrupt):
            solver.solve(1.0)
        assert len(calls) < 30  # stopped at the next callback
        assert signal.getsignal(signal.SIGINT) is handler
        solver.restart(0.0, [1.0], [-1.0])
        solver.step(1.0)


def test_keyboard_interrupt_in_a_nested_solver():
    """Check Ctrl+C while a user function runs a solver of its own."""
    inner, _ = interrupting_residual(3)

    def res(t, y, ydot):
        with decay_solver(inner) as solver:
            solver.solve(1.0)
        return ydot + y

    with decay_solver(res) as solver, pytest.raises(KeyboardInterrupt):
        solver.solve(1.0)


def test_interrupt_calls_a_custom_handler():
    """Check that a handler installed by the user is called, and the solve stops."""
    received = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: received.append(signum))
    try:
        res, _ = interrupting_residual(8)
        with decay_solver(res) as solver, pytest.raises(daskr.IntegrationError) as info:
            solver.solve(1.0)  # the handler does not raise, but the solve was stopped
        assert info.value.status == daskr.Status.CALLBACK_STOP
        assert received == [signal.SIGINT]
    finally:
        signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize("where", ["setup", "solve", "roots", "initial"])
def test_keyboard_interrupt_in_the_other_callbacks(where):
    """Check Ctrl+C in the preconditioner, in `roots`, and with the initial values."""
    armed = []

    def interrupting(function):
        def wrapper(*args):
            if armed:
                armed.clear()
                signal.raise_signal(signal.SIGINT)
            return function(*args)

        return wrapper

    if where in ("setup", "solve"):
        functions: dict[str, Any] = dict(
            zip(("setup", "solve"), heat_user_preconditioner(), strict=True)
        )
        functions[where] = interrupting(functions[where])
        solver = heat_solver(functions["setup"], functions["solve"])
    elif where == "roots":
        roots = interrupting(lambda t, y, ydot: [y[0] - 0.01])
        solver = decay_solver(roots=roots)
    else:
        solver = decay_solver(interrupting(decay_res), initial_conditions="y")
    armed.append(True)
    with solver:
        with pytest.raises(KeyboardInterrupt):
            solver.solve(0.1)
        assert not armed
        with pytest.raises(daskr.IllegalInputError, match="restart"):
            solver.solve(0.1)


def test_sigint_ignored_is_left_alone():
    """Check that an ignored SIGINT is not touched."""
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with decay_solver() as solver:
            solver.solve(0.5)
            assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, previous)


def test_no_signal_handling_outside_the_main_thread():
    """Check that a solver can be used in a thread (signals are not touched there)."""
    result = []

    def work():
        with decay_solver() as solver:
            result.append(solver.solve(0.5).status)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert result == [daskr.Status.TOUT_REACHED]


def test_check_rejects_complex_and_longdouble():
    """Check that dtypes that cannot be cast safely to float64 are rejected."""
    with pytest.raises(TypeError, match="real values"):
        _check(np.array([1j]), (1,), "x")
    if np.finfo(np.longdouble).bits <= 64:
        pytest.skip("longdouble is not wider than float64 on this platform")
    with pytest.raises(TypeError, match="real values"):
        _check(np.array([1.0], dtype=np.longdouble), (1,), "x")
