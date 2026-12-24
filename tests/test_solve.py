"""Tests of `solve_dae`."""

import warnings
from typing import Any

import numpy as np
import pytest
from problems import (
    ROBERTSON_ALGEBRAIC,
    ROBERTSON_ATOL,
    ROBERTSON_RTOL,
    decay_res,
    robertson_jac,
    robertson_res,
    robertson_roots,
)
from scipy.integrate import solve_ivp

import daskr


def robertson(**kwargs):
    """Solve Robertson's problem with wrong `ydot0` (corrected by the solver)."""
    options: dict[str, Any] = {
        "rtol": ROBERTSON_RTOL,
        "atol": ROBERTSON_ATOL,
        "initial_conditions": "algebraic",
        "algebraic": ROBERTSON_ALGEBRAIC,
        "jac": robertson_jac,
    }
    options.update(kwargs)
    return daskr.solve_dae(
        robertson_res, (0.0, 4e10), [1.0, 0.0, 0.0], [0.0] * 3, **options
    )


def decay(t_span=(0.0, 2.0), **kwargs):
    """Solve `y' = -y` from `y(0) = 1`."""
    kwargs.setdefault("rtol", 1e-8)
    kwargs.setdefault("atol", 1e-10)
    y0 = np.exp(-t_span[0])
    return daskr.solve_dae(decay_res, t_span, [y0], [-y0], **kwargs)


# --- t_eval and layout ---


def test_every_step():
    """Check the default output (every step) and the layout of the arrays."""
    result = decay()
    assert result.success and result.status == daskr.Status.TSTOP_REACHED
    assert result.message
    assert result.t[0] == 0.0 and result.t[-1] == 2.0
    assert np.all(np.diff(result.t) > 0)
    assert result.y.shape == result.ydot.shape == (1, result.t.size)
    np.testing.assert_allclose(result.y[0], np.exp(-result.t), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(result.ydot[0], -np.exp(-result.t), rtol=1e-6, atol=1e-9)
    assert result.stats.steps == result.t.size - 1
    # no roots: empty fields with the right shapes
    assert result.t_roots.shape == (0,)
    assert result.y_roots.shape == result.ydot_roots.shape == (1, 0)
    assert result.root_directions.shape == (0, 0)
    assert result.root_directions.dtype == np.int8


def test_t_eval():
    """Check the output at given points, the end of the span, and the start point."""
    points = [0.0, 0.25, 1.0, 2.0]
    result = decay(t_eval=points)
    np.testing.assert_array_equal(result.t, points)
    np.testing.assert_allclose(result.y[0], np.exp(-np.array(points)), rtol=1e-6)
    assert result.success and result.status == daskr.Status.TSTOP_REACHED


def test_t_eval_before_the_end():
    """Check that the integration may end before the end of the span."""
    result = decay(t_eval=[0.5, 1.0])
    assert result.status == daskr.Status.TOUT_REACHED
    np.testing.assert_array_equal(result.t, [0.5, 1.0])


def test_t_eval_only_the_initial_point():
    """Check `t_eval=[t0]`."""
    result = decay(t_eval=[0.0])
    np.testing.assert_array_equal(result.t, [0.0])
    assert result.y[0, 0] == 1.0


def test_t_eval_matches_scipy():
    """Check the solution of a nonlinear ODE against `scipy.integrate.solve_ivp`."""

    def res(t, y, ydot):
        return ydot - np.array([y[1], -np.sin(y[0])])

    t_eval = np.linspace(0.0, 10.0, 21)
    y0 = np.array([1.0, 0.0])
    ours = daskr.solve_dae(
        res, (0.0, 10.0), y0, [0.0, -np.sin(1.0)], t_eval=t_eval, rtol=1e-9, atol=1e-11
    )
    ref = solve_ivp(
        lambda t, y: [y[1], -np.sin(y[0])], (0.0, 10.0), y0, t_eval=t_eval,
        rtol=1e-11, atol=1e-13, method="DOP853",
    )  # fmt: skip
    np.testing.assert_allclose(ours.y, ref.y, atol=1e-6)


def test_backward_integration_t_eval_and_steps():
    """Check the integration with `tf < t0`."""
    for kwargs in ({}, {"t_eval": [2.0, 1.0, 0.0]}):
        result = decay(t_span=(2.0, 0.0), **kwargs)
        assert result.success and result.t[0] == 2.0 and result.t[-1] == 0.0
        assert np.all(np.diff(result.t) < 0)
        np.testing.assert_allclose(result.y[0], np.exp(-result.t), rtol=1e-6)


def test_first_step_sign_is_that_of_the_direction():
    """Check that `first_step` is an absolute value."""
    for t_span in ((0.0, 1.0), (1.0, 0.0)):
        assert decay(t_span=t_span, first_step=1e-3).success
        assert decay(t_span=t_span, first_step=-1e-3).success


def test_never_beyond_the_end():
    """Check that the residual is never evaluated beyond `tf`."""
    seen = []

    def res(t, y, ydot):
        seen.append(t)
        return ydot + y

    daskr.solve_dae(res, (0.0, 1.0), [1.0], [-1.0], rtol=1e-3, atol=1e-6)
    assert max(seen) <= 1.0
    daskr.solve_dae(res, (0.0, 1.0), [1.0], [-1.0], t_eval=[0.5, 1.0])
    assert max(seen) <= 1.0


def test_arguments_are_validated():
    """Check the errors for `t_span` and `t_eval`."""
    for t_span in ((0.0, 0.0), (0.0, np.inf), (0.0,), 1.0, "ab"):
        with pytest.raises(ValueError, match="t_span"):
            daskr.solve_dae(decay_res, t_span, [1.0], [-1.0])  # type: ignore[arg-type]
    for t_eval in (
        [],
        [[0.5]],
        [0.5, 0.5],
        [1.0, 0.5],
        [-1.0, 0.5],
        [0.5, 3.0],
        [np.nan],
    ):
        with pytest.raises(ValueError, match="t_eval"):
            decay(t_eval=t_eval)
    with pytest.raises(daskr.IllegalInputError):
        decay(rtol=-1.0)


@pytest.mark.parametrize("t_span", [(0.1, 0.7), (0.7, 0.1), (0.3, 0.9), (0.0, 1.0)])
def test_initial_conditions_never_beyond_the_end(t_span):
    """Check spans for which `t0 + (tf - t0)` is not `tf`: `tstop` is not passed."""
    result = daskr.solve_dae(
        decay_res, t_span, [5.0], [-1.0], initial_conditions="y", rtol=1e-8, atol=1e-10
    )
    assert result.success and result.t[-1] == t_span[1]
    np.testing.assert_allclose(result.y[0], np.exp(t_span[0] - result.t), rtol=1e-5)


@pytest.mark.parametrize("t_eval", [None, [1.0, 2.0]])
def test_root_exactly_at_the_end(t_eval):
    """Check a root at `tf`: the end is reached, and nothing is lost."""
    result = decay(t_eval=t_eval, roots=lambda t, y, ydot: [t - 2.0])
    assert result.success and result.status == daskr.Status.TSTOP_REACHED
    assert result.t[-1] == 2.0 and np.sum(result.t == 2.0) == 1
    assert result.t_roots.tolist() == [2.0]
    if t_eval is not None:
        assert result.t.tolist() == t_eval


def test_stop_at_a_root_exactly_at_the_end():
    """Check that the last point is given once."""
    for t_eval in (None, [1.0, 2.0]):
        result = decay(
            t_eval=t_eval, roots=lambda t, y, ydot: [t - 2.0], stop_at_root=True
        )
        assert result.success and result.status == daskr.Status.ROOT_FOUND
        assert result.t[-1] == 2.0 and np.sum(result.t == 2.0) == 1


@pytest.mark.parametrize("level", [1 - 1e-7, 1 - 1e-5, 0.9998, 0.99])
def test_root_near_the_start(level):
    """Check that the integration goes on after a simple root at a small `t`."""
    result = decay(roots=lambda t, y, ydot: [y[0] - level])
    assert result.success and result.t[-1] == 2.0
    np.testing.assert_allclose(result.t_roots, [-np.log(level)], rtol=1e-2)
    assert result.root_directions.tolist() == [[-1]]


def test_no_repeated_points_for_a_large_t0():
    """Check that each step advances `t`, also if the numbers around it are far apart."""
    t0 = 1.7e9
    result = daskr.solve_dae(
        lambda t, y, ydot: ydot + y - 1.0, (t0, t0 + 10.0), [0.0], [1.0], atol=1e-5,
        rtol=1e-5,
    )  # fmt: skip
    assert result.success
    assert np.all(np.diff(result.t) > 0)


def test_root_exactly_at_a_point_of_t_eval():
    """Check a root at a point of `t_eval`: it is a point of both outputs."""
    result = decay(t_eval=[0.5, 1.0, 2.0], roots=lambda t, y, ydot: [t - 1.0])
    assert result.success and result.status == daskr.Status.TSTOP_REACHED
    assert result.t.tolist() == [0.5, 1.0, 2.0]
    assert result.t_roots.tolist() == [1.0]


# --- Robertson ---


def test_robertson_with_roots():
    """Check Robertson's problem with roots against `c/example/robertson.c`."""
    result = robertson(roots=robertson_roots)
    assert result.success and result.status == daskr.Status.TSTOP_REACHED
    assert result.t[0] == 0.0
    np.testing.assert_allclose(result.y[:, 0], [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(result.ydot[:, 0], [-0.04, 0.04, 0.0], atol=1e-8)
    np.testing.assert_allclose(result.y.sum(axis=0), 1.0, atol=1e-6)
    assert result.root_directions.tolist() == [[0, 1], [0, -1], [-1, 0]]
    assert result.t_roots.shape == (3,)
    assert result.y_roots.shape == result.ydot_roots.shape == (3, 3)
    # the roots are at y2 = 2e-5 (up, down) and y1 = 0.5; they are also output steps
    np.testing.assert_allclose(result.y_roots[1, :2], 2e-5, rtol=1e-3)
    np.testing.assert_allclose(result.y_roots[0, 2], 0.5, rtol=1e-3)
    assert np.all(np.isin(result.t_roots, result.t))
    assert np.all(np.diff(result.t_roots) > 0)
    assert result.stats.root_evals > 0


def test_robertson_checks_of_the_c_example():
    """Check `y1(0.4)` and the final solution, with and without the analytic Jacobian."""
    for jac in (robertson_jac, None):
        result = robertson(jac=jac, t_eval=[0.4, 4.0, 4e10], roots=robertson_roots)
        assert result.y[0, 0] == pytest.approx(0.98517, abs=1e-4)
        assert result.y[:, 0].sum() == pytest.approx(1.0, abs=1e-6)
        assert len(result.t_roots) == 3
        assert result.t.tolist() == [0.4, 4.0, 4e10]
        # the Jacobian of the analytic variant saves residual evaluations
        assert result.stats.jac_evals > 0


def test_stop_at_root_with_t_eval_and_with_steps():
    """Check that the first root ends the integration, and is the last point."""
    for kwargs in ({}, {"t_eval": [0.4, 4.0, 40.0, 4e3, 4e10]}):
        result = robertson(roots=robertson_roots, stop_at_root=True, **kwargs)
        assert result.success and result.status == daskr.Status.ROOT_FOUND
        assert len(result.t_roots) == 1 and result.t[-1] == result.t_roots[0]
        assert result.root_directions.tolist() == [[0, 1]]
        np.testing.assert_array_equal(result.y[:, -1], result.y_roots[:, 0])
        assert result.t[-1] < 4e10


def test_roots_are_not_points_with_t_eval():
    """Check that with `t_eval` the roots are recorded apart."""
    result = robertson(roots=robertson_roots, t_eval=[0.4, 4e10])
    assert result.t.tolist() == [0.4, 4e10]
    assert len(result.t_roots) == 3


# --- failures and warnings ---


def test_too_many_steps_keeps_the_partial_solution():
    """Check `success=False` with `TOO_MANY_STEPS` and the solution computed so far."""
    for kwargs in ({"t_eval": [1.0, 2.0]}, {"t_eval": [2.0]}):
        result = decay(max_steps=4, **kwargs)
        assert not result.success and result.status == daskr.Status.TOO_MANY_STEPS
        assert 0 < result.t[-1] < 2.0
        assert result.y.shape[1] == result.t.size
        assert result.message


def test_integration_error_keeps_the_partial_solution():
    """Check that an `IntegrationError` does not raise in `solve_dae`."""

    def res(t, y, ydot):
        if t > 0.5:
            raise daskr.RecoverableError("domain")
        return ydot + y

    cases: list[dict[str, Any]] = [{}, {"t_eval": [0.25, 1.0]}]
    for kwargs in cases:
        result = daskr.solve_dae(res, (0.0, 1.0), [1.0], [-1.0], **kwargs)
        assert not result.success
        assert result.status == daskr.Status.CALLBACK_RECOVERABLE
        assert result.t[-1] <= 0.5 + 1e-9
        assert result.t[0] == (0.0 if not kwargs else 0.25)
        assert result.message and result.y.shape == (1, result.t.size)


def test_nan_in_the_roots_keeps_the_partial_solution():
    """Check a root function that becomes a NaN."""
    result = decay(roots=lambda t, y, ydot: [1.0 if t < 1.0 else np.nan])
    assert not result.success
    assert result.status == daskr.Status.ROOTS_FAILED
    assert result.t.size > 2 and result.t[-1] < 2.0
    assert np.all(np.isfinite(result.y))


def test_failure_in_the_initial_conditions():
    """Check an integration error before the first point."""

    def res(t, y, ydot):
        raise daskr.RecoverableError("never")

    result = daskr.solve_dae(res, (0.0, 1.0), [1.0], [0.0], initial_conditions="y")
    assert not result.success
    np.testing.assert_array_equal(result.t, [0.0])
    np.testing.assert_array_equal(result.y, [[1.0]])


def test_tolerance_warning_once_and_continue():
    """Check `ToleranceWarning`, emitted once, and that the integration goes on."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = decay(rtol=1e-15, atol=1e-18, max_steps=5000)
    tolerance = [w for w in caught if issubclass(w.category, daskr.ToleranceWarning)]
    assert len(tolerance) == 1
    assert "increased" in str(tolerance[0].message)
    assert tolerance[0].filename == __file__  # points at the caller
    assert result.success and result.t[-1] == 2.0


def test_many_tolerance_increases_with_progress():
    """Check that the integration goes on while `TOO_MUCH_ACCURACY` makes progress."""

    def res(t, y, ydot):
        return ydot - np.array([3.0 * y[1], -3.0 * y[0]])

    with pytest.warns(daskr.ToleranceWarning):
        result = daskr.solve_dae(
            res, (0.0, 1.0), [1.0, 0.0], [0.0, -3.0], rtol=1e-15, atol=1e-15,
            max_steps=5000, t_eval=[1.0],
        )  # fmt: skip
    assert result.success and result.t.tolist() == [1.0]
    np.testing.assert_allclose(result.y[:, 0], [np.cos(3), -np.sin(3)], atol=1e-10)


def test_scalar_initial_values():
    """Check scalars for `y0` and `ydot0`, as `DAESolver` accepts them."""
    result = daskr.solve_dae(decay_res, (0.0, 1.0), 1.0, -1.0)
    assert result.success and result.y.shape == (1, result.t.size)


def test_tolerance_warning_with_t_eval():
    """Check the warning when `t_eval` is given."""
    with pytest.warns(daskr.ToleranceWarning):
        result = decay(rtol=1e-15, atol=1e-18, max_steps=5000, t_eval=[1.0, 2.0])
    assert result.success


def test_callback_exception_propagates():
    """Check that exceptions of callbacks are raised, not turned into results."""

    def res(t, y, ydot):
        raise KeyError("x")

    with pytest.raises(KeyError):
        daskr.solve_dae(res, (0.0, 1.0), [1.0], [0.0])


def test_exception_in_the_roots_at_the_start():
    """Check the error of the inference of `nroots`."""
    with pytest.raises(ZeroDivisionError):
        daskr.solve_dae(
            decay_res, (0.0, 1.0), [1.0], [-1.0], roots=lambda t, y, yd: 1 / 0
        )
