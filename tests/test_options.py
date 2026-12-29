"""Tests of the option classes."""

# pyrefly: ignore-errors

import dataclasses

import pytest

import daskr


@pytest.mark.parametrize(
    "option",
    [
        daskr.Dense(),
        daskr.Banded(1, 2),
        daskr.Krylov(),
        daskr.BandedPreconditioner(0, 1),
        daskr.ILUPreconditioner(1, 1),
        daskr.UserPreconditioner(None, print),
        daskr.InitialConditionOptions(),
    ],
)
def test_options_are_frozen_and_comparable(option):
    """Check that the options are frozen dataclasses with value semantics."""
    assert dataclasses.is_dataclass(option)
    assert option == dataclasses.replace(option)
    fields = dataclasses.fields(option)
    if fields:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(option, fields[0].name, None)


def test_ilu_defaults():
    """Check the defaults of `ILUPreconditioner` (`doc/linear-solvers.md` of daskr)."""
    ilu = daskr.ILUPreconditioner(1, 1)
    assert (ilu.lenpfac, ilu.lenplufac, ilu.method, ilu.lfil) == (8, 12, "ilut", None)
    assert (ilu.tolilut, ilu.permtol) == (0.001, 0.01)
    assert (ilu.reorder, ilu.row_norm, ilu.norm_type, ilu.scale_columns) == (
        True,
        True,
        2,
        True,
    )


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: daskr.Banded(-1, 0), ValueError),
        (lambda: daskr.Banded(1.5, 0), TypeError),
        (lambda: daskr.Banded(2**32, 0), ValueError),
        (lambda: daskr.Banded(True, 0), TypeError),
        (lambda: daskr.BandedPreconditioner(0, -2), ValueError),
        (lambda: daskr.ILUPreconditioner(0, 1), ValueError),
        (lambda: daskr.ILUPreconditioner(1, 1, lenpfac=1), ValueError),
        (lambda: daskr.ILUPreconditioner(1, 1, lenplufac=1), ValueError),
        (lambda: daskr.ILUPreconditioner(1, 1, lfil=-1), ValueError),
        (lambda: daskr.ILUPreconditioner(1, 1, tolilut=-1.0), ValueError),
        (lambda: daskr.ILUPreconditioner(1, 1, permtol="a"), TypeError),
        (lambda: daskr.ILUPreconditioner(1, 1, method="other"), ValueError),
        (lambda: daskr.ILUPreconditioner(1, 1, norm_type=3), ValueError),
        (lambda: daskr.UserPreconditioner(1, print), TypeError),
        (lambda: daskr.UserPreconditioner(None, None), TypeError),
        (lambda: daskr.Krylov(max_dimension=0), ValueError),
        (lambda: daskr.Krylov(max_restarts=-1), ValueError),
        (lambda: daskr.Krylov(orthogonalization=0), ValueError),
        (lambda: daskr.Krylov(tolerance=1.0), ValueError),
        (lambda: daskr.Krylov(tolerance=0.0), ValueError),
        (lambda: daskr.Krylov(tolerance=-0.5), ValueError),
        (lambda: daskr.Krylov(preconditioner="ilu"), TypeError),  # type: ignore[arg-type]
        (lambda: daskr.InitialConditionOptions(max_iterations=0), ValueError),
        (lambda: daskr.InitialConditionOptions(max_jacobians=0), ValueError),
        (lambda: daskr.InitialConditionOptions(max_h=0.5), TypeError),  # type: ignore[arg-type]
        (lambda: daskr.InitialConditionOptions(newton_factor=0.0), ValueError),
        (lambda: daskr.InitialConditionOptions(step_tolerance=-1.0), ValueError),
    ],
)
def test_option_validation(factory, error):
    """Check the arguments that the option classes refuse."""
    with pytest.raises(error):
        factory()


def test_krylov_accepts_each_preconditioner():
    """Check the accepted preconditioners."""
    for preconditioner in (
        None,
        daskr.BandedPreconditioner(1, 1),
        daskr.ILUPreconditioner(1, 1),
        daskr.UserPreconditioner(None, print),
    ):
        assert (
            daskr.Krylov(preconditioner=preconditioner).preconditioner == preconditioner
        )
