"""Options of the linear solvers, the preconditioners and the initial conditions.

The classes are immutable and validate their arguments when they are created. `None` means
"the default of the solver".
"""

import numbers
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

_INT_MAX = 2**31 - 1  # the options are C `int`s


def _check_int(name: str, value: object, minimum: int, *, none: bool = False) -> None:
    if value is None and none:
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"`{name}` must be an integer, but got {value!r}.")
    if value < minimum:
        raise ValueError(f"`{name}` must be >= {minimum}, but got {value}.")
    if int(value) > _INT_MAX:
        raise ValueError(f"`{name}` must be <= {_INT_MAX}, but got {value}.")


def _check_float(name: str, value: object, *, none: bool = True, positive=False) -> None:
    if value is None and none:
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"`{name}` must be a real number, but got {value!r}.")
    if value < 0 or (positive and value == 0):
        raise ValueError(
            f"`{name}` must be {'positive' if positive else 'not negative'}."
        )


@dataclass(frozen=True)
class Dense:
    """Direct method with a dense iteration matrix (the default).

    The Jacobian callback `jac(t, y, ydot, cj)`, if any, returns an array of shape
    `(neq, neq)`.
    """


@dataclass(frozen=True)
class Banded:
    """Direct method with a banded iteration matrix.

    The Jacobian callback `jac(t, y, ydot, cj)`, if any, returns the matrix in the "ab"
    format of `scipy.linalg.solve_banded`: an array of shape `(ml + mu + 1, neq)` with
    `ab[mu + i - j, j] == a[i, j]`.

    Parameters
    ----------
    ml : int
        Lower half-bandwidth of the iteration matrix, `0 <= ml < neq`.
    mu : int
        Upper half-bandwidth of the iteration matrix, `0 <= mu < neq`.
    """

    ml: int
    mu: int

    def __post_init__(self) -> None:
        _check_int("ml", self.ml, 0)
        _check_int("mu", self.mu, 0)


@dataclass(frozen=True)
class BandedPreconditioner:
    """Built-in banded preconditioner of `Krylov`.

    It is a banded approximation of the iteration matrix, computed by finite differences
    of the residual.

    Parameters
    ----------
    ml : int
        Lower half-bandwidth of the approximation, `0 <= ml < neq`.
    mu : int
        Upper half-bandwidth of the approximation, `0 <= mu < neq`.
    """

    ml: int
    mu: int

    def __post_init__(self) -> None:
        _check_int("ml", self.ml, 0)
        _check_int("mu", self.mu, 0)


@dataclass(frozen=True)
class ILUPreconditioner:
    """Built-in incomplete LU preconditioner of `Krylov` (SPARSKIT).

    It factorizes a sparse approximation of the iteration matrix, computed by finite
    differences of the residual. The defaults follow the guide
    [Choosing a linear solver](https://hugomvale.github.io/daskr/page/linear-solvers.html)
    of daskr. They have enough space for one unknown at each point of a 2D or 3D grid,
    with the usual 5-point or 7-point differences.

    Parameters
    ----------
    ml : int
        Lower half-bandwidth of the approximation, `>= 1` (a value `>= neq` means the
        full width).
    mu : int
        Upper half-bandwidth of the approximation, `>= 1`.
    lenpfac : int, default 8
        Space for the approximation: average number of nonzeros per row, `>= 2`. Give at
        least the number of nonzeros in a row of the iteration matrix, plus 1. With
        several unknowns at each point, add the couplings between them.
    lenplufac : int, default 12
        Space for the factors: average fill-in per row, `>= 2`. If this space or that of
        `lenpfac` is too small, the integration fails with
        `Status.PRECONDITIONER_SPACE`. With the default `lfil`, the factors always fit.
    method : {"ilut", "ilutp"}, default "ilut"
        Incomplete factorization: dual threshold, or the same with column pivoting.
    lfil : int, optional
        Fill-in parameter, `>= 0`: only the largest elements of each row of the factors
        are kept, `lfil` in L and `lfil - 1` in U, and the diagonal. All the elements
        count, also those that the matrix has in the same place. Default (None or 0)
        `(lenpfac + lenplufac)/2`, the largest value for which the factors always fit in
        their space.
    tolilut : float, default 0.001
        Drop tolerance, `>= 0`; good values are 0.001 to 0.01.
    permtol : float, default 0.01
        Tolerance ratio of the pivoting of `"ilutp"`, `>= 0`; good values are 0.01 to
        0.1. Used only with `"ilutp"`.
    reorder : bool, default True
        Reverse Cuthill-McKee reordering before the factorization.
    row_norm : bool, default True
        Scale the rows of the system by their norms.
    norm_type : {0, 1, 2}, default 2
        Norm used by `row_norm`: 0 max-norm, 1 1-norm, 2 2-norm.
    scale_columns : bool, default True
        Scale the columns by the inverses of the error weights.
    """

    ml: int
    mu: int
    lenpfac: int = 8
    lenplufac: int = 12
    method: Literal["ilut", "ilutp"] = "ilut"
    lfil: int | None = None
    tolilut: float = 0.001
    permtol: float = 0.01
    reorder: bool = True
    row_norm: bool = True
    norm_type: Literal[0, 1, 2] = 2
    scale_columns: bool = True

    def __post_init__(self) -> None:
        _check_int("ml", self.ml, 1)
        _check_int("mu", self.mu, 1)
        _check_int("lenpfac", self.lenpfac, 2)
        _check_int("lenplufac", self.lenplufac, 2)
        _check_int("lfil", self.lfil, 0, none=True)
        _check_float("tolilut", self.tolilut, none=False)
        _check_float("permtol", self.permtol, none=False)
        if self.method not in ("ilut", "ilutp"):
            raise ValueError(
                f"`method` must be 'ilut' or 'ilutp', but got {self.method!r}."
            )
        if self.norm_type not in (0, 1, 2):
            raise ValueError(
                f"`norm_type` must be 0, 1 or 2, but got {self.norm_type!r}."
            )


@dataclass(frozen=True)
class UserPreconditioner:
    """Preconditioner of `Krylov` defined by two Python functions.

    The arguments of the functions are copies, valid after the call.

    Parameters
    ----------
    setup : callable or None
        `setup(t, y, ydot, savr, rwt, h, cj) -> None`: evaluate and factorize an
        approximation `P` of the iteration matrix `dG/dy + cj*dG/dydot`. `savr` is the
        residual at `(t, y, ydot)`, `rwt` the reciprocal error weights
        `1/(rtol*|y| + atol)`, `h` the step size. Optional (None) if `solve` needs no
        setup.
    solve : callable
        `solve(t, y, ydot, savr, rwt, cj, epslin, b) -> x`: return the solution `x`
        (shape `(neq,)`) of `P x = b`. `epslin` is a tolerance, if the system is solved by
        an iteration: a bound of `sqrt(sum((rwt*error)**2))`. Here, `rwt` is divided by
        `sqrt(neq)`.
    """

    setup: Callable | None
    solve: Callable

    def __post_init__(self) -> None:
        if self.setup is not None and not callable(self.setup):
            raise TypeError("`setup` must be callable or None.")
        if not callable(self.solve):
            raise TypeError("`solve` must be callable.")


@dataclass(frozen=True)
class Krylov:
    """Krylov method (preconditioned GMRES) for the linear systems of the Newton method.

    The Jacobian callback `jac` is not allowed. Without a preconditioner the method is
    unpreconditioned. For all parameters, `None` selects the default of the solver.

    Parameters
    ----------
    max_dimension : int, optional
        Maximum dimension of the Krylov subspace; default `min(5, neq)`.
    orthogonalization : int, optional
        Number of vectors of the orthogonalization; default `max_dimension`.
    max_restarts : int, optional
        Maximum number of restarts, `>= 0`; default 5.
    tolerance : float, optional
        Constant of the convergence test, in `(0, 1)`; default 0.05. With a weak
        preconditioner, a smaller value (0.01 to 0.02) or a larger `max_dimension` (10 to
        20) can save many steps.
    preconditioner : object, optional
        A `BandedPreconditioner`, an `ILUPreconditioner` or a `UserPreconditioner`;
        default none.
    """

    max_dimension: int | None = None
    orthogonalization: int | None = None
    max_restarts: int | None = None
    tolerance: float | None = None
    preconditioner: (
        BandedPreconditioner | ILUPreconditioner | UserPreconditioner | None
    ) = None

    def __post_init__(self) -> None:
        _check_int("max_dimension", self.max_dimension, 1, none=True)
        _check_int("orthogonalization", self.orthogonalization, 1, none=True)
        _check_int("max_restarts", self.max_restarts, 0, none=True)
        _check_float("tolerance", self.tolerance)
        if self.tolerance is not None and not 0 < self.tolerance < 1:
            raise ValueError(f"`tolerance` must be in (0, 1), but got {self.tolerance}.")
        if self.preconditioner is not None and not isinstance(
            self.preconditioner,
            BandedPreconditioner | ILUPreconditioner | UserPreconditioner,
        ):
            raise TypeError(
                "`preconditioner` must be a `BandedPreconditioner`, an "
                f"`ILUPreconditioner` or a `UserPreconditioner`, but got "
                f"{self.preconditioner!r}."
            )


@dataclass(frozen=True)
class InitialConditionOptions:
    """Controls of the calculation of consistent initial values.

    For all parameters but `line_search`, `None` selects the default of the solver.

    Parameters
    ----------
    max_iterations : int, optional
        Maximum Newton iterations per Jacobian; default 5, or 15 for `Krylov`.
    max_jacobians : int, optional
        Maximum Jacobian evaluations; default 6, or 2 for `Krylov`.
    max_h : int, optional
        Maximum number of values of the artificial step size; default 5.
    line_search : bool, default True
        Use the line search.
    newton_factor : float, optional
        Factor of the convergence test; default 0.01.
    step_tolerance : float, optional
        Tolerance of the step; default the unit roundoff to the power 2/3.
    """

    max_iterations: int | None = None
    max_jacobians: int | None = None
    max_h: int | None = None
    line_search: bool = True
    newton_factor: float | None = None
    step_tolerance: float | None = None

    def __post_init__(self) -> None:
        _check_int("max_iterations", self.max_iterations, 1, none=True)
        _check_int("max_jacobians", self.max_jacobians, 1, none=True)
        _check_int("max_h", self.max_h, 1, none=True)
        _check_float("newton_factor", self.newton_factor, positive=True)
        _check_float("step_tolerance", self.step_tolerance, positive=True)
