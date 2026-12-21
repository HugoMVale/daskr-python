"""Test problems (ported from the examples of daskr and from textbooks)."""

import numpy as np
from numpy.typing import NDArray

# --- y' = -y ---


def decay_res(t, y, ydot):
    """Residual of `y' = -y`."""
    return ydot + y


# --- Robertson's problem (index 1), `c/example/robertson.c` ---

ROBERTSON_RTOL = np.full(3, 1e-4)
ROBERTSON_ATOL = np.array([1e-6, 1e-10, 1e-6])
ROBERTSON_ALGEBRAIC = [False, False, True]


def robertson_res(t, y, ydot):
    """Residual of Robertson's problem."""
    return np.array(
        [
            ydot[0] + 0.04 * y[0] - 1e4 * y[1] * y[2],
            ydot[1] - 0.04 * y[0] + 1e4 * y[1] * y[2] + 3e7 * y[1] ** 2,
            y[0] + y[1] + y[2] - 1.0,
        ]
    )


def robertson_jac(t, y, ydot, cj):
    """Return the iteration matrix of Robertson's problem."""
    return np.array(
        [
            [0.04 + cj, -1e4 * y[2], -1e4 * y[1]],
            [-0.04, 1e4 * y[2] + 6e7 * y[1] + cj, 1e4 * y[1]],
            [1.0, 1.0, 1.0],
        ]
    )


def robertson_roots(t, y, ydot):
    """Root functions of Robertson's problem: y1 = 0.5 and y2 = 2e-5."""
    return np.array([y[0] - 0.5, y[1] - 2e-5])


# --- Heat equation on the unit square, `c/example/heat.c` ---

HEAT_M = 10
HEAT_NEQ = (HEAT_M + 2) ** 2
HEAT_ATOL = 1e-5


def heat_initial() -> tuple[NDArray, NDArray]:
    """Return the initial `u` and `udot` of the heat problem."""
    dx = 1.0 / (HEAT_M + 1)
    x = np.arange(HEAT_M + 2) * dx
    u = 16.0 * np.outer(x * (1 - x), x * (1 - x))  # u[k, j], flat index j + (M+2) k
    return u.ravel(), np.zeros(HEAT_NEQ)


def heat_res(t, u, udot):
    """Residual of the heat problem."""
    m2 = HEAT_M + 2
    coeff = (HEAT_M + 1) ** 2
    delta = u.copy()
    grid, grid_dot = u.reshape(m2, m2), udot.reshape(m2, m2)
    lap = (
        grid[1:-1, :-2] + grid[1:-1, 2:] + grid[:-2, 1:-1] + grid[2:, 1:-1]
        - 4.0 * grid[1:-1, 1:-1]
    )  # fmt: skip
    delta.reshape(m2, m2)[1:-1, 1:-1] = grid_dot[1:-1, 1:-1] - lap * coeff
    return delta


def heat_roots(t, u, udot):
    """Root functions of the heat problem: `max(u) - 0.1` and `max(u) - 0.01`."""
    umax = u.max()
    return np.array([umax - 0.1, umax - 0.01])


def heat_user_preconditioner():
    """Diagonal preconditioner of the heat problem, as `(setup, solve)`.

    The diagonal of the iteration matrix is `cj + 4/dx^2` at the interior points, 1 on the
    boundary.
    """
    m2 = HEAT_M + 2
    coeff = (HEAT_M + 1) ** 2
    interior = np.zeros((m2, m2), dtype=bool)
    interior[1:-1, 1:-1] = True
    interior = interior.ravel()
    state = {"diag": np.ones(HEAT_NEQ)}

    def setup(t, u, udot, savr, rwt, h, cj):
        state["diag"] = np.where(interior, cj + 4.0 * coeff, 1.0)

    def solve(t, u, udot, savr, rwt, cj, epslin, b):
        return b / state["diag"]

    return setup, solve


# --- A linear problem with a banded matrix ---


def banded_matrix(n: int, ml: int, mu: int) -> NDArray:
    """Return a stable banded matrix with `ml` sub- and `mu` super-diagonals."""
    rng = np.random.default_rng(1)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(max(0, i - ml), min(n, i + mu + 1)):
            matrix[i, j] = rng.uniform(-0.5, 0.5)
    matrix[np.diag_indices(n)] = -2.0
    return matrix


def to_ab(matrix: NDArray, ml: int, mu: int) -> NDArray:
    """Return a banded matrix in the "ab" format of `scipy.linalg.solve_banded`."""
    n = matrix.shape[0]
    ab = np.zeros((ml + mu + 1, n))
    for i in range(n):
        for j in range(max(0, i - ml), min(n, i + mu + 1)):
            ab[mu + i - j, j] = matrix[i, j]
    return ab
