"""Python bindings for DASKR, a solver of differential-algebraic equations
`G(t, y, y') = 0`.
"""

import importlib.metadata

from daskr._codes import IllegalReason, Status
from daskr._errors import (
    DaskrError,
    IllegalInputError,
    IntegrationError,
    RecoverableError,
    ToleranceWarning,
)
from daskr._native import library_version
from daskr._options import (
    Banded,
    BandedPreconditioner,
    Dense,
    ILUPreconditioner,
    InitialConditionOptions,
    Krylov,
    UserPreconditioner,
)
from daskr._solve import Result, solve_dae
from daskr._solver import DAESolver, Output, Statistics

__all__ = [
    "Banded",
    "BandedPreconditioner",
    "DAESolver",
    "DaskrError",
    "Dense",
    "ILUPreconditioner",
    "IllegalInputError",
    "IllegalReason",
    "InitialConditionOptions",
    "IntegrationError",
    "Krylov",
    "Output",
    "RecoverableError",
    "Result",
    "Statistics",
    "Status",
    "ToleranceWarning",
    "UserPreconditioner",
    "__version__",
    "library_version",
    "solve_dae",
]

__version__ = importlib.metadata.version("daskr")
"""Version of the installed package."""
