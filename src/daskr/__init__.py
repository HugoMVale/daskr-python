"""Python bindings for DASKR, a solver of differential-algebraic equations
`G(t, y, y') = 0`.
"""

import importlib.metadata

from daskr._codes import IllegalReason, Status

__all__ = ["IllegalReason", "Status", "__version__"]

__version__ = importlib.metadata.version("daskr")
"""Version of the installed package."""
