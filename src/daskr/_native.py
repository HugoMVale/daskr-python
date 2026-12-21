"""Loading of the bundled daskr shared library and `ctypes` mirror of `daskr.h`.

This is the only module that knows the C API. Names of structure members are those of
the header.
"""

import ctypes
import functools
import importlib.resources
import os
import shutil
import sys
from ctypes import POINTER, c_char_p, c_double, c_int, c_void_p
from pathlib import Path

ABI_VERSION = 1
"""Version of the C ABI mirrored by the `ctypes` declarations of this package."""

MESSAGE_LEN = 160
"""`DASKR_MESSAGE_LEN`: maximum length of `daskr_message`."""

# --- callbacks ---

_dbl_p = POINTER(c_double)

RES_FN = ctypes.CFUNCTYPE(
    c_int, c_int, c_double, _dbl_p, _dbl_p, c_double, _dbl_p, c_void_p
)
"""`int res(neq, t, y, ydot, cj, delta, data)`."""

JAC_FN = ctypes.CFUNCTYPE(
    c_int, c_int, c_double, _dbl_p, _dbl_p, c_double, c_int, _dbl_p, c_void_p
)
"""`int jac(neq, t, y, ydot, cj, ldpd, pd, data)`."""

PSETUP_FN = ctypes.CFUNCTYPE(
    c_int, c_int, c_double, _dbl_p, _dbl_p, _dbl_p, _dbl_p, c_double, c_double, c_void_p
)
"""`int psetup(neq, t, y, ydot, savr, rwt, h, cj, data)`."""

PSOLVE_FN = ctypes.CFUNCTYPE(
    c_int, c_int, c_double, _dbl_p, _dbl_p, _dbl_p, _dbl_p, c_double, c_double, _dbl_p,
    c_void_p,
)  # fmt: skip
"""`int psolve(neq, t, y, ydot, savr, rwt, cj, epslin, b, data)`."""

ROOTS_FN = ctypes.CFUNCTYPE(
    None, c_int, c_double, _dbl_p, _dbl_p, c_int, _dbl_p, c_void_p
)
"""`void roots(neq, t, y, ydot, nroots, rval, data)`."""


# --- structures ---


class Callbacks(ctypes.Structure):
    """`daskr_callbacks`."""

    _fields_ = [
        ("res", RES_FN),
        ("jac", JAC_FN),
        ("psetup", PSETUP_FN),
        ("psolve", PSOLVE_FN),
        ("roots", ROOTS_FN),
    ]


class Config(ctypes.Structure):
    """`daskr_config`."""

    _fields_ = [
        ("ntol", c_int),
        ("rtol", _dbl_p),
        ("atol", _dbl_p),
        ("linear_solver", c_int),
        ("ml", c_int),
        ("mu", c_int),
        ("hmax", c_double),
        ("h0", c_double),
        ("max_order", c_int),
        ("max_steps", c_int),
        ("nonnegative", c_int),
        ("constraints", POINTER(c_int)),
        ("initial_conditions", c_int),
        ("algebraic", POINTER(c_int)),
        ("exclude_algebraic", c_int),
        ("initial_max_iterations", c_int),
        ("initial_max_jacobians", c_int),
        ("initial_max_h", c_int),
        ("initial_line_search", c_int),
        ("initial_newton_factor", c_double),
        ("initial_step_tolerance", c_double),
        ("krylov_max_dimension", c_int),
        ("krylov_orthogonalization", c_int),
        ("krylov_max_restarts", c_int),
        ("krylov_tolerance", c_double),
        ("preconditioner", c_int),
        ("precond_ml", c_int),
        ("precond_mu", c_int),
        ("ilu_method", c_int),
        ("ilu_lenpfac", c_int),
        ("ilu_lenplufac", c_int),
        ("ilu_lfil", c_int),
        ("ilu_reorder", c_int),
        ("ilu_row_norm", c_int),
        ("ilu_norm_type", c_int),
        ("ilu_scale_columns", c_int),
        ("ilu_tolilut", c_double),
        ("ilu_permtol", c_double),
    ]


class Statistics(ctypes.Structure):
    """`daskr_statistics`."""

    _fields_ = [
        ("nst", c_int),
        ("nre", c_int),
        ("nje", c_int),
        ("netf", c_int),
        ("ncfn", c_int),
        ("ncfl", c_int),
        ("nni", c_int),
        ("nli", c_int),
        ("nps", c_int),
        ("nrte", c_int),
        ("nre_precond", c_int),
        ("h_last", c_double),
        ("h_next", c_double),
        ("tn", c_double),
        ("order_last", c_int),
        ("order_next", c_int),
    ]


# --- library ---

_int_p = POINTER(c_int)
_solver_p = c_void_p  # `daskr_solver *`, opaque

# name -> (restype, argtypes); the 16 functions of `daskr.h`
_SIGNATURES: dict[str, tuple[object, list[object]]] = {
    "daskr_abi_version": (c_int, []),
    "daskr_create": (_solver_p, []),
    "daskr_destroy": (None, [_solver_p]),
    "daskr_config_defaults": (None, [POINTER(Config)]),
    "daskr_initialize": (
        c_int,
        [_solver_p, c_int, c_int, POINTER(Callbacks), c_void_p, POINTER(Config)],
    ),
    "daskr_start": (c_int, [_solver_p, c_double, _dbl_p, _dbl_p]),
    "daskr_correct_initial": (c_int, [_solver_p, c_double, _dbl_p, _dbl_p, _dbl_p]),
    "daskr_solve": (
        c_int,
        [_solver_p, c_double, _dbl_p, _dbl_p, _dbl_p, _dbl_p, _int_p],
    ),
    "daskr_step": (
        c_int,
        [_solver_p, c_double, _dbl_p, _dbl_p, _dbl_p, _dbl_p, _int_p],
    ),
    "daskr_set_max_step": (c_int, [_solver_p, c_double]),
    "daskr_set_max_order": (c_int, [_solver_p, c_int]),
    "daskr_get_statistics": (c_int, [_solver_p, POINTER(Statistics)]),
    "daskr_get_tolerances": (c_int, [_solver_p, _dbl_p, _dbl_p]),
    "daskr_status_detail": (c_int, [_solver_p]),
    "daskr_message": (c_char_p, [_solver_p]),
    "daskr_status_string": (c_char_p, [c_int]),
}


def _library_name() -> str:
    if sys.platform == "win32":
        return "daskr.dll"
    if sys.platform == "darwin":
        return "libdaskr.dylib"
    return "libdaskr.so"


def _open_library(path: Path) -> ctypes.CDLL:
    # In a development build on Windows, the Fortran runtime DLLs are next to the compiler
    if sys.platform == "win32":
        compiler = shutil.which("gfortran")
        if compiler is not None:
            with os.add_dll_directory(str(Path(compiler).parent)):
                return ctypes.CDLL(str(path))
    return ctypes.CDLL(str(path))


@functools.cache
def load_library() -> ctypes.CDLL:
    """Load the daskr shared library, check its ABI version and declare its functions.

    Returns
    -------
    ctypes.CDLL
        The library, with `argtypes` and `restype` set for every function of `daskr.h`.
        It is loaded only once per process.

    Raises
    ------
    ImportError
        If the library implements a different C ABI than the one this package expects.
    """
    # `importlib.resources` also resolves files of editable installs
    resource = importlib.resources.files("daskr") / _library_name()
    with importlib.resources.as_file(resource) as path:
        library = _open_library(path)

    # The version is checked before anything else is declared or called
    library.daskr_abi_version.argtypes = []
    library.daskr_abi_version.restype = c_int
    version = library.daskr_abi_version()
    if version != ABI_VERSION:
        raise ImportError(
            f"The daskr library has ABI version {version}, but this package requires "
            f"version {ABI_VERSION}."
        )

    for name, (restype, argtypes) in _SIGNATURES.items():
        function = getattr(library, name)
        function.restype = restype
        function.argtypes = argtypes
    return library
