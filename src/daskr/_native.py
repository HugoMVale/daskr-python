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
from ctypes import POINTER, c_char_p, c_double, c_int, c_int64, c_size_t, c_void_p
from pathlib import Path

ABI_VERSION = 3
"""Version of the C ABI mirrored by the `ctypes` declarations of this package."""

MESSAGE_LEN = 160
"""`DASKR_MESSAGE_LEN`: maximum length of `daskr_message`."""

# --- structures of the options and results ---

_dbl_p = POINTER(c_double)
_int_p = POINTER(c_int)


class Config(ctypes.Structure):
    """`daskr_config`."""

    _fields_ = [
        ("size", c_size_t),
        ("ntol", c_int),
        ("rtol", _dbl_p),
        ("atol", _dbl_p),
        ("hmax", c_double),
        ("h0", c_double),
        ("max_order", c_int),
        ("max_steps", c_int),
        ("nonnegative", c_int),
        ("constraints", _int_p),
        ("initial_conditions", c_int),
        ("algebraic", _int_p),
        ("exclude_algebraic", c_int),
        ("initial_max_iterations", c_int),
        ("initial_max_jacobians", c_int),
        ("initial_max_h", c_int),
        ("initial_line_search", c_int),
        ("initial_newton_factor", c_double),
        ("initial_step_tolerance", c_double),
    ]


class KrylovOptions(ctypes.Structure):
    """`daskr_krylov_options`."""

    _fields_ = [
        ("size", c_size_t),
        ("max_dimension", c_int),
        ("orthogonalization", c_int),
        ("max_restarts", c_int),
        ("tolerance", c_double),
    ]


class ILUOptions(ctypes.Structure):
    """`daskr_ilu_options`."""

    _fields_ = [
        ("size", c_size_t),
        ("ml", c_int),
        ("mu", c_int),
        ("lenpfac", c_int),
        ("lenplufac", c_int),
        ("method", c_int),
        ("lfil", c_int),
        ("reorder", c_int),
        ("row_norm", c_int),
        ("norm_type", c_int),
        ("scale_columns", c_int),
        ("tolilut", c_double),
        ("permtol", c_double),
    ]


class Statistics(ctypes.Structure):
    """`daskr_statistics`."""

    _fields_ = [
        ("nst", c_int64),
        ("nre", c_int64),
        ("nje", c_int64),
        ("netf", c_int64),
        ("ncfn", c_int64),
        ("ncfl", c_int64),
        ("nni", c_int64),
        ("nli", c_int64),
        ("nps", c_int64),
        ("nrte", c_int64),
        ("nre_precond", c_int64),
        ("h_last", c_double),
        ("h_next", c_double),
        ("tn", c_double),
        ("order_last", c_int),
        ("order_next", c_int),
    ]


class NewtonSystem(ctypes.Structure):
    """`daskr_newton_system`: what the functions of a preconditioner receive."""

    _fields_ = [
        ("neq", c_int),
        ("t", c_double),
        ("cj", c_double),
        ("h", c_double),
        ("tolerance", c_double),
        ("y", _dbl_p),
        ("ydot", _dbl_p),
        ("residual", _dbl_p),
        ("weights", _dbl_p),
        ("data", c_void_p),
        ("iterations", c_int),
        ("preconditioner_solves", c_int),
        ("internal", c_void_p),
    ]


# --- callbacks ---

# An instance without argument, such as `JAC_FN()`, is a NULL pointer.

RES_FN = ctypes.CFUNCTYPE(
    c_int, c_int, c_double, _dbl_p, _dbl_p, c_double, _dbl_p, c_void_p
)
"""`int res(neq, t, y, ydot, cj, delta, data)`."""

JAC_FN = ctypes.CFUNCTYPE(
    c_int, c_int, c_double, _dbl_p, _dbl_p, c_double, c_int, _dbl_p, c_void_p
)
"""`int jac(neq, t, y, ydot, cj, ldpd, pd, data)`."""

ROOTS_FN = ctypes.CFUNCTYPE(
    c_int, c_int, c_double, _dbl_p, _dbl_p, c_int, _dbl_p, c_void_p
)
"""`int roots(neq, t, y, ydot, nroots, rval, data)`."""

INITIALIZE_FN = ctypes.CFUNCTYPE(c_int, c_int, c_void_p, POINTER(c_void_p))
"""`int initialize(neq, data, memory)` of a preconditioner."""

SETUP_FN = ctypes.CFUNCTYPE(c_int, POINTER(NewtonSystem), c_void_p)
"""`int setup(system, memory)` of a preconditioner."""

SOLVE_FN = ctypes.CFUNCTYPE(c_int, POINTER(NewtonSystem), _dbl_p, c_void_p)
"""`int solve(system, b, memory)` of a preconditioner."""

DESTROY_FN = ctypes.CFUNCTYPE(None, c_void_p)
"""`void destroy(memory)` of a preconditioner."""


class PreconditionerFunctions(ctypes.Structure):
    """`daskr_user_preconditioner_functions`; `size` must be the size of the structure."""

    _fields_ = [
        ("size", c_size_t),
        ("initialize", INITIALIZE_FN),
        ("setup", SETUP_FN),
        ("solve", SOLVE_FN),
        ("destroy", DESTROY_FN),
    ]


# --- library ---

# Opaque pointers
_solver_p = c_void_p  # `daskr_solver *`
_linear_solver_p = c_void_p  # `daskr_linear_solver *`
_preconditioner_p = c_void_p  # `daskr_preconditioner *`

# name -> (restype, argtypes): the functions of `daskr.h` that the package uses
_SIGNATURES: dict[str, tuple[object, list[object]]] = {
    "daskr_abi_version": (c_int, []),
    "daskr_version": (c_char_p, []),
    "daskr_create": (_solver_p, []),
    "daskr_destroy": (None, [_solver_p]),
    "daskr_config_defaults": (None, [POINTER(Config), c_size_t]),
    "daskr_dense_solver": (_linear_solver_p, [JAC_FN]),
    "daskr_banded_solver": (_linear_solver_p, [c_int, c_int, JAC_FN]),
    "daskr_krylov_solver": (
        _linear_solver_p,
        [_preconditioner_p, POINTER(KrylovOptions)],
    ),
    "daskr_linear_solver_destroy": (None, [_linear_solver_p]),
    "daskr_krylov_options_defaults": (None, [POINTER(KrylovOptions), c_size_t]),
    "daskr_user_preconditioner": (
        _preconditioner_p,
        [POINTER(PreconditionerFunctions), c_void_p],
    ),
    "daskr_banded_preconditioner": (_preconditioner_p, [c_int, c_int]),
    "daskr_ilu_preconditioner": (_preconditioner_p, [POINTER(ILUOptions)]),
    "daskr_preconditioner_destroy": (None, [_preconditioner_p]),
    "daskr_ilu_options_defaults": (None, [POINTER(ILUOptions), c_size_t]),
    "daskr_initialize": (
        c_int,
        [
            _solver_p,
            RES_FN,
            c_int,
            POINTER(Config),
            ROOTS_FN,
            c_int,
            _linear_solver_p,
            c_void_p,
        ],
    ),  # fmt: skip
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
    "daskr_get_statistics": (c_int, [_solver_p, POINTER(Statistics), c_size_t]),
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
        The library, with `argtypes` and `restype` set for the functions that the
        package uses. It is loaded only once per process.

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


def library_version() -> str:
    """Return the version of the Fortran library daskr that the package contains.

    It can differ from `daskr.__version__`, the version of the Python package.

    Returns
    -------
    str
        The version, such as `"0.4.0"`.
    """
    return load_library().daskr_version().decode()
