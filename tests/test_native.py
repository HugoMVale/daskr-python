"""Tests of the `ctypes` mirror of the C API, with no Python layer on top."""

import ctypes
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from daskr import IllegalReason, Status, _native
from daskr._codes import _ILUMethod, _InitialConditions

lib = _native.load_library()

HEADER = (
    Path(__file__).parents[1]
    / "subprojects" / "daskr" / "c" / "include" / "daskr" / "daskr.h"
)  # fmt: skip
needs_header = pytest.mark.skipif(
    not HEADER.is_file(), reason="the source of daskr is not available"
)

# C name -> (class, size, offsets of the members), of a C compiler on a 64-bit platform
STRUCTURES = {
    "daskr_config": (
        _native.Config,
        128,
        [0, 8, 16, 24, 32, 40, 48, 52, 56, 64, 72, 80, 88, 92, 96, 100, 104, 112, 120],
    ),
    "daskr_krylov_options": (_native.KrylovOptions, 32, [0, 8, 12, 16, 24]),
    "daskr_ilu_options": (
        _native.ILUOptions,
        64,
        [0, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56],
    ),
    "daskr_statistics": (
        _native.Statistics,
        120,
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 116],
    ),
    "daskr_newton_system": (
        _native.NewtonSystem,
        96,
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 84, 88],
    ),
    "daskr_user_preconditioner_functions": (
        _native.PreconditionerFunctions,
        40,
        [0, 8, 16, 24, 32],
    ),
}

# The functions of `daskr.h` that the package does not use
UNUSED_FUNCTIONS = {
    "daskr_user_dense_solver",
    "daskr_user_banded_solver",
    "daskr_user_sparse_solver",
    "daskr_user_solver",
    "daskr_eval_residual",
}


def member_names(structure):
    """Return the names of the members of a `ctypes` structure."""
    return [field[0] for field in structure._fields_]


def test_abi_version():
    """Check that the library has the expected ABI version."""
    assert lib.daskr_abi_version() == _native.ABI_VERSION == 3


def test_abi_mismatch_is_rejected(monkeypatch):
    """Check that a library with another ABI version is not used."""
    monkeypatch.setattr(_native, "ABI_VERSION", -1)
    with pytest.raises(ImportError, match="ABI version"):
        _native.load_library.__wrapped__()


def test_all_functions_declared():
    """Check that every declared function exists in the library."""
    for name in _native._SIGNATURES:
        assert getattr(lib, name).argtypes is not None


# --- layout of the structures ---


@pytest.mark.parametrize("name", STRUCTURES)
def test_structure_layout(name):
    """Check the size and the offsets against the values of a C compiler."""
    structure, size, offsets = STRUCTURES[name]
    assert ctypes.sizeof(ctypes.c_void_p) == 8, "the expected values are for 64 bits"
    assert ctypes.sizeof(structure) == size
    assert [getattr(structure, m).offset for m in member_names(structure)] == offsets


@needs_header
def test_structure_layout_with_the_c_compiler(tmp_path):
    """Check the layout against the header itself, with a C compiler, if there is one."""
    compiler = next(filter(None, map(shutil.which, ("cc", "gcc", "clang"))), None)
    if compiler is None:
        pytest.skip("no C compiler")
    lines = []
    for name, (structure, _, _) in STRUCTURES.items():
        lines += [
            f'printf("%d ", (int)offsetof({name}, {m}));' for m in member_names(structure)
        ]
        lines.append(f'printf("%d\\n", (int)sizeof({name}));')
    source, program = tmp_path / "layout.c", tmp_path / "layout.exe"
    source.write_text(
        "#include <stdio.h>\n#include <stddef.h>\n#include <daskr/daskr.h>\n"
        "int main(void) {\n" + "\n".join(lines) + "\nreturn 0; }\n"
    )
    include = f"-I{HEADER.parents[1]}"
    subprocess.run([compiler, include, str(source), "-o", str(program)], check=True)
    output = subprocess.run([str(program)], check=True, capture_output=True, text=True)
    for line, (_, size, offsets) in zip(
        output.stdout.splitlines(), STRUCTURES.values(), strict=True
    ):
        assert [int(k) for k in line.split()] == [*offsets, size]


@needs_header
def test_declarations_match_the_header():
    """Check the members, the functions, the codes and the constants of the header."""
    header = re.sub(r"/\*.*?\*/", "", HEADER.read_text(encoding="utf-8"), flags=re.S)
    # members, in the order of the header
    for name, (structure, _, _) in STRUCTURES.items():
        body = re.search(r"typedef struct \{([^}]*)\} " + name + ";", header)
        assert body is not None
        members = [
            re.search(r"\(\*(\w+)\)|(\w+)$", declaration.strip())
            for declaration in body[1].split(";")
            if declaration.strip()
        ]
        assert [m and (m[1] or m[2]) for m in members] == member_names(structure)
    # functions and the number of their arguments
    functions = dict(re.findall(r"DASKR_EXTERN [^;(]*?(\w+)\(([^;]*)\);", header))
    assert set(functions) == set(_native._SIGNATURES) | UNUSED_FUNCTIONS
    for name, (_, argtypes) in _native._SIGNATURES.items():
        arguments = functions[name]
        count = 0 if arguments == "void" else arguments.count(",") + 1
        assert len(argtypes) == count, name
    # constants and codes
    assert f"#define DASKR_ABI_VERSION {_native.ABI_VERSION}\n" in header
    assert f"#define DASKR_MESSAGE_LEN {_native.MESSAGE_LEN}\n" in header
    for enum_name, prefix, enum in (
        ("daskr_status_code", "DASKR_", Status),
        ("daskr_illegal_reason", "DASKR_ILLEGAL_", IllegalReason),
        ("daskr_initial_conditions", "DASKR_IC_", _InitialConditions),
        ("daskr_ilu_method", "DASKR_ILU_", _ILUMethod),
    ):
        body = re.search(rf"enum {enum_name} \{{([^}}]*)\}}", header)
        assert body is not None
        values = {k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+)", body[1])}
        assert values == {prefix + code.name: code.value for code in enum}


def filled_by(structure, function, *args):
    """Return the structure that a `*_defaults` function fills, inside a larger buffer.

    Checks that the function writes to the last member, and nothing after it.
    """
    size, pad, sentinel = ctypes.sizeof(structure), 64, 0x5A
    buffer = (ctypes.c_ubyte * (size + pad))(*([sentinel] * (size + pad)))
    result = structure.from_buffer(buffer)
    function(ctypes.byref(result), *args)
    assert all(b == sentinel for b in buffer[size:])
    last = getattr(structure, member_names(structure)[-1])
    assert all(b != sentinel for b in buffer[last.offset : last.offset + last.size])
    return result


def test_config_defaults():
    """Check the documented defaults of `daskr_config`."""
    size = ctypes.sizeof(_native.Config)
    config = filled_by(_native.Config, lib.daskr_config_defaults, size)
    assert config.size == size
    assert (config.ntol, config.max_order, config.max_steps) == (0, 5, 500)
    assert config.initial_line_search == 1
    assert config.initial_conditions == _InitialConditions.NONE
    for name in ("rtol", "atol", "constraints", "algebraic"):
        assert not getattr(config, name)
    for name in (
        "hmax", "h0", "nonnegative", "exclude_algebraic", "initial_max_iterations",
        "initial_max_jacobians", "initial_max_h", "initial_newton_factor",
        "initial_step_tolerance",
    ):  # fmt: skip
        assert getattr(config, name) == 0


def test_krylov_defaults():
    """Check the documented defaults of `daskr_krylov_options`."""
    size = ctypes.sizeof(_native.KrylovOptions)
    options = filled_by(_native.KrylovOptions, lib.daskr_krylov_options_defaults, size)
    assert options.size == size
    assert (options.max_dimension, options.orthogonalization) == (0, 0)
    assert (options.max_restarts, options.tolerance) == (5, 0.05)


def test_ilu_defaults():
    """Check the documented defaults of `daskr_ilu_options`."""
    size = ctypes.sizeof(_native.ILUOptions)
    options = filled_by(_native.ILUOptions, lib.daskr_ilu_options_defaults, size)
    assert options.size == size
    assert options.method == _ILUMethod.ILUT
    assert (options.lfil, options.tolilut, options.row_norm) == (0, 0.001, 1)
    for name in ("ml", "mu", "lenpfac", "lenplufac"):  # required options
        assert getattr(options, name) == 0


# --- codes ---


@pytest.mark.parametrize("status", list(Status))
def test_status_string(status):
    """Check that every `Status` member has the name of the C constant."""
    assert lib.daskr_status_string(int(status)) == f"DASKR_{status.name}".encode()


def test_status_string_unknown():
    """Check the text for a value that is not a code."""
    assert lib.daskr_status_string(12345) == b"unknown"


def test_illegal_reason():
    """Check that an illegal input reports its reason, as an `IllegalReason`."""
    s = lib.daskr_create()
    config = _native.Config()
    lib.daskr_config_defaults(ctypes.byref(config), ctypes.sizeof(config))
    assert lib.daskr_status_detail(s) == IllegalReason.NONE
    # tolerances missing
    res = _native.RES_FN(lambda *args: 0)
    code = lib.daskr_initialize(
        s, res, 1, ctypes.byref(config), _native.ROOTS_FN(), 0, None, None
    )
    assert code == Status.ILLEGAL_INPUT
    assert lib.daskr_status_detail(s) == IllegalReason.NULL_POINTER
    assert 0 < len(lib.daskr_message(s)) <= _native.MESSAGE_LEN
    lib.daskr_destroy(s)


def test_minimal_program():
    """Run the minimal program of `c/README.md`: y' = -y, y(1) = exp(-1)."""

    @_native.RES_FN
    def res(neq, t, y, ydot, cj, delta, data):
        delta[0] = ydot[0] + y[0]
        return 0

    rtol, atol = ctypes.c_double(1e-8), ctypes.c_double(1e-10)
    y = (ctypes.c_double * 1)(1.0)
    ydot = (ctypes.c_double * 1)(-1.0)
    t = ctypes.c_double()

    config = _native.Config()
    lib.daskr_config_defaults(ctypes.byref(config), ctypes.sizeof(config))
    config.ntol = 1
    config.rtol = ctypes.pointer(rtol)
    config.atol = ctypes.pointer(atol)

    s = lib.daskr_create()
    assert s
    try:
        code = lib.daskr_initialize(
            s, res, 1, ctypes.byref(config), _native.ROOTS_FN(), 0, None, None
        )
        assert code == Status.SUCCESS, lib.daskr_message(s)
        assert lib.daskr_start(s, 0.0, y, ydot) == Status.SUCCESS
        code = lib.daskr_solve(s, 1.0, None, ctypes.byref(t), y, ydot, None)
        assert code == Status.TOUT_REACHED, lib.daskr_message(s)
        assert t.value == pytest.approx(1.0)
        assert y[0] == pytest.approx(math.exp(-1.0), abs=1e-6)

        stats = _native.Statistics()
        code = lib.daskr_get_statistics(s, ctypes.byref(stats), ctypes.sizeof(stats))
        assert code == Status.SUCCESS
        assert stats.nst > 0
        assert stats.nre >= stats.nst
        assert stats.order_last >= 1
        assert stats.tn >= 1.0 - 1e-12
    finally:
        lib.daskr_destroy(s)
