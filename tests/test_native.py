"""Tests of the `ctypes` mirror of the C API, with no Python layer on top."""

import ctypes
import math

import pytest

from daskr import IllegalReason, Status, _native
from daskr._codes import _ILUMethod, _InitialConditions, _LinearSolver, _Preconditioner

lib = _native.load_library()


def test_abi_version():
    """Check that the library has the expected ABI version."""
    assert lib.daskr_abi_version() == _native.ABI_VERSION == 1


def test_abi_mismatch_is_rejected(monkeypatch):
    """Check that a library with another ABI version is not used."""
    monkeypatch.setattr(_native, "ABI_VERSION", -1)
    with pytest.raises(ImportError, match="ABI version"):
        _native.load_library.__wrapped__()


def test_all_functions_declared():
    """Check that every exported function has a declaration."""
    assert len(_native._SIGNATURES) == 16
    for name in _native._SIGNATURES:
        assert getattr(lib, name).argtypes is not None


def test_config_defaults_and_layout():
    """Check the layout of `daskr_config` against the documented defaults."""
    size = ctypes.sizeof(_native.Config)
    pad = 64
    sentinel = 0x5A
    buffer = (ctypes.c_ubyte * (size + pad))(*([sentinel] * (size + pad)))
    config = _native.Config.from_buffer(buffer)
    lib.daskr_config_defaults(ctypes.byref(config))

    # nothing written beyond the structure (so the size is not larger than the C one)
    assert all(b == sentinel for b in buffer[size:])
    # the last member is written too (so the Python layout is not shorter than the C one)
    last = _native.Config.ilu_permtol
    assert all(b != sentinel for b in buffer[last.offset : last.offset + last.size])
    # the last members would be misplaced if a field type or order were wrong
    assert config.max_order == 5
    assert config.max_steps == 500
    assert config.krylov_max_restarts == 5
    assert config.krylov_tolerance == pytest.approx(0.05)
    assert config.initial_line_search == 1
    assert config.ilu_method == _ILUMethod.ILUT
    assert config.ntol == 0
    assert not config.rtol and not config.atol and not config.constraints
    assert not config.algebraic
    assert config.linear_solver == _LinearSolver.DENSE
    assert config.initial_conditions == _InitialConditions.NONE
    assert config.preconditioner == _Preconditioner.USER
    for name in ("hmax", "h0", "initial_newton_factor", "initial_step_tolerance"):
        assert getattr(config, name) == 0.0
    for name in (
        "ml",
        "mu",
        "nonnegative",
        "exclude_algebraic",
        "precond_ml",
        "ilu_lfil",
    ):
        assert getattr(config, name) == 0


def test_structure_sizes():
    """Check the sizes of the structures against the C ABI (LP64/LLP64 alignment)."""
    ptr, dbl = ctypes.sizeof(ctypes.c_void_p), 8
    assert ctypes.sizeof(_native.Callbacks) == 5 * ptr
    # 16 members: 11 int, 3 double, 2 int
    assert ctypes.sizeof(_native.Statistics) == 11 * 4 + 4 + 3 * dbl + 2 * 4
    assert ctypes.sizeof(_native.Config) % 8 == 0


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
    lib.daskr_config_defaults(ctypes.byref(config))
    assert lib.daskr_status_detail(s) == IllegalReason.NONE
    # tolerances missing
    code = lib.daskr_initialize(s, 1, 0, None, None, ctypes.byref(config))
    assert code == Status.ILLEGAL_INPUT
    assert lib.daskr_status_detail(s) in set(IllegalReason)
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

    callbacks = _native.Callbacks(res=res)
    config = _native.Config()
    lib.daskr_config_defaults(ctypes.byref(config))
    config.ntol = 1
    config.rtol = ctypes.pointer(rtol)
    config.atol = ctypes.pointer(atol)

    s = lib.daskr_create()
    assert s
    try:
        code = lib.daskr_initialize(
            s, 1, 0, ctypes.byref(callbacks), None, ctypes.byref(config)
        )
        assert code == Status.SUCCESS, lib.daskr_message(s)
        assert lib.daskr_start(s, 0.0, y, ydot) == Status.SUCCESS
        code = lib.daskr_solve(s, 1.0, None, ctypes.byref(t), y, ydot, None)
        assert code == Status.TOUT_REACHED, lib.daskr_message(s)
        assert t.value == pytest.approx(1.0)
        assert y[0] == pytest.approx(math.exp(-1.0), abs=1e-6)

        stats = _native.Statistics()
        assert lib.daskr_get_statistics(s, ctypes.byref(stats)) == Status.SUCCESS
        assert stats.nst > 0
        assert stats.nre >= stats.nst
        assert stats.order_last >= 1
        assert stats.tn >= 1.0 - 1e-12
    finally:
        lib.daskr_destroy(s)
