"""Bridge between the Python functions of the user and the C callbacks of daskr."""

import ctypes
import signal
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from daskr import _native
from daskr._errors import RecoverableError


def _copy(pointer, size: int) -> NDArray[np.float64]:
    """Copy a C array, which is only valid during the callback.

    The user receives a copy and not a view because a view could be stored by the user
    and read after the library has released (or reused) the memory.
    """
    return np.ctypeslib.as_array(pointer, shape=(size,)).copy()


def _check(value: ArrayLike, shape: tuple[int, ...], source: str) -> NDArray[Any]:
    """Validate the value returned by a user function."""
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{source} an array of shape {shape}, but got {array.shape}.")
    if not np.can_cast(array.dtype, np.float64, casting="safe"):
        raise TypeError(f"{source} real values, but got dtype {array.dtype}.")
    return array


class Bridge:
    """The C callbacks of one solver, and the management of exceptions and interrupts.

    An exception must not cross the library, and `ctypes` would otherwise discard it and
    report success. A callback therefore stores the exception and returns a negative
    value, which stops the integration; `call` re-raises the exception once the library
    has returned. A `RecoverableError` is not stored: the callback returns 1 (retry).
    After an exception every callback returns -1 at once.

    Ctrl+C: during the library call, `SIGINT` only sets a flag, which the next callback
    sees (it returns -1); `call` then raises `KeyboardInterrupt`. Python code could not
    raise it itself, because `ctypes` would discard the exception of a callback, and
    because the handler can run between two statements of a callback. The interruption
    takes effect at the next callback, not within a long running user function.

    Instances hold the `ctypes` callback objects: they must live as long as the handle,
    because the library keeps only the function pointers.

    Attributes
    ----------
    res, jac, roots : ctypes function pointers
        The C callbacks; a NULL pointer for a function that is `None`.
    preconditioner : _native.PreconditionerFunctions or None
        The functions of the preconditioner; `None` without `psolve`.

    Parameters
    ----------
    neq, nroots : int
        Sizes of the problem.
    res, jac, psetup, psolve, roots : callable or None
        The user functions.
    band : tuple of int, optional
        `(ml, mu)` if the Jacobian is banded; `None` if it is dense.
    """

    def __init__(
        self,
        neq: int,
        nroots: int,
        res: Callable,
        jac: Callable | None = None,
        psetup: Callable | None = None,
        psolve: Callable | None = None,
        roots: Callable | None = None,
        band: tuple[int, int] | None = None,
    ) -> None:
        self._neq = neq
        self._nroots = nroots
        self._band = band
        self._res_fn = res
        self._jac_fn = jac
        self._psetup_fn = psetup
        self._psolve_fn = psolve
        self._roots_fn = roots
        self.error: BaseException | None = None
        self.recoverable: RecoverableError | None = None
        self.interrupted = False

        # The C objects, which must stay alive
        self.res = _native.RES_FN(self._res)
        self.jac = _native.JAC_FN(self._jac) if jac is not None else _native.JAC_FN()
        self.roots = (
            _native.ROOTS_FN(self._roots) if roots is not None else _native.ROOTS_FN()
        )
        self.preconditioner: _native.PreconditionerFunctions | None = None
        if psolve is not None:
            # No `initialize` and `destroy`: the memory belongs to the Python functions
            self._psolve_c = _native.SOLVE_FN(self._psolve)
            self._psetup_c = (
                _native.SETUP_FN(self._psetup)
                if psetup is not None
                else _native.SETUP_FN()
            )
            self.preconditioner = _native.PreconditionerFunctions(
                size=ctypes.sizeof(_native.PreconditionerFunctions),
                setup=self._psetup_c,
                solve=self._psolve_c,
            )

    # --- running a library call ---

    def call(self, function: Callable[..., int], *args: Any) -> int:
        """Call a function of the library, then raise the pending exception, if any."""
        self.error = None
        self.recoverable = None
        self.interrupted = False

        previous = signal.getsignal(signal.SIGINT)
        catch = (
            callable(previous) and threading.current_thread() is threading.main_thread()
        )
        if catch:
            signal.signal(signal.SIGINT, self._on_sigint)
        try:
            code = function(*args)
        finally:
            if catch:
                signal.signal(signal.SIGINT, previous)

        # The interrupt first: the error can be a consequence of it (a user function that
        # calls another solver, whose integration was stopped)
        error, self.error = self.error, None
        if self.interrupted:
            self.interrupted = False
            assert callable(previous)
            previous(signal.SIGINT, None)  # raises KeyboardInterrupt by default
        if error is not None:
            raise error
        return code

    def _on_sigint(self, signum: int, frame: Any) -> None:
        self.interrupted = True

    def _run(self, body: Callable[..., None], *args: Any, retry: bool = True) -> int:
        """Run the body of a callback; return the C status (`retry`: 1 is allowed)."""
        if self.error is not None or self.interrupted:
            return -1
        try:
            body(*args)
        except RecoverableError as error:
            if not retry:  # `roots`: the step is already accepted
                self.error = error
                return -1
            self.recoverable = error
            return 1
        except BaseException as error:  # also KeyboardInterrupt raised by user code
            self.error = error
            return -1
        return 0

    # --- callbacks: C signature -> body ---

    def _res(self, neq, t, y, ydot, cj, delta, _data) -> int:
        return self._run(self._res_body, t, y, ydot, delta)

    def _res_body(self, t, y, ydot, delta) -> None:
        n = self._neq
        value = self._res_fn(t, _copy(y, n), _copy(ydot, n))
        array = _check(value, (n,), "`res` must return")
        np.ctypeslib.as_array(delta, shape=(n,))[...] = array

    def _jac(self, neq, t, y, ydot, cj, ldpd, pd, _data) -> int:
        return self._run(self._jac_body, t, y, ydot, cj, ldpd, pd)

    def _jac_body(self, t, y, ydot, cj, ldpd, pd) -> None:
        n = self._neq
        function = self._jac_fn
        assert function is not None
        value = function(t, _copy(y, n), _copy(ydot, n), cj)
        # The C matrix is stored by columns: as a C array of shape (n, ldpd), its
        # transpose is the matrix of shape (ldpd, n)
        matrix = np.ctypeslib.as_array(pd, shape=(n, ldpd)).T
        if self._band is None:
            matrix[:, :] = _check(value, (n, n), "`jac` must return")
        else:
            ml, mu = self._band
            # The first ml rows of LINPACK storage are work space; the "ab" format is the
            # rest (the element a[i, j] is in row mu + i - j of "ab", and i - j + ml + mu
            # of LINPACK).
            matrix[ml:, :] = _check(value, (ml + mu + 1, n), "`jac` must return")

    def _psetup(self, system, _memory) -> int:
        return self._run(self._psetup_body, system.contents)

    def _psetup_body(self, system) -> None:
        function = self._psetup_fn
        assert function is not None
        function(system.t, *self._system_arrays(system), system.h, system.cj)

    def _psolve(self, system, b, _memory) -> int:
        return self._run(self._psolve_body, system.contents, b)

    def _psolve_body(self, system, b) -> None:
        n = self._neq
        function = self._psolve_fn
        assert function is not None
        value = function(
            system.t,
            *self._system_arrays(system),
            system.cj,
            system.tolerance,
            _copy(b, n),
        )
        array = _check(value, (n,), "`solve` must return")
        np.ctypeslib.as_array(b, shape=(n,))[...] = array

    def _system_arrays(self, system) -> tuple[NDArray[np.float64], ...]:
        """Copy `y`, `ydot`, `savr` and `rwt` of a `daskr_newton_system`."""
        n = self._neq
        return (
            _copy(system.y, n),
            _copy(system.ydot, n),
            _copy(system.residual, n),
            _copy(system.weights, n),
        )

    def _roots(self, neq, t, y, ydot, nroots, rval, _data) -> int:
        return self._run(self._roots_body, t, y, ydot, rval, retry=False)

    def _roots_body(self, t, y, ydot, rval) -> None:
        n, m = self._neq, self._nroots
        function = self._roots_fn
        assert function is not None
        value = function(t, _copy(y, n), _copy(ydot, n))
        array = _check(value, (m,), "`roots` must return")
        np.ctypeslib.as_array(rval, shape=(m,))[...] = array
