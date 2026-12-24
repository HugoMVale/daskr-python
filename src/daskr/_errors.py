"""Exceptions and warnings of the package."""

from daskr._codes import IllegalReason, Status


class DaskrError(Exception):
    """Base class of the errors reported by the daskr library.

    Parameters
    ----------
    message : str
        Description of the error (`daskr_message`).
    status : Status
        Status code returned by the library.

    Attributes
    ----------
    message : str
        Description of the error (`daskr_message`).
    status : Status
        Status code returned by the library.
    """

    def __init__(self, message: str, status: Status) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


class IllegalInputError(DaskrError, ValueError):
    """The library found an illegal input (`status` is `Status.ILLEGAL_INPUT`).

    Parameters
    ----------
    message : str
        Description of the error (`daskr_message`).
    status : Status
        Status code returned by the library.
    reason : IllegalReason
        Reason of the illegal input.

    Attributes
    ----------
    reason : IllegalReason
        Reason of the illegal input.
    """

    def __init__(
        self,
        message: str,
        status: Status = Status.ILLEGAL_INPUT,
        reason: IllegalReason = IllegalReason.NONE,
    ) -> None:
        super().__init__(message, status)
        self.reason = reason


class IntegrationError(DaskrError, RuntimeError):
    """The integration failed and cannot be continued; restart it with `restart`.

    Parameters
    ----------
    message : str
        Description of the error (`daskr_message`).
    status : Status
        Status code returned by the library (a negative one).
    t : float
        Point where the integration stopped.

    Attributes
    ----------
    t : float
        Point where the integration stopped.
    """

    def __init__(self, message: str, status: Status, t: float) -> None:
        super().__init__(message, status)
        self.t = t


class RecoverableError(Exception):
    """To be raised by a callback to signal a recoverable failure.

    The solver then retries with a smaller step (for example, `y` is outside the domain
    of the residual). After repeated failures it gives up with an `IntegrationError`
    whose `__cause__` is the last `RecoverableError` of the call. Raised in `roots`, which
    cannot retry, it is treated as any other exception.
    """


class ToleranceWarning(UserWarning):
    """The tolerances are too small for the machine precision and were increased."""
