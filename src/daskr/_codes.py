"""Integer codes of the C API (`daskr_status_code`, `daskr_illegal_reason`, ...)."""

import enum


class Status(enum.IntEnum):
    """Status codes of the solver (`daskr_status_code`; those of `idid` of DASKR).

    A negative value is an error, except `TOO_MANY_STEPS` and `TOO_MUCH_ACCURACY`, after
    which the integration can be continued. After any other failure of the integration,
    `DAESolver.restart` is needed.
    """

    SUCCESS = 0
    STEP_TAKEN = 1
    TSTOP_REACHED = 2
    TOUT_REACHED = 3
    INITIAL_CONDITIONS = 4
    ROOT_FOUND = 5
    TOO_MANY_STEPS = -1
    TOO_MUCH_ACCURACY = -2
    ZERO_WEIGHT = -3
    PRECONDITIONER_FAILED = -5
    ERROR_TEST_FAILED = -6
    CONVERGENCE_FAILED = -7
    SINGULAR_MATRIX = -8
    CONVERGENCE_AND_ERROR_TEST_FAILED = -9
    CALLBACK_RECOVERABLE = -10
    CALLBACK_STOP = -11
    INITIAL_CONDITIONS_FAILED = -12
    PSOLVE_FAILED = -13
    KRYLOV_FAILED = -14
    PRECONDITIONER_SPACE = -16
    ROOTS_FAILED = -17
    ILLEGAL_INPUT = -33
    OUT_OF_MEMORY = -20


class IllegalReason(enum.IntEnum):
    """Reasons of `Status.ILLEGAL_INPUT` (`daskr_illegal_reason`)."""

    NONE = 0
    NEQ = 2
    MAX_ORDER = 3
    RTOL = 6
    ATOL = 7
    TOL_ZERO = 8
    TSTOP_BEHIND_TOUT = 9
    HMAX = 10
    TOUT_BEHIND_T = 11
    H0 = 12
    WEIGHT = 13
    TOUT_TOO_CLOSE = 14
    TSTOP_BEHIND_T = 15
    ML = 17
    MU = 18
    TOUT_EQUAL_T = 19
    KRYLOV_MAX_DIMENSION = 20
    KRYLOV_ORTHOGONALIZATION = 21
    KRYLOV_MAX_RESTARTS = 22
    KRYLOV_TOLERANCE = 23
    ALGEBRAIC = 24
    IC_CONTROLS = 25
    CONSTRAINTS = 26
    Y_CONSTRAINTS = 27
    NROOTS = 30
    ROOTS_TOO_CLOSE = 31
    NOT_INITIALIZED = 40
    NOT_STARTED = 41
    CALLBACK = 42
    SIZE = 43
    OPTION = 44
    IC_AFTER_STEP = 45
    LINEAR_SOLVER = 46
    AFTER_FAILURE = 48
    NOT_FINITE = 49
    NULL_HANDLE = 50
    NULL_POINTER = 51
    REENTRANT_CALL = 52
    PRECONDITIONER = 53
    ORDER_CHANGE = 54


class _InitialConditions(enum.IntEnum):
    """`daskr_initial_conditions`."""

    NONE = 0
    ALGEBRAIC = 1
    Y = 2


class _ILUMethod(enum.IntEnum):
    """`daskr_ilu_method`."""

    ILUT = 1
    ILUTP = 2
