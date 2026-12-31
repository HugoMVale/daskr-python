"""Tests of the package metadata."""

import doctest
import importlib.metadata
import importlib.resources
import re
from pathlib import Path

import daskr
from daskr import _solve, _solver


def test_version():
    """Check that the package version is available."""
    assert daskr.__version__


def test_library_version():
    """Check the version of the library against the header that it was built from."""
    version = daskr.library_version()
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    header = (
        Path(__file__).parents[1]
        / "subprojects" / "daskr" / "c" / "include" / "daskr" / "daskr.h"
    )  # fmt: skip
    if header.is_file():
        text = header.read_text(encoding="utf-8")
        assert f'#define DASKR_VERSION "{version}"' in text


def test_public_names():
    """Check that all names in `__all__` exist."""
    assert all(hasattr(daskr, name) for name in daskr.__all__)


def test_package_is_typed():
    """Check that the package ships the PEP 561 marker."""
    assert (importlib.resources.files("daskr") / "py.typed").is_file()


def test_licenses_are_bundled():
    """Check that the licenses of the bundled code are installed with the package."""
    files = importlib.resources.files("daskr")
    text = (files / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text
    text = (files / "LICENSE-DASKR").read_text(encoding="utf-8")
    assert "University of California" in text
    text = (files / "LICENSE-SPARSKIT").read_text(encoding="utf-8")
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in text
    assert "SPARSKIT" in (files / "NOTICE.md").read_text(encoding="utf-8")
    assert not (files / "LICENSE-BLAS").is_file()  # daskr contains no BLAS any more


def test_license_metadata():
    """Check that the metadata names the licenses of all parts."""
    metadata = importlib.metadata.metadata("daskr")
    expected = "MIT AND BSD-3-Clause AND LGPL-2.1-or-later"
    assert metadata["License-Expression"] == expected


def test_doctests():
    """Run the examples of the docstrings."""
    for module in (_solve, _solver):
        result = doctest.testmod(module)
        assert result.attempted > 0
        assert result.failed == 0


def test_public_api():
    """Check the public names."""
    expected = {
        "solve_dae", "DAESolver", "Result", "Output", "Statistics", "Status",
        "IllegalReason", "Dense", "Banded", "Krylov", "BandedPreconditioner",
        "ILUPreconditioner", "UserPreconditioner", "InitialConditionOptions",
        "DaskrError", "IllegalInputError", "IntegrationError", "RecoverableError",
        "ToleranceWarning",
        "__version__", "library_version",
    }  # fmt: skip
    assert set(daskr.__all__) == expected
