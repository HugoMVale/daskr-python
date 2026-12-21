"""Tests of the package metadata."""

import importlib.resources

import daskr


def test_version():
    """Check that the package version is available."""
    assert daskr.__version__


def test_public_names():
    """Check that all names in `__all__` exist."""
    assert all(hasattr(daskr, name) for name in daskr.__all__)


def test_package_is_typed():
    """Check that the package ships the PEP 561 marker."""
    assert (importlib.resources.files("daskr") / "py.typed").is_file()


def test_licenses_are_bundled():
    """Check that the licenses of the bundled code are installed with the package."""
    files = importlib.resources.files("daskr")
    assert (files / "LICENSE-DASKR").is_file()
    assert (files / "LICENSE-BLAS").is_file()
