# Repository instructions

## Project structure

- `src/daskr/` contains the Python package and its public API. `PLAN.md` holds the
  architecture, the API spec and the log of the work.
- `_native.py` is the only module that knows C: it loads the bundled shared library, checks
  the ABI version and declares the `ctypes` structures, callback types and function
  signatures of `daskr.h`. Everything else goes through it.
- `tests/` contains the Python test suite.
- SciPy is not a runtime dependency. Do not import it in `src/`.
- New Python modules must be listed in `python.install_sources` in `meson.build`.
- `meson.build` builds and packages the native daskr shared library (stable name in the
  package) and its licenses.
- `subprojects/daskr/` is pulled from another repository and must not be edited here. The
  upstream repository is the source of truth for the Fortran/C implementation.
- When the C header changes, bump `ABI_VERSION` in `_native.py` only after updating the
  declarations; `tests/test_native.py` checks the layout of the structures.

## Development setup and checks

Use Python 3.12 or newer, `uv`, and a Fortran compiler supported by Meson (e.g. a conda/mamba
env with `gfortran`, `meson` on `PATH`).

On the maintainer's machine, always use the mamba env `fortran`, for every build, test and
docs command: it has the compiler and also tools and Python packages that the work needs. A
local `.envrc` (direnv, not in git) may not be there, and non-interactive shells, such as
those of agents, do not load it. So put the env first on `PATH` in each new shell:

```sh
export PATH="${MAMBA_ROOT_PREFIX:-$HOME/.local/share/mamba}/envs/fortran/bin:$PATH"
export FC=gfortran CC=gcc
```

From the repository root:

```sh
uv sync
uv pip install -ve . --no-build-isolation
uv run --frozen pytest
uv run ruff check . && uv run ruff format --check . && uv run pyrefly check
uv run pre-commit install --hook-type pre-push
```

The editable install compiles the native library, so it must be rerun after changes that
affect the native build or packaged library.

## Code conventions

- Keep Python source under `src/daskr/`; use the Ruff configuration in `pyproject.toml`.
- All public methods require full docstrings in NumPy style.
- Test functions require a docstring; a one-line docstring is sufficient.
- Add or update focused tests in `tests/` for behavior changes.
- Do not edit generated build artifacts or downloaded subproject files.
