# daskr

Python bindings for [DASKR](https://github.com/HugoMVale/daskr), a solver of systems of
differential-algebraic equations `G(t, y, y') = 0` (variable-order BDF methods, direct or
Krylov linear solvers, root finding). The bindings use the C API of daskr through `ctypes`.

**Status:** work in progress; only the low-level declarations exist so far.

## Development

```sh
uv sync
uv pip install -ve . --no-build-isolation
uv run --frozen pytest
```

A Fortran compiler supported by Meson is required.

## License

MIT. The wheels bundle DASKR (Lawrence Livermore National Laboratory) and the Reference
BLAS; their licenses are installed next to the library (`LICENSE-DASKR`, `LICENSE-BLAS`).
