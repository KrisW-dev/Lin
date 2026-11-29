# Lin

Teaching tool for linear algebra over Q, built on SymPy, for use in
Jupyter notebooks.  Exact arithmetic; 1-based indexing; explicit
duality between column vectors and linear forms.

## Layout

- `codebase/` — Python modules (`matrix`, `linalg`, `parser`, `field`)
- `tests/`    — regression suites (stdlib-only, runnable as `python tests/test_*.py`)
- `doc/`      — design notes, handouts
- `html_doc/` — pdoc-generated HTML (not versioned)
- `notebooks/` — playgrounds and lecture notes (not versioned)

## Requirements

- Python 3.11+
- SymPy (`pip install sympy`)

## Running the tests

    PYTHONPATH=./codebase python tests/test_matrix.py
    PYTHONPATH=./codebase python tests/test_linalg.py

Or, if you've added the path insert to each test file, simply:

    python tests/test_matrix.py

## Status

Phase 1 (frozen): `Matrix`, `VectorSpace`, `Vector`, `LinearMap` — green.
Phase 2 (in progress): field layer (`QQ`, `AlgebraicField`), `eigenvects`.
