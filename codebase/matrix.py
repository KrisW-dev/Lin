# matrix.py
from __future__ import annotations
import warnings
from sympy import Matrix as SympyMatrix, latex, sympify, Symbol, Poly

try:
    from IPython.display import display as _display, Latex
    _HAVE_IPYTHON = True
except ImportError:
    _HAVE_IPYTHON = False

def I(n):
    return Matrix.identity(n)

def Z(m, n=None):
    return Matrix.zero(m, n)

def _exact(x):
    """Coerce to a SymPy object; refuse floats (exact arithmetic only)."""
    x = sympify(x)
    if x.is_Float:
        raise TypeError(
            f"Floating point entry {x!r} not allowed: use Integer/Rational "
            f"(e.g. Rational(1, 2)) for exact arithmetic."
        )
    return x


class Matrix:
    """Teaching-oriented, 1-indexed wrapper around sympy.Matrix.

    Entries are always exact SymPy objects (Integer, Rational, symbols).
    There is a single accessor syntax, square brackets, used for both
    reading and writing:

        A[i, j]        read the (i, j) entry, 1-based
        A[i, j] = v    write the (i, j) entry, 1-based
        A[k]           linear (row-major) read, 1-based
        A[k] = v       linear (row-major) write, 1-based

    Elementary row operations work directly on entries, e.g. on an
    augmented matrix M = A.augment(b):

        for j in range(1, M.ncols + 1):
            M[2, j] = M[2, j] - 3 * M[1, j]
    """

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def __init__(self, data=None, *, _sympy=None,
                 aug_cols=(), stack_rows=()):
        if _sympy is not None:
            self._m = _sympy
        elif isinstance(data, Matrix):
            self._m = data._m.copy()
            aug_cols = data._aug_cols
            stack_rows = data._stack_rows
        elif isinstance(data, SympyMatrix):
            self._m = data.copy()
        elif data is None:
            self._m = SympyMatrix.zeros(0, 0)
        else:
            rows = [[_exact(x) for x in row] for row in data]
            self._m = SympyMatrix(rows)

        # display-only structural flags; 0-based "after column/row k"
        self._aug_cols = list(aug_cols)
        self._stack_rows = list(stack_rows)

    @classmethod
    def _wrap(cls, sympy_mat, *, aug_cols=(), stack_rows=()):
        return cls(_sympy=sympy_mat, aug_cols=aug_cols, stack_rows=stack_rows)

    def copy(self):
        return Matrix._wrap(self._m.copy(),
                            aug_cols=self._aug_cols,
                            stack_rows=self._stack_rows)

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------

    @property
    def nrows(self):
        return self._m.rows

    @property
    def ncols(self):
        return self._m.cols

    @property
    def shape(self):
        return (self._m.rows, self._m.cols)

    # ------------------------------------------------------------------
    # 1-based indexing — A[i, j] for both read and write
    # ------------------------------------------------------------------

    def __getitem__(self, key):
        if isinstance(key, tuple):
            i, j = key
            return self._m[i - 1, j - 1]
        return self._m[key - 1]

    def __setitem__(self, key, value):
        if isinstance(key, tuple):
            i, j = key
            self._m[i - 1, j - 1] = _exact(value)
        else:
            self._m[key - 1] = _exact(value)

    def set(self, i, j, value):
        """Explicit setter, equivalent to A[i, j] = value (kept for clarity)."""
        self._m[i - 1, j - 1] = _exact(value)

    def row(self, i):
        return Matrix._wrap(self._m[i - 1, :])

    def col(self, j):
        return Matrix._wrap(self._m[:, j - 1])

    def submatrix(self, rows, cols):
        """Submatrix on the given 1-based inclusive index ranges.

        rows, cols: iterables of 1-based row/col indices, or (start, stop)
        with inclusive stop, or a single int.
        """
        def idx(seq, n):
            if isinstance(seq, int):
                return [seq]
            if isinstance(seq, tuple) and len(seq) == 2:
                a, b = seq
                return list(range(a, b + 1))
            return list(seq)

        rs = idx(rows, self.nrows)
        cs = idx(cols, self.ncols)
        M = self._m.extract(rs, cs)   # SymPy extract is 0-based
        # translate 0-based lists to 0-based for SymPy
        M = self._m[  # build directly with 0-based indices
            [r - 1 for r in rs],
            [c - 1 for c in cs],
        ] if hasattr(self._m, "__getitem__") else M
        return Matrix._wrap(M)

    # ------------------------------------------------------------------
    # augment / stack
    # ------------------------------------------------------------------

    def augment(self, other):
        """Return [self | other], recording the vertical separator."""
        if not isinstance(other, Matrix):
            other = Matrix(other)
        if self.nrows != other.nrows:
            raise ValueError("augment: row counts differ")
        result = self._m.row_join(other._m)
        aug = (self._aug_cols
               + [self.ncols + k for k in other._aug_cols]
               + [self.ncols])
        return Matrix._wrap(result, aug_cols=sorted(set(aug)),
                            stack_rows=self._stack_rows)

    def stack(self, other):
        """Return [[self],[other]], recording the horizontal separator."""
        if not isinstance(other, Matrix):
            other = Matrix(other)
        if self.ncols != other.ncols:
            raise ValueError("stack: column counts differ")
        result = self._m.col_join(other._m)
        stk = (self._stack_rows
               + [self.nrows + k for k in other._stack_rows]
               + [self.nrows])
        return Matrix._wrap(result, stack_rows=sorted(set(stk)),
                            aug_cols=self._aug_cols)

    # ------------------------------------------------------------------
    # arithmetic
    # ------------------------------------------------------------------

    def _coerce(self, other):
        if isinstance(other, Matrix):
            return other._m
        return _exact(other)

    def __add__(self, other):
        return Matrix._wrap(self._m + self._coerce(other))

    __radd__ = __add__

    def __sub__(self, other):
        return Matrix._wrap(self._m - self._coerce(other))

    def __rsub__(self, other):
        return Matrix._wrap(_exact(other) - self._m)

    def __mul__(self, other):
        return Matrix._wrap(self._m * self._coerce(other))

    def __rmul__(self, other):
        return Matrix._wrap(_exact(other) * self._m)

    def __matmul__(self, other):
        return Matrix._wrap(self._m * self._coerce(other))

    def __pow__(self, n):
        if n == -1:
            return self.inv()
        return Matrix._wrap(self._m ** n)

    def __pow__(self, n):
        return Matrix._wrap(self._m ** n)

    def __neg__(self):
        return Matrix._wrap(-self._m)

    def __eq__(self, other):
        if isinstance(other, Matrix):
            return self._m == other._m
        return NotImplemented

    def __hash__(self):
        return hash(self._m)

    # ------------------------------------------------------------------
    # determinant-hypothesis check for inv/rref
    # ------------------------------------------------------------------

    def _check_nonsingular(self, op: str):
        if self.nrows != self.ncols:
            raise ValueError(f"{op}: matrix is not square")
        d = self._m.det()
        if d == 0:
            raise ValueError(f"{op}: matrix is singular (det = 0)")
        if not d.is_number:
            warnings.warn(
                f"{op}: det = {d}, not known to be nonzero. The result is "
                f"generic: valid wherever det != 0, but may silently fail "
                f"for parameter values that make det vanish.",
                UserWarning, stacklevel=3,
            )

    # ------------------------------------------------------------------
    # linear algebra
    # ------------------------------------------------------------------

    def T(self):
        """Transpose.  A stacked matrix becomes augmented and vice versa."""
        return Matrix._wrap(
            self._m.T,
            aug_cols=self._stack_rows,     # rows become columns
            stack_rows=self._aug_cols,     # columns become rows
    )

    transpose = T

    def det(self):
        return self._m.det()

    def inv(self):
        self._check_nonsingular("inv")
        return Matrix._wrap(self._m.inv())

    # add inside class Matrix, near T() and friends

    def transvection(self, i, j, c):
        """In place: R_i += c * R_j.  Returns self.

        i != j required; c may be zero (no-op) but is normally nonzero.
        Only rows are affected.
        """
        if i == j:
            raise ValueError("transvection: need i != j")
        c = _exact(c)
        for k in range(1, self.ncols + 1):
            self[i, k] = self[i, k] + c * self[j, k]
        return self

    def swap(self, i, j):
        """In place: exchange rows i and j.  Returns self."""
        if i == j:
            return self
        for k in range(1, self.ncols + 1):
            self[i, k], self[j, k] = self[j, k], self[i, k]
        return self

    def dilatation(self, i, lam):
        """In place: R_i *= lam.  Returns self.  lam must be nonzero."""
        lam = _exact(lam)
        if lam == 0:
            raise ValueError("dilatation: lam must be nonzero")
        for k in range(1, self.ncols + 1):
            self[i, k] = lam * self[i, k]
        return self

    def rref(self):
        """Reduced row echelon form.  Returns (R, pivots) with 1-based pivots.

        For a square matrix, emits the same det-hypothesis warning as inv.
        """
        if self.nrows == self.ncols:
            d = self._m.det()
            if d == 0:
                raise ValueError("rref: matrix is singular (det = 0)")
            if not d.is_number:
                warnings.warn(
                    f"rref: det = {d}, not known to be nonzero; pivots are "
                    f"generic and may collapse for parameter values making "
                    f"det vanish.",
                    UserWarning, stacklevel=2,
                )
        R, pivots = self._m.rref()
        return Matrix._wrap(R), [p + 1 for p in pivots]

    def echelon_form(self):
        """Row echelon form.  Returns (E, pivots) with 1-based pivots.

        Note: SymPy does not expose the number of row swaps used; if you
        need sign(det) = (-1)**swaps, obtain it separately (phase 2).
        """
        E, pivots = self._m.echelon_form(with_pivots=True)
        return Matrix._wrap(E), [p + 1 for p in pivots]

    def rref(self):
        """Reduced row echelon form.  Returns (R, pivots) with 1-based pivots.

        For a square matrix, emits the same det-hypothesis warning as inv.
        Display flags (_aug_cols, _stack_rows) are preserved on R.
        """
        if self.nrows == self.ncols:
            d = self._m.det()
            if d == 0:
                raise ValueError("rref: matrix is singular (det = 0)")
            if not d.is_number:
                warnings.warn(
                    f"rref: det = {d}, not known to be nonzero; pivots are "
                    f"generic and may collapse for parameter values making "
                    f"det vanish.",
                    UserWarning, stacklevel=2,
                )
        R, pivots = self._m.rref()
        return (Matrix._wrap(R,
                            aug_cols=self._aug_cols,
                            stack_rows=self._stack_rows),
                [p + 1 for p in pivots])


    def echelon_form(self):
        """Row echelon form.  Returns (E, pivots) with 1-based pivots.

        Note: SymPy does not expose the number of row swaps used; if you
        need sign(det) = (-1)**swaps, obtain it separately (phase 2).
        Display flags (_aug_cols, _stack_rows) are preserved on E.
        """
        E, pivots = self._m.echelon_form(with_pivots=True)
        return (Matrix._wrap(E,
                            aug_cols=self._aug_cols,
                            stack_rows=self._stack_rows),
                [p + 1 for p in pivots])

    def rank(self):
        return self._m.rank()

    def nullspace(self):
        return [Matrix._wrap(v) for v in self._m.nullspace()]

    @classmethod
    def identity(cls, n):
        """The n x n identity matrix."""
        return cls._wrap(SympyMatrix.eye(n))

    @classmethod
    def zero(cls, nrows, ncols=None):
        """The nrows x ncols zero matrix; square if ncols is omitted."""
        if ncols is None:
            ncols = nrows
        return cls._wrap(SympyMatrix.zeros(nrows, ncols))

    # ------------------------------------------------------------------
    # Characteristic polynomial
    # ------------------------------------------------------------------

    def charpoly(self, field=None):
        """The characteristic polynomial det(xI - A), as a SymPy Poly over
        ``field`` (default ``QQ``)."""
        from field import QQ
        if field is None:
            field = QQ
        x = Symbol("x")
        poly = self._m.charpoly(x)                      # sympy Matrix.charpoly -> PurePoly
        return Poly(poly.as_expr(), x, domain=field.sympy_domain)

    def is_sqf_charpoly(self):
        """True iff charpoly has no repeated roots over the algebraic closure.

        This is the diagonalisability *gate*: over any field containing all
        eigenvalues, A is diagonalisable iff charpoly is square-free.
        """
        f = self.charpoly()
        return f.is_sqf

    def factor_charpoly(self, field=None):
        """Factor the characteristic polynomial over ``field`` (default QQ).

        Returns a list of ``(factor_poly, multiplicity)`` pairs, each factor
        irreducible over ``field``.  The factors are Poly objects whose
        domain is ``field.sympy_domain``.
        """
        from field import QQ
        if field is None:
            field = QQ
        f = self.charpoly(field)
        _, factors = f.factor_list()
        return list(factors)

    # ------------------------------------------------------------------
    # LaTeX
    # ------------------------------------------------------------------

    def _repr_latex_(self):
        BS = chr(92)
        ROWSEP = BS + BS
        HL = BS + "hline"
        n, m = self.ncols, self.nrows
        aug, stk = set(self._aug_cols), set(self._stack_rows)

        colspec = "".join("r" + ("|" if j in aug else "")
                        for j in range(1, n + 1))

        def cell(expr):
            s = latex(expr)
            return "{" + s + "}" if s.startswith("-") else s

        units = []
        for i in range(1, m + 1):
            content = " & ".join(cell(self._m[i - 1, j - 1])
                                for j in range(1, n + 1))
            prefix = (HL + "\n") if (i > 1 and (i - 1) in stk) else ""
            units.append(prefix + " " + content)

        body = (" " + ROWSEP + "\n").join(units)

        return ("$" + BS + "left[" + BS + "begin{array}{" + colspec + "}\n"
                + body + "\n" + BS + "end{array}" + BS + "right]$")

    def display(self):
        """
        LaTeX display of a Matrix object in a Jupyter notebook. The method is automatically invoked if (the `Python` variable containing) the 
        object is the last line of a code cell, otherwise it needs to be invoked it explicitely. 
        """
        s = self._repr_latex_()
        if _HAVE_IPYTHON:
            _display(Latex(s))
        else:
            print(s)

