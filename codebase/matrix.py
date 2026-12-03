# matrix.py
from __future__ import annotations
import warnings
from sympy import Matrix as SympyMatrix, latex, sympify, Symbol

try:
    from IPython.display import display as _display, Latex
    _HAVE_IPYTHON = True
except ImportError:
    _HAVE_IPYTHON = False


def I(n, fld=None):
    from field import QQ
    return Matrix.identity(n, fld if fld is not None else QQ)

def Z(m, n=None, fld=None):
    from field import QQ
    return Matrix.zero(m, n if n is not None else m, fld if fld is not None else QQ)

def E(i, j, shape, fld=None):
    from field import QQ
    return Matrix.elementary(i, j, shape, fld if fld is not None else QQ)

def ShiftUp(n,fld=None):
    from field import QQ
    return Matrix.shift_up(n,  fld if fld is not None else QQ)

def ShiftDown(n,fld=None):
    from field import QQ
    return Matrix.shift_down(n,  fld if fld is not None else QQ)

def _exact(x):
    """Coerce to a SymPy object; refuse floats (exact arithmetic only).
    Accepts Scalar: unwraps to its underlying SymPy expression."""
    from polynomial import Scalar     # local import: avoids a cycle
    if isinstance(x, Scalar):
        return x._sympy
    x = sympify(x)
    if x.is_Float:
        raise TypeError(
            f"Floating point entry {x!r} not allowed: use Integer/Rational "
            f"(e.g. Rational(1, 2)) for exact arithmetic."
        )
    return x


class Matrix:
    """Teaching-oriented, 1-indexed wrapper around sympy.Matrix.

    Entries are always exact SymPy objects (Integer, Rational, symbols,
    or the underlying SymPy expression of a Scalar).

    A Matrix carries a ``field`` attribute (default QQ), used only for
    display: entries are rendered through ``Scalar(entry, field)``, so a
    matrix over an AlgebraicField shows its entries as linear combinations
    of the field's generator alias.

        A[i, j]        read the (i, j) entry, 1-based
        A[i, j] = v    write the (i, j) entry, 1-based
    """

    def __init__(self, data=None, *, _sympy=None,
                 aug_cols=(), stack_rows=(), field=None):
        from field import QQ
        if _sympy is not None:
            self._m = _sympy
        elif isinstance(data, Matrix):
            self._m = data._m.copy()
            aug_cols = data._aug_cols
            stack_rows = data._stack_rows
            if field is None:
                field = data._field
        elif isinstance(data, SympyMatrix):
            self._m = data.copy()
        elif data is None:
            self._m = SympyMatrix.zeros(0, 0)
        else:
            rows = [[_exact(x) for x in row] for row in data]
            self._m = SympyMatrix(rows)

        self._aug_cols = list(aug_cols)
        self._stack_rows = list(stack_rows)
        self._field = field if field is not None else QQ

    @classmethod
    def _wrap(cls, sympy_mat, *, aug_cols=(), stack_rows=(), field=None):
        return cls(_sympy=sympy_mat, aug_cols=aug_cols,
                   stack_rows=stack_rows, field=field)

    def copy(self):
        return Matrix._wrap(self._m.copy(),
                            aug_cols=self._aug_cols,
                            stack_rows=self._stack_rows,
                            field=self._field)

    # ---- properties ------------------------------------------------

    @property
    def nrows(self):  return self._m.rows
    @property
    def ncols(self):  return self._m.cols
    @property
    def is_square(self): return self.ncols == self.nrows
    @property
    def shape(self):  return (self._m.rows, self._m.cols)
    @property
    def field(self):  return self._field

    # ---- 1-based indexing -----------------------------------------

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
        self._m[i - 1, j - 1] = _exact(value)

    def row(self, i):
        return Matrix._wrap(self._m[i - 1, :], field=self._field)

    def col(self, j):
        return Matrix._wrap(self._m[:, j - 1], field=self._field)

    def submatrix(self, rows, cols):
        """Submatrix on the given 1-based inclusive index ranges."""

        def idx(seq, mmax):
            if isinstance(seq, int):
                seq = seq - 1
                if seq in range(mmax):
                    return [seq]
                raise ValueError("index out of range")
            if isinstance(seq, tuple) and len(seq) == 2:
                a, b = seq
                if a in range(mmax) and b in range(mmax + 1):
                    return list(range(a - 1, b))
                raise ValueError("index out of range")
            ret = []
            for k in seq:
                if k - 1 in range(mmax):
                    ret.append(k - 1)
                else:
                    raise ValueError("index out of range")
            return ret

        rs = idx(rows, self.nrows)
        cs = idx(cols, self.ncols)
        return Matrix._wrap(self._m.extract(rs, cs), field=self._field)

    # ---- augment / stack / direct sum ------------------------------------------

    def augment(self, other):
        if not self.field == other.field:
            raise ValueError("Different ground fields")
        if not isinstance(other, Matrix):
            other = Matrix(other, field=self._field)
        if self.nrows != other.nrows:
            raise ValueError("augment: row counts differ")
        result = self._m.row_join(other._m)
        aug = (self._aug_cols
               + [self.ncols + k for k in other._aug_cols]
               + [self.ncols])
        return Matrix._wrap(result, aug_cols=sorted(set(aug)),
                            stack_rows=self._stack_rows,
                            field=self._field)

    def stack(self, other):
        if not self.field == other.field:
            raise ValueError("Different ground fields")
        if not isinstance(other, Matrix):
            other = Matrix(other, field=self._field)
        if self.ncols != other.ncols:
            raise ValueError("stack: column counts differ")
        result = self._m.col_join(other._m)
        stk = (self._stack_rows
               + [self.nrows + k for k in other._stack_rows]
               + [self.nrows])
        return Matrix._wrap(result, stack_rows=sorted(set(stk)),
                            aug_cols=self._aug_cols,
                            field=self._field)

    def direct_sum(self,other):
        if not self.field == other.field:
            raise ValueError("Different ground fields")
        ground_field = self._field
        m1,n1 = self.shape
        m2,n2 = other.shape
        return (self.augment(Z(m1,n=n2,fld=ground_field))).stack(Z(m2,n=n1,fld=ground_field).augment(other))

    # ---- arithmetic -----------------------------------------------

    def _coerce(self, other):
        if isinstance(other, Matrix):
            return other._m
        return _exact(other)

    def __add__(self, other):
        return Matrix._wrap(self._m + self._coerce(other), field=self._field)
    __radd__ = __add__

    def __sub__(self, other):
        return Matrix._wrap(self._m - self._coerce(other), field=self._field)

    def __rsub__(self, other):
        return Matrix._wrap(_exact(other) - self._m, field=self._field)

    def __mul__(self, other):
        from linalg import Vector, VectorSpace
        if isinstance(other, Vector):
            if self.ncols != other.space.dim:
                raise ValueError(
                    f"A * v: A has {self.ncols} columns, "
                    f"v lives in dimension {other.space.dim}")
            if self._field != other.space.field:
                raise ValueError(
                    f"A * v: A is over {self._field!r}, "
                    f"v lives over {other.space.field!r}")
            prod = self._m * other.as_column_matrix()._m       # n x 1 SymPy
            V = VectorSpace(self.nrows, field=self._field)
            return Vector(tuple(prod[i, 0] for i in range(prod.rows)), V)
        return Matrix._wrap(self._m * self._coerce(other), field=self._field)

    def __matmul__(self, other):
        return self.__mul__(other)

    def __rmul__(self, other):
        return Matrix._wrap(_exact(other) * self._m, field=self._field)

    def __pow__(self, n):
        if n == -1:
            return self.inv()
        return Matrix._wrap(self._m ** n, field=self._field)

    def __neg__(self):
        return Matrix._wrap(-self._m, field=self._field)

    def __eq__(self, other):
        if isinstance(other, Matrix):
            return self._m == other._m
        return NotImplemented

    def __hash__(self):
        return hash(self._m)

    # ---- inverse / echelon ---------------------------------------
    
    def _check_nonsingular(self, op: str):
        if not self.is_square:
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

    def T(self):
        """Transpose.  A stacked matrix becomes augmented and vice versa."""
        return Matrix._wrap(
            self._m.T,
            aug_cols=self._stack_rows,
            stack_rows=self._aug_cols,
            field=self._field,
        )

    transpose = T

    def det(self):
        if not self.is_square:
            raise ValueError("det: matrix is not square")
        return self._m.det()

    def inv(self):
        self._check_nonsingular("inv")
        return Matrix._wrap(self._m.inv(), field=self._field)

    def transvection(self, i, j, c):
        if i == j:
            raise ValueError("transvection: need i != j")
        c = _exact(c)
        for k in range(1, self.ncols + 1):
            self[i, k] = self[i, k] + c * self[j, k]
        return self

    def swap(self, i, j):
        if i == j:
            return self
        for k in range(1, self.ncols + 1):
            self[i, k], self[j, k] = self[j, k], self[i, k]
        return self

    def dilatation(self, i, lam):
        lam = _exact(lam)
        if lam == 0:
            raise ValueError("dilatation: lam must be nonzero")
        for k in range(1, self.ncols + 1):
            self[i, k] = lam * self[i, k]
        return self

    def rref(self):
        R, pivots = self._m.rref()
        return (Matrix._wrap(R,
                             aug_cols=self._aug_cols,
                             stack_rows=self._stack_rows,
                             field=self._field),
                [p + 1 for p in pivots])

    def echelon_form(self):
        E, pivots = self._m.echelon_form(with_pivots=True)
        return (Matrix._wrap(E,
                             aug_cols=self._aug_cols,
                             stack_rows=self._stack_rows,
                             field=self._field),
                [p + 1 for p in pivots])

    def rank(self):
        return self._m.rank()

    def nullspace(self):
        return [Matrix._wrap(v, field=self._field) for v in self._m.nullspace()]

    def columnspace(self):
            return [Matrix._wrap(v, field=self._field) for v in self._m.columnspace()]

    def _eigenspace(self, lam):
        """Basis of ker(A - lam I) over lam.field, as a list of Vectors
        whose coords are Scalars over lam.field.

        Implementation: coerce the shifted matrix into lam.field and use
        Matrix.rref() to solve.  SymPy's rref() is stable across versions
        and handles AlgebraicField entries correctly.  (DomainMatrix.nullspace()
        is faster on large matrices but its return shape varies by version,
        so we avoid it here.)
        """
        from linalg import Vector, VectorSpace
        from polynomial import Scalar
        import sympy as sp

        dom = lam.field.sympy_domain
        n = self.nrows
        shifted = sp.Matrix(self._m) - lam._sympy * sp.eye(n)
        # coerce each entry into the field
        shifted = sp.Matrix(n, n, lambda i, j:
                            dom.to_sympy(dom.from_sympy(shifted[i, j])))
        ns = shifted.nullspace()
        V = VectorSpace(n, field=lam.field)
        return [Vector(tuple(Scalar(v[i], lam.field) for i in range(n)), V)
                for v in ns]

    # ---- identity / zero / elementary ----------------------------

    @classmethod
    def identity(cls, n, fld):
        return cls._wrap(SympyMatrix.eye(n), field = fld)

    @classmethod
    def zero(cls, nrows, ncols, fld):
        return cls._wrap(SympyMatrix.zeros(nrows, ncols),field=fld)

    @classmethod
    def elementary(cls, i, j, shape, fld):
        """The elementary matrix E_{i,j} of M_{m x n}: 1 at (i, j), 0 elsewhere.

        ``shape`` is a pair (m, n).
        """
        m, n = shape
        if not (1 <= i <= m and 1 <= j <= n):
            raise IndexError(f"elementary({i}, {j}, {(m, n)}): position out of range for {m}x{n}")
        M = SympyMatrix.zeros(m, n)
        M[i - 1, j - 1] = 1
        return cls._wrap(M, field=fld)

    @classmethod
    def shift_up(cls,n,fld):
        M = SympyMatrix.zeros(n)
        for i in range(n-1):
            M[i,i+1] = 1
        return cls._wrap(M, field=fld)

    @classmethod
    def shift_down(cls,n,fld):
        M = SympyMatrix.zeros(n)
        for i in range(1,n):
            M[i,i-1] = 1
        return cls._wrap(M, field=fld)

    # ---- charateristic polynomial / spectrum --------------------

    def charpoly(self, field=None):
        if not self.is_square:
            raise ValueError("charpoly: matrix is not square")
        
        from field import QQ
        from polynomial import Scalar, Polynomial

        if field is None:
            field = QQ
        x = Symbol("x")
        sym_poly = self._m.charpoly(x)
        coeffs_expr = sym_poly.all_coeffs()
        return Polynomial([Scalar(c, field) for c in reversed(coeffs_expr)],
                          field)

    def is_nilpotent(self):
        if not self.is_square:
            raise ValueError("is_nilpotent: matrix is not square")

        from polynomial import M

        n = self.nrows
        return self.charpoly() == M(n, self._field)

    def is_sqf_charpoly(self):
        if not self.is_square:
            raise ValueError("sqf_charpoly: matrix is not square")
        return self.charpoly().to_sympy_poly().is_sqf

    def minpoly(self):
        """The minimal polynomial of A, as a Polynomial over its field.

        Computes the smallest k such that {I, A, A^2, ..., A^k} is linearly
        dependent, then solves for the coefficients.
        """
        if not self.is_square:
            raise ValueError("minpoly: matrix is not square")
        
        from polynomial import Polynomial, Scalar
        from linalg import Vector, VectorSpace
        import sympy as sp

        n = self.nrows
        field = self._field

        # Flatten A^k into R^{n^2} as rows, find first linear dependence
        powers = [Matrix.identity(n, field)]
        for k in range(1, n * n + 1):
            powers.append(self ** k)
            # Build the n^2 x (k+1) matrix whose columns are vec(A^i)
            vecs = [list(p._m) for p in powers]    # each is n^2 entries, row-major
            M = Matrix(vecs, field=field).T()
            if M.rank() < k + 1:
                # solve M * coeffs = 0 for a nonzero coeffs vector
                ns = M.nullspace()
                if ns:
                    # first column of the nullspace is the minpoly coefficients
                    coeffs = [Scalar(ns[0][i, 1], field) for i in range(1, ns[0].nrows + 1)]
                    return Polynomial(coeffs, field)
        raise RuntimeError("minimal polynomial not found (should be unreachable)")

    def spectre(self, field=None):

        from field import QQ, AlgebraicField
        from polynomial import Scalar

        if not self.is_square:
            raise ValueError("spectre: matrix is not square")
        if field is None:
            field = QQ
        factorization = self.charpoly(field).factor()
        out = []
        field_labels = []
        for f_poly, mult in factorization:
            if f_poly.degree == 1:
                lam = -(f_poly[0] / f_poly[1])
                out.append((lam, mult))
            else:
                K = AlgebraicField(f_poly.to_sympy_poly(), alias="\\alpha")
                lam = Scalar(K.generator, K)
                out.append((lam, mult))
                field_labels.append(K.field_latex())
        # the splitting field label: QQ if no extensions, else the list

        if not field_labels:
            field_label = "\\mathbb{Q}"
        else:
            # deduplicate while preserving order
            seen = set()
            uniq = []
            for fl in field_labels:
                if fl not in seen:
                    seen.add(fl)
                    uniq.append(fl)
            if len(uniq) == 1:
                field_label = uniq[0]
            else:
                inner = ", ".join(fl.replace("\\mathbb{Q}(", "").rstrip(")")
                                    for fl in uniq)
                field_label = "\\mathbb{Q}(" + inner + ")"   
        return SpectreResult(out, field_label)

    def spectre(self, field=None):
        from field import QQ, AlgebraicField, Field
        from polynomial import Scalar
        if not self.is_square:
            raise ValueError("spectre: matrix is not square")
        if field is None:
            field = QQ
        factorization = self.charpoly(field).factor()
        out = []
        extensions = []
        for f_poly, mult in factorization:
            if f_poly.degree == 1:
                lam = -(f_poly[0] / f_poly[1])
                out.append((lam, mult))
            else:
                K = AlgebraicField(f_poly.to_sympy_poly(), alias="\\alpha")
                lam = Scalar(K.generator, K)
                out.append((lam, mult))
                extensions.append(K)
        splitting = Field.compositum(extensions, base=field)
        return SpectreResult(out, splitting)

    def eigenvects(self, field=None):
        """List of (eigenvalue: Scalar, algebraic_multiplicity, [eigenvectors]).
        
                For each irreducible factor of charpoly over ``field``:
                - degree 1: eigenvalue in ``field``, eigenspace computed over ``field``.
                - degree > 1: eigenvalue is the generator of QQ(alpha), eigenspace
                computed over QQ(alpha).  The other conjugate roots live in the
                splitting field and are not computed (Level 1½ policy: one extension
                per factor, no recursion into splitting fields).
        """
        if not self.is_square:
            raise ValueError("charpoly: matrix is not square")
        
        from field import QQ, AlgebraicField
        from polynomial import Scalar
       
        if field is None:
            field = QQ
        out = []
        n_irr = 0
        for f_poly, mult in self.charpoly(field).factor():
            if f_poly.degree == 1:
                lam = -(f_poly[0] / f_poly[1])
            else:
                n_irr += 1
                alias = "\\alpha" if n_irr == 1 else f"\\alpha_{n_irr}"
                K = AlgebraicField(f_poly.to_sympy_poly(), alias=alias)
                lam = Scalar(K.generator, K)
            evecs = self._eigenspace(lam)
            out.append((lam, mult, evecs))
        return EigenResult(out)

    # ---- LaTeX ----------------------------------------------------

    def _stripped_repr_latex(self):

        from polynomial import Scalar

        BS = chr(92)
        ROWSEP = BS + BS
        HL = BS + "hline"
        n, m = self.ncols, self.nrows
        aug, stk = set(self._aug_cols), set(self._stack_rows)

        colspec = "".join("r" + ("|" if j in aug else "")
                            for j in range(1, n + 1))

        def cell(expr):
            s = Scalar(expr, self._field)._latex_inner()
            return "{" + s + "}" if s.startswith("-") else s

        units = []
        for i in range(1, m + 1):
            content = " & ".join(cell(self._m[i - 1, j - 1])
                                    for j in range(1, n + 1))
            prefix = (HL + "\n") if (i > 1 and (i - 1) in stk) else ""
            units.append(prefix + " " + content)

        body = (" " + ROWSEP + "\n").join(units)

        return (BS + "left[" + BS + "begin{array}{" + colspec + "}\n"
                + body + "\n" + BS + "end{array}" + BS + "right]")

    def _repr_latex_(self):
        return ("$" + self._stripped_repr_latex() + "$")

    def display(self):
        s = self._repr_latex_()
        if _HAVE_IPYTHON:
            _display(Latex(s))
        else:
            print(s)

class MatrixList:
    def __init__(self, mlist=None):
        self._mlist = list(mlist) if mlist is not None else []

    @classmethod
    def empty(cls):
        return cls([])

    def __iter__(self):
        return iter(self._mlist)

    def __len__(self):
        return len(self._mlist)

    def __getitem__(self, i):
        return self._mlist[i]

    def __contains__(self, M):
        return M in self._mlist

    def __add__(self, other):
        if not isinstance(other, MatrixList):
            other = MatrixList(other)
        return MatrixList(self._mlist + other.to_list())

    def to_list(self):
        return list(self._mlist)

    def append(self, M):
        self._mlist.append(M)

    def extend(self, Ms):
        if not isinstance(Ms, MatrixList):
            Ms = MatrixList(Ms)
        self._mlist.extend(Ms.to_list())

    def __repr__(self):
        return f"MatrixList({self._mlist!r})"

    def _repr_latex_(self):
        if not self._mlist:
            return "$\\left(\\right)$"
        parts = [M._stripped_repr_latex() for M in self._mlist]
        return "$\\left(" + ",\\, ".join(parts) + "\\right)$"

class EigenResult:
    """The return value of Matrix.eigenvects(): list-like over
    (eigenvalue, algebraic_multiplicity, [eigenvectors]), with a
    LaTeX display showing the whole spectrum as a table.
    """

    def __init__(self, triples):
        self._triples = list(triples)

    def __iter__(self):
        return iter(self._triples)

    def __len__(self):
        return len(self._triples)

    def __getitem__(self, i):
        return self._triples[i]

    def __repr__(self):
        return f"EigenResult({self._triples!r})"

    def _repr_latex_(self):
        rows = []
        for lam, alg, evecs in self._triples:
            lam_tex = lam._latex_inner()
            geom = len(evecs)
            # eigenspace basis, as a bracketed column-list
            if geom == 0:
                evec_tex = "\\{0\\}"
            else:
                cols = []
                for v in evecs:
                    v_tex = v._repr_latex_().strip("$")
                    cols.append(v_tex)
                evec_tex = "\\left\\{" + ",\\, ".join(cols) + "\\right\\}"
            row = (f"\\lambda = {lam_tex} & "
                   f"\\text{{alg}} = {alg},\\; \\text{{geom}} = {geom} & "
                   f"{evec_tex}")
            rows.append(row)
        body = " \\\\\n ".join(rows)
        return ("$\\begin{array}{ccl}\n" + body + "\n\\end{array}$")
    
class SpectreResult:
    """The return value of Matrix.spectre(): list-like over
    (eigenvalue, algebraic_multiplicity), with the splitting field
    attached as a Field."""

    def __init__(self, pairs, field=None):
        from field import QQ
        self._pairs = list(pairs)
        self.field = field if field is not None else QQ

    def __iter__(self):
        return iter(self._pairs)

    def __len__(self):
        return len(self._pairs)

    def __getitem__(self, i):
        return self._pairs[i]

    def __repr__(self):
        return (f"SpectreResult({self._pairs!r}, "
                f"field={self.field.latex()!r})")

    def _repr_latex_(self):
        from field import QQ
        latex_pairs = []
        for lam, alg in self._pairs:
            latex_pairs.append(f"({lam._latex_inner()},{{{alg}}})")
        body = ",".join(latex_pairs)
        if self.field == QQ:
            return "$\\left\\{" + body + "\\right\\}$"
        return ("$\\left\\{" + body + "\\right\\}\\;\\;\\; \\textrm{over}"
                + "\\;\\;" + self.field.latex() + "$")

