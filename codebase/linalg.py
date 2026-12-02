"""
Linear algebra of column vectors over $\\mathbb{Q}$ with exact `SymPy`
rational numbers `sympy.Rational`.

Author: K.Worytkiewicz
"""
import sympy as sp

from parser import parse_linear
from matrix import Matrix


# ---------------------------------------------------------------------------
# Default display names
# ---------------------------------------------------------------------------

def _default_names(n):
    """Generic display names for $\\mathbb{Q}^n$: ``x, y, z`` for n<=3,
    else ``x1, ..., xn``."""
    if n == 2:
        return list(sp.symbols("x y"))
    if n == 3:
        return list(sp.symbols("x y z"))
    return list(sp.symbols(f"x1:{n+1}"))


# ---------------------------------------------------------------------------
# VectorSpace
# ---------------------------------------------------------------------------

class VectorSpace:
    """$\\mathbb{Q}^n$, with an implementation marker ``is_dual``
    (column vectors vs linear forms) and a coefficient ``field``
    (default QQ; provision for future ring/module generalisation)."""

    def __init__(self, n, is_dual=False, field=None):
        from field import QQ
        self.dim = n
        self.is_dual = is_dual
        self.field = field if field is not None else QQ

    def dual(self):
        """A *fresh* :class:`VectorSpace` isomorphic to ``self``, tag flipped.

        $E$ and $E^{\\ast}$ are isomorphic but not identical.
        """
        return VectorSpace(self.dim, is_dual=not self.is_dual,
                           field=self.field)

    def canonical_basis(self):
        if self.is_dual:
            Q1 = VectorSpace(1, field=self.field)
            base = self.dual()
            return [LinearMap(f"e^{i+1}",
                              [[1 if i == j else 0 for j in range(self.dim)]],
                              base, Q1)
                    for i in range(self.dim)]
        basis = [Vector(tuple(1 if i == j else 0 for j in range(self.dim)),
                        self, _basis_known=True)
                 for i in range(self.dim)]
        for b in basis:
            b.basis = basis
        return basis

    def is_element(self, obj):
        """True iff ``obj`` is an element of this space, in this space's
        representation.

        - primary: a :class:`Vector` of the right dimension.
        - dual: a linear form $\\mathbb{Q}^n \\to \\mathbb{Q}$
          (the latter notation emphasises that $\\mathbb{Q}$ is considered
          as a vector space over itself here).
        """
        if self.is_dual:
            return (isinstance(obj, LinearMap)
                    and obj.domain.dim == self.dim
                    and not obj.domain.is_dual
                    and obj.codomain.dim == 1)
        return isinstance(obj, Vector) and obj.space.dim == self.dim

    def coordinates_matrix(self, vectors):
        """The n x n Matrix whose columns (primary) or rows (dual) are the
        coordinate vectors of ``vectors`` w.r.t. the canonical basis.

        Raises ValueError if ``len(vectors) != dim``.
        """
        if len(vectors) != self.dim:
            raise ValueError(
                f"expected {self.dim} vectors, got {len(vectors)}")
        if self.is_dual:
            rows = [[v.matrix()[1, j] for j in range(1, self.dim + 1)]
                    for v in vectors]
            return Matrix(rows, field=self.field)
        cols = [list(v.canonical_coords()) for v in vectors]
        return Matrix(cols, field=self.field).T()

    def is_basis(self, vectors):
        """True iff ``vectors`` is a basis of this space.

        Pure predicate: returns False on wrong length (no exception).
        """
        if len(vectors) != self.dim:
            return False
        return self.coordinates_matrix(vectors).det() != 0

    def transition_matrix(self, B1, B2):
        """Transition matrix from ``B1`` to ``B2``.

        For a primary space: the Matrix ``P`` such that, for every vector ``v``,
            ``P * v_in_B2_coords == v_in_B1_coords``.
        Equivalently ``P = M1^{-1} * M2``, where ``M_i`` has the coordinates of
        ``B_i`` as columns.

        For a dual space (linear forms): the Matrix ``Q`` such that, for every
        form ``phi``,
            ``Q * phi_in_B1dual_coords == phi_in_B2dual_coords``.
        If ``P`` is the primary transition from ``B1`` to ``B2``, then ``Q = P^T``.
        (Forms act by precomposition, so the arrow reverses.)

        Raises ValueError if either basis is not a basis.
        """
        if not self.is_basis(B1):
            raise ValueError("B1 is not a basis")
        if not self.is_basis(B2):
            raise ValueError("B2 is not a basis")
        M1 = self.coordinates_matrix(B1)
        M2 = self.coordinates_matrix(B2)
        if self.is_dual:
            P_primary = M1.T().inv() * M2.T()
            return P_primary.T()
        return M1.inv() * M2

    def __eq__(self, other):
        return (isinstance(other, VectorSpace)
                and self.dim == other.dim
                and self.is_dual == other.is_dual
                and self.field == other.field)

    def __hash__(self):
        return hash((self.dim, self.is_dual, self.field))

    def __repr__(self):
        tag = ", is_dual=True" if self.is_dual else ""
        return f"VectorSpace({self.dim}{tag}, field={self.field!r})"

    def _repr_latex_(self):
        star = "\\ast" if self.is_dual else ""
        return f"$\\mathbb{{Q}}^{{{self.dim}{star}}}$"


# ---------------------------------------------------------------------------
# Vector
# ---------------------------------------------------------------------------

class Vector:
    """An element of $\\mathbb{Q}^n$, with coordinates w.r.t. a specified
    basis.  Coordinates are Scalars over ``space.field``.

        Vector((1, 2), V)                  # coords in canonical basis
        Vector((1, 2), V, basis=[...])     # coords in that basis

    Equality is basis-independent: two Vectors are equal iff they are the
    same underlying element of $\\mathbb{Q}^n$, regardless of the basis the
    coordinates are stated in.
    """

    def __init__(self, coords, space, basis=None, _basis_known=False):
        from polynomial import Scalar
        if space.is_dual:
            raise ValueError("use a linear form (LinearMap to Q) "
                             "for a dual space, not a Vector")
        self.space = space
        self.coords = tuple(
            c if isinstance(c, Scalar) else Scalar(c, space.field)
            for c in coords
        )
        if len(self.coords) != space.dim:
            raise ValueError(
                f"expected {space.dim} coords, got {len(self.coords)}")
        if basis is not None:
            self.basis = basis
        elif _basis_known:
            self.basis = None            # filled in by canonical_basis()
        else:
            self.basis = space.canonical_basis()
        if self.basis is not None and not space.is_basis(self.basis):
            raise ValueError("basis is not a basis of this space")

    def canonical_coords(self):
        from polynomial import Scalar
        basis = self.basis if self.basis is not None else self.space.canonical_basis()
        P = Matrix([list(b.coords) for b in basis], field=self.space.field).T()
        v = Matrix([[c] for c in self.coords], field=self.space.field)
        result = P * v                   # n x 1 Matrix
        return tuple(Scalar(result[i, 1], self.space.field)
                     for i in range(1, result.nrows + 1))

    def in_basis(self, new_basis):
        from polynomial import Scalar
        if not self.space.is_basis(new_basis):
            raise ValueError("new_basis is not a basis")
        P_self = Matrix([list(b.coords) for b in self.basis],
                        field=self.space.field).T()
        P_new = Matrix([list(b.coords) for b in new_basis],
                       field=self.space.field).T()
        v = Matrix([[c] for c in self.coords], field=self.space.field)
        result = P_new.inv() * P_self * v
        new_coords = tuple(Scalar(result[i, 1], self.space.field)
                           for i in range(1, result.nrows + 1))
        return Vector(new_coords, self.space, basis=new_basis)

    def to_canonical(self):
        """The same vector, with coordinates in the canonical basis."""
        return self.in_basis(self.space.canonical_basis())

    def dual(self):
        """The linear form $v^{\\ast} : w \\mapsto \\langle v^{\\ast}, w\\rangle$,
        as a :class:`LinearMap` $\\mathbb{Q}^n \\to \\mathbb{Q}$. Its
        ``matrix()`` is $v^\\top \\in \\mathbb{Q}^{1 \\times n}$ (a matrix
        $1 \\times n$); displayed as a starred column.
        """
        Q1 = VectorSpace(1, field=self.space.field)
        name = f"{sp.latex(sp.Matrix([c._sympy for c in self.coords]))}^{{\\ast}}"
        return LinearMap(name,
                         [list(c._sympy for c in self.canonical_coords())],
                         self.space, Q1)

    def __add__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        if other.space != self.space:
            raise ValueError(
                f"incompatible spaces: {self.space!r} vs {other.space!r}")
        ac = self.canonical_coords()
        bc = other.canonical_coords()
        return Vector(tuple(a + b for a, b in zip(ac, bc)), self.space)

    def __sub__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        if other.space != self.space:
            raise ValueError(
                f"incompatible spaces: {self.space!r} vs {other.space!r}")
        ac = self.canonical_coords()
        bc = other.canonical_coords()
        return Vector(tuple(a - b for a, b in zip(ac, bc)), self.space)

    def __neg__(self):
        return Vector(tuple(-c for c in self.canonical_coords()), self.space)

    def __mul__(self, scalar):
        from polynomial import Scalar
        if isinstance(scalar, Vector):
            return NotImplemented
        s = scalar if isinstance(scalar, Scalar) else Scalar(scalar, self.space.field)
        return Vector(tuple(s * c for c in self.canonical_coords()), self.space)

    def __rmul__(self, scalar):
        return self.__mul__(scalar)

    @classmethod
    def zero(cls, space):
        """The zero vector in ``space``."""
        return cls(tuple(0 for _ in range(space.dim)), space)

    @classmethod
    def from_column_matrix(cls, A, space, basis=None):
        """Build a Vector from an n x 1 Matrix (a column vector).

        The entries become the coordinates in ``basis`` (or the canonical
        basis if ``basis`` is None).
        """
        if A.ncols != 1:
            raise ValueError(
                f"from_column_matrix: expected an n x 1 matrix, "
                f"got {A.nrows} x {A.ncols}")
        if A.nrows != space.dim:
            raise ValueError(
                f"from_column_matrix: {A.nrows} rows, but space has dim "
                f"{space.dim}")
        coords = tuple(A[i, 1] for i in range(1, A.nrows + 1))
        return cls(coords, space, basis=basis)

    def as_column_matrix(self):
        """This Vector's coordinates, as an n x 1 Matrix over space.field."""
        return Matrix([[c] for c in self.coords], field=self.space.field)

    def __eq__(self, other):
        return (isinstance(other, Vector)
                and self.space == other.space
                and self.canonical_coords() == other.canonical_coords())

    def __hash__(self):
        return hash((self.space.dim, self.space.is_dual, self.space.field,
                     tuple(self.canonical_coords())))

    def __repr__(self):
        return f"Vector({self.coords}, {self.space!r})"

    def _repr_latex_(self):
        return self.as_column_matrix()._repr_latex_()


# ---------------------------------------------------------------------------
# LinearMap
# ---------------------------------------------------------------------------

class LinearMap:
    """A named linear map $\\mathbb{Q}^n \\to \\mathbb{Q}^m$.

        LinearMap("T", M, V, W)                # matrix w.r.t canonical bases
        LinearMap("T", M, V, W, dom_basis=B, cod_basis=C)
        LinearMap("T", "x + y, x - y", V, W)   # parsed, domain names generic

    A *linear form* is a :class:`LinearMap` to $\\mathbb{Q}$
    ($=$ ``VectorSpace(1)``).

    The dual map $T^{\\ast} : W^{\\ast} \\to V^{\\ast}$ has matrix $M^\\top$.
    Internally the un-transposed $M$ is stored, so that applying $T^{\\ast}$
    to a form is $\\varphi \\mapsto \\varphi \\circ T$.
    """

    def __init__(self, name, matrix_or_text, domain, codomain,
                 dom_basis=None, cod_basis=None,
                 names=None, _stored_is_primary=True):
        self._name = name
        self.domain = domain
        self.codomain = codomain

        if _stored_is_primary:
            shape     = (codomain.dim, domain.dim)   # m x n
            names_dim = domain.dim                   # column space = domain
        else:
            shape     = (domain.dim, codomain.dim)   # m x n, primary T : V -> W
            names_dim = codomain.dim                 # column space = V

        if isinstance(matrix_or_text, str):
            if not _stored_is_primary:
                raise ValueError("cannot build a dual map from text; "
                                 "use .dual() on the primary map")
            self.names = list(names) if names is not None else _default_names(names_dim)
            pieces = parse_linear(matrix_or_text, self.names)
            if len(pieces) != codomain.dim:
                raise ValueError(
                    f"parsed {len(pieces)} coordinate function(s), "
                    f"expected {codomain.dim}")
            rows = [[pieces[k].get(i, 0) for i in range(domain.dim)]
                    for k in range(codomain.dim)]
            M = Matrix(rows, field=domain.field)
        else:
            self.names = list(names) if names is not None else _default_names(names_dim)
            M = matrix_or_text if isinstance(matrix_or_text, Matrix) \
                else Matrix(matrix_or_text, field=domain.field)

        if M.shape != shape:
            raise ValueError(f"matrix shape {M.shape} incompatible with "
                             f"{shape[1]} -> {shape[0]}")
        self._matrix = M                  # what is STORED (a Matrix)
        self._stored_is_primary = _stored_is_primary
        self.dom_basis = (dom_basis if dom_basis is not None
                          else domain.canonical_basis())
        self.cod_basis = (cod_basis if cod_basis is not None
                          else codomain.canonical_basis())

    def matrix(self):
        """The matrix of this map, as a :class:`Matrix`.

        For a dual map the *stored* matrix is the primary $M$; ``matrix()``
        reports $M^\\top$ (the matrix of the dual map).
        """
        return self._matrix if self._stored_is_primary else self._matrix.T()

    def apply(self, arg):
        if not self.domain.is_element(arg):
            kind = ("a linear form Q^m -> Q" if self.domain.is_dual
                    else "a Vector")
            raise TypeError(f"{self._name}.apply expected {kind}; "
                            f"got {type(arg).__name__}")
        if self.domain.is_dual:
            # self : W* -> V*, stored M : V -> W  (m x n)
            # arg  : W  -> Q, matrix 1 x m
            new_matrix = arg.matrix() * self._matrix         # 1 x n, = arg o T
            return LinearMap(f"{arg._name} \\circ {self._name}",
                             new_matrix, self.codomain.dual(),
                             VectorSpace(1, field=self.codomain.field))
        prod = self.matrix() * Matrix([[c] for c in arg.canonical_coords()],
                                      field=self.codomain.field)
        # Q^1 ≅ Q: a 1-dimensional vector is its single coordinate, a scalar
        if self.codomain.dim == 1 and not self.codomain.is_dual:
            return prod[1, 1]
        return Vector(tuple(prod[i, 1] for i in range(1, prod.nrows + 1)),
                      self.codomain)

    def compose(self, other):
        """``self ∘ other``, for ``other: U → self.domain``.

        Primary maps compose by application; dual maps compose by
        precomposition, so a dual composition is the dual of the reversed
        primary composition: $S^{\\ast} \\circ T^{\\ast} = (T \\circ S)^{\\ast}$.
        """
        if other.codomain != self.domain:
            raise ValueError(f"incompatible spaces in compose: "
                             f"{other.codomain!r} vs {self.domain!r}")
        if self._stored_is_primary and other._stored_is_primary:
            return LinearMap(f"{self._name} \\circ {other._name}",
                             self._matrix * other._matrix,
                             other.domain, self.codomain)
        if not self._stored_is_primary and not other._stored_is_primary:
            return other.dual().compose(self.dual()).dual()
        raise TypeError("cannot compose a primary map with a dual map")

    def dual(self):
        """Return the dual map.  Involution: ``T.dual().dual()`` is ``T``
        up to naming."""
        return LinearMap(f"{self._name}^{{\\ast}}",
                         self._matrix,          # same stored matrix
                         self.codomain.dual(),
                         self.domain.dual(),
                         _stored_is_primary=not self._stored_is_primary)

    def _repr_latex_(self):
        if self._stored_is_primary:
            domstr = self.domain._repr_latex_().strip("$")
            if self.codomain.dim == 1 and not self.codomain.is_dual:
                codstr = "\\mathbb{Q}"
            else:
                codstr = self.codomain._repr_latex_().strip("$")
            largs_m = sp.Matrix([n._sympy if hasattr(n, "_sympy") else n
                                 for n in self.names])
            image_m = self.matrix()._m * largs_m
            largs   = sp.latex(largs_m)
            image   = sp.latex(image_m)
        else:
            m = self.domain.dim                                 # dim W
            domstr = self.domain._repr_latex_().strip("$")      # Q^m\ast
            codstr = self.codomain._repr_latex_().strip("$")    # Q^n\ast
            w_col_m = sp.Matrix(_default_names(m))              # m x 1, W-coords
            largs   = sp.latex(w_col_m) + "^{\\ast}"
            image   = sp.latex(self.matrix()._m * w_col_m) + "^{\\ast}"
        opening = "\\begin{array}{rccl}"
        closing = "\\end{array}"
        return ("$"
                + opening
                + f" {self._name} : &{domstr} & \\longrightarrow & {codstr} "
                + "\\\\\n"
                + f" & {largs} & \\mapsto & {image} "
                + closing
                + "$")
    
    