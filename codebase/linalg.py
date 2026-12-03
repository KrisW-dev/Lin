"""
Linear algebra of column vectors over a field (default $\\mathbb{Q}$),
with exact SymPy arithmetic.

Author: K.Worytkiewicz
"""
import sympy as sp

from parser import parse_linear
from matrix import Matrix


# ---------------------------------------------------------------------------
# Default display names
# ---------------------------------------------------------------------------

def _default_names(n):
    """Generic display names for Q^n: ``x, y, z`` for n <= 3, else
    ``x1, ..., xn``."""
    if n == 2:
        return list(sp.symbols("x y"))
    if n == 3:
        return list(sp.symbols("x y z"))
    return list(sp.symbols(f"x1:{n+1}"))


# ---------------------------------------------------------------------------
# VectorList — list of Vectors, with a display
# ---------------------------------------------------------------------------

class VectorList:
    def __init__(self, vlist=None):
        self._vlist = list(vlist) if vlist is not None else []

    @classmethod
    def empty(cls):
        return cls([])

    def __iter__(self):
        return iter(self._vlist)

    def __len__(self):
        return len(self._vlist)

    def __getitem__(self, i):
        return self._vlist[i]

    def __contains__(self, v):
        return v in self._vlist

    def __add__(self, other):
        if not isinstance(other, VectorList):
            other = _as_vector_list(other)
        return VectorList(self._vlist + other.to_list())

    def to_list(self):
        return list(self._vlist)

    def append(self, v):
        """Append v in place.  Note: VectorList is mutable; callers that
        want to preserve the original should copy first
        (VectorList(vl.to_list()))."""
        self._vlist.append(v)

    def extend(self, vs):
        """Extend in place with an iterable of Vectors."""
        vs = _as_vector_list(vs)
        self._vlist.extend(vs.to_list())

    def __repr__(self):
        return f"VectorList({self._vlist!r})"

    def _repr_latex_(self):
        if not self._vlist:
            return "$\\left(\\right)$"
        parts = [v.as_column_matrix()._stripped_repr_latex()
                 for v in self._vlist]
        return "$\\left(" + ",\\, ".join(parts) + "\\right)$"

def _as_vector_list(vectors):
    """Coerce a list / VectorList to a VectorList (idempotent)."""
    if isinstance(vectors, VectorList):
        return vectors
    return VectorList(vectors)


# ---------------------------------------------------------------------------
# VectorSpace
# ---------------------------------------------------------------------------

class VectorSpace:
    """$\\mathbb{Q}^n$ (or an extension), with an implementation marker
    ``is_dual`` (column vectors vs linear forms) and a coefficient
    ``field`` (default QQ; provision for future ring/module
    generalisation)."""

    def __init__(self, n, is_dual=False, field=None):
        from field import QQ
        self.dim = n
        self.is_dual = is_dual
        self.field = field if field is not None else QQ

    def dual(self):
        """A *fresh* :class:`VectorSpace` isomorphic to ``self``, tag
        flipped.  $E$ and $E^{\\ast}$ are isomorphic but not identical."""
        return VectorSpace(self.dim, is_dual=not self.is_dual,
                           field=self.field)

    def iso_class(self):
        """The canonical representative of the isomorphism class of this
        space.  In finite dimension, a vector space is determined up to
        isomorphism by its dimension over its field.  The duality tag is
        forgotten (V and V* are isomorphic)."""
        return VectorSpace(self.dim, field=self.field)

    def canonical_basis(self):
        """The canonical basis of this space, as a VectorList
        (or, for a dual space, a VectorList-shaped list of LinearMaps —
        note: the current implementation returns a plain list for the
        dual case, consistent with the deferred-dual policy)."""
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
        return VectorList(basis)

    def is_element(self, obj):
        """True iff ``obj`` is an element of this space, in this space's
        representation (a Vector for primary, a linear form for dual)."""
        if self.is_dual:
            return (isinstance(obj, LinearMap)
                    and obj.domain.dim == self.dim
                    and not obj.domain.is_dual
                    and obj.codomain.dim == 1)
        return isinstance(obj, Vector) and obj.space.dim == self.dim

    def coordinates_matrix(self, vectors):
        """The n x n Matrix whose columns (primary) or rows (dual) are
        the coordinate vectors of ``vectors`` w.r.t. the canonical basis.

        Accepts a list or a VectorList.  Raises ValueError if
        ``len(vectors) != dim``."""
        vectors = _as_vector_list(vectors)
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

        Pure predicate: returns False on wrong length.  Accepts a list or
        a VectorList."""
        vectors = _as_vector_list(vectors)
        if len(vectors) != self.dim:
            return False
        return self.coordinates_matrix(vectors).det() != 0

    def transition_matrix(self, B1, B2):
        """Transition matrix from ``B1`` to ``B2``.

        For a primary space: the Matrix ``P`` such that, for every vector
        ``v``, ``P * v_in_B2_coords == v_in_B1_coords``.
        Equivalently ``P = M1^{-1} * M2``, where ``M_i`` has the
        coordinates of ``B_i`` as columns.

        For a dual space (linear forms): the Matrix ``Q`` such that, for
        every form ``phi``, ``Q * phi_in_B1dual_coords
        == phi_in_B2dual_coords``.  If ``P`` is the primary transition
        from ``B1`` to ``B2``, then ``Q = P^T``.  (Forms act by
        precomposition, so the arrow reverses.)

        Accepts lists or VectorLists.  Raises ValueError if either basis
        is not a basis."""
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

    def subspace(self, vectors):
        """The subspace of self spanned by ``vectors`` (list or
        VectorList).

        Primary spaces only in Stage 1; dual subspaces are deferred."""
        if self.is_dual:
            raise NotImplementedError(
                "subspace: dual subspaces are deferred (Stage 2)")
        vectors = _as_vector_list(vectors)
        for v in vectors:
            if not isinstance(v, Vector) or v.space != self:
                raise ValueError(
                    f"subspace: expected Vectors in {self!r}, got {v!r}")
        if len(vectors) == 0:
            return Subspace(self, VectorList([]))
        M = Matrix([list(v.canonical_coords()) for v in vectors],
                   field=self.field).T()
        _, pivots = M.rref()
        basis = [Vector.from_column_matrix(M.col(j), self) for j in pivots]
        return Subspace(self, VectorList(basis))

    def sum(self, S, T):
        if S.ambient != self or T.ambient != self:
            raise ValueError("sum: subspaces must share this ambient space")
        return self.subspace(S.basis() + T.basis())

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
    """An element of Q^n (or of an extension), with coordinates w.r.t.
    a specified basis.  Coordinates are Scalars over ``space.field``."""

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
        basis = (self.basis if self.basis is not None
                 else self.space.canonical_basis())
        P = Matrix([list(b.coords) for b in basis],
                   field=self.space.field).T()
        v = Matrix([[c] for c in self.coords], field=self.space.field)
        result = P * v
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
        """The linear form v* : w ↦ ⟨v*, w⟩, as a LinearMap Q^n → Q.
        Its matrix() is v^T ∈ Q^{1 × n}; displayed as a starred column."""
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
        """Build a Vector from an n x 1 Matrix (a column vector)."""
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
# Subspace
# ---------------------------------------------------------------------------

class Subspace:
    """A subspace of a VectorSpace, given by a basis.

    Primary spaces only (is_dual=False) in Stage 1; dual subspaces are
    deferred.  The basis is stored as a VectorList of Vectors, all in
    the ambient space."""

    def __init__(self, ambient, basis):
        # basis = [] -> the zero subspace {0}, by the convention that the
        # span of the empty set is {0} (the empty sum).  To get the ambient
        # space V as a subspace, use V.subspace(V.canonical_basis()).
        if ambient.is_dual:
            raise NotImplementedError(
                "Subspace: dual subspaces are deferred (Stage 2)")
        if not isinstance(ambient, VectorSpace):
            raise TypeError("Subspace: ambient must be a VectorSpace")
        basis = _as_vector_list(basis)
        for b in basis:
            if b.space != ambient:
                raise ValueError(
                    f"Subspace: basis vector in {b.space!r} is not "
                    f"in ambient {ambient!r}")
        if len(basis) > 0:
            M = Matrix([list(b.canonical_coords()) for b in basis],
                       field=ambient.field).T()
            r = M.rank()
            basis = VectorList(basis.to_list()[:r])
        else:
            basis = VectorList([])
        self.ambient = ambient
        self._basis = basis

    @property
    def dim(self):
        return len(self._basis)

    def basis(self):
        """The basis of this subspace, as a VectorList (a fresh copy)."""
        return VectorList(self._basis.to_list())

    def iso_class(self):
        """The canonical representative of the isomorphism class of this
        subspace: a d-dimensional space over the ambient's field, where
        d is this subspace's dimension.  The duality tag of the ambient
        is forgotten (as for VectorSpace.iso_class)."""
        return VectorSpace(self.dim, field=self.ambient.field)

    def contains(self, v):
        """True iff v is a linear combination of the basis vectors."""
        if not isinstance(v, Vector) or v.space != self.ambient:
            return False
        if self.dim == 0:
            return all(c.is_zero() for c in v.canonical_coords())
        M = Matrix([list(b.canonical_coords()) for b in self._basis],
                   field=self.ambient.field).T()
        N = M.augment(v.as_column_matrix())
        return N.rank() == M.rank()

    def __eq__(self, other):
        if not isinstance(other, Subspace):
            return NotImplemented
        if other.ambient != self.ambient:
            return False
        if self.dim != other.dim:
            return False
        if self.dim == 0:
            return True
        combined = self._basis.to_list() + other._basis.to_list()
        M = Matrix([list(b.canonical_coords()) for b in combined],
                   field=self.ambient.field).T()
        return M.rank() == self.dim

    # __hash__ deliberately not defined: equal subspaces may have different
    # bases, so a basis-based hash would be inconsistent with __eq__.  If
    # hashing is needed, hash the RREF canonical form of the column space.

    def __add__(self, other):
        if not isinstance(other, Subspace):
            return NotImplemented
        if other.ambient != self.ambient:
            raise ValueError(
                f"subspace addition: different ambient spaces "
                f"{self.ambient!r} vs {other.ambient!r}")
        return self.ambient.sum(self, other)

    def intersection(self, other):
        r"""The intersection $S \cap T$ of two subspaces, as a :class:`Subspace`.

        **Algorithm.**  Let $B_S = (s_1, \ldots, s_k)$ be a basis of $S$
        and $B_T = (t_1, \ldots, t_l)$ a basis of $T$, both viewed as
        columns of matrices

        $$
            B_S = \begin{pmatrix} s_1 & \cdots & s_k \end{pmatrix} \in \mathbb{Q}^{n \times k},
            \qquad
            B_T = \begin{pmatrix} t_1 & \cdots & t_l \end{pmatrix} \in \mathbb{Q}^{n \times l}.
        $$

        A vector $v$ lies in $S \cap T$ iff there exist coordinate vectors
        $x \in \mathbb{Q}^k$ and $y \in \mathbb{Q}^l$ with

        $$
            v = B_S\, x = B_T\, y.
        $$

        Equivalently, $(x, y) \in \mathbb{Q}^{k+l}$ lies in the kernel of
        the block matrix

        $$
            M = \begin{pmatrix} B_S & -B_T \end{pmatrix} \in \mathbb{Q}^{n \times (k+l)}.
        $$

        So:

        1. Form $M = [\,B_S \mid -B_T\,]$.
        2. Compute a basis of $\ker M$; each kernel vector is a pair
        $(x, y) \in \mathbb{Q}^k \times \mathbb{Q}^l$ with $B_S\, x = B_T\, y$.
        3. Map each kernel vector back through $B_S$: the vectors
        $B_S\, x$ span $S \cap T$.
        4. Trim to a basis (the :class:`Subspace` constructor does this via
        a rank computation).

        **Edge cases.**  If $S = \{0\}$ or $T = \{0\}$, the intersection is
        $\{0\}$; we short-circuit.  If $S \subseteq T$ or $T \subseteq S$,
        the algorithm returns the smaller subspace (the kernel of $M$ is
        large enough that the spanning set produces the whole smaller
        subspace).

        **Ambient.**  Both subspaces must share an ambient space; a
        :class:`ValueError` is raised otherwise.  Only primary spaces
        (``is_dual=False``) are supported in Stage 1.

        **Example.**

        >>> V = VectorSpace(3)
        >>> e1 = Vector((1, 0, 0), V); e2 = Vector((0, 1, 0), V)
        >>> S = V.subspace([e1, e2])           # the xy-plane
        >>> T = V.subspace([e2])               # the y-axis
        >>> S.intersection(T).dim
        1
        """
        if not isinstance(other, Subspace):
            return NotImplemented
        if other.ambient != self.ambient:
            raise ValueError(
                f"intersection: different ambient spaces "
                f"{self.ambient!r} vs {other.ambient!r}")
        if self.dim == 0 or other.dim == 0:
            return Subspace(self.ambient, VectorList.empty())
        n = self.ambient.dim
        k, l = self.dim, other.dim
        # [B_S | -B_T], n x (k+l)
        cols = ([list(b.canonical_coords()) for b in self._basis]
                + [[-c for c in b.canonical_coords()] for b in other._basis])
        M = Matrix(cols, field=self.ambient.field).T()
        # kernel of M: (k+l) x 1 columns, coordinates (x; y)
        ker = M.nullspace()
        if not ker:
            return Subspace(self.ambient, VectorList.empty())
        # B_S as an n x k matrix
        BS = Matrix([list(b.canonical_coords()) for b in self._basis],
                    field=self.ambient.field).T()
        basis = []
        for v in ker:
            # first k coords are x; intersection point is B_S . x
            x = Matrix([[v[i, 1]] for i in range(1, k + 1)],
                    field=self.ambient.field)
            vec = BS * x                                 # n x 1
            basis.append(Vector.from_column_matrix(vec, self.ambient))
        return Subspace(self.ambient, VectorList(basis))

    def is_direct_with(self, other):
        """True iff S ∩ T = {0} (the sum is direct)."""
        if not isinstance(other, Subspace):
            return NotImplemented
        if other.ambient != self.ambient:
            raise ValueError(
                f"is_direct_with: different ambient spaces")
        return self.intersection(other).dim == 0

    def is_supplementary(self, other):
        """True iff S ⊕ T = V, i.e. S + T = V and S ∩ T = {0}."""
        if not isinstance(other, Subspace):
            return NotImplemented
        if other.ambient != self.ambient:
            raise ValueError(
                f"is_supplementary: different ambient spaces")
        return (self.dim + other.dim == self.ambient.dim
                and self.intersection(other).dim == 0)

    def direct_sum(self, other):
        """S ⊕ T, if S ∩ T = {0}.  Raises otherwise."""
        if not self.is_direct_with(other):
            raise ValueError(
                f"direct_sum: intersection is non-trivial "
                f"(dim = {self.intersection(other).dim})")
        return self + other

    def supplement(self):
        """
            A subspace T of the ambient with S ⊕ T = ambient.

            Greedy algorithm (just basis completion)     
        """
        ambient = self.ambient
        if self.dim == ambient.dim:
            return Subspace(ambient, VectorList.empty())    # S = V, T = {0}
        if self.dim == 0:
            return Subspace(ambient, ambient.canonical_basis())   # S = {0}, T = V
        # Build [B_S | e_1 | ... | e_n], find the pivot columns past the
        # first k.  Those pivot columns give a supplement.
        BS = [list(b.canonical_coords()) for b in self._basis]
        Es = [list(e.canonical_coords()) for e in ambient.canonical_basis()]
        M = Matrix(BS + Es, field=ambient.field).T()        # n x (k+n)
        _, pivots = M.rref()
        # pivot columns > k+1 (i.e. > len(BS)) point to e_j's that
        # are independent of B_S; take those
        new_basis = []
        for p in pivots:
            if p > len(BS):
                # p is a 1-based index into [BS | Es]; Es starts at len(BS)+1
                e = Es[p - len(BS) - 1]
                new_basis.append(Vector(tuple(e), ambient))
        return Subspace(ambient, VectorList(new_basis))

    def __repr__(self):
        return f"Subspace({self.ambient!r}, {self._basis!r})"

    def _repr_latex_(self):
        if self.dim == 0:
            return "$\\{0\\}$"
        parts = [b.as_column_matrix()._stripped_repr_latex()
                 for b in self._basis]
        inner = ",\\, ".join(parts)
        return (f"$\\operatorname{{span}}\\left\\{{{inner}\\right\\}}$")


# ---------------------------------------------------------------------------
# LinearMap
# ---------------------------------------------------------------------------

def ker(f):
    return f.kernel()

def im(f):
    return f.image()


class LinearMap:
    """A named linear map Q^n → Q^m.

        LinearMap("T", M, V, W)
        LinearMap("T", M, V, W, dom_basis=B, cod_basis=C)
        LinearMap("T", "x + y, x - y", V, W)

    A *linear form* is a LinearMap to Q (= VectorSpace(1)).

    The dual map T* : W* → V* has matrix M^T.  Internally the
    un-transposed M is stored, so that applying T* to a form is
    φ ↦ φ ∘ T.
    """

    def __init__(self, name, matrix_or_text, domain, codomain,
                 dom_basis=None, cod_basis=None,
                 names=None, _stored_is_primary=True):

        if domain.field != codomain.field:
            raise ValueError(
                f"LinearMap {name!r}: domain over {domain.field!r}, "
                f"codomain over {codomain.field!r}")

        self._name = name
        self.domain = domain
        self.codomain = codomain

        if _stored_is_primary:
            shape = (codomain.dim, domain.dim)
            names_dim = domain.dim
        else:
            shape = (domain.dim, codomain.dim)
            names_dim = codomain.dim

        if isinstance(matrix_or_text, str):
            if not _stored_is_primary:
                raise ValueError("cannot build a dual map from text; "
                                 "use .dual() on the primary map")
            self.names = (list(names) if names is not None
                          else _default_names(names_dim))
            pieces = parse_linear(matrix_or_text, self.names)
            if len(pieces) != codomain.dim:
                raise ValueError(
                    f"parsed {len(pieces)} coordinate function(s), "
                    f"expected {codomain.dim}")
            rows = [[pieces[k].get(i, 0) for i in range(domain.dim)]
                    for k in range(codomain.dim)]
            M = Matrix(rows, field=domain.field)
        else:
            self.names = (list(names) if names is not None
                          else _default_names(names_dim))
            M = (matrix_or_text if isinstance(matrix_or_text, Matrix)
                 else Matrix(matrix_or_text, field=domain.field))

        if M.shape != shape:
            raise ValueError(f"matrix shape {M.shape} incompatible with "
                             f"{shape[1]} -> {shape[0]}")
        self._matrix = M
        self._stored_is_primary = _stored_is_primary
        self.dom_basis = (dom_basis if dom_basis is not None
                          else domain.canonical_basis())
        self.cod_basis = (cod_basis if cod_basis is not None
                          else codomain.canonical_basis())

    def matrix(self):
        """The matrix of this map, as a Matrix.  For a dual map the
        stored matrix is the primary M; matrix() reports M^T."""
        return self._matrix if self._stored_is_primary else self._matrix.T()

    def apply(self, arg):
        if not self.domain.is_element(arg):
            kind = ("a linear form Q^m -> Q" if self.domain.is_dual
                    else "a Vector")
            raise TypeError(f"{self._name}.apply expected {kind}; "
                            f"got {type(arg).__name__}")
        if self.domain.is_dual:
            new_matrix = arg.matrix() * self._matrix
            return LinearMap(f"{arg._name} \\circ {self._name}",
                             new_matrix, self.codomain.dual(),
                             VectorSpace(1, field=self.codomain.field))
        prod = self.matrix() * Matrix([[c] for c in arg.canonical_coords()],
                                      field=self.codomain.field)
        if self.codomain.dim == 1 and not self.codomain.is_dual:
            return prod[1, 1]
        return Vector(tuple(prod[i, 1] for i in range(1, prod.nrows + 1)),
                      self.codomain)

    def compose(self, other):
        """self ∘ other, for other : U → self.domain.

        Primary maps compose by application; dual maps compose by
        precomposition: (S∘T)* = T* ∘ S*.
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
        """The dual map.  Involution: T.dual().dual() is T up to naming."""
        return LinearMap(f"{self._name}^{{\\ast}}",
                         self._matrix,
                         self.codomain.dual(),
                         self.domain.dual(),
                         _stored_is_primary=not self._stored_is_primary)

    def kernel(self):
        """The kernel of this map, as a Subspace of the domain."""
        ker = self._matrix.nullspace()
        dom = self.domain
        basis = [Vector.from_column_matrix(col, dom) for col in ker]
        return Subspace(dom, VectorList(basis))

    def image(self):
        """The image of this map, as a Subspace of the codomain."""
        im = self._matrix.columnspace()
        cod = self.codomain
        basis = [Vector.from_column_matrix(col, cod) for col in im]
        return Subspace(cod, VectorList(basis))

    def __pow__(self, n):
        V = self.domain
        if V != self.codomain:
            raise ValueError("pow: not an endomorphism")
        if n < 0:
            raise ValueError("pow: negative powers not supported for now")
        return LinearMap(f"{self._name}^{n}", self.matrix() ** n, V, V)

    def __add__(self, other):
        V = self.domain
        W = self.codomain
        if V != other.domain or W != other.codomain:
            raise ValueError("add: not in the same homset")
        return LinearMap(f"{self._name}+{other._name}",
                         self.matrix() + other.matrix(), V, W)

    def _repr_latex_(self):
        if self._stored_is_primary:
            domstr = self.domain._repr_latex_().strip("$")
            if self.codomain.dim == 1 and not self.codomain.is_dual:
                codstr = "\\mathbb{Q}"
            else:
                codstr = self.codomain._repr_latex_().strip("$")
            largs_m = sp.Matrix(
                [n._sympy if hasattr(n, "_sympy") else n for n in self.names])
            largs = sp.latex(largs_m)
            image_m = self.matrix()._m * largs_m
            image = ("\\left[\\begin{array}{l}"
                     + "\\\\".join([sp.latex(c) for c in image_m])
                     + "\\end{array}\\right]")
        else:
            m = self.domain.dim
            domstr = self.domain._repr_latex_().strip("$")
            codstr = self.codomain._repr_latex_().strip("$")
            w_col_m = sp.Matrix(_default_names(m))
            largs = sp.latex(w_col_m) + "^{\\ast}"
            image = sp.latex(self.matrix()._m * w_col_m) + "^{\\ast}"
        return ("$\\begin{array}{rccl}"
                + f" {self._name} : &{domstr} & \\longrightarrow & {codstr} "
                + "\\\\\n"
                + f" & {largs} & \\mapsto & {image} "
                + "\\end{array}$")