# test_linalg.py  — stdlib only, no pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
from contextlib import contextmanager
from sympy import Rational, Symbol
from matrix import Matrix
from linalg import VectorSpace, Vector, LinearMap

import sympy as sp
from field import QQ, AlgebraicField
from polynomial import Scalar


@contextmanager
def raises(exc_type):
    try:
        yield
    except exc_type:
        return
    except Exception as e:
        raise AssertionError(
            f"expected {exc_type.__name__}, got {type(e).__name__}: {e!r}")
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


# ----------------------------------------------------------------------
# VectorSpace
# ----------------------------------------------------------------------

def test_dual_is_fresh_and_tagged():
    V = VectorSpace(3)
    Vd = V.dual()
    assert Vd is not V
    assert V.dim == Vd.dim == 3
    assert not V.is_dual
    assert Vd.is_dual
    # involution
    assert V.dual().dual() == V


def test_is_element():
    V = VectorSpace(2)
    Vd = V.dual()
    v = Vector((1, 2), V)
    assert V.is_element(v)
    assert not Vd.is_element(v)
    phi = v.dual()              # LinearMap V -> Q
    assert Vd.is_element(phi)
    assert not V.is_element(phi)


def test_is_basis_primary():
    V = VectorSpace(2)
    e1 = Vector((1, 0), V)
    e2 = Vector((0, 1), V)
    assert V.is_basis([e1, e2])
    assert not V.is_basis([e1, e1])                  # dependent
    assert not V.is_basis([e1])                      # wrong length
    assert not V.is_basis([e1, e2, Vector((3, 4), V)])   # wrong length


def test_is_basis_noncanonical():
    V = VectorSpace(2)
    b1 = Vector((1, 1), V)      # in canonical basis, coords (1,1)
    b2 = Vector((1, -1), V)     # in canonical basis, coords (1,-1)
    assert V.is_basis([b1, b2])
    assert not V.is_basis([b1, b1])


def test_is_basis_dual():
    V = VectorSpace(2)
    # take the canonical basis, dualize
    e1 = Vector((1, 0), V)
    e2 = Vector((0, 1), V)
    f1, f2 = e1.dual(), e2.dual()
    Vd = V.dual()
    assert Vd.is_basis([f1, f2])
    assert not Vd.is_basis([f1, f1])


# ----------------------------------------------------------------------
# Vector
# ----------------------------------------------------------------------

def test_vector_construction():
    V = VectorSpace(2)
    v = Vector((1, 2), V)
    assert v.space is V
    assert v.coords == (Rational(1), Rational(2))
    with raises(ValueError):
        Vector((1,), V)                 # wrong length
    with raises(ValueError):
        Vector((1, 2), V.dual())        # dual space


def test_vector_canonical_coords_identity():
    V = VectorSpace(3)
    v = Vector((1, 2, 3), V)
    assert v.canonical_coords() == (Rational(1), Rational(2), Rational(3))


def test_vector_in_basis_round_trip():
    V = VectorSpace(2)
    B = [Vector((1, 1), V), Vector((1, -1), V)]      # a basis in canonical coords
    v = Vector((3, 5), V)                            # canonical (3, 5)
    v_in_B = v.in_basis(B)
    assert v_in_B.to_canonical() == v
    assert v_in_B.space is V


def test_vector_equality_basis_independent():
    V = VectorSpace(2)
    B = [Vector((1, 1), V), Vector((1, -1), V)]
    v = Vector((3, 5), V)
    w = v.in_basis(B)                        # same vector, B-coordinates
    assert w.basis is B or w.basis == B
    assert v == w
    assert hash(v) == hash(w)


def test_vector_dual_is_form():
    V = VectorSpace(2)
    v = Vector((2, 3), V)
    phi = v.dual()
    assert isinstance(phi, LinearMap)
    assert phi.domain == V
    assert phi.codomain.dim == 1

def test_vector_addition():
    V = VectorSpace(2)
    v = Vector((1, 2), V)
    w = Vector((3, 4), V)
    s = v + w
    assert s.canonical_coords() == (Rational(4), Rational(6), )  # adjust if Scalar tuple
    # simpler:
    assert all(a._sympy == b for a, b in zip(s.canonical_coords(), (4, 6)))


def test_vector_subtraction():
    V = VectorSpace(2)
    v = Vector((3, 5), V)
    w = Vector((1, 2), V)
    s = v - w
    assert all(c._sympy == e for c, e in zip(s.canonical_coords(), (2, 3)))


def test_vector_negation():
    V = VectorSpace(2)
    v = Vector((1, -2), V)
    n = -v
    assert all(c._sympy == e for c, e in zip(n.canonical_coords(), (-1, 2)))


def test_vector_scalar_multiplication():
    V = VectorSpace(2)
    v = Vector((1, 2), V)
    assert all(c._sympy == e for c, e in zip((3 * v).canonical_coords(), (3, 6)))
    assert all(c._sympy == e for c, e in zip((v * 3).canonical_coords(), (3, 6)))


def test_vector_incompatible_spaces():
    V1 = VectorSpace(2)
    V2 = VectorSpace(3)
    with raises(ValueError):
        Vector((1, 2), V1) + Vector((1, 2, 3), V2)


def test_vector_zero():
    V = VectorSpace(3)
    z = Vector.zero(V)
    assert all(c.is_zero() for c in z.coords)
    v = Vector((1, 2, 3), V)
    assert v + z == v


def test_vector_arithmetic_in_extension():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    V = VectorSpace(2, field=K)
    alpha = Scalar(K.generator, K)
    v = Vector((alpha, 1), V)
    w = Vector((1, 1), V)
    s = v + w
    # s = (α + 1, 2)
    s_canon = s.canonical_coords()
    assert (s_canon[0] - (alpha + 1)).is_zero()
    assert s_canon[1]._sympy == 2


# ----------------------------------------------------------------------
# LinearMap
# ----------------------------------------------------------------------

def test_linear_map_from_matrix():
    V = VectorSpace(2)
    W = VectorSpace(3)
    T = LinearMap("T", [[1, 0], [0, 1], [1, 1]], V, W)
    assert T.domain == V and T.codomain == W
    assert isinstance(T.matrix(), Matrix)
    assert T.matrix().shape == (3, 2)


def test_linear_map_from_text():
    V = VectorSpace(2)
    W = VectorSpace(2)
    T = LinearMap("T", "x + y, x - y", V, W)
    assert T.matrix() == Matrix([[1, 1], [1, -1]])


def test_linear_map_shape_check():
    V = VectorSpace(2)
    W = VectorSpace(3)
    with raises(ValueError):
        LinearMap("T", [[1, 2], [3, 4]], V, W)       # 2x2, not 3x2


def test_linear_map_apply_returns_vector():
    V = VectorSpace(2)
    W = VectorSpace(3)
    T = LinearMap("T", [[1, 0], [0, 1], [1, 1]], V, W)
    v = Vector((3, 5), V)
    img = T.apply(v)
    assert isinstance(img, Vector)
    assert img.space == W
    assert img.canonical_coords() == (Rational(3), Rational(5), Rational(8))


def test_form_apply_returns_scalar():
    V = VectorSpace(3)
    v = Vector((1, 2, 3), V)
    w = Vector((4, 5, 6), V)
    result = v.dual().apply(w)
    assert isinstance(result, Rational)              # Q^1 ≅ Q
    assert result == Rational(32)


def test_form_apply_symmetric():
    V = VectorSpace(3)
    v = Vector((1, 2, 3), V)
    w = Vector((4, 5, 6), V)
    assert v.dual().apply(w) == w.dual().apply(v)


def test_linear_map_compose():
    U = VectorSpace(2)
    V = VectorSpace(2)
    W = VectorSpace(2)
    S = LinearMap("S", [[1, 2], [3, 4]], U, V)
    T = LinearMap("T", [[0, 1], [1, 0]], V, W)
    U_map = T.compose(S)
    u = Vector((1, 1), U)
    assert U_map.apply(u).canonical_coords() == \
           T.apply(S.apply(u)).canonical_coords()


def test_dual_map_apply_to_form():
    U = VectorSpace(2)
    V = VectorSpace(2)
    T = LinearMap("T", [[1, 2], [3, 4]], U, V)
    v = Vector((5, 7), V)
    phi = v.dual()                                   # V -> Q
    pre = T.dual().apply(phi)                        # U -> Q
    assert isinstance(pre, LinearMap)
    assert pre.domain == U
    assert pre.codomain.dim == 1
    # phi(T(u)) == (pre)(u)
    u = Vector((11, 13), U)
    assert phi.apply(T.apply(u)) == pre.apply(u)


def test_dual_of_compose_is_reverse_of_duals():
    U = VectorSpace(2)
    V = VectorSpace(2)
    W = VectorSpace(2)
    S = LinearMap("S", [[1, 2], [3, 4]], U, V)
    T = LinearMap("T", [[0, 1], [1, 0]], V, W)
    lhs = T.compose(S).dual()                        # U* <- W*
    rhs = S.dual().compose(T.dual())                 # U* <- V* <- W*
    assert lhs.matrix() == rhs.matrix()


def test_dual_involution():
    V = VectorSpace(2)
    W = VectorSpace(3)
    T = LinearMap("T", [[1, 0], [0, 1], [1, 1]], V, W)
    assert T.dual().dual().matrix() == T.matrix()


# ----------------------------------------------------------------------
# transition_matrix
# ----------------------------------------------------------------------

def test_transition_matrix_identity():
    V = VectorSpace(2)
    B = [Vector((1, 0), V), Vector((0, 1), V)]
    P = V.transition_matrix(B, B)
    assert P == Matrix.identity(2, QQ)


def test_transition_matrix_primary():
    V = VectorSpace(2)
    B1 = [Vector((1, 0), V), Vector((0, 1), V)]
    B2 = [Vector((1, 1), V), Vector((1, -1), V)]
    P = V.transition_matrix(B1, B2)                  # P * v_{B2} = v_{B1}
    # v = (3, 5) in B2 coords corresponds to canonical 3*B2_1 + 5*B2_2
    v = Vector((3, 5), V, basis=B2)
    v_canon = v.canonical_coords()                   # = v_{B1} since B1 is canonical
    Pv = P * Matrix([[3], [5]])
    assert Pv[1, 1] == v_canon[0]
    assert Pv[2, 1] == v_canon[1]


def test_transition_matrix_inverse_relation():
    V = VectorSpace(2)
    B1 = [Vector((1, 0), V), Vector((0, 1), V)]
    B2 = [Vector((1, 1), V), Vector((1, -1), V)]
    P12 = V.transition_matrix(B1, B2)
    P21 = V.transition_matrix(B2, B1)
    assert P12 * P21 == Matrix.identity(2, QQ)


def test_transition_matrix_dual_is_transpose():
    V = VectorSpace(2)
    B1 = [Vector((1, 0), V), Vector((0, 1), V)]
    B2 = [Vector((1, 1), V), Vector((1, -1), V)]
    P = V.transition_matrix(B1, B2)                  # primary
    Vd = V.dual()
    f1 = [b.dual() for b in B1]
    f2 = [b.dual() for b in B2]
    Q = Vd.transition_matrix(f1, f2)                 # dual
    assert Q == P.T()


def test_transition_matrix_error_on_non_basis():
    V = VectorSpace(2)
    B1 = [Vector((1, 0), V), Vector((0, 1), V)]
    Bad = [Vector((1, 1), V), Vector((2, 2), V)]     # dependent
    with raises(ValueError):
        V.transition_matrix(B1, Bad)


# ----------------------------------------------------------------------
# LaTeX
# ----------------------------------------------------------------------

def test_latex_space():
    V = VectorSpace(3)
    assert V._repr_latex_() == "$\\mathbb{Q}^{3}$"
    assert V.dual()._repr_latex_() == "$\\mathbb{Q}^{3\\ast}$"


def test_latex_vector_is_wrapped():
    V = VectorSpace(2)
    v = Vector((1, 2), V)
    tex = v._repr_latex_()
    assert tex.startswith("$") and tex.endswith("$")


def test_latex_linear_map_is_wrapped_and_safe():
    V = VectorSpace(2)
    W = VectorSpace(2)
    T = LinearMap("T", [[1, -2], [3, 4]], V, W)
    tex = T._repr_latex_()
    assert tex.startswith("$") and tex.endswith("$")
    assert "\\mapsto" in tex
    # Markdown-safe: no row begins with a bare dash
    inner = tex.strip("$")
    for line in inner.split("\n"):
        stripped = line.strip()
        assert not (stripped and stripped.startswith("-")), \
            f"row begins with '-': {stripped!r}"


def test_vector_space_field_defaults_to_qq():
    V = VectorSpace(3)
    assert V.field is QQ


def test_vector_space_field_explicit_and_dual():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    V = VectorSpace(2, field=K)
    assert V.field is K
    assert V.dual().field is K


def test_vector_coords_are_scalars():
    V = VectorSpace(2)
    v = Vector((1, 2), V)
    assert all(isinstance(c, Scalar) for c in v.coords)
    assert v.coords[0].field == QQ


def test_vector_coords_in_algebraic_field():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    V = VectorSpace(2, field=K)
    alpha = Scalar(K.generator, K)
    v = Vector((alpha, 1), V)
    assert v.coords[0].field is K
    assert v.coords[1].field is K


# def test_vector_display_algebraic_uses_alias():
#     x = sp.Symbol("x")
#     K = AlgebraicField(x**2 - 2)
#     V = VectorSpace(2, field=K)
#     alpha = Scalar(K.generator, K)
#     v = Vector((alpha, 1), V)
#     tex = v._repr_latex_()
#     assert "\\alpha" in tex
#     assert "CRootOf" not in tex


# def test_matrix_display_algebraic_uses_alias():
#     x = sp.Symbol("x")
#     K = AlgebraicField(x**2 - 2)
#     alpha = Scalar(K.generator, K)
#     M = Matrix([[alpha, 1], [1, 0]], field=K)
#     tex = M._repr_latex_()
#     assert "\\alpha" in tex
#     assert "CRootOf" not in tex


def test_vector_from_to_column_matrix_roundtrip():
    V = VectorSpace(3)
    v = Vector((4, 5, 6), V)
    A = v.as_column_matrix()
    assert A.shape == (3, 1)
    assert Vector.from_column_matrix(A, V) == v

def test_vector_list_is_accepted():
    from linalg import VectorSpace, Vector, VectorList
    V = VectorSpace(2)
    e1 = Vector((1, 0), V)
    e2 = Vector((0, 1), V)
    vl = VectorList([e1, e2])
    assert V.is_basis(vl)
    assert V.is_basis([e1, e2])              # list also works
    # both return the same result
    assert (V.coordinates_matrix(vl)
            == V.coordinates_matrix([e1, e2]))


def test_canonical_basis_returns_vectorlist():
    from linalg import VectorSpace, VectorList
    V = VectorSpace(3)
    B = V.canonical_basis()
    assert isinstance(B, VectorList)
    assert len(B) == 3
    assert V.is_basis(B)


def test_subspace_basis_returns_vectorlist():
    from linalg import VectorSpace, Vector, VectorList
    V = VectorSpace(3)
    S = V.subspace([Vector((1, 0, 0), V), Vector((0, 1, 0), V)])
    assert isinstance(S.basis(), VectorList)


def test_vector_list_display():
    from linalg import VectorSpace, Vector, VectorList
    V = VectorSpace(2)
    vl = VectorList([Vector((1, 0), V), Vector((0, 1), V)])
    tex = vl._repr_latex_()
    assert tex.startswith("$") and tex.endswith("$")
    assert "\\left(" in tex

def test_vector_list_empty():
    from linalg import VectorList
    vl = VectorList.empty()
    assert len(vl) == 0
    assert list(vl) == []


def test_vector_list_append():
    from linalg import VectorSpace, Vector, VectorList
    V = VectorSpace(2)
    vl = VectorList.empty()
    v = Vector((1, 0), V)
    vl.append(v)
    assert len(vl) == 1
    assert vl[0] == v


def test_vector_list_add():
    from linalg import VectorSpace, Vector, VectorList
    V = VectorSpace(2)
    e1 = Vector((1, 0), V)
    e2 = Vector((0, 1), V)
    vl1 = VectorList([e1])
    vl2 = VectorList([e2])
    vl3 = vl1 + vl2
    assert len(vl3) == 2
    assert vl3[0] == e1
    assert vl3[1] == e2


def test_vector_list_contains():
    from linalg import VectorSpace, Vector, VectorList
    V = VectorSpace(2)
    e1 = Vector((1, 0), V)
    e2 = Vector((0, 1), V)
    vl = VectorList([e1])
    assert e1 in vl
    assert e2 not in vl


def test_subspace_basis_is_copy():
    from linalg import VectorSpace, Vector
    V = VectorSpace(2)
    S = V.subspace([Vector((1, 0), V)])
    b1 = S.basis()
    b2 = S.basis()
    assert b1 is not b2                       # separate copies
    b1.append(Vector((0, 1), V))              # mutate b1
    assert len(S.basis()) == 1                 # S unchanged


# ----------------------------------------------------------------------
# minimal runner
# ----------------------------------------------------------------------

if __name__ == "__main__":
    failed = 0
    total = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            total += 1
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:
                failed += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{total - failed}/{total} passed")
    sys.exit(1 if failed else 0)