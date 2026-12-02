# test_matrix.py  — stdlib only, no pytest required

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
import warnings
from contextlib import contextmanager
from sympy import Integer, Rational, symbols
from field import QQ
from matrix import Matrix, E


# ----------------------------------------------------------------------
# helpers replacing pytest.raises / pytest.warns
# ----------------------------------------------------------------------

@contextmanager
def raises(exc_type, match=None):
    try:
        yield
    except exc_type as e:
        if match is not None and match not in str(e):
            raise AssertionError(
                f"expected {exc_type.__name__} matching {match!r}, "
                f"got message {str(e)!r}"
            )
        return
    except Exception as e:
        raise AssertionError(
            f"expected {exc_type.__name__}, got {type(e).__name__}: {e!r}"
        )
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


@contextmanager
def warns(category=UserWarning):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught
    if not any(issubclass(w.category, category) for w in caught):
        raise AssertionError(f"expected a {category.__name__}, none emitted")


# ----------------------------------------------------------------------
# construction & indexing
# ----------------------------------------------------------------------

def test_construction_and_exactness():
    A = Matrix([[1, 2], [3, 4]])
    assert A.nrows == 2 and A.ncols == 2 and A.shape == (2, 2)
    assert A[1, 1] == Integer(1)
    assert A[2, 1] == Integer(3)

    with raises(TypeError):
        Matrix([[1.0, 2]])
    with raises(TypeError):
        A[1, 1] = 0.5


def test_one_based_indexing():
    A = Matrix([[1, 2, 3], [4, 5, 6]])
    assert A[1, 1] == 1
    assert A[2, 3] == 6
    A[1, 2] = 20
    A[2, 2] = 50
    assert A[1, 2] == 20
    assert A[2, 2] == 50
    # linear (row-major) access
    assert A[4] == 4
    A[5] = 99
    assert A[2, 2] == 99


def test_no_call_syntax():
    A = Matrix([[1, 2], [3, 4]])
    assert not callable(A)


def test_row_col():
    A = Matrix([[1, 2, 3], [4, 5, 6]])
    assert A.row(1).shape == (1, 3)
    assert A.row(1)[1, 2] == 2
    assert A.col(3).shape == (2, 1)
    assert A.col(3)[2, 1] == 6


# ----------------------------------------------------------------------
# arithmetic
# ----------------------------------------------------------------------

def test_arithmetic_returns_wrapped_matrix():
    A = Matrix([[1, 2], [3, 4]])
    B = Matrix([[0, 1], [1, 0]])
    for M in (A + B, A - B, A * B, A @ B, -A, A ** 2, 2 * A, A * 2):
        assert isinstance(M, Matrix)
    assert (A + B)[1, 1] == 1
    assert (A * B)[1, 2] == 1
    assert (A ** 2)[1, 1] == 7
    assert (2 * A)[2, 2] == 8


def test_pow_minus_one_is_inverse():
    A = Matrix([[1, 2], [3, 4]])
    assert A ** -1 == A.inv()
    assert A ** -1 == Matrix([[-2, 1], [Rational(3, 2), Rational(-1, 2)]])


# ----------------------------------------------------------------------
# linear algebra
# ----------------------------------------------------------------------

def test_transpose_det_inv():
    A = Matrix([[1, 2], [3, 4]])
    assert A.T()[1, 2] == 3
    assert A.det() == -2
    Ainv = A.inv()
    assert Ainv[1, 1] == -2
    assert Ainv[2, 2] == Rational(-1, 2)


def test_inv_returns_wrapped_matrix():
    A = Matrix([[1, 2], [3, 4]])
    Ainv = A.inv()
    assert isinstance(Ainv, Matrix)
    tex = Ainv._repr_latex_()
    assert tex.startswith("$") and tex.endswith("$")
    assert "\\\\\n" in tex
    assert "\\frac" in tex


def test_inv_singular_raises():
    with raises(ValueError):
        Matrix([[1, 2], [2, 4]]).inv()


def test_inv_symbolic_warns():
    a = symbols('a')
    with warns(UserWarning):
        Matrix([[a, 0], [0, 1]]).inv()


def test_rref_and_echelon():
    A = Matrix([[1, 2, 3], [4, 5, 6]])
    R, pivots = A.rref()
    assert pivots == [1, 2], f"got pivots {pivots}"

    A2 = Matrix([[0, 1, 2], [1, 0, 3]])
    E, pivots2 = A2.echelon_form()
    assert pivots2 == [1, 2], f"got pivots {pivots2}"
    # E = [[1,0,3],[0,1,2]]
    assert E[1, 1] != 0
    assert E[2, 1] == 0
    assert E[2, 2] != 0


def test_rref_singular_square_raises():
    with raises(ValueError):
        Matrix([[1, 2], [2, 4]]).rref()


# ----------------------------------------------------------------------
# identity / zero
# ----------------------------------------------------------------------

def test_identity_and_zero():
    I = Matrix.identity(3, QQ)
    assert I.shape == (3, 3)
    for i in range(1, 4):
        for j in range(1, 4):
            assert I[i, j] == (1 if i == j else 0)

    Z = Matrix.zero(2, 3, QQ)
    assert Z.shape == (2, 3)
    for i in range(1, 3):
        for j in range(1, 4):
            assert Z[i, j] == 0

    Zsq = Matrix.zero(2, 2, QQ)
    assert Zsq.shape == (2, 2)

    A = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert A * Matrix.identity(3, QQ) == A
    assert Matrix.zero(3, 3, QQ) * A == Matrix.zero(3, 3, QQ)


# ----------------------------------------------------------------------
# augment / stack
# ----------------------------------------------------------------------

def test_augment_separator():
    A = Matrix([[1, 2], [3, 4]])
    b = Matrix([[5], [6]])
    M = A.augment(b)
    assert M.shape == (2, 3)
    assert M._aug_cols == [2]
    assert M[1, 3] == 5
    M2 = M.augment(Matrix([[7], [8]]))
    assert M2._aug_cols == [2, 3]


def test_stack_separator():
    A = Matrix([[1, 2]])
    B = Matrix([[3, 4]])
    M = A.stack(B)
    assert M.shape == (2, 2)
    assert M._stack_rows == [1]
    M2 = M.stack(Matrix([[5, 6]]))
    assert M2._stack_rows == [1, 2]


def test_augment_shape_mismatch():
    with raises(ValueError):
        Matrix([[1, 2]]).augment(Matrix([[1], [2]]))


def test_stack_shape_mismatch():
    with raises(ValueError):
        Matrix([[1, 2]]).stack(Matrix([[1, 2, 3]]))


def test_transvection_on_augmented():
    A = Matrix([[1, 2], [3, 4]])
    b = Matrix([[5], [6]])
    M = A.augment(b)
    for j in range(1, M.ncols + 1):
        M[2, j] = M[2, j] - 3 * M[1, j]
    assert M._aug_cols == [2]
    assert M[2, 1] == 0 and M[2, 2] == -2 and M[2, 3] == -9


# ----------------------------------------------------------------------
# LaTeX
# ----------------------------------------------------------------------

def test_latex_contains_array_and_bar():
    A = Matrix([[1, 2], [3, 4]])
    assert "\\begin{array}{rr}" in A._repr_latex_()
    M = A.augment(Matrix([[5], [6]]))
    assert "\\begin{array}{rr|r}" in M._repr_latex_()


def test_latex_hlines_for_stack():
    A = Matrix([[1, 2]])
    B = Matrix([[3, 4]])
    plain = A.stack(B)._repr_latex_().replace("$", "")

    # a rule is present
    assert "\\hline" in plain
    # no void row: \hline must not be followed (mod whitespace) by \\
    after = plain.split("\\hline", 1)[1].lstrip()
    assert not after.startswith("\\\\"), f"void row after \\hline: {plain!r}"
    # both rows are present on either side of the rule
    before, _, after = plain.partition("\\hline")
    assert "1 & 2" in before
    assert "3 & 4" in after


def test_latex_no_row_starts_with_dash():
    A = Matrix([[1, 2], [3, 4]])
    tex = A.inv()._repr_latex_()
    inner = tex.split("array}{rr}")[1].split("\\end{array}")[0]
    for line in inner.split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("\\hline"):
            assert not stripped.startswith("-"), f"row begins with '-': {stripped!r}"
    assert "{-" in tex


# ----------------------------------------------------------------------
# symbolic entries
# ----------------------------------------------------------------------

def test_symbolic_entries_allowed():
    x, y = symbols('x y')
    A = Matrix([[x, y], [1, 2]])
    assert A[1, 1] == x

# -----------------------------------------------------------------------
# Stacking/augementation
# -----------------------------------------------------------------------

def test_echelon_form_preserves_augmented_flag():
    A = Matrix([[1, 2], [3, 4]])
    b = Matrix([[5], [6]])
    M = A.augment(b)                       # _aug_cols = [2]
    E, pivots = M.echelon_form()
    assert E._aug_cols == [2]
    assert E._stack_rows == []
    assert pivots == [1, 2]


def test_rref_preserves_augmented_flag():
    A = Matrix([[1, 2], [3, 4]])
    b = Matrix([[5], [6]])
    M = A.augment(b)
    R, pivots = M.rref()
    assert R._aug_cols == [2]
    assert R._stack_rows == []
    assert pivots == [1, 2]

def test_arithmetic_drops_flags():
    A = Matrix([[1, 2], [3, 4]])
    b = Matrix([[5], [6]])
    M = A.augment(b)                        # 2x3, _aug_cols=[2]

    # same-shape operations: flags should be dropped
    for result in (M + M, M - M, 2 * M, M * 2):
        assert result._aug_cols == []
        assert result._stack_rows == []

    # inverse on an ordinary matrix
    Ainv = A.inv()
    assert Ainv._aug_cols == []
    assert Ainv._stack_rows == []

    # matrix product with a compatible operand also drops flags
    N = A.augment(b) * Matrix.identity(3, QQ)   # 2x3 * 3x3 -> 2x3
    assert N._aug_cols == []
    assert N._stack_rows == []


def test_elementary_matrix():
    E12 = Matrix.elementary(1, 2, (2, 3), QQ)
    assert E12 == Matrix([[0, 1, 0], [0, 0, 0]])

    E33 = Matrix.elementary(3, 3, (3, 3), QQ)
    assert E33[3, 3] == 1
    assert E33[1, 1] == 0

    basis = [Matrix.elementary(i, j, (2, 2), QQ)
             for i in (1, 2) for j in (1, 2)]
    total = basis[0] + basis[1] + basis[2] + basis[3]
    assert total == Matrix([[1, 1], [1, 1]])

    with raises(IndexError):
        Matrix.elementary(3, 1, (2, 2), QQ)
    with raises(IndexError):
        Matrix.elementary(1, 4, (2, 3), QQ)


def test_e_wrapper():
    assert E(1, 2, (2, 3)) == Matrix.elementary(1, 2, (2, 3), QQ)

def test_is_nilpotent():
    assert Matrix([[0, 1], [0, 0]]).is_nilpotent()
    assert Matrix([[0, 0], [0, 0]]).is_nilpotent()
    assert not Matrix([[1, 0], [0, 1]]).is_nilpotent()
    assert not Matrix([[0, 1], [1, 0]]).is_nilpotent()

def test_matrix_times_vector():
    from linalg import VectorSpace, Vector
    from field import QQ
    A = Matrix([[1, 2], [3, 4]])
    V = VectorSpace(2)
    v = Vector((5, 6), V)
    result = A * v
    assert isinstance(result, Vector)
    assert result.space.dim == 2
    assert result.space.field is QQ
    assert all(c._sympy == e for c, e in
               zip(result.canonical_coords(), (17, 39)))


def test_matrix_times_vector_matmul():
    from linalg import VectorSpace, Vector
    A = Matrix([[1, 2], [3, 4]])
    v = Vector((5, 6), VectorSpace(2))
    result = A @ v
    assert all(c._sympy == e for c, e in
               zip(result.canonical_coords(), (17, 39)))


def test_matrix_times_vector_dim_mismatch():
    from linalg import VectorSpace, Vector
    A = Matrix([[1, 2], [3, 4]])
    v = Vector((1, 2, 3), VectorSpace(3))
    with raises(ValueError):
        A * v


def test_matrix_times_vector_field_mismatch():
    import sympy as sp
    from linalg import VectorSpace, Vector
    from field import QQ, AlgebraicField
    from polynomial import Scalar
    A = Matrix([[1, 2], [3, 4]])          # over QQ
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    V = VectorSpace(2, field=K)
    v = Vector((Scalar(1, K), Scalar(2, K)), V)
    with raises(ValueError):
        A * v
    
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