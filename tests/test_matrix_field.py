# tests/test_matrix_field.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
import sympy as sp
from sympy import Rational
from matrix import Matrix
from field import QQ, AlgebraicField


def raises(exc_type):
    class _Ctx:
        def __enter__(self):
            return self
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(
                    f"expected {exc_type.__name__}, nothing raised")
            return issubclass(et, exc_type)
    return _Ctx()


# ----------------------------------------------------------------------
# charpoly
# ----------------------------------------------------------------------

def test_charpoly_qq_default():
    A = Matrix([[1, 2], [3, 4]])
    f = A.charpoly()
    x = sp.Symbol("x")
    # det(xI - A) = x^2 - 5x - 2
    assert sp.expand(f.as_expr() - (x**2 - 5*x - 2)) == 0
    assert f.get_domain() == sp.QQ


def test_charpoly_on_sympy_matrix_convention():
    # sanity: compare with sympy's own charpoly
    A = Matrix([[2, 1], [1, 2]])
    x = sp.Symbol("x")
    sym = sp.Matrix([[2, 1], [1, 2]]).charpoly(x).as_expr()
    assert sp.expand(A.charpoly().as_expr() - sym) == 0


def test_charpoly_explicit_field():
    A = Matrix([[1, 2], [3, 4]])
    f = A.charpoly(field=QQ)
    assert f.get_domain() == sp.QQ


# ----------------------------------------------------------------------
# is_sqf_charpoly
# ----------------------------------------------------------------------

def test_is_sqf_charpoly_true():
    # distinct eigenvalues: 1 and 2
    A = Matrix([[1, 0], [0, 2]])
    assert A.is_sqf_charpoly()


def test_is_sqf_charpoly_false():
    # repeated eigenvalue: (x - 3)^2
    A = Matrix([[3, 1], [0, 3]])
    assert not A.is_sqf_charpoly()


def test_is_sqf_charpoly_irrational_roots():
    # x^2 - 2: roots +-sqrt(2), distinct -> square-free
    A = Matrix([[0, 2], [1, 0]])
    assert A.is_sqf_charpoly()


def test_is_sqf_charpoly_your_2022_example():
    # the 6x6 matrix from the course; charpoly has repeated roots
    A = Matrix([
        [-31, -23, -16,  12, 120, -17],
        [ -3,   7,   0, -12,  60, -21],
        [-28, -14,  -9,  -4, 152, -30],
        [-36, -20, -16,  -1, 192, -32],
        [ -9,  -5,  -4,   0,  47,  -8],
        [ -1,   1,   0,  -4,  20,  -3],
    ])
    assert not A.is_sqf_charpoly()          # (x - 3)^2 (x + 1)^2 factors


# ----------------------------------------------------------------------
# factor_charpoly
# ----------------------------------------------------------------------

def test_factor_charpoly_fully_rational():
    A = Matrix([[1, 0], [0, 2]])
    factors = A.factor_charpoly()
    # factors are (x - 1, 1) and (x - 2, 1), up to sign
    assert len(factors) == 2
    linear_roots = sorted(
        -f.all_coeffs()[-1] / f.all_coeffs()[0] for f, m in factors)
    assert linear_roots == [Rational(1), Rational(2)]


def test_factor_charpoly_irreducible_quadratic():
    # charpoly of a rotation-like block: x^2 + 1
    A = Matrix([[0, -1], [1, 0]])
    factors = A.factor_charpoly()
    assert len(factors) == 1
    f, mult = factors[0]
    assert f.degree() == 2
    assert mult == 1
    # x^2 + 1 is irreducible over QQ
    assert f.as_expr().coeff(sp.Symbol("x"), 1) == 0


def test_factor_charpoly_2022_example():
    A = Matrix([
        [-31, -23, -16,  12, 120, -17],
        [ -3,   7,   0, -12,  60, -21],
        [-28, -14,  -9,  -4, 152, -30],
        [-36, -20, -16,  -1, 192, -32],
        [ -9,  -5,  -4,   0,  47,  -8],
        [ -1,   1,   0,  -4,  20,  -3],
    ])
    factors = A.factor_charpoly()
    # expected (x - 4)(x - 2)(x - 3)^2 (x + 1)^2
    roots_with_mult = []
    for f, mult in factors:
        if f.degree() == 1:
            root = -f.all_coeffs()[-1] / f.all_coeffs()[0]
            roots_with_mult.append((root, mult))
    roots_with_mult.sort(key=lambda t: (t[0], -t[1]))
    expected = sorted(
        [(Rational(4), 1), (Rational(2), 1),
         (Rational(3), 2), (Rational(-1), 2)],
        key=lambda t: (t[0], -t[1]))
    assert roots_with_mult == expected


# ----------------------------------------------------------------------
# interaction with AlgebraicField
# ----------------------------------------------------------------------

def test_charpoly_over_algebraic_field():
    # (x^2 - 2) as a charpoly, then treated over Q(sqrt(2))
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    A = Matrix([[0, 2], [1, 0]])           # charpoly x^2 - 2
    f_qq = A.charpoly(field=QQ)
    f_K = A.charpoly(field=K)
    # Same polynomial, but its domain is K
    assert f_qq.get_domain() == sp.QQ
    assert f_K.get_domain() == K.sympy_domain


def test_factor_charpoly_over_algebraic_field():
    # x^2 - 2 factors into linear factors over Q(sqrt(2))
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    A = Matrix([[0, 2], [1, 0]])
    factors_qq = A.factor_charpoly(field=QQ)
    factors_K  = A.factor_charpoly(field=K)
    # over QQ: one irreducible quadratic
    assert len(factors_qq) == 1 and factors_qq[0][0].degree() == 2
    # over Q(sqrt(2)): two linear factors
    linear = [f for f, m in factors_K if f.degree() == 1]
    assert len(linear) == 2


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