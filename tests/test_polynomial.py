import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
import sympy as sp
from sympy import Rational
from field import QQ, AlgebraicField
from polynomial import Scalar, Polynomial


def raises(exc_type):
    class _Ctx:
        def __enter__(self): return self
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(
                    f"expected {exc_type.__name__}, nothing raised")
            return issubclass(et, exc_type)
    return _Ctx()


# ---- Scalar ---------------------------------------------------------

def test_scalar_qq_arithmetic():
    a = Scalar(Rational(1, 2), QQ)
    b = Scalar(Rational(1, 3), QQ)
    assert (a + b) == Scalar(Rational(5, 6), QQ)
    assert (a * b) == Scalar(Rational(1, 6), QQ)
    assert (a - b) == Scalar(Rational(1, 6), QQ)
    assert (a / b) == Scalar(Rational(3, 2), QQ)
    assert (a ** 2) == Scalar(Rational(1, 4), QQ)


def test_scalar_coerce_int():
    a = Scalar(Rational(1, 2), QQ)
    assert (a + 1) == Scalar(Rational(3, 2), QQ)
    assert (1 + a) == Scalar(Rational(3, 2), QQ)


def test_scalar_cross_field_rejected():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    a = Scalar(1, QQ)
    b = Scalar(1, K)
    with raises(TypeError):
        a + b


def test_scalar_algebraic_arithmetic():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    a = Scalar(K.generator, K)
    # a = sqrt(2); a^2 = 2
    a_sq = a ** 2
    assert a_sq == Scalar(2, K)


def test_scalar_display_qq():
    a = Scalar(Rational(1, 2), QQ)
    assert a._repr_latex_() == "$\\frac{1}{2}$"


def test_scalar_display_algebraic_uses_alias():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    a = Scalar(K.generator, K)
    tex = a._repr_latex_()
    assert "\\alpha" in tex
    assert "CRootOf" not in tex
    assert "sqrt" not in tex


def test_scalar_display_linear_combination():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    s = Scalar(1, K) + 2 * Scalar(K.generator, K)   # 1 + 2α
    tex = s._repr_latex_()
    assert "\\alpha" in tex
    assert "1" in tex and "2" in tex


# ---- Polynomial -----------------------------------------------------

def test_polynomial_construction_and_degree():
    p = Polynomial([1, 2, 3], QQ)             # 1 + 2x + 3x^2
    assert p.degree == 2
    assert p[0] == Scalar(1, QQ)
    assert p[2] == Scalar(3, QQ)
    assert len(p) == 3


def test_polynomial_zero():
    p = Polynomial([0, 0, 0], QQ)
    assert p.is_zero()
    assert p.degree == -1


def test_polynomial_arithmetic():
    p = Polynomial([1, 1], QQ)                # 1 + x
    q = Polynomial([1, -1], QQ)               # 1 - x
    s = p + q                                 # 2
    assert s.degree == 0
    assert s[0] == Scalar(2, QQ)
    prod = p * q                              # 1 - x^2
    assert prod.degree == 2
    assert prod[0] == Scalar(1, QQ)
    assert prod[1] == Scalar(0, QQ)
    assert prod[2] == Scalar(-1, QQ)


def test_polynomial_scalar_multiplication():
    p = Polynomial([1, 2, 3], QQ)
    q = 2 * p
    assert q[0] == Scalar(2, QQ)
    assert q[1] == Scalar(4, QQ)
    assert q[2] == Scalar(6, QQ)


def test_polynomial_to_from_sympy_roundtrip():
    x = sp.Symbol("x")
    p = Polynomial([1, 2, 3], QQ)
    sp_p = p.to_sympy_poly()
    assert sp_p.as_expr() == 1 + 2*x + 3*x**2
    back = Polynomial.from_sympy_poly(sp_p, QQ)
    assert back.degree == 2
    assert back[0] == Scalar(1, QQ) and back[2] == Scalar(3, QQ)


def test_polynomial_display_signs():
    p = Polynomial([1, -2, 1], QQ)            # 1 - 2x + x^2
    tex = p._repr_latex_()
    assert tex.startswith("$") and tex.endswith("$")
    assert "-" in tex                          # the -2x term
    # "+ -" was normalized to "- "
    assert "+ -" not in tex


def test_polynomial_display_algebraic_coeffs():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    p = Polynomial([1, K.generator], K)        # 1 + αx
    tex = p._repr_latex_()
    assert "\\alpha" in tex

def test_polynomial_factor_returns_factorization():
    # p(x) = x^2 - 5x - 2 = (x - ?)... actually pick a factorable example
    p = Polynomial([-2, -5, 1], QQ)         # x^2 - 5x - 2 (irreducible over QQ)
    F = p.factor()
    assert F is not None
    assert len(F) == 1
    fac, mult = F[0]
    assert fac.degree == 2 and mult == 1


def test_polynomial_factor_and_expand_roundtrip():
    # (x - 1)(x + 1) = x^2 - 1
    p = Polynomial([-1, 0, 1], QQ)          # x^2 - 1
    F = p.factor()
    assert F.expand() == p
    assert len(F) == 2                       # (x-1) and (x+1)


def test_factorization_display():
    p = Polynomial([-6, 1, 1], QQ)          # x^2 + x - 6 = (x+3)(x-2)
    F = p.factor()
    tex = F._repr_latex_()
    assert tex.startswith("$") and tex.endswith("$")
    assert "(" in tex and ")" in tex


def test_factorization_display_with_multiplicity():
    p = Polynomial([9, 6, 1], QQ)           # x^2 + 6x + 9 = (x+3)^2
    F = p.factor()
    tex = F._repr_latex_()
    assert "^{2}" in tex


if __name__ == "__main__":
    failed = 0
    total = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            total += 1
            try:
                fn(); print(f"ok   {name}")
            except Exception as e:
                failed += 1; print(f"FAIL {name}: {e!r}")
    print(f"\n{total - failed}/{total} passed")
    sys.exit(1 if failed else 0)