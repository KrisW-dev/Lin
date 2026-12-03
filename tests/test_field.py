# tests/test_field.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
import sympy as sp
from field import Field, QQ, AlgebraicField


def raises(exc_type):
    class _Ctx:
        def __enter__(self):
            return self
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"expected {exc_type.__name__}, nothing raised")
            if issubclass(et, exc_type):
                return True
            return False
    return _Ctx()


def test_qq_basics():
    assert QQ.degree == 1
    assert QQ.generator is None
    assert QQ.zero == sp.S.Zero
    assert QQ.one == sp.S.One


def test_qq_from_rational():
    r = QQ.from_rational(sp.Rational(3, 4))
    assert r == sp.Rational(3, 4)
    # ints coerce
    assert QQ.from_rational(5) == sp.Integer(5)


def test_qq_contains():
    assert QQ.contains(sp.Rational(1, 2))
    assert QQ.contains(sp.Integer(7))
    assert not QQ.contains(sp.sqrt(2))


def test_qq_latex():
    assert QQ._repr_latex_() == "$\\mathbb{Q}$"


def test_qq_eq():
    assert QQ == QQ
    assert hash(QQ) == hash(QQ)


def test_algebraic_field_basic():
    x = sp.Symbol("x")
    f = sp.Poly(x**2 - 2, x, domain=sp.QQ)
    K = AlgebraicField(f)
    assert K.degree == 2
    assert K.polynomial == f
    assert K.generator.minpoly == f


def test_algebraic_field_from_expr():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    assert K.degree == 2


def test_algebraic_field_from_poly_with_domain():
    x = sp.Symbol("x")
    f = sp.Poly(x**2 + x + 1, x, domain=sp.QQ)   # Phi_3
    K = AlgebraicField(f)
    assert K.degree == 2
    assert K.generator.minpoly == f

def test_algebraic_field_rejects_reducible():
    x = sp.Symbol("x")
    with raises(ValueError):
        AlgebraicField(x**2 - 1)   # splits over QQ


def test_algebraic_field_rejects_constant():
    with raises(ValueError):
        AlgebraicField(sp.Integer(1))


def test_algebraic_field_from_rational():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    r = K.from_rational(sp.Rational(3, 4))
    assert K.sympy_domain.to_sympy(r) == sp.Rational(3, 4)


def test_algebraic_field_latex():
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    tex = K._repr_latex_()
    assert tex.startswith("$") and tex.endswith("$")
    assert "\\mathbb{Q}" in tex
    #assert "\\alpha" in tex   # default alias


def test_algebraic_field_degree_three():
    x = sp.Symbol("x")
    f = sp.Poly(x**3 - 2, x, domain=sp.QQ)
    K = AlgebraicField(f)
    assert K.degree == 3
    assert K.generator.minpoly == f


def test_algebraic_field_cyclotomic_5():
    x = sp.Symbol("x")
    phi5 = sp.Poly(x**4 + x**3 + x**2 + x + 1, x, domain=sp.QQ)
    K = AlgebraicField(phi5)
    assert K.degree == 4
    # The defining polynomial vanishes at the generator, by construction
    assert K.generator.minpoly == phi5
    # The field contains a primitive 5th root: check that f divides x^5 - 1
    # but not x^k - 1 for k < 5 (i.e. f is the cyclotomic polynomial Phi_5)
    f = phi5.as_expr()
    x5_minus_1 = x**5 - 1
    assert sp.rem(x5_minus_1, f, x) == 0
    for k in range(1, 5):
        assert sp.rem(x**k - 1, f, x) != 0

def test_compositum_single():
    import sympy as sp
    from field import AlgebraicField, Field
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 5)
    C = Field.compositum([K])
    assert C.latex() == "\\mathbb{Q}(\\sqrt{5})"


def test_compositum_multiple():
    import sympy as sp
    from field import AlgebraicField, Field
    x = sp.Symbol("x")
    K5 = AlgebraicField(x**2 - 5)
    K3 = AlgebraicField(x**2 - 3)
    C = Field.compositum([K5, K3])
    lat = C.latex()
    assert "\\sqrt{5}" in lat and "\\sqrt{3}" in lat
    assert lat.startswith("\\mathbb{Q}(") and lat.endswith(")")


def test_compositum_empty():
    from field import QQ, Field
    assert Field.compositum([]) == QQ


def test_compositum_dedup():
    import sympy as sp
    from field import AlgebraicField, Field
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 5)
    C = Field.compositum([K, K])       # same field twice
    assert C.latex() == K.latex()      # dedup collapses to single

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