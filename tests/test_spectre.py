import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
import sympy as sp
from sympy import Rational
from matrix import Matrix
from field import QQ, AlgebraicField
from polynomial import Scalar


def test_spectre_2022_example():
    A = Matrix([
        [-31, -23, -16,  12, 120, -17],
        [ -3,   7,   0, -12,  60, -21],
        [-28, -14,  -9,  -4, 152, -30],
        [-36, -20, -16,  -1, 192, -32],
        [ -9,  -5,  -4,   0,  47,  -8],
        [ -1,   1,   0,  -4,  20,  -3],
    ])
    spec = A.spectre()          # over QQ
    # expected eigenvalues 4, 2, 3 (×2), -1 (×2)
    eigvals = sorted([(int(lam._sympy), m) for lam, m in spec])
    assert eigvals == [(-1, 2), (2, 1), (3, 2), (4, 1)]

def test_spectre_irrational_quadratic():
    # charpoly x^2 - 2: eigenvalue is α in Q(α)
    A = Matrix([[0, 2], [1, 0]])
    spec = A.spectre()
    assert len(spec) == 1
    lam, mult = spec[0]
    assert mult == 1
    # eigenvalue lives in an AlgebraicField of degree 2
    assert isinstance(lam.field, AlgebraicField)
    assert lam.field.degree == 2


def test_spectre_rotation():
    # rotation matrix charpoly x^2 + 1 -> α in Q(α), α^2 = -1
    A = Matrix([[0, -1], [1, 0]])
    spec = A.spectre()
    lam, mult = spec[0]
    assert mult == 1
    assert lam.field.degree == 2

def test_spectre_algebraic_display():
    # display the eigenvalue with alias, not CRootOf
    A = Matrix([[0, 2], [1, 0]])
    spec = A.spectre()
    lam, _ = spec[0]
    tex = lam._repr_latex_()
    assert "\\alpha" in tex
    assert "CRootOf" not in tex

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