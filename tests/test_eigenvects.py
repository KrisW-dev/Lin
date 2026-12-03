import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
import sympy as sp
from sympy import Rational
from matrix import Matrix
from linalg import Vector, VectorSpace
from field import QQ, AlgebraicField
from polynomial import Scalar


# ----------------------------------------------------------------------
# _eigenspace, with explicit eigenvalues (bypassing eigenvects)
# ----------------------------------------------------------------------

def test_eigenspace_trivial_case():
    # 2x2 identity, eigenvalue 1: ker(I - I) = Q^2
    A = Matrix([[1, 0], [0, 1]])
    lam = Scalar(1, QQ)
    basis = A._eigenspace(lam)
    assert len(basis) == 2            # full 2-dimensional eigenspace
    # basis vectors are in Q^2
    for v in basis:
        assert v.space.dim == 2
        assert v.space.field is QQ


def test_eigenspace_jordan_block():
    # [[3, 1], [0, 3]]: eigenvalue 3, geometric multiplicity 1
    A = Matrix([[3, 1], [0, 3]])
    lam = Scalar(3, QQ)
    basis = A._eigenspace(lam)
    assert len(basis) == 1            # one-dimensional kernel: Jordan block
    v = basis[0]
    assert v.space.field is QQ


def test_eigenspace_distinct_rational():
    # [[1, 0], [0, 2]]: eigenvalue 1 has eigenspace span(e_1), 2 span(e_2)
    A = Matrix([[1, 0], [0, 2]])
    b1 = A._eigenspace(Scalar(1, QQ))
    b2 = A._eigenspace(Scalar(2, QQ))
    assert len(b1) == 1 and len(b2) == 1
    # b1 should be a multiple of (1, 0); b2 of (0, 1)
    # exact form depends on SymPy's normalisation; check the ratio
    v1 = b1[0]
    v2 = b2[0]
    assert v1.coords[1] == 0
    assert v2.coords[0] == 0


def test_eigenspace_irrational():
    # [[0, 2], [1, 0]], charpoly x^2 - 2
    # eigenvalue alpha with alpha^2 = 2
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    lam = Scalar(K.generator, K)
    A = Matrix([[0, 2], [1, 0]])
    basis = A._eigenspace(lam)
    assert len(basis) == 1
    v = basis[0]
    assert v.space.field is K
    assert v.space.dim == 2


def test_eigenspace_rotation():
    # [[0, -1], [1, 0]], charpoly x^2 + 1
    # eigenvalue alpha with alpha^2 = -1
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 + 1)
    lam = Scalar(K.generator, K)
    A = Matrix([[0, -1], [1, 0]])
    basis = A._eigenspace(lam)
    assert len(basis) == 1
    v = basis[0]
    assert v.space.field is K

def test_eigenvects_2022_A():
    A = Matrix([
        [-31, -23, -16,  12, 120, -17],
        [ -3,   7,   0, -12,  60, -21],
        [-28, -14,  -9,  -4, 152, -30],
        [-36, -20, -16,  -1, 192, -32],
        [ -9,  -5,  -4,   0,  47,  -8],
        [ -1,   1,   0,  -4,  20,  -3],
    ])
    ev = A.eigenvects()
    # print("A spectrum (alg, geom):")
    # for lam, alg, evecs in ev:
    #     print(f"  λ = {lam._sympy}: alg = {alg}, geom = {len(evecs)}")
    # assertions filled in after first run:
    alg_mul = {int(lam._sympy): alg for lam, alg, _ in ev}
    assert alg_mul == {4: 1, 2: 1, 3: 2, -1: 2}
    geom_mul = {int(lam._sympy): len(evecs) for lam, _, evecs in ev}
    # fill in from the print
    assert geom_mul == {4: 1, 2: 1, 3:2, -1:2}
    # if A.is_sqf_charpoly():
    #     print("True")
    # else:
    #     print("False")


def test_eigenvects_2022_C():
    C = Matrix([
        [128,   20,  44, -50,  236, -18, -330, -565],
        [ -23, -16,  -5,   6,  -40,  27,   62,  128],
        [ -44, -12, -15,  16,  -78,  20,  110,  207],
        [ -2,   10,  -4,   3,  -10, -23,   20,   -9],
        [ -61,    5, -25,  27, -116, -26,  153,  225],
        [ -12, -12,  -1,   2,  -20,  24,   34,   82],
        [ -23,  -3,  -8,   9,  -42,   2,   57,   99],
        [  13,   6,   3,  -4,   23, -12,  -35,  -72],
    ])
    ev = C.eigenvects()
    # print("C spectrum (alg, geom):")
    # for lam, alg, evecs in ev:
    #     print(f"  λ = {lam._sympy}: alg = {alg}, geom = {len(evecs)}")
    # assertions filled in after first run:
    alg_mul = {int(lam._sympy): alg for lam, alg, _ in ev}
    assert alg_mul == {1:3,-2:5}
    geom_mul = {int(lam._sympy): len(evecs) for lam, _, evecs in ev}
    # fill in from the print
    assert geom_mul == {1:1,-2:2}
    # pin after first run:
    # expected from charpoly (x-3)^2 (x+2)^5 (linear)
    # eigs_alg = {3: 2, -2: 5, r: 1}



def test_eigenvects_irrational():
    A = Matrix([[0, 2], [1, 0]])
    ev = A.eigenvects()
    assert len(ev) == 1
    lam, alg, evecs = ev[0]
    assert alg == 1
    assert lam.field.degree == 2
    assert len(evecs) == 1
    assert evecs[0].space.field is lam.field



def test_eigenvects_rotation():
    A = Matrix([[0, -1], [1, 0]])
    ev = A.eigenvects()
    assert len(ev) == 1
    lam, alg, evecs = ev[0]
    assert alg == 1
    assert lam.field.degree == 2
    assert len(evecs) == 1

def test_eigenvects_returns_eigenresult():
    from matrix import EigenSystem
    A = Matrix([[1, 0], [0, 2]])
    ev = A.eigenvects()
    assert isinstance(ev, EigenSystem)
    # unpacking still works
    pairs = [(lam, alg) for lam, alg, _ in ev]
    assert len(pairs) == 2
    # display
    tex = ev._repr_latex_()
    assert tex.startswith("$") and tex.endswith("$")
    assert "\\text{alg}" in tex and "\\text{geom}" in tex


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

