import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
from sympy import Rational
from linalg import VectorSpace, Vector, Subspace, VectorList
from matrix import Matrix


def raises(exc_type):
    class _Ctx:
        def __enter__(self): return self
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(
                    f"expected {exc_type.__name__}, nothing raised")
            return issubclass(et, exc_type)
    return _Ctx()


def test_intersection_axes():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    e3 = Vector((0, 0, 1), V)
    S = V.subspace([e1, e2])
    T = V.subspace([e2, e3])
    I = S.intersection(T)
    assert I.dim == 1
    assert I.contains(e2)
    assert not I.contains(e1)
    assert not I.contains(e3)


def test_intersection_trivial():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    S = V.subspace([e1])
    T = V.subspace([e2])
    assert S.intersection(T).dim == 0


def test_intersection_equal_subspaces():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    S = V.subspace([e1, e2])
    T = V.subspace([Vector((1, 1, 0), V), e2])
    # same subspace, same intersection
    I = S.intersection(T)
    assert I == S


def test_intersection_line_plane():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    e3 = Vector((0, 0, 1), V)
    line = V.subspace([Vector((1, 1, 1), V)])
    plane = V.subspace([e1, e2])
    I = line.intersection(plane)
    # (1, 1, 1) has z = 1, not in plane; the intersection is {0}
    assert I.dim == 0


def test_is_direct_with():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    S = V.subspace([e1])
    T = V.subspace([e2])
    assert S.is_direct_with(T)
    assert not S.is_direct_with(S)


def test_is_supplementary():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    e3 = Vector((0, 0, 1), V)
    S = V.subspace([e1, e2])
    T = V.subspace([e3])
    assert S.is_supplementary(T)
    assert T.is_supplementary(S)
    # S + S = S, but not supplementary with itself unless S = V
    assert not S.is_supplementary(S)


def test_direct_sum():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    S = V.subspace([e1])
    T = V.subspace([e2])
    D = S.direct_sum(T)
    assert D.dim == 2
    assert S == V.subspace([e1])     # unchanged


def test_direct_sum_non_direct():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    S = V.subspace([e1])
    with raises(ValueError):
        S.direct_sum(S)


def test_supplement():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    S = V.subspace([e1, e2])
    T = S.supplement()
    assert S.is_supplementary(T)
    assert S.intersection(T).dim == 0
    # S + T = V
    assert (S + T).dim == 3


def test_supplement_of_full():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    e3 = Vector((0, 0, 1), V)
    S = V.subspace([e1, e2, e3])    # S = V
    T = S.supplement()
    assert T.dim == 0


def test_supplement_of_zero():
    V = VectorSpace(3)
    S = V.subspace([])              # S = {0}
    T = S.supplement()
    assert T.dim == 3


# def test_kernel_subspaces_nilpotent():
#     # 3x3 Jordan block at 0: ker(A) ⊂ ker(A^2) ⊂ ker(A^3) = V
#     A = Matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
#     filtration = list(A.kernel_subspaces())
#     ks = [S.dim for k, S in filtration]
#     assert ks == [1, 2, 3]


# def test_kernel_subspaces_invertible():
#     A = Matrix([[1, 0], [0, 1]])    # identity, ker = {0}
#     filtration = list(A.kernel_subspaces())
#     assert len(filtration) == 1
#     assert filtration[0][1].dim == 0


def test_polynomial_parse():
    from polynomial import Polynomial
    p = Polynomial("x^2 - 2")
    assert p.degree == 2
    assert p[0]._sympy == -2
    assert p[2]._sympy == 1


def test_polynomial_parse_implicit_multiplication():
    from polynomial import Polynomial
    p = Polynomial("2x + 1")
    assert p.degree == 1
    assert p[0]._sympy == 1
    assert p[1]._sympy == 2


if __name__ == "__main__":
    failed = total = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            total += 1
            try:
                fn(); print(f"ok   {name}")
            except Exception as e:
                failed += 1; print(f"FAIL {name}: {e!r}")
    print(f"\n{total - failed}/{total} passed")
    sys.exit(1 if failed else 0)