import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "codebase"))
import sympy as sp
from sympy import Rational
from linalg import VectorSpace, Vector, Subspace
from field import QQ


def raises(exc_type):
    class _Ctx:
        def __enter__(self): return self
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(
                    f"expected {exc_type.__name__}, nothing raised")
            return issubclass(et, exc_type)
    return _Ctx()


def test_subspace_span_of_one():
    V = VectorSpace(3)
    v = Vector((1, 0, 0), V)
    S = V.subspace([v])
    assert S.dim == 1
    assert S.contains(v)
    assert S.contains(Vector((2, 0, 0), V))
    assert not S.contains(Vector((0, 1, 0), V))


def test_subspace_span_of_two_independent():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    S = V.subspace([e1, e2])
    assert S.dim == 2
    assert S.contains(Vector((3, 5, 0), V))
    assert not S.contains(Vector((0, 0, 1), V))


def test_subspace_with_dependent_vectors():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((2, 0, 0), V)
    S = V.subspace([e1, e2])
    assert S.dim == 1


def test_subspace_empty():
    V = VectorSpace(3)
    S = V.subspace([])
    assert S.dim == 0
    assert not S.contains(Vector((1, 0, 0), V))
    assert S.contains(Vector((0, 0, 0), V))


def test_subspace_full_space():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    e3 = Vector((0, 0, 1), V)
    S = V.subspace([e1, e2, e3])
    assert S.dim == 3
    # every vector is in the full space
    for v in [e1, e2, e3, Vector((7, 8, 9), V)]:
        assert S.contains(v)


def test_subspace_equality():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    S1 = V.subspace([e1, e2])
    # different basis for the same space
    u1 = Vector((1, 1, 0), V)
    u2 = Vector((1, -1, 0), V)
    S2 = V.subspace([u1, u2])
    assert S1 == S2
    assert S1.dim == S2.dim == 2


def test_subspace_unequal():
    V = VectorSpace(3)
    S1 = V.subspace([Vector((1, 0, 0), V)])
    S2 = V.subspace([Vector((0, 1, 0), V)])
    assert S1 != S2
    assert S1.dim == S2.dim


def test_subspace_sum():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    e3 = Vector((0, 0, 1), V)
    S1 = V.subspace([e1])
    S2 = V.subspace([e2])
    S3 = S1 + S2
    assert S3.dim == 2
    assert S3.contains(e1) and S3.contains(e2)
    assert not S3.contains(e3)


def test_subspace_sum_with_overlap():
    V = VectorSpace(3)
    e1 = Vector((1, 0, 0), V)
    e2 = Vector((0, 1, 0), V)
    e12 = Vector((1, 1, 0), V)
    S1 = V.subspace([e1, e2])
    S2 = V.subspace([e12])
    S3 = S1 + S2
    # S2 is inside S1, so sum = S1
    assert S3 == S1
    assert S3.dim == 2


# def test_subspace_vectors_must_be_in_ambient():
#     V = VectorSpace(3)
#     W = VectorSpace(3)   # different instance, same shape
#     v = Vector((1, 2, 3), W)
#     with raises(ValueError):
#         V.subspace([v])

def test_subspace_ambient_equality():
    V = VectorSpace(3)
    W = VectorSpace(3)   # same shape, same field -> equal
    v = Vector((1, 2, 3), W)
    # V and W are equal, so v is in V's ambient
    S = V.subspace([v])
    assert S.dim == 1
    assert S.contains(Vector((1, 2, 3), V))

def test_subspace_dual_rejected():
    V = VectorSpace(3)
    Vd = V.dual()
    with raises(NotImplementedError):
        Subspace(Vd, [])

def test_subspace_vectors_dim_mismatch():
    V = VectorSpace(3)
    W = VectorSpace(4)
    v = Vector((1, 2, 3, 4), W)
    with raises(ValueError):
        V.subspace([v])


def test_subspace_vectors_field_mismatch():
    import sympy as sp
    from field import AlgebraicField
    from polynomial import Scalar
    V = VectorSpace(2, field=QQ)
    x = sp.Symbol("x")
    K = AlgebraicField(x**2 - 2)
    W = VectorSpace(2, field=K)
    v = Vector((Scalar(1, K), Scalar(2, K)), W)
    with raises(ValueError):
        V.subspace([v])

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