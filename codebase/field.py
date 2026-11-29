# codebase/field.py
"""Fields for linear algebra over Q, with thin SymPy wrappers.

Two instances are provided:

- ``QQ``                 -- the field of rationals.
- ``AlgebraicField(f)``  -- the number field Q[x]/(f) for an irreducible
                            f over Q, given as a Poly or an Expr.

The public surface is deliberately minimal; use ``.sympy_domain`` as the
escape hatch to SymPy's own Domain API.
"""
import sympy as sp
from sympy.polys.domains import QQ as SympyQQ


class Field:
    """Thin wrapper over a SymPy Domain."""

    def __init__(self, sympy_domain, name, latex_str):
        self._dom = sympy_domain
        self._name = name
        self._latex = latex_str

    @property
    def sympy_domain(self):
        return self._dom

    @property
    def degree(self):
        return 1

    @property
    def generator(self):
        return None

    @property
    def zero(self):
        return self._dom.zero

    @property
    def one(self):
        return self._dom.one

    def from_rational(self, q):
        return self._dom.from_sympy(sp.Rational(q))

    def contains(self, q):
        return bool(q.is_rational)

    def latex(self):
        return self._latex

    def __repr__(self):
        return f"{type(self).__name__}({self._name})"

    def _repr_latex_(self):
        return f"${self._latex}$"

    def __eq__(self, other):
        return isinstance(other, Field) and self._name == other._name

    def __hash__(self):
        return hash(self._name)


QQ = Field(SympyQQ, "QQ", "\\mathbb{Q}")


class AlgebraicField(Field):
    """Q[x]/(f) for an irreducible f over Q, as a thin wrapper over
    ``sympy.QQ.algebraic_field``.

    Single generator only; splitting fields are built by the caller
    (see ``linalg.eigenvects``) by iterating over irreducible factors
    and constructing one ``AlgebraicField`` per factor, or per
    successive extension.
    """

    def __init__(self, f, alias="\\alpha"):
        if isinstance(f, sp.Poly):
            poly = f
        else:
            poly = sp.Poly(f, sp.Symbol("x"), domain=SympyQQ)
        if poly.degree() < 1:
            raise ValueError(
                "AlgebraicField: polynomial must have degree >= 1")
        if not poly.is_irreducible:
            raise ValueError(
                f"AlgebraicField: polynomial is reducible over QQ: {poly.as_expr()}")
        # --- the fix ---
        dom = SympyQQ.alg_field_from_poly(poly)
        name = f"QQ[{poly.as_expr()}]"
        alpha_sym = sp.Symbol(alias.strip("\\"))
        latex = "\\mathbb{Q}(" + sp.latex(alpha_sym) + ")"
        super().__init__(dom, name, latex)
        self._poly = poly
        self._alias = alias

    @property
    def degree(self):
        return self._poly.degree()

    @property
    def generator(self):
        """A generator of the field over QQ, as a SymPy AlgebraicNumber."""
        return self._dom.ext

    def generator_latex(self):
        """LaTeX for the generator, using a radical form when available."""
        try:
            return sp.latex(self._dom.ext.to_root())
        except (NotImplementedError, ValueError):
            return sp.latex(sp.Symbol(self._alias.strip("\\")))

    @property
    def polynomial(self):
        return self._poly

    def contains(self, q):
        # Only rationals are trivially elements; non-rational elements
        # would need to be coerced via .sympy_domain.from_sympy
        return bool(q.is_rational)