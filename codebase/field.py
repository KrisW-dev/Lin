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

    @classmethod
    def compositum(cls, fields, base=None):
        """The compositum of the given fields, as a Field (display-only).

        - All QQ: returns QQ.
        - One extension: returns that extension (no wrapping).
        - Several: returns a _CompositumField whose .latex() renders the
        compositum label, e.g. Q(sqrt(5), sqrt(3)).

        The compositum is a *display* construct: it carries no arithmetic.
        Its purpose is to give each display class a uniform .latex() for
        "the splitting field of all the factors".
        """
        from field import QQ
        if base is None:
            base = QQ
        seen, uniq = set(), []
        for f in fields:
            key = f.latex()
            if key not in seen:
                seen.add(key)
                uniq.append(f)
        if not uniq:
            return base
        if len(uniq) == 1:
            return uniq[0]
        return _CompositumField(uniq, base=base)

    def latex(self):
        return self._latex

    def __repr__(self):
        return f"{type(self).__name__}({self._name})"

    def _repr_latex_(self):
        return "$" + self.latex() + "$"

    def __eq__(self, other):
        return isinstance(other, Field) and self._name == other._name

    def __hash__(self):
        return hash(self._name)


QQ = Field(SympyQQ, "QQ", "\\mathbb{Q}")

def _sqrt_reduce(disc):
    """Return d such that sqrt(disc) and sqrt(d) generate the same field
    over QQ, with d as square-free as possible."""
    import sympy as sp
    if not disc.is_Integer:
        return disc
    n = int(disc)
    sign = 1 if n >= 0 else -1
    n = abs(n)
    # factor n, pull out squares
    d = sign
    f = sp.factorint(n)
    for p, e in f.items():
        d *= int(p) ** (e % 2)
    return d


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

    def root_display(self):
        """A SymPy expression for the generator as a radical, when a simple
        one is available.  Currently: only for quadratic minimal polynomials.

        Returns sqrt(disc)/... or None (for degree >= 3, and for quadratics
        whose radical form is not worth attempting).
        """
        if self.degree != 2:
            return None
        import sympy as sp
        a, b, c = self._poly.all_coeffs()
        if a != 1:
            b, c = sp.Rational(b, a), sp.Rational(c, a)
        disc = sp.simplify(b**2 - 4*c)
        return sp.simplify((-b + sp.sqrt(disc)) / 2)

    def latex(self):
        """LaTeX label for the field.

        For quadratics: Q(sqrt(D)) with D the square-free part of the
        discriminant.  For higher degree: Q(alpha) with the alias.
        """
        if self.degree == 2:
            import sympy as sp
            a, b, c = self._poly.all_coeffs()
            if a != 1:
                b, c = sp.Rational(b, a), sp.Rational(c, a)
            disc = sp.simplify(b**2 - 4*c)
            d = _sqrt_reduce(disc)
            return f"\\mathbb{{Q}}(\\sqrt{{{d}}})"
        return self._latex      # the Q(alpha) from __init__

class _CompositumField(Field):
    """A display-only Field representing the compositum of several
    fields.  No arithmetic is provided (Level 2 would give it real
    arithmetic via a primitive-element construction); its purpose is to
    carry a canonical label for the compositum, rendered by .latex().
    """

    def __init__(self, components, base=None):
        from field import QQ
        self._components = list(components)
        self._base = base if base is not None else QQ
        super().__init__(sympy_domain=None,
                         name=f"compositum({len(self._components)} fields)",
                         latex_str=None)      # placeholder

    def latex(self):
        base_latex = self._base.latex()
        pieces = []
        for f in self._components:
            s = f.latex()
            prefix = base_latex + "("
            if s.startswith(prefix) and s.endswith(")"):
                s = s[len(prefix):-1]
            pieces.append(s)
        return base_latex + "(" + ", ".join(pieces) + ")"

    @property
    def degree(self):
        d = 1
        for f in self._components:
            d *= f.degree
        return d

    @property
    def generator(self):
        return None

    @property
    def zero(self):
        raise NotImplementedError(
            "_CompositumField: display-only, no arithmetic.  "
            "Use an AlgebraicField for actual computations.")

    @property
    def one(self):
        raise NotImplementedError(
            "_CompositumField: display-only, no arithmetic.  "
            "Use an AlgebraicField for actual computations.")

    def from_rational(self, q):
        raise NotImplementedError(
            "_CompositumField: display-only, no arithmetic.")

    def contains(self, q):
        return False

    def __eq__(self, other):
        return (isinstance(other, _CompositumField)
                and self._base == other._base
                and [f.latex() for f in self._components]
                    == [f.latex() for f in other._components])

    def __hash__(self):
        return hash((self._base,
                     tuple(f.latex() for f in self._components)))

    def __repr__(self):
        return (f"compositum({[f.latex() for f in self._components]!r}, "
                f"base={self._base.latex()!r})")