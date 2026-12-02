"""Scalar and Polynomial: user-facing wrappers over SymPy coefficients
and polynomials over a Field.  The main motivation is display: scalars
in an algebraic field render as linear combinations of the field's
generator alias (α, ω, ζ₅), never as CRootOf(...)."""
import sympy as sp

from field import Field, QQ, AlgebraicField

try:
    from IPython.display import display as _display, Latex
    _HAVE_IPYTHON = True
except ImportError:
    _HAVE_IPYTHON = False

def _scalar_latex(value, field):
    """Render a SymPy expression as LaTeX, replacing the field's
    generator with its alias when the field is algebraic."""
    if isinstance(field, AlgebraicField):
        alias_sym = sp.Symbol(field._alias.strip("\\"))
        value = value.subs(field.generator, alias_sym)
    return sp.latex(value)

class Scalar:
    """An element of a Field, with arithmetic closed in that field."""

    def __init__(self, value, field):
        self.field = field
        self._sympy = self._coerce(value)

    def _coerce(self, value):
        if isinstance(value, Scalar):
            if value.field != self.field:
                raise TypeError(
                    f"Scalar in {self.field!r} cannot coerce {value!r} "
                    f"in {value.field!r}; build explicitly")
            return value._sympy
        return sp.sympify(value)

    # ---- arithmetic ------------------------------------------------

    def _op(self, other, func):
        if isinstance(other, Scalar):
            if other.field != self.field:
                raise TypeError(
                    f"cannot combine Scalar in {self.field!r} with "
                    f"Scalar in {other.field!r}")
            return Scalar(func(self._sympy, other._sympy), self.field)
        return Scalar(func(self._sympy, sp.sympify(other)), self.field)

    def __add__(self, other):  return self._op(other, lambda a, b: a + b)
    def __radd__(self, other): return self._op(other, lambda a, b: b + a)
    def __sub__(self, other):  return self._op(other, lambda a, b: a - b)
    def __rsub__(self, other): return self._op(other, lambda a, b: b - a)
    def __mul__(self, other):  return self._op(other, lambda a, b: a * b)
    def __rmul__(self, other): return self._op(other, lambda a, b: b * a)
    def __truediv__(self, other):  return self._op(other, lambda a, b: a / b)
    def __rtruediv__(self, other): return self._op(other, lambda a, b: b / a)
    def __pow__(self, n): return Scalar(self._sympy ** n, self.field)
    def __neg__(self):    return Scalar(-self._sympy, self.field)

    def is_zero(self):
        return sp.simplify(self._sympy) == 0

    # ---- comparison / hashing -------------------------------------

    def __eq__(self, other):
        try:
            rhs = self._coerce(other)
        except Exception:
            return NotImplemented
        return sp.simplify(self._sympy - rhs) == 0
    
    def __hash__(self):
        return hash((self.field, sp.simplify(self._sympy)))    

    # ---- display --------------------------------------------------

    def _latex_inner(self):
        """LaTeX without $...$; used both by _repr_latex_ and by Polynomial."""
        return _scalar_latex(self._sympy, self.field)

    def _repr_latex_(self):
        return "$" + self._latex_inner() + "$"

    def __repr__(self):
        return f"Scalar({self._sympy!r}, {self.field!r})"

    def display(self):
            s = self._repr_latex_()
            if _HAVE_IPYTHON:
                _display(Latex(s))
            else:
                print(s)

def M(deg,fld=None):
    if fld is None:
        fld = QQ
    return Polynomial.monomial(deg,fld)

class Polynomial:
    """A polynomial over a Field, as an ascending list of Scalars."""

    def __init__(self, coeffs, field=None):
        if field is None:
            field = QQ
        self.field = field
        self._coeffs = [c if isinstance(c, Scalar) else Scalar(c, field)
                        for c in coeffs]
        self._strip_trailing_zeros()

    def _strip_trailing_zeros(self):
        while self._coeffs and self._coeffs[-1].is_zero():
            self._coeffs.pop()

    # ---- basic properties -----------------------------------------

    @property
    def degree(self):
        return len(self._coeffs) - 1 if self._coeffs else -1

    @property
    def leading_coeff(self):
        return self._coeffs[-1] if self._coeffs else Scalar(0, self.field)

    def is_zero(self):
        return len(self._coeffs) == 0

    def __len__(self):     return len(self._coeffs)
    def __getitem__(self, i):
        if 0 <= i < len(self._coeffs):
            return self._coeffs[i]
        return Scalar(0, self.field)
    def __iter__(self):    return iter(self._coeffs)

    # ---- monomials

    @classmethod
    def monomial(cls, deg, fld):
        coeffs = [0] * deg
        coeffs.append(1)
        return Polynomial(coeffs, field=fld)

    # ---- arithmetic -----------------------------------------------

    def _check_field(self, other):
        if isinstance(other, Polynomial) and other.field != self.field:
            raise TypeError("polynomials are over different fields")

    def __add__(self, other):
        self._check_field(other)
        n = max(len(self._coeffs), len(other._coeffs))
        return Polynomial([self[i] + other[i] for i in range(n)], self.field)

    def __sub__(self, other):
        self._check_field(other)
        n = max(len(self._coeffs), len(other._coeffs))
        return Polynomial([self[i] - other[i] for i in range(n)], self.field)

    def __mul__(self, other):
        if not isinstance(other, Polynomial):
            return Polynomial([c * other for c in self._coeffs], self.field)
        self._check_field(other)
        n = len(self._coeffs) + len(other._coeffs) - 1
        if n <= 0:
            return Polynomial([], self.field)
        result = [Scalar(0, self.field) for _ in range(n)]
        for i, a in enumerate(self._coeffs):
            for j, b in enumerate(other._coeffs):
                result[i + j] = result[i + j] + a * b
        return Polynomial(result, self.field)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        return Polynomial([-c for c in self._coeffs], self.field)

    def __pow__(self, n):
        if n < 0:
            raise ValueError("negative powers not supported")
        result = Polynomial([Scalar(1, self.field)], self.field)
        for _ in range(n):
            result = result * self
        return result

    def __eq__(self, other):
            if not isinstance(other, Polynomial):
                return NotImplemented
            if other.field != self.field:
                return False
            if len(self._coeffs) != len(other._coeffs):
                return False
            return all(a == b for a, b in zip(self._coeffs, other._coeffs))
    
    def __ne__(self, other):
        eq = self.__eq__(other)
        if eq is NotImplemented:
            return eq
        return not eq

    def __hash__(self):
        # coefficients are Scalars, which are hashable
        return hash((self.field, tuple(c._sympy for c in self._coeffs)))

    def factor(self):
        """Factor this polynomial over its field.

        Returns a Factorization: a list-like object of (Polynomial,
        multiplicity) pairs, each factor irreducible over the field.
        """
        _, factors = self.to_sympy_poly().factor_list()
        wrapped = [(Polynomial.from_sympy_poly(fac, self.field), mult)
                for fac, mult in factors]
        return Factorization(wrapped, self.field)

    # ---- conversion -----------------------------------------------

    @classmethod
    def from_sympy_poly(cls, p, field):
        """Build a Polynomial from a sympy Poly (over ``field.sympy_domain``)."""
        coeffs_expr = p.all_coeffs()          # descending
        return cls([Scalar(c, field) for c in reversed(coeffs_expr)], field)

    def to_sympy_poly(self, gen=None):
        if gen is None:
            gen = sp.Symbol("x")
        expr = sp.Add(*[self._coeffs[i]._sympy * gen**i
                        for i in range(len(self._coeffs))])
        return sp.Poly(expr, gen, domain=self.field.sympy_domain)


    # ---- display --------------------------------------------------

    def _repr_latex_(self):
        if not self._coeffs:
            return "$0$"
        x = sp.Symbol("x")
        terms = []
        for i in range(len(self._coeffs) - 1, -1, -1):
            c = self._coeffs[i]
            if c.is_zero():
                continue
            c_latex = c._latex_inner()
            if i == 0:
                terms.append(c_latex)
            elif i == 1:
                if c_latex == "1":     terms.append("x")
                elif c_latex == "-1":  terms.append("-x")
                else:                  terms.append(f"{c_latex}\\, x")
            else:
                if c_latex == "1":     terms.append(f"x^{{{i}}}")
                elif c_latex == "-1":  terms.append(f"-x^{{{i}}}")
                else:                  terms.append(f"{c_latex}\\, x^{{{i}}}")
        body = " + ".join(terms).replace("+ -", "- ")
        return f"${body}$"

    def __repr__(self):
        return (f"Polynomial({[c._sympy for c in self._coeffs]!r}, "
                f"{self.field!r})")

class Factorization:
    """A factorization of a Polynomial over a field: a list of
    (Polynomial, multiplicity) pairs, each factor irreducible."""

    def __init__(self, factors, field):
        # normalize: sort by degree then by coefficient tuple for stable display
        self.field = field
        self._factors = list(factors)          # [(Polynomial, int), ...]

    @property
    def factors(self):
        return list(self._factors)

    def expand(self):
        """The product of the factors, as an expanded Polynomial."""
        result = Polynomial([Scalar(1, self.field)], self.field)
        for fac, mult in self._factors:
            result = result * (fac ** mult)
        return result

    def _repr_latex_(self):
        if not self._factors:
            return "$1$"
        parts = []
        for fac, mult in self._factors:
            inner = fac._repr_latex_().strip("$")
            # parens only for degree >= 1 (a constant factor stays bare)
            if fac.degree == 0:
                parts.append(inner)
            else:
                part = f"({inner})"
                if mult != 1:
                    part += f"^{{{mult}}}"
                parts.append(part)
        return "$" + " ".join(parts) + "$"

    def __len__(self):
        return len(self._factors)

    def __iter__(self):
        return iter(self._factors)

    def __getitem__(self, i):
        return self._factors[i]

    def __repr__(self):
        return f"Factorization({self._factors!r}, {self.field!r})"