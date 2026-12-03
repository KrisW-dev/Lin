"""qlib.parser — strict parsers for linear maps, quadratic forms,
and bilinear forms over Q.

Canonical output is always a dict of Fractions:
  parse_linear     -> list[dict[int, Fraction]]        one dict per codomain coord

All parsers reject floats and non-conforming monomials by construction.
"""

from fractions import Fraction
import re


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class ParseError(Exception):
    """Parse failure with a character position for caret display."""

    def __init__(self, msg, pos, text):
        self.msg = msg
        self.pos = pos
        self.text = text
        super().__init__(self._format())

    def _format(self):
        caret = " " * self.pos + "^"
        return f"{self.msg} (at position {self.pos})\n  {self.text}\n  {caret}"


# --------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"""
    \s+
  | (?P<num>\d+/\d+|\d+)
  | (?P<op>\*\*|[+\-*/^(),\[\]])
""", re.VERBOSE)

class _Token:
    __slots__ = ("kind", "value", "pos")

    def __init__(self, kind, value, pos):
        self.kind = kind
        self.value = value
        self.pos = pos

    def __repr__(self):
        return f"Token({self.kind!r}, {self.value!r}, {self.pos})"


def _tokenize(text, names):
    """Yield tokens.  ``names`` is the set of allowed atom names."""
    # Longest-match first so x1' beats x1 and x1 beats x.
    name_list = sorted(names, key=len, reverse=True)
    name_re = re.compile(
        "|".join(re.escape(n) for n in name_list) if name_list else r"(?!)"
    )

    pos = 0
    n = len(text)
    while pos < n:
        # whitespace
        if text[pos].isspace():
            pos += 1
            continue
        # name atom (try before number so 'x1' isn't read as 'x' then '1')
        m = name_re.match(text, pos)
        if m:
            yield _Token("name", m.group(0), pos)
            pos = m.end()
            continue
        # number / operator
        m = _TOKEN_RE.match(text, pos)
        if m:
            if m.group("num") is not None:
                yield _Token("num", m.group("num"), pos)
            else:
                yield _Token("op", m.group("op"), pos)
            pos = m.end()
            continue
        raise ParseError(f"caractère inattendu {text[pos]!r}", pos, text)

    yield _Token("eof", None, n)


# --------------------------------------------------------------------------
# Shared sum parser
# --------------------------------------------------------------------------
#
#   sum   ::= sign? term (('+'|'-') term)*
#   term  ::= coef? factor ('*' factor)*
#   coef  ::= NUM '/' NUM | NUM | '(' '-'? NUM '/' NUM ')' '*'
#   factor::= name | name '^' NUM        # '^NUM' kept so validators can reject
#
# Each term is returned as (Fraction coeff, list[str] atoms, pos).

def _parse_number(tokens, i, text):
    """Parse NUM or NUM '/' NUM starting at tokens[i].  Returns (Fraction, i)."""
    tok = tokens[i]
    if tok.kind != "num":
        raise ParseError("nombre attendu", tok.pos, text)
    if "/" in tok.value:
        p, q = tok.value.split("/")
        val = Fraction(int(p), int(q))
    else:
        val = Fraction(int(tok.value))
    i += 1
    # Optional explicit '/ NUM' following a bare integer, e.g. "3/4" already
    # tokenised as a single num, but "3 / 4" arrives as num '/' num.
    if i + 1 < len(tokens) and tokens[i].kind == "op" and tokens[i].value == "/":
        if tokens[i + 1].kind != "num":
            raise ParseError("dénominateur attendu", tokens[i].pos, text)
        den_tok = tokens[i + 1]
        if "/" in den_tok.value:
            raise ParseError("dénominateur non entier", den_tok.pos, text)
        val = val / Fraction(int(den_tok.value))
        i += 2
    return val, i


def _parse_term(tokens, i, text):
    """Parse one term.  Returns (coeff, atoms, pos, i)."""
    start = i
    # leading sign
    sign = 1
    if tokens[i].kind == "op" and tokens[i].value in "+-":
        if tokens[i].value == "-":
            sign = -1
        i += 1

    # coefficient?  Either a number, or a parenthesised number, followed by '*'.
    coeff = Fraction(1)
    if tokens[i].kind == "num":
        coeff, i = _parse_number(tokens, i, text)
        if not (tokens[i].kind == "op" and tokens[i].value == "*"):
            raise ParseError(
                "'*' attendu après le coefficient", tokens[i].pos, text
            )
        i += 1
    elif (tokens[i].kind == "op" and tokens[i].value == "("
          and i + 1 < len(tokens)):
        # parenthesised coefficient, e.g. (-1/2)*x
        close = _find_close(tokens, i, text)
        inner = tokens[i + 1:close]
        coeff = _eval_frac_only(inner, text, tokens[i].pos)
        i = close + 1
        if not (tokens[i].kind == "op" and tokens[i].value == "*"):
            raise ParseError(
                "'*' attendu après le coefficient", tokens[i].pos, text
            )
        i += 1

    # factors
    atoms = []
    while True:
        if tokens[i].kind != "name":
            raise ParseError("symbole attendu", tokens[i].pos, text)
        atom = tokens[i].value
        i += 1
        # allow '^' NUM so validators can see and reject (e.g. x1**2)
        if tokens[i].kind == "op" and tokens[i].value in ("^", "**"):
            i += 1
            if tokens[i].kind != "num" or "/" in tokens[i].value:
                raise ParseError("exposant entier attendu", tokens[i].pos, text)
            exp = int(tokens[i].value)
            i += 1
            atoms.append((atom, exp))
        else:
            atoms.append((atom, 1))
        if tokens[i].kind == "op" and tokens[i].value == "*":
            i += 1
            continue
        break

    return sign * coeff, atoms, start, i


def _find_close(tokens, i, text):
    """tokens[i] is '('; return index of matching ')'."""
    depth = 0
    j = i
    while j < len(tokens):
        if tokens[j].kind == "op":
            if tokens[j].value == "(":
                depth += 1
            elif tokens[j].value == ")":
                depth -= 1
                if depth == 0:
                    return j
        j += 1
    raise ParseError("parenthèse non fermée", tokens[i].pos, text)


def _eval_frac_only(tokens, text, pos):
    """Evaluate a parenthesised rational subexpression (ints, '/', '-')."""
    # Only allow: INT | INT '/' INT | '-' INT ('/' INT)?
    i = 0
    sign = 1
    if i < len(tokens) and tokens[i].kind == "op" and tokens[i].value == "-":
        sign = -1
        i += 1
    if i >= len(tokens) or tokens[i].kind != "num":
        raise ParseError("coefficient rationnel attendu", pos, text)
    val, i = _parse_number(tokens, i, text)
    if i != len(tokens):
        raise ParseError("coefficient non trivial entre parenthèses",
                         pos, text)
    return sign * val

def _num_value(s):
    if "/" in s:
        p, q = s.split("/")
        return Fraction(int(p), int(q))
    return Fraction(int(s))

def _is_zero_form(tokens, i, stop_at):
    """True iff the remaining stream (up to a stop token) is a bare 0."""
    j = i
    if tokens[j].kind == "op" and tokens[j].value in "+-":
        j += 1
    if tokens[j].kind != "num":
        return False
    val = _num_value(tokens[j].value)
    if val != 0:
        return False
    j += 1
    return tokens[j].kind == "eof" or (
        tokens[j].kind == "op" and tokens[j].value in stop_at
    )

def _parse_sum(tokens, i, text, stop_at):
    """Parse a sum.  ``stop_at`` is a set of op-values that end the sum
    (e.g. {',', ']'} for top level, set() for EOF)."""
    if i >= len(tokens) or tokens[i].kind == "eof":
        raise ParseError("expression vide", i, text)
    if _is_zero_form(tokens, i, stop_at):
        return [], i + (2 if tokens[i].value in "+-" else 1)
    terms = []
    while True:
        coeff, atoms, pos, i = _parse_term(tokens, i, text)
        terms.append((coeff, atoms, pos))
        if tokens[i].kind == "op" and tokens[i].value in stop_at:
            return terms, i
        if tokens[i].kind == "op" and tokens[i].value in "+-":
            continue
        if tokens[i].kind == "eof" and "eof" in stop_at:
            return terms, i
        raise ParseError("'+' ou '-' attendu", tokens[i].pos, text)


# --------------------------------------------------------------------------
# Validators
# --------------------------------------------------------------------------

def _check_no_exponents(atoms, pos, text):
    for name, exp in atoms:
        if exp != 1:
            raise ParseError(
                f"exposant interdit sur {name!r}", pos, text
            )


def _validate_linear(terms, domain_names, text):
    index = {n: k for k, n in enumerate(domain_names)}
    out = {}
    for coeff, atoms, pos in terms:
        _check_no_exponents(atoms, pos, text)
        names_here = [a for (a, e) in atoms]
        if len(names_here) != 1:
            raise ParseError(
                f"terme linéaire attendu (un seul symbole), trouvé {names_here}",
                pos, text,
            )
        name = names_here[0]
        if name not in index:
            raise ParseError(
                f"{name!r} n'est pas dans le domaine {domain_names}",
                pos, text,
            )
        out[index[name]] = out.get(index[name], Fraction(0)) + coeff
    return {k: v for k, v in out.items() if v != 0}


def _validate_bilinear(terms, names, text):
    """Validate against a single alphabet ``names``; right slot is primed.

    Each term must have exactly two atoms, one unprimed (left) and one
    primed (right).  Factor order does not matter; the prime marks the slot.
    """
    index = {n: k for k, n in enumerate(names)}
    out = {}
    for coeff, atoms, pos in terms:
        _check_no_exponents(atoms, pos, text)
        names_here = [a for (a, _) in atoms]
        if len(names_here) != 2:
            raise ParseError(
                f"terme bilinéaire attendu (deux facteurs), trouvé {names_here}",
                pos, text,
            )
        primed_flags = [a.endswith("'") for a in names_here]
        if primed_flags == [True, True]:
            raise ParseError(
                f"un seul facteur primé attendu : {names_here}", pos, text)
        if primed_flags == [False, False]:
            raise ParseError(
                f"un seul facteur non primé attendu : {names_here}", pos, text)
        # left = unprimed, right = primed, regardless of written order
        if primed_flags[0]:
            primed_atom, plain_atom = names_here[0], names_here[1]
        else:
            plain_atom, primed_atom = names_here[0], names_here[1]
        base = primed_atom[:-1]
        if plain_atom not in index:
            raise ParseError(
                f"{plain_atom!r} hors de l'alphabet {names}", pos, text)
        if base not in index:
            raise ParseError(
                f"{base!r} hors de l'alphabet {names}", pos, text)
        i, j = index[plain_atom], index[base]
        out[(i, j)] = out.get((i, j), Fraction(0)) + coeff
    return {k: v for k, v in out.items() if v != 0}

def _validate_quadratic(terms, names, text):
    """Validate against a single alphabet ``names``; each term has total
    degree exactly 2.  Exponents up to 2 are allowed (only ``x_i^2`` can
    have exponent 2; and if so, no other factor in the term)."""
    index = {n: k for k, n in enumerate(names)}
    out = {}
    for coeff, atoms, pos in terms:
        # every atom must be in the alphabet
        for a, _ in atoms:
            if a not in index:
                raise ParseError(
                    f"{a!r} hors de l'alphabet {names}", pos, text)
        # classify term shape
        total_degree = sum(e for _, e in atoms)
        if total_degree != 2:
            raise ParseError(
                f"terme de degré 2 attendu, trouvé degré {total_degree} "
                f"dans {[a for a, _ in atoms]}", pos, text)
        # acceptable shapes: [("xi", 2)] or [("xi",1), ("xj",1)]
        if len(atoms) == 1 and atoms[0][1] == 2:
            i = j = index[atoms[0][0]]
            stored = coeff
        elif len(atoms) == 2 and all(e == 1 for _, e in atoms):
            a_name, b_name = atoms[0][0], atoms[1][0]
            i, j = sorted((index[a_name], index[b_name]))
            stored = coeff if i == j else coeff / 2
        else:
            raise ParseError(
                f"monôme quadratique invalide : {[a for a, _ in atoms]}",
                pos, text)
        out[(i, j)] = out.get((i, j), Fraction(0)) + stored
    return {k: v for k, v in out.items() if v != 0}


# --------------------------------------------------------------------------
# Public parsers
# --------------------------------------------------------------------------

def parse_linear(text, domain_names):
    """Parse a comma-separated list of linear forms in ``domain_names``.

    Returns ``list[dict[int, Fraction]]`` — one dict per component.
    A bare expression returns a one-element list.
    """
    domain_names = [str(n) for n in domain_names]
    tokens = list(_tokenize(text, set(domain_names)))
    pieces = _split_top_level(tokens, text)
    result = []
    for toks, start in pieces:
        terms, _ = _parse_sum(toks, 0, text, {"eof"})
        result.append(_validate_linear(_shift(terms, start),
                                       domain_names, text))
    return result

def parse_polynomial(text, var="x"):
    """Parse a polynomial expression in ``var``, returning the list of
    coefficients in ascending order (as Fractions).

    Accepts implicit multiplication (``2x``) and ``^`` for exponentiation
    (``x^2``).
    """
    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations,
        implicit_multiplication_application, convert_xor,
    )
    from sympy import Symbol, Poly, QQ
    from fractions import Fraction

    x = Symbol(var)
    transformations = (
        standard_transformations
        + (implicit_multiplication_application, convert_xor)
    )
    expr = parse_expr(text, local_dict={var: x},
                      transformations=transformations)
    poly = Poly(expr, x, domain=QQ)   # raises PolynomialError if not poly
    coeffs = poly.all_coeffs()        # descending
    return [Fraction(int(c.p), int(c.q)) for c in reversed(coeffs)]

# --------------------------------------------------------------------------
# Top-level splitting for parse_linear
# --------------------------------------------------------------------------

def _split_top_level(tokens, text):
    """Split token stream on top-level commas, stripping optional [ ].

    Returns list of (tokens_slice_with_eof, global_start_pos).
    """
    # strip outer brackets if present
    body = tokens[:-1]  # drop eof
    if body and body[0].kind == "op" and body[0].value == "[":
        if not (body[-1].kind == "op" and body[-1].value == "]"):
            raise ParseError("']' attendu", body[-1].pos, text)
        body = body[1:-1]

    pieces = []
    current = []
    depth = 0
    start = 0
    for tok in body:
        if tok.kind == "op":
            if tok.value in "([":
                depth += 1
            elif tok.value in ")]":
                depth -= 1
            elif tok.value == "," and depth == 0:
                pieces.append((_with_eof(current, tok.pos), start))
                current = []
                start = tok.pos + 1
                continue
        if not current:
            start = tok.pos
        current.append(tok)
    if current:
        pieces.append((_with_eof(current, tokens[-1].pos), start))
    return pieces


def _with_eof(tokens, eof_pos):
    return list(tokens) + [_Token("eof", None, eof_pos)]


def _shift(terms, offset):
    return [(c, a, p + offset) for (c, a, p) in terms]