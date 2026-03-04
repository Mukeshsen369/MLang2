"""
MLang Step-by-Step Solver
==========================
Shows working for algebra, calculus, and simplification.

Triggered by:
  "show steps for solve x^2 - 5x + 6 = 0"
  "step by step: integrate x^2"
  "derive sin(x)"
  "simplify (x^2 - 1)/(x - 1) step by step"
  "factor x^3 - 8"
  "expand (x+2)^4"
  "partial fractions 1/(x^2 - 1)"
"""

import re
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# TRIGGERS
# ─────────────────────────────────────────────────────────────────────────────

_STEP_TRIGGERS = [
    r"show\s+steps?\s+(?:for\s+)?(.+)",
    r"step[- ]by[- ]step[:\s]+(.+)",
    r"work(?:ing)?\s+(?:out\s+|for\s+)?(.+)",
    r"how\s+(?:do\s+(?:you|i)|to)\s+(?:solve|simplify|factor|expand|integrate|differentiate)\s+(.+)",
    r"derive\s+(.+)",
    r"(?:solve|simplify|factor|expand|integrate|differentiate)\s+(.+)\s+step[- ]by[- ]step",
    r"(.+)\s+with\s+steps",
    r"walk\s+(?:me\s+)?through\s+(.+)",
]

_STEP_ACTIONS = {
    "solve": r"(?:solve|find\s+roots?\s+of|zeros?\s+of)\s+",
    "simplify": r"simplif(?:y|ication\s+of)\s+",
    "factor": r"factor(?:ize|ise)?\s+",
    "expand": r"expand(?:ing)?\s+",
    "integrate": r"integrat(?:e|ion\s+of)\s+",
    "differentiate": r"(?:differentiat(?:e|ion\s+of)|derive|derivative\s+of)\s+",
    "partial_fractions": r"partial\s+fractions?\s+(?:of\s+)?",
    "complete_square": r"complete\s+the\s+square\s+(?:for\s+|of\s+)?",
}


def _detect_step_query(text: str) -> Optional[tuple]:
    """Return (action, expression) or None."""
    tl = text.strip()

    for pattern in _STEP_TRIGGERS:
        m = re.match(pattern, tl, re.IGNORECASE)
        if m:
            inner = m.group(1).strip()
            # Now detect action within inner
            for action, action_pat in _STEP_ACTIONS.items():
                if re.match(action_pat, inner, re.IGNORECASE):
                    expr = re.sub(action_pat, "", inner, flags=re.IGNORECASE).strip()
                    return action, expr
            # No explicit action — guess from context
            if "=" in inner:
                return "solve", inner
            if any(w in inner.lower() for w in ["factor", "factoris"]):
                return "factor", inner
            if any(w in inner.lower() for w in ["expand", "(x+"]):
                return "expand", inner
            return "simplify", inner

    # Direct "derive X" or "factor X"
    for action, action_pat in _STEP_ACTIONS.items():
        m = re.match(action_pat + r"(.+)", tl, re.IGNORECASE)
        if m:
            return action, m.group(1).strip()

    return None


# ─────────────────────────────────────────────────────────────────────────────
# STEP-BY-STEP SOLVERS
# ─────────────────────────────────────────────────────────────────────────────

def _prep_sympy(expr_str: str):
    """Parse expression string into sympy expression."""
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, \
        implicit_multiplication_application

    transforms = standard_transformations + (implicit_multiplication_application,)
    local = {s: sp.Symbol(s) for s in "xyzabcntkm"}
    local.update({"e": sp.E, "pi": sp.pi, "inf": sp.oo, "sqrt": sp.sqrt,
                   "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
                   "log": sp.log, "ln": sp.log, "exp": sp.exp,
                   "abs": sp.Abs})
    # Normalize
    s = expr_str.replace("^", "**").replace("×", "*").replace("÷", "/")
    return parse_expr(s, local_dict=local, transformations=transforms)


def _steps_solve(expr_str: str) -> str:
    """Step-by-step equation solving."""
    import sympy as sp

    lines = [f"Solve:  {expr_str}", "─" * 50]

    # Parse: handle "expr = 0" or "lhs = rhs"
    if "=" in expr_str:
        parts = expr_str.split("=", 1)
        lhs_str, rhs_str = parts[0].strip(), parts[1].strip()
    else:
        lhs_str, rhs_str = expr_str.strip(), "0"

    try:
        lhs = _prep_sympy(lhs_str)
        rhs = _prep_sympy(rhs_str)
        eq = lhs - rhs

        # Detect variable
        free = eq.free_symbols
        if not free:
            lines.append("No variables found.")
            return "\n".join(lines)
        x = sorted(free, key=str)[0]

        lines.append(f"Step 1  Write in standard form:")
        lines.append(f"        {sp.pretty(eq, use_unicode=False)} = 0")

        # Try to collect and identify type
        poly = sp.Poly(eq, x) if eq.is_polynomial(x) else None

        if poly:
            degree = poly.degree()
            coeffs = poly.all_coeffs()
            lines.append(f"\nStep 2  Identify equation type:")
            type_name = {1: "linear", 2: "quadratic", 3: "cubic"}.get(degree, f"degree-{degree} polynomial")
            lines.append(f"        Degree {degree} ({type_name})")

            if degree == 1:
                # ax + b = 0
                a, b = coeffs
                lines.append(f"\nStep 3  Isolate {x}:")
                lines.append(f"        {a}·{x} = {-b}")
                lines.append(f"        {x} = {sp.Rational(-b, a)}")

            elif degree == 2:
                a, b, c = [sp.nsimplify(k) for k in coeffs]
                lines.append(f"\nStep 3  Coefficients:  a={a},  b={b},  c={c}")

                # Try factoring first
                factored = sp.factor(eq)
                if factored != eq and "*" in str(factored):
                    lines.append(f"\nStep 4  Factor:")
                    lines.append(f"        {factored} = 0")
                    lines.append(f"\nStep 5  Set each factor to zero:")
                    sols = sp.solve(eq, x)
                    for s in sols:
                        lines.append(f"        {x} = {s}")
                else:
                    # Quadratic formula
                    disc = b**2 - 4*a*c
                    lines.append(f"\nStep 4  Discriminant:  b² - 4ac = {b}² - 4·{a}·{c} = {disc}")
                    if disc >= 0:
                        lines.append(f"\nStep 5  Quadratic formula:  x = (-b ± √Δ) / 2a")
                        lines.append(f"        x = ({-b} ± √{disc}) / {2*a}")
                        x1 = (-b + sp.sqrt(disc)) / (2*a)
                        x2 = (-b - sp.sqrt(disc)) / (2*a)
                        lines.append(f"        x₁ = {sp.simplify(x1)}")
                        lines.append(f"        x₂ = {sp.simplify(x2)}")
                    else:
                        lines.append(f"\nStep 5  Discriminant < 0 → complex roots")
                        lines.append(f"        x = ({-b} ± i√{-disc}) / {2*a}")

            elif degree == 3:
                lines.append(f"\nStep 3  Try rational root theorem:")
                sols = sp.solve(eq, x)
                if sols:
                    lines.append(f"        Found root(s): {', '.join(str(s) for s in sols)}")
                    # Factor out known root
                    if len(sols) >= 1:
                        r1 = sols[0]
                        quotient = sp.div(eq, x - r1, x)[0]
                        lines.append(f"\nStep 4  Factor: ({x} - {r1})({sp.expand(quotient)}) = 0")
                        lines.append(f"\nStep 5  Solve remainder:")
                        rem_sols = sp.solve(quotient, x)
                        for s in rem_sols:
                            lines.append(f"        {x} = {s}")

            else:
                # Higher degree — numerical
                sols = sp.solve(eq, x)
                lines.append(f"\nStep 3  Solve (higher degree):")
                for s in sols:
                    lines.append(f"        {x} = {sp.simplify(s)}")

        else:
            # Transcendental
            lines.append(f"\nStep 2  Transcendental equation — isolate {x}")
            sols = sp.solve(eq, x)
            if sols:
                lines.append(f"\nStep 3  Solution(s):")
                for s in sols:
                    lines.append(f"        {x} = {s}")
            else:
                lines.append(f"\nStep 3  No closed-form solution found.")
                lines.append(f"        Numerical: use Newton's method or root-finding.")

        # Final answer box
        all_sols = sp.solve(eq, x)
        if all_sols:
            lines.append(f"\n{'─'*50}")
            lines.append("Answer:")
            for s in all_sols:
                lines.append(f"  {x} = {sp.nsimplify(s, rational=True)}")

    except Exception as e:
        lines.append(f"Could not solve: {e}")

    return "\n".join(lines)


def _steps_factor(expr_str: str) -> str:
    """Step-by-step factoring."""
    import sympy as sp

    lines = [f"Factor:  {expr_str}", "─" * 50]
    try:
        expr = _prep_sympy(expr_str)
        free = sorted(expr.free_symbols, key=str)
        x = free[0] if free else sp.Symbol("x")

        lines.append(f"Step 1  Original expression:  {expr}")

        # GCD / common factor
        if expr.is_polynomial(x):
            poly = sp.Poly(expr, x)
            content = poly.content()
            if content != 1:
                lines.append(f"\nStep 2  Pull out GCF = {content}:")
                lines.append(f"        {content} · {sp.factor(expr / content)}")
            else:
                lines.append(f"\nStep 2  No common numerical factor.")

        factored = sp.factor(expr)
        lines.append(f"\nStep 3  Factored form:")
        lines.append(f"        {factored}")

        # Verify
        expanded_back = sp.expand(factored)
        ok = sp.simplify(expanded_back - expr) == 0
        lines.append(f"\nStep 4  Verify by expanding:  {expanded_back}  ✓" if ok
                     else f"\nStep 4  Verify: {expanded_back}")

        lines.append(f"\n{'─'*50}")
        lines.append(f"Answer:  {factored}")

    except Exception as e:
        lines.append(f"Could not factor: {e}")
    return "\n".join(lines)


def _steps_expand(expr_str: str) -> str:
    """Step-by-step expansion."""
    import sympy as sp

    lines = [f"Expand:  {expr_str}", "─" * 50]
    try:
        expr = _prep_sympy(expr_str)
        lines.append(f"Step 1  Expression:  {expr}")

        # Check if it's a power of a binomial
        if expr.is_Pow:
            base, exp = expr.as_base_exp()
            if base.is_Add and exp.is_Integer and 2 <= exp <= 6:
                n = int(exp)
                lines.append(f"\nStep 2  Binomial theorem:  (a+b)^{n}")
                lines.append(f"        (a+b)^n = Σ C(n,k)·a^(n-k)·b^k,  k=0..{n}")
                terms = []
                args = list(base.as_ordered_terms())
                if len(args) == 2:
                    a, b = args
                    for k in range(n+1):
                        c = sp.binomial(n, k)
                        term = c * a**(n-k) * b**k
                        terms.append(f"  k={k}: C({n},{k})·{a}^{n-k}·({b})^{k} = {sp.expand(term)}")
                    lines.append("\n" + "\n".join(terms))

        expanded = sp.expand(expr)
        lines.append(f"\nStep 3  Distribute and collect like terms:")
        lines.append(f"        {expanded}")

        lines.append(f"\n{'─'*50}")
        lines.append(f"Answer:  {expanded}")

    except Exception as e:
        lines.append(f"Could not expand: {e}")
    return "\n".join(lines)


def _steps_simplify(expr_str: str) -> str:
    """Step-by-step simplification."""
    import sympy as sp

    lines = [f"Simplify:  {expr_str}", "─" * 50]
    try:
        expr = _prep_sympy(expr_str)
        lines.append(f"Step 1  Parse:  {expr}")

        # Try different simplification strategies, show each
        results = []
        for fn_name, fn in [("cancel", sp.cancel), ("simplify", sp.simplify),
                              ("trigsimp", sp.trigsimp), ("radsimp", sp.radsimp)]:
            try:
                r = fn(expr)
                if r != expr:
                    results.append((fn_name, r))
            except Exception:
                pass

        if results:
            for i, (name, r) in enumerate(results, 2):
                lines.append(f"\nStep {i}  Apply {name}:")
                lines.append(f"        {r}")
            final = results[-1][1]
        else:
            final = sp.simplify(expr)
            lines.append(f"\nStep 2  Already in simplest form.")

        lines.append(f"\n{'─'*50}")
        lines.append(f"Answer:  {final}")

    except Exception as e:
        lines.append(f"Could not simplify: {e}")
    return "\n".join(lines)


def _steps_differentiate(expr_str: str) -> str:
    """Step-by-step differentiation."""
    import sympy as sp

    lines = [f"Differentiate:  {expr_str}", "─" * 50]
    try:
        expr = _prep_sympy(expr_str)
        free = sorted(expr.free_symbols, key=str)
        x = next((s for s in free if str(s) == "x"), free[0] if free else sp.Symbol("x"))

        lines.append(f"Step 1  f({x}) = {expr}")
        lines.append(f"        Find  d/d{x} [f({x})]")

        # Identify rule
        if expr.is_Add:
            lines.append(f"\nStep 2  Sum rule: differentiate each term")
            terms = expr.as_ordered_terms()
            dterms = []
            for t in terms:
                dt = sp.diff(t, x)
                lines.append(f"        d/d{x}[{t}] = {dt}")
                dterms.append(dt)
        elif expr.is_Mul:
            factors = expr.as_ordered_factors()
            if len(factors) == 2:
                u, v = factors
                lines.append(f"\nStep 2  Product rule: d/dx[u·v] = u'v + uv'")
                du = sp.diff(u, x)
                dv = sp.diff(v, x)
                lines.append(f"        u = {u},  u' = {du}")
                lines.append(f"        v = {v},  v' = {dv}")
                lines.append(f"        u'v + uv' = {sp.expand(du*v)} + {sp.expand(u*dv)}")
        elif expr.is_Pow:
            base, exp = expr.as_base_exp()
            if exp.is_Number:
                lines.append(f"\nStep 2  Power rule: d/dx[x^n] = n·x^(n-1)")
                lines.append(f"        n = {exp},  base = {base}")
        elif expr.has(sp.sin) or expr.has(sp.cos):
            lines.append(f"\nStep 2  Trig derivative rules apply")
        elif expr.has(sp.exp) or expr.has(sp.log):
            lines.append(f"\nStep 2  Exponential/log rules apply")
        else:
            lines.append(f"\nStep 2  Apply differentiation rules")

        result = sp.diff(expr, x)
        simplified = sp.simplify(result)

        lines.append(f"\nStep 3  Result:")
        lines.append(f"        {result}")
        if simplified != result:
            lines.append(f"\nStep 4  Simplify:")
            lines.append(f"        {simplified}")

        lines.append(f"\n{'─'*50}")
        lines.append(f"Answer:  d/d{x}[{expr}] = {simplified}")

    except Exception as e:
        lines.append(f"Could not differentiate: {e}")
    return "\n".join(lines)


def _steps_integrate(expr_str: str) -> str:
    """Step-by-step integration."""
    import sympy as sp

    # Check for definite integral
    bounds_m = re.search(r"from\s+([^\s]+)\s+to\s+([^\s]+)", expr_str, re.IGNORECASE)
    if bounds_m:
        expr_part = expr_str[:bounds_m.start()].strip()
        a_str, b_str = bounds_m.group(1), bounds_m.group(2)
    else:
        expr_part = expr_str
        a_str = b_str = None

    lines = [f"Integrate:  {expr_str}", "─" * 50]
    try:
        expr = _prep_sympy(expr_part)
        free = sorted(expr.free_symbols, key=str)
        x = next((s for s in free if str(s) == "x"), free[0] if free else sp.Symbol("x"))

        lines.append(f"Step 1  f({x}) = {expr}")
        if a_str:
            lines.append(f"        Definite integral from {a_str} to {b_str}")
        else:
            lines.append(f"        Indefinite integral with respect to {x}")

        # Identify technique
        if expr.is_Add:
            lines.append(f"\nStep 2  Sum rule: integrate each term separately")
            for t in expr.as_ordered_terms():
                it = sp.integrate(t, x)
                lines.append(f"        ∫{t} d{x} = {it}")
        elif expr.is_Pow and x in expr.as_base_exp()[0].free_symbols:
            n = expr.as_base_exp()[1]
            if n != -1:
                lines.append(f"\nStep 2  Power rule: ∫x^n dx = x^(n+1)/(n+1) + C")
                lines.append(f"        n = {n},  n+1 = {n+1}")
        elif expr.has(sp.sin) or expr.has(sp.cos):
            lines.append(f"\nStep 2  Standard trig integral")
        elif expr.has(sp.exp):
            lines.append(f"\nStep 2  Exponential integral: ∫e^x dx = e^x + C")
        elif expr.has(sp.log):
            lines.append(f"\nStep 2  Log integral")
        else:
            lines.append(f"\nStep 2  Apply integration rules")

        indefinite = sp.integrate(expr, x)
        lines.append(f"\nStep 3  Antiderivative:")
        lines.append(f"        F({x}) = {indefinite} + C")

        if a_str and b_str:
            a = _prep_sympy(a_str)
            b = _prep_sympy(b_str)
            lines.append(f"\nStep 4  Fundamental theorem: F({b_str}) - F({a_str})")
            fa = indefinite.subs(x, a)
            fb = indefinite.subs(x, b)
            lines.append(f"        F({b_str}) = {sp.simplify(fb)}")
            lines.append(f"        F({a_str}) = {sp.simplify(fa)}")
            result = sp.simplify(fb - fa)
            lines.append(f"\nStep 5  F({b_str}) - F({a_str}) = {result}")
            lines.append(f"\n{'─'*50}")
            lines.append(f"Answer:  {result}")
        else:
            lines.append(f"\n{'─'*50}")
            lines.append(f"Answer:  {indefinite} + C")

    except Exception as e:
        lines.append(f"Could not integrate: {e}")
    return "\n".join(lines)


def _steps_complete_square(expr_str: str) -> str:
    """Step-by-step completing the square."""
    import sympy as sp

    lines = [f"Complete the square:  {expr_str}", "─" * 50]
    try:
        expr = _prep_sympy(expr_str)
        x = sp.Symbol("x")
        poly = sp.Poly(expr, x)

        if poly.degree() != 2:
            lines.append("Completing the square requires a degree-2 polynomial.")
            return "\n".join(lines)

        a, b, c = [sp.nsimplify(k) for k in poly.all_coeffs()]
        lines.append(f"Step 1  ax² + bx + c  with  a={a},  b={b},  c={c}")

        if a != 1:
            lines.append(f"\nStep 2  Factor out a={a}:")
            lines.append(f"        {a}(x² + {sp.Rational(b,a)}x) + {c}")

        h = sp.Rational(b, 2*a)
        lines.append(f"\nStep 3  Half of b/a:  {sp.Rational(b,a)}/2 = {h}")
        lines.append(f"        Add and subtract ({h})² = {h**2} inside:")
        lines.append(f"        {a}(x² + {sp.Rational(b,a)}x + {h**2} - {h**2}) + {c}")

        lines.append(f"\nStep 4  Factor perfect square trinomial:")
        result = sp.sqrtdenest(sp.nsimplify(a*(x + h)**2 + c - a*h**2))
        k = c - a*h**2
        lines.append(f"        {a}(x + {h})² + {k}")

        lines.append(f"\n{'─'*50}")
        lines.append(f"Answer:  {a}(x + {h})² + {k}")
        lines.append(f"         Vertex: ({-h}, {k})")

    except Exception as e:
        lines.append(f"Could not complete the square: {e}")
    return "\n".join(lines)


def _steps_partial_fractions(expr_str: str) -> str:
    """Step-by-step partial fraction decomposition."""
    import sympy as sp

    lines = [f"Partial fractions:  {expr_str}", "─" * 50]
    try:
        expr = _prep_sympy(expr_str)
        x = sp.Symbol("x")

        lines.append(f"Step 1  Expression:  {expr}")

        # Factor denominator
        n, d = sp.fraction(expr)
        lines.append(f"\nStep 2  Numerator:    {n}")
        lines.append(f"        Denominator:  {d}")

        d_factored = sp.factor(d)
        lines.append(f"\nStep 3  Factor denominator:  {d_factored}")

        result = sp.apart(expr, x)
        lines.append(f"\nStep 4  Decompose (solve for A, B, C...):")
        lines.append(f"        {result}")

        # Verify
        recombined = sp.simplify(result - expr)
        ok = recombined == 0
        lines.append(f"\nStep 5  Verify:  recombines to original  {'✓' if ok else '✗'}")

        lines.append(f"\n{'─'*50}")
        lines.append(f"Answer:  {result}")

    except Exception as e:
        lines.append(f"Could not decompose: {e}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

_ACTION_MAP = {
    "solve":            _steps_solve,
    "factor":           _steps_factor,
    "expand":           _steps_expand,
    "simplify":         _steps_simplify,
    "differentiate":    _steps_differentiate,
    "integrate":        _steps_integrate,
    "complete_square":  _steps_complete_square,
    "partial_fractions": _steps_partial_fractions,
}


def solve_steps(text: str) -> Optional[str]:
    """
    Entry point for step-by-step solver.
    Returns formatted step-by-step solution or None if not a step query.
    """
    detected = _detect_step_query(text.strip())
    if not detected:
        return None
    action, expr = detected
    fn = _ACTION_MAP.get(action)
    if not fn:
        return None
    try:
        return fn(expr)
    except Exception as e:
        return f"Step-by-step error: {e}"
