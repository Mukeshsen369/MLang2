"""
MLang Step-by-Step Solver
==========================
Shows full working for:
  - Quadratic equations (factoring, completing square, quadratic formula)
  - Linear equations
  - Differentiation (product/chain/quotient rules called out)
  - Integration (substitution, by-parts, standard forms)
  - System of equations (substitution, elimination)
  - Simplification steps
  - Unit conversions

Trigger:  "show steps for ..."  /  "solve step by step ..."  /  "work out ..."
"""

import re
import sympy as sp
from typing import Optional

x, y, z, t, n = sp.symbols("x y z t n")
_SYMS = {"x": x, "y": y, "z": z, "t": t, "n": n}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _sym(name: str) -> sp.Symbol:
    return _SYMS.get(name, sp.Symbol(name))

def _parse_expr(s: str) -> Optional[sp.Expr]:
    """Parse a string to sympy expression."""
    s = s.strip()
    s = re.sub(r"\^", "**", s)
    s = re.sub(r"(\d)([A-Za-z])", r"\1*\2", s)   # 2x → 2*x
    try:
        return sp.sympify(s, locals=_SYMS)
    except Exception:
        return None

def _fmt(expr) -> str:
    """Format sympy expr nicely."""
    s = str(expr)
    s = s.replace("**", "^").replace("*", "·")
    return s

def _frac(num, den) -> str:
    if den == 1:
        return str(num)
    return f"({num}/{den})"

# ── Quadratic solver ──────────────────────────────────────────────────────────

def _solve_quadratic_steps(a, b, c, var="x") -> str:
    """Full worked solution of ax^2 + bx + c = 0"""
    lines = []
    V = sp.Symbol(var)
    expr = a*V**2 + b*V + c

    lines.append(f"Solve:  {_fmt(expr)} = 0")
    lines.append("")

    # Step 1 — identify coefficients
    lines.append(f"  Step 1 — Identify coefficients")
    lines.append(f"    a = {a},  b = {b},  c = {c}")
    lines.append("")

    # Step 2 — try factoring first (integer roots only)
    factored = sp.factor(expr)
    if factored != expr and isinstance(factored, sp.Mul):
        lines.append(f"  Step 2 — Factor")
        lines.append(f"    {_fmt(expr)} = {_fmt(factored)}")
        roots_f = sp.solve(expr, V)
        lines.append(f"    Set each factor = 0:")
        for r in roots_f:
            lines.append(f"      {var} = {r}")
        lines.append("")
        lines.append(f"  Solution:  {var} = {',  '.join(str(r) for r in roots_f)}")
        return "\n".join(lines)

    # Step 2 — discriminant
    disc = b**2 - 4*a*c
    lines.append(f"  Step 2 — Discriminant")
    lines.append(f"    Δ = b² − 4ac")
    lines.append(f"    Δ = ({b})² − 4·({a})·({c})")
    lines.append(f"    Δ = {b**2} − {4*a*c}")
    lines.append(f"    Δ = {disc}")
    lines.append("")

    if disc < 0:
        lines.append(f"  Δ < 0  →  no real solutions (two complex roots)")
        disc_sym = sp.sqrt(-disc)
        lines.append(f"    {var} = ({-b} ± i√{-disc}) / {2*a}")
        lines.append(f"    {var} = {sp.nsimplify((-b + sp.I*sp.sqrt(-disc))/(2*a))}  "
                     f"or  {sp.nsimplify((-b - sp.I*sp.sqrt(-disc))/(2*a))}")
        return "\n".join(lines)

    # Step 3 — quadratic formula
    lines.append(f"  Step 3 — Quadratic formula")
    lines.append(f"    {var} = (−b ± √Δ) / 2a")
    lines.append(f"    {var} = (−({b}) ± √{disc}) / (2·{a})")
    lines.append(f"    {var} = ({-b} ± √{disc}) / {2*a}")
    lines.append("")

    disc_val = sp.sqrt(disc)
    r1 = sp.Rational(-b + disc_val, 2*a) if disc_val == int(disc_val) else sp.nsimplify((-b + disc_val)/(2*a))
    r2 = sp.Rational(-b - disc_val, 2*a) if disc_val == int(disc_val) else sp.nsimplify((-b - disc_val)/(2*a))

    roots = sp.solve(expr, V)

    if disc == 0:
        lines.append(f"  Δ = 0  →  one repeated root")
        lines.append(f"    {var} = {-b}/{2*a} = {roots[0]}")
    else:
        lines.append(f"    {var}₁ = ({-b} + {disc_val}) / {2*a} = {roots[0]}")
        lines.append(f"    {var}₂ = ({-b} − {disc_val}) / {2*a} = {roots[1]}")
        lines.append("")
        lines.append(f"  Solution:  {var} = {roots[0]}  or  {var} = {roots[1]}")

    return "\n".join(lines)


# ── Linear equation ───────────────────────────────────────────────────────────

def _solve_linear_steps(lhs_s: str, rhs_s: str, var: str = "x") -> str:
    V = sp.Symbol(var)
    lhs = _parse_expr(lhs_s)
    rhs = _parse_expr(rhs_s)
    if lhs is None or rhs is None:
        return None

    lines = []
    lines.append(f"Solve:  {lhs_s} = {rhs_s}")
    lines.append("")

    eq = lhs - rhs
    collected = sp.collect(sp.expand(eq), V)

    # Expand both sides
    lhs_exp = sp.expand(lhs)
    rhs_exp = sp.expand(rhs)
    if lhs_exp != lhs or rhs_exp != rhs:
        lines.append(f"  Step 1 — Expand")
        lines.append(f"    {_fmt(lhs_exp)} = {_fmt(rhs_exp)}")
        lines.append("")

    # Rearrange
    coeff = eq.coeff(V)
    const = eq.subs(V, 0)
    lines.append(f"  Step 2 — Rearrange: move {var} terms left, constants right")
    if const != 0:
        lines.append(f"    {_fmt(coeff)}·{var} = {_fmt(-const)}")
    lines.append("")

    if coeff == 0:
        if const == 0:
            lines.append(f"  All values of {var} satisfy the equation (identity).")
        else:
            lines.append(f"  No solution (contradiction: 0 = {-const}).")
        return "\n".join(lines)

    lines.append(f"  Step 3 — Divide both sides by {_fmt(coeff)}")
    sol = sp.solve(eq, V)
    lines.append(f"    {var} = {_fmt(-const)} / {_fmt(coeff)}")
    lines.append(f"    {var} = {sol[0]}")
    lines.append("")
    lines.append(f"  Solution:  {var} = {sol[0]}")
    return "\n".join(lines)


# ── Differentiation steps ─────────────────────────────────────────────────────

_DIFF_RULES = [
    (r"(\w+)\s*\*\s*(\w+)",      "product"),
    (r"(\w+)\s*/\s*(\w+)",       "quotient"),
    (r"\w+\s*\(\s*\w+\^",        "chain"),
    (r"sin|cos|tan|exp|log|ln",  "chain"),
]

def _diff_steps(expr_s: str, var_s: str = "x") -> str:
    V = sp.Symbol(var_s)
    expr = _parse_expr(expr_s)
    if expr is None:
        return None

    lines = []
    lines.append(f"Differentiate:  d/d{var_s} [{_fmt(expr)}]")
    lines.append("")

    result = sp.diff(expr, V)

    # Identify applicable rules
    if isinstance(expr, sp.Add):
        lines.append(f"  Rule: Sum rule — differentiate each term separately")
        lines.append("")
        terms = expr.as_ordered_terms()
        for term in terms:
            d = sp.diff(term, V)
            if d != 0:
                lines.append(f"    d/d{var_s}[{_fmt(term)}]  =  {_fmt(d)}")
        lines.append("")

    elif isinstance(expr, sp.Mul):
        factors = expr.as_ordered_factors()
        has_var = [f for f in factors if V in f.free_symbols]
        const_f = [f for f in factors if V not in f.free_symbols]
        if len(has_var) >= 2:
            lines.append(f"  Rule: Product rule — d/d{var_s}[u·v] = u'v + uv'")
            u, v = has_var[0], sp.Mul(*has_var[1:]) * (sp.Mul(*const_f) if const_f else 1)
            du = sp.diff(u, V)
            dv = sp.diff(v, V)
            lines.append(f"    u = {_fmt(u)},   u' = {_fmt(du)}")
            lines.append(f"    v = {_fmt(v)},   v' = {_fmt(dv)}")
            lines.append(f"    u'v + uv' = ({_fmt(du)})·({_fmt(v)}) + ({_fmt(u)})·({_fmt(dv)})")
        elif const_f:
            k = sp.Mul(*const_f)
            inner = sp.Mul(*has_var)
            d_inner = sp.diff(inner, V)
            lines.append(f"  Constant multiple rule: d/d{var_s}[{_fmt(k)}·f] = {_fmt(k)}·f'")
            lines.append(f"    d/d{var_s}[{_fmt(inner)}] = {_fmt(d_inner)}")
            lines.append(f"    → {_fmt(k)} · {_fmt(d_inner)}")

    elif isinstance(expr, sp.Pow):
        base, exp_ = expr.as_base_exp()
        if V not in base.free_symbols and V in exp_.free_symbols:
            lines.append(f"  Rule: Exponential — d/d{var_s}[a^u] = a^u · ln(a) · u'")
        elif V in base.free_symbols and V not in exp_.free_symbols:
            lines.append(f"  Rule: Power rule — d/d{var_s}[u^n] = n·u^(n-1)·u'")
            lines.append(f"    n = {exp_},  u = {_fmt(base)}")
            u_prime = sp.diff(base, V)
            lines.append(f"    u' = {_fmt(u_prime)}")
            if u_prime != 1:
                lines.append(f"    Chain rule: multiply by u' = {_fmt(u_prime)}")
        else:
            lines.append(f"  Rule: General power rule")

    elif isinstance(expr, sp.sin):
        arg = expr.args[0]
        lines.append(f"  Rule: d/d{var_s}[sin(u)] = cos(u)·u'")
        lines.append(f"    u = {_fmt(arg)},  u' = {_fmt(sp.diff(arg, V))}")
    elif isinstance(expr, sp.cos):
        arg = expr.args[0]
        lines.append(f"  Rule: d/d{var_s}[cos(u)] = −sin(u)·u'")
        lines.append(f"    u = {_fmt(arg)},  u' = {_fmt(sp.diff(arg, V))}")
    elif isinstance(expr, sp.exp):
        arg = expr.args[0]
        lines.append(f"  Rule: d/d{var_s}[e^u] = e^u·u'")
        lines.append(f"    u = {_fmt(arg)},  u' = {_fmt(sp.diff(arg, V))}")
    elif isinstance(expr, sp.log):
        arg = expr.args[0]
        lines.append(f"  Rule: d/d{var_s}[ln(u)] = u'/u")
        lines.append(f"    u = {_fmt(arg)},  u' = {_fmt(sp.diff(arg, V))}")

    lines.append("")
    lines.append(f"  Result:  d/d{var_s}[{_fmt(expr)}]  =  {_fmt(sp.simplify(result))}")
    return "\n".join(lines)


# ── Integration steps ─────────────────────────────────────────────────────────

def _integral_steps(expr_s: str, var_s: str = "x") -> str:
    V = sp.Symbol(var_s)
    expr = _parse_expr(expr_s)
    if expr is None:
        return None

    lines = []
    lines.append(f"Integrate:  ∫ {_fmt(expr)} d{var_s}")
    lines.append("")

    result = sp.integrate(expr, V)

    # Identify pattern
    if isinstance(expr, sp.Add):
        lines.append(f"  Rule: Sum rule — integrate each term")
        lines.append("")
        for term in expr.as_ordered_terms():
            ig = sp.integrate(term, V)
            lines.append(f"    ∫ {_fmt(term)} d{var_s}  =  {_fmt(ig)}")

    elif isinstance(expr, sp.Pow) and V in expr.free_symbols:
        base, exp_ = expr.as_base_exp()
        if base == V and V not in exp_.free_symbols:
            if exp_ == -1:
                lines.append(f"  Rule: ∫ 1/{var_s} d{var_s} = ln|{var_s}| + C")
            else:
                lines.append(f"  Rule: Power rule — ∫ {var_s}^n d{var_s} = {var_s}^(n+1)/(n+1) + C")
                lines.append(f"    n = {exp_}")
                lines.append(f"    ∫ {var_s}^{exp_} d{var_s} = {var_s}^{exp_+1} / ({exp_+1}) + C")

    elif isinstance(expr, sp.sin):
        arg = expr.args[0]
        if arg == V:
            lines.append(f"  Rule: ∫ sin({var_s}) d{var_s} = −cos({var_s}) + C")
        else:
            lines.append(f"  Rule: ∫ sin(u) du = −cos(u) + C   [u = {_fmt(arg)}]")
            du = sp.diff(arg, V)
            lines.append(f"    u = {_fmt(arg)},  du/d{var_s} = {_fmt(du)}")
            lines.append(f"    ∫ sin({_fmt(arg)}) d{var_s} = (1/{_fmt(du)}) · (−cos({_fmt(arg)})) + C")

    elif isinstance(expr, sp.cos):
        arg = expr.args[0]
        if arg == V:
            lines.append(f"  Rule: ∫ cos({var_s}) d{var_s} = sin({var_s}) + C")
        else:
            lines.append(f"  Rule: ∫ cos(u) du = sin(u) + C   [u-substitution]")
            du = sp.diff(arg, V)
            lines.append(f"    u = {_fmt(arg)},  du/d{var_s} = {_fmt(du)}")

    elif isinstance(expr, sp.exp):
        arg = expr.args[0]
        if arg == V:
            lines.append(f"  Rule: ∫ e^{var_s} d{var_s} = e^{var_s} + C")
        else:
            du = sp.diff(arg, V)
            lines.append(f"  Rule: ∫ e^u du = e^u + C   [u-substitution]")
            lines.append(f"    u = {_fmt(arg)},  du/d{var_s} = {_fmt(du)}")
            if du != 1:
                lines.append(f"    ∫ e^({_fmt(arg)}) d{var_s} = (1/{_fmt(du)}) · e^({_fmt(arg)}) + C")

    elif isinstance(expr, sp.log):
        lines.append(f"  Rule: ∫ ln({var_s}) d{var_s} = {var_s}·ln({var_s}) − {var_s} + C  (by parts)")
        lines.append(f"    u = ln({var_s}),  dv = d{var_s}")
        lines.append(f"    du = 1/{var_s} d{var_s},  v = {var_s}")
        lines.append(f"    ∫ u dv = uv − ∫ v du = {var_s}·ln({var_s}) − ∫ {var_s}·(1/{var_s}) d{var_s}")
        lines.append(f"           = {var_s}·ln({var_s}) − {var_s} + C")

    elif isinstance(expr, sp.Mul):
        factors = expr.as_ordered_factors()
        has_var = [f for f in factors if V in f.free_symbols]
        const_f = [f for f in factors if V not in f.free_symbols]
        if const_f:
            k = sp.Mul(*const_f)
            inner = sp.Mul(*has_var) if has_var else sp.Integer(1)
            lines.append(f"  Rule: Constant multiple — ∫ k·f d{var_s} = k · ∫ f d{var_s}")
            lines.append(f"    k = {_fmt(k)}")
            lines.append(f"    ∫ {_fmt(inner)} d{var_s} = {_fmt(sp.integrate(inner, V))}")

    lines.append("")
    simplified = sp.simplify(result)
    lines.append(f"  Result:  ∫ {_fmt(expr)} d{var_s}  =  {_fmt(simplified)} + C")
    return "\n".join(lines)


# ── System of equations ───────────────────────────────────────────────────────

def _solve_system_steps(eqs_str: list) -> str:
    """Solve a 2×2 system with elimination steps."""
    if len(eqs_str) != 2:
        return None

    lines = []
    lines.append("Solve the system:")
    syms_found = set()
    parsed = []
    for es in eqs_str:
        lhs_s, rhs_s = (es.split("=") + ["0"])[:2]
        lhs = _parse_expr(lhs_s)
        rhs = _parse_expr(rhs_s)
        if lhs is None:
            return None
        parsed.append((lhs, rhs))
        syms_found |= lhs.free_symbols | rhs.free_symbols

    vs = sorted(syms_found, key=str)
    if len(vs) != 2:
        return None
    v1, v2 = vs

    lines.append(f"  ({1})  {_fmt(parsed[0][0])} = {_fmt(parsed[0][1])}")
    lines.append(f"  ({2})  {_fmt(parsed[1][0])} = {_fmt(parsed[1][1])}")
    lines.append("")

    # Solve
    eqs = [lhs - rhs for lhs, rhs in parsed]
    sol = sp.solve(eqs, vs)

    if not sol:
        lines.append("  No solution.")
        return "\n".join(lines)

    if isinstance(sol, dict):
        sol_v1 = sol.get(v1)
        sol_v2 = sol.get(v2)
    else:
        sol_v1, sol_v2 = sol[0] if sol else (None, None)

    # Elimination step
    c1 = eqs[0].coeff(v1)
    c2 = eqs[1].coeff(v1)
    if c1 != 0 and c2 != 0:
        lines.append(f"  Step 1 — Eliminate {v1}")
        lines.append(f"    Multiply eq(1) by {c2}, eq(2) by {c1}:")
        eq1s = sp.expand(eqs[0] * c2)
        eq2s = sp.expand(eqs[1] * c1)
        lines.append(f"      {_fmt(eq1s)} = 0")
        lines.append(f"      {_fmt(eq2s)} = 0")
        sub = sp.expand(eq1s - eq2s)
        lines.append(f"    Subtract:  {_fmt(sub)} = 0")
        lines.append("")

    lines.append(f"  Step 2 — Solve for {v2}")
    lines.append(f"    {v2} = {sol_v2}")
    lines.append("")
    lines.append(f"  Step 3 — Substitute {v2} = {sol_v2} back into eq(1)")
    lines.append(f"    {v1} = {sol_v1}")
    lines.append("")
    lines.append(f"  Solution:  {v1} = {sol_v1},  {v2} = {sol_v2}")

    return "\n".join(lines)


# ── Main dispatcher ───────────────────────────────────────────────────────────

_STEP_TRIGGERS = [
    r"show\s+steps?\s+for\s+",
    r"solve\s+step\s+by\s+step",
    r"work\s+out\s+",
    r"derive\s+step\s+by\s+step",
    r"integrate\s+step\s+by\s+step",
    r"differentiate\s+step\s+by\s+step",
    r"steps?\s+to\s+solve",
    r"how\s+to\s+solve",
    r"how\s+do\s+(?:i|you|we)\s+solve",
    r"walk\s+(?:me\s+)?through",
]


def solve_steps(text: str) -> Optional[str]:
    """
    Entry point. Returns step-by-step solution or None if not applicable.
    """
    t = text.strip()
    tl = t.lower()

    # Check trigger phrases
    triggered = any(re.search(p, tl) for p in _STEP_TRIGGERS)
    if not triggered:
        return None

    # Strip trigger phrase to get the math part
    core = t
    for pat in _STEP_TRIGGERS:
        core = re.sub(pat, "", core, flags=re.IGNORECASE).strip()

    # Detect type
    # System of equations: contains "and" or newline between two equations
    if " and " in core.lower() and core.lower().count("=") >= 2:
        parts = re.split(r"\s+and\s+", core, flags=re.IGNORECASE)
        r = _solve_system_steps(parts)
        if r: return r

    # Differentiation
    if re.search(r"d(?:ifferentiat)?(?:e|ing)\s+step", tl) or \
       re.search(r"(?:derivative|differentiate)\s+of\s+", tl) or \
       (triggered and re.search(r"d(?:iff(?:erentiate)?)?/d[a-z]", tl)):
        m = re.search(r"(?:of|for|:)\s*(.+?)(?:\s+with\s+respect\s+to\s+(\w))?$", core, re.IGNORECASE)
        expr_s = m.group(1).strip() if m else core
        var_s  = m.group(2) if m and m.group(2) else "x"
        r = _diff_steps(expr_s, var_s)
        if r: return r

    # Integration
    if re.search(r"integrat(?:e|ing)\s+step", tl) or \
       re.search(r"(?:integral|integrate)\s+of\s+", tl):
        m = re.search(r"(?:of|for|:)\s*(.+?)(?:\s+d([a-z]))?(?:\s+with\s+respect\s+to\s+(\w))?$",
                      core, re.IGNORECASE)
        expr_s = m.group(1).strip() if m else core
        var_s  = m.group(2) or m.group(3) if m else "x"
        r = _integral_steps(expr_s, var_s or "x")
        if r: return r

    # Equation (contains =)
    if "=" in core:
        parts = core.split("=", 1)
        lhs_s, rhs_s = parts[0].strip(), parts[1].strip()
        expr = _parse_expr(lhs_s + " - (" + rhs_s + ")")
        if expr is not None:
            V = None
            for sym_name in ["x","y","z","t","n"]:
                s = sp.Symbol(sym_name)
                if s in expr.free_symbols:
                    V = s; break
            if V is not None:
                # Detect degree
                poly = sp.Poly(expr, V) if expr.is_polynomial(V) else None
                if poly and poly.degree() == 2:
                    coeffs = poly.all_coeffs()
                    a = int(coeffs[0]) if coeffs[0].is_integer else float(coeffs[0])
                    b = int(coeffs[1]) if coeffs[1].is_integer else float(coeffs[1])
                    c = int(coeffs[2]) if coeffs[2].is_integer else float(coeffs[2])
                    return _solve_quadratic_steps(a, b, c, str(V))
                elif poly and poly.degree() == 1:
                    return _solve_linear_steps(lhs_s, rhs_s, str(V))

    # Expression (no =) — assume differentiation
    if core and "=" not in core:
        m = re.search(r"(?:of\s+|:\s*)(.+)", core)
        expr_s = m.group(1).strip() if m else core
        # Try diff
        if re.search(r"sin|cos|tan|exp|log|ln|\^|x", expr_s):
            r = _diff_steps(expr_s)
            if r: return r

    return None
