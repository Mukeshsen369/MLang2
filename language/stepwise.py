"""
MLang Step-by-Step Algebra Solver
Shows full working for linear, quadratic, calculus, systems.
Triggers: "step by step ...", "show steps for ...", "show work for ..."
"""

import re
from typing import Optional

try:
    import sympy as sp
    _SYMPY = True
except ImportError:
    _SYMPY = False

_STEP_TRIGGERS = [
    r"step\s*by\s*step", r"show\s+(?:your\s+)?steps?", r"show\s+work",
    r"work\s+(?:it\s+)?out", r"how\s+(?:do\s+(?:i|you)\s+)?solve",
    r"walk\s+(?:me\s+)?through",
]

def is_stepwise_request(text):
    tl = text.lower()
    return any(re.search(p, tl) for p in _STEP_TRIGGERS)

def _strip(text):
    t = text.strip()
    for p in [
        r"^step\s*by\s*step\s*:?\s*", r"^show\s+(?:your\s+)?steps?\s+for\s+",
        r"^show\s+steps?\s*:?\s*", r"^show\s+work\s+for\s+",
        r"^how\s+(?:do\s+(?:i|you)\s+)?solve\s+",
        r"^walk\s+(?:me\s+)?through\s+(?:solving\s+)?",
        r"\s*step\s*by\s*step\s*$", r"\s*show\s+(?:your\s+)?steps?\s*$",
    ]:
        t = re.sub(p, "", t, flags=re.IGNORECASE).strip()
    return t

def _parse(s):
    s = str(s).strip().replace("^", "**")
    out = []
    for i, ch in enumerate(s):
        out.append(ch)
        if i + 1 < len(s):
            nxt = s[i+1]
            if ch.isdigit() and (nxt.isalpha() or nxt == "("):
                out.append("*")
            elif ch == ")" and (nxt.isdigit() or nxt.isalpha() or nxt == "("):
                out.append("*")
    return sp.sympify("".join(out),
        locals={v: sp.Symbol(v) for v in "xyztnm"})

def _hdr(t): return f"\n{'─'*56}\n  {t}\n{'─'*56}"
def _step(n, d, e=""): return f"\n  Step {n}:  {d}" + (f"\n           {e}" if e else "")
def _ans(l, v): return f"\n  ➜  {l}:  {v}"

def _diff_rule(term, x):
    if not term.has(x):         return "constant rule"
    if term == x:               return "power rule (n=1)"
    if term.is_Pow:             return "power rule: nxⁿ⁻¹"
    s = str(term)
    if "sin" in s:              return "d/dx sin = cos"
    if "cos" in s:              return "d/dx cos = -sin"
    if "exp" in s or "E**" in s: return "d/dx eˣ = eˣ"
    if "log" in s:              return "d/dx ln = 1/x"
    return "product/chain rule"

def _linear(lhs_s, rhs_s, var="x"):
    if not _SYMPY: return None
    try:
        x = sp.Symbol(var)
        lhs, rhs = _parse(lhs_s), _parse(rhs_s)
        p = sp.Poly(lhs, x)
        if p.degree() != 1: return None
        a, c = p.nth(1), p.nth(0)
        lines = [_hdr(f"Solving:  {lhs_s.strip()} = {rhs_s.strip()}")]
        n = 1
        lines.append(_step(n, "Write the equation", f"{lhs} = {rhs}")); n+=1
        rhs_w = rhs
        if c != 0:
            op = "Subtract" if c > 0 else "Add"
            rhs_w = sp.expand(rhs - c)
            lines.append(_step(n, f"{op} {abs(c)} from both sides",
                               f"{sp.expand(lhs-c)} = {rhs_w}")); n+=1
        if a != 1:
            lines.append(_step(n, f"Divide both sides by {a}",
                               f"{var} = {rhs_w}/{a} = {sp.simplify(rhs_w/a)}")); n+=1
        sol = sp.solve(sp.Eq(lhs, rhs), x)
        ans = sol[0] if sol else sp.simplify(rhs_w/a)
        lines.append(_ans("Solution", f"{var} = {ans}"))
        chk = lhs.subs(x, ans) - rhs.subs(x, ans)
        if sp.simplify(chk) == 0:
            lines.append(f"\n  Verification:  {lhs.subs(x,ans)} = {rhs.subs(x,ans)}  ✓")
        return "\n".join(lines)
    except Exception:
        return None

def _quadratic(lhs_s, rhs_s="0", var="x"):
    if not _SYMPY: return None
    try:
        x = sp.Symbol(var)
        expr = sp.expand(_parse(lhs_s) - _parse(rhs_s))
        p = sp.Poly(expr, x)
        if p.degree() != 2: return None
        a, b, c = p.nth(2), p.nth(1), p.nth(0)
        disc = b**2 - 4*a*c
        lines = [_hdr(f"Solving quadratic:  {sp.expand(expr)} = 0")]
        lines.append(f"\n  Quadratic Formula:  x = (−b ± √(b²−4ac)) / 2a")
        lines.append(_step(1, "Identify coefficients",
                           f"a = {a},  b = {b},  c = {c}"))
        lines.append(_step(2, "Discriminant  Δ = b² − 4ac",
                           f"Δ = ({b})² − 4({a})({c}) = {b**2} − {4*a*c} = {disc}"))
        if disc > 0:
            sq = sp.sqrt(disc)
            x1, x2 = sp.simplify((-b+sq)/(2*a)), sp.simplify((-b-sq)/(2*a))
            lines.append(_step(3, "Two real roots  (Δ > 0)",
                               f"x = ({-b} ± {sq}) / {2*a}"))
            lines.append(_step(4, "Roots",
                               f"x₁ = {x1},   x₂ = {x2}"))
            lines.append(_ans("Solutions", f"x = {x1}  or  x = {x2}"))
            fac = sp.factor(expr)
            if fac != expr:
                lines.append(f"\n  Factored form:  {fac} = 0")
        elif disc == 0:
            x1 = sp.Rational(-b, 2*a)
            lines.append(_step(3, "One repeated root  (Δ = 0)"))
            lines.append(_ans("Solution", f"x = {x1}  (double root)"))
        else:
            re_p = sp.Rational(-b, 2*a)
            im_p = sp.simplify(sp.sqrt(-disc) / (2*a))
            lines.append(_step(3, "Two complex roots  (Δ < 0)"))
            lines.append(_ans("Solutions", f"x = {re_p} ± {im_p}·i"))
        return "\n".join(lines)
    except Exception:
        return None

def _derivative(expr_s):
    if not _SYMPY: return None
    try:
        x = sp.Symbol("x")
        expr = _parse(expr_s)
        res = sp.diff(expr, x)
        expanded = sp.expand(expr)
        terms = sp.Add.make_args(expanded)
        lines = [_hdr(f"Differentiating:  d/dx( {expr_s.strip()} )")]
        lines.append(_step(1, "Expand terms", str(expanded)))
        lines.append(_step(2, "Differentiate each term"))
        for t in terms:
            lines.append(f"           d/dx({t}) = {sp.diff(t,x)}   [{_diff_rule(t,x)}]")
        lines.append(_step(3, "Collect", f"= {res}"))
        simp = sp.simplify(res)
        lines.append(_ans("Answer", str(simp if simp != res else res)))
        return "\n".join(lines)
    except Exception:
        return None

def _integral(expr_s, var, lo_s, hi_s):
    if not _SYMPY: return None
    try:
        v = sp.Symbol(var)
        expr = _parse(expr_s)
        lo, hi = _parse(lo_s), _parse(hi_s)
        F = sp.integrate(expr, v)
        result = sp.integrate(expr, (v, lo, hi))
        lines = [_hdr(f"∫ {expr_s} d{var}  from {lo_s} to {hi_s}")]
        lines.append(_step(1, "Antiderivative  F(x)", f"∫ {expr} d{var} = {F} + C"))
        lines.append(_step(2, "Fundamental Theorem: F(b) − F(a)"))
        at_hi = sp.simplify(F.subs(v, hi))
        at_lo = sp.simplify(F.subs(v, lo))
        lines.append(_step(3, "Evaluate bounds",
                           f"F({hi_s}) = {at_hi}"))
        lines.append(f"           F({lo_s}) = {at_lo}")
        lines.append(_step(4, "Subtract", f"{at_hi} − ({at_lo}) = {sp.simplify(at_hi-at_lo)}"))
        lines.append(_ans("Answer", str(sp.simplify(result))))
        return "\n".join(lines)
    except Exception:
        return None

def _system(eq1_s, eq2_s):
    if not _SYMPY: return None
    try:
        x, y = sp.symbols("x y")
        def peq(s):
            s = s.strip()
            if "=" in s:
                l, r = s.split("=", 1)
                return sp.Eq(_parse(l), _parse(r))
            return sp.Eq(_parse(s), 0)
        eq1, eq2 = peq(eq1_s), peq(eq2_s)
        x_sol = sp.solve(eq1, x)
        if not x_sol: return None
        x_expr = x_sol[0]
        eq2s = eq2.subs(x, x_expr)
        y_sol = sp.solve(eq2s, y)
        if not y_sol: return None
        y_val = y_sol[0]
        x_val = sp.simplify(x_expr.subs(y, y_val))
        lines = [_hdr("System of Equations — Substitution")]
        lines.append(f"\n  Eq 1:  {eq1}\n  Eq 2:  {eq2}")
        lines.append(_step(1, "Solve Eq 1 for x", f"x = {x_expr}"))
        lines.append(_step(2, "Substitute into Eq 2", str(eq2s)))
        lines.append(_step(3, "Solve for y", f"y = {y_val}"))
        lines.append(_step(4, "Back-substitute for x", f"x = {x_val}"))
        lines.append(_ans("Solution", f"x = {x_val},  y = {y_val}"))
        chk1 = eq1.subs([(x,x_val),(y,y_val)])
        chk2 = eq2.subs([(x,x_val),(y,y_val)])
        if chk1 and chk2:
            lines.append(f"\n  Verification:  Both equations satisfied ✓")
        return "\n".join(lines)
    except Exception:
        return None

_INT_P  = re.compile(r"integrat\w*\s+(.+?)\s+(?:d[a-z]\s+)?from\s+([\d\w.\-]+)\s+to\s+([\d\w.\-]+)", re.I)
_DRV_P  = re.compile(r"(?:d/d[a-z]\s*\((.+)\)|differentiat\w+\s+(.+))", re.I)
_SYS_P  = re.compile(r"(.+?=[^=].+?)\s+and\s+(.+?=[^=].+)", re.I)
_QD_P   = re.compile(r"[a-zA-Z](?:\^|\*\*)\s*2|[a-zA-Z]\s*\^2", re.I)

def solve_stepwise(text):
    if not _SYMPY:
        return "Step-by-step requires sympy (pip install sympy)"
    core = _strip(text).strip()

    # Integral
    m = _INT_P.search(core)
    if m:
        expr_s = re.sub(r"\s*d[a-z]\s*$", "", m.group(1)).strip()
        var_m = re.search(r"d([a-z])", core)
        var = var_m.group(1) if var_m else "x"
        r = _integral(expr_s, var, m.group(2), m.group(3))
        if r: return r

    # Derivative
    m = _DRV_P.search(core)
    if m:
        expr_s = (m.group(1) or m.group(2) or "").strip()
        if expr_s:
            r = _derivative(expr_s)
            if r: return r
    if re.search(r"\bd/dx\b", core, re.I):
        expr_s = re.sub(r"d/dx\s*", "", core, flags=re.I).strip("() ")
        r = _derivative(expr_s)
        if r: return r

    # System
    m = _SYS_P.search(core)
    if m:
        eq1_s = re.sub(r"^solve\s+", "", m.group(1).strip(), flags=re.I)
        r = _system(eq1_s, m.group(2).strip())
        if r: return r

    # Single equation
    if "=" in core:
        eq = re.sub(r"^solve\s+", "", core, flags=re.I).strip()
        parts = eq.split("=", 1)
        if len(parts) == 2:
            lhs_s, rhs_s = parts
            var_m = re.findall(r"\b([a-df-wyzA-Z])\b", eq)
            var = var_m[0] if var_m else "x"
            if _QD_P.search(eq):
                r = _quadratic(lhs_s, rhs_s, var)
                if r: return r
            r = _linear(lhs_s, rhs_s, var)
            if r: return r

    # Bare expression -> differentiate
    if re.search(r"[a-zA-Z]\^?\d|\b(?:sin|cos|exp|log)\b", core):
        r = _derivative(core)
        if r: return r

    return None

# ─────────────────────────────────────────────────────────────────────────────
# PATCH: integrate math_engine/steps.py as enhanced backend
# ─────────────────────────────────────────────────────────────────────────────
_orig_solve_stepwise = solve_stepwise

def solve_stepwise(text: str) -> Optional[str]:
    """Try enhanced steps solver first, fall back to original."""
    try:
        from math_engine.steps import solve_steps
        r = solve_steps(text)
        if r:
            return r
    except Exception:
        pass
    return _orig_solve_stepwise(text)

