"""
MLang Math Parser
=================
Recognizes math questions in:
  - Natural language:  "differentiate x squared with respect to x"
  - Standard notation: "d/dx(x^2)"
  - Unicode symbols:   "∫₀^π sin(x) dx"
  - Mixed:             "integrate sin(x) from 0 to π"

Returns (operation, args) → passed to MathExecutor → exact answer.
"""

import re
from .engine import (
    compute, alg_expand, alg_factor, alg_simplify, alg_cancel,
    alg_partial_fractions, alg_collect,
    solve_eq, solve_ineq, solve_system, poly_division,
    differentiate, partial_diff, gradient,
    integrate_indef, integrate_def, double_integral,
    compute_limit, taylor, solve_ode, laplace, inv_laplace,
    mat_op, mat_multiply, solve_linear, dot_product, cross_product,
    describe, stat_single, percentile, correlation, linear_regression,
    normal_prob, binomial_prob, poisson_prob, z_score,
    t_test, chi_square, conf_interval, bayes,
    trig_eval, verify_identity, solve_triangle,
    complex_eval, complex_mod, complex_arg, complex_conj,
    complex_polar, euler,
    prime_factorization, gcd_lcm, is_prime, nth_prime,
    primes_range, euler_totient, digits_of_constant,
    base_convert, modular,
    compute_factorial, comb, perm, catalan, derangement,
    sum_series, arith_series, geo_series, series_convergence,
    convert_units,
    compound_interest, continuous_compound, present_value,
    loan_payment, npv, irr, bond_price, rule_of_72,
)

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _c(s): return s.strip().strip('"').strip("'").strip()


def _nums(s):
    """Extract all numbers from a string."""
    return re.findall(r'-?[\d]+\.?[\d]*(?:e[+-]?\d+)?', s)


def _data(s):
    """Extract a list of floats from a string."""
    return [float(x) for x in _nums(s)]


def _var(s):
    """Extract variable name: 'with respect to x' → 'x'."""
    m = re.search(r'(?:with respect to|w\.r\.t\.?|wrt|d(?=\s*[a-zA-Z]))\s*([a-zA-Z])\b', s)
    if m: return m.group(1)
    m = re.search(r'\bd([a-zA-Z])\b', s)
    if m: return m.group(1)
    m = re.search(r'\bby\s+([a-zA-Z])\b', s)
    if m: return m.group(1)
    return 'x'


def _bounds(s):
    """Extract integration/sum bounds from 'from A to B' or subscript notation."""
    m = re.search(r'from\s+(.+?)\s+to\s+(.+?)(?:\s+d[a-z]|\s*$)', s, re.I)
    if m: return _c(m.group(1)), _c(m.group(2))
    m = re.search(r'\[(.+?),\s*(.+?)\]', s)
    if m: return _c(m.group(1)), _c(m.group(2))
    # ∫₀^π style
    m = re.search(r'[∫_]([₀₁₂₃₄₅₆₇₈₉0-9\-.]+)\^([⁰¹²³⁴⁵⁶⁷⁸⁹0-9\-.πpie]+)', s)
    if m:
        lo = m.group(1).translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789'))
        hi = m.group(2).translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹','0123456789'))
        return lo, hi
    return None, None


def _matrix(s):
    """Parse [[1,2],[3,4]] or '1 2 ; 3 4'."""
    # Find the full [[...]] pattern in the string
    m = re.search(r'(\[\[.+?\]\])', s)
    if m:
        try:
            import ast
            return ast.literal_eval(m.group(1))
        except Exception:
            pass
    # [1,2],[3,4] format (missing outer brackets)
    m = re.search(r'(\[.+?\](?:\s*,\s*\[.+?\])+)', s)
    if m:
        try:
            import ast
            return ast.literal_eval('[' + m.group(1) + ']')
        except Exception:
            pass
    # '1 2 ; 3 4' format
    if ';' in s:
        rows = s.split(';')
        try:
            return [[float(x) for x in row.split(',')] for row in rows]
        except Exception:
            try:
                return [[float(x) for x in row.split()] for row in rows]
            except Exception:
                pass
    return None


def _split_eqs(s):
    """Split 'eq1 and eq2' or 'eq1, eq2' into list."""
    parts = re.split(r'\s+and\s+|;\s*', s)
    return [p.strip() for p in parts if p.strip()]


def _solve_vars(s):
    """Identify variables in a system: non-e, non-i single letters."""
    found = re.findall(r'\b([a-zA-Z])\b', s)
    return list(dict.fromkeys(v for v in found if v not in ('e','i','I','E')))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PARSER
# ─────────────────────────────────────────────────────────────────────────────

def solve_math(text):
    """
    Parse text as a math problem.
    Returns result string, or None if not recognized.
    """
    t = text.strip()
    tl = t.lower()

    # ── STEP INDICATOR (explain / show steps) ─────────────────────────────
    show_steps = any(w in tl for w in
                     ['explain','show steps','how did','why is','step by step',
                      'derive','proof','prove','show me how'])

    # Strip step request for parsing
    clean = re.sub(
        r'\b(explain|show (?:me )?(?:the )?steps?|step by step|how did you get(?: that)?)\b',
        '', tl, flags=re.I).strip()
    tc = clean or tl

    # ══ CALCULUS ══════════════════════════════════════════════════════════

    # d/dx(expr) or d²/dx² style
    m = re.match(r'd(?:\^(\d+))?/d([a-zA-Z])(?:\^(\d+))?\s*\(?(.+?)\)?\s*$', t)
    if m:
        order = int(m.group(1) or m.group(3) or 1)
        var = m.group(2)
        expr = _c(m.group(4))
        result = differentiate(expr, var, order)
        label = f"d/d{var}" if order==1 else f"d^{order}/d{var}^{order}"
        return f"{label}({expr}) = {result}"

    # ∂/∂x
    m = re.match(r'∂/∂([a-zA-Z])\s*\(?(.+?)\)?\s*$', t)
    if m:
        result = partial_diff(_c(m.group(2)), m.group(1))
        return f"∂/∂{m.group(1)}({_c(m.group(2))}) = {result}"

    # differentiate / derivative
    for pat in [
        r'(?:differentiate|derive)\s+(.+?)\s+(?:with respect to|w\.r\.t\.?|wrt|by)\s+([a-zA-Z])',
        r'(\d+)(?:st|nd|rd|th) derivative of (.+?) (?:with respect to|by|wrt)\s+([a-zA-Z])',
        r'derivative of (.+?) (?:with respect to|by|wrt)\s+([a-zA-Z])',
        r'(?:differentiate|derivative of)\s+(.+)',
    ]:
        m = re.match(pat, tc)
        if m:
            gs = m.groups()
            if len(gs) == 3:   # nth derivative
                order, expr, var = int(gs[0]), gs[1], gs[2]
            elif len(gs) == 2:
                expr, var = gs[0], gs[1]; order = 1
            else:
                expr = gs[0]; var = 'x'; order = 1
            # Recover original case from t
            idx = t.lower().find(expr)
            expr_orig = t[idx:idx+len(expr)] if idx >= 0 else expr
            result = differentiate(_c(expr_orig), var, order)
            label = f"d/d{var}" if order==1 else f"d^{order}/d{var}^{order}"
            return f"{label}({_c(expr_orig)}) = {result}"

    # partial derivative
    m = re.search(r'partial derivative of (.+?) (?:with respect to|by|w\.r\.t\.?)\s+([a-zA-Z])', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        result = partial_diff(expr, m.group(2))
        return f"∂/∂{m.group(2)}({expr}) = {result}"

    # gradient
    m = re.search(r'gradient of (.+)', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        vs_match = re.search(r'(?:variables?|in terms? of)\s+([a-zA-Z,\s]+)', tc)
        vs = re.findall(r'[a-zA-Z]', vs_match.group(1)) if vs_match else ['x','y']
        result = gradient(expr, vs)
        return f"∇f({expr}):\n{result}"

    # integrate / ∫
    if '∫' in t or re.search(r'\b(integrate|integral|antiderivative)\b', tc):
        lo, hi = _bounds(t)
        var_m = re.search(r'd([a-zA-Z])\s*$', t.strip())
        var = var_m.group(1) if var_m else _var(t)
        # Strip integral notation to get expression
        expr_raw = t
        expr_raw = re.sub(r'∫[₀₁₂₃₄₅₆₇₈₉0-9.\-]*\^?[⁰¹²³⁴⁵⁶⁷⁸⁹0-9πpie.\-]*', '', expr_raw)
        expr_raw = re.sub(r'(?:integrate|integral of|antiderivative of)\s*', '', expr_raw, flags=re.I)
        expr_raw = re.sub(r'from\s+.+?\s+to\s+\S+', '', expr_raw, flags=re.I)
        expr_raw = re.sub(r'd[a-zA-Z]\s*$', '', expr_raw.strip())
        expr = _c(expr_raw) or 'x'
        if lo and hi:
            result = integrate_def(expr, var, lo, hi)
            return f"∫ from {lo} to {hi}  {expr} d{var} = {result}"
        result = integrate_indef(expr, var)
        return f"∫ {expr} d{var} = {result}"

    # double integral ∫∫
    m = re.search(r'(?:double integral|∫∫)\s+(.+?)\s+d([a-zA-Z])\s*d([a-zA-Z])\s+'
                  r'(?:from\s+(.+?)\s+to\s+(.+?)\s+and\s+from\s+(.+?)\s+to\s+(.+))', tc)
    if m:
        expr, v1, v2 = _c(m.group(1)), m.group(2), m.group(3)
        lo1,hi1,lo2,hi2 = m.group(4),m.group(5),m.group(6),m.group(7)
        result = double_integral(expr, v1, v2, lo1, hi1, lo2, hi2)
        return f"∫∫ {expr} d{v1}d{v2} = {result}"

    # limit
    m = re.search(
        r'limit\s+(?:of\s+)?(.+?)\s+as\s+([a-zA-Z])\s*(?:->|→|approaches?|tends? to)\s*(.+?)(?:\s+from\s+(left|right|\+|-))?$',
        tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        var, point = m.group(2), _c(m.group(3))
        direction = None
        d_str = (m.group(4) or '').lower()
        if 'right' in d_str or '+' in d_str: direction = '+'
        elif 'left' in d_str or '-' in d_str: direction = '-'
        result = compute_limit(expr, var, point, direction)
        d_label = f" from {'right' if direction=='+' else 'left'}" if direction else ''
        return f"lim[{var}→{point}{d_label}] {expr} = {result}"

    # lim_{x→0}
    m = re.match(r'lim\s*[_\{]\s*([a-zA-Z])\s*(?:->|→)\s*(.+?)[\}_]?\s+(.+)', t)
    if m:
        result = compute_limit(_c(m.group(3)), m.group(1), _c(m.group(2)))
        return f"lim[{m.group(1)}→{m.group(2)}] {_c(m.group(3))} = {result}"

    # Taylor / Maclaurin
    m = re.search(r'(?:taylor|maclaurin)\s+series\s+(?:of|for)?\s*(.+?)'
                  r'\s+(?:at|around|about)\s+(?:[a-zA-Z]=)?(.+?)'
                  r'\s+(?:to|up to|with)\s+(\d+)\s+terms?', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        point = _c(m.group(2).split('=')[-1])
        n = int(m.group(3))
        result = taylor(expr, 'x', point, n)
        return f"Taylor series of {expr} at x={point}: {result}"

    m = re.search(r'(?:taylor|maclaurin)\s+series\s+(?:of|for)?\s*(.+?)'
                  r'\s+to\s+(\d+)\s+terms?', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        n = int(m.group(2))
        result = taylor(expr, 'x', '0', n)
        return f"Taylor series of {expr} at x=0: {result}"

    m = re.search(r'(?:taylor|maclaurin)\s+series\s+(?:of|for)?\s*(.+)', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        result = taylor(expr, 'x', '0', 6)
        return f"Taylor series of {expr} at x=0: {result}"

    # ODE
    ode_keywords = ['dy/dx','df/dx','y\'','y\'\'','d2y','ode',
                    'ordinary differential','differential equation']
    if any(kw in tc for kw in ode_keywords):
        result = solve_ode(t)
        return f"ODE solution: {result}"

    # Laplace
    m = re.search(r'(?:laplace transform of|laplace of|ℒ\{)\s*(.+?)(?:\}|$)', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        result = laplace(expr)
        return f"ℒ{{{expr}}} = {result}"

    m = re.search(r'(?:inverse laplace of|ℒ⁻¹\{)\s*(.+?)(?:\}|$)', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        result = inv_laplace(expr)
        return f"ℒ⁻¹{{{expr}}} = {result}"

    # ══ ALGEBRA ═══════════════════════════════════════════════════════════

    m = re.match(r'expand\s+(.+)', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        return f"expand({expr}) = {alg_expand(expr)}"

    m = re.match(r'factor(?:ize|ise)?\s+(.+)', tc)
    if m and not re.match(r'factor(?:ize|ise)?\s+\d+$', tc):
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        return f"factor({expr}) = {alg_factor(expr)}"

    m = re.match(r'simplify\s+(.+)', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        return f"simplify({expr}) = {alg_simplify(expr)}"

    m = re.match(r'(?:partial fractions?|decompose)\s+(?:of\s+)?(.+)', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        var_m = re.search(r'\bin\s+([a-zA-Z])\b', tc)
        var = var_m.group(1) if var_m else 'x'
        return f"partial fractions({expr}) = {alg_partial_fractions(expr, var)}"

    # Polynomial division
    m = re.search(r'divide\s+(.+?)\s+by\s+(.+)', tc)
    if m and any(c.isalpha() for c in m.group(1)):
        num = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        den = _c(t[m.start(2):m.start(2)+len(m.group(2))])
        return poly_division(num, den)

    # Solve
    m = re.search(r'solve\s+(.+?)(?:\s+for\s+([a-zA-Z]))?\s*$', tc)
    if m:
        eq_str = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        var_s = m.group(2) or 'x'
        eqs = _split_eqs(eq_str)
        if len(eqs) > 1:
            vs = _solve_vars(eq_str)[:len(eqs)]
            return solve_system(eqs, vs)
        if '=' not in eq_str:
            eq_str = eq_str + ' = 0'
        return solve_eq(eq_str, var_s)

    # Inequality
    for sym_op in ['>=','<=','>','<','!=','≥','≤','≠']:
        if sym_op in t:
            m = re.search(r'(?:solve|find)?\s*(.+)', tc)
            if m and any(op in t for op in ['>=','<=','>','<']):
                return f"Solution: {solve_ineq(t)}"
            break

    # ══ LINEAR ALGEBRA ════════════════════════════════════════════════════

    matrix_ops_map = {
        'determinant':'det','det':'det',
        'inverse':'inv','invert':'inv',
        'eigenvalue':'eigenvalues','eigenvalues':'eigenvalues',
        'eigenvector':'eigenvectors','eigenvectors':'eigenvectors',
        'rank':'rank','trace':'trace','transpose':'transpose',
        'rref':'rref','row echelon':'rref',
        'null space':'null','nullspace':'null',
        'svd':'svd','singular value':'svd',
    }
    for keyword, op in matrix_ops_map.items():
        m = re.search(rf'{keyword}\s+(?:of\s+)?\[?(.+)', tc)
        if m:
            mat = _matrix(t[m.start(1):])
            if mat:
                return f"{keyword}({mat}) =\n{mat_op(mat, op)}"

    m = re.search(r'dot product\s+(?:of\s+)?\[?(.+?)\]?\s+(?:and|·|\*)\s+\[?(.+)', tc)
    if m:
        v1 = _data(m.group(1))
        v2 = _data(m.group(2))
        if v1 and v2:
            return f"dot product = {dot_product(v1, v2)}"

    m = re.search(r'cross product\s+(?:of\s+)?\[?(.+?)\]?\s+(?:and|×|\*)\s+\[?(.+)', tc)
    if m:
        v1 = _data(m.group(1))
        v2 = _data(m.group(2))
        if v1 and v2:
            return f"cross product = {cross_product(v1, v2)}"

    # ══ SERIES ═══════════════════════════════════════════════════════════
    # (must come before stats to prevent 'sum of ...' being parsed as stat)

    m = re.search(r'(?:Σ|sum|summation)\s+(?:of\s+)?(.+?)\s+(?:for|from|where)\s+([a-zA-Z])\s*=\s*(\d+)\s+to\s+(.+)', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        result = sum_series(expr, m.group(2), m.group(3), m.group(4).strip())
        return f"Σ [{m.group(2)}={m.group(3)} to {m.group(4).strip()}] {expr} = {result}"

    m = re.search(r'arithmetic series.+?a\s*=?\s*(-?[\d.]+).+?d\s*=?\s*(-?[\d.]+).+?n\s*=?\s*(\d+)', tc)
    if m: return f"Arithmetic series sum = {arith_series(m.group(1), m.group(2), m.group(3))}"

    m = re.search(r'geometric series.+?a\s*=?\s*(-?[\d.]+).+?r\s*=?\s*(-?[\d.]+)(?:.+?n\s*=?\s*(\d+))?', tc)
    if m: return f"Geometric series sum = {geo_series(m.group(1), m.group(2), m.group(3))}"

    m = re.search(r'(?:does|test|check)?\s+(?:the\s+)?series\s+(.+?)\s+converge', tc)
    if m:
        expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        return series_convergence(expr, 'n')

    # ══ STATISTICS ════════════════════════════════════════════════════════

    # Descriptive statistics
    m = re.search(r'(?:describe|descriptive stats?|summary stats?)\s+(?:of|for)?\s*\[?(.+)', tc)
    if m:
        data = _data(t[m.start(1):])
        if data:
            stats = describe(data)
            lines = [f"  {k:<12} = {v}" for k, v in stats.items()]
            return "Descriptive Statistics:\n" + "\n".join(lines)

    # Single stat
    _stats_map = {
        'mean':'mean','average':'average','median':'median','mode':'mode',
        'standard deviation':'std_dev','std dev':'std_dev','std':'std',
        'variance':'variance','minimum':'min','maximum':'max',
        'min':'min','max':'max','range':'range','sum':'sum',
        'count':'count','skewness':'skewness','kurtosis':'kurtosis',
    }
    for word, stat in sorted(_stats_map.items(), key=lambda x: -len(x[0])):
        m = re.search(rf'\b{word}\b.*?\[(.+?)\]', tc)
        if m:
            data = _data(m.group(1))
            if data: return f"{stat}({data}) = {stat_single(data, stat)}"
        m = re.search(rf'\b{word}\s+of\s+(.+)', tc)
        if m:
            data = _data(t[m.start(1):])
            if len(data) > 1:
                return f"{stat}({data}) = {stat_single(data, stat)}"

    # Percentile
    m = re.search(r'(\d+)(?:st|nd|rd|th)?\s*percentile\s+of\s+(.+)', tc)
    if m:
        data = _data(m.group(2))
        if data: return f"{m.group(1)}th percentile = {percentile(data, m.group(1))}"

    # Correlation
    m = re.search(r'correlation\s+(?:between|of)\s+(.+?)\s+and\s+(.+)', tc)
    if m:
        x = _data(m.group(1)); y = _data(m.group(2))
        if x and y: return correlation(x, y)

    # Regression
    m = re.search(r'(?:linear )?regression\s+(?:of|for)?\s+(.+?)\s+(?:on|vs|against)\s+(.+)', tc)
    if m:
        y = _data(m.group(1)); x = _data(m.group(2))
        if x and y: return linear_regression(x, y)

    # Confidence interval
    m = re.search(r'confidence interval\s+(?:of|for)?\s*\[?(.+?)(?:\s+at\s+(\d+)%)?$', tc)
    if m:
        data = _data(m.group(1))
        conf = float(m.group(2) or 95)/100
        if data: return conf_interval(data, conf)

    # Normal distribution
    m = re.search(r'p\s*\(\s*[xX]\s*[≤<=]+\s*(-?[\d.]+)\s*\)\s*(?:,|where)?\s*(?:[xX]\s*~)?\s*[nN]\s*\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)', t)
    if m: return f"P(X ≤ {m.group(1)}) = {normal_prob(m.group(1), m.group(2), m.group(3))}"

    # Binomial
    m = re.search(r'(?:binomial|binom)\s*\(\s*n\s*=\s*(\d+)\s*,\s*k\s*=\s*(\d+)\s*,\s*p\s*=\s*([\d.]+)\s*\)', tc)
    if m: return f"P(X={m.group(2)}) = {binomial_prob(m.group(1), m.group(2), m.group(3))}"

    # Poisson
    m = re.search(r'poisson\s*\(\s*k\s*=\s*(\d+)\s*,\s*(?:λ|lambda)\s*=\s*([\d.]+)\s*\)', tc)
    if m: return f"P(X={m.group(1)}) = {poisson_prob(m.group(1), m.group(2))}"

    # Z-score
    m = re.search(r'z.?score\s+(?:of|for)?\s+(-?[\d.]+)\s+(?:with\s+)?mean\s+(-?[\d.]+)\s+(?:and\s+)?(?:std|sigma|standard deviation)\s+(-?[\d.]+)', tc)
    if m: return f"z-score = {z_score(m.group(1), m.group(2), m.group(3))}"

    # T-test
    m = re.search(r't.?test\s+(.+?)\s+(?:mean|mu|μ)\s*=?\s*(-?[\d.]+)', tc)
    if m:
        data = _data(m.group(1))
        if data: return t_test(data, mu0=m.group(2))

    # Chi-square
    m = re.search(r'chi.?square\s+(?:test\s+)?(?:of\s+)?\[?(.+)', tc)
    if m:
        data = _data(m.group(1))
        if data: return chi_square(data)

    # Bayes
    m = re.search(r'bayes.+prior\s*=?\s*([\d.]+).+likelihood\s*=?\s*([\d.]+).+marginal\s*=?\s*([\d.]+)', tc)
    if m: return f"P(A|B) = {bayes(m.group(1), m.group(2), m.group(3))}"

    # ══ TRIGONOMETRY ══════════════════════════════════════════════════════

    _trig_fns = r'(?:sin|cos|tan|sec|csc|cot|arcsin|arccos|arctan|asin|acos|atan|sinh|cosh|tanh|asinh|acosh|atanh)'

    m = re.match(rf'({_trig_fns})\s*\(?\s*(.+?)\s*°?\s*\)?\s*$', tc)
    if m:
        result = trig_eval(m.group(1), t[m.start(2):m.start(2)+len(m.group(2))])
        return f"{m.group(1)}({m.group(2)}) = {result}"

    m = re.search(rf'({_trig_fns})\s+of\s+(.+)', tc)
    if m:
        result = trig_eval(m.group(1), t[m.start(2):m.start(2)+len(m.group(2))])
        return f"{m.group(1)}({m.group(2)}) = {result}"

    # Identity verification
    m = re.search(r'(?:verify|prove|check)\s+(?:that\s+|identity\s+)?(.+)', tc)
    if m and '=' in m.group(1):
        return verify_identity(m.group(1))

    # Solve triangle
    m = re.search(r'(?:solve|find)\s+(?:the\s+)?triangle', tc)
    if m:
        known = {}
        for key in ['a','b','c','A','B','C']:
            km = re.search(rf'{key}\s*=\s*(-?[\d.]+)', t)
            if km: known[key] = float(km.group(1))
        if known: return solve_triangle(known)

    # ══ COMPLEX NUMBERS ═══════════════════════════════════════════════════

    _cplx_ops = {
        'modulus':'mod','magnitude':'mod','absolute value':'mod',
        'argument':'arg','angle':'arg','phase':'arg',
        'conjugate':'conj','polar form':'polar',
        'real part':'real','imaginary part':'imag',
    }
    for phrase, op in _cplx_ops.items():
        m = re.search(rf'{phrase}\s+of\s+(.+)', tc)
        if m:
            expr = _c(t[m.start(1):m.start(1)+len(m.group(1))])
            if op == 'mod':   return f"|{expr}| = {complex_mod(expr)}"
            if op == 'arg':   return f"arg({expr}) = {complex_arg(expr)}"
            if op == 'conj':  return f"conj({expr}) = {complex_conj(expr)}"
            if op == 'polar': return f"polar form: {complex_polar(expr)}"
            if op == 'real':
                import sympy as sp
                return f"Re({expr}) = {sp.re(sp.sympify(expr))}"
            if op == 'imag':
                import sympy as sp
                return f"Im({expr}) = {sp.im(sp.sympify(expr))}"

    # Euler's formula
    m = re.search(r"euler'?s formula\s+(?:for|at|with)?\s*(?:theta|θ|angle)?\s*=?\s*(.+)", tc)
    if m: return euler(_c(m.group(1)))

    m = re.search(r'e\^?\s*\(\s*i\s*[*·]?\s*(.+?)\s*\)', t)
    if m: return euler(_c(m.group(1)))

    # Complex arithmetic
    if re.search(r'\b[ij]\b', t) and re.search(r'[+\-*/^()]', t):
        if not any(kw in tc for kw in ['solve','integrate','differentiate','limit','sum']):
            return f"{t} = {complex_eval(t)}"

    # ══ NUMBER THEORY ════════════════════════════════════════════════════

    m = re.search(r'prime factor(?:ization|s)?\s+(?:of\s+)?(\d+)$', tc)
    if m: return f"{m.group(1)} = {prime_factorization(m.group(1))}"

    m = re.search(r'factori[sz]e?\s+(\d+)$', tc)
    if m: return f"{m.group(1)} = {prime_factorization(m.group(1))}"

    for op_name, op_code in [('gcd','gcd'),('hcf','gcd'),('lcm','lcm'),
                               ('greatest common divisor','gcd'),
                               ('least common multiple','lcm')]:
        m = re.search(rf'\b{op_name}\b.*?(-?\d+)\s+(?:and|,)\s+(-?\d+)', tc)
        if m: return f"{op_name.upper()}({m.group(1)}, {m.group(2)}) = {gcd_lcm(m.group(1), m.group(2), op_code)}"

    m = re.search(r'is\s+(\d+)\s+prime', tc)
    if m: return f"{m.group(1)}: {is_prime(m.group(1))}"

    m = re.search(r'(\d+)(?:st|nd|rd|th)\s+prime(?:\s+number)?$', tc)
    if m: return f"Prime #{m.group(1)} = {nth_prime(m.group(1))}"

    m = re.search(r'primes?\s+(?:between|from)\s+(\d+)\s+(?:and|to)\s+(\d+)', tc)
    if m: return f"Primes {m.group(1)}–{m.group(2)}: {primes_range(m.group(1), m.group(2))}"

    m = re.search(r'euler.?s?\s+totient\s+(?:of\s+)?(\d+)', tc)
    if m: return f"φ({m.group(1)}) = {euler_totient(m.group(1))}"

    m = re.search(r'(\d+)\s+digits?\s+of\s+(.+)', tc)
    if m: return f"{m.group(1)} digits of {m.group(2)}: {digits_of_constant(m.group(2), m.group(1))}"

    # Base conversion
    m = re.search(r'(\d+)\s+in\s+(binary|hex(?:adecimal)?|octal)', tc)
    if m:
        n, base = m.group(1), m.group(2)
        to = '2' if 'bin' in base else ('16' if 'hex' in base else '8')
        return f"{n} in {base} = {base_convert(n, 10, to)}"

    m = re.search(r'convert\s+(\w+)\s+from\s+(binary|hex(?:adecimal)?|octal|decimal)\s+to\s+(binary|hex(?:adecimal)?|octal|decimal)', tc)
    if m:
        base_map = {'binary':2,'hexadecimal':16,'hex':16,'octal':8,'decimal':10}
        fb = base_map.get(m.group(2), 10)
        tb = base_map.get(m.group(3), 10)
        return f"{m.group(1)} ({m.group(2)}) = {base_convert(m.group(1), fb, tb)} ({m.group(3)})"

    # Modular arithmetic
    m = re.search(r'(-?\d+)\s+mod(?:ulo)?\s+(\d+)', tc)
    if m: return f"{m.group(1)} mod {m.group(2)} = {modular(m.group(1), m.group(2))}"

    # ══ COMBINATORICS ════════════════════════════════════════════════════

    m = re.search(r'(\d+)!\s*$|factorial\s+(?:of\s+)?(\d+)', tc)
    if m:
        n = m.group(1) or m.group(2)
        return f"{n}! = {compute_factorial(n)}"

    m = re.search(r'(\d+)\s+choose\s+(\d+)|C\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)|(\d+)C(\d+)', tc)
    if m:
        gs = [g for g in m.groups() if g]
        n, r = gs[0], gs[1]
        return f"C({n},{r}) = {comb(n,r)}"

    m = re.search(r'(\d+)\s+permut(?:e|ations?)\s+(\d+)|P\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)|(\d+)P(\d+)', tc)
    if m:
        gs = [g for g in m.groups() if g]
        n, r = gs[0], gs[1]
        return f"P({n},{r}) = {perm(n,r)}"

    m = re.search(r'catalan\s+(?:number\s+)?(\d+)', tc)
    if m: return f"Catalan({m.group(1)}) = {catalan(m.group(1))}"

    m = re.search(r'derangements?\s+(?:of\s+)?(\d+)', tc)
    if m: return f"D({m.group(1)}) = {derangement(m.group(1))}"

    # ══ UNIT CONVERSION ══════════════════════════════════════════════════

    m = re.search(r'convert\s+(-?[\d.]+)\s+(\w+(?:/\w+)?)\s+to\s+(\w+(?:/\w+)?)', tc)
    if m: return convert_units(m.group(1), m.group(2), m.group(3))

    m = re.search(r'(-?[\d.]+)\s+(\w+(?:/\w+)?)\s+(?:in|to|as|into)\s+(\w+(?:/\w+)?)', tc)
    if m:
        result = convert_units(m.group(1), m.group(2), m.group(3))
        if 'Cannot' not in result: return result

    # Temperature shorthand: "100 celsius to fahrenheit"
    m = re.search(r'(-?[\d.]+)\s*(celsius|fahrenheit|kelvin|°c|°f|°k)\s+(?:to|in)\s+(celsius|fahrenheit|kelvin|°c|°f|°k)', tc)
    if m: return convert_units(m.group(1), m.group(2), m.group(3))

    # ══ FINANCE ══════════════════════════════════════════════════════════

    m = re.search(r'compound interest\s+(?:on\s+)?[\$]?(-?[\d,]+\.?\d*)\s+(?:at\s+)?(-?[\d.]+)%\s+(?:compounded\s+)?(\d+)\s+times?\s+(?:per year\s+)?(?:for\s+)?(-?[\d.]+)\s+years?', tc)
    if m:
        P = m.group(1).replace(',','')
        return compound_interest(P, m.group(2), m.group(3), m.group(4))

    m = re.search(r'monthly payment.+?(?:loan|principal)\s+[\$]?(-?[\d,]+\.?\d*)\s+(?:at\s+)?(-?[\d.]+)%\s+(?:for\s+)?(-?[\d.]+)\s+years?', tc)
    if m:
        P = m.group(1).replace(',','')
        return loan_payment(P, m.group(2), m.group(3))

    m = re.search(r'rule of 72\s+(?:at\s+)?(-?[\d.]+)%', tc)
    if m: return rule_of_72(m.group(1))

    m = re.search(r'irr\s+(?:of\s+)?(?:cash ?flows?\s+)?\[?(.+)', tc)
    if m:
        cfs = _data(m.group(1))
        if cfs: return irr(cfs)

    m = re.search(r'npv\s+(?:at\s+)?(-?[\d.]+)%\s+(?:cash ?flows?\s+)?\[?(.+)', tc)
    if m:
        cfs = _data(m.group(2))
        if cfs: return npv(m.group(1), cfs)

    # ══ PURE ARITHMETIC FALLBACK ════════════════════════════════════════

    # Expressions that look like math: numbers, operators, known functions
    if re.search(r'[\d]', t) and re.search(r'[+\-*/^%!²³√∫∂Σ]|sqrt|log|sin|cos|tan|exp|abs', t, re.I):
        try:
            result = compute(t)
            return f"{t} = {result}"
        except Exception:
            pass

    # Pure number expression
    if re.match(r'^[\d\s+\-*/^().,%!]+$', t):
        try:
            return f"{t} = {compute(t)}"
        except Exception:
            pass

    return None  # Not a math problem
