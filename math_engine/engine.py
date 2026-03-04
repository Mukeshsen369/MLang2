"""
MLang Math Engine — Phase 1
Deterministic. Exact. Every answer: exact form + decimal side by side.
Covers: Arithmetic, Algebra, Calculus, Linear Algebra, Statistics,
        Trigonometry, Complex Numbers, Combinatorics, Series,
        ODE, Laplace, Units, Finance
"""

import re
import sympy as sp
import numpy as np
from scipy import stats as sci_stats
from scipy.optimize import brentq
from sympy import (
    Symbol, symbols, Rational, Integer, oo, pi, E, I,
    sin, cos, tan, asin, acos, atan,
    sinh, cosh, tanh, asinh, acosh, atanh,
    exp, log, sqrt, Abs, conjugate, sign,
    diff, integrate, limit, summation,
    solve, dsolve, linsolve,
    factor, expand, simplify, cancel, apart, collect,
    series as sp_series,
    Matrix,
    factorial, binomial, gcd, lcm,
    isprime, factorint, prime, primerange, nextprime,
    re as sp_re, im as sp_im, arg as sp_arg,
    floor, ceiling, Mod,
    laplace_transform, inverse_laplace_transform,
    nsimplify, N as sp_N,
    S, Eq, Ne, Lt, Le, Gt, Ge,
    Function, Poly, div as poly_div,
    totient,
)
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations,
    implicit_multiplication_application, convert_xor,
)


# ─────────────────────────────────────────────────────────────────────────────
# FORMATTING  — exact + decimal side by side
# ─────────────────────────────────────────────────────────────────────────────

def _clean(s):
    s = s.replace('**', '^').replace('sqrt(', '√(')
    s = s.replace('pi', 'π').replace(' oo', ' ∞').replace('oo', '∞')
    s = re.sub(r'([a-zA-Z0-9\)√])\^1\b', r'\1', s)
    return s


def fmt(expr, prec=10):
    """Return 'exact  ≈  decimal' or just 'exact' when they are the same."""
    if expr is None:
        return "undefined"
    if isinstance(expr, bool):
        return "True" if expr else "False"
    if isinstance(expr, (int, float)):
        if isinstance(expr, int) or expr == int(expr):
            return str(int(expr))
        return f"{expr:.{prec}g}"
    if isinstance(expr, complex):
        r, im = expr.real, expr.imag
        def _n(x): return str(int(x)) if x == int(x) else f"{x:.{prec}g}"
        if abs(im) < 1e-12: return _n(r)
        sign_s = " + " if im >= 0 else " - "
        return f"{_n(r)}{sign_s}{_n(abs(im))}i"

    # sympy sets
    if isinstance(expr, sp.sets.Set):
        if expr == S.EmptySet: return "No solution"
        elems = list(expr)
        return "  or  ".join(fmt(e) for e in elems[:8])

    # list / tuple
    if isinstance(expr, (list, tuple)):
        return ",  ".join(fmt(e) for e in expr)

    # sympy booleans
    if expr is sp.true: return "True"
    if expr is sp.false: return "False"

    # Not a number — symbolic
    if not expr.is_number:
        return _clean(str(simplify(expr)))

    # It is a number — exact form first
    try:
        rat = nsimplify(expr, rational=True, tolerance=1e-12)
        if isinstance(rat, (sp.Integer, sp.Rational)):
            exact = _clean(str(rat))
            if rat.is_integer: return exact
            dec = float(rat)
            return f"{exact}  ≈  {dec:.{prec}g}"
    except Exception:
        pass

    # Try known constants
    try:
        nice = nsimplify(expr,
                         [pi, pi**2, E, sqrt(2), sqrt(3), sqrt(5), sqrt(6), sqrt(7)],
                         rational=False, tolerance=1e-9)
        nice_s = _clean(str(nice))
        cv = complex(expr.evalf(prec + 2))
        if abs(cv.imag) < 1e-11:
            dec_s = f"{cv.real:.{prec}g}"
            if nice_s == dec_s: return nice_s
            return f"{nice_s}  ≈  {dec_s}"
        r_s = f"{cv.real:.{prec}g}"
        i_s = f"{cv.imag:.{prec}g}"
        return f"{nice_s}  ≈  {r_s} + {i_s}i"
    except Exception:
        pass

    # Fallback numerical
    try:
        cv = complex(expr.evalf(prec + 2))
        if abs(cv.imag) < 1e-11:
            return f"{cv.real:.{prec}g}"
        r_s = f"{cv.real:.{prec}g}"
        i_s = f"{cv.imag:.{prec}g}"
        sign_s = " + " if cv.imag >= 0 else " - "
        return f"{r_s}{sign_s}{abs(cv.imag):.{prec}g}i"
    except Exception:
        return _clean(str(expr))


# ─────────────────────────────────────────────────────────────────────────────
# INPUT NORMALIZATION — natural language + symbols → sympy-parseable
# ─────────────────────────────────────────────────────────────────────────────

_UNICODE = [
    ('²','**2'),('³','**3'),('⁴','**4'),('⁵','**5'),
    ('⁶','**6'),('⁷','**7'),('⁸','**8'),('⁹','**9'),('⁰','**0'),
    ('₀','0'),('₁','1'),('₂','2'),('₃','3'),('₄','4'),
    ('₅','5'),('₆','6'),('₇','7'),('₈','8'),('₉','9'),
    ('√','sqrt'),('∛','cbrt'),('∞','oo'),
    ('π','pi'),('τ','(2*pi)'),
    ('×','*'),('÷','/'),('·','*'),('−','-'),
    ('≤','<='),('≥','>='),('≠','!='),
    ('α','alpha'),('β','beta'),('γ','gamma'),('δ','delta'),
    ('ε','epsilon'),('θ','theta'),('λ','lam'),
    ('μ','mu'),('σ','sigma'),('φ','phi'),('ω','omega'),
    ('ρ','rho'),
]

_WORDS = [
    (r'\bsquared\b','**2'),(r'\bcubed\b','**3'),
    (r'\bto the power of\b','**'),(r'\braised to\b','**'),
    (r'\btimes\b','*'),(r'\bmultiplied by\b','*'),
    (r'\bdivided by\b','/'),(r'\bover\b','/'),
    (r'\bplus\b','+'),(r'\bminus\b','-'),
    (r'\bsquare root of\b','sqrt'),
    (r'\bcube root of\b','cbrt'),
    (r'\bnatural log of\b','log'),(r'\bln of\b','log'),
    (r'\blog base 10 of\b','log10'),
    (r'\binfinity\b','oo'),(r'\binfinite\b','oo'),
    (r'\bmod\b','%'),(r'\bmodulo\b','%'),
    (r'\bchoose\b','binomial'),
    (r'\babsolute value of\b','Abs'),(r'\babs of\b','Abs'),
]

_LOC = {
    'pi':pi,'e':E,'E':E,'i':I,'I':I,'j':I,
    'oo':oo,'inf':oo,
    'sqrt':sqrt,'log':log,'ln':log,
    'log10':lambda x: log(x,10),
    'exp':exp,'abs':Abs,'Abs':Abs,
    'sin':sin,'cos':cos,'tan':tan,
    'asin':asin,'acos':acos,'atan':atan,
    'arcsin':asin,'arccos':acos,'arctan':atan,
    'sec':lambda x:1/cos(x),'csc':lambda x:1/sin(x),
    'cot':lambda x:cos(x)/sin(x),
    'sinh':sinh,'cosh':cosh,'tanh':tanh,
    'asinh':asinh,'acosh':acosh,'atanh':atanh,
    'floor':floor,'ceil':ceiling,'ceiling':ceiling,
    'factorial':factorial,'binomial':binomial,
    'gcd':gcd,'lcm':lcm,
    'cbrt':lambda x: x**Rational(1,3),
    'alpha':Symbol('alpha'),'beta':Symbol('beta'),
    'gamma':Symbol('gamma'),'delta':Symbol('delta'),
    'theta':Symbol('theta'),'phi':Symbol('phi'),
    'omega':Symbol('omega'),'sigma':Symbol('sigma'),
    'lam':Symbol('lam'),'mu':Symbol('mu'),'rho':Symbol('rho'),
}

_TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)


def norm(text):
    s = text.strip()
    for a, b in _UNICODE:
        s = s.replace(a, b)
    for pat, rep in _WORDS:
        s = re.sub(pat, rep, s, flags=re.I)
    return s


def pex(s, extra=None):
    """Parse expression string → sympy."""
    s = norm(s)
    loc = dict(_LOC)
    if extra: loc.update(extra)
    try:
        return parse_expr(s, transformations=_TRANS, local_dict=loc)
    except Exception:
        return sp.sympify(s, locals=loc)


def sym(name, **kw):
    return Symbol(name, **kw)


# ─────────────────────────────────────────────────────────────────────────────
# ARITHMETIC & NUMBER THEORY
# ─────────────────────────────────────────────────────────────────────────────

def compute(expr_s):
    return fmt(simplify(pex(expr_s)))


def modular(a, b, op='mod'):
    a, b = int(a), int(b)
    if op == 'mod':       return str(a % b)
    if op == 'modinv':    return str(pow(a, -1, b))
    if op == 'modpow':    return str(pow(a, b, int(op.split(',')[2])))
    return str(a % b)


def base_convert(n_str, from_base, to_base):
    n = int(str(n_str), int(from_base))
    tb = int(to_base)
    if tb == 10:  return str(n)
    if tb == 2:   return bin(n)
    if tb == 16:  return hex(n).upper().replace('0X','0x')
    if tb == 8:   return oct(n)
    if n == 0:    return '0'
    digits = []
    tmp = n
    while tmp:
        digits.append(str(tmp % tb))
        tmp //= tb
    return ''.join(reversed(digits))


def prime_factorization(n):
    f = factorint(int(n))
    return ' × '.join(
        str(p) if e == 1 else f"{p}^{e}"
        for p, e in sorted(f.items())
    )


def gcd_lcm(a, b, op):
    a, b = int(a), int(b)
    return str(gcd(a,b) if op=='gcd' else lcm(a,b))


def is_prime(n):
    return "✓ Prime" if isprime(int(n)) else "✗ Not prime"


def nth_prime(n):
    return str(prime(int(n)))


def primes_range(a, b):
    ps = list(primerange(int(a), int(b)+1))
    if len(ps) > 25:
        return (f"[{', '.join(str(p) for p in ps[:10])}, ..., "
                f"{', '.join(str(p) for p in ps[-5:])}]  ({len(ps)} primes)")
    return str(ps)


def euler_totient(n):
    return str(totient(int(n)))


def digits_of_constant(expr_s, n):
    return str(sp_N(pex(expr_s), int(n)))


# ─────────────────────────────────────────────────────────────────────────────
# ALGEBRA
# ─────────────────────────────────────────────────────────────────────────────

def alg_expand(s):      return fmt(expand(pex(s)))
def alg_factor(s):      return fmt(factor(pex(s)))
def alg_simplify(s):    return fmt(simplify(pex(s)))
def alg_cancel(s):      return fmt(cancel(pex(s)))


def alg_partial_fractions(s, var='x'):
    return fmt(apart(pex(s), sym(var)))


def alg_collect(s, var='x'):
    return fmt(collect(expand(pex(s)), sym(var)))


def solve_eq(eq_s, var_s='x'):
    s = norm(eq_s)
    v = sym(var_s)
    if '=' in s and '==' not in s:
        l, r = s.split('=', 1)
        eq = Eq(pex(l), pex(r))
    else:
        eq = pex(s.replace('==','-'))
    sols = sp.solve(eq, v)
    if not sols: return "No real solution"
    return "  or  ".join(f"{var_s} = {fmt(simplify(sol))}" for sol in sols)


def solve_ineq(ineq_s, var_s='x'):
    s = norm(ineq_s)
    v = sym(var_s, real=True)
    for sym_op, fn in [('>=',Ge),('<=',Le),('>',Gt),('<',Lt),('!=',Ne)]:
        if sym_op in s:
            l, r = s.split(sym_op, 1)
            result = sp.solve(fn(pex(l), pex(r)), v)
            return str(result).replace('(-oo','(-∞').replace('oo)','∞)')
    return "Cannot parse inequality"


def solve_system(equations, variables):
    syms_list = [sym(v.strip()) for v in variables]
    eqs = []
    for eq_s in equations:
        s = norm(eq_s)
        if '=' in s and '==' not in s:
            l, r = s.split('=', 1)
            eqs.append(Eq(pex(l), pex(r)))
        else:
            eqs.append(pex(s))
    sol = sp.solve(eqs, syms_list)
    if not sol: return "No solution"
    if isinstance(sol, dict):
        return ",  ".join(f"{k} = {fmt(simplify(v))}" for k, v in sol.items())
    if isinstance(sol, list) and sol:
        if isinstance(sol[0], tuple):
            return "  or  ".join(
                ",  ".join(f"{syms_list[i]} = {fmt(simplify(v))}" for i,v in enumerate(t))
                for t in sol)
        return ",  ".join(f"{syms_list[i]} = {fmt(simplify(v))}" for i,v in enumerate(sol))
    return str(sol)


def poly_division(dividend_s, divisor_s, var='x'):
    x = sym(var)
    try:
        q, r = poly_div(Poly(pex(dividend_s), x), Poly(pex(divisor_s), x))
        res = f"Quotient = {fmt(q.as_expr())}"
        if r.as_expr() != 0:
            res += f",  Remainder = {fmt(r.as_expr())}"
        return res
    except Exception as e:
        return f"Error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# CALCULUS
# ─────────────────────────────────────────────────────────────────────────────

def differentiate(expr_s, var_s='x', order=1):
    result = simplify(diff(pex(expr_s), sym(var_s), int(order)))
    return fmt(result)


def partial_diff(expr_s, var_s):
    return differentiate(expr_s, var_s, 1)


def gradient(expr_s, var_names):
    expr = pex(expr_s)
    parts = []
    for v in var_names:
        d = simplify(diff(expr, sym(v.strip())))
        parts.append(f"∂f/∂{v} = {fmt(d)}")
    return "\n".join(parts)


def integrate_indef(expr_s, var_s='x'):
    result = integrate(pex(expr_s), sym(var_s))
    return fmt(result) + " + C"


def integrate_def(expr_s, var_s, lo_s, hi_s):
    result = simplify(integrate(pex(expr_s), (sym(var_s), pex(lo_s), pex(hi_s))))
    return fmt(result)


def double_integral(expr_s, v1, v2, lo1, hi1, lo2, hi2):
    expr = pex(expr_s)
    inner = integrate(expr, (sym(v1), pex(lo1), pex(hi1)))
    result = simplify(integrate(inner, (sym(v2), pex(lo2), pex(hi2))))
    return fmt(result)


def compute_limit(expr_s, var_s, point_s, direction=None):
    result = limit(pex(expr_s), sym(var_s), pex(point_s), direction or '+') \
             if direction else limit(pex(expr_s), sym(var_s), pex(point_s))
    return fmt(simplify(result))


def taylor(expr_s, var_s, point_s, n):
    result = sp_series(pex(expr_s), sym(var_s), pex(point_s), int(n)).removeO()
    return fmt(result)


def solve_ode(ode_s, func_name='y', var_s='x'):
    """Solve ODE. Accepts: dy/dx = 2y, y'' + y = 0, etc."""
    x = sym(var_s)
    y = Function(func_name)

    s = norm(ode_s)
    # Substitute derivative notations
    s = re.sub(r"d2" + func_name + r"/d" + var_s + r"2", f"{func_name}({var_s}).diff({var_s},2)", s)
    s = re.sub(r"d" + func_name + r"/d" + var_s, f"{func_name}({var_s}).diff({var_s})", s)
    s = re.sub(r"\b" + func_name + r"''", f"{func_name}({var_s}).diff({var_s},2)", s)
    s = re.sub(r"\b" + func_name + r"'", f"{func_name}({var_s}).diff({var_s})", s)
    # y(x) reference cleanup
    s = s.replace(func_name, f"{func_name}({var_s})")
    s = re.sub(rf"{func_name}\({var_s}\)\({var_s}\)", f"{func_name}({var_s})", s)

    extra = {func_name: y, var_s: x, f"{func_name}({var_s})": y(x)}
    try:
        if '=' in s and '==' not in s:
            l, r = s.split('=', 1)
            ode_eq = Eq(pex(l, extra), pex(r, extra))
        else:
            ode_eq = pex(s, extra)
        sol = dsolve(ode_eq, y(x))
        if isinstance(sol, list):
            return "  or  ".join(f"{func_name}({var_s}) = {fmt(simplify(s_.rhs))}" for s_ in sol)
        return f"{func_name}({var_s}) = {fmt(simplify(sol.rhs))}"
    except Exception as exc:
        return f"ODE error: {exc}"


def laplace(expr_s, t_var='t', s_var='s'):
    t = sym(t_var, positive=True)
    s = sym(s_var)
    expr = pex(expr_s, {t_var: t})
    try:
        result, _, _ = laplace_transform(expr, t, s, noconds=False)
        return fmt(simplify(result))
    except Exception as e:
        return f"Laplace error: {e}"


def inv_laplace(expr_s, s_var='s', t_var='t'):
    s = sym(s_var)
    t = sym(t_var, positive=True)
    expr = pex(expr_s, {s_var: s})
    try:
        result = inverse_laplace_transform(expr, s, t)
        return fmt(simplify(result))
    except Exception as e:
        return f"Inverse Laplace error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# LINEAR ALGEBRA
# ─────────────────────────────────────────────────────────────────────────────

def _M(data):
    if isinstance(data, sp.Matrix): return data
    return Matrix([[pex(str(x)) for x in row] for row in data])


def mat_op(data, op):
    M = _M(data)
    if op == 'det':
        return fmt(simplify(M.det()))
    if op == 'inv':
        try:
            inv = M.inv()
            rows = ["[" + ", ".join(fmt(simplify(inv[i,j])) for j in range(inv.cols)) + "]"
                    for i in range(inv.rows)]
            return "[" + ", ".join(rows) + "]"
        except Exception:
            return "Singular — no inverse"
    if op == 'eigenvalues':
        eigs = M.eigenvals()
        return "\n".join(
            f"λ = {fmt(simplify(v))}  (multiplicity {m})"
            for v, m in sorted(eigs.items(), key=lambda kv: float(sp.re(kv[0]).evalf()))
        )
    if op == 'eigenvectors':
        evecs = M.eigenvects()
        parts = []
        for val, mult, vecs in evecs:
            v_s = fmt(simplify(val))
            for vec in vecs:
                comp = [fmt(simplify(vec[i,0])) for i in range(vec.rows)]
                parts.append(f"λ={v_s}: [{', '.join(comp)}]")
        return "\n".join(parts)
    if op == 'rank':     return str(M.rank())
    if op == 'trace':    return fmt(simplify(M.trace()))
    if op == 'transpose':
        T = M.T
        rows = ["[" + ", ".join(fmt(simplify(T[i,j])) for j in range(T.cols)) + "]"
                for i in range(T.rows)]
        return "[" + ", ".join(rows) + "]"
    if op == 'rref':
        rref, _ = M.rref()
        rows = ["[" + ", ".join(fmt(simplify(rref[i,j])) for j in range(rref.cols)) + "]"
                for i in range(rref.rows)]
        return "[" + ", ".join(rows) + "]"
    if op == 'null':
        ns = M.nullspace()
        if not ns: return "{0}"
        parts = ["[" + ", ".join(fmt(simplify(v[i,0])) for i in range(v.rows)) + "]" for v in ns]
        return "Null space: " + ", ".join(parts)
    if op == 'svd':
        U, S_m, V = M.singular_value_decomposition()
        svals = [fmt(simplify(S_m[i,i])) for i in range(min(M.rows,M.cols))]
        return "Singular values: " + ", ".join(svals)
    return f"Unknown: {op}"


def mat_multiply(A, B):
    C = _M(A) * _M(B)
    rows = ["[" + ", ".join(fmt(simplify(C[i,j])) for j in range(C.cols)) + "]"
            for i in range(C.rows)]
    return "[" + ", ".join(rows) + "]"


def solve_linear(A_data, b_data):
    A = _M(A_data)
    b = _M(b_data)
    try:
        sol = A.solve(b)
        return ",  ".join(f"x{i+1} = {fmt(simplify(sol[i,0]))}" for i in range(sol.rows))
    except Exception as e:
        return f"Error: {e}"


def dot_product(v1, v2):
    a = Matrix([pex(str(x)) for x in v1])
    b = Matrix([pex(str(x)) for x in v2])
    return fmt(simplify(a.dot(b)))


def cross_product(v1, v2):
    if len(v1) != 3 or len(v2) != 3:
        return "Cross product requires 3D vectors"
    a = Matrix([pex(str(x)) for x in v1])
    b = Matrix([pex(str(x)) for x in v2])
    c = a.cross(b)
    return "[" + ", ".join(fmt(simplify(c[i])) for i in range(3)) + "]"


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS & PROBABILITY
# ─────────────────────────────────────────────────────────────────────────────

def _a(data): return np.array([float(x) for x in data])


def describe(data):
    arr = _a(data)
    n = len(arr)
    def _f(x): return str(int(x)) if x == int(x) else f"{x:.8g}"
    mode_r = sci_stats.mode(arr, keepdims=True)
    return {
        'n':        str(n),
        'mean':     _f(np.mean(arr)),
        'median':   _f(np.median(arr)),
        'mode':     _f(float(mode_r.mode[0])),
        'std_dev':  _f(np.std(arr, ddof=1)) if n > 1 else '0',
        'variance': _f(np.var(arr, ddof=1)) if n > 1 else '0',
        'min':      _f(arr.min()),
        'max':      _f(arr.max()),
        'range':    _f(arr.max()-arr.min()),
        'q1':       _f(np.percentile(arr,25)),
        'q3':       _f(np.percentile(arr,75)),
        'iqr':      _f(np.percentile(arr,75)-np.percentile(arr,25)),
        'skewness': _f(float(sci_stats.skew(arr))),
        'kurtosis': _f(float(sci_stats.kurtosis(arr))),
        'sum':      _f(arr.sum()),
    }


def stat_single(data, stat):
    arr = _a(data)
    n = len(arr)
    ops = {
        'mean':np.mean,'average':np.mean,'median':np.median,
        'mode':lambda a: float(sci_stats.mode(a,keepdims=True).mode[0]),
        'std':lambda a: np.std(a,ddof=1),
        'std_dev':lambda a: np.std(a,ddof=1),
        'variance':lambda a: np.var(a,ddof=1),
        'min':np.min,'max':np.max,
        'range':lambda a: a.max()-a.min(),
        'sum':np.sum,'count':lambda a: len(a),
        'skewness':lambda a: float(sci_stats.skew(a)),
        'kurtosis':lambda a: float(sci_stats.kurtosis(a)),
    }
    fn = ops.get(stat.lower().replace(' ','_'))
    if not fn: return f"Unknown: {stat}"
    v = fn(arr)
    return str(int(v)) if v == int(v) else f"{v:.10g}"


def percentile(data, p):
    v = np.percentile(_a(data), float(p))
    return str(int(v)) if v == int(v) else f"{v:.8g}"


def correlation(x_data, y_data):
    r, p = sci_stats.pearsonr(_a(x_data), _a(y_data))
    return f"r = {r:.8f}  (p-value = {p:.4g})"


def linear_regression(x_data, y_data):
    x, y = _a(x_data), _a(y_data)
    slope, intercept, r, p, se = sci_stats.linregress(x, y)
    sign_s = "+" if intercept >= 0 else "-"
    return (f"y = {slope:.6g}x {sign_s} {abs(intercept):.6g}\n"
            f"  R² = {r**2:.6f}  |  SE = {se:.6g}  |  p = {p:.4g}")


def normal_prob(x, mu=0, sigma=1, kind='cdf'):
    fn = sci_stats.norm.cdf if kind == 'cdf' else sci_stats.norm.pdf
    v = fn(float(x), float(mu), float(sigma))
    return f"{v:.10f}"


def binomial_prob(n, k, p):
    v = sci_stats.binom.pmf(int(k), int(n), float(p))
    return f"{v:.10f}"


def poisson_prob(k, lam):
    v = sci_stats.poisson.pmf(int(k), float(lam))
    return f"{v:.10f}"


def z_score(x, mu, sigma):
    z = (float(x) - float(mu)) / float(sigma)
    return f"{z:.8g}"


def t_test(data1, data2=None, mu0=None):
    a = _a(data1)
    if mu0 is not None:
        t, p = sci_stats.ttest_1samp(a, float(mu0))
        label = f"One-sample t-test (μ₀={mu0})"
    else:
        b = _a(data2)
        t, p = sci_stats.ttest_ind(a, b)
        label = "Two-sample t-test"
    verdict = "Reject H₀" if p < 0.05 else "Fail to reject H₀"
    return f"{label}\n  t = {t:.6f}  |  p = {p:.6f}\n  {verdict} at α = 0.05"


def chi_square(observed, expected=None):
    obs = _a(observed)
    chi2, p = sci_stats.chisquare(obs, _a(expected) if expected else None)
    verdict = "Reject H₀" if p < 0.05 else "Fail to reject H₀"
    return f"χ² = {chi2:.6f}  |  p = {p:.6f}\n  {verdict} at α = 0.05"


def conf_interval(data, confidence=0.95):
    arr = _a(data)
    mean = np.mean(arr)
    h = sci_stats.sem(arr) * sci_stats.t.ppf((1+confidence)/2, len(arr)-1)
    return (f"({mean-h:.6g},  {mean+h:.6g})\n"
            f"  {int(confidence*100)}% CI  |  mean = {mean:.6g}")


def bayes(prior, likelihood, marginal):
    result = float(likelihood)*float(prior)/float(marginal)
    return f"P(A|B) = {result:.10f}"


# ─────────────────────────────────────────────────────────────────────────────
# TRIGONOMETRY
# ─────────────────────────────────────────────────────────────────────────────

_TRIG = {
    'sin':sin,'cos':cos,'tan':tan,
    'sec':lambda x:1/cos(x),'csc':lambda x:1/sin(x),'cot':lambda x:cos(x)/sin(x),
    'asin':asin,'arcsin':asin,'acos':acos,'arccos':acos,'atan':atan,'arctan':atan,
    'sinh':sinh,'cosh':cosh,'tanh':tanh,
    'asinh':asinh,'acosh':acosh,'atanh':atanh,
}


def trig_eval(fn_name, angle_s):
    fn = _TRIG.get(fn_name.lower())
    if not fn: return f"Unknown function: {fn_name}"
    a_norm = norm(angle_s)
    # Inverse trig functions (asin, acos, atan) take a ratio, NOT an angle
    # → never auto-convert to degrees
    _inverse_fns = {'asin','arcsin','acos','arccos','atan','arctan',
                    'asinh','acosh','atanh'}
    fn_lower = fn_name.lower()
    if fn_lower in _inverse_fns:
        is_deg = False
    else:
        # Detect degrees: plain number without pi/rad indicator
        is_deg = (
            ('°' in angle_s or 'degree' in angle_s.lower()) or
            (re.search(r'^\s*-?[\d.]+\s*$', a_norm) and
             'pi' not in angle_s.lower() and 'rad' not in angle_s.lower())
        )
    angle = pex(a_norm)
    if is_deg:
        angle = angle * pi / 180
    result = sp.trigsimp(simplify(fn(angle)))
    # Try exact radical form
    try:
        nice = nsimplify(result,
                         [pi, sqrt(2), sqrt(3), sqrt(5), Rational(1,2)],
                         rational=False, tolerance=1e-9)
        if result.is_number:
            exact_s = _clean(str(nice))
            dec_s = f"{float(result.evalf()):.10g}"
            if exact_s == dec_s: return exact_s
            return f"{exact_s}  ≈  {dec_s}"
    except Exception:
        pass
    if result.is_number:
        return f"{float(result.evalf()):.10g}"
    return fmt(result)


def verify_identity(ident_s):
    s = norm(ident_s)
    if '=' in s and '==' not in s:
        l, r = s.split('=', 1)
        diff_expr = sp.trigsimp(simplify(pex(l) - pex(r)))
        return "✓ Identity verified" if diff_expr == 0 else f"✗ Not an identity"
    return "Provide: LHS = RHS"


def solve_triangle(known):
    """Solve a triangle. known = dict with any of {a,b,c,A,B,C}. Angles in degrees."""
    res = {k: float(v) for k, v in known.items()}
    def d2r(d): return d * np.pi / 180
    def r2d(r): return r * 180 / np.pi

    # Fill third angle
    angles = [k for k in ['A','B','C'] if k in res]
    if len(angles) == 2:
        third = 180 - sum(res[k] for k in angles)
        for k in ['A','B','C']:
            if k not in res: res[k] = round(third, 8); break

    # Law of sines
    for side, angle in [('a','A'),('b','B'),('c','C')]:
        if side in res and angle in res:
            ratio = res[side] / np.sin(d2r(res[angle]))
            for s2, a2 in [('a','A'),('b','B'),('c','C')]:
                if s2 not in res and a2 in res:
                    res[s2] = round(ratio * np.sin(d2r(res[a2])), 8)
                if a2 not in res and s2 in res:
                    val = np.arcsin(res[s2] / ratio)
                    res[a2] = round(r2d(val), 8)
            break

    # Law of cosines: c² = a²+b²-2ab·cos(C)
    for c_s, a_s, b_s, C_s in [('c','a','b','C'),('b','a','c','B'),('a','b','c','A')]:
        if all(k in res for k in [a_s,b_s,C_s]) and c_s not in res:
            a_v,b_v,C_v = res[a_s],res[b_s],res[C_s]
            c_v = np.sqrt(a_v**2 + b_v**2 - 2*a_v*b_v*np.cos(d2r(C_v)))
            res[c_s] = round(c_v, 8)
            break

    out = []
    for k in ['a','b','c','A','B','C']:
        if k in res:
            unit = '°' if k in ('A','B','C') else ''
            out.append(f"{k} = {res[k]}{unit}")
    if all(k in res for k in ['a','b','C']):
        area = 0.5*res['a']*res['b']*np.sin(d2r(res['C']))
        out.append(f"Area = {area:.8g}")
    return "\n".join(out)


# ─────────────────────────────────────────────────────────────────────────────
# COMPLEX NUMBERS
# ─────────────────────────────────────────────────────────────────────────────

def complex_eval(s):       return fmt(simplify(expand(pex(s))))
def complex_mod(s):        return fmt(simplify(Abs(pex(s))))
def complex_arg(s):
    r = simplify(sp_arg(pex(s)))
    rad = fmt(r)
    try:
        deg = float(r.evalf())*180/float(pi.evalf())
        return f"{rad} rad  =  {deg:.6g}°"
    except Exception: return rad
def complex_conj(s):       return fmt(simplify(conjugate(pex(s))))
def complex_polar(s):
    e = pex(s)
    r = fmt(simplify(Abs(e)))
    theta = fmt(simplify(sp_arg(e)))
    return f"{r} · e^(i·{theta})  =  {r}∠{theta}"
def euler(theta_s):
    theta = pex(theta_s)
    c = fmt(simplify(sp.re(exp(I*theta))))
    im = fmt(simplify(sp.im(exp(I*theta))))
    return f"cos({theta_s}) + i·sin({theta_s})  =  {c} + {im}·i"


# ─────────────────────────────────────────────────────────────────────────────
# COMBINATORICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_factorial(n):
    n = int(n)
    r = factorial(n)
    s = str(r)
    return f"{s[:20]}...{s[-10:]}  ({len(s)} digits)" if len(s)>50 else s


def comb(n, r):     return str(binomial(int(n), int(r)))
def perm(n, r):
    n,r = int(n),int(r)
    return str(int(factorial(n)//factorial(n-r)))
def catalan(n):
    n=int(n); return str(binomial(2*n,n)//(n+1))
def derangement(n):
    n=int(n)
    return str(int(factorial(n)*sum((-1)**k/factorial(k) for k in range(n+1))))


# ─────────────────────────────────────────────────────────────────────────────
# SERIES & SEQUENCES
# ─────────────────────────────────────────────────────────────────────────────

def sum_series(expr_s, var_s, lo, hi):
    v = sym(var_s)
    hi_e = oo if str(hi).lower() in ('oo','∞','inf','infinity') else pex(str(hi))
    result = simplify(summation(pex(expr_s), (v, pex(str(lo)), hi_e)))
    return fmt(result)


def arith_series(a, d, n):
    a,d,n = Rational(a), Rational(d), int(n)
    return fmt(n*(2*a+(n-1)*d)/2)


def geo_series(a, r, n=None):
    a=Rational(a); r=nsimplify(r)
    if n is None:
        return fmt(a/(1-r)) if abs(float(r))<1 else "Diverges (|r| ≥ 1)"
    n=int(n)
    return fmt(simplify(a*(1-r**n)/(1-r))) if r!=1 else fmt(a*n)


def series_convergence(expr_s, var_s):
    v = sym(var_s)
    expr = pex(expr_s)
    try:
        result = simplify(summation(expr, (v, 1, oo)))
        if result.is_infinite: return "Diverges"
        return f"Converges  →  {fmt(result)}"
    except Exception:
        ratio = simplify(expr.subs(v, v+1)/expr)
        L = limit(Abs(ratio), v, oo)
        if L < 1: return f"Converges  (ratio test L = {fmt(L)} < 1)"
        if L > 1: return f"Diverges   (ratio test L = {fmt(L)} > 1)"
        return "Inconclusive (L = 1)"


# ─────────────────────────────────────────────────────────────────────────────
# UNITS & CONVERSIONS
# ─────────────────────────────────────────────────────────────────────────────

_UMAP = {
    # Length
    'm':'meter','meter':'meter','meters':'meter',
    'km':'kilometer','kilometer':'kilometer','kilometers':'kilometer',
    'cm':'centimeter','centimeter':'centimeter',
    'mm':'millimeter','millimeter':'millimeter',
    'mi':'mile','mile':'mile','miles':'mile',
    'ft':'foot','foot':'foot','feet':'foot',
    'in':'inch','inch':'inch','inches':'inch',
    'yd':'yard','yard':'yard','yards':'yard',
    'nm':'nanometer','nanometer':'nanometer',
    'ly':'lightyear','lightyear':'lightyear',
    # Mass
    'kg':'kilogram','kilogram':'kilogram','g':'gram','gram':'gram',
    'mg':'milligram','milligram':'milligram',
    'lb':'pound','lbs':'pound','pound':'pound','pounds':'pound',
    'oz':'ounce','ounce':'ounce','ounces':'ounce',
    't':'metric_ton','tonne':'metric_ton',
    # Time
    's':'second','sec':'second','second':'second','seconds':'second',
    'min':'minute','minute':'minute','minutes':'minute',
    'h':'hour','hr':'hour','hour':'hour','hours':'hour',
    'd':'day','day':'day','days':'day',
    'yr':'year','year':'year','years':'year',
    'ms':'millisecond','millisecond':'millisecond',
    # Temperature
    'c':'celsius','celsius':'celsius','°c':'celsius',
    'f':'fahrenheit','fahrenheit':'fahrenheit','°f':'fahrenheit',
    'k':'kelvin','kelvin':'kelvin',
    # Speed
    'm/s':'meter/second','km/h':'kilometer/hour','kph':'kilometer/hour',
    'mph':'mile/hour',
    # Energy
    'j':'joule','joule':'joule','joules':'joule',
    'kj':'kilojoule','kilojoule':'kilojoule',
    'cal':'calorie','calorie':'calorie',
    'kcal':'kilocalorie','kilocalorie':'kilocalorie',
    'ev':'electron_volt','electronvolt':'electron_volt',
    # Power
    'w':'watt','watt':'watt','kw':'kilowatt','kilowatt':'kilowatt',
    'hp':'horsepower',
    # Pressure
    'pa':'pascal','pascal':'pascal',
    'atm':'atmosphere','atmosphere':'atmosphere',
    'bar':'bar','psi':'psi',
    # Data
    'b':'byte','byte':'byte','bytes':'byte',
    'kb':'kilobyte','mb':'megabyte','gb':'gigabyte','tb':'terabyte',
    # Angles
    'deg':'degree','degrees':'degree','rad':'radian','radian':'radian',
}

# Conversion table: all values relative to SI base
_FACTORS = {
    # Length → meters
    'meter':1,'kilometer':1e3,'centimeter':1e-2,'millimeter':1e-3,
    'mile':1609.344,'foot':0.3048,'inch':0.0254,'yard':0.9144,
    'nanometer':1e-9,'lightyear':9.461e15,
    # Mass → kilograms
    'kilogram':1,'gram':1e-3,'milligram':1e-6,
    'pound':0.453592,'ounce':0.0283495,'metric_ton':1000,
    # Time → seconds
    'second':1,'minute':60,'hour':3600,'day':86400,
    'year':31557600,'millisecond':1e-3,'microsecond':1e-6,'nanosecond':1e-9,
    # Speed → m/s
    'meter/second':1,'kilometer/hour':1/3.6,'mile/hour':0.44704,'knot':0.514444,
    # Energy → joules
    'joule':1,'kilojoule':1e3,'calorie':4.184,'kilocalorie':4184,
    'electron_volt':1.602e-19,'kilowatt_hour':3.6e6,
    # Power → watts
    'watt':1,'kilowatt':1e3,'megawatt':1e6,'horsepower':745.7,
    # Pressure → pascals
    'pascal':1,'kilopascal':1e3,'megapascal':1e6,
    'bar':1e5,'atmosphere':101325,'psi':6894.76,'torr':133.322,
    # Data → bytes
    'byte':1,'kilobyte':1024,'megabyte':1024**2,
    'gigabyte':1024**3,'terabyte':1024**4,'petabyte':1024**5,
    # Angles → radians
    'radian':1,'degree':np.pi/180,
}

_TEMP = {'celsius','fahrenheit','kelvin'}
_GROUPS = [
    {'meter','kilometer','centimeter','millimeter','mile','foot','inch','yard','nanometer','lightyear'},
    {'kilogram','gram','milligram','pound','ounce','metric_ton'},
    {'second','minute','hour','day','year','millisecond','microsecond','nanosecond'},
    {'meter/second','kilometer/hour','mile/hour','knot'},
    {'joule','kilojoule','calorie','kilocalorie','electron_volt','kilowatt_hour'},
    {'watt','kilowatt','megawatt','horsepower'},
    {'pascal','kilopascal','megapascal','bar','atmosphere','psi','torr'},
    {'byte','kilobyte','megabyte','gigabyte','terabyte','petabyte'},
    {'radian','degree'},
]


def convert_units(value, from_u, to_u):
    val = float(value)
    f = _UMAP.get(from_u.lower().strip(), from_u.lower().strip())
    t = _UMAP.get(to_u.lower().strip(), to_u.lower().strip())

    # Temperature
    if f in _TEMP or t in _TEMP:
        return _temp(val, f, t)

    # Same group
    for group in _GROUPS:
        if f in group and t in group:
            factor_f = _FACTORS.get(f)
            factor_t = _FACTORS.get(t)
            if factor_f and factor_t:
                result = val * factor_f / factor_t
                return _fmtconv(val, from_u, result, to_u)

    return f"Cannot convert {from_u} to {to_u}"


def _temp(val, f, t):
    # → Kelvin
    if f=='celsius':     k = val + 273.15
    elif f=='fahrenheit': k = (val-32)*5/9 + 273.15
    else:                 k = val
    # Kelvin →
    if t=='celsius':     r = k - 273.15
    elif t=='fahrenheit': r = (k-273.15)*9/5 + 32
    else:                 r = k
    sym_map = {'celsius':'°C','fahrenheit':'°F','kelvin':'K'}
    return f"{val}{sym_map.get(f,f)} = {r:.6g}{sym_map.get(t,t)}"


def _fmtconv(val, fu, result, tu):
    def _n(x): return str(int(x)) if isinstance(x,float) and x==int(x) else f"{x:.8g}"
    return f"{_n(val)} {fu} = {_n(result)} {tu}"


# ─────────────────────────────────────────────────────────────────────────────
# FINANCIAL MATHEMATICS
# ─────────────────────────────────────────────────────────────────────────────

def compound_interest(P, r, n, t):
    P,r,n,t = float(P),float(r)/100,float(n),float(t)
    A = P*(1+r/n)**(n*t)
    return (f"Final amount    = ${A:,.2f}\n"
            f"Interest earned = ${A-P:,.2f}\n"
            f"Principal       = ${P:,.2f}")


def continuous_compound(P, r, t):
    P,r,t = float(P),float(r)/100,float(t)
    A = P*np.exp(r*t)
    return f"A = ${A:,.2f}"


def present_value(FV, r, n):
    PV = float(FV)/(1+float(r)/100)**float(n)
    return f"PV = ${PV:,.2f}"


def loan_payment(P, annual_rate, years):
    P = float(P)
    r = float(annual_rate)/100/12   # monthly
    n = int(float(years)*12)        # payments
    M = P*r*(1+r)**n/((1+r)**n-1) if r else P/n
    total = M*n
    return (f"Monthly payment = ${M:,.2f}\n"
            f"Total paid      = ${total:,.2f}\n"
            f"Total interest  = ${total-P:,.2f}")


def npv(rate, cashflows):
    r = float(rate)/100
    total = sum(cf/(1+r)**t for t,cf in enumerate([float(c) for c in cashflows]))
    return f"NPV = ${total:,.2f}"


def irr(cashflows):
    cfs = [float(c) for c in cashflows]
    try:
        r = brentq(lambda r: sum(cf/(1+r)**t for t,cf in enumerate(cfs)), -0.999, 100)
        return f"IRR = {r*100:.4f}%"
    except Exception:
        return "IRR could not be computed"


def bond_price(face, coupon_rate, ytm, n):
    F,C = float(face), float(face)*float(coupon_rate)/100
    y,n = float(ytm)/100, int(n)
    P = C*(1-(1+y)**-n)/y + F*(1+y)**-n if y else C*n+F
    return f"Bond price = ${P:,.2f}"


def rule_of_72(r):
    return f"Doubles in ≈ {72/float(r):.2f} years  (at {r}% annual return)"
