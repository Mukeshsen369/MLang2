"""
MLang Phase 3 — Language Maturity
===================================
All 12 features:
  1.  Natural language robustness  — intent classifier, loose phrasing
  2.  Multi-step problem solving   — chain results, dependency tracking
  3.  Variable persistence         — define and reuse in math/science
  4.  Unit-aware expressions       — quantity × quantity → quantity with units
  5.  Comparison & ranking         — "which is faster / more massive"
  6.  Conversion chains            — "X to Y then to Z"
  7.  Word problem parser          — full natural language problems
  8.  Error messages that teach    — helpful failure messages with examples
  9.  Answer formatting            — context-aware output presentation
  10. Shorthand symbols            — ∆v, E_k, λ, pKa, etc.
  11. Explain mode                 — derivations, context, meaning
  12. Batch mode                   — "calculate: X, Y, Z"
"""

import re
import math
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# CONTEXT MEMORY  (Feature 2 & 3)
# Stores variables and last results so steps can chain
# ─────────────────────────────────────────────────────────────────────────────

class Context:
    """Session context: variables, last result, history."""
    def __init__(self):
        self.vars: dict = {}          # user-defined variables
        self.last_result: str = ""    # last computed answer
        self.last_value: float = None # numeric value of last answer
        self.history: list = []       # list of (query, result) pairs
        self.last_formula: str = ""   # last formula used

    def set(self, name: str, value):
        self.vars[name] = value

    def get(self, name: str):
        return self.vars.get(name)

    def record(self, query: str, result: str):
        self.history.append((query, result))
        self.last_result = result
        # Try to extract numeric value
        m = re.search(r'=\s*(-?[\d.]+(?:e[+-]?\d+)?)', result)
        if m:
            try:
                self.last_value = float(m.group(1))
            except Exception:
                pass

    def inject_vars(self, text: str) -> str:
        """Substitute stored variables. Only injects multi-char vars or
        single-char vars that appear as bare operands (not in unit strings)."""
        result = text
        for name, val in sorted(self.vars.items(), key=lambda x: -len(x[0])):
            val_str = str(val) if not isinstance(val, float) else f"{val:g}"
            if len(name) == 1:
                # Single-letter: only inject when genuinely a variable reference,
                # not when it's a unit symbol after a number (5 m, 100 km, etc.)
                def repl(m, v=val_str, full_text=result):
                    s, e = m.start(), m.end()
                    after  = full_text[e]   if e < len(full_text) else " "
                    # Skip: unit fractions m/s, m², etc.
                    if after in "/²³": return m.group(0)
                    # Skip: unit followed by another letter (kg, km, ms, etc.)
                    if after.isalpha() and after.islower(): return m.group(0)
                    # Skip: preceded by a digit or space+digit (e.g. "5 m", "100 m")
                    prefix = full_text[max(0,s-5):s]
                    if re.search(r'\d\s*$', prefix): return m.group(0)
                    return v
                result = re.sub(rf"(?<![=\w])\b{re.escape(name)}\b(?!=)", repl, result)
            else:
                # Multi-char var: safe to replace when standalone
                result = re.sub(
                    rf"(?<![=\w])\b{re.escape(name)}\b(?!\s*=)",
                    val_str, result
                )
        return result

    def resolve_references(self, text: str) -> str:
        """Replace 'the result', 'that', 'it', 'the answer' with last_value."""
        if self.last_value is None:
            return text
        v = f"{self.last_value:g}"
        for phrase in ['the previous result', 'that result', 'the result',
                       'the answer', 'that value', 'the above']:
            text = re.sub(rf'\b{re.escape(phrase)}\b', v, text, flags=re.I)
        return text


# Global context
_ctx = Context()


def get_context() -> Context:
    return _ctx


def reset_context():
    global _ctx
    _ctx = Context()


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 4: UNIT-AWARE EXPRESSION EVALUATOR
# ─────────────────────────────────────────────────────────────────────────────

# SI base conversions for unit arithmetic
_UNIT_SI = {
    # Length → m
    'm': 1, 'km': 1e3, 'cm': 1e-2, 'mm': 1e-3,
    'mi': 1609.344, 'ft': 0.3048, 'in': 0.0254,
    # Mass → kg
    'kg': 1, 'g': 1e-3, 'mg': 1e-6, 'lb': 0.453592, 'oz': 0.028349,
    # Time → s
    's': 1, 'min': 60, 'h': 3600, 'hr': 3600, 'day': 86400, 'year': 31557600,
    # Velocity → m/s
    'm/s': 1, 'km/h': 1/3.6, 'km/hr': 1/3.6, 'mph': 0.44704, 'kph': 1/3.6,
    # Force → N
    'N': 1, 'kN': 1e3,
    # Energy → J
    'J': 1, 'kJ': 1e3, 'MJ': 1e6, 'cal': 4.184, 'kcal': 4184, 'eV': 1.602e-19,
    # Power → W
    'W': 1, 'kW': 1e3, 'MW': 1e6,
    # Pressure → Pa
    'Pa': 1, 'kPa': 1e3, 'MPa': 1e6, 'atm': 101325, 'bar': 1e5,
    # Acceleration → m/s²
    'm/s²': 1, 'm/s^2': 1,
    # Temperature (Kelvin)
    'K': 1,
    # Angle
    'rad': 1, 'deg': math.pi/180, '°': math.pi/180,
}

_UNIT_SYMBOLS = {
    # derived SI display names
    ('kg', 'm/s²'): 'N',
    ('kg', 'm', 's'): 'J',   # kg·m²/s²
    ('N', 'm'): 'J',
    ('J', 's'): 'W',
    ('kg', 'm²', 's²'): 'J',
}


class Quantity:
    """A number with a unit."""
    def __init__(self, value: float, unit: str = ''):
        self.value = float(value)
        self.unit = unit.strip()

    def to_si(self) -> float:
        """Convert value to SI base."""
        factor = _UNIT_SI.get(self.unit, 1)
        return self.value * factor

    def __repr__(self):
        if self.unit:
            v = self.value
            if v == int(v) and abs(v) < 1e9:
                return f"{int(v)} {self.unit}"
            return f"{v:g} {self.unit}"
        v = self.value
        if v == int(v) and abs(v) < 1e9:
            return str(int(v))
        return f"{v:g}"

    def __mul__(self, other):
        if isinstance(other, Quantity):
            v = self.to_si() * other.to_si()
            # Determine result unit
            unit = _infer_product_unit(self.unit, other.unit)
            return Quantity(v / _UNIT_SI.get(unit, 1), unit)
        return Quantity(self.value * other, self.unit)

    def __truediv__(self, other):
        if isinstance(other, Quantity):
            v = self.to_si() / other.to_si()
            unit = _infer_quotient_unit(self.unit, other.unit)
            return Quantity(v / _UNIT_SI.get(unit, 1), unit)
        return Quantity(self.value / other, self.unit)

    def __add__(self, other):
        if isinstance(other, Quantity):
            # Convert both to SI, add, return in first unit
            v = self.to_si() + other.to_si()
            return Quantity(v / _UNIT_SI.get(self.unit, 1), self.unit)
        return Quantity(self.value + other, self.unit)

    def __sub__(self, other):
        if isinstance(other, Quantity):
            v = self.to_si() - other.to_si()
            return Quantity(v / _UNIT_SI.get(self.unit, 1), self.unit)
        return Quantity(self.value - other, self.unit)


def _infer_product_unit(u1: str, u2: str) -> str:
    """Infer the unit of u1 × u2."""
    # Common physical products
    products = {
        ('kg', 'm/s²'): 'N',      # mass × acceleration = force
        ('m/s²', 'kg'): 'N',
        ('N', 'm'): 'J',           # force × distance = energy
        ('m', 'N'): 'J',
        ('kg', 'm/s'): 'kg·m/s',  # mass × velocity = momentum
        ('m/s', 'kg'): 'kg·m/s',
        ('m/s', 's'): 'm',         # velocity × time = distance
        ('s', 'm/s'): 'm',
        ('m/s²', 's'): 'm/s',      # acceleration × time = velocity
        ('s', 'm/s²'): 'm/s',
        ('km/h', 'h'): 'km',       # speed × time = distance
        ('h', 'km/h'): 'km',
        ('km/h', 'hr'): 'km',
        ('W', 's'): 'J',           # power × time = energy
        ('s', 'W'): 'J',
        ('W', 'h'): 'Wh',
        ('A', 'V'): 'W',           # current × voltage = power
        ('V', 'A'): 'W',
        ('A', 'Ω'): 'V',
        ('Ω', 'A'): 'V',
        ('Pa', 'm³'): 'J',
        ('m³', 'Pa'): 'J',
        ('kg', 'm²/s²'): 'J',
    }
    return products.get((u1, u2), f"{u1}·{u2}")


def _infer_quotient_unit(u1: str, u2: str) -> str:
    """Infer the unit of u1 ÷ u2."""
    quotients = {
        ('m', 's'): 'm/s',
        ('km', 'h'): 'km/h',
        ('km', 'hr'): 'km/h',
        ('J', 's'): 'W',
        ('J', 'kg'): 'm²/s²',
        ('N', 'kg'): 'm/s²',
        ('m', 'm/s'): 's',
        ('m/s', 'm/s²'): 's',
        ('kg', 'm³'): 'kg/m³',
    }
    return quotients.get((u1, u2), f"{u1}/{u2}")


def _parse_quantity(s: str) -> Optional[Quantity]:
    """Parse '9.8 m/s²' or '70 kg' or '100 km/h' into Quantity."""
    s = s.strip()
    # Normalize unicode
    s = s.replace('²', '^2').replace('³', '^3').replace('°', 'deg')
    # Patterns: number + unit
    patterns = [
        r'^(-?[\d.]+(?:e[+-]?\d+)?)\s*(m/s\^?2|m/s²|km/h|km/hr|m/s|mph|kph|'
        r'kg/m³|m³|m²|km|cm|mm|mi|ft|in|kg|mg|lb|oz|'
        r'kJ|MJ|kcal|cal|eV|kN|kPa|MPa|kW|MW|'
        r'J|W|N|K|Pa|bar|atm|rad|deg|'
        r'h\b|hr\b|min\b|s\b|g\b|m\b)$',
        r'^(-?[\d.]+(?:e[+-]?\d+)?)\s*([a-zA-Z°][a-zA-Z/·^²³°\s]*)$',
    ]
    for pat in patterns:
        m = re.match(pat, s, re.I)
        if m:
            val = float(m.group(1))
            unit = m.group(2).strip().replace('^2', '²').replace('^2', '²')
            unit = re.sub(r'\s+', '', unit)
            return Quantity(val, unit)
    return None


def eval_unit_expression(expr: str) -> Optional[str]:
    """
    Evaluate expressions with units.
    '9.8 m/s² × 70 kg' → '686 N'
    '100 km/h × 2 h' → '200 km'
    '5 m + 300 cm' → '8 m'
    """
    expr = expr.strip()
    # Normalize operators
    for sym in ['×', '·', '*']:
        expr = expr.replace(sym, ' * ')
    expr = expr.replace('÷', ' / ')

    # Split on operators preserving them
    # Try: Q1 op Q2
    for op in [' * ', ' / ', ' + ', ' - ']:
        parts = expr.split(op, 1)
        if len(parts) == 2:
            q1 = _parse_quantity(parts[0].strip())
            q2 = _parse_quantity(parts[1].strip())
            if q1 and q2:
                try:
                    if op.strip() == '*':
                        result = q1 * q2
                    elif op.strip() == '/':
                        result = q1 / q2
                    elif op.strip() == '+':
                        result = q1 + q2
                    else:
                        result = q1 - q2
                    return f"{q1} {op.strip()} {q2} = {result}"
                except Exception:
                    pass

    return None


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 1: INTENT CLASSIFIER
# Maps loose natural language to canonical operations
# ─────────────────────────────────────────────────────────────────────────────

# Intent patterns: (regex, canonical_form_fn)
_INTENT_PATTERNS = [
    # Escape velocity loose phrasing
    (r'how fast.+(?:escape|leave).+(?:gravity|earth|planet|moon|mars)',
     lambda m, t: 'escape velocity of ' + _extract_body(t)),
    (r'speed needed.+(?:escape|leave).+(?:gravity|earth|planet)',
     lambda m, t: 'escape velocity of ' + _extract_body(t)),
    (r'escape.+gravity.+(\w+)',
     lambda m, t: 'escape velocity of ' + _extract_body(t)),

    # Orbital velocity
    (r'(?:how fast|speed).+(?:orbit|orbiting).+(?:earth|planet|moon|mars)',
     lambda m, t: 'orbital velocity ' + t),

    # Kinetic energy word
    (r'(?:kinetic energy|energy of motion).+?(\d[\d.e+]*)\s*kg.+?(\d[\d.e+]*)\s*m',
     lambda m, t: f'kinetic energy m={m.group(1)} v={m.group(2)}'),

    # Boiling/melting point
    (r'(?:boiling|melting|freezing)\s+point\s+of\s+(\w+)',
     lambda m, t: f'element {m.group(1)}' if m.group(1).istitle() or len(m.group(1)) <= 2
                  else f'boiling point {m.group(1)}'),

    # "what is X of Y" where X is a formula name
    (r'what is (?:the\s+)?([a-z ]+?)\s+of\s+(.+)',
     lambda m, t: f'{m.group(1)} of {m.group(2)}'),

    # Speed / velocity from distance and time
    (r'(?:travels?|moves?|goes?|covers?).+?(\d[\d.]*)\s*(km|m|mi|miles?)\s+in\s+(\d[\d.]*)\s*(hours?|h\b|minutes?|min|seconds?|s\b)',
     lambda m, t: _speed_from_dist_time(m)),

    # Dropped / falls from height
    (r'(?:dropped?|falls?|thrown downward).+?(\d[\d.]*)\s*(m(?:eter)?s?|ft|feet)',
     lambda m, t: _free_fall(m)),

    # "how long to" fall
    (r'how long.+fall.+?(\d[\d.]*)\s*(m(?:eter)?s?)',
     lambda m, t: _free_fall_time(m)),

    # Current given V and R
    (r'current.+?(\d[\d.]*)\s*[Vv](?:olts?)?.+?(\d[\d.]*)\s*(?:ohm|Ω|[Ω])',
     lambda m, t: f'ohm law V={m.group(1)} R_ohm={m.group(2)}'),

    # Period of pendulum
    (r'period.+pendulum.+?(?:length|L)\s*=?\s*(\d[\d.]*)',
     lambda m, t: _pendulum(m)),

    # Wavelength of photon
    (r'wavelength.+photon.+?(\d[\d.e+]*)\s*(?:Hz|hz|eV)',
     lambda m, t: f'photon energy f={m.group(1)}'),
]


def _extract_body(text: str) -> str:
    """Extract the celestial body mentioned in text."""
    bodies = ['earth', 'mars', 'moon', 'jupiter', 'saturn', 'venus',
              'mercury', 'uranus', 'neptune', 'sun', 'pluto']
    tl = text.lower()
    for b in bodies:
        if b in tl:
            return b.capitalize()
    return 'Earth'


def _speed_from_dist_time(m) -> str:
    dist = float(m.group(1))
    dist_unit = m.group(2)
    time_val = float(m.group(3))
    time_unit = m.group(4).rstrip('s').lower()
    # Normalize to m/s
    dist_m = dist * _UNIT_SI.get(dist_unit, 1)
    time_s = time_val * _UNIT_SI.get(time_unit, 1)
    speed = dist_m / time_s
    # Choose nice output unit
    if 'km' in dist_unit and 'h' in time_unit:
        return f"average speed = {dist/time_val:.4g} km/h  ({speed:.4g} m/s)"
    return f"average speed = {speed:.4g} m/s"


def _free_fall(m) -> str:
    h = float(m.group(1))
    unit = m.group(2)
    h_m = h * _UNIT_SI.get(unit, 1)
    g = 9.80665
    v = math.sqrt(2 * g * h_m)
    t = v / g
    return (f"Free fall from {h} {unit}:\n"
            f"  Impact velocity = {v:.4g} m/s\n"
            f"  Fall time       = {t:.4g} s")


def _free_fall_time(m) -> str:
    h = float(m.group(1))
    unit = m.group(2)
    h_m = h * _UNIT_SI.get(unit, 1)
    g = 9.80665
    t = math.sqrt(2 * h_m / g)
    return f"Time to fall {h} {unit} = {t:.4g} s"


def _pendulum(m) -> str:
    L = float(m.group(1))
    T = 2 * math.pi * math.sqrt(L / 9.80665)
    return f"Pendulum period (L={L} m) = {T:.4g} s  (f = {1/T:.4g} Hz)"


def classify_intent(text: str) -> Optional[str]:
    """Try to remap a loosely-phrased query to canonical form."""
    tl = text.lower().strip()

    for pattern, handler in _INTENT_PATTERNS:
        m = re.search(pattern, tl)
        if m:
            try:
                result = handler(m, tl)
                if result and not result.startswith(text[:10]):
                    return result
            except Exception:
                pass
    return None


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 5: COMPARISON & RANKING
# ─────────────────────────────────────────────────────────────────────────────

_COMPARABLES = {
    # Physical constants
    'speed of light':    (299792458,   'm/s'),
    'speed of sound':    (343,         'm/s'),
    'speed of sound water': (1480,     'm/s'),
    'speed of bullet':   (900,         'm/s'),
    'speed of sound air':(343,         'm/s'),

    # Masses (kg)
    'mass of electron':  (9.109e-31,   'kg'),
    'mass of proton':    (1.673e-27,   'kg'),
    'mass of neutron':   (1.675e-27,   'kg'),
    'mass of hydrogen':  (1.673e-27,   'kg'),
    'mass of earth':     (5.972e24,    'kg'),
    'mass of moon':      (7.342e22,    'kg'),
    'mass of sun':       (1.989e30,    'kg'),
    'mass of mars':      (6.39e23,     'kg'),
    'mass of jupiter':   (1.898e27,    'kg'),
    'mass of saturn':    (5.683e26,    'kg'),

    # Temperatures (K)
    'surface temp sun':  (5778,        'K'),
    'surface temp earth':(288,         'K'),
    'surface temp mars': (210,         'K'),
    'core temp sun':     (1.57e7,      'K'),
    'boiling water':     (373.15,      'K'),
    'melting iron':      (1811,        'K'),
    'absolute zero':     (0,           'K'),

    # Distances (m)
    'earth moon distance': (3.844e8,   'm'),
    'earth sun distance':  (1.496e11,  'm'),
    'radius of earth':   (6.371e6,     'm'),
    'radius of sun':     (6.957e8,     'm'),
    'radius of moon':    (1.737e6,     'm'),
}


def compare_values(text: str) -> Optional[str]:
    """Handle comparison and ranking queries."""
    tl = text.lower()

    # "which is faster/heavier/more massive: X or Y"
    m = re.search(r'which is (?:faster|heavier|more massive|larger|bigger|smaller|lighter|slower)\s*[,:]?\s*(.+?)\s+or\s+(.+?)(?:\?|$)', tl)
    if m:
        a, b = m.group(1).strip(), m.group(2).strip()
        return _compare_two(a, b, tl)

    # "compare X and Y"
    m = re.search(r'compare\s+(?:the\s+)?(\w[\w\s]+?)\s+(?:of\s+)?(.+?)\s+and\s+(.+?)(?:\?|$)', tl)
    if m:
        prop = m.group(1).strip()
        a = f"{prop} of {m.group(2).strip()}"
        b = f"{prop} of {m.group(3).strip()}"
        return _compare_two(a, b, tl)

    # "rank X, Y, Z by property"
    m = re.search(r'rank\s+(?:these\s+)?(.+?)\s+by\s+(.+?)(?:\?|$)', tl)
    if m:
        items_str = m.group(1)
        prop = m.group(2).strip()
        # Split items
        items = re.split(r',\s*|\s+and\s+', items_str)
        return _rank_items(items, prop, tl)

    # "how much more X is Y than Z"
    m = re.search(r'how much (?:more|less|heavier|lighter|faster|slower)\s+(?:is\s+)?(.+?)\s+than\s+(.+?)(?:\?|$)', tl)
    if m:
        return _compare_ratio(m.group(1).strip(), m.group(2).strip(), tl)

    return None


def _lookup_value(key: str) -> Optional[tuple]:
    """Look up a comparable value by key."""
    key = key.lower().strip()
    # Direct lookup
    if key in _COMPARABLES:
        return _COMPARABLES[key]
    # Fuzzy
    for k, v in _COMPARABLES.items():
        if key in k or k in key:
            return v
    # Try knowledge layer
    try:
        from knowledge.parser import solve_knowledge
        r = solve_knowledge(f"mass of {key}") or solve_knowledge(key)
        if r:
            nums = re.findall(r'(-?[\d.]+(?:e[+-]?\d+)?)', r)
            units = re.findall(r'\[([\w/·]+)\]', r)
            if nums:
                return (float(nums[0]), units[0] if units else '')
    except Exception:
        pass
    return None


def _compare_two(a: str, b: str, context: str) -> str:
    va = _lookup_value(a)
    vb = _lookup_value(b)
    if not va or not vb:
        return None

    val_a, unit_a = va
    val_b, unit_b = vb

    def _fmt(v, u):
        if abs(v) >= 1e6 or (abs(v) < 0.01 and v != 0):
            return f"{v:.4g} {u}"
        return f"{v:g} {u}"

    faster = a.title() if val_a > val_b else b.title()
    ratio = max(val_a, val_b) / min(val_a, val_b) if min(val_a, val_b) != 0 else float('inf')
    bigger = a.title() if val_a > val_b else b.title()
    smaller = b.title() if val_a > val_b else a.title()

    return (f"{a.title()}: {_fmt(val_a, unit_a)}\n"
            f"{b.title()}: {_fmt(val_b, unit_b)}\n"
            f"  → {bigger} is {ratio:.4g}× {'larger' if 'mass' in context else 'faster' if 'speed' in context or 'fast' in context else 'larger'} than {smaller}")


def _compare_ratio(a: str, b: str, context: str) -> Optional[str]:
    va = _lookup_value(a)
    vb = _lookup_value(b)
    if not va or not vb:
        return None
    val_a, unit_a = va
    val_b, unit_b = vb
    ratio = val_a / val_b if val_b != 0 else float('inf')
    diff = val_a - val_b
    return (f"{a.title()} = {val_a:g} {unit_a}\n"
            f"{b.title()} = {val_b:g} {unit_b}\n"
            f"  Ratio:      {ratio:.6g}×\n"
            f"  Difference: {diff:g} {unit_a}")


def _rank_items(items: list, prop: str, context: str) -> str:
    results = []
    for item in items:
        item = item.strip()
        if not item:
            continue
        key = f"{prop} of {item}" if prop not in item else item
        v = _lookup_value(key)
        if v:
            results.append((item, v[0], v[1]))
        else:
            # Try element lookup for atomic properties
            try:
                from knowledge.chemistry import ELEMENTS, element_lookup
                sym = item.upper()[:2]
                if sym in ELEMENTS:
                    el = ELEMENTS[sym]
                    if 'mass' in prop or 'atomic' in prop:
                        results.append((item, el.get('mass', 0), 'u'))
                    elif 'electron' in prop:
                        results.append((item, el.get('electronegativity', 0), ''))
                    elif 'melt' in prop:
                        results.append((item, el.get('melting_point', 0), 'K'))
            except Exception:
                pass

    if not results:
        return None

    results.sort(key=lambda x: x[1], reverse=True)
    lines = [f"Ranked by {prop}:"]
    for i, (name, val, unit) in enumerate(results, 1):
        v_str = f"{val:g} {unit}".strip()
        lines.append(f"  {i}. {name.title():<12} {v_str}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 6: CONVERSION CHAINS
# "60 mph to m/s then to km/h"
# "1 light year in km, miles, and AU"
# ─────────────────────────────────────────────────────────────────────────────

def conversion_chain(text: str) -> Optional[str]:
    tl = text.lower().strip()

    # "X unit1 in unit2, unit3, and unit4"
    m = re.search(r'([\d.]+(?:e[+-]?\d+)?)\s*([\w/²³·]+)\s+(?:in|as|expressed as)\s+(.+)', tl)
    if m:
        val = float(m.group(1))
        from_unit = m.group(2)
        targets_str = m.group(3)
        # Parse target units
        targets = re.split(r',\s*|\s+and\s+|\s+then\s+', targets_str)
        targets = [t.strip().rstrip('?') for t in targets if t.strip()]
        if len(targets) >= 2:
            from math_engine.engine import convert_units
            lines = [f"{val} {from_unit}:"]
            for target in targets:
                try:
                    r = convert_units(val, from_unit, target)
                    if 'Cannot' not in r:
                        lines.append(f"  = {r.split('=')[1].strip()}")
                except Exception:
                    pass
            if len(lines) > 1:
                return "\n".join(lines)

    # "X to Y then to Z"
    m = re.search(r'([\d.]+(?:e[+-]?\d+)?)\s*([\w/²³·]+)\s+to\s+([\w/²³·]+)\s+then\s+(?:to\s+)?([\w/²³·]+)', tl)
    if m:
        val = float(m.group(1))
        u1, u2, u3 = m.group(2), m.group(3), m.group(4)
        try:
            from math_engine.engine import convert_units
            r1 = convert_units(val, u1, u2)
            if 'Cannot' not in r1:
                # Extract intermediate value
                mid_val = float(re.search(r'=\s*([\d.e+\-]+)', r1).group(1))
                r2 = convert_units(mid_val, u2, u3)
                if 'Cannot' not in r2:
                    return f"{val} {u1} → {r1.split('=')[1].strip()} → {r2.split('=')[1].strip()}"
        except Exception:
            pass

    # "how many seconds in a year / century"
    m = re.search(r'how many\s+(seconds?|minutes?|hours?|days?)\s+in\s+(?:a\s+)?(year|century|decade|month|week)', tl)
    if m:
        from_unit = m.group(2)
        to_unit = m.group(1).rstrip('s')
        multiples = {'year': 1, 'century': 100, 'decade': 10, 'month': 1/12, 'week': 1/52.18}
        years = multiples.get(from_unit, 1)
        seconds_in_year = 365.25 * 24 * 3600
        total_s = years * seconds_in_year
        to_s = {'second': 1, 'minute': 60, 'hour': 3600, 'day': 86400}
        divisor = to_s.get(to_unit, 1)
        result = total_s / divisor
        return f"{years} year{'s' if years != 1 else ''} = {result:,.0f} {m.group(1)}"

    return None


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 7: WORD PROBLEM PARSER
# ─────────────────────────────────────────────────────────────────────────────


def _compute_pH_direct(ph_str: str) -> str:
    """Direct pH computation without routing."""
    try:
        from knowledge.chemistry import compute_pH
        return compute_pH(pH=float(ph_str))
    except Exception as e:
        return f"pH = {ph_str}"

_WORD_PROBLEM_PATTERNS = [

    # Speed from distance and time
    (r'(?:travels?|moves?|goes?|covers?|drives?|flies?|runs?|walks?)\s+'
     r'(\d[\d.]*)\s*(km|m|mi|miles?|feet|ft)\s+in\s+(\d[\d.]*)\s*(hours?|h\b|minutes?|min\b|seconds?|s\b)',
     lambda m: _wp_speed(m)),

    # Time from distance and speed
    (r'(?:how long|time taken|time needed|time to travel)\s+(?:to travel\s+)?'
     r'(\d[\d.]*)\s*(km|m|mi)\s+(?:at\s+)?(\d[\d.]*)\s*(km/h|m/s|mph)',
     lambda m: _wp_time(m)),

    # Distance from speed and time
    (r'(?:how far|distance|how much distance).+?(\d[\d.]*)\s*(km/h|m/s|mph).+?(\d[\d.]*)\s*(hours?|h\b|minutes?|min\b|seconds?|s\b)',
     lambda m: _wp_distance(m)),

    # Free fall — velocity at impact
    (r'(?:object|ball|stone|rock|mass).+?(?:dropped?|falls?|thrown).+?'
     r'(\d[\d.]*)\s*(m(?:eter)?s?|ft|feet)',
     lambda m: _free_fall(m)),

    # Free fall — time
    (r'how long.+?(?:fall|drop|reach).+?(\d[\d.]*)\s*(m(?:eter)?s?|ft)',
     lambda m: _free_fall_time(m)),

    # Kinetic energy from mass and velocity
    (r'(?:kinetic energy|KE).+?(\d[\d.e+]*)\s*kg.+?(\d[\d.e+]*)\s*m/s',
     lambda m: f"kinetic energy m={m.group(1)} v={m.group(2)}"),

    # Potential energy
    (r'(?:potential energy|PE|gravitational PE).+?(\d[\d.]*)\s*kg.+?(\d[\d.]*)\s*(m|meters?)',
     lambda m: f"potential energy m={m.group(1)} h={m.group(2)} g=9.80665"),

    # Force from mass and acceleration
    (r'(?:force|F).+?(\d[\d.]*)\s*kg.+?(?:accelerat|a\s*=\s*)(\d[\d.]*)\s*m/s',
     lambda m: f"F = ma m={m.group(1)} a={m.group(2)}"),

    # Ohm's law
    (r'(?:current|I).+?(\d[\d.]*)\s*[Vv]olts?.+?(\d[\d.]*)\s*(?:ohm|Ω)',
     lambda m: f"ohm law V={m.group(1)} R_ohm={m.group(2)}"),
    (r'(\d[\d.]*)\s*[Vv]olts?.+?(\d[\d.]*)\s*[Aa]mps?.+?(?:resistance|R)',
     lambda m: f"ohm law V={m.group(1)} I_ohm={m.group(2)}"),

    # pH from concentration
    (r'(?:pH|ph|p\.h\.)\s+(?:of\s+)?(?:a\s+)?(\d[\d.e+-]*)\s*[mM](?:olar)?',
     lambda m: f"pH of {m.group(1)} M solution"),

    # Concentration from pH
    (r'(?:hydrogen ion|H\+)\s+concentration.+?pH\s*=?\s*(\d[\d.]*)',
     lambda m: f"pH = {m.group(1)}"),

    # Gas law
    (r'(?:pressure|volume|temperature).+?(\d[\d.]*)\s*(?:mol|moles?).+?(\d[\d.]*)\s*[Kk]',
     lambda m: f"ideal gas n={m.group(1)} T={m.group(2)}"),

    # Capacitance from energy and voltage
    (r'capacitor.+?(\d[\d.]*)\s*[Jj](?:oules?)?.+?(\d[\d.]*)\s*[Vv]',
     lambda m: f"capacitance energy E={m.group(1)} V={m.group(2)}"),

    # Compound interest
    (r'(\d[\d,]*(?:\.\d+)?)\s*(?:dollars?|\$).+?(\d[\d.]*)\s*%.+?(\d[\d.]*)\s*years?',
     lambda m: f"compound interest on {m.group(1).replace(',','')} at {m.group(2)}% compounded 12 times for {m.group(3)} years"),

    # Molar mass
    (r'(?:molecular weight|molar mass|formula weight)\s+(?:of\s+)?([A-Z][a-zA-Z0-9()]+)',
     lambda m: f"molar mass of {m.group(1)}"),

    # Pendulum
    (r'pendulum.+?(?:length|L)\s*(?:=\s*|of\s+)?(\d[\d.]*)\s*m',
     lambda m: _pendulum(m)),

    # Projectile — max height
    (r'(?:projectile|ball|object).+?(?:thrown|launched|fired).+?(\d[\d.]*)\s*m/s.+?(?:vertical|upward|up)',
     lambda m: _projectile_max_height(m)),

    # Circular motion — centripetal force
    (r'(?:centripetal|circular).+?(\d[\d.]*)\s*kg.+?(\d[\d.]*)\s*m/s.+?radius\s*(\d[\d.]*)',
     lambda m: f"centripetal m={m.group(1)} v={m.group(2)} r={m.group(3)}"),

    # de Broglie
    (r'wavelength.+?(?:electron|particle|mass\s+(\d[\d.e+-]*)\s*kg).+?(\d[\d.e+-]*)\s*m/s',
     lambda m: f"de broglie m={m.group(1) or '9.109e-31'} v={m.group(2)}"),
]


def _wp_speed(m) -> str:
    dist = float(m.group(1))
    dist_unit = m.group(2).rstrip('s')
    time_val = float(m.group(3))
    time_unit = m.group(4).rstrip('s').lower()
    dist_m = dist * _UNIT_SI.get(dist_unit, 1)
    time_s = time_val * _UNIT_SI.get(time_unit, 1)
    v_ms = dist_m / time_s
    v_kmh = v_ms * 3.6
    return (f"Distance = {dist} {dist_unit},  Time = {time_val} {time_unit}\n"
            f"Average speed = {dist}/{time_val} = {dist/time_val:.4g} {dist_unit}/{time_unit[0]}\n"
            f"             = {v_ms:.4g} m/s  ({v_kmh:.4g} km/h)")


def _wp_time(m) -> str:
    dist = float(m.group(1))
    dist_unit = m.group(2)
    speed = float(m.group(3))
    speed_unit = m.group(4)
    dist_m = dist * _UNIT_SI.get(dist_unit, 1)
    speed_ms = speed * _UNIT_SI.get(speed_unit, 1)
    t = dist_m / speed_ms
    if t >= 3600:
        return f"Time = {dist} {dist_unit} ÷ {speed} {speed_unit} = {t/3600:.4g} h  ({t:.4g} s)"
    if t >= 60:
        return f"Time = {dist} {dist_unit} ÷ {speed} {speed_unit} = {t/60:.4g} min  ({t:.4g} s)"
    return f"Time = {dist} {dist_unit} ÷ {speed} {speed_unit} = {t:.4g} s"


def _wp_distance(m) -> str:
    speed = float(m.group(1))
    speed_unit = m.group(2)
    time_val = float(m.group(3))
    time_unit = m.group(4).rstrip('s').lower()
    speed_ms = speed * _UNIT_SI.get(speed_unit, 1)
    time_s = time_val * _UNIT_SI.get(time_unit, 1)
    d = speed_ms * time_s
    d_km = d / 1000
    return (f"Distance = {speed} {speed_unit} × {time_val} {time_unit}\n"
            f"         = {d:.4g} m  ({d_km:.4g} km)")


def _projectile_max_height(m) -> str:
    v0 = float(m.group(1))
    g = 9.80665
    h_max = v0**2 / (2*g)
    t_up = v0 / g
    return (f"Initial velocity = {v0} m/s (vertical)\n"
            f"Max height = v₀²/2g = {v0}²/(2×{g:.4g}) = {h_max:.4g} m\n"
            f"Time to reach peak = {t_up:.4g} s")


def parse_word_problem(text: str) -> Optional[str]:
    """Try to solve a natural language word problem."""
    tl = text.lower().strip()
    for pattern, handler in _WORD_PROBLEM_PATTERNS:
        m = re.search(pattern, tl)
        if m:
            try:
                result = handler(m)
                if result:
                    # If result is a MLang query string, route it
                    if not any(c in result for c in ['\n', '=']):
                        return _route_to_engine(result)
                    return result
            except Exception:
                pass
    return None


def _route_to_engine(query: str) -> Optional[str]:
    """Route a canonical query string to math or knowledge engine."""
    try:
        from math_engine.parser import solve_math
        r = solve_math(query)
        if r: return r
    except Exception:
        pass
    try:
        from knowledge.parser import solve_knowledge
        r = solve_knowledge(query)
        if r: return r
    except Exception:
        pass
    return None


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 8: ERROR MESSAGES THAT TEACH
# ─────────────────────────────────────────────────────────────────────────────

_TEACH_SUGGESTIONS = {
    r'\bintegrat': (
        "I can integrate mathematical expressions. Try:\n"
        "  integrate sin(x) from 0 to pi\n"
        "  integrate x^2 dx\n"
        "  ∫ e^x dx"
    ),
    r'\bdifferentiat|derivative': (
        "I can differentiate expressions. Try:\n"
        "  d/dx(x^3 + 2x)\n"
        "  differentiate sin(x)*cos(x) with respect to x\n"
        "  second derivative of ln(x)"
    ),
    r'\bsolve': (
        "I can solve equations and systems. Try:\n"
        "  solve x^2 - 5x + 6 = 0\n"
        "  solve 2x + y = 5 and x - y = 1\n"
        "  solve sin(x) = 0.5"
    ),
    r'\bboiling|melting|freezing\b': (
        "Boiling/melting point of what? Try:\n"
        "  boiling point of water\n"
        "  element gold\n"
        "  element 26 (for iron)"
    ),
    r'\bpH\b': (
        "pH calculations need a concentration or value. Try:\n"
        "  pH of 0.001 M solution\n"
        "  pH = 4.5\n"
        "  [H+] = 3.16e-5"
    ),
    r'\bgas\b': (
        "Gas law calculations need P, V, n, or T. Try:\n"
        "  ideal gas n=2 T=300 V=0.05\n"
        "  ideal gas 1 mol at 273K in 22.4 L\n"
        "  P1=101325 V1=1 T1=300 T2=600 (combined gas law)"
    ),
    r'\belement\b': (
        "Element lookup needs a name, symbol, or number. Try:\n"
        "  element gold\n"
        "  element Au\n"
        "  element 79"
    ),
    r'\bmolar mass|molecular weight': (
        "Molar mass needs a chemical formula. Try:\n"
        "  molar mass of H2O\n"
        "  molar mass of C6H12O6\n"
        "  molar mass of H2SO4"
    ),
    r'\bbalance\b': (
        "Equation balancing needs reactants and products. Try:\n"
        "  balance H2 + O2 -> H2O\n"
        "  balance Fe + O2 -> Fe2O3\n"
        "  balance C3H8 + O2 -> CO2 + H2O"
    ),
    r'\bconvert\b': (
        "Unit conversion needs a value and units. Try:\n"
        "  convert 100 km/h to m/s\n"
        "  convert 72 fahrenheit to celsius\n"
        "  60 mph to m/s then to km/h"
    ),
    r'\bprime\b': (
        "Prime number queries. Try:\n"
        "  is 104729 prime\n"
        "  prime factorization of 360\n"
        "  primes between 100 and 150"
    ),
    r'\bmatrix\b': (
        "Matrix operations need a matrix in [[row],[row]] form. Try:\n"
        "  determinant of [[1,2],[3,4]]\n"
        "  eigenvalues of [[2,1],[1,2]]\n"
        "  inverse of [[1,2],[3,4]]"
    ),
    r'\bstatistic|average|mean\b': (
        "Statistics need a list of numbers. Try:\n"
        "  mean of 2 4 6 8 10\n"
        "  standard deviation of 1 2 3 4 5\n"
        "  describe 10 20 30 40 50"
    ),
}


def helpful_error(text: str) -> str:
    """Generate a helpful error message with examples."""
    tl = text.lower()
    for pattern, suggestion in _TEACH_SUGGESTIONS.items():
        if re.search(pattern, tl, re.I):
            return f"I need more detail. {suggestion}"

    # Generic helpful response
    return (
        "I didn't understand that query. MLang can handle:\n"
        "  Math:      solve x^2=4  |  integrate sin(x) dx  |  d/dx(x^3)\n"
        "  Physics:   F = ma m=10 a=5  |  escape velocity of Earth\n"
        "  Chemistry: balance H2 + O2 -> H2O  |  molar mass of H2SO4\n"
        "  Units:     convert 100 km/h to m/s\n"
        "  Elements:  element gold  |  element 79\n"
        "  Geography: distance from London to Paris  |  country Japan"
    )


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 9: ANSWER FORMATTING INTELLIGENCE
# ─────────────────────────────────────────────────────────────────────────────

def format_answer(query: str, raw_result: str) -> str:
    """Apply context-aware formatting to a raw result."""
    if not raw_result:
        return raw_result

    q = query.lower()
    r = raw_result.strip()

    # Multi-step: already has newlines — just clean up
    if '\n' in r and len(r.split('\n')) >= 3:
        return r

    # Formula solve: clean up sympy variable names
    r = _clean_formula_output(r)

    # Pure number result with units: bold the key number
    # (terminal-friendly, no markdown)
    if re.match(r'^[\w\s]+\s*=\s*[\d.e+\-]+', r):
        return r  # already clean

    return r


def _clean_formula_output(r: str) -> str:
    """Clean up sympy/formula output for readability."""
    # "Formula: E_rest = m * c**2" → "E = m × c²"
    r = r.replace('**2', '²').replace('**3', '³').replace('**', '^')
    r = r.replace('*', '×').replace('sqrt(', '√(')
    r = r.replace('_rest', '').replace('_proper', '').replace('_observed', '')
    r = r.replace('_ohm', '').replace('_cap', '').replace('_elec', '')
    return r


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 10: SHORTHAND SYMBOLS
# ─────────────────────────────────────────────────────────────────────────────

_SHORTHAND_MAP = [
    # Physics shorthands
    (r'^∆v\s*=\s*\?',          'tsiolkovsky delta-v'),
    (r'^Δv\s*=\s*\?',          'tsiolkovsky delta-v'),
    (r'^E_k\s*=',              'kinetic energy '),
    (r'^KE\s*=',               'kinetic energy '),
    (r'^PE\s*=',               'potential energy '),
    (r'^E_p\s*=',              'potential energy '),
    (r'^λ\s*=\s*h/mv',         'de broglie wavelength '),
    (r'^λ\s*=',                'wavelength '),
    (r'^v\s*=\s*u\s*\+\s*at',  'kinematics v = u + at '),
    (r'^s\s*=\s*ut',           'kinematics s = ut + ½at² '),
    (r'^v²\s*=\s*u²',          'kinematics v² = u² + 2as '),
    (r'^F\s*=\s*ma',           'newton_second law '),
    (r'^F\s*=\s*kq',           'coulomb law '),
    (r'^E\s*=\s*mc²',          'mass energy equivalence '),
    (r'^E\s*=\s*hf',           'photon energy '),
    (r'^T\s*=\s*2π',           'pendulum period '),
    (r'^PV\s*=\s*nRT',         'ideal gas law '),
    (r'^η\s*=',                'carnot efficiency '),
    (r'^pH\s*=',               'ph calculation '),
    (r'^pKa\s+',               'henderson hasselbalch pKa '),

    # Math shorthands
    (r'^∫',                    'integrate '),
    (r'^∂/∂',                  'partial derivative '),
    (r'^Σ',                    'sum '),
    (r'^lim\s*[_{]',           'limit '),
]


def expand_shorthand(text: str) -> Optional[str]:
    """Expand shorthand notation to canonical query."""
    t = text.strip()
    for pattern, expansion in _SHORTHAND_MAP:
        if re.match(pattern, t, re.I):
            # Append the rest of the query after the shorthand prefix
            suffix = re.sub(pattern, '', t, flags=re.I).strip()
            return (expansion + suffix).strip()
    return None


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 11: EXPLAIN MODE
# ─────────────────────────────────────────────────────────────────────────────

_EXPLANATIONS = {
    'carnot': """Carnot Efficiency — the maximum possible efficiency of any heat engine.

Formula:  η = 1 − Tc/Th

Where:
  Tc = temperature of cold reservoir (K)
  Th = temperature of hot reservoir (K)

Derivation: From the Second Law of Thermodynamics, no engine can be more
efficient than a reversible (Carnot) engine operating between the same temperatures.
The efficiency represents the fraction of heat converted to useful work.

Key insight: Even a perfect engine can't reach 100% efficiency unless Tc = 0 K
(absolute zero), which is unattainable.

Example: Power plant with steam at 600K exhausting at 300K
  η = 1 − 300/600 = 0.5  →  50% maximum efficiency
  (Real plants achieve ~35–45% due to irreversibilities)""",

    'escape velocity': """Escape Velocity — minimum speed to escape a body's gravity.

Formula:  v_e = √(2GM/r)

Derivation: Set kinetic energy equal to gravitational potential energy:
  ½mv² = GMm/r
  v² = 2GM/r
  v = √(2GM/r)

Where:
  G = 6.674 × 10⁻¹¹ N·m²/kg²  (gravitational constant)
  M = mass of the body (kg)
  r = distance from center (m)

Values:
  Earth:   11.2 km/s
  Moon:    2.38 km/s
  Mars:    5.03 km/s
  Sun:     617.5 km/s

Note: This is the minimum speed at the surface. In practice, rockets don't
need to reach this speed instantly — they can burn fuel continuously.""",

    'e=mc2': """Mass-Energy Equivalence (Einstein, 1905)

Formula:  E = mc²

Where:
  E = energy (J)
  m = rest mass (kg)
  c = 299,792,458 m/s (speed of light in vacuum)

Meaning: Mass and energy are two forms of the same thing. A tiny mass
corresponds to an enormous amount of energy (because c² ≈ 9×10¹⁶).

1 kg of mass → 9 × 10¹⁶ J  (energy released in fission/fusion)
1 gram →       9 × 10¹³ J  (~equivalent to 21 kilotons of TNT)

Applications: Nuclear reactors, atomic bombs, particle accelerators,
PET scanners (positron annihilation), stellar energy production.""",

    'newton second law': """Newton's Second Law of Motion

Formula:  F = ma

Where:
  F = net force (N = kg·m/s²)
  m = mass (kg)
  a = acceleration (m/s²)

Meaning: The acceleration of an object is proportional to the net force
applied to it and inversely proportional to its mass.

More precisely: F = dp/dt (rate of change of momentum)
For constant mass: F = m(dv/dt) = ma

Rearrangements:
  a = F/m  (find acceleration from force and mass)
  m = F/a  (find mass from force and acceleration)""",

    'ideal gas': """Ideal Gas Law

Formula:  PV = nRT

Where:
  P = pressure (Pa)
  V = volume (m³)
  n = amount of substance (mol)
  R = 8.314 J/(mol·K) — universal gas constant
  T = temperature (K)

Assumptions: gas molecules have no volume, no intermolecular forces,
elastic collisions. Real gases deviate at high pressure or low temperature.

Combines:
  Boyle's Law:   PV = const  (at constant T, n)
  Charles' Law:  V/T = const (at constant P, n)
  Gay-Lussac:    P/T = const (at constant V, n)
  Avogadro:      V/n = const (at constant P, T)

For real gases, use Van der Waals: (P + a/V²)(V − b) = nRT""",

    'de broglie': """de Broglie Wavelength (1924)

Formula:  λ = h/(mv)

Where:
  λ = wavelength (m)
  h = 6.626 × 10⁻³⁴ J·s  (Planck's constant)
  m = mass (kg)
  v = velocity (m/s)

Meaning: All matter has wave-like properties. For macroscopic objects,
the wavelength is negligible. For electrons and subatomic particles, it
is measurable and has real consequences.

Electron at 1% of c:  λ ≈ 2.4 × 10⁻¹⁰ m  (comparable to atomic spacing)
Tennis ball at 100 mph: λ ≈ 10⁻³⁴ m  (immeasurably small)

This was the foundation for quantum mechanics and electron microscopy.""",

    'tsiolkovsky': """Tsiolkovsky Rocket Equation (1903)

Formula:  Δv = Isp × g₀ × ln(m₀/mf)

Where:
  Δv  = change in velocity (m/s)
  Isp = specific impulse (s) — engine efficiency
  g₀  = 9.80665 m/s²
  m₀  = initial mass (with propellant)
  mf  = final mass (without propellant)

The mass ratio m₀/mf is the key number. Higher = more delta-v, but you
need exponentially more fuel for linear Δv gains. This is the "tyranny
of the rocket equation."

Isp values:
  Kerosene/oxygen: ~350 s  (Falcon 9, Saturn V)
  Hydrogen/oxygen: ~450 s  (Space Shuttle main engines)
  Ion thruster:    ~3000 s (Dawn, Hayabusa)

Example: Falcon 9 first stage
  Isp ≈ 311s (sea level), mass ratio ≈ 20
  Δv ≈ 311 × 9.8 × ln(20) ≈ 9,153 m/s""",

    'planck': """Planck's Constant

Value:  h = 6.62607015 × 10⁻³⁴ J·s  (exact, by definition since 2019)
        ℏ = h/2π = 1.054571817 × 10⁻³⁴ J·s  (reduced Planck constant)

Meaning: The fundamental quantum of action. Sets the scale at which
quantum effects become important.

Appears in:
  E = hf              (photon energy)
  λ = h/mv            (de Broglie wavelength)
  ΔxΔp ≥ ℏ/2         (Heisenberg uncertainty)
  L = nℏ             (quantized angular momentum)

The ratio h/kB = 4.8×10⁻¹¹ K·s connects quantum and thermal physics.
The ratio h/e = 4.1×10⁻¹⁵ V·s is the magnetic flux quantum.""",

    'heisenberg': """Heisenberg Uncertainty Principle

Formula:  Δx · Δp ≥ ℏ/2
Also:     ΔE · Δt ≥ ℏ/2

Where:
  Δx = uncertainty in position (m)
  Δp = uncertainty in momentum (kg·m/s)
  ΔE = uncertainty in energy (J)
  Δt = uncertainty in time (s)
  ℏ  = 1.055 × 10⁻³⁴ J·s

Meaning: Not a limitation of measurement instruments — a fundamental
property of nature. A particle cannot simultaneously have a precisely
defined position AND momentum.

This is NOT because measuring disturbs the system (a common misconception).
It arises from the wave nature of matter: localization requires a
superposition of momenta.

Consequence: Electrons in atoms cannot collapse into the nucleus — doing so
would require infinite momentum uncertainty → infinite kinetic energy.""",

    'fourier': """Fourier Transform

Forward:  F(ω) = ∫_{-∞}^{∞} f(t) e^{-iωt} dt
Inverse:  f(t) = (1/2π) ∫_{-∞}^{∞} F(ω) e^{iωt} dω

Meaning: Decomposes any signal into a sum of sine waves.
Each frequency component has an amplitude |F(ω)| and phase arg(F(ω)).

Discrete version (DFT): X[k] = Σ x[n] e^{-2πi·kn/N}
Fast version (FFT): O(N log N) instead of O(N²)

Applications: Audio compression (MP3), image compression (JPEG),
MRI imaging, solving PDEs, signal filtering, spectroscopy.""",
}

_EXPLAIN_ALIASES = {
    'carnot efficiency': 'carnot', 'carnot engine': 'carnot',
    'escape velocity': 'escape velocity', 'escape speed': 'escape velocity',
    'mass energy': 'e=mc2', 'e=mc2': 'e=mc2', 'e = mc2': 'e=mc2',
    'einstein': 'e=mc2', 'mass-energy': 'e=mc2',
    'newton second': 'newton second law', 'f = ma': 'newton second law',
    'newtons second law': 'newton second law',
    'ideal gas': 'ideal gas', 'ideal gas law': 'ideal gas',
    'de broglie': 'de broglie', 'debroglie': 'de broglie',
    'wave particle': 'de broglie',
    'tsiolkovsky': 'tsiolkovsky', 'rocket equation': 'tsiolkovsky',
    'planck': 'planck', 'planck constant': 'planck',
    'heisenberg': 'heisenberg', 'uncertainty principle': 'heisenberg',
    'fourier': 'fourier', 'fourier transform': 'fourier',
}


def explain(text: str) -> Optional[str]:
    """Provide explanation/derivation for a concept."""
    tl = text.lower().strip()

    # Strip "explain" prefix
    for prefix in ['explain ', 'why is ', 'what is ', 'how does ', 'describe ',
                   'tell me about ', 'derive ', 'derivation of ', 'what does ', 'how do ']:
        if tl.startswith(prefix):
            tl = tl[len(prefix):].strip()
            break

    # Try to match to explanation
    for alias, key in sorted(_EXPLAIN_ALIASES.items(), key=lambda x: -len(x[0])):
        if alias in tl:
            return _EXPLANATIONS.get(key)

    return None


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 12: BATCH MODE
# "calculate: molar mass H2O, CO2, NaCl"
# "element info: Fe, Cu, Au"
# ─────────────────────────────────────────────────────────────────────────────

def batch_query(text: str) -> Optional[str]:
    """Handle batch queries: 'calculate: X, Y, Z'."""
    t = text.strip()
    tl = t.lower()

    # Pattern: "verb: item1, item2, item3"
    m = re.match(r'^(calculate|compute|find|show|get|list|convert|what is|give me|element info)\s*[:\-]\s*(.+)', tl, re.I)
    if not m:
        # "X of: a, b, c" or "element info: X, Y"
        m = re.match(r'^(.+?)\s+(?:info|of|for)?\s*[:\-]\s*(.+)', tl, re.I)

    if not m:
        return None

    operation = m.group(1).strip()
    items_str = m.group(2)

    # Split items on comma or "and"
    items = re.split(r',\s*|\s+and\s+', items_str)
    items = [i.strip() for i in items if i.strip()]

    if len(items) < 2:
        return None

    # Map operation to query prefix
    _op_map = {
        'element info': 'element', 'element': 'element',
        'molar mass': 'molar mass of', 'molecular weight': 'molar mass of',
        'calculate': '', 'compute': '', 'find': '',
        'show': '', 'get': '', 'list': '', 'give me': '', 'what is': '',
    }
    op_prefix = _op_map.get(operation, operation)

    results = []
    for item in items:
        query = f"{op_prefix} {item}".strip() if op_prefix else item

        result = _route_to_engine(query)
        if result is None and op_prefix != operation:
            result = _route_to_engine(f"{operation} {item}")
        if result is None:
            result = _route_to_engine(item)
        if result is None:
            result = "(not found)"

        # Take only first line for batch display
        first_line = result.split('\n')[0] if result else "(not found)"
        # Clean up prefix like "molar mass of X ="
        first_line = re.sub(r'^(?:Molar mass|Element|Formula|Balance[d]?|Compound)\s+\w+\s*[=:]\s*', '', first_line, flags=re.I)
        results.append(f"  {item.upper() if len(item) <= 4 else item.title():<18} {first_line}")

    return f"Batch results:\n" + "\n".join(results)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 3: VARIABLE PERSISTENCE (enhanced)
# ─────────────────────────────────────────────────────────────────────────────

_VAR_PATTERNS = [
    # "let x = 5"
    r'^let\s+([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.+)',
    # "set mass = 10 kg"
    r'^set\s+([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.+)',
    # "define m = 9.1e-31"
    r'^(?:define|assign)\s+([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.+)',
    # "x = 5" (bare assignment, avoid matching equations)
    r'^([A-Za-z][A-Za-z0-9_]*)\s*:=\s*(.+)',
]


def handle_assignment(text: str) -> Optional[str]:
    """Parse variable assignments and store them."""
    t = text.strip()
    for pattern in _VAR_PATTERNS:
        m = re.match(pattern, t, re.I)
        if m:
            name = m.group(1)
            val_str = m.group(2).strip()
            # Try to evaluate the value
            try:
                # Try numeric
                val = float(val_str.split()[0])
                unit = val_str.split()[1] if len(val_str.split()) > 1 else ''
                _ctx.set(name, val)
                return f"{name} = {val:g}{' ' + unit if unit else ''}"
            except Exception:
                # Store as string
                _ctx.set(name, val_str)
                return f"{name} = {val_str}"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PHASE 3 ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────


def _canonicalize_injected(text: str) -> str:
    import re
    t = text

    # 'kinetic energy of X moving at Y'
    m = re.search(r'kinetic energy of ([-\d.e+]+)\s+(?:moving at|at velocity|at)\s+([-\d.e+]+)', t, re.I)
    if m:
        return f'kinetic energy m={m.group(1)} v={m.group(2)}'

    # 'potential energy NUMBER NUMBER g=...' (after var injection)
    m = re.search(r'potential energy\s+([-\d.e+]+)\s+([-\d.e+]+)(?:\s+g=([\d.]+))?', t, re.I)
    if m:
        g = m.group(3) or '9.80665'
        return f'potential energy m={m.group(1)} h={m.group(2)} g={g}'

    # 'de broglie of X moving at Y'
    m = re.search(r'(?:de broglie|wavelength) of ([-\d.e+]+)\s+(?:moving at|at)\s+([-\d.e+]+)', t, re.I)
    if m:
        return f'de broglie m={m.group(1)} v={m.group(2)}'

    return t


def solve_phase3(text: str) -> Optional[str]:
    """
    Main Phase 3 router.
    Tries all 12 features in priority order.
    Returns result string or None if not handled.
    """
    t = text.strip()
    if not t:
        return None

    # 1. Variable assignment
    r = handle_assignment(t)
    if r:
        return r

    # 2. Inject stored variables into query
    t_resolved = _ctx.inject_vars(t)
    t_resolved = _ctx.resolve_references(t_resolved)

    # 3. Explain mode (check before math — "explain" prefix)
    if re.match(r'^(?:explain|why is|how does|derive|derivation|tell me about)\s+', t_resolved, re.I):
        r = explain(t_resolved)
        if r:
            _ctx.record(t, r)
            return r

    # 4. Batch mode
    if re.search(r'[:\-]\s*.+[,&]', t_resolved):
        r = batch_query(t_resolved)
        if r:
            _ctx.record(t, r)
            return r

    # 5. Shorthand expansion
    expanded = expand_shorthand(t_resolved)
    if expanded and expanded != t_resolved:
        r = _route_to_engine(expanded)
        if r:
            _ctx.record(t, format_answer(t, r))
            return format_answer(t, r)

    # 6. Unit-aware expression
    r = eval_unit_expression(t_resolved)
    if r:
        _ctx.record(t, r)
        return r

    # 7. Conversion chain
    r = conversion_chain(t_resolved)
    if r:
        _ctx.record(t, r)
        return r

    # 8. Comparison/ranking
    r = compare_values(t_resolved)
    if r:
        _ctx.record(t, r)
        return r

    # 8b. Post-injection canonicalization
    # Rewrite patterns that result from variable injection
    t_resolved = _canonicalize_injected(t_resolved)

    # 9. Word problem parser
    r = parse_word_problem(t_resolved)
    if r:
        _ctx.record(t, format_answer(t, r))
        return format_answer(t, r)

    # 10. Intent classifier — remap loose phrasing
    canonical = classify_intent(t_resolved)
    if canonical and canonical != t_resolved:
        r = _route_to_engine(canonical)
        if r:
            _ctx.record(t, format_answer(t, r))
            return format_answer(t, r)
        # canonical might itself be a direct result
        if len(canonical) > 20:
            _ctx.record(t, canonical)
            return canonical

    # 11. Try engines directly with resolved text
    if t_resolved != t:
        r = _route_to_engine(t_resolved)
        if r:
            _ctx.record(t, format_answer(t, r))
            return format_answer(t, r)

    return None  # Let Phase 1/2 handle it, or return helpful_error

# ═════════════════════════════════════════════════════════════════════════════
# PHASE 3 PATCH — Fix missing features
# ═════════════════════════════════════════════════════════════════════════════

import math as _math_mod

# ── 1. Extended INTENT patterns ───────────────────────────────────────────────

_EXTRA_INTENT_PATTERNS = [
    # Boiling/melting point of water/element (lowercase substance)
    (r'(?:boiling|melting|freezing|vaporization)\s+point\s+(?:of\s+)?(\w+)',
     lambda m, t: f'element {m.group(1)}'),

    # "what is the X" → canonical
    (r"what['\s]*s?\s+the\s+(.+)",
     lambda m, t: m.group(1)),

    # kinetic energy with variable names after context injection
    (r'kinetic energy\s+(?:of\s+)?m=([^\s]+)\s+v=([^\s]+)',
     lambda m, t: f'kinetic_energy m={m.group(1)} v={m.group(2)}'),

    # "rank elements by X: A B C D"
    (r'rank\s+elements?\s+by\s+(\w[\w\s]+?):\s*([A-Z][a-zA-Z,\s]+)',
     lambda m, t: None),  # handled separately

    # de Broglie shorthand: "lambda = h/mv m=X v=Y"
    (r'lambda\s*=\s*h\s*/\s*m\s*v?\s+m=([^\s]+)\s+v=([^\s]+)',
     lambda m, t: f'de broglie m={m.group(1)} v={m.group(2)}'),

    # Pendulum: "T = 2pi*sqrt(L/g) L=X"
    (r'T\s*=\s*2\s*pi\s*\*?\s*sqrt\s*\(\s*L\s*/\s*g\s*\)\s*L\s*=\s*([\d.]+)',
     lambda m, t: f'pendulum length {m.group(1)}'),

    # Generic formula shorthand: "E_k = ½mv² m=X v=Y"
    (r'E_?k\s*=\s*[½0.5]+\s*m\s*v\s*[²2]\s+m=([^\s]+)\s+v=([^\s]+)',
     lambda m, t: f'kinetic energy m={m.group(1)} v={m.group(2)}'),

    # "compare X and Y" for planets/bodies
    (r'compare\s+(?:the\s+)?mass\s+(?:of\s+)?(\w+)\s+and\s+(\w+)',
     lambda m, t: f'mass comparison {m.group(1)} {m.group(2)}'),

    # "X times more massive than Y"
    (r'how\s+much\s+more\s+massive\s+is\s+(\w+)\s+than\s+(\w+)',
     lambda m, t: f'compare mass {m.group(1)} {m.group(2)}'),
]

# Extend the main list
_INTENT_PATTERNS.extend(_EXTRA_INTENT_PATTERNS)


# ── 2. Element boiling/melting from knowledge layer ───────────────────────────

def _boiling_point(substance: str) -> Optional[str]:
    """Return boiling/melting point of a substance."""
    s = substance.lower().strip()
    # Special cases
    _bp = {
        'water': ('Water (H₂O)', 373.15, 100.0, 212.0),
        'h2o':   ('Water (H₂O)', 373.15, 100.0, 212.0),
        'nitrogen': ('Nitrogen (N₂)', 77.36, -195.79, -320.42),
        'oxygen':   ('Oxygen (O₂)', 90.19, -182.96, -297.33),
        'hydrogen': ('Hydrogen (H₂)', 20.27, -252.88, -423.18),
        'ethanol':  ('Ethanol (C₂H₅OH)', 351.44, 78.29, 172.92),
        'alcohol':  ('Ethanol (C₂H₅OH)', 351.44, 78.29, 172.92),
        'mercury':  ('Mercury (Hg)', 629.88, 356.73, 674.11),
        'iron':     ('Iron (Fe)', 3134, 2861, 5182),
        'gold':     ('Gold (Au)', 3243, 2970, 5378),
        'silver':   ('Silver (Ag)', 2435, 2162, 3924),
        'copper':   ('Copper (Cu)', 2835, 2562, 4644),
        'aluminum': ('Aluminum (Al)', 2792, 2519, 4566),
        'lead':     ('Lead (Pb)', 2022, 1749, 3180),
        'tin':      ('Tin (Sn)', 2875, 2602, 4716),
    }
    if s in _bp:
        name, bp_k, bp_c, bp_f = _bp[s]
        return (f"Boiling point of {name}:\n"
                f"  {bp_k:.2f} K  |  {bp_c:.2f} °C  |  {bp_f:.2f} °F")
    # Try element lookup
    try:
        from knowledge.chemistry import element_lookup, ELEMENTS
        # Find by name
        for sym, el in ELEMENTS.items():
            if el.get('name', '').lower() == s:
                bp = el.get('boiling_point')
                mp = el.get('melting_point')
                lines = [f"{el['name']} ({sym}):"]
                if mp:
                    lines.append(f"  Melting point: {mp:.2f} K  ({mp-273.15:.2f} °C)")
                if bp:
                    lines.append(f"  Boiling point: {bp:.2f} K  ({bp-273.15:.2f} °C)")
                return '\n'.join(lines) if len(lines) > 1 else None
    except Exception:
        pass
    return None


# ── 3. Light-year and multi-unit conversion ───────────────────────────────────

_LIGHT_YEAR_M = 9.4607304725808e15
_AU_M = 1.495978707e11
_PARSEC_M = 3.085677581e16

def _conversion_chain_extended(text: str) -> Optional[str]:
    """Extended conversion: light year, parsec, AU multi-conversions."""
    tl = text.lower().strip()

    # "express 1 light year in km and AU" or similar
    m = re.search(r'([\d.]+(?:e[+-]?\d+)?)\s*(light.?year|ly|parsec|pc|au)\s+in\s+(.+)', tl)
    if m:
        val = float(m.group(1))
        unit = m.group(2).replace('-', '').replace(' ', '')
        targets = re.split(r',\s*|\s+and\s+', m.group(3).rstrip('?'))
        
        # Convert to meters first
        _to_m = {'lightyear': _LIGHT_YEAR_M, 'ly': _LIGHT_YEAR_M,
                 'parsec': _PARSEC_M, 'pc': _PARSEC_M, 'au': _AU_M}
        base_key = unit.rstrip('s')
        base_m = val * _to_m.get(base_key, 1)
        
        _from_m = {
            'km': 1e-3, 'kilometer': 1e-3, 'kilometers': 1e-3,
            'mile': 1/1609.344, 'miles': 1/1609.344, 'mi': 1/1609.344,
            'au': 1/_AU_M, 'astronomical unit': 1/_AU_M,
            'ly': 1/_LIGHT_YEAR_M, 'light year': 1/_LIGHT_YEAR_M,
            'parsec': 1/_PARSEC_M, 'pc': 1/_PARSEC_M,
            'm': 1, 'meter': 1, 'meters': 1,
        }
        
        unit_display = {'lightyear': 'light year', 'ly': 'light year',
                        'parsec': 'parsec', 'pc': 'parsec', 'au': 'AU'}
        lines = [f"{val} {unit_display.get(base_key, unit)}:"]
        for target in targets:
            t2 = target.strip().rstrip('?')
            factor = _from_m.get(t2)
            if factor is None:
                # try plural match
                for k, f in _from_m.items():
                    if t2.startswith(k) or k.startswith(t2):
                        factor = f; break
            if factor is not None:
                converted = base_m * factor
                lines.append(f"  = {converted:,.3g} {t2}")
        if len(lines) > 1:
            return '\n'.join(lines)

    # "how many seconds in a decade/century" (catch-all)
    m = re.search(r'how many\s+([\w]+)\s+in\s+(?:a\s+)?([\w]+)', tl)
    if m:
        unit_to = m.group(1).rstrip('s')
        unit_from = m.group(2).rstrip('s')
        _seconds = {
            'second': 1, 'minute': 60, 'hour': 3600, 'day': 86400,
            'week': 604800, 'month': 2629800, 'year': 31557600,
            'decade': 315576000, 'century': 3155760000
        }
        if unit_from in _seconds and unit_to in _seconds:
            ratio = _seconds[unit_from] / _seconds[unit_to]
            return f"1 {unit_from} = {ratio:,.0f} {m.group(1)}"

    return None


# ── 4. Shorthand formula expansion ───────────────────────────────────────────

_SHORTHAND_EXTRA = [
    # "lambda = h/mv m=X v=Y"
    (r'lambda\s*=\s*h\s*/\s*(?:m\s*[*·]?\s*v|mv)\s+m=([^\s]+)\s+v=([^\s]+)',
     lambda m: f'de broglie m={m.group(1)} v={m.group(2)}'),

    # "T = 2pi*sqrt(L/g)" pendulum
    (r'T\s*=\s*2\s*[*·]?\s*pi\s*[*·]?\s*sqrt\s*\(\s*L\s*/\s*g\s*\)\s+L=([^\s]+)',
     lambda m: f'pendulum length={m.group(1)}'),

    # "E_k = ½mv²" or "KE = 0.5*m*v^2"
    (r'(?:E_?k|KE)\s*=\s*(?:½|0\.5|1/2)\s*\*?\s*m\s*\*?\s*v\s*[²\^2]+\s+m=([^\s]+)\s+v=([^\s]+)',
     lambda m: f'kinetic energy m={m.group(1)} v={m.group(2)}'),

    # "p = mv m=X v=Y" momentum shorthand
    (r'p\s*=\s*m\s*[*·]?\s*v\s+m=([^\s]+)\s+v=([^\s]+)',
     lambda m: f'momentum m={m.group(1)} v={m.group(2)}'),

    # "F = qE q=X E=Y" electric force
    (r'F\s*=\s*q\s*[*·]?\s*E\s+q=([^\s]+)\s+E=([^\s]+)',
     lambda m: f'electric field F q={m.group(1)} E={m.group(2)}'),

    # "∆v = Isp*g*ln(m0/mf)" rocket shorthand
    (r'[∆Δ]v\s*=.*?Isp=([^\s]+)\s+m0=([^\s]+)\s+mf=([^\s]+)',
     lambda m: f'tsiolkovsky Isp={m.group(1)} m0={m.group(2)} mf={m.group(3)}'),
]


# ── 5. Rank elements ──────────────────────────────────────────────────────────

def _rank_elements(text: str) -> Optional[str]:
    """Handle: rank elements by X: Fe Cu Au Ag"""
    tl = text.lower()
    m = re.search(r'rank\s+(?:these\s+)?elements?\s+by\s+(\w[\w\s]+?):\s*([A-Z][a-zA-Z,\s]+)', text)
    if not m:
        m = re.search(r'rank\s+([A-Z][a-zA-Z,\s]+)\s+by\s+(\w[\w\s]+)', text)
        if m:
            prop = m.group(2).strip()
            syms_str = m.group(1)
        else:
            return None
    else:
        prop = m.group(1).strip()
        syms_str = m.group(2)

    syms = re.findall(r'[A-Z][a-z]?', syms_str)

    _prop_idx = {
        'atomic mass': 3, 'mass': 3, 'weight': 3,
        'atomic number': 0, 'number': 0,
        'electronegativity': 4,
        'melting point': 5, 'melting': 5,
        'boiling point': 6, 'boiling': 6,
    }
    _prop_units = {3: 'u', 0: '', 4: '', 5: 'K', 6: 'K'}

    try:
        from knowledge.chemistry import ELEMENTS
    except Exception:
        return None

    prop_idx = None
    for k, v in _prop_idx.items():
        if k in prop.lower():
            prop_idx = v; break
    if prop_idx is None:
        prop_idx = 3  # default: mass

    results = []
    for sym in syms:
        el = ELEMENTS.get(sym) or ELEMENTS.get(sym.upper()) or ELEMENTS.get(sym.capitalize()[:2]) or ELEMENTS.get(sym[:2].capitalize())
        if el:
            val = el[prop_idx] or 0
            name = el[2]
            results.append((name, sym, val))

    if not results:
        return None

    results.sort(key=lambda x: x[2], reverse=True)
    lines = [f"Elements ranked by {prop}:"]
    unit = _prop_units.get(prop_idx, '')
    for i, (name, sym, val) in enumerate(results, 1):
        v_str = f"{val:g} {unit}".strip() if val else "—"
        lines.append(f"  {i}. {name} ({sym}): {v_str}")
    return chr(10).join(lines)


# ── 6. Better error handling for ambiguous math ───────────────────────────────

def _is_nonsense_math(text: str, result: str) -> bool:
    """Detect when math engine returns garbage for a non-math query."""
    if not result:
        return False
    # If result contains many single-letter variable products (letters multiplied)
    # and query has natural language words, it's probably garbage
    words = text.lower().split()
    if len(words) >= 3 and any(w in ('the', 'a', 'an', 'of', 'in', 'with', 'for') for w in words):
        # Check if result looks like letter multiplication: E*I*h*n*p...
        if re.search(r'[A-Za-z]\s*\*\s*[A-Za-z]', result):
            return True
    return False


# ── 7. Enhanced solve_phase3 ──────────────────────────────────────────────────

_orig_solve_phase3 = solve_phase3

def solve_phase3(text: str) -> Optional[str]:
    """Enhanced Phase 3 solver with all gap fixes."""
    t = text.strip()
    tl = t.lower()

    # 1. Variable assignment first
    from language.phase3 import handle_assignment
    r = handle_assignment(t)
    if r:
        return r

    # 2. Boiling/melting point (often misrouted)
    m = re.search(r'(?:boiling|melting|freezing)\s+point\s+(?:of\s+)?(\w+)', tl)
    if m:
        r = _boiling_point(m.group(1))
        if r: return r

    # 3. "what's the boiling point" → strip and retry
    m = re.search(r"what['\s]*s?\s+the\s+(.+)", tl)
    if m:
        inner = m.group(1).strip().rstrip('?')
        r = _route_to_engine(inner) or _boiling_point(inner.split(' of ')[-1] if ' of ' in inner else inner)
        if r: return r

    # 4. Extended conversion chain
    r = _conversion_chain_extended(t)
    if r: return r

    # 5. Shorthand expansion (extended)
    for pattern, handler in _SHORTHAND_EXTRA:
        m = re.search(pattern, t, re.IGNORECASE)
        if m:
            canonical = handler(m)
            if canonical:
                r = _route_to_engine(canonical)
                if r: return r

    # 6. Rank elements
    r = _rank_elements(t)
    if r: return r

    # 7. "compare mass of X and Y"
    m = re.search(r'compare\s+(?:the\s+)?mass\s+(?:of\s+)?(\w+)\s+and\s+(\w+)', tl)
    if m:
        a, b = f"mass of {m.group(1)}", f"mass of {m.group(2)}"
        from language.phase3 import _compare_two
        r = _compare_two(a, b, tl)
        if r: return r

    # 8. Pendulum T=2pi*sqrt(L/g)
    m = re.search(r'T\s*=\s*2\s*[*·]?\s*pi\s*[*·]?\s*sqrt\s*\(\s*L\s*/\s*g\s*\)\s+L\s*=\s*([\d.]+)', t, re.IGNORECASE)
    if m:
        L = float(m.group(1))
        T = 2 * _math_mod.pi * _math_mod.sqrt(L / 9.80665)
        return f"Pendulum (L={L} m):\n  T = 2π√(L/g) = {T:.4f} s\n  f = {1/T:.4f} Hz"

    # 9. de Broglie shorthand
    m = re.search(r'lambda\s*=\s*h\s*/\s*(?:mv|m\s*v)\s+m=([\d.e+-]+)\s+v=([\d.e+-]+)', t, re.IGNORECASE)
    if m:
        r = _route_to_engine(f'de broglie m={m.group(1)} v={m.group(2)}')
        if r: return r

    # 10. Filter garbage math results
    result = _orig_solve_phase3(t)
    if result and _is_nonsense_math(t, result):
        from language.phase3 import helpful_error
        return helpful_error(t)

    if result: return result

    # 11. Helpful error for recognized but incomplete queries
    from language.phase3 import helpful_error
    err = helpful_error(t)
    if not err.startswith("I didn't understand"):
        return err

    return None

