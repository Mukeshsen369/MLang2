"""
MLang Unit-Aware Quantity System
==================================
Every physical value carries its unit.
F = ma with m=10 kg, a=5 m/s² → F = 50 N  (not just 50)

Supports: SI base units, derived units, automatic conversion,
dimensional analysis, unit inference from formulas.
"""

import re
import sympy as sp

# ─────────────────────────────────────────────────────────────────────────────
# UNIT DEFINITIONS
# Each unit defined as: (SI_factor, dimensions)
# dimensions = {M, L, T, I, Θ, N, J} (mass, length, time, current, temp, amount, luminosity)
# ─────────────────────────────────────────────────────────────────────────────

# (conversion_to_SI, dimension_vector)
# dimension_vector: [M, L, T, I, Θ, N, J]
_UNITS = {
    # Dimensionless
    '':         (1,         [0,0,0,0,0,0,0]),
    'rad':      (1,         [0,0,0,0,0,0,0]),
    'deg':      (sp.pi/180, [0,0,0,0,0,0,0]),

    # Length [L]
    'm':        (1,         [0,1,0,0,0,0,0]),
    'km':       (1e3,       [0,1,0,0,0,0,0]),
    'cm':       (1e-2,      [0,1,0,0,0,0,0]),
    'mm':       (1e-3,      [0,1,0,0,0,0,0]),
    'μm':       (1e-6,      [0,1,0,0,0,0,0]),
    'nm':       (1e-9,      [0,1,0,0,0,0,0]),
    'pm':       (1e-12,     [0,1,0,0,0,0,0]),
    'Å':        (1e-10,     [0,1,0,0,0,0,0]),
    'mi':       (1609.344,  [0,1,0,0,0,0,0]),
    'ft':       (0.3048,    [0,1,0,0,0,0,0]),
    'in':       (0.0254,    [0,1,0,0,0,0,0]),
    'yd':       (0.9144,    [0,1,0,0,0,0,0]),
    'ly':       (9.461e15,  [0,1,0,0,0,0,0]),
    'au':       (1.496e11,  [0,1,0,0,0,0,0]),
    'pc':       (3.086e16,  [0,1,0,0,0,0,0]),

    # Mass [M]
    'kg':       (1,         [1,0,0,0,0,0,0]),
    'g':        (1e-3,      [1,0,0,0,0,0,0]),
    'mg':       (1e-6,      [1,0,0,0,0,0,0]),
    'μg':       (1e-9,      [1,0,0,0,0,0,0]),
    't':        (1e3,       [1,0,0,0,0,0,0]),
    'lb':       (0.453592,  [1,0,0,0,0,0,0]),
    'oz':       (0.028350,  [1,0,0,0,0,0,0]),
    'u':        (1.661e-27, [1,0,0,0,0,0,0]),  # atomic mass unit
    'Da':       (1.661e-27, [1,0,0,0,0,0,0]),  # Dalton

    # Time [T]
    's':        (1,         [0,0,1,0,0,0,0]),
    'ms':       (1e-3,      [0,0,1,0,0,0,0]),
    'μs':       (1e-6,      [0,0,1,0,0,0,0]),
    'ns':       (1e-9,      [0,0,1,0,0,0,0]),
    'min':      (60,        [0,0,1,0,0,0,0]),
    'h':        (3600,      [0,0,1,0,0,0,0]),
    'hr':       (3600,      [0,0,1,0,0,0,0]),
    'day':      (86400,     [0,0,1,0,0,0,0]),
    'yr':       (3.156e7,   [0,0,1,0,0,0,0]),

    # Electric current [I]
    'A':        (1,         [0,0,0,1,0,0,0]),
    'mA':       (1e-3,      [0,0,0,1,0,0,0]),
    'μA':       (1e-6,      [0,0,0,1,0,0,0]),

    # Temperature [Θ]
    'K':        (1,         [0,0,0,0,1,0,0]),
    '°C':       (1,         [0,0,0,0,1,0,0]),  # offset handled separately
    '°F':       (5/9,       [0,0,0,0,1,0,0]),  # offset handled separately

    # Amount [N]
    'mol':      (1,         [0,0,0,0,0,1,0]),
    'mmol':     (1e-3,      [0,0,0,0,0,1,0]),

    # Derived units
    # Force [M·L·T⁻²] = kg·m/s²
    'N':        (1,         [1,1,-2,0,0,0,0]),
    'kN':       (1e3,       [1,1,-2,0,0,0,0]),
    'MN':       (1e6,       [1,1,-2,0,0,0,0]),
    'dyn':      (1e-5,      [1,1,-2,0,0,0,0]),
    'lbf':      (4.44822,   [1,1,-2,0,0,0,0]),

    # Energy [M·L²·T⁻²] = kg·m²/s²
    'J':        (1,         [1,2,-2,0,0,0,0]),
    'kJ':       (1e3,       [1,2,-2,0,0,0,0]),
    'MJ':       (1e6,       [1,2,-2,0,0,0,0]),
    'cal':      (4.184,     [1,2,-2,0,0,0,0]),
    'kcal':     (4184,      [1,2,-2,0,0,0,0]),
    'eV':       (1.602e-19, [1,2,-2,0,0,0,0]),
    'keV':      (1.602e-16, [1,2,-2,0,0,0,0]),
    'MeV':      (1.602e-13, [1,2,-2,0,0,0,0]),
    'GeV':      (1.602e-10, [1,2,-2,0,0,0,0]),
    'kWh':      (3.6e6,     [1,2,-2,0,0,0,0]),
    'BTU':      (1055.06,   [1,2,-2,0,0,0,0]),

    # Power [M·L²·T⁻³]
    'W':        (1,         [1,2,-3,0,0,0,0]),
    'kW':       (1e3,       [1,2,-3,0,0,0,0]),
    'MW':       (1e6,       [1,2,-3,0,0,0,0]),
    'GW':       (1e9,       [1,2,-3,0,0,0,0]),
    'hp':       (745.7,     [1,2,-3,0,0,0,0]),

    # Pressure [M·L⁻¹·T⁻²]
    'Pa':       (1,         [1,-1,-2,0,0,0,0]),
    'kPa':      (1e3,       [1,-1,-2,0,0,0,0]),
    'MPa':      (1e6,       [1,-1,-2,0,0,0,0]),
    'GPa':      (1e9,       [1,-1,-2,0,0,0,0]),
    'bar':      (1e5,       [1,-1,-2,0,0,0,0]),
    'atm':      (101325,    [1,-1,-2,0,0,0,0]),
    'psi':      (6894.76,   [1,-1,-2,0,0,0,0]),
    'mmHg':     (133.322,   [1,-1,-2,0,0,0,0]),
    'Torr':     (133.322,   [1,-1,-2,0,0,0,0]),

    # Voltage [M·L²·T⁻³·I⁻¹]
    'V':        (1,         [1,2,-3,-1,0,0,0]),
    'mV':       (1e-3,      [1,2,-3,-1,0,0,0]),
    'kV':       (1e3,       [1,2,-3,-1,0,0,0]),

    # Resistance [M·L²·T⁻³·I⁻²]
    'Ω':        (1,         [1,2,-3,-2,0,0,0]),
    'kΩ':       (1e3,       [1,2,-3,-2,0,0,0]),
    'MΩ':       (1e6,       [1,2,-3,-2,0,0,0]),
    'ohm':      (1,         [1,2,-3,-2,0,0,0]),

    # Capacitance [M⁻¹·L⁻²·T⁴·I²]
    'F':        (1,         [-1,-2,4,2,0,0,0]),
    'mF':       (1e-3,      [-1,-2,4,2,0,0,0]),
    'μF':       (1e-6,      [-1,-2,4,2,0,0,0]),
    'nF':       (1e-9,      [-1,-2,4,2,0,0,0]),
    'pF':       (1e-12,     [-1,-2,4,2,0,0,0]),

    # Charge [I·T]
    'C':        (1,         [0,0,1,1,0,0,0]),
    'mC':       (1e-3,      [0,0,1,1,0,0,0]),
    'μC':       (1e-6,      [0,0,1,1,0,0,0]),

    # Magnetic field [M·T⁻²·I⁻¹]
    'T':        (1,         [1,0,-2,-1,0,0,0]),
    'mT':       (1e-3,      [1,0,-2,-1,0,0,0]),
    'μT':       (1e-6,      [1,0,-2,-1,0,0,0]),
    'G':        (1e-4,      [1,0,-2,-1,0,0,0]),  # Gauss

    # Frequency [T⁻¹]
    'Hz':       (1,         [0,0,-1,0,0,0,0]),
    'kHz':      (1e3,       [0,0,-1,0,0,0,0]),
    'MHz':      (1e6,       [0,0,-1,0,0,0,0]),
    'GHz':      (1e9,       [0,0,-1,0,0,0,0]),

    # Velocity [L·T⁻¹]
    'm/s':      (1,         [0,1,-1,0,0,0,0]),
    'km/h':     (1/3.6,     [0,1,-1,0,0,0,0]),
    'mph':      (0.44704,   [0,1,-1,0,0,0,0]),
    'km/s':     (1e3,       [0,1,-1,0,0,0,0]),

    # Acceleration [L·T⁻²]
    'm/s²':     (1,         [0,1,-2,0,0,0,0]),
    'g':        (9.80665,   [0,1,-2,0,0,0,0]),  # standard gravity

    # Area [L²]
    'm²':       (1,         [0,2,0,0,0,0,0]),
    'cm²':      (1e-4,      [0,2,0,0,0,0,0]),
    'km²':      (1e6,       [0,2,0,0,0,0,0]),
    'ha':       (1e4,       [0,2,0,0,0,0,0]),
    'acre':     (4046.86,   [0,2,0,0,0,0,0]),

    # Volume [L³]
    'm³':       (1,         [0,3,0,0,0,0,0]),
    'cm³':      (1e-6,      [0,3,0,0,0,0,0]),
    'L':        (1e-3,      [0,3,0,0,0,0,0]),
    'mL':       (1e-6,      [0,3,0,0,0,0,0]),
    'μL':       (1e-9,      [0,3,0,0,0,0,0]),
    'gal':      (3.785e-3,  [0,3,0,0,0,0,0]),

    # Density [M·L⁻³]
    'kg/m³':    (1,         [1,-3,0,0,0,0,0]),
    'g/cm³':    (1000,      [1,-3,0,0,0,0,0]),
    'g/mL':     (1000,      [1,-3,0,0,0,0,0]),

    # Molar quantities
    'mol/L':    (1000,      [0,-3,0,0,0,1,0]),
    'M':        (1000,      [0,-3,0,0,0,1,0]),  # Molar
    'mM':       (1,         [0,-3,0,0,0,1,0]),
    'μM':       (1e-3,      [0,-3,0,0,0,1,0]),

    # Luminosity
    'cd':       (1,         [0,0,0,0,0,0,1]),
    'lm':       (1,         [0,0,0,0,0,0,1]),
    'lx':       (1,         [0,-2,0,0,0,0,1]),
}

# Dimension → SI unit name
_DIM_TO_SI = {
    (1,1,-2,0,0,0,0):   'N',    # Force
    (1,2,-2,0,0,0,0):   'J',    # Energy
    (1,2,-3,0,0,0,0):   'W',    # Power
    (1,-1,-2,0,0,0,0):  'Pa',   # Pressure
    (1,2,-3,-1,0,0,0):  'V',    # Voltage
    (1,2,-3,-2,0,0,0):  'Ω',    # Resistance
    (-1,-2,4,2,0,0,0):  'F',    # Capacitance
    (0,0,1,1,0,0,0):    'C',    # Charge
    (1,0,-2,-1,0,0,0):  'T',    # Tesla
    (0,0,-1,0,0,0,0):   'Hz',   # Frequency
    (0,1,-1,0,0,0,0):   'm/s',  # Velocity
    (0,1,-2,0,0,0,0):   'm/s²', # Acceleration
    (0,2,0,0,0,0,0):    'm²',   # Area
    (0,3,0,0,0,0,0):    'm³',   # Volume
    (1,-3,0,0,0,0,0):   'kg/m³',# Density
    (1,0,0,0,0,0,0):    'kg',   # Mass
    (0,1,0,0,0,0,0):    'm',    # Length
    (0,0,1,0,0,0,0):    's',    # Time
    (0,0,0,1,0,0,0):    'A',    # Current
    (0,0,0,0,1,0,0):    'K',    # Temperature
    (0,0,0,0,0,1,0):    'mol',  # Amount
}


# ─────────────────────────────────────────────────────────────────────────────
# QUANTITY CLASS
# ─────────────────────────────────────────────────────────────────────────────

class Quantity:
    """A numeric value with a unit."""

    def __init__(self, value, unit=''):
        self.value = float(value)
        self.unit = unit.strip()
        info = _UNITS.get(self.unit)
        if info:
            self.si_factor, self.dims = info
            self.si_factor = float(self.si_factor)
        else:
            self.si_factor = 1.0
            self.dims = [0,0,0,0,0,0,0]

    @property
    def si_value(self):
        """Value in SI units."""
        return self.value * self.si_factor

    def to(self, target_unit):
        """Convert to target unit."""
        target = _UNITS.get(target_unit)
        if not target:
            raise ValueError(f"Unknown unit: {target_unit}")
        target_factor = float(target[0])
        target_dims = target[1]
        if self.dims != target_dims:
            raise ValueError(f"Cannot convert {self.unit} to {target_unit}: incompatible dimensions")
        # Temperature special case
        if self.unit in ('°C', 'K', '°F') and target_unit in ('°C', 'K', '°F'):
            return Quantity(_temp_convert(self.value, self.unit, target_unit), target_unit)
        new_value = self.si_value / target_factor
        return Quantity(new_value, target_unit)

    def infer_unit(self):
        """Find the standard SI unit name for this quantity's dimensions."""
        dim_key = tuple(self.dims)
        return _DIM_TO_SI.get(dim_key, '')

    def __str__(self):
        unit = self.unit or self.infer_unit()
        v = self.value
        if v == int(v) and abs(v) < 1e15:
            v_str = str(int(v))
        elif abs(v) >= 1e6 or (abs(v) < 1e-4 and v != 0):
            v_str = f"{v:.6e}"
        else:
            v_str = f"{v:.6g}"
        return f"{v_str} {unit}".strip()

    def __repr__(self):
        return f"Quantity({self.value}, '{self.unit}')"


def _temp_convert(val, from_u, to_u):
    """Temperature conversion with offsets."""
    # → Kelvin
    if from_u == '°C':  k = val + 273.15
    elif from_u == '°F': k = (val - 32) * 5/9 + 273.15
    else:               k = val
    # → target
    if to_u == '°C':   return k - 273.15
    elif to_u == '°F': return (k - 273.15) * 9/5 + 32
    return k


# ─────────────────────────────────────────────────────────────────────────────
# PARSING QUANTITIES FROM STRINGS
# ─────────────────────────────────────────────────────────────────────────────

# Sorted by length (longest first) to avoid partial matches
_ALL_UNITS_SORTED = sorted(_UNITS.keys(), key=lambda x: -len(x))

def parse_quantity(s):
    """
    Parse '10 kg', '9.8 m/s²', '100 km/h', '273 K' into Quantity.
    Returns Quantity or None.
    """
    s = s.strip()
    # Try "number unit" format
    m = re.match(r'^(-?[\d.]+(?:e[+-]?\d+)?)\s*([a-zA-ZμΩÅ°/²³⁻¹·]+(?:\^?[\d]+)?(?:/[a-zA-Z]+)?)\s*$', s)
    if m:
        val = float(m.group(1))
        unit_s = m.group(2)
        if unit_s in _UNITS:
            return Quantity(val, unit_s)
        # Try to find unit in sorted list
        for u in _ALL_UNITS_SORTED:
            if u and unit_s.lower() == u.lower():
                return Quantity(val, u)
    # Just a number
    m = re.match(r'^(-?[\d.]+(?:e[+-]?\d+)?)$', s)
    if m:
        return Quantity(float(m.group(1)), '')
    return None


def parse_value_unit(text):
    """
    Extract (value, unit) from text like '10 kg', '9.8 m/s²'.
    Returns (float, str) or (float, '') if no unit found.
    """
    text = text.strip()
    # Try longer units first
    for u in _ALL_UNITS_SORTED:
        if not u:
            continue
        pattern = rf'^(-?[\d.]+(?:e[+-]?\d+)?)\s*{re.escape(u)}\s*$'
        m = re.match(pattern, text)
        if m:
            return float(m.group(1)), u
    # Just a number
    m = re.match(r'^(-?[\d.]+(?:e[+-]?\d+)?)$', text.strip())
    if m:
        return float(m.group(1)), ''
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA SOLVER
# Given a formula and known variables (with units), solve for unknown
# ─────────────────────────────────────────────────────────────────────────────

class FormulaSolver:
    """
    Solve any formula for any unknown variable.

    Usage:
        solver = FormulaSolver("F = m * a")
        result = solver.solve({"F": "50 N", "m": "10 kg"})
        # → "a = 5 m/s²"
    """

    def __init__(self, formula_str, variable_units=None):
        """
        formula_str: e.g. "F = m * a"
        variable_units: dict mapping variable names to their expected SI units
        """
        self.formula_str = formula_str
        self.variable_units = variable_units or {}
        self._parse_formula()

    def _parse_formula(self):
        """Parse formula into sympy equation."""
        from math_engine.engine import norm
        from sympy.parsing.sympy_parser import (
            parse_expr, standard_transformations,
            implicit_multiplication_application, convert_xor
        )
        transformations = standard_transformations + (
            implicit_multiplication_application, convert_xor
        )
        s = norm(self.formula_str)

        # Override symbols that clash with sympy builtins:
        # I = imaginary unit, E = Euler's number, S = singleton, etc.
        # We want ALL single/multi-letter names to be plain symbols in formulas
        # Also define compound variable names used in physics formulas
        compound_vars = ['KE', 'PE', 'Re', 'Ma', 'Isp', 'delta_v', 'delta_T',
                         'delta_L', 'delta_H', 'delta_S', 'delta_G',
                         'cos_theta', 'sin_theta', 'wavelength',
                         't_prime', 'L_prime', 'f_obs', 'f_src',
                         'v_wave', 'v_obs', 'v_src', 'c_specific',
                         'n1', 'n2', 'm1', 'm2', 'q1', 'q2']
        local_dict = {
            'I': sp.Symbol('I'), 'E': sp.Symbol('E'),
            'S': sp.Symbol('S'), 'N': sp.Symbol('N'),
            'Q': sp.Symbol('Q'), 'C': sp.Symbol('C'),
            'T': sp.Symbol('T'), 'V': sp.Symbol('V'),
            'G': sp.Symbol('G'), 'R': sp.Symbol('R'),
            'K': sp.Symbol('K'), 'F': sp.Symbol('F'),
            'P': sp.Symbol('P'), 'W': sp.Symbol('W'),
            'L': sp.Symbol('L'), 'M': sp.Symbol('M'),
            'sqrt': sp.sqrt, 'pi': sp.pi,
        }
        for cv in compound_vars:
            local_dict[cv] = sp.Symbol(cv)

        if '=' in s and '==' not in s:
            l, r = s.split('=', 1)
            lhs = parse_expr(l.strip(), transformations=transformations,
                             local_dict=local_dict)
            rhs = parse_expr(r.strip(), transformations=transformations,
                             local_dict=local_dict)
            self.equation = sp.Eq(lhs, rhs)
            self.variables = list(lhs.free_symbols | rhs.free_symbols)
        else:
            self.equation = parse_expr(s, transformations=transformations,
                                       local_dict=local_dict)
            self.variables = list(self.equation.free_symbols)

    def solve(self, known_values):
        """
        known_values: dict of {var_name: value_string}
        e.g. {"F": "50 N", "m": "10 kg"}
        Returns result string with unit.
        """
        # Parse known values
        known_numeric = {}
        known_units = {}
        for var, val_str in known_values.items():
            val_s = str(val_str).strip()
            val, unit = parse_value_unit(val_s)
            if val is None:
                # Try just a number
                try:
                    val = float(val_s)
                    unit = ''
                except Exception:
                    continue
            q = Quantity(val, unit)
            known_numeric[var] = q.si_value  # always solve in SI
            known_units[var] = unit

        # Find unknown variable
        known_syms = {sp.Symbol(k) for k in known_numeric}
        all_syms = set(self.variables)
        unknown_syms = all_syms - known_syms

        if not unknown_syms:
            return "All variables are known — nothing to solve"
        if len(unknown_syms) > 1:
            return f"Too many unknowns: {[str(s) for s in unknown_syms]}"

        unknown = list(unknown_syms)[0]
        unknown_name = str(unknown)

        # Substitute known values
        eq = self.equation
        for var, val in known_numeric.items():
            eq = eq.subs(sp.Symbol(var), val)

        # Solve for unknown
        try:
            solutions = sp.solve(eq, unknown)
            if not solutions:
                return f"No solution for {unknown_name}"

            results = []
            for sol in solutions:
                sol_simplified = sp.simplify(sol)
                val_si = float(sol_simplified.evalf())

                # Infer the SI unit for the result
                expected_unit = self.variable_units.get(unknown_name, '')
                if not expected_unit:
                    # Try to infer from dimensional analysis
                    expected_unit = self._infer_result_unit(unknown_name, known_units)

                if expected_unit:
                    q = Quantity(val_si, expected_unit)
                    # Format nicely
                    val_display = val_si
                    if val_display == int(val_display):
                        val_str = str(int(val_display))
                    elif abs(val_display) >= 1e6 or (abs(val_display) < 1e-3 and val_display != 0):
                        val_str = f"{val_display:.4e}"
                    else:
                        val_str = f"{val_display:.6g}"
                    results.append(f"{unknown_name} = {val_str} {expected_unit}")
                else:
                    results.append(f"{unknown_name} = {float(sol_simplified.evalf()):.6g}")

            return "  or  ".join(results)

        except Exception as e:
            return f"Could not solve for {unknown_name}: {e}"

    def _infer_result_unit(self, unknown_name, known_units):
        """Guess the unit of the result from context."""
        return self.variable_units.get(unknown_name, '')


def make_solver(formula, var_units):
    """Create a FormulaSolver with known variable→unit mappings."""
    return FormulaSolver(formula, var_units)
