"""
MLang Physics Engine
====================
All physics constants (NIST exact values), formulas, and a universal
formula solver. Give any known variables → get the unknown with correct unit.

Domains: Mechanics, Gravitation, Thermodynamics, Waves, Optics,
         Electromagnetism, Quantum, Relativity, Fluid Mechanics
"""

import math
import sympy as sp
from .units import Quantity, FormulaSolver, parse_value_unit

# ─────────────────────────────────────────────────────────────────────────────
# PHYSICAL CONSTANTS — NIST 2018 CODATA exact values
# ─────────────────────────────────────────────────────────────────────────────

CONSTANTS = {
    # Fundamental constants
    'c':    (299_792_458,           'm/s',   'Speed of light in vacuum'),
    'h':    (6.62607015e-34,        'J·s',   "Planck's constant"),
    'ℏ':    (1.054571817e-34,       'J·s',   'Reduced Planck constant (h-bar)'),
    'G':    (6.67430e-11,           'N·m²/kg²', 'Gravitational constant'),
    'e':    (1.602176634e-19,       'C',     'Elementary charge'),
    'kB':   (1.380649e-23,          'J/K',   'Boltzmann constant'),
    'NA':   (6.02214076e23,         'mol⁻¹', "Avogadro's number"),
    'R':    (8.314462618,           'J/(mol·K)', 'Universal gas constant'),
    'σ':    (5.670374419e-8,        'W/(m²·K⁴)', 'Stefan-Boltzmann constant'),
    'ε₀':   (8.8541878128e-12,      'F/m',   'Permittivity of free space'),
    'μ₀':   (1.25663706212e-6,      'N/A²',  'Permeability of free space'),
    'α':    (7.2973525693e-3,       '',      'Fine structure constant'),
    'Ry':   (2.1798723611035e-18,   'J',     'Rydberg energy'),
    'F':    (96485.33212,           'C/mol', 'Faraday constant'),
    'me':   (9.1093837015e-31,      'kg',    'Electron mass'),
    'mp':   (1.67262192369e-27,     'kg',    'Proton mass'),
    'mn':   (1.67492749804e-27,     'kg',    'Neutron mass'),
    'mμ':   (1.883531627e-28,       'kg',    'Muon mass'),
    'a0':   (5.29177210903e-11,     'm',     'Bohr radius'),
    'k':    (8.9875517923e9,        'N·m²/C²', "Coulomb's constant"),

    # Derived / practical constants
    'g':    (9.80665,               'm/s²',  'Standard gravity'),
    'atm':  (101325,                'Pa',    'Standard atmosphere'),
    'u':    (1.66053906660e-27,     'kg',    'Atomic mass unit'),
    'ly':   (9.4607304725808e15,    'm',     'Light year'),
    'au':   (1.495978707e11,        'm',     'Astronomical unit'),
    'pc':   (3.085677581e16,        'm',     'Parsec'),
    'eV':   (1.602176634e-19,       'J',     'Electron volt'),

    # Earth and solar system
    'ME':   (5.972168e24,           'kg',    'Mass of Earth'),
    'RE':   (6.3781e6,              'm',     'Radius of Earth'),
    'MS':   (1.98892e30,            'kg',    'Mass of Sun'),
    'RS':   (6.96e8,                'm',     'Radius of Sun'),
    'MM':   (7.342e22,              'kg',    'Mass of Moon'),
    'RM':   (1.7374e6,              'm',     'Radius of Moon'),
}


def get_constant(name):
    """Return constant value with unit and description."""
    # Try exact match first
    c = CONSTANTS.get(name)
    if c:
        val, unit, desc = c
        return _fmt_constant(name, val, unit, desc)

    # Case-insensitive search
    name_lower = name.lower().strip()
    aliases = {
        'speed of light': 'c', 'light speed': 'c',
        'planck': 'h', "planck's constant": 'h',
        'h bar': 'ℏ', 'hbar': 'ℏ', 'reduced planck': 'ℏ',
        'gravitational constant': 'G', 'big g': 'G',
        'elementary charge': 'e', 'electron charge': 'e',
        'boltzmann': 'kB', "boltzmann's constant": 'kB',
        'avogadro': 'NA', "avogadro's number": 'NA',
        'gas constant': 'R', 'universal gas constant': 'R',
        'stefan boltzmann': 'σ', 'stefan-boltzmann': 'σ',
        'permittivity': 'ε₀', 'permittivity of free space': 'ε₀',
        'permeability': 'μ₀', 'permeability of free space': 'μ₀',
        'fine structure': 'α',
        'faraday': 'F', 'faraday constant': 'F',
        'electron mass': 'me',
        'proton mass': 'mp',
        'neutron mass': 'mn',
        'bohr radius': 'a0',
        'coulomb': 'k', "coulomb's constant": 'k',
        'gravity': 'g', 'standard gravity': 'g',
        'rydberg': 'Ry',
        'earth mass': 'ME', 'mass of earth': 'ME',
        'earth radius': 'RE', 'radius of earth': 'RE',
        'sun mass': 'MS', 'mass of sun': 'MS', 'solar mass': 'MS',
    }
    sym = aliases.get(name_lower)
    if sym:
        val, unit, desc = CONSTANTS[sym]
        return _fmt_constant(sym, val, unit, desc)

    return f"Unknown constant: {name}"


def _fmt_val(val):
    if val == 0: return '0'
    if abs(val) >= 1e6 or abs(val) < 1e-4:
        return f"{val:.6e}"
    return f"{val:.8g}"


def _fmt_constant(sym, val, unit, desc):
    return f"{sym} = {_fmt_val(val)} {unit}\n  ({desc})"


def list_constants():
    """List all available constants."""
    lines = []
    for sym, (val, unit, desc) in CONSTANTS.items():
        lines.append(f"  {sym:<6} = {_fmt_val(val)} {unit:<15}  {desc}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# PHYSICS FORMULAS WITH SOLVER
# Each formula: { variables, units, formula_str, description }
# ─────────────────────────────────────────────────────────────────────────────

FORMULAS = {

    # ── MECHANICS ────────────────────────────────────────────────────────

    'newton_second': {
        'formula': 'F = m * a',
        'vars': {'F': 'N', 'm': 'kg', 'a': 'm/s²'},
        'desc': "Newton's second law: F = ma",
    },
    'kinematic_v': {
        'formula': 'v = u + a * t',
        'vars': {'v': 'm/s', 'u': 'm/s', 'a': 'm/s²', 't': 's'},
        'desc': 'Kinematic equation: v = u + at',
    },
    'kinematic_s': {
        'formula': 's = u*t + (1/2)*a*t**2',
        'vars': {'s': 'm', 'u': 'm/s', 'a': 'm/s²', 't': 's'},
        'desc': 'Kinematic equation: s = ut + ½at²',
    },
    'kinematic_v2': {
        'formula': 'v**2 = u**2 + 2*a*s',
        'vars': {'v': 'm/s', 'u': 'm/s', 'a': 'm/s²', 's': 'm'},
        'desc': 'Kinematic equation: v² = u² + 2as',
    },
    'momentum': {
        'formula': 'p = m * v',
        'vars': {'p': 'kg·m/s', 'm': 'kg', 'v': 'm/s'},
        'desc': 'Momentum: p = mv',
    },
    'kinetic_energy': {
        'formula': 'KE = (1/2) * m * v**2',
        'vars': {'KE': 'J', 'm': 'kg', 'v': 'm/s'},
        'desc': 'Kinetic energy: KE = ½mv²',
    },
    'potential_energy': {
        'formula': 'PE = m * g * h',
        'vars': {'PE': 'J', 'm': 'kg', 'g': 'm/s²', 'h': 'm'},
        'desc': 'Gravitational PE: PE = mgh',
    },
    'work': {
        'formula': 'W = F * d * cos_theta',
        'vars': {'W': 'J', 'F': 'N', 'd': 'm', 'cos_theta': ''},
        'desc': 'Work: W = F·d·cos(θ)',
    },
    'power': {
        'formula': 'P = W / t',
        'vars': {'P': 'W', 'W': 'J', 't': 's'},
        'desc': 'Power: P = W/t',
    },
    'centripetal': {
        'formula': 'F = m * v**2 / r',
        'vars': {'F': 'N', 'm': 'kg', 'v': 'm/s', 'r': 'm'},
        'desc': 'Centripetal force: F = mv²/r',
    },
    'torque': {
        'formula': 'τ = r * F * sin_theta',
        'vars': {'τ': 'N·m', 'r': 'm', 'F': 'N', 'sin_theta': ''},
        'desc': 'Torque: τ = rF·sin(θ)',
    },

    # ── GRAVITATION ───────────────────────────────────────────────────────

    'gravity_force': {
        'formula': 'F = G * m1 * m2 / r**2',
        'vars': {'F': 'N', 'G': 'N·m²/kg²', 'm1': 'kg', 'm2': 'kg', 'r': 'm'},
        'desc': "Newton's law of gravitation: F = Gm₁m₂/r²",
    },
    'escape_velocity': {
        'formula': 'v = sqrt(2 * G * M / r)',
        'vars': {'v': 'm/s', 'G': 'N·m²/kg²', 'M': 'kg', 'r': 'm'},
        'desc': 'Escape velocity: v = √(2GM/r)',
    },
    'orbital_velocity': {
        'formula': 'v = sqrt(G * M / r)',
        'vars': {'v': 'm/s', 'G': 'N·m²/kg²', 'M': 'kg', 'r': 'm'},
        'desc': 'Orbital velocity: v = √(GM/r)',
    },
    'orbital_period': {
        'formula': 'T = 2 * pi * sqrt(a**3 / (G * M))',
        'vars': {'T': 's', 'a': 'm', 'G': 'N·m²/kg²', 'M': 'kg'},
        'desc': "Kepler's third law: T = 2π√(a³/GM)",
    },

    # ── THERMODYNAMICS ────────────────────────────────────────────────────

    'heat': {
        'formula': 'Q = m * c_specific * delta_T',
        'vars': {'Q': 'J', 'm': 'kg', 'c_specific': 'J/(kg·K)', 'delta_T': 'K'},
        'desc': 'Heat transfer: Q = mcΔT',
    },
    'ideal_gas': {
        'formula': 'P * V = n * R * T',
        'vars': {'P': 'Pa', 'V': 'm³', 'n': 'mol', 'R': 'J/(mol·K)', 'T': 'K'},
        'desc': 'Ideal gas law: PV = nRT',
    },
    'carnot_efficiency': {
        'formula': 'eta = 1 - Tc / Th',
        'vars': {'eta': '', 'Tc': 'K', 'Th': 'K'},
        'desc': 'Carnot efficiency: η = 1 - Tc/Th',
    },
    'thermal_expansion': {
        'formula': 'delta_L = alpha * L * delta_T',
        'vars': {'delta_L': 'm', 'alpha': 'K⁻¹', 'L': 'm', 'delta_T': 'K'},
        'desc': 'Linear thermal expansion: ΔL = αLΔT',
    },

    # ── WAVES & OPTICS ────────────────────────────────────────────────────

    'wave_speed': {
        'formula': 'v = f * wavelength',
        'vars': {'v': 'm/s', 'f': 'Hz', 'wavelength': 'm'},
        'desc': 'Wave speed: v = fλ',
    },
    'snell': {
        'formula': 'n1 * sin_theta1 = n2 * sin_theta2',
        'vars': {'n1': '', 'sin_theta1': '', 'n2': '', 'sin_theta2': ''},
        'desc': "Snell's law: n₁sin(θ₁) = n₂sin(θ₂)",
    },
    'thin_lens': {
        'formula': '1/f = 1/v + 1/u',
        'vars': {'f': 'm', 'v': 'm', 'u': 'm'},
        'desc': 'Thin lens equation: 1/f = 1/v + 1/u',
    },
    'doppler': {
        'formula': 'f_obs = f_src * (v_wave + v_obs) / (v_wave - v_src)',
        'vars': {'f_obs': 'Hz', 'f_src': 'Hz', 'v_wave': 'm/s',
                 'v_obs': 'm/s', 'v_src': 'm/s'},
        'desc': 'Doppler effect: f_obs = f_src·(v+v_obs)/(v-v_src)',
    },

    # ── ELECTROMAGNETISM ──────────────────────────────────────────────────

    'coulomb': {
        'formula': 'F = k * q1 * q2 / r**2',
        'vars': {'F': 'N', 'k': 'N·m²/C²', 'q1': 'C', 'q2': 'C', 'r': 'm'},
        'desc': "Coulomb's law: F = kq₁q₂/r²",
    },
    'ohm': {
        'formula': 'V = I * R',
        'vars': {'V': 'V', 'I': 'A', 'R': 'Ω'},
        'desc': "Ohm's law: V = IR",
    },
    'electric_power': {
        'formula': 'P = I * V',
        'vars': {'P': 'W', 'I': 'A', 'V': 'V'},
        'desc': 'Electric power: P = IV',
    },
    'power_resistance': {
        'formula': 'P = I**2 * R',
        'vars': {'P': 'W', 'I': 'A', 'R': 'Ω'},
        'desc': 'Electric power: P = I²R',
    },
    'capacitance': {
        'formula': 'Q = C * V',
        'vars': {'Q': 'C', 'C': 'F', 'V': 'V'},
        'desc': 'Capacitor charge: Q = CV',
    },
    'electric_field': {
        'formula': 'E = F / q',
        'vars': {'E': 'N/C', 'F': 'N', 'q': 'C'},
        'desc': 'Electric field: E = F/q',
    },

    # ── QUANTUM MECHANICS ─────────────────────────────────────────────────

    'photon_energy_f': {
        'formula': 'E = h * f',
        'vars': {'E': 'J', 'h': 'J·s', 'f': 'Hz'},
        'desc': 'Photon energy: E = hf',
    },
    'photon_energy_lambda': {
        'formula': 'E = h * c / wavelength',
        'vars': {'E': 'J', 'h': 'J·s', 'c': 'm/s', 'wavelength': 'm'},
        'desc': 'Photon energy: E = hc/λ',
    },
    'de_broglie': {
        'formula': 'wavelength = h / (m * v)',
        'vars': {'wavelength': 'm', 'h': 'J·s', 'm': 'kg', 'v': 'm/s'},
        'desc': 'De Broglie wavelength: λ = h/mv',
    },
    'hydrogen_energy': {
        'formula': 'E = -13.6 / n**2',
        'vars': {'E': 'eV', 'n': ''},
        'desc': 'Hydrogen energy levels: En = -13.6/n² eV',
    },
    'mass_energy': {
        'formula': 'E = m * c**2',
        'vars': {'E': 'J', 'm': 'kg', 'c': 'm/s'},
        'desc': "Einstein's mass-energy: E = mc²",
    },

    # ── SPECIAL RELATIVITY ────────────────────────────────────────────────

    'lorentz': {
        'formula': 'gam = 1 / sqrt(1 - v**2 / c**2)',
        'vars': {'gam': '', 'v': 'm/s', 'c': 'm/s'},
        'desc': 'Lorentz factor: γ = 1/√(1-v²/c²)',
    },
    'time_dilation': {
        'formula': 't_prime = t / sqrt(1 - v**2 / c**2)',
        'vars': {'t_prime': 's', 't': 's', 'v': 'm/s', 'c': 'm/s'},
        'desc': 'Time dilation: t′ = t/√(1-v²/c²)',
    },
    'length_contraction': {
        'formula': 'L_prime = L * sqrt(1 - v**2 / c**2)',
        'vars': {'L_prime': 'm', 'L': 'm', 'v': 'm/s', 'c': 'm/s'},
        'desc': 'Length contraction: L′ = L√(1-v²/c²)',
    },

    # ── FLUID MECHANICS ───────────────────────────────────────────────────

    'hydrostatic_pressure': {
        'formula': 'P = rho * g * h',
        'vars': {'P': 'Pa', 'rho': 'kg/m³', 'g': 'm/s²', 'h': 'm'},
        'desc': 'Hydrostatic pressure: P = ρgh',
    },
    'buoyancy': {
        'formula': 'F = rho * V * g',
        'vars': {'F': 'N', 'rho': 'kg/m³', 'V': 'm³', 'g': 'm/s²'},
        'desc': "Archimedes' buoyancy: F = ρVg",
    },
    'reynolds': {
        'formula': 'Re = rho * v * L / mu',
        'vars': {'Re': '', 'rho': 'kg/m³', 'v': 'm/s', 'L': 'm', 'mu': 'Pa·s'},
        'desc': 'Reynolds number: Re = ρvL/μ',
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA SOLVER ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def solve_physics(formula_name_or_eq, known_vars):
    """
    Solve a physics formula.

    formula_name_or_eq: formula key (e.g. 'newton_second') or equation string
    known_vars: dict of {var: value_with_unit}

    Example:
        solve_physics('newton_second', {'F': '50 N', 'm': '10 kg'})
        → 'a = 5 m/s²'
    """
    # Look up named formula
    formula_data = FORMULAS.get(formula_name_or_eq)

    if formula_data:
        formula_str = formula_data['formula']
        var_units = formula_data['vars']

        # Inject known physical constants into known_vars
        enriched = dict(known_vars)
        for var in var_units:
            if var not in enriched:
                # Check if it's a well-known constant
                const = CONSTANTS.get(var)
                if const:
                    enriched[var] = f"{const[0]} {const[1]}"

        solver = FormulaSolver(formula_str, var_units)
        return solver.solve(enriched)

    # Custom equation
    solver = FormulaSolver(formula_name_or_eq, {})
    return solver.solve(known_vars)


def compute_physics(query, known_vars=None):
    """
    Main entry: compute any physics quantity.
    query: natural language or formula key
    known_vars: dict of known values with units
    """
    if known_vars is None:
        known_vars = {}

    # Inject standard constants if referenced
    std_constants = {'G': 6.67430e-11, 'c': 299792458, 'g': 9.80665,
                     'h': 6.62607015e-34, 'kB': 1.380649e-23, 'NA': 6.02214076e23,
                     'R': 8.314462618, 'me': 9.1093837015e-31, 'e': 1.602176634e-19}

    # Try to find the right formula
    key = _find_formula_key(query)
    if key:
        enriched = dict(known_vars)
        formula_data = FORMULAS[key]
        for var in formula_data['vars']:
            if var not in enriched and var in std_constants:
                unit = formula_data['vars'][var]
                enriched[var] = f"{std_constants[var]} {unit}"
        return f"{formula_data['desc']}\n→ {solve_physics(key, enriched)}"

    return None


def _find_formula_key(query):
    """Map natural language query to a formula key."""
    q = query.lower()
    mapping = {
        # Mechanics
        ('f = ma', 'force mass acceleration', 'newton second', "newton's second"): 'newton_second',
        ('v = u + at', 'velocity time acceleration', 'kinematic velocity'): 'kinematic_v',
        ('kinetic energy', 'ke = ', '½mv', 'half mv'): 'kinetic_energy',
        ('potential energy', 'pe = mgh', 'gravitational potential'): 'potential_energy',
        ('momentum', 'p = mv'): 'momentum',
        ('work done', 'w = fd', 'work = force'): 'work',
        ('power = work', 'p = w/t'): 'power',
        ('centripetal', 'circular motion force'): 'centripetal',
        # Gravitation
        ('gravitational force', 'gravity between', 'gm1m2'): 'gravity_force',
        ('escape velocity',): 'escape_velocity',
        ('orbital velocity', 'orbital speed'): 'orbital_velocity',
        ('orbital period', "kepler's third", 'kepler third'): 'orbital_period',
        # Thermo
        ('heat transfer', 'q = mc', 'specific heat'): 'heat',
        ('ideal gas', 'pv = nrt', 'gas law'): 'ideal_gas',
        ('carnot', 'heat engine efficiency'): 'carnot_efficiency',
        ('thermal expansion',): 'thermal_expansion',
        # Waves
        ('wave speed', 'v = f lambda', 'frequency wavelength'): 'wave_speed',
        ('snell', 'refraction', 'n1 sin'): 'snell',
        ('lens equation', 'thin lens', '1/f = 1/v'): 'thin_lens',
        ('doppler',): 'doppler',
        # EM
        ('coulomb', 'electric force', 'kq1q2'): 'coulomb',
        ("ohm's law", 'v = ir', 'voltage current resistance'): 'ohm',
        ('electric power', 'p = iv'): 'electric_power',
        ('capacitor', 'q = cv'): 'capacitance',
        # Quantum
        ('photon energy frequency', 'e = hf'): 'photon_energy_f',
        ('photon energy wavelength', 'e = hc'): 'photon_energy_lambda',
        ('de broglie',): 'de_broglie',
        ('hydrogen energy level', 'bohr model'): 'hydrogen_energy',
        ('mass energy', 'e = mc2', 'e = mc²'): 'mass_energy',
        # Relativity
        ('lorentz factor', 'gamma factor'): 'lorentz',
        ('time dilation',): 'time_dilation',
        ('length contraction',): 'length_contraction',
        # Fluids
        ('hydrostatic pressure', 'pressure depth'): 'hydrostatic_pressure',
        ('buoyancy', 'archimedes'): 'buoyancy',
        ('reynolds number',): 'reynolds',
    }
    for keys, formula_key in mapping.items():
        if any(k in q for k in keys):
            return formula_key
    return None


# ─────────────────────────────────────────────────────────────────────────────
# DIRECT COMPUTATION FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def escape_velocity(M_kg, r_m):
    """Compute escape velocity from mass M and radius r."""
    G = 6.67430e-11
    v = math.sqrt(2 * G * float(M_kg) / float(r_m))
    return f"v_escape = {v:.4f} m/s  =  {v/1000:.4f} km/s"


def orbital_period(a_m, M_kg):
    """Orbital period from semi-major axis a and central mass M."""
    G = 6.67430e-11
    T = 2 * math.pi * math.sqrt(float(a_m)**3 / (G * float(M_kg)))
    return f"T = {T:.4f} s  =  {T/3600:.4f} h  =  {T/86400:.4f} days"


def lorentz_factor(v_ms):
    """Compute Lorentz factor γ for velocity v."""
    c = 299792458
    v = float(v_ms)
    if v >= c:
        return "v must be less than c"
    beta = v / c
    gamma = 1 / math.sqrt(1 - beta**2)
    return f"γ = {gamma:.8f}  (β = v/c = {beta:.8f})"


def photon_energy(wavelength_m=None, frequency_hz=None):
    """Photon energy from wavelength or frequency."""
    h = 6.62607015e-34
    c = 299792458
    eV = 1.602176634e-19
    if wavelength_m:
        lam = float(wavelength_m)
        E = h * c / lam
    elif frequency_hz:
        f = float(frequency_hz)
        E = h * f
    else:
        return "Provide wavelength or frequency"
    return f"E = {E:.4e} J  =  {E/eV:.4f} eV"


def ideal_gas(P=None, V=None, n=None, T=None):
    """Solve ideal gas law PV = nRT for one unknown."""
    R = 8.314462618
    knowns = {k: float(v) for k, v in [('P',P),('V',V),('n',n),('T',T)] if v is not None}
    if len(knowns) == 3:
        if 'P' not in knowns: result = knowns['n']*R*knowns['T']/knowns['V']; return f"P = {result:.4f} Pa"
        if 'V' not in knowns: result = knowns['n']*R*knowns['T']/knowns['P']; return f"V = {result:.4f} m³"
        if 'n' not in knowns: result = knowns['P']*knowns['V']/(R*knowns['T']); return f"n = {result:.4f} mol"
        if 'T' not in knowns: result = knowns['P']*knowns['V']/(knowns['n']*R); return f"T = {result:.4f} K"
    return "Provide exactly 3 of P, V, n, T"


def hydrogen_level(n_from, n_to):
    """Energy of hydrogen transition between levels."""
    E_from = -13.6 / int(n_from)**2
    E_to = -13.6 / int(n_to)**2
    delta_E = E_to - E_from
    eV = 1.602176634e-19
    h = 6.62607015e-34
    c = 299792458
    wavelength = abs(h * c / (delta_E * eV)) * 1e9  # in nm
    emission = delta_E < 0
    return (f"n={n_from} → n={n_to}:  ΔE = {delta_E:.4f} eV\n"
            f"  {'Emission' if emission else 'Absorption'}: λ = {wavelength:.2f} nm")


def black_body_peak(T_kelvin):
    """Wien's displacement law: λ_max = b/T."""
    b = 2.897771955e-3  # Wien's displacement constant
    T = float(T_kelvin)
    lam = b / T
    return f"Peak wavelength = {lam:.4e} m  =  {lam*1e9:.2f} nm"


def coulomb_force(q1_C, q2_C, r_m):
    """Coulomb's law."""
    k = 8.9875517923e9
    F = k * float(q1_C) * float(q2_C) / float(r_m)**2
    return f"F = {F:.4e} N"
