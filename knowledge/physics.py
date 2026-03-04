"""
MLang Phase 2 — Physics
========================
Constants (NIST exact values), formulas across all domains,
unit-aware solver: give any known variables → solve for unknown.
"""

import sympy as sp
from sympy import sqrt, pi, Rational, nsimplify, simplify, solve, symbols, N as spN
import re

# ─────────────────────────────────────────────────────────────────────────────
# PHYSICAL CONSTANTS  (NIST 2018 CODATA)
# ─────────────────────────────────────────────────────────────────────────────

CONSTANTS = {
    # Speed and light
    'c':    (299_792_458,            'm/s',   'Speed of light in vacuum'),
    'h':    (6.62607015e-34,         'J·s',   "Planck's constant"),
    'hbar': (1.054571817e-34,        'J·s',   'Reduced Planck constant ℏ'),

    # Gravity & mechanics
    'G':    (6.67430e-11,            'N·m²/kg²', 'Gravitational constant'),
    'g':    (9.80665,                'm/s²',  'Standard gravity'),
    'g0':   (9.80665,                'm/s²',  'Standard gravity (g₀)'),

    # Electromagnetism
    'e':    (1.602176634e-19,        'C',     'Elementary charge'),
    'epsilon0': (8.8541878128e-12,   'F/m',   'Permittivity of free space ε₀'),
    'mu0':  (1.25663706212e-6,       'N/A²',  'Permeability of free space μ₀'),
    'k':    (8.9875517923e9,         'N·m²/C²', "Coulomb's constant"),

    # Particles
    'me':   (9.1093837015e-31,       'kg',    'Electron rest mass'),
    'mp':   (1.67262192369e-27,      'kg',    'Proton rest mass'),
    'mn':   (1.67492749804e-27,      'kg',    'Neutron rest mass'),

    # Thermodynamics
    'kB':   (1.380649e-23,           'J/K',   'Boltzmann constant'),
    'NA':   (6.02214076e23,          'mol⁻¹', "Avogadro's number"),
    'R':    (8.314462618,            'J/(mol·K)', 'Universal gas constant'),
    'sigma':(5.670374419e-8,         'W/(m²·K⁴)', 'Stefan-Boltzmann constant σ'),

    # Atomic
    'alpha': (7.2973525693e-3,       '',      'Fine-structure constant α'),
    'Rinf': (1.0973731568160e7,      'm⁻¹',   'Rydberg constant'),
    'a0':   (5.29177210903e-11,      'm',     'Bohr radius'),
    'eV':   (1.602176634e-19,        'J',     '1 electron-volt in joules'),

    # Misc
    'F':    (96485.33212,            'C/mol', 'Faraday constant'),
    'u':    (1.66053906660e-27,      'kg',    'Atomic mass unit'),
    'atm':  (101325,                 'Pa',    'Standard atmosphere'),
    'Vm':   (22.41396954e-3,         'm³/mol','Molar volume of ideal gas at STP'),
}

def lookup_constant(name):
    """Look up a physical constant by name or symbol."""
    # Direct match
    key = name.strip()
    if key in CONSTANTS:
        val, unit, desc = CONSTANTS[key]
        return _fmt_const(key, val, unit, desc)

    # Search by description
    nl = name.lower()
    for k, (val, unit, desc) in CONSTANTS.items():
        if nl in desc.lower() or nl in k.lower():
            return _fmt_const(k, val, unit, desc)

    return None


def _fmt_const(key, val, unit, desc):
    if isinstance(val, float):
        v_str = f"{val:.6e}" if abs(val) < 0.001 or abs(val) > 1e6 else f"{val}"
    else:
        v_str = str(val)
    unit_str = f"  [{unit}]" if unit else ""
    return f"{desc} ({key}) = {v_str}{unit_str}"


def list_constants(domain=None):
    """List all constants, optionally filtered."""
    groups = {
        'light':   ['c', 'h', 'hbar'],
        'gravity': ['G', 'g', 'g0'],
        'em':      ['e', 'epsilon0', 'mu0', 'k'],
        'particles':['me', 'mp', 'mn'],
        'thermo':  ['kB', 'NA', 'R', 'sigma'],
        'atomic':  ['alpha', 'Rinf', 'a0', 'eV', 'F', 'u'],
        'misc':    ['atm', 'Vm'],
    }
    if domain and domain in groups:
        keys = groups[domain]
    else:
        keys = list(CONSTANTS.keys())
    return "\n".join(_fmt_const(k, *CONSTANTS[k]) for k in keys if k in CONSTANTS)


# ─────────────────────────────────────────────────────────────────────────────
# UNIT-AWARE FORMULA SOLVER
# Approach: define each formula symbolically, substitute knowns, solve for unknown
# ─────────────────────────────────────────────────────────────────────────────

# Symbol pool
_S = {}
def _sym(name):
    if name not in _S:
        _S[name] = sp.Symbol(name, real=True)
    return _S[name]


# Each formula: (sympy equation, {symbol: (description, unit)})
FORMULAS = {}

def _reg(name, eq_str, var_info, domain='physics'):
    """Register a formula."""
    # Only inject constants that are NOT formula variables
    local = {k: _sym(k) for k in var_info}  # formula vars as symbols first
    # Add physical constants only if they are NOT formula variables
    for cname, (cval, _, _) in CONSTANTS.items():
        if cname not in var_info:  # don't override formula variables
            local[cname] = sp.Float(cval)
    try:
        lhs, rhs = eq_str.split('=', 1)
        eq = sp.Eq(sp.sympify(lhs.strip(), locals=local),
                   sp.sympify(rhs.strip(), locals=local))
    except Exception:
        return
    FORMULAS[name] = {
        'eq': eq,
        'vars': var_info,
        'domain': domain,
        'eq_str': eq_str,
    }


# ── MECHANICS ──────────────────────────────────────────────────────────────

_reg('newton_second',   'F = m * a',
     {'F':('Force','N'), 'm':('Mass','kg'), 'a':('Acceleration','m/s²')})

_reg('weight',          'W = m * g',
     {'W':('Weight','N'), 'm':('Mass','kg'), 'g':('Gravitational acceleration','m/s²')})

_reg('kinematic_v',     'v = u + a * t',
     {'v':('Final velocity','m/s'), 'u':('Initial velocity','m/s'),
      'a':('Acceleration','m/s²'), 't':('Time','s')})

_reg('kinematic_s',     's = u*t + (1/2)*a*t**2',
     {'s':('Displacement','m'), 'u':('Initial velocity','m/s'),
      'a':('Acceleration','m/s²'), 't':('Time','s')})

_reg('kinematic_v2',    'v**2 = u**2 + 2*a*s',
     {'v':('Final velocity','m/s'), 'u':('Initial velocity','m/s'),
      'a':('Acceleration','m/s²'), 's':('Displacement','m')})

_reg('momentum',        'p = m * v',
     {'p':('Momentum','kg·m/s'), 'm':('Mass','kg'), 'v':('Velocity','m/s')})

_reg('kinetic_energy',  'KE = (1/2) * m * v**2',
     {'KE':('Kinetic energy','J'), 'm':('Mass','kg'), 'v':('Velocity','m/s')})

_reg('potential_energy','PE = m * g * h',
     {'PE':('Potential energy','J'), 'm':('Mass','kg'),
      'g':('Gravitational acceleration','m/s²'), 'h':('Height','m')})

_reg('work',            'W = F * d * cos_theta',
     {'W':('Work','J'), 'F':('Force','N'), 'd':('Distance','m'),
      'cos_theta':('cos(θ)','')})

_reg('power',           'P = W / t',
     {'P':('Power','W'), 'W':('Work','J'), 't':('Time','s')})

_reg('power_fv',        'P = F * v',
     {'P':('Power','W'), 'F':('Force','N'), 'v':('Velocity','m/s')})

_reg('torque',          'tau = r * F',
     {'tau':('Torque','N·m'), 'r':('Moment arm','m'), 'F':('Force','N')})

_reg('centripetal',     'Fc = m * v**2 / r',
     {'Fc':('Centripetal force','N'), 'm':('Mass','kg'),
      'v':('Speed','m/s'), 'r':('Radius','m')})

_reg('angular_velocity','omega = v / r',
     {'omega':('Angular velocity','rad/s'), 'v':('Speed','m/s'), 'r':('Radius','m')})

# ── GRAVITATION ─────────────────────────────────────────────────────────────

_reg('gravity_force',   'Fg = G * m1 * m2 / r**2',
     {'Fg':('Gravitational force','N'), 'G':('Gravitational constant','N·m²/kg²'),
      'm1':('Mass 1','kg'), 'm2':('Mass 2','kg'), 'r':('Distance','m')})

_reg('escape_velocity', 've = sqrt(2 * G * M / r)',
     {'ve':('Escape velocity','m/s'), 'G':('Gravitational constant','N·m²/kg²'),
      'M':('Mass of body','kg'), 'r':('Radius','m')})

_reg('orbital_velocity','vo = sqrt(G * M / r)',
     {'vo':('Orbital velocity','m/s'), 'G':('Gravitational constant','N·m²/kg²'),
      'M':('Mass of body','kg'), 'r':('Orbital radius','m')})

_reg('orbital_period',  'T = 2 * pi * sqrt(r**3 / (G * M))',
     {'T':('Orbital period','s'), 'r':('Orbital radius','m'),
      'G':('Gravitational constant','N·m²/kg²'), 'M':('Mass of body','kg')})

_reg('surface_gravity', 'gs = G * M / r**2',
     {'gs':('Surface gravity','m/s²'), 'G':('Gravitational constant','N·m²/kg²'),
      'M':('Mass','kg'), 'r':('Radius','m')})

# ── THERMODYNAMICS ───────────────────────────────────────────────────────────

_reg('heat',            'Q = m * c_sp * dT',
     {'Q':('Heat','J'), 'm':('Mass','kg'), 'c_sp':('Specific heat capacity','J/(kg·K)'),
      'dT':('Temperature change','K')})

_reg('ideal_gas',       'P * V = n * R * T',
     {'P':('Pressure','Pa'), 'V':('Volume','m³'), 'n':('Moles','mol'),
      'R':('Gas constant','J/(mol·K)'), 'T':('Temperature','K')})

_reg('carnot',          'eta = 1 - Tc / Th',
     {'eta':('Efficiency',''), 'Tc':('Cold temperature','K'), 'Th':('Hot temperature','K')})

_reg('thermal_expansion','dL = alpha_t * L0 * dT',
     {'dL':('Length change','m'), 'alpha_t':('Thermal expansion coefficient','K⁻¹'),
      'L0':('Original length','m'), 'dT':('Temperature change','K')})

_reg('stefan_boltzmann', 'P_rad = sigma * A * T**4',
     {'P_rad':('Radiated power','W'), 'sigma':('Stefan-Boltzmann constant','W/(m²·K⁴)'),
      'A':('Surface area','m²'), 'T':('Temperature','K')})

# ── WAVES & OPTICS ───────────────────────────────────────────────────────────

_reg('wave_speed',      'v = f * lam',
     {'v':('Wave speed','m/s'), 'f':('Frequency','Hz'), 'lam':('Wavelength','m')})

_reg('period_freq',     'T = 1 / f',
     {'T':('Period','s'), 'f':('Frequency','Hz')})

_reg('photon_energy_f', 'E = h * f',
     {'E':('Photon energy','J'), 'h':("Planck's constant",'J·s'), 'f':('Frequency','Hz')})

_reg('photon_energy_l', 'E = h * c / lam',
     {'E':('Photon energy','J'), 'h':("Planck's constant",'J·s'),
      'c':('Speed of light','m/s'), 'lam':('Wavelength','m')})

_reg('snell',           'n1 * sin_i = n2 * sin_r',
     {'n1':('Index of refraction 1',''), 'sin_i':('sin(θ_incident)',''),
      'n2':('Index of refraction 2',''), 'sin_r':('sin(θ_refracted)','')})

_reg('lens',            '1/f_lens = 1/v_lens + 1/u_lens',
     {'f_lens':('Focal length','m'), 'v_lens':('Image distance','m'),
      'u_lens':('Object distance','m')})

_reg('mirror',          '1/f_mirror = 1/v_m + 1/u_m',
     {'f_mirror':('Focal length','m'), 'v_m':('Image distance','m'),
      'u_m':('Object distance','m')})

_reg('doppler',         'f_obs = f_src * (v_sound + v_obs) / (v_sound - v_src)',
     {'f_obs':('Observed frequency','Hz'), 'f_src':('Source frequency','Hz'),
      'v_sound':('Speed of sound','m/s'), 'v_obs':('Observer velocity','m/s'),
      'v_src':('Source velocity','m/s')})

# ── ELECTROMAGNETISM ─────────────────────────────────────────────────────────

_reg('coulomb',         'F_e = k * q1 * q2 / r**2',
     {'F_e':('Electrostatic force','N'), 'k':("Coulomb's constant",'N·m²/C²'),
      'q1':('Charge 1','C'), 'q2':('Charge 2','C'), 'r':('Distance','m')})

_reg('electric_field',  'E_field = F_e / q',
     {'E_field':('Electric field','N/C'), 'F_e':('Force','N'), 'q':('Charge','C')})

_reg('ohm',             'V = I * Rr',
     {'V':('Voltage','V'), 'I':('Current','A'), 'Rr':('Resistance','Ω')})

_reg('power_elec',      'P_e = V * I',
     {'P_e':('Electrical power','W'), 'V':('Voltage','V'), 'I':('Current','A')})

_reg('power_elec_r',    'P_e = I**2 * Rr',
     {'P_e':('Electrical power','W'), 'I':('Current','A'), 'Rr':('Resistance','Ω')})

_reg('capacitance',     'Q_c = C_cap * V',
     {'Q_c':('Charge','C'), 'C_cap':('Capacitance','F'), 'V':('Voltage','V')})

_reg('energy_capacitor','E_cap = (1/2) * C_cap * V**2',
     {'E_cap':('Energy stored','J'), 'C_cap':('Capacitance','F'), 'V':('Voltage','V')})

_reg('faraday_ind',     'emf = N_turns * dPhi / dt',
     {'emf':('EMF','V'), 'N_turns':('Number of turns',''), 'dPhi':('Flux change','Wb'), 'dt':('Time','s')})

# ── QUANTUM MECHANICS ────────────────────────────────────────────────────────

_reg('de_broglie',      'lam = h / (m * v)',
     {'lam':('de Broglie wavelength','m'), 'h':("Planck's constant",'J·s'),
      'm':('Mass','kg'), 'v':('Velocity','m/s')})

_reg('hydrogen_energy', 'En = -13.6 / n**2',
     {'En':('Energy level','eV'), 'n':('Principal quantum number','')})

_reg('photoelectric',   'KE_max = h * f - phi',
     {'KE_max':('Max kinetic energy','J'), 'h':("Planck's constant",'J·s'),
      'f':('Frequency','Hz'), 'phi':('Work function','J')})

# ── SPECIAL RELATIVITY ───────────────────────────────────────────────────────

_reg('mass_energy',     'E_rest = m * c**2',
     {'E_rest':('Rest energy','J'), 'm':('Mass','kg'), 'c':('Speed of light','m/s')})

_reg('lorentz',         'gamma = 1 / sqrt(1 - v**2/c**2)',
     {'gamma':('Lorentz factor',''), 'v':('Velocity','m/s'), 'c':('Speed of light','m/s')})

_reg('time_dilation',   't_proper = t_observed / gamma',
     {'t_proper':('Proper time','s'), 't_observed':('Observed time','s'), 'gamma':('Lorentz factor','')})

_reg('length_contract', 'L_obs = L0 * sqrt(1 - v**2/c**2)',
     {'L_obs':('Observed length','m'), 'L0':('Proper length','m'),
      'v':('Velocity','m/s'), 'c':('Speed of light','m/s')})

# ── FLUID MECHANICS ──────────────────────────────────────────────────────────

_reg('hydrostatic',     'P_hyd = rho * g * depth',
     {'P_hyd':('Hydrostatic pressure','Pa'), 'rho':('Fluid density','kg/m³'),
      'g':('Gravity','m/s²'), 'depth':('Depth','m')})

_reg('buoyancy',        'Fb = rho * V_sub * g',
     {'Fb':('Buoyant force','N'), 'rho':('Fluid density','kg/m³'),
      'V_sub':('Submerged volume','m³'), 'g':('Gravity','m/s²')})

_reg('bernoulli',       'P1 + (1/2)*rho*v1**2 + rho*g*h1 = P2 + (1/2)*rho*v2**2 + rho*g*h2',
     {'P1':('Pressure 1','Pa'), 'rho':('Fluid density','kg/m³'),
      'v1':('Velocity 1','m/s'), 'g':('Gravity','m/s²'), 'h1':('Height 1','m'),
      'P2':('Pressure 2','Pa'), 'v2':('Velocity 2','m/s'), 'h2':('Height 2','m')})

_reg('reynolds',        'Re = rho * v_flow * L_char / mu_visc',
     {'Re':('Reynolds number',''), 'rho':('Density','kg/m³'),
      'v_flow':('Flow velocity','m/s'), 'L_char':('Characteristic length','m'),
      'mu_visc':('Dynamic viscosity','Pa·s')})

# ── AEROSPACE ────────────────────────────────────────────────────────────────

_reg('tsiolkovsky',     'delta_v = Isp * g0 * ln_mr',
     {'delta_v':('Delta-v','m/s'), 'Isp':('Specific impulse','s'),
      'g0':('Standard gravity','m/s²'), 'ln_mr':('ln(m0/mf)','')})

_reg('lift',            'L_aero = (1/2) * rho * v_air**2 * CL * A_wing',
     {'L_aero':('Lift force','N'), 'rho':('Air density','kg/m³'),
      'v_air':('Airspeed','m/s'), 'CL':('Lift coefficient',''), 'A_wing':('Wing area','m²')})

_reg('drag',            'D_aero = (1/2) * rho * v_air**2 * CD * A_frontal',
     {'D_aero':('Drag force','N'), 'rho':('Air density','kg/m³'),
      'v_air':('Airspeed','m/s'), 'CD':('Drag coefficient',''), 'A_frontal':('Frontal area','m²')})

_reg('mach',            'Ma = v_aircraft / v_sound',
     {'Ma':('Mach number',''), 'v_aircraft':('Aircraft speed','m/s'),
      'v_sound':('Speed of sound','m/s')})

_reg('vis_viva',        'v_orb**2 = G * M * (2/r_orb - 1/a_semi)',
     {'v_orb':('Orbital speed','m/s'), 'G':('Gravitational constant','N·m²/kg²'),
      'M':('Central body mass','kg'), 'r_orb':('Current radius','m'),
      'a_semi':('Semi-major axis','m')})


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA SOLVER
# Give known variable values → solve for unknown
# ─────────────────────────────────────────────────────────────────────────────

def solve_formula(formula_name, known_values):
    """
    Solve a physics formula for the unknown variable.
    
    formula_name: string key from FORMULAS dict
    known_values: dict of {variable_name: numeric_value}
    
    Returns: formatted result string
    """
    if formula_name not in FORMULAS:
        # Try fuzzy match
        matches = [k for k in FORMULAS if formula_name.lower() in k.lower()]
        if len(matches) == 1:
            formula_name = matches[0]
        elif len(matches) > 1:
            return f"Ambiguous: {matches}"
        else:
            return f"Unknown formula: {formula_name}"

    entry = FORMULAS[formula_name]
    eq = entry['eq']
    var_info = entry['vars']

    # Find the unknown
    unknowns = [v for v in var_info if v not in known_values]

    if len(unknowns) == 0:
        return "All variables provided — nothing to solve for."
    if len(unknowns) > 1:
        return f"Too many unknowns: {unknowns}. Provide all but one."

    unknown = unknowns[0]
    unknown_sym = _sym(unknown)

    # Build substitution dict
    subs = {}
    for var, val in known_values.items():
        if var in var_info:
            subs[_sym(var)] = sp.Float(val)
        elif var in CONSTANTS:
            subs[_sym(var)] = sp.Float(CONSTANTS[var][0])

    # Auto-inject constants that appear in var_info but are not provided AND not the unknown
    for var in var_info:
        if var not in known_values and var != unknown and var in CONSTANTS:
            subs[_sym(var)] = sp.Float(CONSTANTS[var][0])

    # Substitute known values into equation
    eq_subst = eq.subs(subs)

    # Solve for unknown
    try:
        solutions = sp.solve(eq_subst, unknown_sym)
    except Exception as e:
        return f"Could not solve: {e}"

    if not solutions:
        return "No solution found."

    # Pick physically meaningful solution (positive if possible)
    sol = solutions[0]
    if len(solutions) > 1:
        positive = [s for s in solutions if s.is_real and float(s.evalf()) > 0]
        if positive:
            sol = positive[0]

    # Format result
    sol_simplified = simplify(sol)
    try:
        val = float(sol_simplified.evalf())
    except Exception:
        return f"{unknown} = {sol_simplified}"

    desc, unit = var_info[unknown]
    unit_str = f" {unit}" if unit else ""

    # Simple decimal format - avoid nsimplify garbage for physics
    if abs(val) > 1e10 or abs(val) < 1e-6:
        result_str = f"{val:.6e}"
    elif val == int(val):
        result_str = str(int(val))
    else:
        result_str = f"{val:.6g}"

    # Show the formula and solution
    lines = [
        f"Formula: {entry['eq_str']}",
        f"  → {unknown} = {result_str}{unit_str}",
        f"     ({desc})",
    ]

    # Show substitutions
    sub_parts = [f"{k} = {v}" for k, v in sorted(known_values.items())]
    lines.append(f"  Given: {',  '.join(sub_parts)}")

    return "\n".join(lines)


def _clean(s):
    return s.replace('**','^').replace('sqrt(','√(').replace('pi','π')


def list_formulas(domain=None):
    """List available formulas."""
    domains = {
        'mechanics':  ['newton_second','weight','kinematic_v','kinematic_s','kinematic_v2',
                       'momentum','kinetic_energy','potential_energy','work','power','power_fv',
                       'torque','centripetal','angular_velocity'],
        'gravity':    ['gravity_force','escape_velocity','orbital_velocity','orbital_period','surface_gravity'],
        'thermo':     ['heat','ideal_gas','carnot','thermal_expansion','stefan_boltzmann'],
        'waves':      ['wave_speed','period_freq','photon_energy_f','photon_energy_l','snell','lens','mirror','doppler'],
        'em':         ['coulomb','electric_field','ohm','power_elec','power_elec_r','capacitance','energy_capacitor','faraday_ind'],
        'quantum':    ['de_broglie','hydrogen_energy','photoelectric'],
        'relativity': ['mass_energy','lorentz','time_dilation','length_contract'],
        'fluid':      ['hydrostatic','buoyancy','bernoulli','reynolds'],
        'aerospace':  ['tsiolkovsky','lift','drag','mach','vis_viva'],
    }
    if domain and domain in domains:
        keys = domains[domain]
    else:
        keys = [k for keys in domains.values() for k in keys]

    lines = []
    for k in keys:
        if k in FORMULAS:
            e = FORMULAS[k]
            var_list = ", ".join(e['vars'].keys())
            lines.append(f"  {k:<22}  {e['eq_str']:<35}  [{var_list}]")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA LOOKUP  (by description or equation)
# ─────────────────────────────────────────────────────────────────────────────

def find_formula(query):
    """Find a formula by keyword."""
    ql = query.lower()
    matches = []
    for name, entry in FORMULAS.items():
        if (ql in name.lower() or ql in entry['eq_str'].lower() or
                any(ql in desc.lower() for desc, _ in entry['vars'].values())):
            matches.append((name, entry))
    if not matches:
        return f"No formula found for: {query}"
    lines = [f"Formulas matching '{query}':"]
    for name, entry in matches[:8]:
        lines.append(f"  {name}: {entry['eq_str']}")
        lines.append(f"    Variables: " + ", ".join(
            f"{v} ({d})" for v, (d, u) in entry['vars'].items()))
    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# EXTENDED FORMULA SET — Phase 6 additions
import math as math  # needed by new formulas
# ─────────────────────────────────────────────────────────────────────────────

FORMULAS.update({

    # ── Fluid dynamics ───────────────────────────────────────────────────────
    "poiseuille": {
        "name": "Poiseuille's Law (pipe flow)",
        "formula": "Q = π r^4 ΔP / (8 η L)",
        "vars": {"Q":"volumetric_flow_rate m^3/s", "r":"pipe_radius m",
                 "dP":"pressure_difference Pa", "eta":"dynamic_viscosity Pa·s", "L":"pipe_length m"},
        "solve": lambda v: {
            "Q": math.pi * v["r"]**4 * v["dP"] / (8 * v["eta"] * v["L"]),
            "dP": 8 * v["Q"] * v["eta"] * v["L"] / (math.pi * v["r"]**4),
            "r": (8 * v["Q"] * v["eta"] * v["L"] / (math.pi * v["dP"]))**0.25,
        }
    },
    "stokes_drag": {
        "name": "Stokes' Drag (sphere)",
        "formula": "F = 6π η r v",
        "vars": {"F":"drag_force N", "eta":"dynamic_viscosity Pa·s",
                 "r":"sphere_radius m", "v":"velocity m/s"},
        "solve": lambda v: {
            "F": 6 * math.pi * v["eta"] * v["r"] * v["v"],
            "v": v["F"] / (6 * math.pi * v["eta"] * v["r"]),
            "r": v["F"] / (6 * math.pi * v["eta"] * v["v"]),
        }
    },
    "continuity": {
        "name": "Continuity Equation (incompressible flow)",
        "formula": "A₁v₁ = A₂v₂",
        "vars": {"A1":"cross_section_area_1 m^2", "v1":"velocity_1 m/s",
                 "A2":"cross_section_area_2 m^2", "v2":"velocity_2 m/s"},
        "solve": lambda v: {
            "v2": v["A1"] * v["v1"] / v["A2"],
            "v1": v["A2"] * v["v2"] / v["A1"],
            "A2": v["A1"] * v["v1"] / v["v2"],
        }
    },

    # ── Thermodynamics ───────────────────────────────────────────────────────
    "entropy_heat": {
        "name": "Entropy Change (heat transfer)",
        "formula": "ΔS = Q / T",
        "vars": {"dS":"entropy_change J/K", "Q":"heat_transferred J", "T":"temperature K"},
        "solve": lambda v: {
            "dS": v["Q"] / v["T"],
            "Q":  v["dS"] * v["T"],
            "T":  v["Q"] / v["dS"],
        }
    },
    "stefan_total": {
        "name": "Stefan-Boltzmann Total Power",
        "formula": "P = ε σ A T^4",
        "vars": {"P":"power W", "epsilon":"emissivity (0–1)",
                 "A":"area m^2", "T":"temperature K"},
        "solve": lambda v: {
            "P": v.get("epsilon",1) * 5.67e-8 * v["A"] * v["T"]**4,
            "T": (v["P"] / (v.get("epsilon",1) * 5.67e-8 * v["A"]))**0.25,
        }
    },
    "adiabatic": {
        "name": "Adiabatic Process (ideal gas)",
        "formula": "T₁V₁^(γ-1) = T₂V₂^(γ-1)",
        "vars": {"T1":"initial_temperature K", "V1":"initial_volume m^3",
                 "T2":"final_temperature K", "V2":"final_volume m^3",
                 "gamma":"heat_capacity_ratio (1.4 for diatomic)"},
        "solve": lambda v: {
            "T2": v["T1"] * (v["V1"]/v["V2"])**(v.get("gamma",1.4)-1),
            "V2": v["V1"] * (v["T1"]/v["T2"])**(1/(v.get("gamma",1.4)-1)),
        }
    },

    # ── Waves & Optics ───────────────────────────────────────────────────────
    "bragg": {
        "name": "Bragg's Law (X-ray diffraction)",
        "formula": "2d sin(θ) = nλ",
        "vars": {"d":"lattice_spacing m", "theta":"angle rad",
                 "n":"diffraction_order (integer)", "lam":"wavelength m"},
        "solve": lambda v: {
            "lam": 2 * v["d"] * math.sin(math.radians(v["theta"])) / v.get("n",1),
            "d":   v.get("n",1) * v["lam"] / (2 * math.sin(math.radians(v["theta"]))),
            "theta": math.degrees(math.asin(v.get("n",1) * v["lam"] / (2 * v["d"]))),
        }
    },
    "diffraction_grating": {
        "name": "Diffraction Grating",
        "formula": "d sin(θ) = mλ",
        "vars": {"d":"grating_spacing m", "theta":"angle deg",
                 "m":"order (integer)", "lam":"wavelength m"},
        "solve": lambda v: {
            "lam": v["d"] * math.sin(math.radians(v["theta"])) / v.get("m",1),
            "theta": math.degrees(math.asin(v.get("m",1) * v["lam"] / v["d"])),
            "d": v.get("m",1) * v["lam"] / math.sin(math.radians(v["theta"])),
        }
    },
    "thin_film": {
        "name": "Thin Film Interference (constructive)",
        "formula": "2nt cos(θ) = (m + ½)λ",
        "vars": {"n":"refractive_index", "t":"film_thickness m",
                 "theta":"angle deg", "m":"order (integer)", "lam":"wavelength m"},
        "solve": lambda v: {
            "lam": 2 * v["n"] * v["t"] * math.cos(math.radians(v.get("theta",0))) / (v.get("m",0)+0.5),
            "t":   (v.get("m",0)+0.5) * v["lam"] / (2 * v["n"] * math.cos(math.radians(v.get("theta",0)))),
        }
    },

    # ── Electromagnetism ─────────────────────────────────────────────────────
    "magnetic_force_wire": {
        "name": "Magnetic Force on Current-Carrying Wire",
        "formula": "F = BIL sin(θ)",
        "vars": {"F":"force N", "B":"magnetic_field T",
                 "I":"current A", "L":"wire_length m", "theta":"angle deg"},
        "solve": lambda v: {
            "F": v["B"] * v["I"] * v["L"] * math.sin(math.radians(v.get("theta",90))),
            "B": v["F"] / (v["I"] * v["L"] * math.sin(math.radians(v.get("theta",90)))),
            "I": v["F"] / (v["B"] * v["L"] * math.sin(math.radians(v.get("theta",90)))),
        }
    },
    "solenoid": {
        "name": "Solenoid Magnetic Field",
        "formula": "B = μ₀ n I",
        "vars": {"B":"magnetic_field T", "n":"turns_per_meter 1/m", "I":"current A"},
        "solve": lambda v: dict(
            [("B", 4*math.pi*1e-7 * v["n"] * v["I"]) if "n" in v and "I" in v else (),
             ("I", v["B"] / (4*math.pi*1e-7 * v["n"])) if "B" in v and "n" in v else (),
             ("n", v["B"] / (4*math.pi*1e-7 * v["I"])) if "B" in v and "I" in v else ()]
        )
    },
    "RC_time": {
        "name": "RC Circuit Time Constant",
        "formula": "τ = RC",
        "vars": {"tau":"time_constant s", "R":"resistance Ω", "C":"capacitance F"},
        "solve": lambda v: {k:val for k,val in [
            ("tau", v["R"]*v["C"]) if "R" in v and "C" in v else ("",None),
            ("R", v["tau"]/v["C"]) if "tau" in v and "C" in v else ("",None),
            ("C", v["tau"]/v["R"]) if "tau" in v and "R" in v else ("",None),
        ] if k}
    },
    "RL_time": {
        "name": "RL Circuit Time Constant",
        "formula": "τ = L/R",
        "vars": {"tau":"time_constant s", "L":"inductance H", "R":"resistance Ω"},
        "solve": lambda v: {k:val for k,val in [
            ("tau", v["L"]/v["R"]) if "L" in v and "R" in v else ("",None),
            ("L", v["tau"]*v["R"]) if "tau" in v and "R" in v else ("",None),
            ("R", v["L"]/v["tau"]) if "L" in v and "tau" in v else ("",None),
        ] if k}
    },
    "resonant_freq": {
        "name": "LC Circuit Resonant Frequency",
        "formula": "f = 1 / (2π√(LC))",
        "vars": {"f":"frequency Hz", "L":"inductance H", "C":"capacitance F"},
        "solve": lambda v: {k:val for k,val in [
            ("f", 1/(2*math.pi*math.sqrt(v["L"]*v["C"]))) if "L" in v and "C" in v else ("",None),
            ("L", 1/(4*math.pi**2*v["f"]**2*v["C"])) if "f" in v and "C" in v else ("",None),
            ("C", 1/(4*math.pi**2*v["f"]**2*v["L"])) if "f" in v and "L" in v else ("",None),
        ] if k}
    },

    # ── Nuclear & Quantum ────────────────────────────────────────────────────
    "binding_energy": {
        "name": "Nuclear Binding Energy per Nucleon (semi-empirical)",
        "formula": "B/A ≈ aV - aS A^(-1/3) - aC Z² A^(-4/3) - aA (A-2Z)²/A²",
        "vars": {"A":"mass_number", "Z":"atomic_number"},
        "solve": lambda v: {
            "B_per_A": (15.75*v["A"] - 17.8*v["A"]**(2/3)
                        - 0.711*v["Z"]**2 * v["A"]**(-1/3)
                        - 23.7*(v["A"]-2*v["Z"])**2 / v["A"]) / v["A"],
        }
    },
    "schrodinger_particle_box": {
        "name": "Particle in a Box Energy Levels",
        "formula": "Eₙ = n²h²/(8mL²)",
        "vars": {"n":"quantum_number (integer)", "m":"particle_mass kg", "L":"box_length m"},
        "solve": lambda v: {
            "E": v["n"]**2 * (6.626e-34)**2 / (8 * v["m"] * v["L"]**2),
        }
    },
    "bohr_radius": {
        "name": "Hydrogen Orbit Radius (Bohr model)",
        "formula": "rₙ = n² a₀",
        "vars": {"n": "principal_quantum_number", "rn": "orbital_radius m"},
        "solve": lambda v: {
            "rn": v["n"]**2 * 5.29177e-11,
            "n":  (v["rn"] / 5.29177e-11)**0.5,
        }
    },

    # ── Mechanics ────────────────────────────────────────────────────────────
    "simple_harmonic": {
        "name": "Simple Harmonic Motion",
        "formula": "x = A cos(ωt + φ)",
        "vars": {"A":"amplitude m", "omega":"angular_frequency rad/s",
                 "t":"time s", "phi":"phase_angle rad"},
        "solve": lambda v: {
            "x":  v["A"] * math.cos(v["omega"]*v["t"] + v.get("phi",0)),
            "omega": math.sqrt(v.get("k",1)/v.get("m",1)),
        }
    },
    "elastic_pe": {
        "name": "Elastic Potential Energy",
        "formula": "PE = ½kx²",
        "vars": {"PE":"potential_energy J", "k":"spring_constant N/m", "x":"displacement m"},
        "solve": lambda v: {k:val for k,val in [
            ("PE", 0.5*v["k"]*v["x"]**2) if "k" in v and "x" in v else ("",None),
            ("x", math.sqrt(2*v["PE"]/v["k"])) if "PE" in v and "k" in v else ("",None),
            ("k", 2*v["PE"]/v["x"]**2) if "PE" in v and "x" in v else ("",None),
        ] if k}
    },
    "angular_momentum": {
        "name": "Angular Momentum",
        "formula": "L = Iω",
        "vars": {"L":"angular_momentum kg·m²/s", "I":"moment_of_inertia kg·m²",
                 "omega":"angular_velocity rad/s"},
        "solve": lambda v: {k:val for k,val in [
            ("L", v["I"]*v["omega"]) if "I" in v and "omega" in v else ("",None),
            ("I", v["L"]/v["omega"]) if "L" in v and "omega" in v else ("",None),
            ("omega", v["L"]/v["I"]) if "L" in v and "I" in v else ("",None),
        ] if k}
    },
    "kepler_third": {
        "name": "Kepler's Third Law",
        "formula": "T² = (4π²/GM) r³",
        "vars": {"T":"orbital_period s", "r":"semi_major_axis m", "M":"central_mass kg"},
        "solve": lambda v: {k:val for k,val in [
            ("T", 2*math.pi * math.sqrt(v["r"]**3 / (6.674e-11 * v["M"]))) if "r" in v and "M" in v else ("",None),
            ("r", (6.674e-11*v["M"]*(v["T"]/(2*math.pi))**2)**(1/3)) if "M" in v and "T" in v else ("",None),
            ("M", 4*math.pi**2*v["r"]**3 / (6.674e-11*v["T"]**2)) if "r" in v and "T" in v else ("",None),
        ] if k}
    },
    "rotational_ke": {
        "name": "Rotational Kinetic Energy",
        "formula": "KE = ½Iω²",
        "vars": {"KE":"kinetic_energy J", "I":"moment_of_inertia kg·m²",
                 "omega":"angular_velocity rad/s"},
        "solve": lambda v: {k:val for k,val in [
            ("KE", 0.5*v["I"]*v["omega"]**2) if "I" in v and "omega" in v else ("",None),
            ("I", 2*v["KE"]/v["omega"]**2) if "KE" in v and "omega" in v else ("",None),
            ("omega", math.sqrt(2*v["KE"]/v["I"])) if "KE" in v and "I" in v else ("",None),
        ] if k}
    },
    "impulse": {
        "name": "Impulse-Momentum Theorem",
        "formula": "J = FΔt = Δp",
        "vars": {"J":"impulse N·s", "F":"force N", "dt":"time_interval s",
                 "dp":"momentum_change kg·m/s"},
        "solve": lambda v: {k:val for k,val in [
            ("J", v["F"]*v["dt"]) if "F" in v and "dt" in v else ("",None),
            ("F", v["J"]/v["dt"]) if "J" in v and "dt" in v else ("",None),
            ("dt", v["J"]/v["F"]) if "J" in v and "F" in v else ("",None),
        ] if k}
    },
    "specific_heat_q": {
        "name": "Heat Capacity / Specific Heat",
        "formula": "Q = mcΔT",
        "vars": {"Q":"heat J", "m":"mass kg", "c":"specific_heat J/(kg·K)",
                 "dT":"temperature_change K"},
        "solve": lambda v: {k:val for k,val in [
            ("Q", v["m"]*v["c"]*v["dT"]) if all(x in v for x in ["m","c","dT"]) else ("",None),
            ("dT", v["Q"]/(v["m"]*v["c"])) if all(x in v for x in ["Q","m","c"]) else ("",None),
            ("m", v["Q"]/(v["c"]*v["dT"])) if all(x in v for x in ["Q","c","dT"]) else ("",None),
            ("c", v["Q"]/(v["m"]*v["dT"])) if all(x in v for x in ["Q","m","dT"]) else ("",None),
        ] if k}
    },
    "latent_heat": {
        "name": "Latent Heat",
        "formula": "Q = mL",
        "vars": {"Q":"heat J", "m":"mass kg", "L":"latent_heat J/kg"},
        "solve": lambda v: {k:val for k,val in [
            ("Q", v["m"]*v["L"]) if "m" in v and "L" in v else ("",None),
            ("m", v["Q"]/v["L"]) if "Q" in v and "L" in v else ("",None),
            ("L", v["Q"]/v["m"]) if "Q" in v and "m" in v else ("",None),
        ] if k}
    },
    "thermal_resistance": {
        "name": "Thermal Resistance (conduction)",
        "formula": "R_th = L / (kA)",
        "vars": {"R_th":"thermal_resistance K/W", "L":"thickness m",
                 "k":"thermal_conductivity W/(m·K)", "A":"area m^2"},
        "solve": lambda v: {k:val for k,val in [
            ("R_th", v["L"]/(v["k"]*v["A"])) if all(x in v for x in ["L","k","A"]) else ("",None),
            ("L", v["R_th"]*v["k"]*v["A"]) if all(x in v for x in ["R_th","k","A"]) else ("",None),
            ("k", v["L"]/(v["R_th"]*v["A"])) if all(x in v for x in ["L","R_th","A"]) else ("",None),
        ] if k}
    },
})


# ─────────────────────────────────────────────────────────────────────────────
# PATCH — Fix solve_formula for legacy 'solve'-style formulas
#         Add electrochemistry, nuclear, and quantum-stat-mech formulas
# ─────────────────────────────────────────────────────────────────────────────

_orig_solve_formula = solve_formula

def solve_formula(formula_name, known_values):
    """Patched: handles legacy 'solve' lambdas AND sympy 'eq' formulas."""
    if formula_name in FORMULAS:
        entry = FORMULAS[formula_name]
        # Legacy: has 'solve' lambda, not 'eq'
        if 'solve' in entry and 'eq' not in entry:
            try:
                result = entry['solve'](known_values)
                return result
            except Exception as e:
                return f"Error evaluating {formula_name}: {e}"
    return _orig_solve_formula(formula_name, known_values)


# New formula domains
import math as _math

_NEW_FORMULAS = {
    # ── Electrochemistry ─────────────────────────────────────────────────────
    "nernst": {
        "name": "Nernst Equation (cell potential)",
        "formula": "E = E° − (RT/nF)·ln(Q)",
        "vars": {"E0": "standard_potential V", "n": "electrons_transferred",
                 "Q": "reaction_quotient", "T": "temperature K"},
        "solve": lambda kv: (
            lambda E0, n, Q, T=298.15:
                f"Nernst Equation:\n"
                f"  E° = {E0} V,  n = {n},  Q = {Q},  T = {T} K\n"
                f"  E = E° − (RT/nF)·ln(Q)\n"
                f"  E = {E0} − (8.314·{T})/({n}·96485) · ln({Q})\n"
                f"  E = {E0:.4f} − {8.314*T/(n*96485):.6f} · {_math.log(Q):.4f}\n"
                f"  E = {E0 - (8.314*T/(n*96485))*_math.log(Q):.4f} V"
        )(float(kv.get("E0",0)), float(kv.get("n",1)),
          float(kv.get("Q",1)), float(kv.get("T",298.15))),
    },
    "faraday_electrolysis": {
        "name": "Faraday's Laws (electrolysis)",
        "formula": "m = (I·t·M) / (n·F)",
        "vars": {"I": "current A", "t": "time s", "M": "molar_mass g/mol",
                 "n": "electrons_transferred", "F": "Faraday_constant 96485 C/mol"},
        "solve": lambda kv: (
            lambda I, t, n, M=1:
                f"Faraday Electrolysis:\n"
                f"  I = {I} A,  t = {t} s,  n = {n}\n"
                f"  Charge: Q = I·t = {I}·{t} = {I*t:.2f} C\n"
                f"  Moles deposited: q/nF = {I*t:.2f}/({n}·96485) = {I*t/(n*96485):.6f} mol\n"
                + (f"  Mass deposited: {I*t*M/(n*96485):.4f} g  (M = {M} g/mol)" if M != 1 else "")
        )(float(kv.get("I",1)), float(kv.get("t",1)), float(kv.get("n",1)),
          float(kv.get("M",1))),
    },
    "cell_emf": {
        "name": "Cell EMF (reduction potentials)",
        "formula": "E_cell = E_cathode − E_anode",
        "vars": {"E_cathode": "cathode_potential V", "E_anode": "anode_potential V"},
        "solve": lambda kv: (
            lambda Ec, Ea:
                f"Cell EMF:\n"
                f"  E_cathode = {Ec} V,  E_anode = {Ea} V\n"
                f"  E_cell = E_cathode − E_anode\n"
                f"  E_cell = {Ec} − ({Ea})\n"
                f"  E_cell = {Ec - Ea:.4f} V\n"
                + (f"  {'Spontaneous' if Ec-Ea > 0 else 'Non-spontaneous'} reaction (ΔG = −nFE {'< 0' if Ec-Ea > 0 else '> 0'})")
        )(float(kv.get("E_cathode",0)), float(kv.get("E_anode",0))),
    },

    # ── Nuclear Physics ───────────────────────────────────────────────────────
    "radioactive_decay": {
        "name": "Radioactive Decay",
        "formula": "N(t) = N₀·e^(−λt) = N₀·e^(−t·ln2/T½)",
        "vars": {"N0": "initial_quantity", "t": "elapsed_time",
                 "T_half": "half_life same_units"},
        "solve": lambda kv: (
            lambda N0, t, T_half:
                f"Radioactive Decay:\n"
                f"  N₀ = {N0},  t = {t},  T½ = {T_half}\n"
                f"  λ = ln(2)/T½ = 0.6931/{T_half} = {_math.log(2)/T_half:.6f}\n"
                f"  N(t) = N₀ · e^(−λt)\n"
                f"  N(t) = {N0} · e^(−{_math.log(2)/T_half:.6f}·{t})\n"
                f"  N(t) = {N0 * _math.exp(-_math.log(2)*t/T_half):.4g}\n"
                f"  Activity remaining: {N0 * _math.exp(-_math.log(2)*t/T_half)/N0*100:.2f}%"
        )(float(kv.get("N0",1)), float(kv.get("t",1)), float(kv.get("T_half",1))),
    },
    "nuclear_binding": {
        "name": "Nuclear Binding Energy (semi-empirical)",
        "formula": "B = aᵥA − aₛA^(2/3) − aC·Z(Z-1)/A^(1/3) − aₐ(A-2Z)²/A ± δ",
        "vars": {"A": "mass_number", "Z": "atomic_number protons"},
        "solve": lambda kv: (
            lambda A, Z: (
                lambda aV=15.835, aS=18.33, aC=0.714, aA=23.2:
                    f"Nuclear Binding Energy (Weizsäcker semi-empirical):\n"
                    f"  A = {A} (mass number),  Z = {Z} (atomic number)\n"
                    f"  N = {A-Z} (neutrons)\n"
                    f"  Volume term:    {aV:.3f} × {A} = {aV*A:.2f} MeV\n"
                    f"  Surface term:  −{aS:.3f} × {A}^(2/3) = −{aS*A**(2/3):.2f} MeV\n"
                    f"  Coulomb term:  −{aC:.3f} × {Z}·{Z-1}/{A}^(1/3) = −{aC*Z*(Z-1)/A**(1/3):.2f} MeV\n"
                    f"  Asymmetry:     −{aA:.3f} × ({A}-{2*Z})²/{A} = −{aA*(A-2*Z)**2/A:.2f} MeV\n"
                    f"  B ≈ {aV*A - aS*A**(2/3) - aC*Z*(Z-1)/A**(1/3) - aA*(A-2*Z)**2/A:.2f} MeV\n"
                    f"  B/A ≈ {(aV*A - aS*A**(2/3) - aC*Z*(Z-1)/A**(1/3) - aA*(A-2*Z)**2/A)/A:.3f} MeV/nucleon"
            )()
        )(float(kv.get("A",1)), float(kv.get("Z",1))),
    },

    # ── Quantum & Statistical Mechanics ──────────────────────────────────────
    "maxwell_boltzmann": {
        "name": "Maxwell-Boltzmann Speed Distribution",
        "formula": "v_rms = √(3kT/m),  v_avg = √(8kT/πm),  v_mp = √(2kT/m)",
        "vars": {"T": "temperature K", "m": "particle_mass kg"},
        "solve": lambda kv: (
            lambda T, m:
                f"Maxwell-Boltzmann Distribution (T = {T} K, m = {m:.3e} kg):\n"
                f"  Most probable speed:  v_mp  = √(2kT/m)   = {(2*1.380649e-23*T/m)**0.5:.2f} m/s\n"
                f"  Mean speed:           v_avg = √(8kT/πm)  = {(8*1.380649e-23*T/(_math.pi*m))**0.5:.2f} m/s\n"
                f"  RMS speed:            v_rms = √(3kT/m)   = {(3*1.380649e-23*T/m)**0.5:.2f} m/s"
        )(float(kv.get("T",298.15)), float(kv.get("m",1))),
    },
    "partition_function": {
        "name": "Boltzmann Factor & Thermal Probability",
        "formula": "P(E) ∝ e^(−E/kT),  ratio P₁/P₀ = e^(−ΔE/kT)",
        "vars": {"E": "energy_difference J", "T": "temperature K"},
        "solve": lambda kv: (
            lambda E, T:
                f"Boltzmann Factor:\n"
                f"  ΔE = {E} J,  T = {T} K\n"
                f"  kT = {1.380649e-23*T:.4e} J\n"
                f"  ΔE/kT = {E/(1.380649e-23*T):.4f}\n"
                f"  Boltzmann factor: e^(−ΔE/kT) = {_math.exp(-E/(1.380649e-23*T)):.6e}\n"
                f"  Population ratio P₁/P₀ = {_math.exp(-E/(1.380649e-23*T)):.6e}"
        )(float(kv.get("E",0)), float(kv.get("T",298.15))),
    },

    # ── Capacitors & Inductors ───────────────────────────────────────────────
    "capacitor_energy": {
        "name": "Capacitor Energy",
        "formula": "E = ½CV²",
        "vars": {"C": "capacitance F", "V": "voltage V"},
        "solve": lambda kv: (
            lambda C, V:
                f"Capacitor Energy:\n"
                f"  C = {C*1e6:.1f} μF = {C} F,  V = {V} V\n"
                f"  E = ½CV² = ½ × {C} × {V}²\n"
                f"  E = {0.5*C*V**2:.6g} J  ({0.5*C*V**2*1000:.4g} mJ)"
        )(float(kv.get("C",1)), float(kv.get("V",1))),
    },
    "inductor_energy": {
        "name": "Inductor Energy",
        "formula": "E = ½LI²",
        "vars": {"L": "inductance H", "I": "current A"},
        "solve": lambda kv: (
            lambda L, I:
                f"Inductor Energy:\n"
                f"  L = {L} H,  I = {I} A\n"
                f"  E = ½LI² = ½ × {L} × {I}²\n"
                f"  E = {0.5*L*I**2:.6g} J"
        )(float(kv.get("L",1)), float(kv.get("I",1))),
    },
    "rc_time_constant": {
        "name": "RC Circuit Time Constant",
        "formula": "τ = RC,  V(t) = V₀·e^(−t/τ)",
        "vars": {"R": "resistance Ω", "C": "capacitance F"},
        "solve": lambda kv: (
            lambda R, C:
                f"RC Circuit:\n"
                f"  R = {R} Ω,  C = {C*1e6:.2f} μF\n"
                f"  Time constant τ = RC = {R} × {C} = {R*C:.6g} s\n"
                f"  Charge to 63.2% in τ = {R*C:.6g} s\n"
                f"  Fully charged (99.3%) in 5τ = {5*R*C:.6g} s\n"
                f"  V(t) = V₀·e^(−t/{R*C:.4g})"
        )(float(kv.get("R",1)), float(kv.get("C",1))),
    },
    "rl_time_constant": {
        "name": "RL Circuit Time Constant",
        "formula": "τ = L/R",
        "vars": {"R": "resistance Ω", "L": "inductance H"},
        "solve": lambda kv: (
            lambda R, L:
                f"RL Circuit:\n"
                f"  L = {L} H,  R = {R} Ω\n"
                f"  Time constant τ = L/R = {L}/{R} = {L/R:.6g} s\n"
                f"  Current to 63.2% of max in τ = {L/R:.6g} s"
        )(float(kv.get("R",1)), float(kv.get("L",1))),
    },

    # ── Fluid Dynamics ────────────────────────────────────────────────────────
    "bernoulli_full": {
        "name": "Bernoulli's Equation (fluid dynamics)",
        "formula": "P₁ + ½ρv₁² + ρgh₁ = P₂ + ½ρv₂² + ρgh₂",
        "vars": {"P1": "pressure_1 Pa", "v1": "velocity_1 m/s", "h1": "height_1 m",
                 "v2": "velocity_2 m/s", "h2": "height_2 m",
                 "rho": "fluid_density kg/m^3"},
        "solve": lambda kv: (
            lambda P1, v1, h1, v2, h2, rho=1000:
                f"Bernoulli's Equation:\n"
                f"  ρ = {rho} kg/m³\n"
                f"  LHS: P₁ + ½ρv₁² + ρgh₁ = {P1} + {0.5*rho*v1**2:.2f} + {rho*9.81*h1:.2f}\n"
                f"     = {P1 + 0.5*rho*v1**2 + rho*9.81*h1:.2f} Pa\n"
                f"  RHS: P₂ + ½ρv₂² + ρgh₂ = P₂ + {0.5*rho*v2**2:.2f} + {rho*9.81*h2:.2f}\n"
                f"  Solving for P₂:\n"
                f"  P₂ = {P1 + 0.5*rho*(v1**2-v2**2) + rho*9.81*(h1-h2):.2f} Pa"
        )(float(kv.get("P1",101325)), float(kv.get("v1",0)),
          float(kv.get("h1",0)),      float(kv.get("v2",0)),
          float(kv.get("h2",0)),      float(kv.get("rho",1000))),
    },
}

# Register new formulas
FORMULAS.update(_NEW_FORMULAS)

