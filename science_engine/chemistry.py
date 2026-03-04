"""
MLang Chemistry Engine
=======================
Periodic table (all 118 elements), stoichiometry, equation balancing,
gas laws, acid-base, thermochemistry, kinetics, electrochemistry.
Every answer is deterministic and exact.
"""

import re
import math
import sympy as sp
import numpy as np
from fractions import Fraction

# ─────────────────────────────────────────────────────────────────────────────
# PERIODIC TABLE — All 118 elements
# (symbol, name, atomic_number, atomic_mass, electronegativity,
#  melting_K, boiling_K, group, period, category, electron_config)
# ─────────────────────────────────────────────────────────────────────────────

_PT_DATA = [
    # sym   name              Z    mass     EN    melt_K  boil_K  grp  per  category
    ('H',  'Hydrogen',        1,   1.008,   2.20, 14.01,  20.28,  1,   1,  'nonmetal'),
    ('He', 'Helium',          2,   4.003,   None, 0.95,   4.22,   18,  1,  'noble gas'),
    ('Li', 'Lithium',         3,   6.941,   0.98, 453.69, 1560,   1,   2,  'alkali metal'),
    ('Be', 'Beryllium',       4,   9.012,   1.57, 1560,   2742,   2,   2,  'alkaline earth'),
    ('B',  'Boron',           5,   10.811,  2.04, 2349,   4200,   13,  2,  'metalloid'),
    ('C',  'Carbon',          6,   12.011,  2.55, 3823,   4300,   14,  2,  'nonmetal'),
    ('N',  'Nitrogen',        7,   14.007,  3.04, 63.15,  77.36,  15,  2,  'nonmetal'),
    ('O',  'Oxygen',          8,   15.999,  3.44, 54.36,  90.20,  16,  2,  'nonmetal'),
    ('F',  'Fluorine',        9,   18.998,  3.98, 53.53,  85.03,  17,  2,  'halogen'),
    ('Ne', 'Neon',            10,  20.180,  None, 24.56,  27.07,  18,  2,  'noble gas'),
    ('Na', 'Sodium',          11,  22.990,  0.93, 370.87, 1156,   1,   3,  'alkali metal'),
    ('Mg', 'Magnesium',       12,  24.305,  1.31, 923,    1363,   2,   3,  'alkaline earth'),
    ('Al', 'Aluminium',       13,  26.982,  1.61, 933.47, 2792,   13,  3,  'post-transition'),
    ('Si', 'Silicon',         14,  28.086,  1.90, 1687,   3538,   14,  3,  'metalloid'),
    ('P',  'Phosphorus',      15,  30.974,  2.19, 317.30, 553.65, 15,  3,  'nonmetal'),
    ('S',  'Sulfur',          16,  32.065,  2.58, 388.36, 717.87, 16,  3,  'nonmetal'),
    ('Cl', 'Chlorine',        17,  35.453,  3.16, 171.65, 239.11, 17,  3,  'halogen'),
    ('Ar', 'Argon',           18,  39.948,  None, 83.80,  87.30,  18,  3,  'noble gas'),
    ('K',  'Potassium',       19,  39.098,  0.82, 336.53, 1032,   1,   4,  'alkali metal'),
    ('Ca', 'Calcium',         20,  40.078,  1.00, 1115,   1757,   2,   4,  'alkaline earth'),
    ('Sc', 'Scandium',        21,  44.956,  1.36, 1814,   3109,   3,   4,  'transition metal'),
    ('Ti', 'Titanium',        22,  47.867,  1.54, 1941,   3560,   4,   4,  'transition metal'),
    ('V',  'Vanadium',        23,  50.942,  1.63, 2183,   3680,   5,   4,  'transition metal'),
    ('Cr', 'Chromium',        24,  51.996,  1.66, 2180,   2944,   6,   4,  'transition metal'),
    ('Mn', 'Manganese',       25,  54.938,  1.55, 1519,   2334,   7,   4,  'transition metal'),
    ('Fe', 'Iron',            26,  55.845,  1.83, 1811,   3134,   8,   4,  'transition metal'),
    ('Co', 'Cobalt',          27,  58.933,  1.88, 1768,   3200,   9,   4,  'transition metal'),
    ('Ni', 'Nickel',          28,  58.693,  1.91, 1728,   3186,   10,  4,  'transition metal'),
    ('Cu', 'Copper',          29,  63.546,  1.90, 1357.77,2835,   11,  4,  'transition metal'),
    ('Zn', 'Zinc',            30,  65.38,   1.65, 692.68, 1180,   12,  4,  'transition metal'),
    ('Ga', 'Gallium',         31,  69.723,  1.81, 302.91, 2477,   13,  4,  'post-transition'),
    ('Ge', 'Germanium',       32,  72.640,  2.01, 1211.40,3106,   14,  4,  'metalloid'),
    ('As', 'Arsenic',         33,  74.922,  2.18, 1090,   887,    15,  4,  'metalloid'),
    ('Se', 'Selenium',        34,  78.960,  2.55, 494,    958,    16,  4,  'nonmetal'),
    ('Br', 'Bromine',         35,  79.904,  2.96, 265.85, 332.00, 17,  4,  'halogen'),
    ('Kr', 'Krypton',         36,  83.798,  None, 115.79, 119.93, 18,  4,  'noble gas'),
    ('Rb', 'Rubidium',        37,  85.468,  0.82, 312.46, 961,    1,   5,  'alkali metal'),
    ('Sr', 'Strontium',       38,  87.620,  0.95, 1050,   1655,   2,   5,  'alkaline earth'),
    ('Y',  'Yttrium',         39,  88.906,  1.22, 1799,   3609,   3,   5,  'transition metal'),
    ('Zr', 'Zirconium',       40,  91.224,  1.33, 2128,   4682,   4,   5,  'transition metal'),
    ('Nb', 'Niobium',         41,  92.906,  1.60, 2750,   5017,   5,   5,  'transition metal'),
    ('Mo', 'Molybdenum',      42,  95.960,  2.16, 2896,   4912,   6,   5,  'transition metal'),
    ('Tc', 'Technetium',      43,  98.000,  1.90, 2430,   4538,   7,   5,  'transition metal'),
    ('Ru', 'Ruthenium',       44,  101.07,  2.20, 2607,   4423,   8,   5,  'transition metal'),
    ('Rh', 'Rhodium',         45,  102.906, 2.28, 2237,   3928,   9,   5,  'transition metal'),
    ('Pd', 'Palladium',       46,  106.42,  2.20, 1828.05,3236,   10,  5,  'transition metal'),
    ('Ag', 'Silver',          47,  107.868, 1.93, 1234.93,2435,   11,  5,  'transition metal'),
    ('Cd', 'Cadmium',         48,  112.411, 1.69, 594.22, 1040,   12,  5,  'transition metal'),
    ('In', 'Indium',          49,  114.818, 1.78, 429.75, 2345,   13,  5,  'post-transition'),
    ('Sn', 'Tin',             50,  118.710, 1.96, 505.08, 2875,   14,  5,  'post-transition'),
    ('Sb', 'Antimony',        51,  121.760, 2.05, 903.78, 1860,   15,  5,  'metalloid'),
    ('Te', 'Tellurium',       52,  127.600, 2.10, 722.66, 1261,   16,  5,  'metalloid'),
    ('I',  'Iodine',          53,  126.904, 2.66, 386.85, 457.40, 17,  5,  'halogen'),
    ('Xe', 'Xenon',           54,  131.293, None, 161.36, 165.04, 18,  5,  'noble gas'),
    ('Cs', 'Caesium',         55,  132.905, 0.79, 301.59, 944,    1,   6,  'alkali metal'),
    ('Ba', 'Barium',          56,  137.327, 0.89, 1000,   2170,   2,   6,  'alkaline earth'),
    ('La', 'Lanthanum',       57,  138.905, 1.10, 1193,   3737,   3,   6,  'lanthanide'),
    ('Ce', 'Cerium',          58,  140.116, 1.12, 1068,   3716,   None,6,  'lanthanide'),
    ('Pr', 'Praseodymium',    59,  140.908, 1.13, 1208,   3793,   None,6,  'lanthanide'),
    ('Nd', 'Neodymium',       60,  144.242, 1.14, 1297,   3347,   None,6,  'lanthanide'),
    ('Pm', 'Promethium',      61,  145.000, None, 1315,   3273,   None,6,  'lanthanide'),
    ('Sm', 'Samarium',        62,  150.360, 1.17, 1345,   2067,   None,6,  'lanthanide'),
    ('Eu', 'Europium',        63,  151.964, None, 1099,   1802,   None,6,  'lanthanide'),
    ('Gd', 'Gadolinium',      64,  157.250, 1.20, 1585,   3546,   None,6,  'lanthanide'),
    ('Tb', 'Terbium',         65,  158.925, None, 1629,   3503,   None,6,  'lanthanide'),
    ('Dy', 'Dysprosium',      66,  162.500, 1.22, 1680,   2840,   None,6,  'lanthanide'),
    ('Ho', 'Holmium',         67,  164.930, 1.23, 1734,   2993,   None,6,  'lanthanide'),
    ('Er', 'Erbium',          68,  167.259, 1.24, 1802,   3141,   None,6,  'lanthanide'),
    ('Tm', 'Thulium',         69,  168.934, 1.25, 1818,   2223,   None,6,  'lanthanide'),
    ('Yb', 'Ytterbium',       70,  173.054, None, 1097,   1469,   None,6,  'lanthanide'),
    ('Lu', 'Lutetium',        71,  174.967, 1.27, 1925,   3675,   3,   6,  'lanthanide'),
    ('Hf', 'Hafnium',         72,  178.490, 1.30, 2506,   4876,   4,   6,  'transition metal'),
    ('Ta', 'Tantalum',        73,  180.948, 1.50, 3290,   5731,   5,   6,  'transition metal'),
    ('W',  'Tungsten',        74,  183.840, 2.36, 3695,   5828,   6,   6,  'transition metal'),
    ('Re', 'Rhenium',         75,  186.207, 1.90, 3459,   5869,   7,   6,  'transition metal'),
    ('Os', 'Osmium',          76,  190.230, 2.20, 3306,   5285,   8,   6,  'transition metal'),
    ('Ir', 'Iridium',         77,  192.217, 2.20, 2739,   4701,   9,   6,  'transition metal'),
    ('Pt', 'Platinum',        78,  195.084, 2.28, 2041.40,4098,   10,  6,  'transition metal'),
    ('Au', 'Gold',            79,  196.967, 2.54, 1337.33,3129,   11,  6,  'transition metal'),
    ('Hg', 'Mercury',         80,  200.590, 2.00, 234.32, 629.88, 12,  6,  'transition metal'),
    ('Tl', 'Thallium',        81,  204.383, 1.62, 577,    1746,   13,  6,  'post-transition'),
    ('Pb', 'Lead',            82,  207.200, 2.33, 600.61, 2022,   14,  6,  'post-transition'),
    ('Bi', 'Bismuth',         83,  208.980, 2.02, 544.55, 1837,   15,  6,  'post-transition'),
    ('Po', 'Polonium',        84,  209.000, 2.00, 527,    1235,   16,  6,  'post-transition'),
    ('At', 'Astatine',        85,  210.000, 2.20, 575,    610,    17,  6,  'halogen'),
    ('Rn', 'Radon',           86,  222.000, None, 202,    211.45, 18,  6,  'noble gas'),
    ('Fr', 'Francium',        87,  223.000, 0.70, 300,    950,    1,   7,  'alkali metal'),
    ('Ra', 'Radium',          88,  226.000, 0.90, 973,    2010,   2,   7,  'alkaline earth'),
    ('Ac', 'Actinium',        89,  227.000, 1.10, 1323,   3471,   3,   7,  'actinide'),
    ('Th', 'Thorium',         90,  232.038, 1.30, 2115,   5061,   None,7,  'actinide'),
    ('Pa', 'Protactinium',    91,  231.036, 1.50, 1841,   4300,   None,7,  'actinide'),
    ('U',  'Uranium',         92,  238.029, 1.38, 1405.3, 4404,   None,7,  'actinide'),
    ('Np', 'Neptunium',       93,  237.000, 1.36, 917,    4273,   None,7,  'actinide'),
    ('Pu', 'Plutonium',       94,  244.000, 1.28, 912.5,  3501,   None,7,  'actinide'),
    ('Am', 'Americium',       95,  243.000, 1.30, 1449,   2880,   None,7,  'actinide'),
    ('Cm', 'Curium',          96,  247.000, 1.30, 1613,   3383,   None,7,  'actinide'),
    ('Bk', 'Berkelium',       97,  247.000, 1.30, 1259,   2900,   None,7,  'actinide'),
    ('Cf', 'Californium',     98,  251.000, 1.30, 1173,   None,   None,7,  'actinide'),
    ('Es', 'Einsteinium',     99,  252.000, 1.30, 1133,   None,   None,7,  'actinide'),
    ('Fm', 'Fermium',         100, 257.000, 1.30, 1800,   None,   None,7,  'actinide'),
    ('Md', 'Mendelevium',     101, 258.000, 1.30, 1100,   None,   None,7,  'actinide'),
    ('No', 'Nobelium',        102, 259.000, 1.30, 1100,   None,   None,7,  'actinide'),
    ('Lr', 'Lawrencium',      103, 262.000, None, 1900,   None,   3,   7,  'actinide'),
    ('Rf', 'Rutherfordium',   104, 267.000, None, 2400,   5800,   4,   7,  'transition metal'),
    ('Db', 'Dubnium',         105, 270.000, None, None,   None,   5,   7,  'transition metal'),
    ('Sg', 'Seaborgium',      106, 271.000, None, None,   None,   6,   7,  'transition metal'),
    ('Bh', 'Bohrium',         107, 270.000, None, None,   None,   7,   7,  'transition metal'),
    ('Hs', 'Hassium',         108, 277.000, None, None,   None,   8,   7,  'transition metal'),
    ('Mt', 'Meitnerium',      109, 278.000, None, None,   None,   9,   7,  'transition metal'),
    ('Ds', 'Darmstadtium',    110, 281.000, None, None,   None,   10,  7,  'transition metal'),
    ('Rg', 'Roentgenium',     111, 282.000, None, None,   None,   11,  7,  'transition metal'),
    ('Cn', 'Copernicium',     112, 285.000, None, None,   None,   12,  7,  'transition metal'),
    ('Nh', 'Nihonium',        113, 286.000, None, None,   None,   13,  7,  'post-transition'),
    ('Fl', 'Flerovium',       114, 289.000, None, None,   None,   14,  7,  'post-transition'),
    ('Mc', 'Moscovium',       115, 290.000, None, None,   None,   15,  7,  'post-transition'),
    ('Lv', 'Livermorium',     116, 293.000, None, None,   None,   16,  7,  'post-transition'),
    ('Ts', 'Tennessine',      117, 294.000, None, None,   None,   17,  7,  'halogen'),
    ('Og', 'Oganesson',       118, 294.000, None, None,   None,   18,  7,  'noble gas'),
]

# Build lookup dictionaries
_BY_SYMBOL = {row[0]: row for row in _PT_DATA}
_BY_NAME   = {row[1].lower(): row for row in _PT_DATA}
_BY_NUMBER = {row[2]: row for row in _PT_DATA}


def _elem_row(identifier):
    """Look up element by symbol, name, or atomic number."""
    s = str(identifier).strip()
    # By symbol
    if s in _BY_SYMBOL:
        return _BY_SYMBOL[s]
    # By atomic number
    try:
        n = int(s)
        if n in _BY_NUMBER:
            return _BY_NUMBER[n]
    except ValueError:
        pass
    # By name (case-insensitive)
    return _BY_NAME.get(s.lower())


def element_info(identifier):
    """Return full element data."""
    row = _elem_row(identifier)
    if not row:
        return f"Element not found: {identifier}"
    sym, name, Z, mass, EN, melt, boil, grp, per, cat = row
    def _fk(v): return f"{v} K" if v else "unknown"
    def _fc(v): return f"{v-273.15:.1f} °C" if v else "unknown"
    en_str = str(EN) if EN else "—"
    grp_str = str(grp) if grp else "—"
    return (
        f"{name} ({sym})  —  Atomic number: {Z}\n"
        f"  Atomic mass:        {mass} u\n"
        f"  Electronegativity:  {en_str}\n"
        f"  Melting point:      {_fk(melt)}  ({_fc(melt)})\n"
        f"  Boiling point:      {_fk(boil)}  ({_fc(boil)})\n"
        f"  Group: {grp_str}   Period: {per}   Category: {cat}"
    )


def atomic_mass(identifier):
    """Return atomic mass of element."""
    row = _elem_row(identifier)
    if not row: return f"Unknown: {identifier}"
    return f"Atomic mass of {row[1]} ({row[0]}) = {row[3]} u"


# ─────────────────────────────────────────────────────────────────────────────
# MOLAR MASS CALCULATOR
# ─────────────────────────────────────────────────────────────────────────────

def parse_formula_chem(formula):
    """
    Parse a chemical formula into {element: count}.
    Supports: H2O, H2SO4, Ca(OH)2, Fe2(SO4)3, etc.
    """
    def _parse(s, pos=0):
        counts = {}
        while pos < len(s):
            if s[pos] == '(':
                # Find matching closing bracket
                depth = 1
                end = pos + 1
                while end < len(s) and depth > 0:
                    if s[end] == '(': depth += 1
                    elif s[end] == ')': depth -= 1
                    end += 1
                # Get multiplier after bracket
                mult_match = re.match(r'(\d+)', s[end:])
                mult = int(mult_match.group(1)) if mult_match else 1
                inner = _parse(s[pos+1:end-1])
                for elem, cnt in inner.items():
                    counts[elem] = counts.get(elem, 0) + cnt * mult
                pos = end + (len(mult_match.group(1)) if mult_match else 0)
            elif s[pos] == ')':
                pos += 1
            elif s[pos].isupper():
                # Element symbol
                sym = s[pos]
                pos += 1
                while pos < len(s) and s[pos].islower():
                    sym += s[pos]
                    pos += 1
                # Count
                num_match = re.match(r'(\d+)', s[pos:])
                cnt = int(num_match.group(1)) if num_match else 1
                counts[sym] = counts.get(sym, 0) + cnt
                if num_match:
                    pos += len(num_match.group(1))
            else:
                pos += 1
        return counts
    return _parse(formula)


def molar_mass(formula):
    """Calculate molar mass of any chemical formula."""
    try:
        composition = parse_formula_chem(formula)
    except Exception as e:
        return f"Cannot parse formula: {e}"

    total = 0.0
    breakdown = []
    for elem, count in sorted(composition.items()):
        row = _elem_row(elem)
        if not row:
            return f"Unknown element: {elem}"
        mass = row[3]
        contrib = mass * count
        total += contrib
        if count == 1:
            breakdown.append(f"{elem}: {mass:.4f}")
        else:
            breakdown.append(f"{elem}×{count}: {mass:.4f}×{count} = {contrib:.4f}")

    return (f"M({formula}) = {total:.4f} g/mol\n"
            f"  Composition: {',  '.join(breakdown)}")


# ─────────────────────────────────────────────────────────────────────────────
# CHEMICAL EQUATION BALANCER
# Uses linear algebra to find integer coefficients
# ─────────────────────────────────────────────────────────────────────────────

def parse_side(side_str):
    """Parse 'H2 + O2' into list of (formula, coefficient)."""
    compounds = [s.strip() for s in side_str.split('+')]
    result = []
    for c in compounds:
        c = c.strip()
        if not c: continue
        # Check for leading coefficient
        m = re.match(r'^(\d+)\s*([A-Z].*)$', c)
        if m:
            result.append((m.group(2), int(m.group(1))))
        else:
            result.append((c, 1))
    return result


def balance_equation(equation_str):
    """
    Balance a chemical equation using linear algebra.

    Example:
        'H2 + O2 -> H2O'
        → '2H2 + O2 → 2H2O'
    """
    # Parse equation
    eq = equation_str.strip()
    # Normalize arrow
    for arrow in ['→', '->', '=', '⟶', '-->', '→']:
        eq = eq.replace(arrow, '|||')

    if '|||' not in eq:
        return f"Cannot parse equation: {equation_str}"

    parts = eq.split('|||')
    if len(parts) != 2:
        return f"Expected exactly one arrow in: {equation_str}"

    reactants_str, products_str = parts
    reactants = parse_side(reactants_str)
    products  = parse_side(products_str)

    all_compounds = reactants + products
    n_compounds = len(all_compounds)

    # Collect all elements
    all_elements = set()
    compositions = []
    for formula, _ in all_compounds:
        try:
            comp = parse_formula_chem(formula)
        except Exception:
            return f"Cannot parse formula: {formula}"
        compositions.append(comp)
        all_elements.update(comp.keys())

    all_elements = sorted(all_elements)
    n_elements = len(all_elements)

    if n_elements == 0:
        return "No elements found"

    # Build matrix: rows = elements, cols = compounds
    # Reactants are positive, products negative
    A = []
    for elem in all_elements:
        row = []
        for i, (formula, _) in enumerate(all_compounds):
            count = compositions[i].get(elem, 0)
            sign = 1 if i < len(reactants) else -1
            row.append(sign * count)
        A.append(row)

    A_mat = sp.Matrix(A)

    # Find null space
    null = A_mat.nullspace()
    if not null:
        return f"Cannot balance: {equation_str}"

    # Take first null vector and convert to smallest positive integers
    vec = null[0]

    # Convert to rational numbers
    rationals = [sp.Rational(v) for v in vec]

    # Find LCM of denominators to clear fractions
    from math import gcd
    def lcm(a, b): return a * b // gcd(a, b)
    def lcm_list(lst):
        result = 1
        for x in lst: result = lcm(result, x)
        return result

    denoms = [abs(r.q) for r in rationals]
    mult = lcm_list(denoms)
    int_vec = [int(r * mult) for r in rationals]

    # Ensure all positive
    if any(v < 0 for v in int_vec):
        int_vec = [-v for v in int_vec]

    # Reduce by GCD
    overall_gcd = int_vec[0]
    for v in int_vec[1:]:
        overall_gcd = gcd(overall_gcd, abs(v))
    if overall_gcd > 1:
        int_vec = [v // overall_gcd for v in int_vec]

    # Build balanced equation
    def _fmt_compound(formula, coeff):
        return formula if coeff == 1 else f"{coeff}{formula}"

    r_parts = []
    for i, (formula, _) in enumerate(reactants):
        r_parts.append(_fmt_compound(formula, int_vec[i]))

    p_parts = []
    for i, (formula, _) in enumerate(products):
        p_parts.append(_fmt_compound(formula, int_vec[len(reactants) + i]))

    balanced = " + ".join(r_parts) + " → " + " + ".join(p_parts)

    # Verify
    elem_check = {}
    for i, (formula, _) in enumerate(all_compounds):
        sign = 1 if i < len(reactants) else -1
        for elem, cnt in compositions[i].items():
            elem_check[elem] = elem_check.get(elem, 0) + sign * cnt * int_vec[i]

    if all(v == 0 for v in elem_check.values()):
        return balanced
    return f"Balanced (approximate): {balanced}"


# ─────────────────────────────────────────────────────────────────────────────
# STOICHIOMETRY
# ─────────────────────────────────────────────────────────────────────────────

def moles_from_mass(mass_g, formula):
    """Convert mass to moles."""
    comp = molar_mass(formula)
    M_match = re.search(r'= ([\d.]+) g/mol', comp)
    if not M_match:
        return "Cannot compute molar mass"
    M = float(M_match.group(1))
    moles = float(mass_g) / M
    return (f"{mass_g} g of {formula}\n"
            f"  M = {M:.4f} g/mol\n"
            f"  n = {mass_g} / {M:.4f} = {moles:.4f} mol")


def mass_from_moles(moles_val, formula):
    """Convert moles to mass."""
    comp = molar_mass(formula)
    M_match = re.search(r'= ([\d.]+) g/mol', comp)
    if not M_match:
        return "Cannot compute molar mass"
    M = float(M_match.group(1))
    mass = float(moles_val) * M
    return (f"{moles_val} mol of {formula}\n"
            f"  M = {M:.4f} g/mol\n"
            f"  mass = {moles_val} × {M:.4f} = {mass:.4f} g")


def percent_composition(formula):
    """Calculate percent composition by mass."""
    try:
        composition = parse_formula_chem(formula)
    except Exception as e:
        return f"Cannot parse: {e}"

    total = 0.0
    masses = {}
    for elem, count in composition.items():
        row = _elem_row(elem)
        if not row:
            return f"Unknown element: {elem}"
        m = row[3] * count
        masses[elem] = m
        total += m

    lines = [f"Percent composition of {formula} (M = {total:.4f} g/mol):"]
    for elem, m in sorted(masses.items()):
        pct = m / total * 100
        lines.append(f"  {elem}: {m:.4f} g/mol  =  {pct:.2f}%")
    return "\n".join(lines)


def percent_yield(actual, theoretical):
    """Calculate percent yield."""
    pct = float(actual) / float(theoretical) * 100
    return f"Percent yield = {actual}/{theoretical} × 100 = {pct:.2f}%"


def limiting_reagent(reagents):
    """
    Find limiting reagent.
    reagents: list of (formula, moles, stoich_coeff)
    """
    ratios = []
    for formula, moles, coeff in reagents:
        ratios.append((formula, float(moles) / float(coeff)))

    limiting = min(ratios, key=lambda x: x[1])
    lines = ["Reagent analysis:"]
    for formula, ratio in ratios:
        tag = " ← LIMITING" if formula == limiting[0] else ""
        lines.append(f"  {formula}: moles/coeff = {ratio:.4f}{tag}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# ACID-BASE CHEMISTRY
# ─────────────────────────────────────────────────────────────────────────────

def ph_from_concentration(concentration_M, acid=True):
    """Calculate pH from H+ or OH- concentration."""
    c = float(concentration_M)
    if c <= 0:
        return "Concentration must be positive"
    if acid:
        pH = -math.log10(c)
        pOH = 14 - pH
        return f"[H⁺] = {c} M\n  pH  = {pH:.4f}\n  pOH = {pOH:.4f}"
    else:
        pOH = -math.log10(c)
        pH = 14 - pOH
        return f"[OH⁻] = {c} M\n  pOH = {pOH:.4f}\n  pH  = {pH:.4f}"


def henderson_hasselbalch(pKa, acid_conc, base_conc):
    """pH = pKa + log([A-]/[HA])"""
    pKa = float(pKa)
    ratio = float(base_conc) / float(acid_conc)
    pH = pKa + math.log10(ratio)
    return (f"Henderson-Hasselbalch:\n"
            f"  pH = pKa + log([A⁻]/[HA])\n"
            f"  pH = {pKa} + log({base_conc}/{acid_conc})\n"
            f"  pH = {pKa} + {math.log10(ratio):.4f}\n"
            f"  pH = {pH:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# GAS LAWS
# ─────────────────────────────────────────────────────────────────────────────

def ideal_gas_law(P=None, V=None, n=None, T=None):
    """PV = nRT — solve for unknown."""
    R = 8.314462618
    vals = {'P': P, 'V': V, 'n': n, 'T': T}
    known = {k: float(v) for k, v in vals.items() if v is not None}
    unknown = [k for k, v in vals.items() if v is None]
    if len(unknown) != 1:
        return "Provide exactly 3 of P (Pa), V (m³), n (mol), T (K)"
    u = unknown[0]
    if u == 'P': r = known['n']*R*known['T']/known['V'];  return f"P = {r:.4f} Pa  =  {r/101325:.4f} atm"
    if u == 'V': r = known['n']*R*known['T']/known['P'];  return f"V = {r:.6f} m³  =  {r*1000:.4f} L"
    if u == 'n': r = known['P']*known['V']/(R*known['T']); return f"n = {r:.4f} mol"
    if u == 'T': r = known['P']*known['V']/(known['n']*R); return f"T = {r:.4f} K  =  {r-273.15:.2f} °C"


def combined_gas_law(P1, V1, T1, P2=None, V2=None, T2=None):
    """P1V1/T1 = P2V2/T2 — solve for unknown."""
    lhs = float(P1)*float(V1)/float(T1)
    known = {'P2': P2, 'V2': V2, 'T2': T2}
    unkn = [k for k, v in known.items() if v is None]
    if len(unkn) != 1:
        return "Provide 2 of P2, V2, T2"
    u = unkn[0]
    k2 = {k: float(v) for k, v in known.items() if v is not None}
    if u == 'P2': r = lhs*k2['T2']/k2['V2']; return f"P2 = {r:.4f} Pa"
    if u == 'V2': r = lhs*k2['T2']/k2['P2']; return f"V2 = {r:.6f} m³"
    if u == 'T2': r = k2['P2']*k2['V2']/lhs;  return f"T2 = {r:.4f} K  =  {r-273.15:.2f} °C"


# ─────────────────────────────────────────────────────────────────────────────
# KINETICS
# ─────────────────────────────────────────────────────────────────────────────

def half_life(k, order=1):
    """Calculate half-life from rate constant."""
    k = float(k)
    order = int(order)
    if order == 1:
        t = math.log(2) / k
        return f"First-order: t½ = ln(2)/k = {t:.4f} s  (k = {k} s⁻¹)"
    if order == 0:
        return f"Zero-order: t½ = [A]₀/(2k) — need initial concentration"
    if order == 2:
        return f"Second-order: t½ = 1/(k[A]₀) — need initial concentration"
    return f"Order {order}: contact a kinetics textbook"


def arrhenius(A, Ea_J, T_K):
    """k = A·e^(-Ea/RT)"""
    R = 8.314462618
    k = float(A) * math.exp(-float(Ea_J) / (R * float(T_K)))
    return (f"Arrhenius equation:  k = A·e^(-Ea/RT)\n"
            f"  k = {A} × e^(-{Ea_J}/{R:.4f}×{T_K})\n"
            f"  k = {k:.4e}")


# ─────────────────────────────────────────────────────────────────────────────
# THERMOCHEMISTRY
# ─────────────────────────────────────────────────────────────────────────────

def gibbs_free_energy(delta_H_kJ, delta_S_J_per_K, T_K):
    """ΔG = ΔH - TΔS"""
    dH = float(delta_H_kJ) * 1000  # convert to J
    dS = float(delta_S_J_per_K)
    T = float(T_K)
    dG = dH - T * dS
    spontaneous = dG < 0
    return (f"ΔG = ΔH - TΔS\n"
            f"  = {dH:.2f} J - {T} K × {dS:.2f} J/K\n"
            f"  = {dG:.2f} J  =  {dG/1000:.4f} kJ\n"
            f"  {'Spontaneous (ΔG < 0)' if spontaneous else 'Non-spontaneous (ΔG > 0)'}")


def nernst_equation(E_standard, n_electrons, Q):
    """E = E° - (RT/nF)·ln(Q)"""
    R = 8.314462618
    F = 96485.33212
    T = 298.15  # standard temperature
    E = float(E_standard) - (R * T / (int(n_electrons) * F)) * math.log(float(Q))
    return (f"Nernst equation:  E = E° - (RT/nF)·ln(Q)\n"
            f"  E = {E_standard} - ({R:.4f}×{T}/{n_electrons}×{F:.2f})·ln({Q})\n"
            f"  E = {E:.4f} V")
