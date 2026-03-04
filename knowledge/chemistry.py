"""
MLang Phase 2 — Chemistry
==========================
Complete periodic table (118 elements), stoichiometry,
equation balancer, gas laws, thermochemistry, kinetics,
acid-base, electrochemistry.
"""

import re
import sympy as sp
from sympy import Rational
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# PERIODIC TABLE  — all 118 elements
# Fields: atomic_number, symbol, name, atomic_mass, electronegativity,
#         melting_K, boiling_K, electron_config, group, period, category
# ─────────────────────────────────────────────────────────────────────────────

ELEMENTS = {
    'H':  (1,  'H',  'Hydrogen',       1.008,    2.20, 14.01,  20.28,  '1s1',              1,  1, 'nonmetal'),
    'He': (2,  'He', 'Helium',         4.0026,   None, 0.95,   4.22,   '1s2',             18,  1, 'noble gas'),
    'Li': (3,  'Li', 'Lithium',        6.941,    0.98, 453.69, 1615,   '[He] 2s1',         1,  2, 'alkali metal'),
    'Be': (4,  'Be', 'Beryllium',      9.0122,   1.57, 1560,   2744,   '[He] 2s2',         2,  2, 'alkaline earth'),
    'B':  (5,  'B',  'Boron',          10.811,   2.04, 2349,   4200,   '[He] 2s2 2p1',    13,  2, 'metalloid'),
    'C':  (6,  'C',  'Carbon',         12.011,   2.55, 3823,   4300,   '[He] 2s2 2p2',    14,  2, 'nonmetal'),
    'N':  (7,  'N',  'Nitrogen',       14.007,   3.04, 63.15,  77.36,  '[He] 2s2 2p3',    15,  2, 'nonmetal'),
    'O':  (8,  'O',  'Oxygen',         15.999,   3.44, 54.36,  90.20,  '[He] 2s2 2p4',    16,  2, 'nonmetal'),
    'F':  (9,  'F',  'Fluorine',       18.998,   3.98, 53.53,  85.03,  '[He] 2s2 2p5',    17,  2, 'nonmetal'),
    'Ne': (10, 'Ne', 'Neon',           20.180,   None, 24.56,  27.07,  '[He] 2s2 2p6',    18,  2, 'noble gas'),
    'Na': (11, 'Na', 'Sodium',         22.990,   0.93, 370.87, 1156,   '[Ne] 3s1',         1,  3, 'alkali metal'),
    'Mg': (12, 'Mg', 'Magnesium',      24.305,   1.31, 923,    1363,   '[Ne] 3s2',         2,  3, 'alkaline earth'),
    'Al': (13, 'Al', 'Aluminum',       26.982,   1.61, 933.47, 2792,   '[Ne] 3s2 3p1',    13,  3, 'post-transition'),
    'Si': (14, 'Si', 'Silicon',        28.086,   1.90, 1687,   3538,   '[Ne] 3s2 3p2',    14,  3, 'metalloid'),
    'P':  (15, 'P',  'Phosphorus',     30.974,   2.19, 317.30, 550,    '[Ne] 3s2 3p3',    15,  3, 'nonmetal'),
    'S':  (16, 'S',  'Sulfur',         32.065,   2.58, 388.36, 717.87, '[Ne] 3s2 3p4',    16,  3, 'nonmetal'),
    'Cl': (17, 'Cl', 'Chlorine',       35.453,   3.16, 171.6,  239.11, '[Ne] 3s2 3p5',    17,  3, 'nonmetal'),
    'Ar': (18, 'Ar', 'Argon',          39.948,   None, 83.80,  87.30,  '[Ne] 3s2 3p6',    18,  3, 'noble gas'),
    'K':  (19, 'K',  'Potassium',      39.098,   0.82, 336.53, 1032,   '[Ar] 4s1',         1,  4, 'alkali metal'),
    'Ca': (20, 'Ca', 'Calcium',        40.078,   1.00, 1115,   1757,   '[Ar] 4s2',         2,  4, 'alkaline earth'),
    'Sc': (21, 'Sc', 'Scandium',       44.956,   1.36, 1814,   3109,   '[Ar] 3d1 4s2',     3,  4, 'transition metal'),
    'Ti': (22, 'Ti', 'Titanium',       47.867,   1.54, 1941,   3560,   '[Ar] 3d2 4s2',     4,  4, 'transition metal'),
    'V':  (23, 'V',  'Vanadium',       50.942,   1.63, 2183,   3680,   '[Ar] 3d3 4s2',     5,  4, 'transition metal'),
    'Cr': (24, 'Cr', 'Chromium',       51.996,   1.66, 2180,   2944,   '[Ar] 3d5 4s1',     6,  4, 'transition metal'),
    'Mn': (25, 'Mn', 'Manganese',      54.938,   1.55, 1519,   2334,   '[Ar] 3d5 4s2',     7,  4, 'transition metal'),
    'Fe': (26, 'Fe', 'Iron',           55.845,   1.83, 1811,   3134,   '[Ar] 3d6 4s2',     8,  4, 'transition metal'),
    'Co': (27, 'Co', 'Cobalt',         58.933,   1.88, 1768,   3200,   '[Ar] 3d7 4s2',     9,  4, 'transition metal'),
    'Ni': (28, 'Ni', 'Nickel',         58.693,   1.91, 1728,   3186,   '[Ar] 3d8 4s2',    10,  4, 'transition metal'),
    'Cu': (29, 'Cu', 'Copper',         63.546,   1.90, 1357.77,2835,   '[Ar] 3d10 4s1',   11,  4, 'transition metal'),
    'Zn': (30, 'Zn', 'Zinc',           65.38,    1.65, 692.68, 1180,   '[Ar] 3d10 4s2',   12,  4, 'transition metal'),
    'Ga': (31, 'Ga', 'Gallium',        69.723,   1.81, 302.91, 2477,   '[Ar] 3d10 4s2 4p1',13,4, 'post-transition'),
    'Ge': (32, 'Ge', 'Germanium',      72.630,   2.01, 1211.4, 3106,   '[Ar] 3d10 4s2 4p2',14,4, 'metalloid'),
    'As': (33, 'As', 'Arsenic',        74.922,   2.18, 1090,   887,    '[Ar] 3d10 4s2 4p3',15,4, 'metalloid'),
    'Se': (34, 'Se', 'Selenium',       78.971,   2.55, 494,    958,    '[Ar] 3d10 4s2 4p4',16,4, 'nonmetal'),
    'Br': (35, 'Br', 'Bromine',        79.904,   2.96, 265.8,  332,    '[Ar] 3d10 4s2 4p5',17,4, 'nonmetal'),
    'Kr': (36, 'Kr', 'Krypton',        83.798,   None, 115.79, 119.93, '[Ar] 3d10 4s2 4p6',18,4, 'noble gas'),
    'Rb': (37, 'Rb', 'Rubidium',       85.468,   0.82, 312.46, 961,    '[Kr] 5s1',         1,  5, 'alkali metal'),
    'Sr': (38, 'Sr', 'Strontium',      87.62,    0.95, 1050,   1655,   '[Kr] 5s2',         2,  5, 'alkaline earth'),
    'Y':  (39, 'Y',  'Yttrium',        88.906,   1.22, 1799,   3609,   '[Kr] 4d1 5s2',     3,  5, 'transition metal'),
    'Zr': (40, 'Zr', 'Zirconium',      91.224,   1.33, 2128,   4682,   '[Kr] 4d2 5s2',     4,  5, 'transition metal'),
    'Nb': (41, 'Nb', 'Niobium',        92.906,   1.6,  2750,   5017,   '[Kr] 4d4 5s1',     5,  5, 'transition metal'),
    'Mo': (42, 'Mo', 'Molybdenum',     95.96,    2.16, 2896,   4912,   '[Kr] 4d5 5s1',     6,  5, 'transition metal'),
    'Tc': (43, 'Tc', 'Technetium',     98,       1.9,  2430,   4538,   '[Kr] 4d5 5s2',     7,  5, 'transition metal'),
    'Ru': (44, 'Ru', 'Ruthenium',      101.07,   2.2,  2607,   4423,   '[Kr] 4d7 5s1',     8,  5, 'transition metal'),
    'Rh': (45, 'Rh', 'Rhodium',        102.906,  2.28, 2237,   3968,   '[Kr] 4d8 5s1',     9,  5, 'transition metal'),
    'Pd': (46, 'Pd', 'Palladium',      106.42,   2.20, 1828.05,3236,   '[Kr] 4d10',       10,  5, 'transition metal'),
    'Ag': (47, 'Ag', 'Silver',         107.868,  1.93, 1234.93,2435,   '[Kr] 4d10 5s1',   11,  5, 'transition metal'),
    'Cd': (48, 'Cd', 'Cadmium',        112.411,  1.69, 594.22, 1040,   '[Kr] 4d10 5s2',   12,  5, 'transition metal'),
    'In': (49, 'In', 'Indium',         114.818,  1.78, 429.75, 2345,   '[Kr] 4d10 5s2 5p1',13,5, 'post-transition'),
    'Sn': (50, 'Sn', 'Tin',            118.710,  1.96, 505.08, 2875,   '[Kr] 4d10 5s2 5p2',14,5, 'post-transition'),
    'Sb': (51, 'Sb', 'Antimony',       121.760,  2.05, 903.78, 1860,   '[Kr] 4d10 5s2 5p3',15,5, 'metalloid'),
    'Te': (52, 'Te', 'Tellurium',      127.60,   2.1,  722.66, 1261,   '[Kr] 4d10 5s2 5p4',16,5, 'metalloid'),
    'I':  (53, 'I',  'Iodine',         126.904,  2.66, 386.85, 457.4,  '[Kr] 4d10 5s2 5p5',17,5, 'nonmetal'),
    'Xe': (54, 'Xe', 'Xenon',          131.293,  None, 161.4,  165.03, '[Kr] 4d10 5s2 5p6',18,5, 'noble gas'),
    'Cs': (55, 'Cs', 'Cesium',         132.905,  0.79, 301.59, 944,    '[Xe] 6s1',         1,  6, 'alkali metal'),
    'Ba': (56, 'Ba', 'Barium',         137.327,  0.89, 1000,   2170,   '[Xe] 6s2',         2,  6, 'alkaline earth'),
    'La': (57, 'La', 'Lanthanum',      138.905,  1.10, 1193,   3737,   '[Xe] 5d1 6s2',     3,  6, 'lanthanide'),
    'Ce': (58, 'Ce', 'Cerium',         140.116,  1.12, 1068,   3716,   '[Xe] 4f1 5d1 6s2', 3,  6, 'lanthanide'),
    'Pr': (59, 'Pr', 'Praseodymium',   140.908,  1.13, 1208,   3793,   '[Xe] 4f3 6s2',     3,  6, 'lanthanide'),
    'Nd': (60, 'Nd', 'Neodymium',      144.242,  1.14, 1297,   3347,   '[Xe] 4f4 6s2',     3,  6, 'lanthanide'),
    'Pm': (61, 'Pm', 'Promethium',     145,      1.13, 1315,   3273,   '[Xe] 4f5 6s2',     3,  6, 'lanthanide'),
    'Sm': (62, 'Sm', 'Samarium',       150.36,   1.17, 1345,   2067,   '[Xe] 4f6 6s2',     3,  6, 'lanthanide'),
    'Eu': (63, 'Eu', 'Europium',       151.964,  1.2,  1099,   1802,   '[Xe] 4f7 6s2',     3,  6, 'lanthanide'),
    'Gd': (64, 'Gd', 'Gadolinium',     157.25,   1.20, 1585,   3546,   '[Xe] 4f7 5d1 6s2', 3,  6, 'lanthanide'),
    'Tb': (65, 'Tb', 'Terbium',        158.925,  1.2,  1629,   3503,   '[Xe] 4f9 6s2',     3,  6, 'lanthanide'),
    'Dy': (66, 'Dy', 'Dysprosium',     162.500,  1.22, 1680,   2840,   '[Xe] 4f10 6s2',    3,  6, 'lanthanide'),
    'Ho': (67, 'Ho', 'Holmium',        164.930,  1.23, 1734,   2993,   '[Xe] 4f11 6s2',    3,  6, 'lanthanide'),
    'Er': (68, 'Er', 'Erbium',         167.259,  1.24, 1802,   3141,   '[Xe] 4f12 6s2',    3,  6, 'lanthanide'),
    'Tm': (69, 'Tm', 'Thulium',        168.934,  1.25, 1818,   2223,   '[Xe] 4f13 6s2',    3,  6, 'lanthanide'),
    'Yb': (70, 'Yb', 'Ytterbium',      173.045,  1.1,  1092,   1469,   '[Xe] 4f14 6s2',    3,  6, 'lanthanide'),
    'Lu': (71, 'Lu', 'Lutetium',       174.967,  1.27, 1936,   3675,   '[Xe] 4f14 5d1 6s2',3,  6, 'lanthanide'),
    'Hf': (72, 'Hf', 'Hafnium',        178.49,   1.3,  2506,   4876,   '[Xe] 4f14 5d2 6s2',4,  6, 'transition metal'),
    'Ta': (73, 'Ta', 'Tantalum',       180.948,  1.5,  3290,   5731,   '[Xe] 4f14 5d3 6s2',5,  6, 'transition metal'),
    'W':  (74, 'W',  'Tungsten',       183.84,   2.36, 3695,   5828,   '[Xe] 4f14 5d4 6s2',6,  6, 'transition metal'),
    'Re': (75, 'Re', 'Rhenium',        186.207,  1.9,  3459,   5869,   '[Xe] 4f14 5d5 6s2',7,  6, 'transition metal'),
    'Os': (76, 'Os', 'Osmium',         190.23,   2.2,  3306,   5285,   '[Xe] 4f14 5d6 6s2',8,  6, 'transition metal'),
    'Ir': (77, 'Ir', 'Iridium',        192.217,  2.20, 2719,   4701,   '[Xe] 4f14 5d7 6s2',9,  6, 'transition metal'),
    'Pt': (78, 'Pt', 'Platinum',       195.084,  2.28, 2041.4, 4098,   '[Xe] 4f14 5d9 6s1',10, 6, 'transition metal'),
    'Au': (79, 'Au', 'Gold',           196.967,  2.54, 1337.33,3129,   '[Xe] 4f14 5d10 6s1',11,6, 'transition metal'),
    'Hg': (80, 'Hg', 'Mercury',        200.592,  2.00, 234.32, 629.88, '[Xe] 4f14 5d10 6s2',12,6, 'transition metal'),
    'Tl': (81, 'Tl', 'Thallium',       204.383,  1.62, 577,    1746,   '[Xe] 4f14 5d10 6s2 6p1',13,6,'post-transition'),
    'Pb': (82, 'Pb', 'Lead',           207.2,    2.33, 600.61, 2022,   '[Xe] 4f14 5d10 6s2 6p2',14,6,'post-transition'),
    'Bi': (83, 'Bi', 'Bismuth',        208.980,  2.02, 544.55, 1837,   '[Xe] 4f14 5d10 6s2 6p3',15,6,'post-transition'),
    'Po': (84, 'Po', 'Polonium',       209,      2.0,  527,    1235,   '[Xe] 4f14 5d10 6s2 6p4',16,6,'metalloid'),
    'At': (85, 'At', 'Astatine',       210,      2.2,  575,    610,    '[Xe] 4f14 5d10 6s2 6p5',17,6,'nonmetal'),
    'Rn': (86, 'Rn', 'Radon',          222,      None, 202,    211.3,  '[Xe] 4f14 5d10 6s2 6p6',18,6,'noble gas'),
    'Fr': (87, 'Fr', 'Francium',       223,      0.7,  281,    950,    '[Rn] 7s1',          1,  7, 'alkali metal'),
    'Ra': (88, 'Ra', 'Radium',         226,      0.9,  973,    2010,   '[Rn] 7s2',          2,  7, 'alkaline earth'),
    'Ac': (89, 'Ac', 'Actinium',       227,      1.1,  1323,   3471,   '[Rn] 6d1 7s2',      3,  7, 'actinide'),
    'Th': (90, 'Th', 'Thorium',        232.038,  1.3,  2115,   5061,   '[Rn] 6d2 7s2',      3,  7, 'actinide'),
    'Pa': (91, 'Pa', 'Protactinium',   231.036,  1.5,  1841,   4300,   '[Rn] 5f2 6d1 7s2',  3,  7, 'actinide'),
    'U':  (92, 'U',  'Uranium',        238.029,  1.38, 1405.3, 4404,   '[Rn] 5f3 6d1 7s2',  3,  7, 'actinide'),
    'Np': (93, 'Np', 'Neptunium',      237,      1.36, 917,    4273,   '[Rn] 5f4 6d1 7s2',  3,  7, 'actinide'),
    'Pu': (94, 'Pu', 'Plutonium',      244,      1.28, 912.5,  3501,   '[Rn] 5f6 7s2',      3,  7, 'actinide'),
    'Am': (95, 'Am', 'Americium',      243,      1.13, 1449,   2880,   '[Rn] 5f7 7s2',      3,  7, 'actinide'),
    'Cm': (96, 'Cm', 'Curium',         247,      1.28, 1613,   3383,   '[Rn] 5f7 6d1 7s2',  3,  7, 'actinide'),
    'Bk': (97, 'Bk', 'Berkelium',      247,      1.3,  1259,   2900,   '[Rn] 5f9 7s2',      3,  7, 'actinide'),
    'Cf': (98, 'Cf', 'Californium',    251,      1.3,  1173,   None,   '[Rn] 5f10 7s2',     3,  7, 'actinide'),
    'Es': (99, 'Es', 'Einsteinium',    252,      1.3,  1133,   None,   '[Rn] 5f11 7s2',     3,  7, 'actinide'),
    'Fm': (100,'Fm', 'Fermium',        257,      1.3,  1800,   None,   '[Rn] 5f12 7s2',     3,  7, 'actinide'),
    'Md': (101,'Md', 'Mendelevium',    258,      1.3,  1100,   None,   '[Rn] 5f13 7s2',     3,  7, 'actinide'),
    'No': (102,'No', 'Nobelium',       259,      1.3,  1100,   None,   '[Rn] 5f14 7s2',     3,  7, 'actinide'),
    'Lr': (103,'Lr', 'Lawrencium',     266,      1.3,  1900,   None,   '[Rn] 5f14 7s2 7p1', 3,  7, 'actinide'),
    'Rf': (104,'Rf', 'Rutherfordium',  267,      None, 2400,   None,   '[Rn] 5f14 6d2 7s2', 4,  7, 'transition metal'),
    'Db': (105,'Db', 'Dubnium',        268,      None, None,   None,   '[Rn] 5f14 6d3 7s2', 5,  7, 'transition metal'),
    'Sg': (106,'Sg', 'Seaborgium',     271,      None, None,   None,   '[Rn] 5f14 6d4 7s2', 6,  7, 'transition metal'),
    'Bh': (107,'Bh', 'Bohrium',        272,      None, None,   None,   '[Rn] 5f14 6d5 7s2', 7,  7, 'transition metal'),
    'Hs': (108,'Hs', 'Hassium',        270,      None, None,   None,   '[Rn] 5f14 6d6 7s2', 8,  7, 'transition metal'),
    'Mt': (109,'Mt', 'Meitnerium',     278,      None, None,   None,   '[Rn] 5f14 6d7 7s2', 9,  7, 'transition metal'),
    'Ds': (110,'Ds', 'Darmstadtium',   281,      None, None,   None,   '[Rn] 5f14 6d8 7s2',10,  7, 'transition metal'),
    'Rg': (111,'Rg', 'Roentgenium',    282,      None, None,   None,   '[Rn] 5f14 6d9 7s2',11,  7, 'transition metal'),
    'Cn': (112,'Cn', 'Copernicium',    285,      None, None,   None,   '[Rn] 5f14 6d10 7s2',12, 7, 'transition metal'),
    'Nh': (113,'Nh', 'Nihonium',       286,      None, None,   None,   '[Rn] 5f14 6d10 7s2 7p1',13,7,'post-transition'),
    'Fl': (114,'Fl', 'Flerovium',      289,      None, None,   None,   '[Rn] 5f14 6d10 7s2 7p2',14,7,'post-transition'),
    'Mc': (115,'Mc', 'Moscovium',      290,      None, None,   None,   '[Rn] 5f14 6d10 7s2 7p3',15,7,'post-transition'),
    'Lv': (116,'Lv', 'Livermorium',    293,      None, None,   None,   '[Rn] 5f14 6d10 7s2 7p4',16,7,'post-transition'),
    'Ts': (117,'Ts', 'Tennessine',     294,      None, None,   None,   '[Rn] 5f14 6d10 7s2 7p5',17,7,'post-transition'),
    'Og': (118,'Og', 'Oganesson',      294,      None, None,   None,   '[Rn] 5f14 6d10 7s2 7p6',18,7,'noble gas'),
}

# Build lookup by atomic number and full name
_BY_NUMBER = {data[0]: sym for sym, data in ELEMENTS.items()}
_BY_NAME   = {data[2].lower(): sym for sym, data in ELEMENTS.items()}


def element_lookup(query):
    """Look up an element by symbol, name, or atomic number."""
    q = query.strip()
    sym = None

    if q.isdigit():
        sym = _BY_NUMBER.get(int(q))
    elif q.capitalize() in ELEMENTS:
        sym = q.capitalize()
    elif q.upper() in ELEMENTS:
        sym = q.upper()
    else:
        sym = _BY_NAME.get(q.lower())

    if sym is None:
        return f"Element not found: {query}"

    Z, s, name, mass, EN, mp_K, bp_K, config, group, period, cat = ELEMENTS[sym]

    def _tk(k): return f"{k} K  ({k - 273.15:.1f} °C)" if k else "—"
    def _n(v): return str(v) if v is not None else "—"

    return (
        f"{name} ({s})  —  Atomic number: {Z}  |  Period: {period}  |  Group: {group}\n"
        f"  Atomic mass:         {mass} u\n"
        f"  Category:            {cat}\n"
        f"  Electronegativity:   {_n(EN)}\n"
        f"  Melting point:       {_tk(mp_K)}\n"
        f"  Boiling point:       {_tk(bp_K)}\n"
        f"  Electron config:     {config}"
    )


def molar_mass(formula_str):
    """Calculate molar mass of a chemical formula. e.g. H2O, CaCO3, C6H12O6."""
    counts = _parse_formula(formula_str)
    if isinstance(counts, str):  # error
        return counts
    total = 0.0
    parts = []
    for sym, n in sorted(counts.items()):
        if sym not in ELEMENTS:
            return f"Unknown element: {sym}"
        mass = ELEMENTS[sym][3]
        contrib = mass * n
        total += contrib
        parts.append(f"{sym}: {n} × {mass} = {contrib:.4f}")
    return (f"Molar mass of {formula_str} = {total:.4f} g/mol\n  "
            + "\n  ".join(parts))


def _parse_formula(formula):
    """Parse a chemical formula into {element: count} dict."""
    # Handle parentheses: Ca(OH)2 → Ca + O2 + H2
    def _expand(f):
        # Repeatedly expand innermost parentheses
        pattern = re.compile(r'\(([^()]+)\)(\d*)')
        while '(' in f:
            def _mult(m):
                inner = m.group(1)
                mult = int(m.group(2)) if m.group(2) else 1
                # Parse inner and multiply
                inner_counts = _parse_simple(inner)
                return ''.join(f"{el}{n*mult}" for el, n in inner_counts.items())
            f = pattern.sub(_mult, f)
        return f

    expanded = _expand(formula)
    return _parse_simple(expanded)


def _parse_simple(formula):
    """Parse a formula with no parentheses."""
    counts = {}
    pattern = re.compile(r'([A-Z][a-z]?)(\d*)')
    for m in pattern.finditer(formula):
        el = m.group(1)
        n = int(m.group(2)) if m.group(2) else 1
        counts[el] = counts.get(el, 0) + n
    return counts


# ─────────────────────────────────────────────────────────────────────────────
# CHEMICAL EQUATION BALANCER
# Uses linear algebra: solve Ax = 0 for stoichiometric coefficients
# ─────────────────────────────────────────────────────────────────────────────

def balance_equation(equation_str):
    """
    Balance a chemical equation.
    Input:  'H2 + O2 -> H2O'  or  'H2 + O2 = H2O'
    Output: '2H2 + O2 → 2H2O'
    """
    # Normalize arrow
    eq = equation_str.strip()
    eq = re.sub(r'\s*->\s*|\s*=>\s*|\s*→\s*|\s*=\s*', '→', eq)

    if '→' not in eq:
        return "Provide equation with → or -> or = separating reactants and products"

    lhs_str, rhs_str = eq.split('→', 1)

    # Parse each side
    reactants = [re.sub(r'^(?:balance|balanced)\s+', '', s.strip(), flags=re.I) for s in lhs_str.split('+')]
    products  = [s.strip() for s in rhs_str.split('+')]

    all_compounds = reactants + products
    n_compounds = len(all_compounds)

    # Get all elements
    all_elements = set()
    comp_parsed = []
    for comp in all_compounds:
        parsed = _parse_formula(comp)
        if isinstance(parsed, str):
            return f"Could not parse compound: {comp}"
        comp_parsed.append(parsed)
        all_elements.update(parsed.keys())

    elements = sorted(all_elements)
    n_elements = len(elements)

    # Build matrix: rows = elements, cols = compounds
    # Reactants are positive, products are negative
    M = np.zeros((n_elements, n_compounds), dtype=float)
    for j, parsed in enumerate(comp_parsed):
        sign = 1 if j < len(reactants) else -1
        for i, el in enumerate(elements):
            M[i, j] = sign * parsed.get(el, 0)

    # Find null space using sympy for exact rational arithmetic
    M_sym = sp.Matrix(M.tolist())
    null = M_sym.nullspace()

    if not null:
        return f"Cannot balance: {equation_str}"

    # Take first null vector, make it integers
    vec = null[0]

    # Convert to positive integers
    coeffs = []
    for v in vec:
        r = sp.Rational(v).limit_denominator(1000)
        coeffs.append(r)

    # Find LCM of denominators to clear fractions
    from math import gcd
    from functools import reduce
    def lcm(a, b): return a * b // gcd(a, b)
    denoms = [int(c.q) for c in coeffs]
    common = reduce(lcm, denoms)
    int_coeffs = [int(abs(c * common)) for c in coeffs]

    # Simplify by dividing by GCD
    g = reduce(gcd, int_coeffs)
    int_coeffs = [c // g for c in int_coeffs]

    # Verify balance
    for i, el in enumerate(elements):
        lhs_sum = sum(int_coeffs[j] * comp_parsed[j].get(el, 0) for j in range(len(reactants)))
        rhs_sum = sum(int_coeffs[j+len(reactants)] * comp_parsed[j+len(reactants)].get(el, 0)
                      for j in range(len(products)))
        if lhs_sum != rhs_sum:
            return f"Balance verification failed for {el}: {lhs_sum} ≠ {rhs_sum}"

    # Format result
    def _fmt_compound(coeff, formula):
        return formula if coeff == 1 else f"{coeff}{formula}"

    lhs_balanced = " + ".join(_fmt_compound(int_coeffs[j], reactants[j])
                               for j in range(len(reactants)))
    rhs_balanced = " + ".join(_fmt_compound(int_coeffs[j+len(reactants)], products[j])
                               for j in range(len(products)))

    # Show element check
    check = []
    for el in elements:
        lhs_sum = sum(int_coeffs[j] * comp_parsed[j].get(el, 0) for j in range(len(reactants)))
        check.append(f"{el}:{lhs_sum}")

    return (f"Balanced: {lhs_balanced} → {rhs_balanced}\n"
            f"  Atoms: {',  '.join(check)}")


# ─────────────────────────────────────────────────────────────────────────────
# STOICHIOMETRY
# ─────────────────────────────────────────────────────────────────────────────

def moles_to_mass(moles, formula):
    mm_str = molar_mass(formula)
    mm = float(mm_str.split('=')[1].split('g')[0].strip())
    mass = float(moles) * mm
    return f"{moles} mol {formula} = {mass:.4f} g  (molar mass = {mm:.4f} g/mol)"


def mass_to_moles(mass_g, formula):
    mm_str = molar_mass(formula)
    mm = float(mm_str.split('=')[1].split('g')[0].strip())
    moles = float(mass_g) / mm
    return f"{mass_g} g {formula} = {moles:.6f} mol  (molar mass = {mm:.4f} g/mol)"


def percent_yield(actual, theoretical):
    pct = float(actual) / float(theoretical) * 100
    return f"Percent yield = {pct:.2f}%  ({actual} / {theoretical} × 100)"


def limiting_reagent(mass_a, formula_a, coeff_a, mass_b, formula_b, coeff_b):
    """Determine the limiting reagent in a reaction."""
    mm_a = float(molar_mass(formula_a).split('=')[1].split('g')[0].strip())
    mm_b = float(molar_mass(formula_b).split('=')[1].split('g')[0].strip())
    moles_a = float(mass_a) / mm_a
    moles_b = float(mass_b) / mm_b
    # Available moles relative to stoichiometry
    ratio_a = moles_a / float(coeff_a)
    ratio_b = moles_b / float(coeff_b)
    if ratio_a < ratio_b:
        limiting = formula_a
        excess   = formula_b
    else:
        limiting = formula_b
        excess   = formula_a
    return (f"Limiting reagent: {limiting}\n"
            f"  {formula_a}: {moles_a:.4f} mol  (ratio: {ratio_a:.4f})\n"
            f"  {formula_b}: {moles_b:.4f} mol  (ratio: {ratio_b:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# GAS LAWS
# ─────────────────────────────────────────────────────────────────────────────

R_GAS = 8.314462618  # J/(mol·K)


def ideal_gas(P=None, V=None, n=None, T=None):
    """PV = nRT — solve for the missing variable."""
    knowns = {k: v for k, v in [('P',P),('V',V),('n',n),('T',T)] if v is not None}
    if len(knowns) != 3:
        return "Provide exactly 3 of: P (Pa), V (m³), n (mol), T (K)"
    if P is None:
        val = float(knowns['n']) * R_GAS * float(knowns['T']) / float(knowns['V'])
        return f"P = {val:.4g} Pa  ({val/101325:.4g} atm)"
    if V is None:
        val = float(knowns['n']) * R_GAS * float(knowns['T']) / float(knowns['P'])
        return f"V = {val:.4g} m³  ({val*1000:.4g} L)"
    if n is None:
        val = float(knowns['P']) * float(knowns['V']) / (R_GAS * float(knowns['T']))
        return f"n = {val:.4g} mol"
    if T is None:
        val = float(knowns['P']) * float(knowns['V']) / (R_GAS * float(knowns['n']))
        return f"T = {val:.4g} K  ({val - 273.15:.4g} °C)"


def combined_gas(P1=None, V1=None, T1=None, P2=None, V2=None, T2=None):
    """P1V1/T1 = P2V2/T2 — solve for missing."""
    vals = {'P1':P1,'V1':V1,'T1':T1,'P2':P2,'V2':V2,'T2':T2}
    missing = [k for k, v in vals.items() if v is None]
    if len(missing) != 1:
        return "Provide exactly 5 of the 6 variables."
    m = missing[0]
    p1,v1,t1,p2,v2,t2 = [vals[k] for k in ['P1','V1','T1','P2','V2','T2']]
    if m == 'P1': result = float(p2)*float(v2)*float(t1)/(float(t2)*float(v1))
    elif m == 'V1': result = float(p2)*float(v2)*float(t1)/(float(t2)*float(p1))
    elif m == 'T1': result = float(p1)*float(v1)*float(t2)/(float(p2)*float(v2))
    elif m == 'P2': result = float(p1)*float(v1)*float(t2)/(float(t1)*float(v2))
    elif m == 'V2': result = float(p1)*float(v1)*float(t2)/(float(t1)*float(p2))
    elif m == 'T2': result = float(p1)*float(v1)*float(t2)/(float(p2)*float(v2)) # corrected below
    if m == 'T2': result = float(p2)*float(v2)*float(t1)/(float(p1)*float(v1))
    return f"{m} = {result:.4g}"


# ─────────────────────────────────────────────────────────────────────────────
# ACID-BASE CHEMISTRY
# ─────────────────────────────────────────────────────────────────────────────

import math as _math

def compute_pH(H_conc=None, pH=None, pOH=None, OH_conc=None):
    """Compute pH from any related quantity."""
    if H_conc is not None:
        pH_val = -_math.log10(float(H_conc))
        return f"[H⁺] = {H_conc} M  →  pH = {pH_val:.4f}  |  pOH = {14 - pH_val:.4f}"
    if pH is not None:
        h = 10**(-float(pH))
        oh = 10**(-(14-float(pH)))
        return f"pH = {pH}  →  [H⁺] = {h:.4e} M  |  [OH⁻] = {oh:.4e} M"
    if pOH is not None:
        pH_val = 14 - float(pOH)
        return f"pOH = {pOH}  →  pH = {pH_val:.4f}"
    if OH_conc is not None:
        pOH_val = -_math.log10(float(OH_conc))
        pH_val = 14 - pOH_val
        return f"[OH⁻] = {OH_conc} M  →  pOH = {pOH_val:.4f}  |  pH = {pH_val:.4f}"
    return "Provide one of: H_conc, pH, pOH, OH_conc"


def henderson_hasselbalch(pKa, conc_acid, conc_base):
    """pH = pKa + log([A⁻]/[HA])"""
    pH = float(pKa) + _math.log10(float(conc_base) / float(conc_acid))
    return (f"Henderson-Hasselbalch:\n"
            f"  pH = {pKa} + log({conc_base}/{conc_acid})\n"
            f"  pH = {pH:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# THERMOCHEMISTRY
# ─────────────────────────────────────────────────────────────────────────────

def gibbs(dH, dS, T):
    """ΔG = ΔH - TΔS"""
    dG = float(dH) - float(T) * float(dS)
    spontaneous = "spontaneous" if dG < 0 else "non-spontaneous"
    return (f"ΔG = ΔH - TΔS\n"
            f"  = {dH} - {T} × {dS}\n"
            f"  = {dG:.2f} J/mol  →  {spontaneous}")


def arrhenius(A, Ea, T):
    """k = A·e^(-Ea/RT)"""
    k = float(A) * _math.exp(-float(Ea) / (R_GAS * float(T)))
    return (f"Arrhenius equation: k = A·e^(-Ea/RT)\n"
            f"  k = {A} × e^(-{Ea} / ({R_GAS:.4f} × {T}))\n"
            f"  k = {k:.4e}")


def half_life(k, order=1):
    """Calculate half-life for reaction kinetics."""
    k = float(k)
    if order == 1:
        t_half = _math.log(2) / k
        return f"First-order half-life: t½ = ln(2)/k = {t_half:.4g} s"
    elif order == 2:
        # Needs initial concentration
        return "Second-order: t½ = 1/(k·[A]₀)  —  provide initial concentration"
    elif order == 0:
        return "Zero-order: t½ = [A]₀/(2k)  —  provide initial concentration"
    return f"Unknown order: {order}"


# ─────────────────────────────────────────────────────────────────────────────
# ELECTROCHEMISTRY
# ─────────────────────────────────────────────────────────────────────────────

FARADAY = 96485.33212  # C/mol
R_NERNST = 8.314462618

def nernst(E0, n_electrons, Q, T=298.15):
    """E = E° - (RT/nF) × ln(Q)"""
    E = float(E0) - (R_NERNST * float(T)) / (float(n_electrons) * FARADAY) * _math.log(float(Q))
    return (f"Nernst equation: E = E° - (RT/nF)·ln(Q)\n"
            f"  E = {E0} - ({R_NERNST:.4f}×{T}) / ({n_electrons}×{FARADAY:.2f}) × ln({Q})\n"
            f"  E = {E:.4f} V")


def faraday_electrolysis(current_A, time_s, n_electrons, molar_mass_g):
    """Mass deposited = (I×t×M)/(n×F)"""
    mass = (float(current_A) * float(time_s) * float(molar_mass_g)) / (float(n_electrons) * FARADAY)
    moles = (float(current_A) * float(time_s)) / (float(n_electrons) * FARADAY)
    return (f"Electrolysis (Faraday's law):\n"
            f"  Moles deposited = {moles:.6f} mol\n"
            f"  Mass deposited  = {mass:.4f} g")
