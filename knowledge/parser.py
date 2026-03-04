"""
MLang Phase 2 — Knowledge Parser
=================================
Maps natural language + symbol queries to knowledge domain functions.
Covers Physics, Chemistry, Biology, Medicine, Economics, Geography, Aerospace.
"""

import re

from .physics import (
    lookup_constant, list_constants, solve_formula, list_formulas, find_formula, FORMULAS, CONSTANTS
)
from .chemistry import (
    element_lookup, molar_mass, balance_equation,
    moles_to_mass, mass_to_moles, percent_yield, limiting_reagent,
    ideal_gas, combined_gas, compute_pH, henderson_hasselbalch,
    gibbs, arrhenius, half_life, nernst, faraday_electrolysis
)
from .domains import (
    # Biology
    biology_constant, physiology_ref, bacterial_growth,
    hardy_weinberg, mendelian, logistic_growth,
    # Medicine
    bmi, bsa_dubois, bsa_mosteller, weight_based_dose,
    bsa_based_dose, iv_rate, cockroft_gault,
    corrected_calcium, anion_gap, serum_osmolality, pharmacokinetics,
    # Economics
    gdp_expenditure, real_gdp, inflation_rate, money_multiplier,
    price_elasticity, break_even, capm, sharpe_ratio, consumer_surplus,
    # Geography
    country_lookup, haversine_distance, city_distance,
    world_record, timezone_diff,
    # Aerospace
    isa_atmosphere, tsiolkovsky, hohmann_transfer, kepler_period,
    escape_velocity, vis_viva, planet_lookup,
)


def _nums(s):
    return re.findall(r'-?[\d]+\.?[\d]*(?:e[+-]?\d+)?', s)


def _n(s, idx=0, default=None):
    nums = _nums(s)
    try: return float(nums[idx])
    except (IndexError, ValueError): return default


def _c(s): return s.strip()


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA SOLVER PARSER
# Handles: "F = ma, F=50, a=5"  or  "solve newton_second m=10 a=3"
# ─────────────────────────────────────────────────────────────────────────────

def _parse_known_values(text):
    """Extract variable assignments like F=50, m=10.5 from text."""
    # Find all var=value pairs
    pairs = re.findall(r'([A-Za-z][A-Za-z0-9_]*)\s*=\s*(-?[\d.]+(?:e[+-]?\d+)?)', text)
    return {k: float(v) for k, v in pairs}


def _try_formula_solve(text):
    """Try to interpret text as a formula solve request."""
    tl = text.lower()

    # Explicit formula name mention
    for fname in FORMULAS:
        if fname.lower() in tl:
            known = _parse_known_values(text)
            if known:
                return solve_formula(fname, known)

    # Equation string match like "F = ma, m=10, a=5"
    m = re.search(r'([A-Za-z_]+)\s*=\s*[A-Za-z*/()\s]+,(.+)', text)
    if m:
        formula_hint = m.group(1).lower()
        for fname in FORMULAS:
            if formula_hint in fname.lower():
                known = _parse_known_values(m.group(2))
                if known:
                    return solve_formula(fname, known)

    return None


# ─────────────────────────────────────────────────────────────────────────────
# MAIN KNOWLEDGE QUERY SOLVER
# ─────────────────────────────────────────────────────────────────────────────

def solve_knowledge(text):
    """
    Parse text as a knowledge query.
    Returns result string, or None if not recognized.
    """
    t = text.strip()
    tl = t.lower()

    # ══ PHYSICS CONSTANTS ════════════════════════════════════════════════

    const_keywords = [
        'speed of light', 'planck', 'boltzmann', 'gravitational constant',
        'avogadro', 'elementary charge', 'electron mass', 'proton mass',
        'permittivity', 'permeability', 'stefan-boltzmann', 'faraday constant',
        'fine structure', 'rydberg', 'bohr radius', 'gas constant',
    ]
    for kw in const_keywords:
        if kw in tl:
            result = lookup_constant(kw)
            if result: return result

    m = re.search(r'(?:value of|what is|constant)\s+([a-zA-Z_]+)\s*(?:constant|value)?', tl)
    if m:
        result = lookup_constant(m.group(1))
        if result: return result

    # Direct constant symbol lookup: "what is c", "value of G"
    m = re.match(r'what is\s+([a-zA-Z_]{1,6})\s*[?]?$', tl)
    if m:
        result = lookup_constant(m.group(1).strip())
        if result: return result

    if re.search(r'\blist\s+(?:all\s+)?(?:physical\s+)?constants\b', tl):
        return list_constants()

    if re.search(r'\blist\s+(?:all\s+)?(?:physics\s+)?formulas\b', tl):
        return list_formulas()

    # ══ FORMULA SOLVER ═══════════════════════════════════════════════════

    # "solve [formula] given/with ..."
    m = re.search(r'(?:solve|use|apply|calculate using)\s+([a-z_]+)\s+(?:given|with|for|where)\s+(.+)', tl)
    if m:
        fname = m.group(1)
        known = _parse_known_values(t[m.start(2):])
        if known:
            return solve_formula(fname, known)

    # "find [formula_name]" with variable assignments in text
    known_vals = _parse_known_values(t)
    if len(known_vals) >= 1:
        # Try to identify formula from context
        formula_result = _try_formula_solve(t)
        if formula_result:
            return formula_result

    # Physics word problems: "an object with mass 10kg accelerates at 3 m/s²"
    physics_patterns = [
        # F = ma variants
        (r'(?:force|F)\s*(?:with|for|on)?\s*(?:mass|m)\s*(?:of\s*)?(-?[\d.]+)\s*kg.*?(?:acceleration|a)\s*(?:of\s*)?(-?[\d.]+)',
         lambda m: solve_formula('newton_second', {'m': float(m.group(1)), 'a': float(m.group(2))})),
        (r'(?:mass|m)\s*(?:of\s*)?(-?[\d.]+)\s*kg.*?(?:force|F)\s*(?:of\s*)?(-?[\d.]+)\s*N',
         lambda m: solve_formula('newton_second', {'m': float(m.group(1)), 'F': float(m.group(2))})),
        # KE
        (r'(?:kinetic energy|KE)\s*(?:of\s*)?(?:object|mass|m)?\s*(-?[\d.]+)\s*kg.*?(?:velocity|speed|v)\s*(-?[\d.]+)',
         lambda m: solve_formula('kinetic_energy', {'m': float(m.group(1)), 'v': float(m.group(2))})),
        # PE
        (r'(?:potential energy|PE).*?mass\s*(-?[\d.]+)\s*kg.*?height\s*(-?[\d.]+)',
         lambda m: solve_formula('potential_energy', {'m': float(m.group(1)), 'h': float(m.group(2)), 'g': 9.80665})),
        # Ohm's law
        (r'(?:voltage|V)\s*(?:with|for)?\s*(?:current|I)\s*(-?[\d.]+)\s*A.*?(?:resistance|R)\s*(-?[\d.]+)',
         lambda m: solve_formula('ohm', {'I': float(m.group(1)), 'Rr': float(m.group(2))})),
        (r'(?:current|I).*?(?:voltage|V)\s*(-?[\d.]+)\s*V.*?(?:resistance|R)\s*(-?[\d.]+)',
         lambda m: solve_formula('ohm', {'V': float(m.group(1)), 'Rr': float(m.group(2))})),
        # E=mc²
        (r'(?:energy|E)\s*(?:equivalent|=)?\s*(?:of\s*)?mass\s*(-?[\d.]+)\s*kg',
         lambda m: solve_formula('mass_energy', {'m': float(m.group(1)), 'c': 299792458})),
        # Wave speed
        (r'(?:wavelength|lambda|λ)\s*(?:with|for)?\s*(?:frequency|f)\s*(-?[\d.]+).*?(?:speed|v)\s*(-?[\d.]+)',
         lambda m: solve_formula('wave_speed', {'f': float(m.group(1)), 'v': float(m.group(2))})),
        # Orbital period
        (r'(?:orbital period|period|T)\s*(?:of)?\s*(?:orbit at)?\s*(?:radius|r)\s*(-?[\d.]+e?-?[\d]*)',
         lambda m: solve_formula('orbital_period', {'r': float(m.group(1)), 'G': 6.674e-11, 'M': 5.972e24})),
    ]

    for pattern, handler in physics_patterns:
        m = re.search(pattern, tl)
        if m:
            return handler(m)

    # ══ CHEMISTRY ════════════════════════════════════════════════════════

    # Element lookup
    m = re.search(r'(?:element|atom)\s+(?:of\s+|called\s+|for\s+)?([A-Z][a-z]?|[A-Za-z]{3,})', t)
    if m:
        result = element_lookup(m.group(1))
        if 'not found' not in result: return result

    # Element by number
    m = re.search(r'element\s+(?:number|#|atomic number)?\s*(\d+)', tl)
    if m:
        return element_lookup(m.group(1))

    # Element by symbol (short)
    m = re.match(r'^([A-Z][a-z]?)\s*$', t.strip())
    if m:
        result = element_lookup(m.group(1))
        if 'not found' not in result: return result

    # Molar mass
    m = re.search(r'(?:molar mass|molecular weight|formula weight)\s+(?:of\s+)?([A-Z][a-zA-Z0-9()]+)', t)
    if m: return molar_mass(m.group(1))

    # Balance equation
    if re.search(r'(?:balance|balanced)\s+.+(?:->|→|=>|=)\s*.+', tl) or \
       re.search(r'.+(?:->|→).+', t):
        # Check it looks like a chemical equation
        if re.search(r'[A-Z][a-z]?\d*', t) and re.search(r'(?:->|→|=>)', t):
            return balance_equation(t)

    m = re.search(r'(?:balance|balanced)\s+(?:equation|reaction)?\s*:?\s*(.+)', tl)
    if m:
        return balance_equation(m.group(1))

    # Stoichiometry
    m = re.search(r'(?:moles?|mol)\s+(?:to\s+mass|of)\s+(.+?)\s+(?:from|with|=|is)\s+(-?[\d.]+)', tl)
    if m: return moles_to_mass(m.group(2), m.group(1))

    m = re.search(r'(-?[\d.]+)\s*g(?:rams?)?\s+(?:of\s+)?([A-Z][a-zA-Z0-9()]+)\s+(?:to|in|is)\s+mol', tl)
    if m: return mass_to_moles(m.group(1), m.group(2))

    m = re.search(r'(-?[\d.]+)\s*mol(?:es?)?\s+(?:of\s+)?([A-Z][a-zA-Z0-9()]+)', t)
    if m: return moles_to_mass(m.group(1), m.group(2))

    # pH
    m = re.search(r'pH\s*=\s*(-?[\d.]+)', tl)
    if m: return compute_pH(pH=float(m.group(1)))

    m = re.search(r'pH\s+(?:of|with|for)?\s*(?:\[H\+\]\s*=\s*)?(-?[\d.e+-]+)', tl)
    if m:
        val = float(m.group(1))
        if val > 0 and val < 1:
            return compute_pH(H_conc=val)
        elif 0 <= val <= 14:
            return compute_pH(pH=val)

    m = re.search(r'\[H\+?\]\s*=\s*(-?[\d.e+-]+)', t)
    if m: return compute_pH(H_conc=float(m.group(1)))

    m = re.search(r'\[OH-?\]\s*=\s*(-?[\d.e+-]+)', t)
    if m: return compute_pH(OH_conc=float(m.group(1)))

    # Gas laws - direct variable assignments
    if re.search(r'ideal gas', tl):
        known = _parse_known_values(t)
        gas_vars = {k: v for k, v in known.items() if k in ['P','V','n','T']}
        if len(gas_vars) == 3:
            return ideal_gas(**{k: gas_vars[k] for k in gas_vars})

    m = re.search(r'(?:boyle|charles|combined)\s+(?:gas\s+)?law', tl)
    if m:
        known = _parse_known_values(t)
        if known:
            return combined_gas(**{k: v for k, v in known.items()
                                   if k in ['P1','V1','T1','P2','V2','T2']})

    # Gibbs free energy
    m = re.search(r'gibbs.+dH\s*=\s*(-?[\d.]+).+dS\s*=\s*(-?[\d.]+).+T\s*=\s*(-?[\d.]+)', tl)
    if m: return gibbs(m.group(1), m.group(2), m.group(3))

    m = re.search(r'ΔG.+ΔH\s*=\s*(-?[\d.]+).+ΔS\s*=\s*(-?[\d.]+).+T\s*=\s*(-?[\d.]+)', t)
    if m: return gibbs(m.group(1), m.group(2), m.group(3))

    # Henderson-Hasselbalch
    m = re.search(r'henderson.+pKa\s*=\s*(-?[\d.]+).+\[base\]\s*=\s*(-?[\d.]+).+\[acid\]\s*=\s*(-?[\d.]+)', tl)
    if m: return henderson_hasselbalch(m.group(1), m.group(3), m.group(2))

    # Arrhenius
    m = re.search(r'arrhenius.+A\s*=\s*(-?[\d.e+-]+).+Ea\s*=\s*(-?[\d.]+).+T\s*=\s*(-?[\d.]+)', tl)
    if m: return arrhenius(m.group(1), m.group(2), m.group(3))

    # Nernst
    m = re.search(r'nernst.+E0\s*=\s*(-?[\d.]+).+n\s*=\s*(\d+).+Q\s*=\s*(-?[\d.e+-]+)', tl)
    if m: return nernst(m.group(1), m.group(2), m.group(3))

    # ══ BIOLOGY ══════════════════════════════════════════════════════════

    m = re.search(r'(?:how many|count|number of)\s+(.+?)\s+(?:in|of)?\s+(?:human|the|a)?\s*(?:body|genome|brain|cell)', tl)
    if m: return biology_constant(m.group(1) + ' brain' if 'brain' in tl else m.group(1))

    # Direct bio constant queries
    bio_direct = ['neurons', 'synapses', 'cells in body', 'blood volume', 'rbc lifespan',
                  'dna', 'genome', 'atp energy', 'cell diameter']
    for kw in bio_direct:
        if kw in tl:
            return biology_constant(kw)

    m = re.search(r'(?:bacterial growth|bacteria grow).+N0?\s*=\s*(-?[\d.e+-]+).+t(?:ime)?\s*=\s*(-?[\d.]+).+td?\s*=\s*(-?[\d.]+)', tl)
    if m: return bacterial_growth(m.group(1), m.group(2), m.group(3))

    m = re.search(r'hardy.?weinberg.+(?:p\s*=\s*(-?[\d.]+)|q\s*=\s*(-?[\d.]+)|freq_aa\s*=\s*(-?[\d.]+))', tl)
    if m:
        p = float(m.group(1)) if m.group(1) else None
        q = float(m.group(2)) if m.group(2) else None
        freq_aa = float(m.group(3)) if m.group(3) else None
        return hardy_weinberg(p=p, q=q, freq_aa=freq_aa)

    if re.search(r'mendelian|mendel', tl):
        if 'dihybrid' in tl: return mendelian('dihybrid')
        if 'testcross' in tl: return mendelian('testcross')
        return mendelian('monohybrid')

    # Normal reference values
    bio_ref_keywords = [
        'heart rate', 'blood pressure', 'normal glucose', 'hemoglobin',
        'white blood cell', 'platelet', 'sodium level', 'potassium level',
        'creatinine', 'cholesterol', 'TSH', 'calcium level', 'albumin',
        'normal temperature', 'body temperature', 'respiratory rate',
    ]
    for kw in bio_ref_keywords:
        if kw in tl:
            return physiology_ref(kw)

    # ══ MEDICINE ═════════════════════════════════════════════════════════

    # BMI - more flexible: "bmi 70 1.75" or "bmi weight 70 height 1.75"
    m = re.search(r'bmi.+?(-?[\d.]+)\s*kg.+?(-?[\d.]+)\s*m(?:eters?)?(?!\d)', tl)
    if m: return bmi(m.group(1), m.group(2))
    m = re.search(r'bmi\s+(-?[\d.]+)\s+(-?[\d.]+)', tl)
    if m:
        w, h = float(m.group(1)), float(m.group(2))
        # heuristic: if second number looks like height in meters (0.5-2.5)
        if 0.5 <= h <= 2.5:
            return bmi(w, h)
        # might be cm
        if 100 <= h <= 250:
            return bmi(w, h/100)

    # Creatinine clearance - more flexible
    m = re.search(r'(?:creatinine clearance|CrCl|cockcroft).+?(\d+)\s+years?.+?(\d+)\s*kg.+?(-?[\d.]+)\s*mg', tl)
    if m:
        sex = 'female' if 'female' in tl or 'woman' in tl else 'male'
        return cockroft_gault(m.group(1), m.group(2), m.group(3), sex)

    m = re.search(r'creatinine clearance\s+age\s+(\d+)\s+(\d+)\s*kg\s+(-?[\d.]+)', tl)
    if m:
        sex = 'female' if 'female' in tl or 'woman' in tl else 'male'
        return cockroft_gault(m.group(1), m.group(2), m.group(3), sex)

    # Anion gap
    m = re.search(r'anion gap.+Na\s*(?:=\s*)?(-?[\d.]+).+Cl\s*(?:=\s*)?(-?[\d.]+).+HCO3?\s*(?:=\s*)?(-?[\d.]+)', t)
    if m: return anion_gap(m.group(1), m.group(2), m.group(3))

    # Corrected calcium
    m = re.search(r'corrected calcium.+Ca\s*(?:=\s*)?(-?[\d.]+).+albumin\s*(?:=\s*)?(-?[\d.]+)', tl)
    if m: return corrected_calcium(m.group(1), m.group(2))

    # Osmolality
    m = re.search(r'osmolality.+Na\s*(?:=\s*)?(-?[\d.]+).+glucose\s*(?:=\s*)?(-?[\d.]+).+BUN\s*(?:=\s*)?(-?[\d.]+)', tl)
    if m: return serum_osmolality(m.group(1), m.group(2), m.group(3))

    # ══ ECONOMICS ════════════════════════════════════════════════════════

    # GDP
    m = re.search(r'gdp.+C\s*=\s*(-?[\d.]+).+I\s*=\s*(-?[\d.]+).+G\s*=\s*(-?[\d.]+).+X\s*=\s*(-?[\d.]+).+M\s*=\s*(-?[\d.]+)', tl)
    if m: return gdp_expenditure(m.group(1), m.group(2), m.group(3), m.group(4), m.group(5))

    # Inflation
    m = re.search(r'inflation.+?(-?[\d.]+).+?(-?[\d.]+)', tl)
    if m and 'cpi' in tl: return inflation_rate(m.group(1), m.group(2))

    m = re.search(r'inflation rate.+?(-?[\d.]+).+?(-?[\d.]+)', tl)
    if m: return inflation_rate(m.group(1), m.group(2))

    m = re.search(r'(?:money multiplier|multiplier).+reserve\s*(?:ratio\s*)?(?:of\s*)?(-?[\d.]+)', tl)
    if m: return money_multiplier(m.group(1))

    m = re.search(r'price elasticity.+(-?[\d.]+)%.+(-?[\d.]+)%', tl)
    if m: return price_elasticity(m.group(1), m.group(2))

    m = re.search(r'break.?even.+(?:fixed|FC)\s*(?:costs?\s*)?(?:of\s*)?(-?[\d.]+).+(?:price|P)\s*(?:of\s*)?(-?[\d.]+).+(?:variable|VC)\s*(?:costs?\s*)?(?:of\s*)?(-?[\d.]+)', tl)
    if m: return break_even(m.group(1), m.group(2), m.group(3))

    m = re.search(r'capm.+rf\s*=\s*(-?[\d.]+).+beta\s*=\s*(-?[\d.]+).+rm\s*=\s*(-?[\d.]+)', tl)
    if m: return capm(m.group(1), m.group(2), m.group(3))

    # ══ GEOGRAPHY ════════════════════════════════════════════════════════

    # Distance between cities
    m = re.search(r'distance\s+(?:from|between)\s+([A-Za-z\s]+?)\s+(?:to|and)\s+([A-Za-z\s]+?)(?:\s*\?|$)', tl)
    if m:
        c1 = _c(m.group(1))
        c2 = _c(m.group(2))
        result = city_distance(c1, c2)
        if 'not found' not in result: return result
        # Try coordinates
        coords = re.findall(r'(-?[\d.]+)\s*,\s*(-?[\d.]+)', t)
        if len(coords) >= 2:
            return haversine_distance(*coords[0], *coords[1])

    # Haversine from coordinates
    m = re.search(r'haversine\s+(-?[\d.]+)\s*,\s*(-?[\d.]+)\s+(?:to|and)\s+(-?[\d.]+)\s*,\s*(-?[\d.]+)', tl)
    if m: return haversine_distance(m.group(1), m.group(2), m.group(3), m.group(4))

    # Country info
    m = re.search(r'(?:capital|area|info|about|country)\s+(?:of\s+)?([A-Z][a-zA-Z\s]+?)(?:\s*\?|$)', t)
    if m:
        result = country_lookup(m.group(1))
        if 'not found' not in result: return result

    # World records
    world_record_keywords = [
        'highest mountain', 'tallest mountain', 'mount everest',
        'deepest ocean', 'mariana trench',
        'longest river', 'nile',
        'largest ocean', 'pacific ocean',
        'largest country', 'smallest country',
        'deepest lake', 'lake baikal',
        'largest lake', 'caspian',
        'tallest waterfall', 'angel falls',
        'earth circumference', 'earth radius', 'earth mass',
        'moon distance', 'sun distance', 'sun mass',
        'speed of sound',
    ]
    for kw in world_record_keywords:
        if kw in tl:
            return world_record(kw)

    # Planet info
    planets = ['mercury','venus','earth','mars','jupiter','saturn','uranus','neptune']
    for planet in planets:
        if planet in tl and any(w in tl for w in ['mass','radius','gravity','period','orbit','moon','escape']):
            return planet_lookup(planet)

    # ══ AEROSPACE ════════════════════════════════════════════════════════

    # ISA atmosphere
    m = re.search(r'(?:atmosphere|isa|air)\s+(?:at\s+)?(?:altitude\s+)?(-?[\d.]+)\s*(?:m|meters?|km|kilometers?)', tl)
    if m:
        alt = float(m.group(1))
        if 'km' in tl[m.start():m.start()+20]: alt *= 1000
        return isa_atmosphere(alt)

    # Tsiolkovsky
    m = re.search(r'(?:rocket|tsiolkovsky|delta.?v).+Isp\s*=\s*(-?[\d.]+).+m0\s*=\s*(-?[\d.e+-]+).+mf\s*=\s*(-?[\d.e+-]+)', tl)
    if m: return tsiolkovsky(m.group(1), m.group(2), m.group(3))

    m = re.search(r'(?:rocket equation|tsiolkovsky).+(-?[\d.]+)\s*s.+(-?[\d.e+-]+)\s*kg.+(-?[\d.e+-]+)\s*kg', tl)
    if m: return tsiolkovsky(m.group(1), m.group(2), m.group(3))

    # Hohmann transfer
    m = re.search(r'hohmann.+r1\s*=\s*(-?[\d.e+-]+).+r2\s*=\s*(-?[\d.e+-]+)', tl)
    if m: return hohmann_transfer(m.group(1), m.group(2))

    # Kepler period
    m = re.search(r'(?:orbital period|kepler).+(?:semi.major|radius|a)\s*(?:=\s*)?(-?[\d.e+-]+)', tl)
    if m: return kepler_period(m.group(1))

    # Escape velocity
    m = re.search(r'escape velocity', tl)
    if m:
        known = _parse_known_values(t)
        M = known.get('M', 5.972e24)
        r = known.get('r', 6.371e6)
        return escape_velocity(M, r)

    # Vis-viva
    m = re.search(r'vis.?viva.+r\s*=\s*(-?[\d.e+-]+).+a\s*=\s*(-?[\d.e+-]+)', tl)
    if m: return vis_viva(m.group(1), m.group(2))

    # Planet lookup
    m = re.search(r'(?:planet|data for|info on|about)\s+([A-Za-z]+)', tl)
    if m:
        result = planet_lookup(m.group(1))
        if 'not found' not in result: return result

    return None  # Not a knowledge query

# ─────────────────────────────────────────────────────────────────────────────
# PATCH — additional patterns for common queries
# ─────────────────────────────────────────────────────────────────────────────

def _patch_solve_knowledge(text):
    """Extended patterns that supplement solve_knowledge."""
    t = text.strip()
    tl = t.lower()

    # "mass of electron/proton/neutron"
    particle_map = {
        'electron': 'me', 'proton': 'mp', 'neutron': 'mn',
    }
    m = re.search(r'(?:mass|weight)\s+of\s+(electron|proton|neutron)', tl)
    if m:
        return lookup_constant(particle_map[m.group(1)])

    # "pH of X M solution" or "pH of 0.001"
    m = re.search(r'ph\s+(?:of\s+)?(-?[\d.e+-]+)\s*(?:M|mol(?:ar)?)?', tl)
    if m:
        val = float(m.group(1))
        if val > 0:
            if val < 1:
                return compute_pH(H_conc=val)
            elif val <= 14:
                return compute_pH(pH=val)

    # "ideal gas X moles at YK in Z m3" natural language
    m = re.search(r'ideal gas\s+(-?[\d.]+)\s+mol(?:es?)?\s+at\s+(-?[\d.]+)\s*k\s+in\s+(-?[\d.]+)\s*m', tl)
    if m:
        return ideal_gas(n=float(m.group(1)), T=float(m.group(2)), V=float(m.group(3)))

    m = re.search(r'ideal gas\s+(-?[\d.]+)\s+mol(?:es?)?\s+(-?[\d.]+)\s*k\s+(-?[\d.]+)\s*(?:m3|m³|litre|l\b)', tl)
    if m:
        V = float(m.group(3))
        if 'litre' in tl or re.search(r'\d+\s*l\b', tl[m.start():]):
            V = V / 1000  # liters to m³
        return ideal_gas(n=float(m.group(1)), T=float(m.group(2)), V=V)

    # "F = ma with m=10 a=5" or "kinetic energy m=2 v=10"
    # Map formula keywords to formula names
    formula_keywords = {
        'newton': 'newton_second', 'f = ma': 'newton_second', 'fma': 'newton_second',
        'kinetic energy': 'kinetic_energy', 'ke': 'kinetic_energy',
        'potential energy': 'potential_energy', 'pe ': 'potential_energy',
        'momentum': 'momentum',
        'work done': 'work', 'work =': 'work',
        'power ': 'power',
        'centripetal': 'centripetal',
        'ohm': 'ohm', 'v = ir': 'ohm', 'vir': 'ohm',
        'electric power': 'power_elec',
        'ideal gas': 'ideal_gas',
        'carnot': 'carnot',
        'mass energy': 'mass_energy', 'e = mc': 'mass_energy',
        'time dilation': 'time_dilation',
        'length contraction': 'length_contract',
        'lorentz': 'lorentz',
        'de broglie': 'de_broglie', 'de_broglie': 'de_broglie',
        'hydrogen energy': 'hydrogen_energy',
        'escape velocity': 'escape_velocity',
        'orbital velocity': 'orbital_velocity',
        'orbital period': 'orbital_period',
        'wave speed': 'wave_speed', 'v = fl': 'wave_speed',
        'snell': 'snell',
        'doppler': 'doppler',
        'coulomb': 'coulomb',
        'hydrostatic': 'hydrostatic',
        'buoyancy': 'buoyancy',
        'reynolds': 'reynolds',
        'vis viva': 'vis_viva', 'vis-viva': 'vis_viva',
        'lift': 'lift', 'drag': 'drag', 'mach': 'mach',
        'heat transfer': 'heat', 'calorimetry': 'heat',
        'thermal expansion': 'thermal_expansion',
        'stefan': 'stefan_boltzmann',
        'photoelectric': 'photoelectric',
        'photon energy': 'photon_energy_f',
    }

    known = _parse_known_values(t)
    # Handle "v=0.8c" → v = 0.8 * 299792458
    c_match = re.findall(r'([A-Za-z]\w*)\s*=\s*([\d.]+)\s*[*×]?\s*c\b', t)
    for var, coeff in c_match:
        known[var] = float(coeff) * 299792458

    for kw, fname in formula_keywords.items():
        if kw in tl:
            if known:
                result = solve_formula(fname, known)
                if result and 'Unknown' not in result and 'error' not in result.lower():
                    return result

    # Generic: variable assignments present → try all matching formulas
    if len(known) >= 2:
        for fname, fdata in FORMULAS.items():
            fvars = set(fdata['vars'].keys())
            if len(fvars.intersection(known.keys())) >= len(known) - 1:
                result = solve_formula(fname, known)
                if result and 'Unknown' not in result and 'Too many' not in result:
                    return result

    return None


# Monkey-patch solve_knowledge to include extended patterns
_orig_solve_knowledge = solve_knowledge

def solve_knowledge(text):
    _err = ('Too many unknowns', 'Unknown formula', 'No solution found',
            'Solve error', 'ISA model above', 'Cannot parse', 'not found')
    result = _orig_solve_knowledge(text)
    if result is not None and not any(result.startswith(e) for e in _err):
        return result
    patch = _patch_solve_knowledge(text)
    if patch is not None:
        return patch
    return result  # return original error if patch also failed


# ── AUTO-CONSTANT FILLING ────────────────────────────────────────────────────
# These constants are auto-substituted when a formula needs them but user didn't provide

_AUTO_CONST = {
    'c': 299792458, 'h': 6.62607015e-34, 'G': 6.67430e-11,
    'g': 9.80665, 'g0': 9.80665, 'R': 8.314462618,
    'NA': 6.02214076e23, 'kB': 1.380649e-23,
    'me': 9.1093837015e-31, 'mp': 1.67262192369e-27,
    'k': 8.9875517923e9,   # Coulomb constant
    'k_e': 8.9875517923e9, # Coulomb constant alt
}

_orig_solve_formula = solve_formula

def solve_formula_auto(fname, known_vars):
    """solve_formula that auto-fills physical constants."""
    if fname not in FORMULAS:
        return _orig_solve_formula(fname, known_vars)
    fvars = set(FORMULAS[fname]['vars'].keys())
    # Auto-fill any known constants the user omitted
    augmented = dict(known_vars)
    for var in fvars:
        if var not in augmented and var in _AUTO_CONST:
            augmented[var] = _AUTO_CONST[var]
    return _orig_solve_formula(fname, augmented)


def _patch_solve_knowledge_v2(text):
    """Extended v2 patterns."""
    t = text.strip()
    tl = t.lower()

    # "v = 0.8c" → extract v as fraction of c
    c_val = 299792458
    v_from_c = None
    m = re.search(r'v\s*=\s*([\d.]+)\s*[*×]?\s*c', tl)
    if m:
        v_from_c = float(m.group(1)) * c_val

    # Time dilation: "time dilation v=0.8c" or "time dilation t=10 v=0.8c"
    if 'time dilation' in tl or 'time contraction' in tl:
        known = _parse_known_values(t)
        if v_from_c is not None:
            known['v'] = v_from_c
        # Need gamma - compute it
        v = known.get('v')
        if v is not None:
            import sympy as sp
            gamma = float((1 / sp.sqrt(1 - (v/c_val)**2)).evalf())
            t_obs = known.get('t', known.get('t_observed', 1))
            result = solve_formula('time_dilation', {'t_observed': t_obs, 'gamma': gamma})
            return f"v = {v:.6g} m/s → γ = {gamma:.6f}\n" + result

    # Length contraction: "length contraction v=0.8c L=100"
    if 'length contraction' in tl or 'length contract' in tl:
        known = _parse_known_values(t)
        if v_from_c is not None:
            known['v'] = v_from_c
        v = known.get('v')
        if v is not None:
            import sympy as sp
            gamma = float((1 / sp.sqrt(1 - (v/c_val)**2)).evalf())
            L = known.get('L', known.get('L_proper', 1))
            L_contracted = L / gamma
            return f"v = {v:.6g} m/s → γ = {gamma:.6f}\nL' = {L_contracted:.6g} m  (from L = {L} m)"

    # Lorentz factor: "lorentz factor v=0.9c"
    if 'lorentz' in tl:
        known = _parse_known_values(t)
        if v_from_c is not None:
            known['v'] = v_from_c
        v = known.get('v')
        if v:
            return solve_formula_auto('lorentz', {'v': v})

    # E=mc² with auto-c
    if re.search(r'e\s*=\s*mc|mass.?energy|energy equivalent', tl):
        known = _parse_known_values(t)
        if v_from_c is not None: known['v'] = v_from_c
        if 'm' in known:
            return solve_formula_auto('mass_energy', known)

    # de Broglie with auto-h
    if 'de broglie' in tl or 'debroglie' in tl:
        known = _parse_known_values(t)
        return solve_formula_auto('de_broglie', known)

    # Photon energy with auto-h,c
    if 'photon energy' in tl:
        known = _parse_known_values(t)
        if 'f' in known or 'freq' in tl:
            return solve_formula_auto('photon_energy_f', known)
        if 'lambda' in known or 'wavelength' in tl:
            return solve_formula_auto('photon_energy_l', known)

    # Tsiolkovsky - use direct function
    if 'tsiolkovsky' in tl or ('rocket' in tl and 'delta' in tl) or 'delta-v' in tl:
        known = _parse_known_values(t)
        Isp = known.get('Isp', known.get('isp'))
        m0  = known.get('m0', known.get('m_0'))
        mf  = known.get('mf', known.get('m_f'))
        if Isp and m0 and mf:
            return tsiolkovsky(Isp, m0, mf)

    # ISA extended atmosphere (above 20km)
    if 'isa' in tl or 'atmosphere at' in tl:
        m = re.search(r'(-?[\d.]+)\s*(?:km|kilometers?)', tl)
        if m:
            alt_km = float(m.group(1))
            # Extend ISA to stratosphere
            return _isa_extended(alt_km * 1000)
        m = re.search(r'(-?[\d.]+)\s*(?:m\b|meters?)', tl)
        if m:
            return _isa_extended(float(m.group(1)))

    # Generic formula solve with auto-constants
    formula_keywords_v2 = {
        'time dilation': 'time_dilation',
        'length contraction': 'length_contract',
        'de broglie': 'de_broglie',
        'photon': 'photon_energy_f',
        'mass energy': 'mass_energy', 'e=mc': 'mass_energy',
        'hydrogen energy level': 'hydrogen_energy',
        'orbital period': 'orbital_period',
        'escape velocity': 'escape_velocity',
    }
    known = _parse_known_values(t)
    if v_from_c:
        known['v'] = v_from_c
    for kw, fname in formula_keywords_v2.items():
        if kw in tl and known:
            return solve_formula_auto(fname, known)

    return None


def _isa_extended(altitude_m):
    """ISA atmosphere model extended to 47km."""
    # ISA layers: (base_alt, base_T, base_P, lapse_rate)
    layers = [
        (0,     288.15, 101325.0,   -0.0065),  # troposphere
        (11000, 216.65, 22632.1,     0.0),      # lower stratosphere (isothermal)
        (20000, 216.65, 5474.89,     0.001),    # middle stratosphere
        (32000, 228.65, 868.019,     0.0028),   # upper stratosphere
        (47000, 270.65, 110.906,     0.0),      # stratopause (isothermal)
    ]
    h = float(altitude_m)
    R_air = 287.05287  # J/(kg·K)
    g = 9.80665
    
    # Find the right layer
    layer = layers[0]
    for i in range(len(layers)-1):
        if layers[i][0] <= h < layers[i+1][0]:
            layer = layers[i]
            break
        if h >= layers[-1][0]:
            layer = layers[-1]
    
    h0, T0, P0, L = layer
    dh = h - h0
    
    if abs(L) < 1e-10:
        # Isothermal
        T = T0
        P = P0 * sp_exp(-g * dh / (R_air * T0))
    else:
        T = T0 + L * dh
        P = P0 * (T / T0) ** (-g / (L * R_air))
    
    rho = P / (R_air * T)
    a = sp_sqrt(1.4 * R_air * T)  # speed of sound
    T_celsius = T - 273.15
    
    return (f"ISA at {altitude_m/1000:.1f} km altitude:\n"
            f"  Temperature: {T:.2f} K  ({T_celsius:.1f} °C)\n"
            f"  Pressure:    {P:.4g} Pa  ({P/101325:.4f} atm)\n"
            f"  Density:     {rho:.4g} kg/m³\n"
            f"  Speed of sound: {a:.1f} m/s")


import math as _math
def sp_exp(x): return _math.exp(x)
def sp_sqrt(x): return _math.sqrt(x)


# Extend the patch chain
_prev_patch = _patch_solve_knowledge

def _patch_solve_knowledge(text):
    r = _prev_patch(text)
    # Skip error messages so v2 can try
    _err = ('Too many unknowns', 'Unknown formula', 'No solution', 'Solve error',
            'ISA model above', 'Cannot parse')
    if r is not None and not any(r.startswith(e) for e in _err):
        return r
    return _patch_solve_knowledge_v2(text)


# ── half_life pattern ────────────────────────────────────────────────────────
def _patch_solve_knowledge_v3(text):
    t = text.strip(); tl = t.lower()
    m = re.search(r'half.?life.+k\s*=\s*([\d.e+-]+)', tl)
    if m:
        return half_life(k=float(m.group(1)))
    m = re.search(r'half.?life\s+k=\s*([\d.e+-]+)', tl)
    if m:
        return half_life(k=float(m.group(1)))
    return None

_prev_sk = solve_knowledge
def solve_knowledge(text):
    r = _prev_sk(text)
    if r and not any(r.startswith(e) for e in ('Too many','Unknown','No solution','Solve error','ISA model','Cannot','not found')):
        return r
    r2 = _patch_solve_knowledge_v3(text)
    return r2 if r2 else r

# ─────────────────────────────────────────────────────────────────────────────
# PATCH — Route to new electrochemistry, nuclear, quantum formulas
# ─────────────────────────────────────────────────────────────────────────────

import re as _re_kp
import math as _math_kp

_prev_sk_ext = solve_knowledge

def solve_knowledge(text: str):
    t = text.strip()
    tl = t.lower()

    def _kv(text):
        """Extract key=value pairs from text."""
        return {m.group(1): float(m.group(2))
                for m in _re_kp.finditer(r'(\w+)\s*=\s*([-+]?\d+\.?\d*(?:e[+-]?\d+)?)', text)}

    kv = _kv(t)

    # Nernst equation
    if _re_kp.search(r'nernst', tl):
        from knowledge.physics import solve_formula
        return solve_formula("nernst", kv)

    # Faraday / electrolysis
    if _re_kp.search(r'faraday|electrolysis', tl):
        from knowledge.physics import solve_formula
        return solve_formula("faraday_electrolysis", kv)

    # Cell EMF
    if _re_kp.search(r'cell\s+emf|cell\s+potential|emf.*cathode|cathode.*emf', tl):
        from knowledge.physics import solve_formula
        return solve_formula("cell_emf", kv)

    # Radioactive decay
    if _re_kp.search(r'radioactive\s+decay|nuclear\s+decay', tl):
        from knowledge.physics import solve_formula
        return solve_formula("radioactive_decay", kv)

    # Binding energy
    if _re_kp.search(r'binding\s+energy|nuclear\s+binding', tl):
        from knowledge.physics import solve_formula
        return solve_formula("nuclear_binding", kv)

    # Maxwell-Boltzmann
    if _re_kp.search(r'maxwell.boltzmann|speed\s+distribution|rms\s+speed.*gas|gas.*rms\s+speed', tl):
        from knowledge.physics import solve_formula
        return solve_formula("maxwell_boltzmann", kv)

    # Boltzmann factor / partition
    if _re_kp.search(r'boltzmann\s+factor|boltzmann\s+probability|thermal\s+probability', tl):
        from knowledge.physics import solve_formula
        return solve_formula("partition_function", kv)

    # Capacitor energy
    if _re_kp.search(r'capacitor\s+energy|energy\s+(?:in|stored\s+in)\s+capacitor', tl):
        from knowledge.physics import solve_formula
        return solve_formula("capacitor_energy", kv)

    # Inductor energy
    if _re_kp.search(r'inductor\s+energy|energy\s+(?:in|stored\s+in)\s+inductor', tl):
        from knowledge.physics import solve_formula
        return solve_formula("inductor_energy", kv)

    # RC time constant
    if _re_kp.search(r'rc\s+(?:time\s+)?constant|time\s+constant.*rc', tl) and 'C' in text:
        from knowledge.physics import solve_formula
        return solve_formula("rc_time_constant", kv)

    # RL time constant
    if _re_kp.search(r'rl\s+(?:time\s+)?constant|time\s+constant.*rl', tl):
        from knowledge.physics import solve_formula
        return solve_formula("rl_time_constant", kv)

    # Bernoulli full
    if _re_kp.search(r'bernoulli', tl) and ('P1' in text or 'rho' in text or 'v1' in text):
        from knowledge.physics import solve_formula
        return solve_formula("bernoulli_full", kv)

    return _prev_sk_ext(text)

