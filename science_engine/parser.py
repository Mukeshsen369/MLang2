"""
MLang Science Parser
====================
Maps natural language science questions to deterministic engine calls.
Covers: Physics, Chemistry, Aerospace, Biology, Medicine, Economics, Geography.
"""

import re
from .physics import (
    get_constant, list_constants, solve_physics, escape_velocity,
    orbital_period, lorentz_factor, photon_energy, ideal_gas,
    hydrogen_level, black_body_peak, coulomb_force, FORMULAS
)
from .chemistry import (
    element_info, atomic_mass, molar_mass, balance_equation,
    moles_from_mass, mass_from_moles, percent_composition, percent_yield,
    limiting_reagent, ph_from_concentration, henderson_hasselbalch,
    ideal_gas_law, combined_gas_law, half_life, arrhenius,
    gibbs_free_energy, nernst_equation
)
from .domains import (
    # Aerospace
    orbital_velocity, escape_velocity as aero_escape, orbital_period as aero_period,
    hohmann_transfer, tsiolkovsky, isa_atmosphere, lift_force, mach_number, vis_viva,
    # Biology
    hardy_weinberg, bacterial_growth, mendelian, logistic_growth, bmi, bsa,
    # Medicine
    weight_based_dose, bsa_based_dose, iv_drip_rate, ckd_epi_gfr,
    cockcroft_gault, half_life_drug, anion_gap, osmolality,
    # Economics
    gdp_components, inflation_rate, real_gdp, money_multiplier,
    price_elasticity, break_even, capm, sharpe_ratio,
    # Geography
    country_info, city_distance, haversine, world_record,
)


def _nums(s):
    """Extract all numbers from string."""
    return re.findall(r'-?[\d]+\.?[\d]*(?:e[+-]?\d+)?', s)


def _c(s):
    return s.strip().strip('"').strip("'").strip()


def _known_vars(text):
    """
    Extract known variable assignments from text like:
    'F = 50 N, m = 10 kg' → {'F': '50 N', 'm': '10 kg'}
    """
    pattern = r'([A-Za-z_]\w*)\s*=\s*(-?[\d.]+(?:e[+-]?\d+)?)\s*([a-zA-Z/²³μΩ·°]+)?'
    matches = re.findall(pattern, text)
    result = {}
    for var, val, unit in matches:
        result[var] = f"{val} {unit}".strip()
    return result


def solve_science(text):
    """
    Parse a science question and return deterministic answer.
    Returns result string or None if not recognized.
    """
    t = text.strip()
    tl = t.lower()

    # ══ PHYSICS CONSTANTS ════════════════════════════════════════════════

    m = re.search(r'(?:what is|value of|give me|constant)\s+(?:the\s+)?(.+?)(?:\s+constant|\s+value)?\s*$', tl)
    if m:
        term = _c(m.group(1))
        result = get_constant(term)
        if 'Unknown' not in result:
            return result

    # Direct constant lookups
    const_queries = {
        'speed of light': 'c', 'planck': 'h', 'boltzmann': 'kB',
        'avogadro': 'NA', 'gravitational constant': 'G',
        'elementary charge': 'e', 'gas constant': 'R',
        'stefan-boltzmann': 'σ', 'electron mass': 'me',
        'proton mass': 'mp', 'coulomb constant': 'k',
        'fine structure': 'α', 'faraday constant': 'F',
        'permittivity': 'ε₀', 'permeability': 'μ₀',
        'standard gravity': 'g', 'bohr radius': 'a0',
    }
    for phrase, sym in const_queries.items():
        if phrase in tl:
            return get_constant(sym)

    if 'list' in tl and 'constant' in tl:
        return list_constants()

    # ══ PHYSICS FORMULA SOLVER ═══════════════════════════════════════════

    # Pattern: formula name + known variables
    formula_triggers = {
        ("newton's second", 'f = ma', 'force mass acceleration'): 'newton_second',
        ('kinetic energy', 'ke =', '½mv²'): 'kinetic_energy',
        ('potential energy', 'pe = mgh', 'gravitational pe'): 'potential_energy',
        ('ohm', 'v = ir', 'voltage current resistance'): 'ohm',
        ('ideal gas', 'pv = nrt'): 'ideal_gas',
        ('escape velocity',): 'escape_velocity',
        ('orbital period',): 'orbital_period',
        ('time dilation',): 'time_dilation',
        ('length contraction',): 'length_contraction',
        ('lorentz factor', 'gamma factor'): 'lorentz',
        ('e = mc', 'mass energy equivalence'): 'mass_energy',
        ('photon energy', 'e = hf', 'e = hc'): 'photon_energy_f',
        ('de broglie',): 'de_broglie',
        ('coulomb', 'electric force'): 'coulomb',
        ('carnot efficiency', 'heat engine'): 'carnot_efficiency',
        ('centripetal force',): 'centripetal',
        ('wave speed', 'v = f lambda', 'frequency wavelength'): 'wave_speed',
        ("snell's law", 'refraction'): 'snell',
        ('buoyancy', "archimedes"): 'buoyancy',
        ('hydrostatic pressure',): 'hydrostatic_pressure',
        ('reynolds number',): 'reynolds',
        ('doppler',): 'doppler',
    }

    for triggers, key in formula_triggers.items():
        if any(tr in tl for tr in triggers):
            known = _known_vars(t)
            if known:
                result = solve_physics(key, known)
                formula_desc = FORMULAS.get(key, {}).get('desc', key)
                return f"{formula_desc}\n→ {result}"

    # Lorentz factor direct (always use direct function — it injects c automatically)
    m = re.search(r'lorentz factor\s+(?:at|for)?\s+(?:v\s*=\s*)?(-?[\d.]+(?:e[+-]?\d+)?)\s*(m/s|km/s|c)?', tl)
    if m:
        v = float(m.group(1))
        unit = (m.group(2) or 'm/s').lower()
        if unit == 'km/s': v *= 1000
        elif unit == 'c':  v *= 299792458
        return lorentz_factor(v)

    # Escape velocity
    m = re.search(r'escape velocity\s+(?:of|from)?\s+(\w+)', tl)
    if m:
        body = m.group(1)
        return aero_escape(body)

    # Hydrogen energy levels
    m = re.search(r'hydrogen\s+(?:transition|level|energy)\s+(?:from\s+)?n\s*=\s*(\d+)\s+(?:to\s+)?n\s*=\s*(\d+)', tl)
    if m:
        return hydrogen_level(m.group(1), m.group(2))

    # Photon energy
    m = re.search(r'photon energy\s+(?:at\s+)?(?:wavelength|λ)\s*=?\s*(-?[\d.]+(?:e[+-]?\d+)?)\s*([nm|μm|m|pm|Å]+)', tl)
    if m:
        val, unit = float(m.group(1)), m.group(2)
        unit_map = {'nm': 1e-9, 'μm': 1e-6, 'm': 1, 'pm': 1e-12, 'Å': 1e-10}
        lam = val * unit_map.get(unit, 1e-9)
        return photon_energy(wavelength_m=lam)

    # Black body peak
    m = re.search(r'(?:black.?body|wien|peak wavelength)\s+(?:at\s+)?(?:T\s*=\s*)?(-?[\d.]+)\s*K?', tl)
    if m and 'kelvin' in tl or (m and re.search(r'\d+\s*k\b', tl)):
        return black_body_peak(m.group(1))

    # ══ CHEMISTRY ════════════════════════════════════════════════════════

    # Element lookup
    m = re.search(r'(?:element|atom)\s+(?:info|data|properties)?\s*(?:of|for)?\s+([A-Za-z]+|\d+)', t)
    if m:
        result = element_info(m.group(1))
        if 'not found' not in result.lower():
            return result

    # Atomic mass
    m = re.search(r'(?:atomic mass|molar mass of element|mass of)\s+([A-Za-z]+|\d+)', tl)
    if m and not re.search(r'[₀-₉0-9]\s*$', m.group(1)):
        result = atomic_mass(m.group(1))
        if 'Unknown' not in result:
            return result

    # Molar mass of compound
    m = re.search(r'(?:molar mass|molecular weight|molecular mass)\s+(?:of\s+)?([A-Za-z0-9()₀-₉]+)', t)
    if m:
        formula = m.group(1)
        result = molar_mass(formula)
        if 'Cannot' not in result and 'Unknown' not in result:
            return result

    # Balance equation
    for arrow in ['→', '->', '=', '→', '-->', '⟶']:
        if arrow in t and re.search(r'[A-Z][a-z]?\d*', t):
            m = re.search(r'(?:balance|balanced)?\s*(.+)', t)
            if m:
                result = balance_equation(_c(m.group(1)))
                if '→' in result or 'Cannot' in result:
                    return result

    m = re.search(r'balance\s+(.+)', tl)
    if m:
        eq = _c(t[m.start(1):m.start(1)+len(m.group(1))])
        return balance_equation(eq)

    # Mass → moles
    m = re.search(r'(?:moles?|convert)\s+(?:of\s+)?(-?[\d.]+)\s*g(?:rams?)?\s+(?:of\s+)?([A-Za-z0-9()]+)', t)
    if m:
        return moles_from_mass(m.group(1), m.group(2))

    # Moles → mass
    m = re.search(r'mass\s+(?:of\s+)?(-?[\d.]+)\s+mol(?:es?)?\s+(?:of\s+)?([A-Za-z0-9()]+)', tl)
    if m:
        return mass_from_moles(m.group(1), m.group(2))

    # Percent composition
    m = re.search(r'percent composition\s+(?:of\s+)?([A-Za-z0-9()]+)', t)
    if m:
        return percent_composition(m.group(1))

    # Percent yield
    m = re.search(r'percent yield\s+(?:actual\s+)?(-?[\d.]+)\s+(?:theoretical\s+)?(-?[\d.]+)', tl)
    if m:
        return percent_yield(m.group(1), m.group(2))

    # pH calculations
    m = re.search(r'ph\s+(?:of\s+)?(-?[\d.]+(?:e[+-]?\d+)?)\s*(?:m|mol/l|molar)?', tl)
    if m:
        return ph_from_concentration(m.group(1))

    # Henderson-Hasselbalch
    m = re.search(r'henderson.hasselbalch\s+pka\s*=?\s*(-?[\d.]+)\s+\[?a-?\]?\s*=?\s*(-?[\d.]+)\s+\[?ha\]?\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return henderson_hasselbalch(m.group(1), m.group(3), m.group(2))

    # Gas laws
    if 'ideal gas' in tl or 'pv = nrt' in tl or 'pv=nrt' in tl:
        nums_found = _known_vars(t)
        if nums_found:
            vals = {k.upper(): v for k, v in nums_found.items()}
            return ideal_gas_law(
                P=vals.get('P'), V=vals.get('V'),
                n=vals.get('N'), T=vals.get('T')
            )

    # Gibbs free energy
    m = re.search(r'gibbs\s+(?:free energy)?\s+(?:dh|delta h|ΔH)\s*=?\s*(-?[\d.]+)\s+(?:ds|delta s|ΔS)\s*=?\s*(-?[\d.]+)\s+(?:t|temperature)\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return gibbs_free_energy(m.group(1), m.group(2), m.group(3))

    # Arrhenius
    m = re.search(r'arrhenius\s+a\s*=?\s*(-?[\d.]+(?:e[+-]?\d+)?)\s+ea\s*=?\s*(-?[\d.]+(?:e[+-]?\d+)?)\s+t\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return arrhenius(m.group(1), m.group(2), m.group(3))

    # Half-life kinetics
    m = re.search(r'half.?life\s+k\s*=?\s*(-?[\d.]+(?:e[+-]?\d+)?)', tl)
    if m:
        return half_life(m.group(1))

    # Nernst equation
    m = re.search(r'nernst\s+e0?\s*=?\s*(-?[\d.]+)\s+n\s*=?\s*(\d+)\s+q\s*=?\s*(-?[\d.]+(?:e[+-]?\d+)?)', tl)
    if m:
        return nernst_equation(m.group(1), m.group(2), m.group(3))

    # ══ AEROSPACE ════════════════════════════════════════════════════════

    m = re.search(r'(?:orbital velocity|orbital speed)\s+(?:at\s+)?(?:r\s*=\s*)?(-?[\d.]+(?:e[+-]?\d+)?)\s*(?:km|m)?\s*(?:from|around)?\s*(\w+)?', tl)
    if m:
        r = float(m.group(1))
        body = m.group(2) or 'earth'
        if 'km' in tl[m.start():m.end()]: r *= 1000
        return orbital_velocity(r, body)

    m = re.search(r'(?:hohmann|transfer orbit)\s+r1\s*=?\s*(-?[\d.]+)\s+r2\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return hohmann_transfer(float(m.group(1))*1000, float(m.group(2))*1000)

    m = re.search(r'tsiolkovsky|rocket equation\s+(?:delta.?v|dv)\s*=?\s*(-?[\d.]+)\s+isp\s*=?\s*(-?[\d.]+)\s+m.?f\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return tsiolkovsky(m.group(1), m.group(2), m.group(3))

    m = re.search(r'(?:isa|standard atmosphere|atmosphere)\s+(?:at\s+)?(?:altitude\s+)?(-?[\d.]+)\s*(?:km|m)', tl)
    if m:
        h = float(m.group(1))
        if 'km' in tl[m.start():m.end()]: h *= 1000
        return isa_atmosphere(h)

    m = re.search(r'mach number\s+(?:at\s+)?(?:v\s*=\s*)?(-?[\d.]+)\s*(?:m/s|km/h)?\s+(?:altitude\s+)?(-?[\d.]+)?', tl)
    if m:
        v = float(m.group(1))
        alt = float(m.group(2) or 0)
        return mach_number(v, alt)

    # ══ BIOLOGY ══════════════════════════════════════════════════════════

    m = re.search(r'hardy.?weinberg\s+(?:p\s*=\s*(-?[\d.]+)|q\s*=\s*(-?[\d.]+))', tl)
    if m:
        p = m.group(1); q = m.group(2)
        return hardy_weinberg(p=p, q=q)

    m = re.search(r'bacterial growth\s+n0\s*=?\s*(-?[\d.]+(?:e[+-]?\d+)?)\s+(?:doubling time|td)\s*=?\s*(-?[\d.]+)\s+t\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return bacterial_growth(m.group(1), m.group(2), m.group(3))

    m = re.search(r'(?:punnett|mendelian|genetic cross)\s+([A-Za-z]{2})\s+(?:×|x|cross)\s+([A-Za-z]{2})', t)
    if m:
        return mendelian('monohybrid', m.group(1), m.group(2))

    m = re.search(r'bmi\s+(?:weight\s+)?(-?[\d.]+)\s*(?:kg)?\s+(?:height\s+)?(-?[\d.]+)\s*(?:m)?', tl)
    if m:
        return bmi(m.group(1), m.group(2))

    m = re.search(r'bsa\s+(?:weight\s+)?(-?[\d.]+)\s*(?:kg)?\s+(?:height\s+)?(-?[\d.]+)\s*(?:cm)?', tl)
    if m:
        return bsa(m.group(1), m.group(2))

    # ══ MEDICINE ═════════════════════════════════════════════════════════

    m = re.search(r'(?:weight.?based dose|dose per kg)\s+(?:weight\s+)?(-?[\d.]+)\s*(?:kg)?\s+(?:dose\s+)?(-?[\d.]+)\s*(?:mg/kg)?', tl)
    if m:
        return weight_based_dose(m.group(1), m.group(2))

    m = re.search(r'(?:gfr|egfr|ckd.epi)\s+(?:creatinine\s+)?(-?[\d.]+)\s+(?:age\s+)?(\d+)\s+(male|female|m|f)?', tl)
    if m:
        sex = m.group(3) or 'male'
        return ckd_epi_gfr(m.group(1), m.group(2), sex)

    m = re.search(r'cockcroft.?gault\s+(?:creatinine\s+)?(-?[\d.]+)\s+(?:age\s+)?(\d+)\s+(?:weight\s+)?(-?[\d.]+)\s+(male|female|m|f)?', tl)
    if m:
        sex = m.group(4) or 'male'
        return cockcroft_gault(m.group(1), m.group(2), m.group(3), sex)

    m = re.search(r'anion gap\s+na\s*=?\s*(-?[\d.]+)\s+cl\s*=?\s*(-?[\d.]+)\s+hco3\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return anion_gap(m.group(1), m.group(2), m.group(3))

    m = re.search(r'osmolality\s+na\s*=?\s*(-?[\d.]+)\s+glucose\s*=?\s*(-?[\d.]+)\s+bun\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return osmolality(m.group(1), m.group(2), m.group(3))

    m = re.search(r'drug.?half.?life\s+(?:t½|t1/2|t_half)\s*=?\s*(-?[\d.]+)\s+c0\s*=?\s*(-?[\d.]+)\s+t\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return half_life_drug(m.group(1), m.group(2), m.group(3))

    # ══ ECONOMICS ════════════════════════════════════════════════════════

    m = re.search(r'gdp\s+c\s*=?\s*(-?[\d.]+)\s+i\s*=?\s*(-?[\d.]+)\s+g\s*=?\s*(-?[\d.]+)\s+x\s*=?\s*(-?[\d.]+)\s+m\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return gdp_components(m.group(1), m.group(2), m.group(3), m.group(4), m.group(5))

    m = re.search(r'inflation\s+(?:rate\s+)?(?:cpi.?now|cpi1)\s*=?\s*(-?[\d.]+)\s+(?:cpi.?then|cpi0)\s*=?\s*(-?[\d.]+)', tl)
    if m:
        return inflation_rate(m.group(1), m.group(2))

    m = re.search(r'money multiplier\s+(?:reserve ratio\s+)?(-?[\d.]+)', tl)
    if m:
        return money_multiplier(m.group(1))

    m = re.search(r'price elasticity\s+(?:%?dq|quantity change)\s*=?\s*(-?[\d.]+)%?\s+(?:%?dp|price change)\s*=?\s*(-?[\d.]+)%?', tl)
    if m:
        return price_elasticity(m.group(1), m.group(2))

    m = re.search(r'break.?even\s+(?:fixed costs?\s+)?(-?[\d.]+)\s+(?:price\s+)?(-?[\d.]+)\s+(?:variable cost\s+)?(-?[\d.]+)', tl)
    if m:
        return break_even(m.group(1), m.group(2), m.group(3))

    m = re.search(r'capm\s+(?:rf\s*=?\s*)?(-?[\d.]+)\s+(?:beta\s*=?\s*)?(-?[\d.]+)\s+(?:rm\s*=?\s*)?(-?[\d.]+)', tl)
    if m:
        return capm(m.group(1), m.group(2), m.group(3))

    m = re.search(r'sharpe ratio\s+(?:return\s+)?(-?[\d.]+)\s+(?:risk.free\s+)?(-?[\d.]+)\s+(?:std\s+)?(-?[\d.]+)', tl)
    if m:
        return sharpe_ratio(m.group(1), m.group(2), m.group(3))

    # ══ GEOGRAPHY ════════════════════════════════════════════════════════

    m = re.search(r'(?:distance|how far)\s+(?:between|from)\s+(.+?)\s+(?:to|and)\s+(.+)', tl)
    if m:
        c1 = _c(m.group(1)); c2 = _c(m.group(2))
        result = city_distance(c1, c2)
        if 'not found' not in result.lower():
            return result

    m = re.search(r'(?:country|capital|area|population)\s+(?:of\s+)?(.+)', tl)
    if m:
        result = country_info(_c(m.group(1)))
        if 'not found' not in result.lower():
            return result

    m = re.search(r'(?:info|data|facts?)\s+(?:about|on)\s+(.+)', tl)
    if m:
        term = _c(m.group(1))
        result = country_info(term)
        if 'not found' not in result.lower():
            return result

    m = re.search(r'(?:world record|longest|highest|deepest|largest|smallest)\s+(.+)', tl)
    if m:
        result = world_record(m.group(1))
        if 'not found' not in result.lower():
            return result

    m = re.search(r'haversine\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)', tl)
    if m:
        return haversine(m.group(1), m.group(2), m.group(3), m.group(4))

    return None
