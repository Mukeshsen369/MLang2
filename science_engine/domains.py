"""
MLang Science Engine — Aerospace, Biology, Medicine, Economics, Geography
=========================================================================
Deterministic. Every answer computed from verified formulas or hardcoded data.
"""

import math
import re

# ─────────────────────────────────────────────────────────────────────────────
# AEROSPACE
# ─────────────────────────────────────────────────────────────────────────────

# Standard constants
G   = 6.67430e-11       # gravitational constant
g0  = 9.80665           # standard gravity m/s²
R_air = 287.058         # specific gas constant for air J/(kg·K)

# Standard gravitational parameters (GM) for solar system bodies [m³/s²]
GM = {
    'sun':     1.32712440018e20,
    'earth':   3.986004418e14,
    'moon':    4.9048695e12,
    'mars':    4.282837e13,
    'jupiter': 1.26686534e17,
    'saturn':  3.7931187e16,
    'venus':   3.24859e14,
    'mercury': 2.2032e13,
}

# Body radii [m]
BODY_RADIUS = {
    'earth':   6.3781e6,
    'moon':    1.7374e6,
    'mars':    3.3895e6,
    'jupiter': 6.9911e7,
    'saturn':  5.8232e7,
    'venus':   6.0518e6,
    'mercury': 2.4397e6,
    'sun':     6.96e8,
}


def orbital_velocity(r_m, body='earth'):
    """Circular orbital velocity at radius r from center of body."""
    gm = GM.get(body.lower(), GM['earth'])
    v = math.sqrt(gm / float(r_m))
    return f"v_orbital = {v:.4f} m/s  =  {v/1000:.4f} km/s"


def escape_velocity(body='earth', r_m=None):
    """Escape velocity from surface of body, or at radius r."""
    gm = GM.get(body.lower(), GM['earth'])
    r = r_m if r_m else BODY_RADIUS.get(body.lower(), 6.3781e6)
    v = math.sqrt(2 * gm / float(r))
    return f"v_escape ({body}) = {v:.4f} m/s  =  {v/1000:.4f} km/s"


def orbital_period(a_m, body='earth'):
    """Orbital period from semi-major axis (Kepler's 3rd law)."""
    gm = GM.get(body.lower(), GM['earth'])
    T = 2 * math.pi * math.sqrt(float(a_m)**3 / gm)
    return (f"T = {T:.4f} s\n"
            f"  = {T/60:.4f} min\n"
            f"  = {T/3600:.4f} h\n"
            f"  = {T/86400:.4f} days")


def hohmann_transfer(r1_m, r2_m, body='earth'):
    """Delta-v for Hohmann transfer between two circular orbits."""
    gm = GM.get(body.lower(), GM['earth'])
    r1, r2 = float(r1_m), float(r2_m)
    a_transfer = (r1 + r2) / 2
    v1 = math.sqrt(gm / r1)
    v2 = math.sqrt(gm / r2)
    v_transfer_peri = math.sqrt(gm * (2/r1 - 1/a_transfer))
    v_transfer_apo  = math.sqrt(gm * (2/r2 - 1/a_transfer))
    dv1 = abs(v_transfer_peri - v1)
    dv2 = abs(v2 - v_transfer_apo)
    dv_total = dv1 + dv2
    T_transfer = math.pi * math.sqrt(a_transfer**3 / gm)
    return (f"Hohmann transfer: r1={r1/1e3:.1f} km → r2={r2/1e3:.1f} km\n"
            f"  Δv₁ = {dv1:.4f} m/s  (departure burn)\n"
            f"  Δv₂ = {dv2:.4f} m/s  (arrival burn)\n"
            f"  Δv_total = {dv_total:.4f} m/s\n"
            f"  Transfer time = {T_transfer/3600:.4f} h  =  {T_transfer/86400:.4f} days")


def tsiolkovsky(delta_v, Isp, m_final):
    """Rocket equation: Δv = Isp·g₀·ln(m₀/mf) → solve for initial mass."""
    dv   = float(delta_v)
    isp  = float(Isp)
    mf   = float(m_final)
    m0   = mf * math.exp(dv / (isp * g0))
    mass_ratio = m0 / mf
    propellant = m0 - mf
    return (f"Tsiolkovsky rocket equation\n"
            f"  Δv    = {dv} m/s\n"
            f"  Isp   = {isp} s\n"
            f"  m_f   = {mf} kg\n"
            f"  m₀    = {m0:.4f} kg\n"
            f"  Mass ratio = {mass_ratio:.4f}\n"
            f"  Propellant = {propellant:.4f} kg")


def isa_atmosphere(altitude_m):
    """International Standard Atmosphere — T, P, ρ at altitude."""
    h = float(altitude_m)
    # Troposphere: 0–11 km
    T0   = 288.15    # K
    P0   = 101325.0  # Pa
    rho0 = 1.225     # kg/m³
    L    = -0.0065   # K/m lapse rate

    if h <= 11000:
        T = T0 + L * h
        P = P0 * (T / T0) ** (-g0 / (L * R_air))
    elif h <= 20000:
        T = 216.65
        P = 22632.1 * math.exp(-g0 * (h - 11000) / (R_air * T))
    elif h <= 32000:
        T = 216.65 + 0.001 * (h - 20000)
        P = 5474.89 * (216.65 / T) ** (-g0 / (0.001 * R_air))
    else:
        T = 228.65 + 0.0028 * (h - 32000)
        P = 868.019 * (228.65 / T) ** (-g0 / (0.0028 * R_air))

    rho = P / (R_air * T)
    speed_of_sound = math.sqrt(1.4 * R_air * T)

    return (f"ISA at altitude {h/1000:.2f} km:\n"
            f"  Temperature = {T:.2f} K  =  {T-273.15:.2f} °C\n"
            f"  Pressure    = {P:.2f} Pa  =  {P/101325:.4f} atm\n"
            f"  Density     = {rho:.4f} kg/m³\n"
            f"  Speed of sound = {speed_of_sound:.2f} m/s")


def lift_force(rho, v, CL, A):
    """Lift = ½ρv²·CL·A"""
    L = 0.5 * float(rho) * float(v)**2 * float(CL) * float(A)
    return f"Lift = {L:.4f} N  =  {L/1000:.4f} kN"


def mach_number(v_ms, altitude_m=0):
    """Mach number at given speed and altitude."""
    h = float(altitude_m)
    if h <= 11000:
        T = 288.15 - 0.0065 * h
    else:
        T = 216.65
    a = math.sqrt(1.4 * R_air * T)
    Ma = float(v_ms) / a
    return (f"v = {v_ms} m/s  at  {h/1000:.1f} km altitude\n"
            f"  Speed of sound = {a:.2f} m/s\n"
            f"  Mach number    = {Ma:.4f}")


def vis_viva(r_m, a_m, body='earth'):
    """Vis-viva equation: v² = GM(2/r - 1/a)"""
    gm = GM.get(body.lower(), GM['earth'])
    v = math.sqrt(gm * (2/float(r_m) - 1/float(a_m)))
    return f"v = {v:.4f} m/s  =  {v/1000:.4f} km/s"


# ─────────────────────────────────────────────────────────────────────────────
# BIOLOGY
# ─────────────────────────────────────────────────────────────────────────────

def hardy_weinberg(p=None, q=None, AA=None, Aa=None, aa=None):
    """Hardy-Weinberg equilibrium: p² + 2pq + q² = 1"""
    if p is not None and q is None:
        p = float(p); q = 1 - p
    elif q is not None and p is None:
        q = float(q); p = 1 - q
    elif p is not None and q is not None:
        p, q = float(p), float(q)
    else:
        return "Provide at least one of p or q"

    return (f"Hardy-Weinberg equilibrium (p = {p:.4f}, q = {q:.4f}):\n"
            f"  p²  (AA) = {p**2:.4f}  ({p**2*100:.2f}%)\n"
            f"  2pq (Aa) = {2*p*q:.4f}  ({2*p*q*100:.2f}%)\n"
            f"  q²  (aa) = {q**2:.4f}  ({q**2*100:.2f}%)\n"
            f"  Check: p² + 2pq + q² = {p**2 + 2*p*q + q**2:.4f}")


def bacterial_growth(N0, doubling_time_min, time_min):
    """N = N₀ × 2^(t/td)"""
    N0 = float(N0); td = float(doubling_time_min); t = float(time_min)
    N = N0 * 2**(t/td)
    generations = t / td
    def _fmt(x):
        if x == int(x) and x < 1e15: return str(int(x))
        return f"{x:.4e}"
    return (f"Bacterial growth:\n"
            f"  N₀ = {_fmt(N0)},  doubling time = {td} min\n"
            f"  Time = {t} min  ({generations:.2f} generations)\n"
            f"  N = {_fmt(N)}")


def mendelian(cross_type='monohybrid', parent1='Aa', parent2='Aa'):
    """Punnett square for monohybrid or dihybrid cross."""
    if cross_type == 'monohybrid':
        alleles1 = list(parent1)
        alleles2 = list(parent2)
        if len(alleles1) != 2 or len(alleles2) != 2:
            return "Provide 2-letter genotypes like 'Aa'"
        grid = {}
        for a in alleles1:
            for b in alleles2:
                combo = ''.join(sorted([a, b], key=lambda x: (x.lower(), x)))
                grid[combo] = grid.get(combo, 0) + 1
        lines = [f"Monohybrid cross: {parent1} × {parent2}"]
        for geno, count in sorted(grid.items()):
            lines.append(f"  {geno}: {count}/4 = {count*25}%")
        # Phenotype ratio (assume dominant)
        dominant = sum(v for k, v in grid.items() if k[0].isupper())
        recessive = sum(v for k, v in grid.items() if k[0].islower())
        lines.append(f"  Phenotype ratio: {dominant}:{recessive} (dominant:recessive)")
        return "\n".join(lines)
    return "Supported: monohybrid"


def logistic_growth(N0, r, K, t):
    """Logistic growth: dN/dt = rN(1-N/K)"""
    import math
    N0, r, K, t = float(N0), float(r), float(K), float(t)
    # Analytic solution: N(t) = K / (1 + ((K-N0)/N0) * e^(-rt))
    N = K / (1 + ((K - N0) / N0) * math.exp(-r * t))
    return (f"Logistic growth:\n"
            f"  N₀ = {N0},  r = {r},  K = {K}\n"
            f"  N(t={t}) = {N:.4f}")


def bmi(weight_kg, height_m):
    """Body Mass Index."""
    bmi_val = float(weight_kg) / float(height_m)**2
    if bmi_val < 18.5:    cat = "Underweight"
    elif bmi_val < 25.0:  cat = "Normal weight"
    elif bmi_val < 30.0:  cat = "Overweight"
    else:                 cat = "Obese"
    return f"BMI = {weight_kg}/{float(height_m)**2:.4f} = {bmi_val:.2f}  ({cat})"


def bsa(weight_kg, height_cm):
    """Body Surface Area — Mosteller formula."""
    BSA = math.sqrt(float(height_cm) * float(weight_kg) / 3600)
    return f"BSA = √({height_cm}×{weight_kg}/3600) = {BSA:.4f} m²"


# ─────────────────────────────────────────────────────────────────────────────
# MEDICINE
# ─────────────────────────────────────────────────────────────────────────────

def weight_based_dose(weight_kg, dose_per_kg, unit='mg'):
    """Weight-based drug dosing."""
    dose = float(weight_kg) * float(dose_per_kg)
    return (f"Weight-based dose:\n"
            f"  {weight_kg} kg × {dose_per_kg} {unit}/kg\n"
            f"  = {dose:.4f} {unit}")


def bsa_based_dose(weight_kg, height_cm, dose_per_m2, unit='mg'):
    """BSA-based drug dosing (Mosteller)."""
    BSA = math.sqrt(float(height_cm) * float(weight_kg) / 3600)
    dose = BSA * float(dose_per_m2)
    return (f"BSA-based dose:\n"
            f"  BSA = {BSA:.4f} m²\n"
            f"  Dose = {BSA:.4f} × {dose_per_m2} {unit}/m²\n"
            f"  = {dose:.4f} {unit}")


def iv_drip_rate(dose_mg_per_kg_per_hr, weight_kg, concentration_mg_per_mL):
    """IV infusion rate calculation."""
    total_dose = float(dose_mg_per_kg_per_hr) * float(weight_kg)
    rate_mL_hr = total_dose / float(concentration_mg_per_mL)
    rate_mL_min = rate_mL_hr / 60
    return (f"IV infusion rate:\n"
            f"  Required dose = {dose_mg_per_kg_per_hr} mg/kg/hr × {weight_kg} kg = {total_dose:.4f} mg/hr\n"
            f"  Concentration = {concentration_mg_per_mL} mg/mL\n"
            f"  Rate = {rate_mL_hr:.4f} mL/hr  =  {rate_mL_min:.4f} mL/min")


def ckd_epi_gfr(creatinine_mg_dL, age, sex='male'):
    """CKD-EPI GFR estimate (2021 equation, race-free)."""
    scr = float(creatinine_mg_dL)
    age = float(age)
    if sex.lower() in ('f', 'female'):
        kappa, alpha = 0.7, -0.241
        scr_factor = min(scr/kappa, 1)**alpha * max(scr/kappa, 1)**(-1.200)
        sex_factor = 1.012
    else:
        kappa, alpha = 0.9, -0.302
        scr_factor = min(scr/kappa, 1)**alpha * max(scr/kappa, 1)**(-1.200)
        sex_factor = 1.0
    gfr = 142 * scr_factor * 0.9938**age * sex_factor
    if gfr >= 90:   stage = "G1 (normal or high)"
    elif gfr >= 60: stage = "G2 (mildly decreased)"
    elif gfr >= 45: stage = "G3a (mildly to moderately decreased)"
    elif gfr >= 30: stage = "G3b (moderately to severely decreased)"
    elif gfr >= 15: stage = "G4 (severely decreased)"
    else:           stage = "G5 (kidney failure)"
    return (f"CKD-EPI eGFR:\n"
            f"  Creatinine = {scr} mg/dL,  Age = {age},  Sex = {sex}\n"
            f"  eGFR = {gfr:.2f} mL/min/1.73m²\n"
            f"  CKD Stage: {stage}")


def cockcroft_gault(creatinine_mg_dL, age, weight_kg, sex='male'):
    """Cockcroft-Gault creatinine clearance."""
    scr = float(creatinine_mg_dL)
    age, weight = float(age), float(weight_kg)
    CrCl = ((140 - age) * weight) / (72 * scr)
    if sex.lower() in ('f', 'female'):
        CrCl *= 0.85
    return (f"Cockcroft-Gault CrCl:\n"
            f"  = (140-{age}) × {weight} / (72 × {scr})"
            + (" × 0.85 (female)" if sex.lower() in ('f','female') else "") +
            f"\n  = {CrCl:.2f} mL/min")


def half_life_drug(t_half, C0, t):
    """Drug concentration at time t given half-life."""
    C = float(C0) * (0.5 ** (float(t) / float(t_half)))
    ke = math.log(2) / float(t_half)
    return (f"Drug concentration:\n"
            f"  C₀ = {C0},  t½ = {t_half},  t = {t}\n"
            f"  ke = {ke:.4f}\n"
            f"  C(t) = {C:.4f}")


def anion_gap(Na, Cl, HCO3, albumin=4.0):
    """Anion gap = Na - (Cl + HCO3), corrected for albumin."""
    AG = float(Na) - (float(Cl) + float(HCO3))
    # Albumin correction: add 2.5 for each g/dL below 4.0
    correction = 2.5 * (4.0 - float(albumin))
    AG_corrected = AG + correction
    normal = AG_corrected <= 12
    return (f"Anion gap = {Na} - ({Cl} + {HCO3}) = {AG:.1f} mEq/L\n"
            f"  Albumin-corrected AG = {AG_corrected:.1f} mEq/L\n"
            f"  {'Normal' if normal else 'High — consider MUDPILES'}")


def osmolality(Na, glucose_mg_dL, BUN_mg_dL):
    """Serum osmolality = 2Na + glucose/18 + BUN/2.8"""
    osm = 2*float(Na) + float(glucose_mg_dL)/18 + float(BUN_mg_dL)/2.8
    normal = 275 <= osm <= 295
    return (f"Serum osmolality = 2×{Na} + {glucose_mg_dL}/18 + {BUN_mg_dL}/2.8\n"
            f"  = {osm:.2f} mOsm/kg\n"
            f"  {'Normal (275-295)' if normal else 'Abnormal'}")


# ─────────────────────────────────────────────────────────────────────────────
# ECONOMICS
# ─────────────────────────────────────────────────────────────────────────────

def gdp_components(C, I, G, X, M):
    """GDP = C + I + G + (X - M)"""
    C, I, G, X, M = float(C), float(I), float(G), float(X), float(M)
    net_exports = X - M
    GDP = C + I + G + net_exports
    return (f"GDP = C + I + G + (X - M)\n"
            f"  = {C} + {I} + {G} + ({X} - {M})\n"
            f"  = {C} + {I} + {G} + {net_exports}\n"
            f"  = {GDP:.2f}")


def inflation_rate(CPI_now, CPI_then):
    """Inflation rate from CPI values."""
    rate = (float(CPI_now) - float(CPI_then)) / float(CPI_then) * 100
    return f"Inflation = ({CPI_now} - {CPI_then}) / {CPI_then} × 100 = {rate:.4f}%"


def real_gdp(nominal_gdp, deflator):
    """Real GDP = Nominal GDP / GDP deflator × 100"""
    real = float(nominal_gdp) / float(deflator) * 100
    return f"Real GDP = {nominal_gdp} / {deflator} × 100 = {real:.4f}"


def money_multiplier(reserve_ratio):
    """Money multiplier = 1 / reserve ratio"""
    mm = 1 / float(reserve_ratio)
    return f"Money multiplier = 1 / {reserve_ratio} = {mm:.4f}"


def price_elasticity(pct_change_quantity, pct_change_price):
    """Price elasticity of demand = %ΔQ / %ΔP"""
    ped = float(pct_change_quantity) / float(pct_change_price)
    if abs(ped) > 1:   elastic = "Elastic (|PED| > 1)"
    elif abs(ped) == 1: elastic = "Unit elastic (|PED| = 1)"
    else:               elastic = "Inelastic (|PED| < 1)"
    return (f"PED = %ΔQ / %ΔP = {pct_change_quantity}% / {pct_change_price}%\n"
            f"    = {ped:.4f}\n"
            f"    {elastic}")


def break_even(fixed_costs, price, variable_cost):
    """Break-even quantity = fixed costs / (price - variable cost)"""
    contribution = float(price) - float(variable_cost)
    if contribution <= 0:
        return "Price must exceed variable cost"
    qty = float(fixed_costs) / contribution
    return (f"Break-even analysis:\n"
            f"  Contribution margin = {price} - {variable_cost} = {contribution:.4f}\n"
            f"  Break-even quantity = {fixed_costs} / {contribution:.4f} = {qty:.4f} units")


def capm(risk_free, beta, market_return):
    """CAPM: E(r) = rf + β(rm - rf)"""
    rf, b, rm = float(risk_free), float(beta), float(market_return)
    er = rf + b * (rm - rf)
    return (f"CAPM: E(r) = rf + β(rm - rf)\n"
            f"  = {rf}% + {b} × ({rm}% - {rf}%)\n"
            f"  = {er:.4f}%")


def sharpe_ratio(portfolio_return, risk_free, std_dev):
    """Sharpe ratio = (r_p - r_f) / σ"""
    s = (float(portfolio_return) - float(risk_free)) / float(std_dev)
    return f"Sharpe ratio = ({portfolio_return} - {risk_free}) / {std_dev} = {s:.4f}"


# ─────────────────────────────────────────────────────────────────────────────
# GEOGRAPHY
# ─────────────────────────────────────────────────────────────────────────────

# Country data: (capital, area_km2, continent, population_approx)
COUNTRIES = {
    'afghanistan':      ('Kabul',          652230,  'Asia',          41000000),
    'albania':          ('Tirana',          28748,  'Europe',         2800000),
    'algeria':          ('Algiers',        2381741, 'Africa',        45000000),
    'angola':           ('Luanda',         1246700, 'Africa',        35000000),
    'argentina':        ('Buenos Aires',   2780400, 'South America', 46000000),
    'australia':        ('Canberra',       7692024, 'Oceania',       26000000),
    'austria':          ('Vienna',          83871,  'Europe',         9100000),
    'bangladesh':       ('Dhaka',          147570,  'Asia',         170000000),
    'belgium':          ('Brussels',        30528,  'Europe',        11600000),
    'bolivia':          ('Sucre',         1098581,  'South America', 12000000),
    'brazil':           ('Brasília',       8515767, 'South America', 215000000),
    'canada':           ('Ottawa',         9984670, 'North America',  38000000),
    'chile':            ('Santiago',        756102, 'South America',  19000000),
    'china':            ('Beijing',        9596960, 'Asia',        1400000000),
    'colombia':         ('Bogotá',         1141748, 'South America',  51000000),
    'congo':            ('Brazzaville',     342000, 'Africa',         6000000),
    'cuba':             ('Havana',         109884,  'North America',  11000000),
    'czech republic':   ('Prague',          78866,  'Europe',        10700000),
    'denmark':          ('Copenhagen',      42924,  'Europe',         5900000),
    'ecuador':          ('Quito',          283561,  'South America',  18000000),
    'egypt':            ('Cairo',          1002450, 'Africa',        104000000),
    'ethiopia':         ('Addis Ababa',    1104300, 'Africa',        126000000),
    'finland':          ('Helsinki',        338424, 'Europe',         5500000),
    'france':           ('Paris',           543965, 'Europe',        68000000),
    'germany':          ('Berlin',          357114, 'Europe',        84000000),
    'ghana':            ('Accra',           238533, 'Africa',        33000000),
    'greece':           ('Athens',          131957, 'Europe',        10400000),
    'hungary':          ('Budapest',         93028, 'Europe',         9700000),
    'india':            ('New Delhi',      3287263, 'Asia',        1400000000),
    'indonesia':        ('Jakarta',        1904569, 'Asia',          274000000),
    'iran':             ('Tehran',         1648195, 'Asia',           88000000),
    'iraq':             ('Baghdad',         438317, 'Asia',           42000000),
    'ireland':          ('Dublin',           70273, 'Europe',          5000000),
    'israel':           ('Jerusalem',        20770, 'Asia',            9500000),
    'italy':            ('Rome',            301340, 'Europe',         59000000),
    'japan':            ('Tokyo',           377975, 'Asia',          125000000),
    'jordan':           ('Amman',            89342, 'Asia',            10000000),
    'kazakhstan':       ('Astana',         2724900, 'Asia',            19000000),
    'kenya':            ('Nairobi',         580367, 'Africa',          54000000),
    'south korea':      ('Seoul',            100210,'Asia',            51000000),
    'north korea':      ('Pyongyang',        120538,'Asia',            26000000),
    'malaysia':         ('Kuala Lumpur',     329847,'Asia',            33000000),
    'mexico':           ('Mexico City',     1964375,'North America',  127000000),
    'morocco':          ('Rabat',            446550,'Africa',           37000000),
    'mozambique':       ('Maputo',           801590,'Africa',           32000000),
    'myanmar':          ('Naypyidaw',        676578,'Asia',             54000000),
    'nepal':            ('Kathmandu',        147181,'Asia',             30000000),
    'netherlands':      ('Amsterdam',         41543,'Europe',           17700000),
    'new zealand':      ('Wellington',       270534,'Oceania',           5100000),
    'nigeria':          ('Abuja',           923768,'Africa',           218000000),
    'norway':           ('Oslo',            385207,'Europe',             5400000),
    'pakistan':         ('Islamabad',        881913,'Asia',            231000000),
    'peru':             ('Lima',           1285216,'South America',     33000000),
    'philippines':      ('Manila',           300000,'Asia',            115000000),
    'poland':           ('Warsaw',           312685,'Europe',            38000000),
    'portugal':         ('Lisbon',            92212,'Europe',            10300000),
    'romania':          ('Bucharest',        238397,'Europe',            19000000),
    'russia':           ('Moscow',         17098242,'Europe/Asia',      144000000),
    'saudi arabia':     ('Riyadh',         2149690,'Asia',              35000000),
    'south africa':     ('Pretoria',        1219090,'Africa',            60000000),
    'spain':            ('Madrid',           505990,'Europe',            47000000),
    'sri lanka':        ('Colombo',           65610,'Asia',              22000000),
    'sudan':            ('Khartoum',        1861484,'Africa',            46000000),
    'sweden':           ('Stockholm',        450295,'Europe',            10400000),
    'switzerland':      ('Bern',              41285,'Europe',             8700000),
    'syria':            ('Damascus',         185180,'Asia',              21000000),
    'taiwan':           ('Taipei',            36193,'Asia',              23500000),
    'tanzania':         ('Dodoma',           945087,'Africa',            63000000),
    'thailand':         ('Bangkok',          513120,'Asia',              70000000),
    'turkey':           ('Ankara',           783356,'Europe/Asia',       85000000),
    'uganda':           ('Kampala',          241038,'Africa',            48000000),
    'ukraine':          ('Kyiv',             603550,'Europe',            44000000),
    'united arab emirates': ('Abu Dhabi',     83600,'Asia',              10000000),
    'united kingdom':   ('London',           242495,'Europe',            67000000),
    'united states':    ('Washington D.C.',9833517,'North America',     331000000),
    'usa':              ('Washington D.C.',9833517,'North America',     331000000),
    'uzbekistan':       ('Tashkent',         448978,'Asia',              35000000),
    'venezuela':        ('Caracas',          912050,'South America',     28000000),
    'vietnam':          ('Hanoi',            331212,'Asia',              97000000),
    'yemen':            ('Sanaa',            527968,'Asia',              33000000),
    'zambia':           ('Lusaka',           752618,'Africa',            19000000),
    'zimbabwe':         ('Harare',           390757,'Africa',            16000000),
}

# Major cities with coordinates
CITIES = {
    'new york':     (40.7128, -74.0060, 'USA'),
    'london':       (51.5074, -0.1278, 'UK'),
    'paris':        (48.8566, 2.3522, 'France'),
    'tokyo':        (35.6762, 139.6503, 'Japan'),
    'beijing':      (39.9042, 116.4074, 'China'),
    'shanghai':     (31.2304, 121.4737, 'China'),
    'mumbai':       (19.0760, 72.8777, 'India'),
    'delhi':        (28.7041, 77.1025, 'India'),
    'bangalore':    (12.9716, 77.5946, 'India'),
    'sydney':       (-33.8688, 151.2093, 'Australia'),
    'moscow':       (55.7558, 37.6173, 'Russia'),
    'dubai':        (25.2048, 55.2708, 'UAE'),
    'singapore':    (1.3521, 103.8198, 'Singapore'),
    'los angeles':  (34.0522, -118.2437, 'USA'),
    'chicago':      (41.8781, -87.6298, 'USA'),
    'toronto':      (43.6532, -79.3832, 'Canada'),
    'berlin':       (52.5200, 13.4050, 'Germany'),
    'madrid':       (40.4168, -3.7038, 'Spain'),
    'rome':         (41.9028, 12.4964, 'Italy'),
    'amsterdam':    (52.3676, 4.9041, 'Netherlands'),
    'seoul':        (37.5665, 126.9780, 'South Korea'),
    'istanbul':     (41.0082, 28.9784, 'Turkey'),
    'cairo':        (30.0444, 31.2357, 'Egypt'),
    'nairobi':      (-1.2921, 36.8219, 'Kenya'),
    'buenos aires': (-34.6037, -58.3816, 'Argentina'),
    'sao paulo':    (-23.5505, -46.6333, 'Brazil'),
    'rio de janeiro':(-22.9068,-43.1729, 'Brazil'),
    'mexico city':  (19.4326, -99.1332, 'Mexico'),
    'lagos':        (6.5244, 3.3792, 'Nigeria'),
    'karachi':      (24.8607, 67.0011, 'Pakistan'),
    'dhaka':        (23.8103, 90.4125, 'Bangladesh'),
    'jakarta':      (-6.2088, 106.8456, 'Indonesia'),
    'manila':       (14.5995, 120.9842, 'Philippines'),
    'bangkok':      (13.7563, 100.5018, 'Thailand'),
    'tehran':       (35.6892, 51.3890, 'Iran'),
    'riyadh':       (24.7136, 46.6753, 'Saudi Arabia'),
}

# World records
WORLD_RECORDS = {
    'highest mountain':     'Mount Everest, 8848.86 m (Nepal/China)',
    'deepest ocean':        'Challenger Deep, Mariana Trench, 10994 m',
    'longest river':        'Nile River, ~6650 km',
    'largest ocean':        'Pacific Ocean, ~165.25 million km²',
    'largest country':      'Russia, 17,098,242 km²',
    'smallest country':     'Vatican City, 0.44 km²',
    'most populous country':'China / India (~1.4 billion each)',
    'largest desert':       'Antarctic Desert, ~14.2 million km²',
    'longest mountain range':'Andes, ~7000 km',
    'deepest lake':         'Lake Baikal, 1642 m',
    'largest lake':         'Caspian Sea, 371,000 km²',
    'highest waterfall':    'Angel Falls, Venezuela, 979 m',
}


def country_info(name):
    """Return country data."""
    key = name.lower().strip()
    data = COUNTRIES.get(key)
    if not data:
        # Partial match
        for k, v in COUNTRIES.items():
            if key in k or k in key:
                data = v; key = k; break
    if not data:
        return f"Country not found: {name}"
    capital, area, continent, pop = data
    return (f"{name.title()}:\n"
            f"  Capital:    {capital}\n"
            f"  Area:       {area:,} km²\n"
            f"  Continent:  {continent}\n"
            f"  Population: ~{pop:,}")


def city_distance(city1, city2):
    """Great-circle distance between two cities (Haversine formula)."""
    c1 = CITIES.get(city1.lower().strip())
    c2 = CITIES.get(city2.lower().strip())
    if not c1:
        return f"City not found: {city1}"
    if not c2:
        return f"City not found: {city2}"
    lat1, lon1, _ = c1
    lat2, lon2, _ = c2
    R = 6371  # Earth radius km
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    c = 2*math.asin(math.sqrt(a))
    dist_km = R * c
    dist_mi = dist_km * 0.621371
    return (f"Distance: {city1.title()} → {city2.title()}\n"
            f"  = {dist_km:.2f} km  =  {dist_mi:.2f} miles")


def haversine(lat1, lon1, lat2, lon2):
    """Direct haversine distance between coordinates."""
    R = 6371
    lat1,lon1,lat2,lon2 = map(math.radians, [float(lat1),float(lon1),float(lat2),float(lon2)])
    dlat = lat2 - lat1; dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    dist = R * 2 * math.asin(math.sqrt(a))
    return f"Distance = {dist:.4f} km  =  {dist*0.621371:.4f} miles"


def world_record(query):
    """Look up a world record."""
    q = query.lower()
    for key, val in WORLD_RECORDS.items():
        if any(w in q for w in key.split()):
            return f"{key.title()}: {val}"
    return "Record not found. Available: " + ", ".join(WORLD_RECORDS.keys())
