"""
MLang Phase 2 — Biology, Medicine, Economics, Geography, Aerospace
===================================================================
Deterministic knowledge: formulas, reference values, computed facts.
"""

import math
import re

# ─────────────────────────────────────────────────────────────────────────────
# BIOLOGY
# ─────────────────────────────────────────────────────────────────────────────

# Reference physiological values
PHYSIOLOGY_REFS = {
    # Vital signs
    'heart_rate':           (60, 100, 'bpm', 'Resting heart rate (adult)'),
    'blood_pressure_sys':   (90, 120, 'mmHg', 'Systolic blood pressure'),
    'blood_pressure_dia':   (60, 80, 'mmHg', 'Diastolic blood pressure'),
    'body_temp':            (36.1, 37.2, '°C', 'Normal body temperature'),
    'resp_rate':            (12, 20, 'breaths/min', 'Respiratory rate (adult)'),
    'O2_sat':               (95, 100, '%', 'Blood oxygen saturation (SpO2)'),

    # Blood values
    'glucose_fasting':      (3.9, 5.6, 'mmol/L', 'Fasting blood glucose'),
    'glucose_fasting_mg':   (70, 100, 'mg/dL', 'Fasting blood glucose'),
    'HbA1c_normal':         (None, 5.7, '%', 'HbA1c (non-diabetic)'),
    'hemoglobin_male':      (13.5, 17.5, 'g/dL', 'Hemoglobin (male)'),
    'hemoglobin_female':    (12.0, 15.5, 'g/dL', 'Hemoglobin (female)'),
    'hematocrit_male':      (41, 53, '%', 'Hematocrit (male)'),
    'hematocrit_female':    (36, 46, '%', 'Hematocrit (female)'),
    'WBC':                  (4500, 11000, 'cells/μL', 'White blood cell count'),
    'platelets':            (150000, 400000, 'cells/μL', 'Platelet count'),
    'sodium':               (136, 145, 'mEq/L', 'Serum sodium'),
    'potassium':            (3.5, 5.0, 'mEq/L', 'Serum potassium'),
    'chloride':             (96, 106, 'mEq/L', 'Serum chloride'),
    'bicarbonate':          (22, 29, 'mEq/L', 'Serum bicarbonate'),
    'creatinine_male':      (0.74, 1.35, 'mg/dL', 'Serum creatinine (male)'),
    'creatinine_female':    (0.59, 1.04, 'mg/dL', 'Serum creatinine (female)'),
    'BUN':                  (7, 20, 'mg/dL', 'Blood urea nitrogen'),
    'cholesterol_total':    (None, 200, 'mg/dL', 'Total cholesterol (desirable)'),
    'LDL':                  (None, 100, 'mg/dL', 'LDL cholesterol (optimal)'),
    'HDL_male':             (40, None, 'mg/dL', 'HDL cholesterol (male minimum)'),
    'TSH':                  (0.4, 4.0, 'mIU/L', 'Thyroid-stimulating hormone'),
    'calcium':              (8.5, 10.5, 'mg/dL', 'Serum calcium'),
    'albumin':              (3.4, 5.4, 'g/dL', 'Serum albumin'),
    'ALT':                  (7, 56, 'U/L', 'Alanine aminotransferase'),
    'AST':                  (10, 40, 'U/L', 'Aspartate aminotransferase'),
}

# Biological constants
BIO_CONSTANTS = {
    'cell_diameter_typical':    (10e-6,     'm',    'Typical eukaryotic cell diameter'),
    'bacteria_diameter':        (1e-6,      'm',    'Typical bacteria diameter'),
    'DNA_diameter':             (2e-9,      'm',    'DNA double helix diameter'),
    'DNA_bp_per_turn':          (10.5,      'bp',   'Base pairs per helical turn'),
    'human_genome_bp':          (3.2e9,     'bp',   'Human genome size'),
    'human_genes':              (20000,     '',     'Approximate human gene count'),
    'cell_division_time':       (24,        'hours','Typical mammalian cell cycle'),
    'neuron_count_brain':       (86e9,      '',     'Neurons in human brain'),
    'synapse_count':            (100e12,    '',     'Synapses in human brain'),
    'ATP_energy':               (30.5e3,    'J/mol','Free energy of ATP hydrolysis'),
    'body_cells_count':         (37.2e12,   '',     'Cells in human body'),
    'body_water_fraction':      (0.60,      '',     'Fraction of body mass that is water'),
    'blood_volume_adult':       (5,         'L',    'Adult blood volume'),
    'RBC_lifespan':             (120,       'days', 'Red blood cell lifespan'),
    'WBC_lifespan':             (13,        'days', 'White blood cell lifespan (average)'),
}

def biology_constant(query):
    ql = query.lower()
    for key, (val, unit, desc) in BIO_CONSTANTS.items():
        if ql in key.lower() or ql in desc.lower():
            v = f"{val:.3e}" if isinstance(val, float) and (val > 1e4 or val < 0.01) else str(val)
            return f"{desc}: {v} {unit}"
    return f"Biological constant not found: {query}"

def physiology_ref(query):
    ql = query.lower()
    for key, val in PHYSIOLOGY_REFS.items():
        if ql in key.lower() or ql in val[3].lower():
            lo, hi, unit, desc = val
            if lo and hi:   range_str = f"{lo} – {hi} {unit}"
            elif hi:        range_str = f"< {hi} {unit}"
            elif lo:        range_str = f"> {lo} {unit}"
            else:           range_str = f"{unit}"
            return f"{desc}: {range_str}"
    # Try all
    matches = [(k, v) for k, v in PHYSIOLOGY_REFS.items() if ql in v[3].lower()]
    if matches:
        return "\n".join(f"{v[3]}: {v[0] or ''}{' – ' if v[0] and v[1] else ''}{v[1] or ''} {v[2]}"
                         for k, v in matches[:5])
    return f"Reference value not found: {query}"


def bacterial_growth(N0, t, td):
    """N = N₀ × 2^(t/td) — bacterial population growth."""
    N = float(N0) * 2 ** (float(t) / float(td))
    generations = float(t) / float(td)
    return (f"Bacterial growth: N = N₀ × 2^(t/td)\n"
            f"  N₀ = {N0},  t = {t},  td = {td} (doubling time)\n"
            f"  Generations: {generations:.2f}\n"
            f"  N = {N:.4g}")


def hardy_weinberg(p=None, q=None, freq_AA=None, freq_Aa=None, freq_aa=None):
    """Hardy-Weinberg equilibrium: p² + 2pq + q² = 1"""
    if p is not None and q is None:
        q = 1 - float(p)
        p = float(p)
    elif q is not None and p is None:
        p = 1 - float(q)
        q = float(q)
    elif freq_aa is not None:
        q = math.sqrt(float(freq_aa))
        p = 1 - q
    elif freq_AA is not None:
        p = math.sqrt(float(freq_AA))
        q = 1 - p
    else:
        return "Provide p, q, freq_AA, or freq_aa"

    return (f"Hardy-Weinberg: p = {p:.4f},  q = {q:.4f}\n"
            f"  p² (AA) = {p**2:.4f}\n"
            f"  2pq (Aa) = {2*p*q:.4f}\n"
            f"  q² (aa) = {q**2:.4f}\n"
            f"  Check: {p**2 + 2*p*q + q**2:.6f} = 1")


def mendelian(cross_type='monohybrid'):
    """Return Mendelian ratios."""
    if cross_type == 'monohybrid':
        return ("Monohybrid cross (Aa × Aa):\n"
                "  Genotype ratio: 1 AA : 2 Aa : 1 aa\n"
                "  Phenotype ratio: 3 dominant : 1 recessive")
    if cross_type == 'dihybrid':
        return ("Dihybrid cross (AaBb × AaBb):\n"
                "  Phenotype ratio: 9 A_B_ : 3 A_bb : 3 aaB_ : 1 aabb")
    if cross_type == 'testcross':
        return ("Testcross (Aa × aa):\n"
                "  Ratio: 1 Aa : 1 aa  (1:1)")
    return f"Unknown cross type: {cross_type}"


def logistic_growth(N0, r, K, t):
    """dN/dt = rN(1-N/K) — logistic growth."""
    N0, r, K, t = float(N0), float(r), float(K), float(t)
    # Analytical solution: N(t) = K / (1 + ((K-N0)/N0) * e^(-rt))
    N = K / (1 + ((K - N0) / N0) * math.exp(-r * t))
    return (f"Logistic growth: N(t) = K / (1 + ((K-N0)/N0)·e^(-rt))\n"
            f"  N₀={N0}, r={r}, K={K}, t={t}\n"
            f"  N(t) = {N:.4g}")


# ─────────────────────────────────────────────────────────────────────────────
# MEDICINE
# ─────────────────────────────────────────────────────────────────────────────

def bmi(weight_kg, height_m):
    """BMI = weight / height²"""
    bmi_val = float(weight_kg) / float(height_m) ** 2
    if bmi_val < 18.5:      cat = "Underweight"
    elif bmi_val < 25.0:    cat = "Normal weight"
    elif bmi_val < 30.0:    cat = "Overweight"
    else:                   cat = "Obese"
    return f"BMI = {bmi_val:.1f}  ({cat})"


def bsa_dubois(weight_kg, height_cm):
    """BSA (DuBois formula) = 0.007184 × W^0.425 × H^0.725"""
    bsa = 0.007184 * float(weight_kg)**0.425 * float(height_cm)**0.725
    return f"BSA (DuBois) = {bsa:.3f} m²"


def bsa_mosteller(weight_kg, height_cm):
    """BSA (Mosteller) = √(H×W/3600)"""
    bsa = math.sqrt(float(height_cm) * float(weight_kg) / 3600)
    return f"BSA (Mosteller) = {bsa:.3f} m²"


def weight_based_dose(weight_kg, dose_per_kg, unit='mg'):
    """Dose = weight × dose/kg"""
    dose = float(weight_kg) * float(dose_per_kg)
    return f"Dose = {weight_kg} kg × {dose_per_kg} {unit}/kg = {dose:.2f} {unit}"


def bsa_based_dose(weight_kg, height_cm, dose_per_m2, unit='mg'):
    """Dose = BSA × dose/m²"""
    bsa = math.sqrt(float(height_cm) * float(weight_kg) / 3600)
    dose = bsa * float(dose_per_m2)
    return (f"BSA = {bsa:.3f} m²\n"
            f"Dose = {bsa:.3f} × {dose_per_m2} {unit}/m² = {dose:.2f} {unit}")


def iv_rate(dose_mcg_kg_min, weight_kg, conc_mcg_ml):
    """IV infusion rate: rate (mL/hr) = (dose × weight × 60) / concentration"""
    rate = (float(dose_mcg_kg_min) * float(weight_kg) * 60) / float(conc_mcg_ml)
    return (f"IV rate = (dose × weight × 60) / concentration\n"
            f"  = ({dose_mcg_kg_min} × {weight_kg} × 60) / {conc_mcg_ml}\n"
            f"  = {rate:.2f} mL/hr")


def cockroft_gault(age, weight_kg, creatinine_mg_dl, sex='male'):
    """Creatinine clearance (Cockcroft-Gault formula)."""
    factor = 1.0 if sex.lower() == 'male' else 0.85
    CrCl = ((140 - float(age)) * float(weight_kg) * factor) / (72 * float(creatinine_mg_dl))
    return (f"Creatinine clearance (Cockcroft-Gault):\n"
            f"  CrCl = {CrCl:.1f} mL/min\n"
            f"  {'Normal (≥90)' if CrCl >= 90 else 'Reduced CKD stage '+_ckd_stage(CrCl)}")


def _ckd_stage(CrCl):
    if CrCl >= 90: return "1 (normal)"
    elif CrCl >= 60: return "2 (mild)"
    elif CrCl >= 30: return "3 (moderate)"
    elif CrCl >= 15: return "4 (severe)"
    else: return "5 (kidney failure)"


def corrected_calcium(calcium_mg, albumin_g):
    """Corrected calcium = measured Ca + 0.8 × (4 - albumin)"""
    corr = float(calcium_mg) + 0.8 * (4.0 - float(albumin_g))
    return (f"Corrected calcium = {calcium_mg} + 0.8×(4 - {albumin_g})\n"
            f"  = {corr:.2f} mg/dL  (normal: 8.5–10.5)")


def anion_gap(Na, Cl, HCO3):
    """Anion gap = Na - (Cl + HCO3)"""
    ag = float(Na) - (float(Cl) + float(HCO3))
    status = "Normal (8-12)" if 8 <= ag <= 12 else "Elevated" if ag > 12 else "Low"
    return f"Anion gap = {Na} - ({Cl} + {HCO3}) = {ag:.1f} mEq/L  ({status})"


def serum_osmolality(Na, glucose_mg, BUN_mg):
    """Calculated serum osmolality = 2Na + glucose/18 + BUN/2.8"""
    osm = 2*float(Na) + float(glucose_mg)/18 + float(BUN_mg)/2.8
    status = "Normal (275–295)" if 275 <= osm <= 295 else "Abnormal"
    return f"Serum osmolality = 2({Na}) + {glucose_mg}/18 + {BUN_mg}/2.8 = {osm:.1f} mOsm/kg  ({status})"


def pharmacokinetics(dose, Vd, ke=None, t_half=None, CL=None):
    """Basic PK: Cmax, half-life, clearance, AUC."""
    dose, Vd = float(dose), float(Vd)
    if ke is None and t_half is not None:
        ke = math.log(2) / float(t_half)
    elif ke is None and CL is not None:
        ke = float(CL) / Vd
    if ke is None:
        return "Provide ke, t_half, or CL"
    ke = float(ke)
    Cmax = dose / Vd
    t_half_calc = math.log(2) / ke
    CL_calc = ke * Vd
    AUC = dose / CL_calc
    return (f"Pharmacokinetics:\n"
            f"  Cmax    = {Cmax:.4g} (dose units/volume)\n"
            f"  t½      = {t_half_calc:.4g} time units\n"
            f"  CL      = {CL_calc:.4g} volume/time\n"
            f"  AUC     = {AUC:.4g} (dose/volume) × time")


# ─────────────────────────────────────────────────────────────────────────────
# ECONOMICS
# ─────────────────────────────────────────────────────────────────────────────

def gdp_expenditure(C, I, G, X, M):
    """GDP = C + I + G + (X - M)"""
    gdp = float(C) + float(I) + float(G) + float(X) - float(M)
    return (f"GDP = C + I + G + (X - M)\n"
            f"  = {C} + {I} + {G} + ({X} - {M})\n"
            f"  = {gdp:,.2f}")


def real_gdp(nominal_gdp, price_deflator):
    """Real GDP = Nominal GDP / Price Deflator × 100"""
    real = float(nominal_gdp) / float(price_deflator) * 100
    return f"Real GDP = {nominal_gdp} / {price_deflator} × 100 = {real:,.2f}"


def inflation_rate(CPI_new, CPI_old):
    """Inflation = (CPI_new - CPI_old) / CPI_old × 100"""
    rate = (float(CPI_new) - float(CPI_old)) / float(CPI_old) * 100
    return f"Inflation rate = ({CPI_new} - {CPI_old}) / {CPI_old} × 100 = {rate:.2f}%"


def money_multiplier(reserve_ratio):
    """Money multiplier = 1 / reserve ratio"""
    mm = 1 / float(reserve_ratio)
    return f"Money multiplier = 1 / {reserve_ratio} = {mm:.4g}"


def price_elasticity(pct_change_qty, pct_change_price):
    """PED = %ΔQ / %ΔP"""
    ped = float(pct_change_qty) / float(pct_change_price)
    if abs(ped) > 1:    elas = "Elastic (|PED| > 1)"
    elif abs(ped) == 1: elas = "Unit elastic (|PED| = 1)"
    else:               elas = "Inelastic (|PED| < 1)"
    return f"Price elasticity of demand = {ped:.4f}  ({elas})"


def break_even(fixed_costs, price, variable_cost):
    """Break-even = Fixed costs / (Price - Variable cost)"""
    contribution = float(price) - float(variable_cost)
    if contribution <= 0:
        return "Price must exceed variable cost"
    units = float(fixed_costs) / contribution
    return (f"Break-even = {fixed_costs} / ({price} - {variable_cost})\n"
            f"  = {units:,.1f} units")


def capm(risk_free, beta, market_return):
    """CAPM: E(r) = rf + β(rm - rf)"""
    expected = float(risk_free) + float(beta) * (float(market_return) - float(risk_free))
    return (f"CAPM: E(r) = rf + β(rm - rf)\n"
            f"  = {risk_free} + {beta}×({market_return} - {risk_free})\n"
            f"  = {expected:.4f}  ({expected*100:.2f}%)")


def sharpe_ratio(portfolio_return, risk_free, std_dev):
    """Sharpe = (rp - rf) / σ"""
    sharpe = (float(portfolio_return) - float(risk_free)) / float(std_dev)
    return f"Sharpe ratio = ({portfolio_return} - {risk_free}) / {std_dev} = {sharpe:.4f}"


def consumer_surplus(max_willingness, market_price, quantity):
    """CS = ½ × (max_willingness - price) × quantity"""
    cs = 0.5 * (float(max_willingness) - float(market_price)) * float(quantity)
    return f"Consumer surplus = ½ × ({max_willingness} - {market_price}) × {quantity} = {cs:,.2f}"


# ─────────────────────────────────────────────────────────────────────────────
# GEOGRAPHY
# ─────────────────────────────────────────────────────────────────────────────

# Country data: {name: (capital, area_km2, continent, coords_approx)}
COUNTRIES = {
    'Afghanistan':      ('Kabul',           652230,   'Asia',          (33.93, 67.71)),
    'Albania':          ('Tirana',           28748,   'Europe',         (41.15, 20.17)),
    'Algeria':          ('Algiers',        2381741,   'Africa',         (28.03,  1.66)),
    'Argentina':        ('Buenos Aires',   2780400,   'South America',  (-38.42,-63.62)),
    'Australia':        ('Canberra',       7692024,   'Oceania',        (-25.27,133.78)),
    'Austria':          ('Vienna',           83871,   'Europe',         (47.52,14.55)),
    'Bangladesh':       ('Dhaka',           147570,   'Asia',           (23.68, 90.35)),
    'Belgium':          ('Brussels',         30528,   'Europe',         (50.50,  4.47)),
    'Bolivia':          ('Sucre',          1098581,   'South America',  (-16.29,-63.59)),
    'Brazil':           ('Brasília',       8515767,   'South America',  (-14.24,-51.93)),
    'Canada':           ('Ottawa',         9984670,   'North America',  (56.13,-106.35)),
    'Chile':            ('Santiago',        756102,   'South America',  (-35.68,-71.54)),
    'China':            ('Beijing',        9596960,   'Asia',           (35.86,104.20)),
    'Colombia':         ('Bogotá',         1141748,   'South America',   (4.57,-74.30)),
    'Cuba':             ('Havana',          109884,   'North America',  (21.52,-77.78)),
    'Czech Republic':   ('Prague',           78866,   'Europe',         (49.82, 15.47)),
    'Denmark':          ('Copenhagen',       42924,   'Europe',         (56.26,  9.50)),
    'Ecuador':          ('Quito',           283561,   'South America',  (-1.83,-78.18)),
    'Egypt':            ('Cairo',          1001449,   'Africa',         (26.82, 30.80)),
    'Ethiopia':         ('Addis Ababa',    1104300,   'Africa',          (9.14, 40.49)),
    'Finland':          ('Helsinki',        338145,   'Europe',         (61.92, 25.75)),
    'France':           ('Paris',           547557,   'Europe',         (46.23,  2.21)),
    'Germany':          ('Berlin',          357114,   'Europe',         (51.17, 10.45)),
    'Ghana':            ('Accra',           238533,   'Africa',          (7.95, -1.02)),
    'Greece':           ('Athens',          131957,   'Europe',         (39.07, 21.82)),
    'Hungary':          ('Budapest',         93028,   'Europe',         (47.16, 19.50)),
    'India':            ('New Delhi',      3287263,   'Asia',           (20.59, 78.96)),
    'Indonesia':        ('Jakarta',        1904569,   'Asia',           (-0.79,113.92)),
    'Iran':             ('Tehran',         1648195,   'Asia',           (32.43, 53.69)),
    'Iraq':             ('Baghdad',         438317,   'Asia',           (33.22, 43.68)),
    'Ireland':          ('Dublin',           70273,   'Europe',         (53.41, -8.24)),
    'Israel':           ('Jerusalem',         20770,  'Asia',           (31.05, 34.85)),
    'Italy':            ('Rome',            301340,   'Europe',         (41.87, 12.57)),
    'Japan':            ('Tokyo',           377915,   'Asia',           (36.20,138.25)),
    'Jordan':           ('Amman',            89342,   'Asia',           (30.59, 36.24)),
    'Kazakhstan':       ('Nur-Sultan',     2724900,   'Asia',           (48.02, 66.92)),
    'Kenya':            ('Nairobi',         580367,   'Africa',         (-0.02, 37.91)),
    'Malaysia':         ('Kuala Lumpur',    329847,   'Asia',            (4.21,101.98)),
    'Mexico':           ('Mexico City',    1964375,   'North America',  (23.63,-102.55)),
    'Morocco':          ('Rabat',           446550,   'Africa',         (31.79, -7.09)),
    'Myanmar':          ('Naypyidaw',       676578,   'Asia',           (16.87, 96.91)),
    'Nepal':            ('Kathmandu',       147181,   'Asia',           (28.39, 84.12)),
    'Netherlands':      ('Amsterdam',        41543,   'Europe',         (52.13,  5.29)),
    'New Zealand':      ('Wellington',      268838,   'Oceania',        (-40.90,174.89)),
    'Nigeria':          ('Abuja',           923768,   'Africa',          (9.08,  8.68)),
    'North Korea':      ('Pyongyang',       120538,   'Asia',           (40.34,127.51)),
    'Norway':           ('Oslo',            323802,   'Europe',         (60.47,  8.47)),
    'Pakistan':         ('Islamabad',       881912,   'Asia',           (30.38, 69.35)),
    'Peru':             ('Lima',           1285216,   'South America',  (-9.19,-75.02)),
    'Philippines':      ('Manila',          300000,   'Asia',           (12.88,121.77)),
    'Poland':           ('Warsaw',          312696,   'Europe',         (51.92, 19.15)),
    'Portugal':         ('Lisbon',           92212,   'Europe',         (39.40, -8.22)),
    'Romania':          ('Bucharest',       238397,   'Europe',         (45.94, 24.97)),
    'Russia':           ('Moscow',        17098242,   'Europe/Asia',    (61.52, 105.32)),
    'Saudi Arabia':     ('Riyadh',         2149690,   'Asia',           (23.89, 45.08)),
    'South Africa':     ('Pretoria',       1219090,   'Africa',         (-30.56, 22.94)),
    'South Korea':      ('Seoul',            99720,   'Asia',           (35.91,127.77)),
    'Spain':            ('Madrid',          505990,   'Europe',         (40.46, -3.75)),
    'Sudan':            ('Khartoum',       1861484,   'Africa',         (12.86, 30.22)),
    'Sweden':           ('Stockholm',       450295,   'Europe',         (60.13, 18.64)),
    'Switzerland':      ('Bern',             41285,   'Europe',         (46.82,  8.23)),
    'Syria':            ('Damascus',        185180,   'Asia',           (34.80, 38.99)),
    'Tanzania':         ('Dodoma',          945087,   'Africa',         (-6.37, 34.89)),
    'Thailand':         ('Bangkok',         513120,   'Asia',           (15.87,100.99)),
    'Turkey':           ('Ankara',          783562,   'Asia/Europe',    (38.96, 35.24)),
    'Uganda':           ('Kampala',         241038,   'Africa',          (1.37, 32.29)),
    'Ukraine':          ('Kyiv',            603500,   'Europe',         (48.38, 31.17)),
    'United Kingdom':   ('London',          242495,   'Europe',         (55.38, -3.44)),
    'United States':    ('Washington D.C.', 9833517,  'North America',  (37.09,-95.71)),
    'Venezuela':        ('Caracas',         912050,   'South America',   (6.42,-66.59)),
    'Vietnam':          ('Hanoi',           331212,   'Asia',           (14.06,108.28)),
    'Zimbabwe':         ('Harare',          390757,   'Africa',         (-20.01, 30.03)),
}

# World records
WORLD_RECORDS = {
    'highest_mountain':     ('Mount Everest', 8848.86, 'm', 'Nepal/China'),
    'deepest_ocean':        ('Challenger Deep (Mariana Trench)', 10935, 'm below sea level', 'Pacific Ocean'),
    'longest_river':        ('Nile River', 6650, 'km', 'Africa'),
    'largest_ocean':        ('Pacific Ocean', 165.25e6, 'km²', 'Global'),
    'largest_country':      ('Russia', 17098242, 'km²', 'Europe/Asia'),
    'smallest_country':     ('Vatican City', 0.44, 'km²', 'Europe'),
    'largest_desert':       ('Sahara', 9.2e6, 'km²', 'Africa'),
    'deepest_lake':         ('Lake Baikal', 1642, 'm', 'Russia'),
    'largest_lake':         ('Caspian Sea', 371000, 'km²', 'Asia/Europe'),
    'tallest_waterfall':    ('Angel Falls', 979, 'm', 'Venezuela'),
    'largest_island':       ('Greenland', 2175600, 'km²', 'North Atlantic'),
    'speed_of_sound_air':   ('Sound in air at 20°C', 343, 'm/s', 'Physics'),
    'light_year':           ('One light year', 9.461e15, 'm', 'Astronomy'),
    'earth_circumference':  ('Earth equatorial circumference', 40075, 'km', 'Earth'),
    'earth_radius':         ('Earth mean radius', 6371, 'km', 'Earth'),
    'earth_mass':           ('Earth mass', 5.972e24, 'kg', 'Earth'),
    'moon_distance':        ('Earth-Moon mean distance', 384400, 'km', 'Solar system'),
    'sun_distance':         ('Earth-Sun mean distance (1 AU)', 149.6e6, 'km', 'Solar system'),
    'sun_mass':             ('Sun mass', 1.989e30, 'kg', 'Solar system'),
}

def country_lookup(name):
    """Look up country information."""
    # Fuzzy match
    nl = name.lower().strip()
    match = None
    for country in COUNTRIES:
        if nl == country.lower() or nl in country.lower():
            match = country
            break
    if not match:
        return f"Country not found: {name}"
    capital, area, continent, coords = COUNTRIES[match]
    return (f"{match}:\n"
            f"  Capital:    {capital}\n"
            f"  Area:       {area:,} km²\n"
            f"  Continent:  {continent}\n"
            f"  Coordinates: {coords[0]:.2f}°N, {coords[1]:.2f}°E")


def haversine_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance between two coordinates (Haversine formula)."""
    R = 6371  # Earth radius km
    lat1, lon1, lat2, lon2 = map(math.radians, [float(lat1), float(lon1),
                                                  float(lat2), float(lon2)])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    km = R * c
    return f"Distance = {km:.1f} km  ({km*0.621371:.1f} miles)"


def city_distance(city1, city2):
    """Distance between two major cities by name."""
    CITIES = {
        'new york':     (40.71, -74.01),  'london':    (51.51, -0.13),
        'tokyo':        (35.69, 139.69),  'paris':     (48.86,  2.35),
        'beijing':      (39.91, 116.39),  'sydney':    (-33.87,151.21),
        'los angeles':  (34.05,-118.24),  'dubai':     (25.20, 55.27),
        'mumbai':       (19.08, 72.88),   'moscow':    (55.75, 37.62),
        'singapore':    ( 1.35,103.82),   'hong kong': (22.32,114.17),
        'chicago':      (41.88, -87.63),  'toronto':   (43.65, -79.38),
        'berlin':       (52.52, 13.40),   'madrid':    (40.42, -3.70),
        'rome':         (41.90, 12.50),   'seoul':     (37.57,126.98),
        'cairo':        (30.04, 31.24),   'bangkok':   (13.76,100.50),
        'nairobi':      (-1.29, 36.82),   'sao paulo': (-23.55,-46.63),
        'mexico city':  (19.43,-99.13),   'cape town': (-33.93, 18.42),
        'delhi':        (28.61, 77.21),   'jakarta':   (-6.21,106.85),
        'buenos aires': (-34.61,-58.38),  'karachi':   (24.86, 67.01),
        'lagos':        ( 6.45,  3.47),   'dhaka':     (23.72, 90.41),
        'tehran':       (35.69, 51.42),   'istanbul':  (41.01, 28.95),
        'manila':       (14.60,120.98),   'lima':      (-12.05,-77.04),
        'bogota':       ( 4.71, -74.07),  'santiago':  (-33.46,-70.65),
        'johannesburg': (-26.20, 28.04),  'casablanca':(33.59, -7.62),
        'riyadh':       (24.69, 46.72),   'addis ababa':(9.03, 38.74),
        'accra':        ( 5.56, -0.20),   'kinshasa':  (-4.32, 15.32),
        'kuala lumpur': ( 3.14,101.69),   'vienna':    (48.21, 16.37),
        'amsterdam':    (52.37,  4.90),   'brussels':  (50.85,  4.35),
        'zurich':       (47.38,  8.54),   'stockholm': (59.33, 18.07),
        'oslo':         (59.91, 10.75),   'copenhagen':(55.68, 12.57),
        'warsaw':       (52.23, 21.01),   'athens':    (37.98, 23.73),
        'budapest':     (47.50, 19.04),   'prague':    (50.08, 14.44),
        'lisbon':       (38.72, -9.14),   'amsterdam': (52.37,  4.90),
    }
    c1 = city1.lower().strip()
    c2 = city2.lower().strip()
    if c1 not in CITIES:
        return f"City not found: {city1}"
    if c2 not in CITIES:
        return f"City not found: {city2}"
    lat1, lon1 = CITIES[c1]
    lat2, lon2 = CITIES[c2]
    dist = haversine_distance(lat1, lon1, lat2, lon2)
    return f"{city1.title()} → {city2.title()}: {dist}"


def world_record(query):
    ql = query.lower()
    for key, (name, val, unit, loc) in WORLD_RECORDS.items():
        if ql in key.lower() or ql in name.lower():
            v = f"{val:.3e}" if isinstance(val, float) and (val > 1e6 or val < 0.001) else str(val)
            return f"{name}: {v} {unit}  [{loc}]"
    return f"World record not found: {query}"


def timezone_diff(tz1, tz2):
    """Time difference between UTC offsets."""
    diff = float(tz1) - float(tz2)
    return f"UTC+{tz1} vs UTC+{tz2}: difference = {abs(diff):.1f} hours"


# ─────────────────────────────────────────────────────────────────────────────
# AEROSPACE
# ─────────────────────────────────────────────────────────────────────────────

G_CONST = 6.67430e-11
M_EARTH = 5.972e24
M_SUN   = 1.989e30
R_EARTH = 6.371e6
G0      = 9.80665

# Standard Atmosphere (ISA) — valid below 11km (troposphere)
def isa_atmosphere(altitude_m):
    """International Standard Atmosphere conditions at given altitude."""
    alt = float(altitude_m)
    T0, P0, rho0, L = 288.15, 101325, 1.225, -0.0065
    R_air, g = 287.058, 9.80665

    if alt <= 11000:  # Troposphere
        T = T0 + L * alt
        P = P0 * (T / T0) ** (-g / (L * R_air))
    elif alt <= 20000:  # Lower stratosphere (isothermal)
        T_11 = T0 + L * 11000
        P_11 = P0 * (T_11 / T0) ** (-g / (L * R_air))
        T = T_11
        P = P_11 * math.exp(-g * (alt - 11000) / (R_air * T_11))
    else:
        return "ISA model above 20 km requires extended tables"

    rho = P / (R_air * T)
    a_sound = math.sqrt(1.4 * R_air * T)  # speed of sound

    return (f"ISA at {alt:.0f} m altitude:\n"
            f"  Temperature:     {T:.2f} K  ({T-273.15:.2f} °C)\n"
            f"  Pressure:        {P:.2f} Pa  ({P/101325:.4f} atm)\n"
            f"  Density:         {rho:.4f} kg/m³\n"
            f"  Speed of sound:  {a_sound:.2f} m/s")


def tsiolkovsky(Isp, m0, mf):
    """Rocket equation: Δv = Isp × g₀ × ln(m0/mf)"""
    delta_v = float(Isp) * G0 * math.log(float(m0) / float(mf))
    return (f"Tsiolkovsky rocket equation:\n"
            f"  Δv = Isp × g₀ × ln(m₀/mf)\n"
            f"  = {Isp} × {G0} × ln({m0}/{mf})\n"
            f"  = {delta_v:.2f} m/s  ({delta_v/1000:.2f} km/s)")


def hohmann_transfer(r1, r2, M=None):
    """Hohmann transfer orbit delta-v calculations."""
    if M is None: M = M_EARTH
    r1, r2, M = float(r1), float(r2), float(M)
    mu = G_CONST * M

    # Semi-major axis of transfer ellipse
    a_t = (r1 + r2) / 2

    # Circular orbital velocities
    v1_circ = math.sqrt(mu / r1)
    v2_circ = math.sqrt(mu / r2)

    # Transfer orbit velocities
    v1_trans = math.sqrt(mu * (2/r1 - 1/a_t))
    v2_trans = math.sqrt(mu * (2/r2 - 1/a_t))

    dv1 = abs(v1_trans - v1_circ)
    dv2 = abs(v2_circ - v2_trans)
    dv_total = dv1 + dv2

    # Transfer time (half orbit)
    T_transfer = math.pi * math.sqrt(a_t**3 / mu)

    return (f"Hohmann Transfer:\n"
            f"  r₁ = {r1:.3e} m,  r₂ = {r2:.3e} m\n"
            f"  v₁ (circular)  = {v1_circ:.2f} m/s\n"
            f"  v₂ (circular)  = {v2_circ:.2f} m/s\n"
            f"  Δv₁ (departure) = {dv1:.2f} m/s\n"
            f"  Δv₂ (arrival)   = {dv2:.2f} m/s\n"
            f"  Δv total        = {dv_total:.2f} m/s\n"
            f"  Transfer time   = {T_transfer:.0f} s  ({T_transfer/3600:.2f} hours)")


def kepler_period(a, M=None):
    """Orbital period: T = 2π√(a³/GM)"""
    if M is None: M = M_EARTH
    a, M = float(a), float(M)
    T = 2 * math.pi * math.sqrt(a**3 / (G_CONST * M))
    return (f"Kepler's third law: T = 2π√(a³/GM)\n"
            f"  a = {a:.3e} m,  M = {M:.3e} kg\n"
            f"  T = {T:.2f} s  ({T/3600:.2f} hr)  ({T/86400:.4f} days)")


def escape_velocity(M=None, r=None):
    """ve = √(2GM/r)"""
    if M is None: M = M_EARTH
    if r is None: r = R_EARTH
    M, r = float(M), float(r)
    ve = math.sqrt(2 * G_CONST * M / r)
    return (f"Escape velocity = √(2GM/r)\n"
            f"  M = {M:.3e} kg,  r = {r:.3e} m\n"
            f"  ve = {ve:.2f} m/s  ({ve/1000:.2f} km/s)")


def vis_viva(r, a, M=None):
    """Orbital speed: v² = GM(2/r - 1/a)"""
    if M is None: M = M_EARTH
    r, a, M = float(r), float(a), float(M)
    v2 = G_CONST * M * (2/r - 1/a)
    v = math.sqrt(v2)
    return (f"Vis-viva equation: v = √(GM(2/r - 1/a))\n"
            f"  v = {v:.2f} m/s  ({v/1000:.2f} km/s)")


# Planetary data
PLANETS = {
    'Mercury': {'mass':3.285e23,'radius':2.439e6,'period_days':88.0,  'semi_major_AU':0.387,'moons':0},
    'Venus':   {'mass':4.867e24,'radius':6.052e6,'period_days':224.7, 'semi_major_AU':0.723,'moons':0},
    'Earth':   {'mass':5.972e24,'radius':6.371e6,'period_days':365.25,'semi_major_AU':1.000,'moons':1},
    'Mars':    {'mass':6.390e23,'radius':3.390e6,'period_days':687.0, 'semi_major_AU':1.524,'moons':2},
    'Jupiter': {'mass':1.898e27,'radius':7.149e7,'period_days':4333,  'semi_major_AU':5.203,'moons':95},
    'Saturn':  {'mass':5.683e26,'radius':6.027e7,'period_days':10759, 'semi_major_AU':9.537,'moons':146},
    'Uranus':  {'mass':8.681e25,'radius':2.556e7,'period_days':30685, 'semi_major_AU':19.19,'moons':28},
    'Neptune': {'mass':1.024e26,'radius':2.476e7,'period_days':60190, 'semi_major_AU':30.07,'moons':16},
}

def planet_lookup(name):
    """Physical data for solar system planets."""
    p = PLANETS.get(name.capitalize())
    if not p:
        return f"Planet not found: {name}"
    g = G_CONST * p['mass'] / p['radius']**2
    ve = math.sqrt(2 * G_CONST * p['mass'] / p['radius'])
    return (f"{name.capitalize()}:\n"
            f"  Mass:            {p['mass']:.3e} kg\n"
            f"  Radius:          {p['radius']:.3e} m  ({p['radius']/1000:.0f} km)\n"
            f"  Orbital period:  {p['period_days']:.1f} days\n"
            f"  Semi-major axis: {p['semi_major_AU']:.3f} AU\n"
            f"  Moons:           {p['moons']}\n"
            f"  Surface gravity: {g:.2f} m/s²\n"
            f"  Escape velocity: {ve:.0f} m/s  ({ve/1000:.2f} km/s)")
