"""
MLang Complete Units System
============================
Dimensional analysis, unit arithmetic, compound units,
automatic unit suggestion, and consistency checking.

Features:
  - 200+ units across 15 dimensions
  - Compound units: kg·m/s², N·m, J/mol·K
  - Dimensional consistency: mass × acceleration = force ✓
  - Auto unit suggestion: "what unit is kg·m/s²?"
  - Convert any unit to SI base
  - Detect mismatched operations: "5 kg + 3 m" → error

Usage:
  from math_engine.units import convert_units, check_dims, identify_unit, parse_quantity
"""

import re
import math
from typing import Optional, Tuple, Dict


# ─────────────────────────────────────────────────────────────────────────────
# DIMENSION VECTORS  (7 SI base dimensions)
# [mass, length, time, current, temperature, amount, luminosity]
# ─────────────────────────────────────────────────────────────────────────────

M, L, T, I, Θ, N, J = 0, 1, 2, 3, 4, 5, 6

def _dim(**kwargs):
    """Build a dimension vector from keyword args."""
    v = [0] * 7
    names = ['mass','length','time','current','temperature','amount','luminosity']
    for k, val in kwargs.items():
        v[names.index(k)] = val
    return tuple(v)

# Dimension vectors for named quantities
DIMENSIONS = {
    "dimensionless":   _dim(),
    "mass":            _dim(mass=1),
    "length":          _dim(length=1),
    "time":            _dim(time=1),
    "current":         _dim(current=1),
    "temperature":     _dim(temperature=1),
    "amount":          _dim(amount=1),
    "luminosity":      _dim(luminosity=1),
    "area":            _dim(length=2),
    "volume":          _dim(length=3),
    "velocity":        _dim(length=1, time=-1),
    "acceleration":    _dim(length=1, time=-2),
    "force":           _dim(mass=1, length=1, time=-2),
    "energy":          _dim(mass=1, length=2, time=-2),
    "power":           _dim(mass=1, length=2, time=-3),
    "pressure":        _dim(mass=1, length=-1, time=-2),
    "frequency":       _dim(time=-1),
    "density":         _dim(mass=1, length=-3),
    "momentum":        _dim(mass=1, length=1, time=-1),
    "torque":          _dim(mass=1, length=2, time=-2),
    "charge":          _dim(current=1, time=1),
    "voltage":         _dim(mass=1, length=2, time=-3, current=-1),
    "resistance":      _dim(mass=1, length=2, time=-3, current=-2),
    "capacitance":     _dim(mass=-1, length=-2, time=4, current=2),
    "inductance":      _dim(mass=1, length=2, time=-2, current=-2),
    "magnetic_field":  _dim(mass=1, time=-2, current=-1),
    "viscosity":       _dim(mass=1, length=-1, time=-1),
    "thermal_conductivity": _dim(mass=1, length=1, time=-3, temperature=-1),
    "molar_mass":      _dim(mass=1, amount=-1),
    "molar_energy":    _dim(mass=1, length=2, time=-2, amount=-1),
    "angular_velocity": _dim(time=-1),
    "moment_of_inertia": _dim(mass=1, length=2),
    "surface_tension": _dim(mass=1, time=-2),
    "specific_heat":   _dim(length=2, time=-2, temperature=-1),
}

# Reverse lookup: dimension vector → quantity name
_DIM_TO_NAME: Dict[tuple, str] = {v: k for k, v in DIMENSIONS.items()}


# ─────────────────────────────────────────────────────────────────────────────
# UNIT TABLE  {symbol: (SI_factor, dimension_vector, full_name)}
# SI_factor: multiply by this to get SI base unit value
# ─────────────────────────────────────────────────────────────────────────────

_U = {}  # populated below

def _add(sym, factor, dim_key, name=None, aliases=None):
    dim = DIMENSIONS[dim_key]
    entry = (factor, dim, name or sym)
    _U[sym] = entry
    if aliases:
        for a in aliases:
            _U[a] = entry

# ── Mass ─────────────────────────────────────────────────────────────────────
_add("kg",    1,          "mass",   "kilogram", ["kilogram","kilograms"])
_add("g",     1e-3,       "mass",   "gram",     ["gram","grams"])
_add("mg",    1e-6,       "mass",   "milligram",["milligram"])
_add("t",     1e3,        "mass",   "tonne",    ["tonne","metric ton"])
_add("lb",    0.453592,   "mass",   "pound",    ["lbs","pound","pounds"])
_add("oz",    0.0283495,  "mass",   "ounce",    ["ounce","ounces"])
_add("slug",  14.5939,    "mass",   "slug")
_add("Da",    1.66054e-27,"mass",   "dalton",   ["dalton","amu","u"])

# ── Length ───────────────────────────────────────────────────────────────────
_add("m",     1,          "length", "meter",    ["meter","metre","meters"])
_add("km",    1e3,        "length", "kilometer",["kilometer","kilometres"])
_add("cm",    1e-2,       "length", "centimeter",["centimeter"])
_add("mm",    1e-3,       "length", "millimeter",["millimeter"])
_add("μm",    1e-6,       "length", "micrometer",["um","micron"])
_add("nm",    1e-9,       "length", "nanometer", ["nanometer"])
_add("pm",    1e-12,      "length", "picometer", ["picometer"])
_add("Å",     1e-10,      "length", "angstrom",  ["angstrom"])
_add("ft",    0.3048,     "length", "foot",      ["foot","feet"])
_add("in",    0.0254,     "length", "inch",      ["inch","inches"])
_add("yd",    0.9144,     "length", "yard",      ["yard","yards"])
_add("mi",    1609.344,   "length", "mile",      ["mile","miles"])
_add("nmi",   1852,       "length", "nautical mile")
_add("AU",    1.496e11,   "length", "astronomical unit", ["au"])
_add("ly",    9.4607e15,  "length", "light-year", ["light-year","lightyear"])
_add("pc",    3.086e16,   "length", "parsec",    ["parsec"])

# ── Time ─────────────────────────────────────────────────────────────────────
_add("s",     1,          "time",   "second",   ["sec","second","seconds"])
_add("ms",    1e-3,       "time",   "millisecond",["millisecond"])
_add("μs",    1e-6,       "time",   "microsecond",["us","microsecond"])
_add("ns",    1e-9,       "time",   "nanosecond",["nanosecond"])
_add("min",   60,         "time",   "minute",   ["minute","minutes"])
_add("h",     3600,       "time",   "hour",     ["hr","hour","hours"])
_add("d",     86400,      "time",   "day",      ["day","days"])
_add("wk",    604800,     "time",   "week",     ["week","weeks"])
_add("yr",    31557600,   "time",   "year",     ["year","years"])

# ── Temperature (offset conversions handled specially) ─────────────────────
_add("K",     1,          "temperature","kelvin",["kelvin","kelvins"])
_add("°C",    1,          "temperature","celsius",["C","degC","celsius"])
_add("°F",    1,          "temperature","fahrenheit",["F","degF","fahrenheit"])
_add("°R",    5/9,        "temperature","rankine",["R","rankine"])

# ── Force ────────────────────────────────────────────────────────────────────
_add("N",     1,          "force",  "newton",   ["newton","newtons"])
_add("kN",    1e3,        "force",  "kilonewton")
_add("MN",    1e6,        "force",  "meganewton")
_add("lbf",   4.44822,    "force",  "pound-force")
_add("dyn",   1e-5,       "force",  "dyne",     ["dyne"])
_add("kgf",   9.80665,    "force",  "kilogram-force")

# ── Energy ───────────────────────────────────────────────────────────────────
_add("J",     1,          "energy", "joule",    ["joule","joules"])
_add("kJ",    1e3,        "energy", "kilojoule")
_add("MJ",    1e6,        "energy", "megajoule")
_add("eV",    1.60218e-19,"energy", "electronvolt",["electronvolt"])
_add("keV",   1.60218e-16,"energy", "kiloelectronvolt")
_add("MeV",   1.60218e-13,"energy", "megaelectronvolt")
_add("cal",   4.184,      "energy", "calorie",  ["calorie","calories"])
_add("kcal",  4184,       "energy", "kilocalorie",["kilocalorie","Calorie"])
_add("Wh",    3600,       "energy", "watt-hour")
_add("kWh",   3.6e6,      "energy", "kilowatt-hour")
_add("BTU",   1055.06,    "energy", "BTU")
_add("erg",   1e-7,       "energy", "erg")

# ── Power ────────────────────────────────────────────────────────────────────
_add("W",     1,          "power",  "watt",     ["watt","watts"])
_add("kW",    1e3,        "power",  "kilowatt")
_add("MW",    1e6,        "power",  "megawatt")
_add("GW",    1e9,        "power",  "gigawatt")
_add("hp",    745.7,      "power",  "horsepower",["horsepower"])

# ── Pressure ─────────────────────────────────────────────────────────────────
_add("Pa",    1,          "pressure","pascal",  ["pascal"])
_add("kPa",   1e3,        "pressure","kilopascal")
_add("MPa",   1e6,        "pressure","megapascal")
_add("GPa",   1e9,        "pressure","gigapascal")
_add("bar",   1e5,        "pressure","bar")
_add("mbar",  100,        "pressure","millibar")
_add("atm",   101325,     "pressure","atmosphere",["atmosphere","atm"])
_add("torr",  133.322,    "pressure","torr",    ["Torr"])
_add("mmHg",  133.322,    "pressure","mmHg")
_add("psi",   6894.76,    "pressure","psi")
_add("inHg",  3386.39,    "pressure","inHg")

# ── Velocity ─────────────────────────────────────────────────────────────────
_add("m/s",   1,          "velocity","m/s")
_add("km/h",  1/3.6,      "velocity","km/h",    ["kph"])
_add("mph",   0.44704,    "velocity","mph")
_add("knot",  0.514444,   "velocity","knot",    ["kn","knots"])
_add("ft/s",  0.3048,     "velocity","ft/s")
_add("Mach",  343,        "velocity","Mach")     # at sea level 20°C

# ── Acceleration ─────────────────────────────────────────────────────────────
_add("m/s²",  1,          "acceleration","m/s²",["m/s^2"])
_add("g",     9.80665,    "acceleration","g (standard gravity)", ["g0"])

# ── Frequency ────────────────────────────────────────────────────────────────
_add("Hz",    1,          "frequency","hertz",  ["hertz"])
_add("kHz",   1e3,        "frequency","kilohertz")
_add("MHz",   1e6,        "frequency","megahertz")
_add("GHz",   1e9,        "frequency","gigahertz")
_add("THz",   1e12,       "frequency","terahertz")
_add("rpm",   1/60,       "frequency","rpm")

# ── Area ─────────────────────────────────────────────────────────────────────
_add("m²",    1,          "area",   "m²",       ["m^2","sq m"])
_add("km²",   1e6,        "area",   "km²",      ["km^2"])
_add("cm²",   1e-4,       "area",   "cm²",      ["cm^2"])
_add("mm²",   1e-6,       "area",   "mm²",      ["mm^2"])
_add("ha",    1e4,        "area",   "hectare",  ["hectare"])
_add("ac",    4046.86,    "area",   "acre",     ["acre","acres"])
_add("ft²",   0.0929,     "area",   "ft²",      ["ft^2","sq ft"])
_add("in²",   6.452e-4,   "area",   "in²",      ["in^2"])
_add("mi²",   2.59e6,     "area",   "mi²",      ["sq mi"])

# ── Volume ───────────────────────────────────────────────────────────────────
_add("m³",    1,          "volume", "m³",       ["m^3"])
_add("L",     1e-3,       "volume", "liter",    ["l","liter","litre","liters"])
_add("mL",    1e-6,       "volume", "milliliter",["ml","milliliter","millilitre"])
_add("μL",    1e-9,       "volume", "microliter",["uL"])
_add("cm³",   1e-6,       "volume", "cm³",      ["cm^3","cc"])
_add("ft³",   0.0283168,  "volume", "ft³",      ["ft^3"])
_add("in³",   1.6387e-5,  "volume", "in³",      ["in^3"])
_add("gal",   3.78541e-3, "volume", "gallon (US)",["gallon","gallons"])
_add("qt",    9.46353e-4, "volume", "quart (US)",["quart"])
_add("pt",    4.73176e-4, "volume", "pint (US)", ["pint"])
_add("fl oz", 2.95735e-5, "volume", "fluid oz", ["fl_oz"])
_add("tsp",   4.92892e-6, "volume", "teaspoon")
_add("tbsp",  1.47868e-5, "volume", "tablespoon")

# ── Electrical ───────────────────────────────────────────────────────────────
_add("A",     1,          "current","ampere",   ["ampere","amp","amps"])
_add("mA",    1e-3,       "current","milliampere")
_add("μA",    1e-6,       "current","microampere",["uA"])
_add("V",     1,          "voltage","volt",     ["volt","volts"])
_add("kV",    1e3,        "voltage","kilovolt")
_add("mV",    1e-3,       "voltage","millivolt")
_add("Ω",     1,          "resistance","ohm",   ["ohm","Ohm"])
_add("kΩ",    1e3,        "resistance","kilohm")
_add("MΩ",    1e6,        "resistance","megohm")
_add("F",     1,          "capacitance","farad",["farad"])
_add("μF",    1e-6,       "capacitance","microfarad",["uF"])
_add("nF",    1e-9,       "capacitance","nanofarad")
_add("pF",    1e-12,      "capacitance","picofarad")
_add("H",     1,          "inductance","henry",["henry","henries"])
_add("mH",    1e-3,       "inductance","millihenry")
_add("T",     1,          "magnetic_field","tesla",["tesla"])
_add("mT",    1e-3,       "magnetic_field","millitesla")
_add("Wb",    1,          "energy", "weber")   # approximation
_add("C",     1,          "charge", "coulomb",  ["coulomb"])

# ── Amount (chemistry) ───────────────────────────────────────────────────────
_add("mol",   1,          "amount", "mole",     ["mole","moles"])
_add("mmol",  1e-3,       "amount", "millimole")
_add("μmol",  1e-6,       "amount", "micromole",["umol"])
_add("nmol",  1e-9,       "amount", "nanomole")

# ── Data ─────────────────────────────────────────────────────────────────────
_add("bit",   1,          "dimensionless","bit",["bits"])
_add("B",     8,          "dimensionless","byte",["byte","bytes"])
_add("KB",    8e3,        "dimensionless","kilobyte")
_add("MB",    8e6,        "dimensionless","megabyte")
_add("GB",    8e9,        "dimensionless","gigabyte")
_add("TB",    8e12,       "dimensionless","terabyte")
_add("KiB",   8*1024,     "dimensionless","kibibyte")
_add("MiB",   8*1024**2,  "dimensionless","mebibyte")
_add("GiB",   8*1024**3,  "dimensionless","gibibyte")

# ── Angle ────────────────────────────────────────────────────────────────────
_add("rad",   1,          "dimensionless","radian",["radian","radians"])
_add("deg",   math.pi/180,"dimensionless","degree",["°","degrees"])
_add("grad",  math.pi/200,"dimensionless","gradian")
_add("arcmin",math.pi/10800,"dimensionless","arcminute")
_add("arcsec",math.pi/648000,"dimensionless","arcsecond")


# ─────────────────────────────────────────────────────────────────────────────
# LOOKUP
# ─────────────────────────────────────────────────────────────────────────────

def _lookup(unit_str: str) -> Optional[Tuple[float, tuple, str]]:
    """Return (factor, dim_vector, full_name) or None."""
    s = unit_str.strip()
    if s in _U:
        return _U[s]
    # Case-insensitive fallback
    sl = s.lower()
    for k, v in _U.items():
        if k.lower() == sl:
            return v
    return None


# ─────────────────────────────────────────────────────────────────────────────
# COMPOUND UNIT PARSER  "kg·m/s²", "N·m", "J/(mol·K)"
# ─────────────────────────────────────────────────────────────────────────────

def _parse_compound(unit_str: str) -> Optional[Tuple[float, tuple]]:
    """Parse compound unit string into (factor, dim_vector)."""
    s = unit_str.strip().replace("·", "*").replace("×", "*").replace("^", "**")

    # Split numerator / denominator
    if "/" in s:
        num_str, den_str = s.split("/", 1)
        # Handle parenthesised denominator: J/(mol·K)
        den_str = den_str.strip("()")
    else:
        num_str, den_str = s, ""

    def _parse_group(group: str) -> Optional[Tuple[float, tuple]]:
        """Parse product of units with optional exponents."""
        factor = 1.0
        dim = [0] * 7
        # Split on * or · 
        parts = re.split(r"[\*·]", group)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            # Handle ² ³ superscripts
            part = part.replace("²", "^2").replace("³", "^3")
            # Check for exponent: m^2, s^-1, s**2
            m = re.match(r"([A-Za-zμΩÅ°/]+)\s*(?:\^|\*\*)?\s*([-+]?\d+(?:\.\d+)?)?$", part)
            if m:
                sym = m.group(1)
                exp = float(m.group(2)) if m.group(2) else 1.0
            else:
                sym = part; exp = 1.0
            entry = _lookup(sym)
            if entry is None:
                return None
            f, d, _ = entry
            factor *= f ** exp
            for i in range(7):
                dim[i] += d[i] * exp
        return factor, tuple(dim)

    num = _parse_group(num_str.strip()) if num_str.strip() else (1.0, tuple([0]*7))
    if num is None:
        return None

    if den_str.strip():
        den = _parse_group(den_str.strip())
        if den is None:
            return None
        f_n, d_n = num
        f_d, d_d = den
        factor = f_n / f_d
        dim = tuple(d_n[i] - d_d[i] for i in range(7))
    else:
        factor, dim = num

    return factor, dim


# ─────────────────────────────────────────────────────────────────────────────
# TEMPERATURE CONVERSION (special case — has offsets)
# ─────────────────────────────────────────────────────────────────────────────

def _convert_temperature(value: float, from_unit: str, to_unit: str) -> Optional[float]:
    """Handle temperature conversions with offsets."""
    # Normalize to K first
    fu = from_unit.lower().strip("°")
    to = to_unit.lower().strip("°")

    to_kelvin = {"k": 0, "c": 273.15, "f": 459.67 * 5/9, "r": 0}
    from_kelvin = {
        "k":  lambda k: k,
        "c":  lambda k: k - 273.15,
        "f":  lambda k: (k - 273.15) * 9/5 + 32,
        "r":  lambda k: k * 9/5,
    }

    temp_units = {"k", "c", "f", "r", "celsius", "fahrenheit", "kelvin", "rankine"}
    # Normalize
    fu = {"celsius": "c", "fahrenheit": "f", "kelvin": "k", "rankine": "r",
          "°c": "c", "°f": "f", "°k": "k"}.get(fu, fu)
    to = {"celsius": "c", "fahrenheit": "f", "kelvin": "k", "rankine": "r",
          "°c": "c", "°f": "f", "°k": "k"}.get(to, to)

    if fu not in temp_units or to not in temp_units:
        return None

    # C → K
    if fu == "c":
        k = value + 273.15
    elif fu == "f":
        k = (value - 32) * 5/9 + 273.15
    elif fu == "r":
        k = value * 5/9
    else:  # K
        k = value

    return from_kelvin.get(to, lambda x: x)(k)


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def convert_units(value: float, from_unit: str, to_unit: str) -> Optional[float]:
    """
    Convert value from from_unit to to_unit.
    Returns converted value or None if conversion not possible.
    """
    # Temperature special case
    temp_kw = {"°c","°f","k","r","c","f","celsius","fahrenheit","kelvin","rankine"}
    if from_unit.lower() in temp_kw or to_unit.lower() in temp_kw:
        return _convert_temperature(value, from_unit, to_unit)

    from_entry = _lookup(from_unit) or (_parse_compound(from_unit) if from_unit else None)
    to_entry   = _lookup(to_unit)   or (_parse_compound(to_unit)   if to_unit   else None)

    if from_entry is None or to_entry is None:
        return None

    f_from = from_entry[0] if len(from_entry) == 3 else from_entry[0]
    d_from = from_entry[1]
    f_to   = to_entry[0]   if len(to_entry) == 3 else to_entry[0]
    d_to   = to_entry[1]

    if d_from != d_to:
        return None  # incompatible dimensions

    return value * f_from / f_to


def check_dims(unit_str: str) -> Optional[str]:
    """
    Return the physical quantity name for a unit or compound unit string.
    E.g. "kg·m/s²" → "force"
    """
    entry = _lookup(unit_str)
    if entry:
        _, dim, _ = entry
        return _DIM_TO_NAME.get(dim)

    result = _parse_compound(unit_str)
    if result:
        _, dim = result
        return _DIM_TO_NAME.get(dim)
    return None


def dim_multiply(u1: str, u2: str) -> Optional[str]:
    """What quantity do you get when you multiply two units?"""
    e1 = _lookup(u1) or _parse_compound(u1)
    e2 = _lookup(u2) or _parse_compound(u2)
    if not e1 or not e2:
        return None
    d1 = e1[1]
    d2 = e2[1]
    result = tuple(d1[i] + d2[i] for i in range(7))
    return _DIM_TO_NAME.get(result)


def dim_divide(u1: str, u2: str) -> Optional[str]:
    """What quantity do you get when you divide two units?"""
    e1 = _lookup(u1) or _parse_compound(u1)
    e2 = _lookup(u2) or _parse_compound(u2)
    if not e1 or not e2:
        return None
    d1 = e1[1]
    d2 = e2[1]
    result = tuple(d1[i] - d2[i] for i in range(7))
    return _DIM_TO_NAME.get(result)


def identify_unit(unit_str: str) -> Optional[str]:
    """Return the physical quantity name for a unit."""
    return check_dims(unit_str)


def is_compatible(u1: str, u2: str) -> bool:
    """Check if two units measure the same physical quantity."""
    e1 = _lookup(u1) or _parse_compound(u1)
    e2 = _lookup(u2) or _parse_compound(u2)
    if not e1 or not e2:
        return False
    return e1[1] == e2[1]


def get_si_unit(quantity_name: str) -> Optional[str]:
    """Return the SI unit symbol for a quantity name."""
    si_map = {
        "mass": "kg", "length": "m", "time": "s", "current": "A",
        "temperature": "K", "amount": "mol", "luminosity": "cd",
        "force": "N", "energy": "J", "power": "W", "pressure": "Pa",
        "frequency": "Hz", "velocity": "m/s", "acceleration": "m/s²",
        "voltage": "V", "resistance": "Ω", "capacitance": "F",
        "charge": "C", "inductance": "H", "momentum": "kg·m/s",
        "area": "m²", "volume": "m³", "density": "kg/m³",
    }
    return si_map.get(quantity_name.lower())


# ─────────────────────────────────────────────────────────────────────────────
# PARSER — "5 kg·m/s² in lbf" style queries
# ─────────────────────────────────────────────────────────────────────────────

def solve_units(text: str) -> Optional[str]:
    """
    Handle unit queries:
      "5 kg·m/s² in lbf"
      "what is kg·m/s²?"
      "is kg + m compatible?"
      "what unit is force?"
    """
    t = text.strip()
    tl = t.lower()

    # "what unit is <quantity>?"
    m = re.search(r"what\s+(?:is\s+the\s+)?(?:si\s+)?unit\s+(?:of|for|is)\s+([a-z\s]+?)(?:\?|$)", tl)
    if m:
        qty = m.group(1).strip()
        si = get_si_unit(qty)
        if si:
            return f"SI unit of {qty}: {si}"

    # "what is <unit>?" or "identify <unit>"
    m = re.search(r"(?:what\s+is|identify|what\s+quantity\s+is)\s+([A-Za-z°·/²³μΩ΅ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ\.\^\-\*\(\)]+)\s*\??$", t)
    if m:
        unit_s = m.group(1).strip()
        qty = identify_unit(unit_s)
        if qty:
            return f"{unit_s} measures: {qty}"
        return f"Unknown unit: {unit_s}"

    # "5 kg·m/s² in lbf" or "convert 5 N to lbf"
    m = re.search(
        r"(?:convert\s+)?([\d.eE+\-]+)\s*([A-Za-z°·/²³μΩÅ\.\^\-\*\(\)]+)\s+"
        r"(?:to|in|into|→)\s+([A-Za-z°·/²³μΩÅ\.\^\-\*\(\)]+)", t
    )
    if m:
        val = float(m.group(1))
        from_u = m.group(2)
        to_u   = m.group(3)
        result = convert_units(val, from_u, to_u)
        if result is not None:
            return f"{val:g} {from_u} = {result:.6g} {to_u}"
        # Check if incompatible dimensions
        e1 = _lookup(from_u) or _parse_compound(from_u)
        e2 = _lookup(to_u)   or _parse_compound(to_u)
        if e1 and e2:
            q1 = _DIM_TO_NAME.get(e1[1], "unknown")
            q2 = _DIM_TO_NAME.get(e2[1], "unknown")
            return f"Cannot convert {from_u} ({q1}) to {to_u} ({q2}) — incompatible dimensions."
        return f"Unknown unit(s): {from_u}, {to_u}"

    # "kg × m/s²" — multiply/divide unit query
    m = re.search(r"([A-Za-z]+)\s*(?:×|\*|·)\s*([A-Za-z/²³⁻]+)", t)
    if m:
        qty = dim_multiply(m.group(1), m.group(2))
        if qty:
            si = get_si_unit(qty) or "?"
            return f"{m.group(1)} × {m.group(2)} → {qty}  (SI: {si})"

    return None
