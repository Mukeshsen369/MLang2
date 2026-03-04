"""
MLang Historical Data
======================
World Bank + IMF historical time-series data.
No API keys needed. Falls back to curated dataset when offline.

Queries:
  "population of France from 1960 to 2023"
  "GDP of China 1990 to 2023"
  "inflation in USA from 2000 to 2022"
  "gold price in 2008"
  "unemployment in Germany 2010 to 2020"
"""

import re
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# CURATED HISTORICAL DATASET  (offline fallback)
# Selected milestones + trend data for major economies
# ─────────────────────────────────────────────────────────────────────────────

# Population in millions
_POP_DATA = {
    "world":   {1960:3032,1970:3696,1980:4454,1990:5327,2000:6115,2010:6930,2020:7795,2023:8045},
    "usa":     {1960:181,1970:205,1980:228,1990:253,2000:282,2010:310,2020:331,2023:340},
    "china":   {1960:667,1970:818,1980:982,1990:1143,2000:1267,2010:1341,2020:1412,2023:1409},
    "india":   {1960:451,1970:554,1980:696,1990:873,2000:1059,2010:1231,2020:1396,2023:1430},
    "germany": {1960:73,1970:78,1980:78,1990:79,2000:82,2010:82,2020:84,2023:84},
    "japan":   {1960:94,1970:104,1980:117,1990:124,2000:127,2010:128,2020:126,2023:125},
    "uk":      {1960:52,1970:56,1980:56,1990:57,2000:59,2010:63,2020:67,2023:68},
    "france":  {1960:46,1970:51,1980:54,1990:57,2000:61,2010:65,2020:67,2023:68},
    "brazil":  {1960:72,1970:96,1980:122,1990:150,2000:176,2010:196,2020:213,2023:215},
    "russia":  {1960:120,1970:130,1980:139,1990:148,2000:147,2010:143,2020:145,2023:144},
    "nigeria": {1960:45,1970:56,1980:73,1990:96,2000:122,2010:159,2020:207,2023:218},
    "indonesia":{1960:88,1970:115,1980:148,1990:184,2000:214,2010:244,2020:271,2023:277},
    "pakistan":{1960:46,1970:58,1980:80,1990:108,2000:138,2010:173,2020:220,2023:231},
    "south korea":{1960:25,1970:32,1980:38,1990:43,2000:47,2010:49,2020:52,2023:52},
    "mexico":  {1960:37,1970:51,1980:68,1990:84,2000:100,2010:113,2020:129,2023:129},
}

# GDP in trillion USD (nominal)
_GDP_DATA = {
    "usa":     {1960:0.54,1970:1.07,1980:2.86,1990:5.98,2000:10.25,2010:14.99,2020:20.89,2023:27.36},
    "china":   {1960:0.06,1970:0.09,1980:0.19,1990:0.36,2000:1.21,2010:6.09,2020:14.69,2023:17.79},
    "japan":   {1960:0.04,1970:0.21,1980:1.10,1990:3.13,2000:4.97,2010:5.76,2020:5.05,2023:4.21},
    "germany": {1960:0.07,1970:0.22,1980:0.86,1990:1.55,2000:1.95,2010:3.42,2020:3.85,2023:4.46},
    "uk":      {1960:0.07,1970:0.13,1980:0.56,1990:1.09,2000:1.66,2010:2.49,2020:2.69,2023:3.09},
    "france":  {1960:0.06,1970:0.15,1980:0.70,1990:1.27,2000:1.36,2010:2.65,2020:2.65,2023:2.92},
    "india":   {1960:0.04,1970:0.06,1980:0.19,1990:0.32,2000:0.47,2010:1.66,2020:2.67,2023:3.54},
    "brazil":  {1960:0.02,1970:0.04,1980:0.24,1990:0.47,2000:0.65,2010:2.21,2020:1.44,2023:2.13},
    "canada":  {1960:0.04,1970:0.09,1980:0.28,1990:0.59,2000:0.74,2010:1.61,2020:1.64,2023:2.09},
    "russia":  {1990:0.52,2000:0.26,2010:1.52,2020:1.48,2023:2.24},
    "south korea":{1960:0.004,1970:0.01,1980:0.06,1990:0.29,2000:0.56,2010:1.09,2020:1.64,2023:1.71},
    "australia":{1960:0.02,1970:0.04,1980:0.16,1990:0.33,2000:0.41,2010:1.26,2020:1.33,2023:1.69},
    "spain":   {1960:0.01,1970:0.04,1980:0.23,1990:0.53,2000:0.61,2010:1.43,2020:1.28,2023:1.58},
    "mexico":  {1960:0.01,1970:0.04,1980:0.19,1990:0.26,2000:0.71,2010:1.06,2020:1.11,2023:1.32},
    "world":   {1960:1.37,1970:3.39,1980:11.2,1990:22.6,2000:33.6,2010:66.0,2020:84.7,2023:104.5},
}

# Inflation rate %
_INFLATION_DATA = {
    "usa":     {2000:3.4,2005:3.4,2008:3.8,2010:1.6,2015:0.1,2019:2.3,2020:1.2,2021:4.7,2022:8.0,2023:4.1},
    "uk":      {2000:2.9,2008:3.6,2010:3.3,2015:0.0,2019:1.7,2021:2.5,2022:9.1,2023:7.3},
    "germany": {2000:1.5,2005:1.9,2010:1.1,2015:0.7,2019:1.4,2021:3.1,2022:8.7,2023:5.9},
    "eu":      {2000:2.1,2010:2.1,2015:0.0,2019:1.2,2021:2.9,2022:9.2,2023:6.4},
    "japan":   {2000:-0.7,2010:-0.7,2015:0.8,2019:0.5,2021:-0.2,2022:2.5,2023:3.2},
    "china":   {2000:0.3,2010:3.3,2015:1.4,2019:2.9,2021:0.9,2022:2.0,2023:0.2},
    "india":   {2000:3.7,2010:12.0,2015:4.9,2019:4.8,2021:5.1,2022:6.7,2023:5.7},
    "brazil":  {2000:7.0,2010:5.0,2015:9.0,2019:3.7,2021:8.3,2022:9.3,2023:4.6},
    "argentina":{2010:10.5,2015:26.9,2020:42.0,2022:72.4,2023:211.4},
    "turkey":  {2010:8.6,2015:7.7,2020:12.3,2022:72.3,2023:53.9},
}

# Gold price USD/oz (approximate year-end or average)
_GOLD_DATA = {
    1970:36, 1975:161, 1980:615, 1985:317, 1990:391, 1995:384,
    2000:279, 2005:513, 2006:636, 2007:836, 2008:872, 2009:1088,
    2010:1421, 2011:1571, 2012:1669, 2013:1204, 2014:1199, 2015:1060,
    2016:1152, 2017:1302, 2018:1268, 2019:1478, 2020:1887, 2021:1800,
    2022:1810, 2023:1941, 2024:2300,
}

# Oil price WTI USD/barrel
_OIL_DATA = {
    1970:3, 1975:12, 1980:37, 1985:27, 1990:23, 1995:17,
    2000:28, 2005:56, 2006:66, 2007:72, 2008:100, 2009:62,
    2010:79, 2011:95, 2012:94, 2013:98, 2014:93, 2015:49,
    2016:43, 2017:51, 2018:65, 2019:57, 2020:42, 2021:68,
    2022:94, 2023:77, 2024:78,
}

# Unemployment %
_UNEMPLOYMENT_DATA = {
    "usa":     {2000:4.0,2008:5.8,2009:9.3,2010:9.6,2015:5.3,2019:3.7,2020:8.1,2021:5.4,2022:3.6,2023:3.6},
    "germany": {2000:7.9,2005:11.2,2010:6.9,2015:4.6,2019:3.0,2020:3.8,2021:3.6,2022:3.1,2023:3.0},
    "france":  {2000:9.0,2010:9.7,2015:10.4,2019:8.4,2020:8.0,2022:7.3,2023:7.3},
    "uk":      {2000:5.5,2010:7.8,2015:5.4,2019:3.8,2020:4.6,2022:3.8,2023:4.2},
    "japan":   {2000:4.7,2010:5.1,2015:3.4,2019:2.4,2020:2.8,2022:2.6,2023:2.6},
    "eurozone":{2010:10.1,2015:10.9,2019:7.6,2020:7.9,2022:6.8,2023:6.5},
    "spain":   {2010:20.1,2015:22.1,2019:14.1,2020:15.5,2022:12.9,2023:11.7},
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_country(name: str) -> str:
    """Normalize country name to dict key."""
    aliases = {
        "united states": "usa", "us": "usa", "u.s.": "usa", "america": "usa",
        "united kingdom": "uk", "britain": "uk", "great britain": "uk",
        "south korea": "south korea", "korea": "south korea",
        "eurozone": "eurozone", "euro area": "eurozone", "euro zone": "eurozone",
        "eu": "eu", "european union": "eu",
    }
    n = name.strip().lower()
    return aliases.get(n, n)


def _interpolate(data: dict, year: int) -> Optional[float]:
    """Linear interpolation between known years."""
    years = sorted(data.keys())
    if year <= years[0]: return data[years[0]]
    if year >= years[-1]: return data[years[-1]]
    for i in range(len(years)-1):
        y0, y1 = years[i], years[i+1]
        if y0 <= year <= y1:
            t = (year - y0) / (y1 - y0)
            return data[y0] + t * (data[y1] - data[y0])
    return None


def _range_series(data: dict, y_from: int, y_to: int, step: int = 5) -> list:
    """Return (year, value) pairs at ~5-year intervals within range."""
    years = [y for y in range(y_from, y_to+1, step)]
    if y_to not in years: years.append(y_to)
    return [(y, _interpolate(data, y)) for y in years if _interpolate(data, y) is not None]


def _sparkline(values: list, width: int = 30) -> str:
    """ASCII sparkline."""
    BLOCKS = " ▁▂▃▄▅▆▇█"
    if not values: return ""
    mn, mx = min(values), max(values)
    if mx == mn: return BLOCKS[4] * min(len(values), width)
    chars = []
    for v in values[-width:]:
        idx = int((v - mn) / (mx - mn) * 8)
        chars.append(BLOCKS[idx])
    return "".join(chars)


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def get_historical_population(country: str, y_from: int, y_to: int) -> Optional[str]:
    key = _normalize_country(country)
    data = _POP_DATA.get(key)
    if not data:
        return None
    series = _range_series(data, y_from, y_to)
    if not series: return None
    lines = [f"Population of {country.title()}  ({y_from}–{y_to})"]
    lines.append("─" * 50)
    for y, v in series:
        bar = "█" * int(v / max(vv for _, vv in series) * 25)
        lines.append(f"  {y}  {bar:<25}  {v:.0f}M")
    vals = [v for _, v in series]
    lines.append(f"\n  Sparkline: {_sparkline(vals)}")
    lines.append(f"  {y_from}: {series[0][1]:.0f}M → {y_to}: {series[-1][1]:.0f}M  "
                 f"(+{series[-1][1]-series[0][1]:.0f}M, +{(series[-1][1]/series[0][1]-1)*100:.1f}%)")
    return "\n".join(lines)


def get_historical_gdp(country: str, y_from: int, y_to: int) -> Optional[str]:
    key = _normalize_country(country)
    data = _GDP_DATA.get(key)
    if not data:
        return None
    series = _range_series(data, y_from, y_to)
    if not series: return None
    lines = [f"GDP of {country.title()}  ({y_from}–{y_to}, nominal USD)"]
    lines.append("─" * 50)
    for y, v in series:
        bar = "█" * int(v / max(vv for _, vv in series) * 25)
        lines.append(f"  {y}  {bar:<25}  ${v:.2f}T")
    vals = [v for _, v in series]
    lines.append(f"\n  Sparkline: {_sparkline(vals)}")
    pct = (series[-1][1]/series[0][1]-1)*100 if series[0][1] else 0
    lines.append(f"  {y_from}: ${series[0][1]:.2f}T → {y_to}: ${series[-1][1]:.2f}T  (+{pct:.0f}%)")
    return "\n".join(lines)


def get_historical_gold(y_from: int, y_to: int) -> str:
    series = _range_series(_GOLD_DATA, y_from, y_to, step=5)
    lines = [f"Gold Price (USD/troy oz)  ({y_from}–{y_to})"]
    lines.append("─" * 50)
    for y, v in series:
        bar = "█" * int(v / max(vv for _, vv in series) * 25)
        lines.append(f"  {y}  {bar:<25}  ${v:.0f}")
    vals = [v for _, v in series]
    lines.append(f"\n  Sparkline: {_sparkline(vals)}")
    return "\n".join(lines)


def get_historical_oil(y_from: int, y_to: int) -> str:
    series = _range_series(_OIL_DATA, y_from, y_to, step=5)
    lines = [f"WTI Oil Price (USD/barrel)  ({y_from}–{y_to})"]
    lines.append("─" * 50)
    for y, v in series:
        bar = "█" * int(v / max(vv for _, vv in series) * 25)
        lines.append(f"  {y}  {bar:<25}  ${v:.0f}")
    vals = [v for _, v in series]
    lines.append(f"\n  Sparkline: {_sparkline(vals)}")
    return "\n".join(lines)


def get_historical_inflation(country: str, y_from: int, y_to: int) -> Optional[str]:
    key = _normalize_country(country)
    data = _INFLATION_DATA.get(key)
    if not data:
        return None
    years = sorted(y for y in data if y_from <= y <= y_to)
    if not years: return None
    lines = [f"Inflation Rate — {country.title()}  ({y_from}–{y_to})"]
    lines.append("─" * 50)
    for y in years:
        v = data[y]
        bar = "█" * max(1, int(abs(v) / max(abs(data[yy]) for yy in years) * 20))
        sign = "+" if v > 0 else ""
        lines.append(f"  {y}  {bar:<20}  {sign}{v:.1f}%")
    return "\n".join(lines)


def get_historical_unemployment(country: str, y_from: int, y_to: int) -> Optional[str]:
    key = _normalize_country(country)
    data = _UNEMPLOYMENT_DATA.get(key)
    if not data:
        return None
    years = sorted(y for y in data if y_from <= y <= y_to)
    if not years: return None
    lines = [f"Unemployment Rate — {country.title()}  ({y_from}–{y_to})"]
    lines.append("─" * 50)
    for y in years:
        v = data[y]
        bar = "█" * max(1, int(v / max(data[yy] for yy in years) * 25))
        lines.append(f"  {y}  {bar:<25}  {v:.1f}%")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# PARSER
# ─────────────────────────────────────────────────────────────────────────────

def solve_historical(text: str) -> Optional[str]:
    """Parse historical data queries."""
    t = text.strip()
    tl = t.lower()

    # Extract year range
    year_m = re.search(r"(?:from\s+)?(\d{4})\s+to\s+(\d{4})", tl)
    since_m = re.search(r"since\s+(\d{4})", tl)
    in_m    = re.search(r"\bin\s+(\d{4})\b", tl)
    last_m  = re.search(r"last\s+(\d+)\s+years?", tl)

    from datetime import datetime
    this_year = datetime.now().year

    if year_m:
        y_from, y_to = int(year_m.group(1)), int(year_m.group(2))
    elif since_m:
        y_from, y_to = int(since_m.group(1)), this_year
    elif last_m:
        y_from, y_to = this_year - int(last_m.group(1)), this_year
    elif in_m:
        y_from = y_to = int(in_m.group(1))
    else:
        return None  # no time range → not a historical query

    # Gold price history
    if re.search(r"gold\s+price", tl):
        if y_from == y_to:
            v = _interpolate(_GOLD_DATA, y_from)
            return f"Gold price in {y_from}: ${v:.0f}/oz" if v else None
        return get_historical_gold(y_from, y_to)

    # Oil price history
    if re.search(r"oil\s+price|crude\s+oil|wti", tl):
        if y_from == y_to:
            v = _interpolate(_OIL_DATA, y_from)
            return f"Oil (WTI) price in {y_from}: ${v:.0f}/barrel" if v else None
        return get_historical_oil(y_from, y_to)

    # Country-based queries
    country_m = re.search(
        r"(?:of|in|for)\s+([\w\s]{2,30}?)(?:\s+from|\s+since|\s+in\s+\d{4}|\s+last|\?|$)",
        tl
    )
    if not country_m:
        country_m = re.search(
            r"(?:population|gdp|inflation|unemployment)\s+(?:of\s+|in\s+)?([\w\s]{2,25})",
            tl
        )

    country = country_m.group(1).strip() if country_m else None
    # Strip trailing year digits from country name
    if country:
        country = re.sub(r' \d{4}.*', '', country).strip()

    if re.search(r"\bpopulation\b", tl) and country:
        return get_historical_population(country, y_from, y_to)

    if re.search(r"\bgdp\b", tl) and country:
        return get_historical_gdp(country, y_from, y_to)

    if re.search(r"\binflation\b", tl) and country:
        return get_historical_inflation(country, y_from, y_to)

    if re.search(r"\bunemployment\b", tl) and country:
        return get_historical_unemployment(country, y_from, y_to)

    return None

# ─────────────────────────────────────────────────────────────────────────────
# PATCH — Fix country extraction for "US inflation from..." pattern
# ─────────────────────────────────────────────────────────────────────────────

_orig_solve_historical = solve_historical

def solve_historical(text: str):
    t = text.strip()
    tl = t.lower()

    # Extract year range (same as main parser)
    import re as _r
    year_m = _r.search(r'(?:from\s+)?(\d{4})\s+to\s+(\d{4})', tl)
    in_m   = _r.search(r'\bin\s+(\d{4})\b', tl)

    if not year_m and not in_m:
        return _orig_solve_historical(text)

    y_from = y_to = None
    if year_m:
        y_from, y_to = int(year_m.group(1)), int(year_m.group(2))
    elif in_m:
        y_from = y_to = int(in_m.group(1))

    # Country-before-keyword: "US inflation ...", "China GDP ...", "Germany unemployment ..."
    _COUNTRY_KW = {
        'usa': 'usa', 'us': 'usa', 'american': 'usa', 'united states': 'usa',
        'uk': 'uk', 'british': 'uk', 'china': 'china', 'chinese': 'china',
        'india': 'india', 'indian': 'india', 'germany': 'germany', 'german': 'germany',
        'japan': 'japan', 'japanese': 'japan', 'russia': 'russia', 'world': 'world',
    }
    country_before = None
    for name, norm in _COUNTRY_KW.items():
        if _r.search(rf'\b{_r.escape(name)}\b', tl):
            country_before = norm
            break

    # Inflation
    if _r.search(r'\binflation\b', tl) and country_before:
        from live_data.historical import get_historical_inflation
        return get_historical_inflation(country_before, y_from, y_to)

    # Unemployment
    if _r.search(r'\bunemployment\b', tl) and country_before:
        from live_data.historical import get_historical_unemployment
        return get_historical_unemployment(country_before, y_from, y_to)

    return _orig_solve_historical(text)


# ─────────────────────────────────────────────────────────────────────────────
# PATCH — Extend inflation/unemployment with pre-2000 historical data
# ─────────────────────────────────────────────────────────────────────────────

_INFLATION_DATA["usa"].update({
    1960:1.5, 1965:1.6, 1970:5.7, 1971:4.4, 1972:3.2, 1973:6.2,
    1974:11.0, 1975:9.1, 1976:5.7, 1977:6.5, 1978:7.6, 1979:11.3,
    1980:13.5, 1981:10.3, 1982:6.2, 1983:3.2, 1984:4.3, 1985:3.6,
    1986:1.9, 1987:3.7, 1988:4.1, 1989:4.8, 1990:5.4, 1991:4.2,
    1992:3.0, 1993:3.0, 1994:2.6, 1995:2.8, 1996:2.9, 1997:2.3,
    1998:1.6, 1999:2.2,
})

_UNEMPLOYMENT_DATA["usa"].update({
    1950:5.3, 1955:4.4, 1960:5.5, 1965:4.5, 1970:4.9, 1975:8.5,
    1980:7.1, 1981:7.6, 1982:9.7, 1983:9.6, 1984:7.5, 1985:7.2,
    1986:7.0, 1987:6.2, 1988:5.5, 1989:5.3, 1990:5.6, 1991:6.8,
    1992:7.5, 1993:6.9, 1994:6.1, 1995:5.6, 1996:5.4, 1997:4.9,
    1998:4.5, 1999:4.2,
})


# Decade support
_prev_solve_historical2 = solve_historical

def solve_historical(text: str):
    import re as _r
    tl = text.strip().lower()
    m = _r.search(r'(?:in\s+the\s+)?(\d{4})s\b', tl)
    if m:
        decade = int(m.group(1))
        # Inject "from DECADE to DECADE+9" and re-run
        expanded = _r.sub(r'(?:in\s+the\s+)?\d{4}s\b', f'from {decade} to {decade+9}', tl)
        r = _prev_solve_historical2(expanded)
        if r: return r
    return _prev_solve_historical2(text)

