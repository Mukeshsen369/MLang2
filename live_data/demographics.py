"""
MLang Phase 4 — Demographics & Economics
==========================================
Source: World Bank API (free, no API key)
URL: https://api.worldbank.org/v2/
"""

import re
from .client_v2 import fetch_data

_WB_URL = "https://api.worldbank.org/v2/"

# Country name → ISO 2-letter code
_COUNTRY_CODES = {
    "india": "IN", "china": "CN", "usa": "US", "united states": "US",
    "america": "US", "us": "US", "uk": "GB", "united kingdom": "GB",
    "britain": "GB", "england": "GB", "france": "FR", "germany": "DE",
    "japan": "JP", "brazil": "BR", "canada": "CA", "italy": "IT",
    "south korea": "KR", "korea": "KR", "australia": "AU", "spain": "ES",
    "mexico": "MX", "indonesia": "ID", "netherlands": "NL", "turkey": "TR",
    "saudi arabia": "SA", "switzerland": "CH", "pakistan": "PK",
    "nigeria": "NG", "south africa": "ZA", "egypt": "EG",
    "argentina": "AR", "russia": "RU", "sweden": "SE", "norway": "NO",
    "singapore": "SG", "world": "WORLD", "global": "WORLD", "earth": "WORLD",
    "the world": "WORLD", "everyone": "WORLD",
}


def _resolve_country(name: str) -> str:
    t = name.lower().strip()
    if t in _COUNTRY_CODES:
        return _COUNTRY_CODES[t]
    for k, v in _COUNTRY_CODES.items():
        if t in k or k in t:
            return v
    return name.upper()[:2]


def _get_wb_data() -> tuple:
    data, citation = fetch_data(
        endpoint_key="worldbank",
        url=_WB_URL + "country",
        ttl_type="population",
        source_name="World Bank",
        freshness="annual data",
    )
    return data, citation


def _fmt_pop(n: int) -> str:
    if n >= 1e9:
        return f"{n/1e9:.3f} billion"
    if n >= 1e6:
        return f"{n/1e6:,.1f} million"
    return f"{n:,}"


def _fmt_gdp(v: float) -> str:
    if v >= 1e12:
        return f"${v/1e12:.3f} trillion"
    if v >= 1e9:
        return f"${v/1e9:.1f} billion"
    return f"${v:,.0f}"


def population(country: str) -> str:
    code = _resolve_country(country)
    data, citation = _get_wb_data()
    if data is None:
        return f"[Offline] Population data unavailable for {country}."

    entry = data.get(code)
    if not entry:
        return f"Country not found: {country}. Try the full country name."

    name = entry["name"]
    pop  = entry["population"]
    year = entry["year"]

    result = (f"Population of {name}: {_fmt_pop(pop)}\n"
              f"  ({pop:,} people, {year} estimate)")
    return result + "\n" + citation.format()


def gdp(country: str) -> str:
    code = _resolve_country(country)
    data, citation = _get_wb_data()
    if data is None:
        return f"[Offline] GDP data unavailable for {country}."

    entry = data.get(code)
    if not entry:
        return f"Country not found: {country}."

    if code == "WORLD":
        return (f"World GDP: {_fmt_gdp(entry['gdp'])}\n"
                f"  (nominal, current USD, {entry['year']} estimate)"
                + "\n" + citation.format())

    name     = entry["name"]
    gdp_val  = entry["gdp"]
    gdp_pc   = entry["gdp_per_capita"]
    year     = entry["year"]

    result = (f"GDP of {name}: {_fmt_gdp(gdp_val)}\n"
              f"  Per capita:  ${gdp_pc:,}\n"
              f"  (nominal, current USD, {year})")
    return result + "\n" + citation.format()


def economic_indicator(country: str, indicator: str) -> str:
    code = _resolve_country(country)
    data, citation = _get_wb_data()
    if data is None:
        return f"[Offline] Economic data unavailable."

    entry = data.get(code)
    if not entry:
        return f"Country not found: {country}."

    name = entry["name"]
    year = entry["year"]
    ind  = indicator.lower()

    if "unemploy" in ind:
        val = entry.get("unemployment")
        if val is None:
            return f"Unemployment data unavailable for {name}."
        return (f"Unemployment rate — {name}: {val}%  ({year})"
                + "\n" + citation.format())

    if "inflation" in ind or "cpi" in ind:
        val = entry.get("inflation")
        if val is None:
            return f"Inflation data unavailable for {name}."
        return (f"Inflation rate — {name}: {val}%  ({year})"
                + "\n" + citation.format())

    if "gdp per capita" in ind:
        return gdp(country)

    return gdp(country)  # default to GDP


def country_summary(country: str) -> str:
    """Full economic summary for a country."""
    code = _resolve_country(country)
    data, citation = _get_wb_data()
    if data is None:
        return f"[Offline] Data unavailable for {country}."

    entry = data.get(code)
    if not entry:
        return f"Country not found: {country}."

    if code == "WORLD":
        return (f"World Economy ({entry['year']}):\n"
                f"  GDP:         {_fmt_gdp(entry['gdp'])}\n"
                f"  GDP/capita:  ${entry['gdp_per_capita']:,}\n"
                f"  Population:  {_fmt_pop(entry['population'])}"
                + "\n" + citation.format())

    name = entry["name"]
    lines = [f"{name} — Economic Summary ({entry['year']}):"]
    lines.append(f"  Population:   {_fmt_pop(entry['population'])}")
    lines.append(f"  GDP:          {_fmt_gdp(entry['gdp'])}")
    lines.append(f"  GDP/capita:   ${entry['gdp_per_capita']:,}")
    if "unemployment" in entry:
        lines.append(f"  Unemployment: {entry['unemployment']}%")
    if "inflation" in entry:
        lines.append(f"  Inflation:    {entry['inflation']}%")
    return "\n".join(lines) + "\n" + citation.format()
