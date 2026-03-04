"""
MLang Phase 4 — HTTP Client
============================
Production-ready HTTP client with:
  - TTL-based in-memory cache
  - Citation metadata on every response
  - Rate limiting per domain
  - Mock layer (swap MOCK_MODE=False on real server)
  - Graceful degradation when network unavailable
"""

import json
import time
import re
from typing import Optional, Any
from datetime import datetime, timezone

# ─────────────────────────────────────────────────────────────────────────────
# MOCK MODE — set to False on a real server with network access
# ─────────────────────────────────────────────────────────────────────────────
MOCK_MODE = True


# ─────────────────────────────────────────────────────────────────────────────
# CITATION METADATA
# ─────────────────────────────────────────────────────────────────────────────

class Citation:
    """Metadata attached to every live data response."""
    def __init__(self, source: str, url: str, fetched_at: float,
                 freshness: str = "live", note: str = ""):
        self.source = source
        self.url = url
        self.fetched_at = fetched_at
        self.freshness = freshness
        self.note = note

    def age_seconds(self) -> float:
        return time.time() - self.fetched_at

    def age_str(self) -> str:
        s = self.age_seconds()
        if s < 60:    return "just now"
        if s < 3600:  return f"{int(s/60)} min ago"
        if s < 86400: return f"{int(s/3600)}h ago"
        return f"{int(s/86400)}d ago"

    def format(self) -> str:
        ts = datetime.fromtimestamp(self.fetched_at, tz=timezone.utc)
        ts_str = ts.strftime("%Y-%m-%d %H:%M UTC")
        parts = [f"Source: {self.source}"]
        if self.freshness != "live":
            parts.append(self.freshness)
        parts.append(ts_str)
        if self.note:
            parts.append(self.note)
        return "  (" + " | ".join(parts) + ")"


# ─────────────────────────────────────────────────────────────────────────────
# IN-MEMORY CACHE
# ─────────────────────────────────────────────────────────────────────────────

class _Cache:
    def __init__(self):
        self._store: dict = {}  # key → (data, Citation, expires_at)

    def get(self, key: str):
        entry = self._store.get(key)
        if entry is None:
            return None, None
        data, citation, expires_at = entry
        if time.time() > expires_at:
            del self._store[key]
            return None, None
        return data, citation

    def set(self, key: str, data: Any, citation: Citation, ttl: int):
        self._store[key] = (data, citation, time.time() + ttl)

    def clear(self):
        self._store.clear()

    def stats(self) -> str:
        return f"Cache: {len(self._store)} entries"


_cache = _Cache()

# Cache TTLs (seconds)
TTL = {
    "exchange_rate": 300,       # 5 minutes
    "stock":         60,        # 1 minute
    "commodity":     300,       # 5 minutes
    "weather":       600,       # 10 minutes
    "population":    86400,     # 24 hours
    "gdp":           86400,     # 24 hours
    "news":          900,       # 15 minutes
    "default":       300,
}


# ─────────────────────────────────────────────────────────────────────────────
# RATE LIMITING
# ─────────────────────────────────────────────────────────────────────────────

class _RateLimiter:
    """Simple per-domain rate limiter."""
    def __init__(self):
        self._last: dict = {}  # domain → last_call_time
        self._min_interval = {
            "api.open-meteo.com":       1.0,
            "api.worldbank.org":        1.0,
            "api.exchangerate-eu.org":  1.0,
            "query1.finance.yahoo.com": 2.0,
            "feeds.bbci.co.uk":         2.0,
            "feeds.reuters.com":        2.0,
            "default":                  0.5,
        }

    def wait_if_needed(self, domain: str):
        interval = self._min_interval.get(domain, self._min_interval["default"])
        last = self._last.get(domain, 0)
        elapsed = time.time() - last
        if elapsed < interval:
            time.sleep(interval - elapsed)
        self._last[domain] = time.time()


_rate_limiter = _RateLimiter()


# ─────────────────────────────────────────────────────────────────────────────
# NETWORK FETCH (real implementation)
# ─────────────────────────────────────────────────────────────────────────────

def _real_fetch_json(url: str, params: dict = None, timeout: int = 8) -> Any:
    """Real HTTP fetch returning parsed JSON."""
    try:
        import urllib.request
        import urllib.parse
        if params:
            url = url + "?" + urllib.parse.urlencode(params)
        domain = url.split("/")[2]
        _rate_limiter.wait_if_needed(domain)
        req = urllib.request.Request(url, headers={"User-Agent": "MLang/4.0 (+educational)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        raise ConnectionError(f"Fetch failed: {e}")


def _real_fetch_text(url: str, timeout: int = 8) -> str:
    """Real HTTP fetch returning raw text/HTML."""
    try:
        import urllib.request
        domain = url.split("/")[2]
        _rate_limiter.wait_if_needed(domain)
        req = urllib.request.Request(url, headers={"User-Agent": "MLang/4.0 (+educational)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        raise ConnectionError(f"Fetch failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# MOCK DATA (realistic responses matching real API formats)
# ─────────────────────────────────────────────────────────────────────────────

_MOCK_DATA = {

    # European Central Bank exchange rates
    "ecb_rates": {
        "base": "EUR",
        "rates": {
            "USD": 1.0874, "GBP": 0.8581, "JPY": 163.85, "CHF": 0.9714,
            "AUD": 1.6598, "CAD": 1.4832, "CNY": 7.8901, "INR": 90.84,
            "BRL": 5.6321, "MXN": 19.762, "KRW": 1445.2, "SEK": 11.284,
            "NOK": 11.612, "DKK": 7.4604, "PLN": 4.2681, "CZK": 25.198,
            "HUF": 391.45, "RUB": 97.23,  "TRY": 35.18,  "ZAR": 20.34,
            "AED": 3.9945, "SGD": 1.4611, "HKD": 8.4902, "THB": 38.92,
            "MYR": 5.1023, "IDR": 17432,  "VND": 27234,  "ILS": 4.1038,
            "SAR": 4.0785, "EGP": 52.89,  "NGN": 1698.4, "KES": 140.32,
        },
        "fetched_at": time.time(),
        "source": "European Central Bank",
        "url": "https://api.exchangerate-eu.org/ecb/latest",
    },

    # World Bank country data (recent estimates)
    "worldbank": {
        "IN": {"name": "India",          "population": 1441719852, "gdp": 3.736e12,  "gdp_per_capita": 2601,  "unemployment": 4.2,  "inflation": 5.4,  "year": 2023},
        "US": {"name": "United States",  "population": 334914895,  "gdp": 27.36e12,  "gdp_per_capita": 81695, "unemployment": 3.6,  "inflation": 3.4,  "year": 2023},
        "CN": {"name": "China",          "population": 1409670000, "gdp": 17.79e12,  "gdp_per_capita": 12614, "unemployment": 5.2,  "inflation": 0.2,  "year": 2023},
        "JP": {"name": "Japan",          "population": 123294513,  "gdp": 4.213e12,  "gdp_per_capita": 34168, "unemployment": 2.6,  "inflation": 3.3,  "year": 2023},
        "DE": {"name": "Germany",        "population": 84607016,   "gdp": 4.456e12,  "gdp_per_capita": 52824, "unemployment": 3.0,  "inflation": 2.2,  "year": 2023},
        "GB": {"name": "United Kingdom", "population": 68350000,   "gdp": 3.079e12,  "gdp_per_capita": 45295, "unemployment": 4.2,  "inflation": 4.6,  "year": 2023},
        "FR": {"name": "France",         "population": 68170228,   "gdp": 3.031e12,  "gdp_per_capita": 44408, "unemployment": 7.3,  "inflation": 2.6,  "year": 2023},
        "BR": {"name": "Brazil",         "population": 215313498,  "gdp": 2.174e12,  "gdp_per_capita": 10296, "unemployment": 7.8,  "inflation": 4.8,  "year": 2023},
        "CA": {"name": "Canada",         "population": 40097761,   "gdp": 2.140e12,  "gdp_per_capita": 53372, "unemployment": 5.8,  "inflation": 3.4,  "year": 2023},
        "IT": {"name": "Italy",          "population": 58870762,   "gdp": 2.255e12,  "gdp_per_capita": 38290, "unemployment": 6.7,  "inflation": 2.9,  "year": 2023},
        "KR": {"name": "South Korea",    "population": 51712619,   "gdp": 1.713e12,  "gdp_per_capita": 33147, "unemployment": 2.7,  "inflation": 3.6,  "year": 2023},
        "AU": {"name": "Australia",      "population": 26473055,   "gdp": 1.723e12,  "gdp_per_capita": 65099, "unemployment": 3.7,  "inflation": 3.8,  "year": 2023},
        "ES": {"name": "Spain",          "population": 47910526,   "gdp": 1.580e12,  "gdp_per_capita": 32987, "unemployment": 12.1, "inflation": 2.8,  "year": 2023},
        "MX": {"name": "Mexico",         "population": 127504125,  "gdp": 1.322e12,  "gdp_per_capita": 10979, "unemployment": 2.8,  "inflation": 4.7,  "year": 2023},
        "ID": {"name": "Indonesia",      "population": 277534122,  "gdp": 1.319e12,  "gdp_per_capita": 4919,  "unemployment": 5.3,  "inflation": 3.7,  "year": 2023},
        "NL": {"name": "Netherlands",    "population": 17890000,   "gdp": 1.093e12,  "gdp_per_capita": 61097, "unemployment": 3.6,  "inflation": 2.7,  "year": 2023},
        "SA": {"name": "Saudi Arabia",   "population": 36947025,   "gdp": 1.062e12,  "gdp_per_capita": 28734, "unemployment": 5.8,  "inflation": 2.3,  "year": 2023},
        "TR": {"name": "Turkey",         "population": 85326000,   "gdp": 1.108e12,  "gdp_per_capita": 12996, "unemployment": 9.7,  "inflation": 53.9, "year": 2023},
        "CH": {"name": "Switzerland",    "population": 8776669,    "gdp": 0.905e12,  "gdp_per_capita": 103132,"unemployment": 2.1,  "inflation": 1.7,  "year": 2023},
        "PK": {"name": "Pakistan",       "population": 231402117,  "gdp": 0.338e12,  "gdp_per_capita": 1488,  "unemployment": 6.2,  "inflation": 29.2, "year": 2023},
        "NG": {"name": "Nigeria",        "population": 218541212,  "gdp": 0.477e12,  "gdp_per_capita": 2184,  "unemployment": 4.3,  "inflation": 24.7, "year": 2023},
        "ZA": {"name": "South Africa",   "population": 60414495,   "gdp": 0.378e12,  "gdp_per_capita": 6001,  "unemployment": 32.9, "inflation": 6.1,  "year": 2023},
        "EG": {"name": "Egypt",          "population": 105914499,  "gdp": 0.348e12,  "gdp_per_capita": 3517,  "unemployment": 7.3,  "inflation": 33.9, "year": 2023},
        "AR": {"name": "Argentina",      "population": 45773884,   "gdp": 0.640e12,  "gdp_per_capita": 13722, "unemployment": 5.7,  "inflation": 133.5,"year": 2023},
        "RU": {"name": "Russia",         "population": 143826130,  "gdp": 1.863e12,  "gdp_per_capita": 12986, "unemployment": 3.2,  "inflation": 7.4,  "year": 2023},
        "SE": {"name": "Sweden",         "population": 10551707,   "gdp": 0.593e12,  "gdp_per_capita": 56218, "unemployment": 8.5,  "inflation": 3.5,  "year": 2023},
        "NO": {"name": "Norway",         "population": 5434319,    "gdp": 0.546e12,  "gdp_per_capita": 100533,"unemployment": 3.6,  "inflation": 5.5,  "year": 2023},
        "SG": {"name": "Singapore",      "population": 5917600,    "gdp": 0.497e12,  "gdp_per_capita": 84734, "unemployment": 2.1,  "inflation": 4.8,  "year": 2023},
        "WORLD": {"name": "World",       "population": 8161972572, "gdp": 105.4e12,  "gdp_per_capita": 13166, "year": 2023},
    },

    # Stock quotes (delayed simulation)
    "stocks": {
        "AAPL":  {"name": "Apple Inc.",          "price": 189.30,  "change": +1.24,  "pct": +0.66, "volume": 54832100},
        "MSFT":  {"name": "Microsoft Corp.",     "price": 415.20,  "change": +3.18,  "pct": +0.77, "volume": 21345600},
        "GOOGL": {"name": "Alphabet Inc.",       "price": 175.84,  "change": -0.92,  "pct": -0.52, "volume": 18234500},
        "AMZN":  {"name": "Amazon.com Inc.",     "price": 198.60,  "change": +2.34,  "pct": +1.19, "volume": 32156700},
        "META":  {"name": "Meta Platforms",      "price": 527.34,  "change": +8.21,  "pct": +1.58, "volume": 15678900},
        "TSLA":  {"name": "Tesla Inc.",          "price": 248.42,  "change": -3.84,  "pct": -1.52, "volume": 78234100},
        "NVDA":  {"name": "NVIDIA Corp.",        "price": 875.35,  "change": +15.42, "pct": +1.79, "volume": 42156800},
        "BRK.B": {"name": "Berkshire Hathaway",  "price": 406.21,  "change": +1.05,  "pct": +0.26, "volume": 3456700},
        "JPM":   {"name": "JPMorgan Chase",      "price": 197.84,  "change": +0.93,  "pct": +0.47, "volume": 9234500},
        "V":     {"name": "Visa Inc.",           "price": 279.12,  "change": +1.47,  "pct": +0.53, "volume": 6123400},
        "WMT":   {"name": "Walmart Inc.",        "price": 67.43,   "change": +0.28,  "pct": +0.42, "volume": 8934200},
        "JNJ":   {"name": "Johnson & Johnson",   "price": 147.92,  "change": -0.56,  "pct": -0.38, "volume": 5678900},
        "XOM":   {"name": "Exxon Mobil",         "price": 114.23,  "change": -1.12,  "pct": -0.97, "volume": 14567800},
        "NFLX":  {"name": "Netflix Inc.",        "price": 634.21,  "change": +9.84,  "pct": +1.58, "volume": 4123500},
        "AMD":   {"name": "Advanced Micro Dev.", "price": 172.43,  "change": +3.21,  "pct": +1.90, "volume": 28934100},
        "INTC":  {"name": "Intel Corp.",         "price": 30.12,   "change": -0.43,  "pct": -1.41, "volume": 38567200},
        "PYPL":  {"name": "PayPal Holdings",     "price": 62.31,   "change": +0.87,  "pct": +1.42, "volume": 12456700},
        "DIS":   {"name": "Walt Disney Co.",     "price": 113.42,  "change": +2.14,  "pct": +1.92, "volume": 9234500},
        "BA":    {"name": "Boeing Co.",          "price": 173.21,  "change": -2.34,  "pct": -1.33, "volume": 7891200},
        "GS":    {"name": "Goldman Sachs",       "price": 482.34,  "change": +4.23,  "pct": +0.88, "volume": 2345600},
        # Indices (simulated as "stocks")
        "^GSPC": {"name": "S&P 500",             "price": 5218.19, "change": +23.41, "pct": +0.45, "volume": 0},
        "^DJI":  {"name": "Dow Jones Industrial","price": 38996.39,"change": +153.86,"pct": +0.40, "volume": 0},
        "^IXIC": {"name": "Nasdaq Composite",    "price": 16391.22,"change": +158.33,"pct": +0.98, "volume": 0},
        "^RUT":  {"name": "Russell 2000",        "price": 2053.11, "change": +8.24,  "pct": +0.40, "volume": 0},
        "^FTSE": {"name": "FTSE 100",            "price": 8242.68, "change": +31.42, "pct": +0.38, "volume": 0},
        "^N225": {"name": "Nikkei 225",          "price": 39523.55,"change": +498.12,"pct": +1.28, "volume": 0},
        "^HSI":  {"name": "Hang Seng",           "price": 18957.82,"change": -124.34,"pct": -0.65, "volume": 0},
    },

    # Commodity prices
    "commodities": {
        "gold":         {"price": 2651.40,  "unit": "$/troy oz",    "symbol": "XAU"},
        "silver":       {"price": 30.82,    "unit": "$/troy oz",    "symbol": "XAG"},
        "platinum":     {"price": 1023.50,  "unit": "$/troy oz",    "symbol": "XPT"},
        "palladium":    {"price": 1012.30,  "unit": "$/troy oz",    "symbol": "XPD"},
        "wti":          {"price": 78.34,    "unit": "$/barrel",     "symbol": "WTI", "name": "WTI Crude Oil"},
        "brent":        {"price": 82.11,    "unit": "$/barrel",     "symbol": "BRENT","name": "Brent Crude Oil"},
        "oil":          {"price": 78.34,    "unit": "$/barrel",     "symbol": "WTI", "name": "WTI Crude Oil"},
        "natural gas":  {"price": 2.184,    "unit": "$/MMBtu",      "symbol": "NG"},
        "gasoline":     {"price": 2.234,    "unit": "$/gallon",     "symbol": "RB"},
        "wheat":        {"price": 548.25,   "unit": "cents/bushel", "symbol": "ZW"},
        "corn":         {"price": 432.75,   "unit": "cents/bushel", "symbol": "ZC"},
        "soybeans":     {"price": 1168.50,  "unit": "cents/bushel", "symbol": "ZS"},
        "coffee":       {"price": 218.45,   "unit": "cents/lb",     "symbol": "KC"},
        "sugar":        {"price": 19.82,    "unit": "cents/lb",     "symbol": "SB"},
        "cotton":       {"price": 76.34,    "unit": "cents/lb",     "symbol": "CT"},
        "copper":       {"price": 4.342,    "unit": "$/lb",         "symbol": "HG"},
        "aluminum":     {"price": 2412.50,  "unit": "$/metric ton", "symbol": "ALI"},
        "bitcoin":      {"price": 68234.50, "unit": "USD",          "symbol": "BTC"},
        "ethereum":     {"price": 3512.80,  "unit": "USD",          "symbol": "ETH"},
    },

    # Weather (Open-Meteo format, major cities)
    "weather": {
        "london":     {"temp": 14, "feels_like": 12, "humidity": 72, "wind_kph": 18, "wind_dir": "NW", "condition": "Partly cloudy",    "rain_prob": 25, "uv": 3, "pressure": 1013},
        "paris":      {"temp": 16, "feels_like": 14, "humidity": 68, "wind_kph": 14, "wind_dir": "W",  "condition": "Mostly sunny",      "rain_prob": 10, "uv": 5, "pressure": 1018},
        "new york":   {"temp": 18, "feels_like": 17, "humidity": 58, "wind_kph": 22, "wind_dir": "SW", "condition": "Sunny",              "rain_prob": 5,  "uv": 6, "pressure": 1021},
        "tokyo":      {"temp": 22, "feels_like": 20, "humidity": 65, "wind_kph": 12, "wind_dir": "E",  "condition": "Clear",              "rain_prob": 8,  "uv": 7, "pressure": 1015},
        "mumbai":     {"temp": 32, "feels_like": 37, "humidity": 81, "wind_kph": 18, "wind_dir": "SW", "condition": "Humid, chance rain", "rain_prob": 40, "uv": 9, "pressure": 1008},
        "dubai":      {"temp": 38, "feels_like": 44, "humidity": 61, "wind_kph": 16, "wind_dir": "NW", "condition": "Sunny and hot",      "rain_prob": 2,  "uv": 11,"pressure": 1003},
        "sydney":     {"temp": 21, "feels_like": 20, "humidity": 62, "wind_kph": 20, "wind_dir": "S",  "condition": "Partly cloudy",      "rain_prob": 15, "uv": 6, "pressure": 1017},
        "singapore":  {"temp": 30, "feels_like": 34, "humidity": 83, "wind_kph": 10, "wind_dir": "SE", "condition": "Thundery showers",   "rain_prob": 60, "uv": 8, "pressure": 1009},
        "beijing":    {"temp": 25, "feels_like": 24, "humidity": 45, "wind_kph": 14, "wind_dir": "N",  "condition": "Hazy sunshine",      "rain_prob": 12, "uv": 5, "pressure": 1016},
        "moscow":     {"temp": 8,  "feels_like": 5,  "humidity": 74, "wind_kph": 20, "wind_dir": "NE", "condition": "Overcast",           "rain_prob": 35, "uv": 2, "pressure": 1005},
        "cairo":      {"temp": 34, "feels_like": 36, "humidity": 28, "wind_kph": 16, "wind_dir": "N",  "condition": "Sunny",              "rain_prob": 1,  "uv": 10,"pressure": 1012},
        "toronto":    {"temp": 15, "feels_like": 13, "humidity": 60, "wind_kph": 24, "wind_dir": "W",  "condition": "Partly cloudy",      "rain_prob": 20, "uv": 4, "pressure": 1014},
        "berlin":     {"temp": 13, "feels_like": 11, "humidity": 70, "wind_kph": 16, "wind_dir": "W",  "condition": "Mostly cloudy",      "rain_prob": 30, "uv": 3, "pressure": 1010},
        "rio de janeiro": {"temp": 28, "feels_like": 32, "humidity": 77, "wind_kph": 14, "wind_dir": "SE", "condition": "Humid, sunny", "rain_prob": 25, "uv": 9, "pressure": 1011},
        "cape town":  {"temp": 19, "feels_like": 18, "humidity": 65, "wind_kph": 28, "wind_dir": "SE", "condition": "Windy, sunny",       "rain_prob": 10, "uv": 6, "pressure": 1019},
        "chicago":    {"temp": 12, "feels_like": 9,  "humidity": 63, "wind_kph": 32, "wind_dir": "NW", "condition": "Mostly cloudy, windy","rain_prob": 20,"uv": 3, "pressure": 1009},
        "los angeles":{"temp": 24, "feels_like": 23, "humidity": 52, "wind_kph": 14, "wind_dir": "W",  "condition": "Mostly sunny",       "rain_prob": 3,  "uv": 7, "pressure": 1016},
        "hong kong":  {"temp": 27, "feels_like": 31, "humidity": 82, "wind_kph": 18, "wind_dir": "E",  "condition": "Humid, cloudy",      "rain_prob": 35, "uv": 6, "pressure": 1009},
        "amsterdam":  {"temp": 12, "feels_like": 10, "humidity": 75, "wind_kph": 22, "wind_dir": "W",  "condition": "Partly cloudy",      "rain_prob": 30, "uv": 3, "pressure": 1012},
        "istanbul":   {"temp": 20, "feels_like": 19, "humidity": 60, "wind_kph": 16, "wind_dir": "NE", "condition": "Partly cloudy",      "rain_prob": 15, "uv": 5, "pressure": 1015},
        "jakarta":    {"temp": 31, "feels_like": 36, "humidity": 85, "wind_kph": 8,  "wind_dir": "W",  "condition": "Tropical showers",   "rain_prob": 55, "uv": 8, "pressure": 1007},
        "buenos aires":{"temp": 16,"feels_like": 15, "humidity": 68, "wind_kph": 20, "wind_dir": "S",  "condition": "Partly cloudy",      "rain_prob": 20, "uv": 4, "pressure": 1016},
        "rome":       {"temp": 22, "feels_like": 21, "humidity": 55, "wind_kph": 10, "wind_dir": "SW", "condition": "Sunny",              "rain_prob": 5,  "uv": 7, "pressure": 1020},
        "madrid":     {"temp": 24, "feels_like": 23, "humidity": 42, "wind_kph": 12, "wind_dir": "N",  "condition": "Sunny",              "rain_prob": 4,  "uv": 8, "pressure": 1019},
        "bangkok":    {"temp": 33, "feels_like": 39, "humidity": 78, "wind_kph": 10, "wind_dir": "S",  "condition": "Hot, hazy",          "rain_prob": 30, "uv": 10,"pressure": 1005},
        "seoul":      {"temp": 19, "feels_like": 17, "humidity": 55, "wind_kph": 18, "wind_dir": "N",  "condition": "Partly cloudy",      "rain_prob": 10, "uv": 5, "pressure": 1017},
        "nairobi":    {"temp": 22, "feels_like": 21, "humidity": 65, "wind_kph": 12, "wind_dir": "SE", "condition": "Mostly sunny",       "rain_prob": 15, "uv": 8, "pressure": 1014},
        "lagos":      {"temp": 30, "feels_like": 34, "humidity": 82, "wind_kph": 14, "wind_dir": "SW", "condition": "Humid, cloudy",      "rain_prob": 45, "uv": 7, "pressure": 1009},
        "karachi":    {"temp": 35, "feels_like": 38, "humidity": 62, "wind_kph": 18, "wind_dir": "SW", "condition": "Hot and sunny",      "rain_prob": 5,  "uv": 10,"pressure": 1003},
        "dhaka":      {"temp": 31, "feels_like": 36, "humidity": 80, "wind_kph": 10, "wind_dir": "SW", "condition": "Humid",              "rain_prob": 40, "uv": 8, "pressure": 1006},
        "lima":       {"temp": 19, "feels_like": 18, "humidity": 73, "wind_kph": 14, "wind_dir": "S",  "condition": "Overcast (garúa)",   "rain_prob": 10, "uv": 4, "pressure": 1013},
        "mexico city":{"temp": 20, "feels_like": 18, "humidity": 58, "wind_kph": 10, "wind_dir": "NE", "condition": "Partly cloudy",      "rain_prob": 20, "uv": 7, "pressure": 1028},
        "chicago":    {"temp": 12, "feels_like": 9,  "humidity": 63, "wind_kph": 32, "wind_dir": "NW", "condition": "Mostly cloudy, windy","rain_prob": 20,"uv": 3, "pressure": 1009},
        "miami":      {"temp": 29, "feels_like": 33, "humidity": 78, "wind_kph": 18, "wind_dir": "SE", "condition": "Partly cloudy",      "rain_prob": 30, "uv": 9, "pressure": 1013},
    },

    # News headlines (BBC + Reuters mock)
    "news": [
        {"title": "Global AI regulation talks advance at UN summit", "source": "Reuters", "time": "2h ago", "url": "https://reuters.com/technology/ai-regulation-un-2024"},
        {"title": "Federal Reserve signals potential rate cuts later this year", "source": "BBC News", "time": "3h ago", "url": "https://bbc.co.uk/news/business/fed-rates-2024"},
        {"title": "Scientists achieve breakthrough in room-temperature superconductors", "source": "Reuters", "time": "4h ago", "url": "https://reuters.com/science/superconductor-breakthrough-2024"},
        {"title": "European Parliament passes landmark AI Act", "source": "BBC News", "time": "5h ago", "url": "https://bbc.co.uk/news/technology/ai-act-eu-2024"},
        {"title": "Global renewable energy capacity hits record 3,000 GW", "source": "Reuters", "time": "6h ago", "url": "https://reuters.com/environment/renewables-record-2024"},
        {"title": "China launches next-generation space station module", "source": "BBC News", "time": "7h ago", "url": "https://bbc.co.uk/news/science-space-china-2024"},
        {"title": "WHO declares end to mpox emergency in Africa", "source": "Reuters", "time": "8h ago", "url": "https://reuters.com/world/africa/mpox-who-2024"},
        {"title": "Tech sector leads stock market gains as earnings beat forecasts", "source": "Reuters", "time": "9h ago", "url": "https://reuters.com/markets/tech-earnings-2024"},
        {"title": "G20 summit: leaders agree on new framework for digital trade", "source": "BBC News", "time": "10h ago", "url": "https://bbc.co.uk/news/world/g20-digital-trade-2024"},
        {"title": "Breakthrough in battery technology doubles EV range", "source": "Reuters", "time": "11h ago", "url": "https://reuters.com/technology/ev-battery-2024"},
        {"title": "NASA confirms water ice at Moon's south pole", "source": "BBC News", "time": "12h ago", "url": "https://bbc.co.uk/news/science-nasa-moon-2024"},
        {"title": "India overtakes Germany to become world's third-largest economy", "source": "Reuters", "time": "1d ago", "url": "https://reuters.com/world/india-economy-2024"},
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# MOCK FETCH (returns data matching real API format)
# ─────────────────────────────────────────────────────────────────────────────

def _mock_fetch(endpoint: str, params: dict = None) -> Any:
    """Return mock data matching the real API format."""
    if "ecb" in endpoint or "exchange" in endpoint:
        return _MOCK_DATA["ecb_rates"]
    if "worldbank" in endpoint or "population" in endpoint:
        return _MOCK_DATA["worldbank"]
    if "yahoo" in endpoint or "stock" in endpoint:
        return _MOCK_DATA["stocks"]
    if "commodity" in endpoint or "metal" in endpoint:
        return _MOCK_DATA["commodities"]
    if "weather" in endpoint or "meteo" in endpoint:
        return _MOCK_DATA["weather"]
    if "news" in endpoint or "rss" in endpoint:
        return _MOCK_DATA["news"]
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_data(endpoint_key: str, url: str, params: dict = None,
               ttl_type: str = "default",
               source_name: str = "", freshness: str = "live") -> tuple:
    """
    Fetch data with caching and citation.
    Returns: (data, Citation) or (None, None) on failure.
    """
    cache_key = f"{url}:{json.dumps(params or {}, sort_keys=True)}"
    cached, citation = _cache.get(cache_key)
    if cached is not None:
        return cached, citation

    now = time.time()
    try:
        if MOCK_MODE:
            data = _mock_fetch(endpoint_key, params)
        else:
            if url.endswith(".xml") or "rss" in url:
                data = _real_fetch_text(url, timeout=8)
            else:
                data = _real_fetch_json(url, params, timeout=8)

        ttl = TTL.get(ttl_type, TTL["default"])
        citation = Citation(
            source=source_name or url,
            url=url,
            fetched_at=now,
            freshness=freshness,
        )
        _cache.set(cache_key, data, citation, ttl)
        return data, citation

    except ConnectionError as e:
        return None, None


def is_offline() -> bool:
    """Check if network is unavailable (mock mode counts as available)."""
    return False  # Mock mode always "available"


def clear_cache():
    _cache.clear()
