"""
MLang Live Data Client — Real HTTP + Smart Fallback
=====================================================
MOCK_MODE is now auto-detected:
  - If MLANG_MOCK=1 env var → mock mode
  - If network reachable      → live mode
  - If network fails          → graceful fallback to mock + [OFFLINE] notice

Real endpoints (no API keys needed for most):
  Exchange rates : https://open.er-api.com/v6/latest/USD  (free, 1500 req/month)
                   https://api.frankfurter.app/latest      (free, unlimited)
  Weather        : https://api.open-meteo.com/v1/forecast  (free, unlimited)
  World Bank     : https://api.worldbank.org/v2/           (free, unlimited)
  Yahoo Finance  : https://query1.finance.yahoo.com/       (unofficial, free)
  News (RSS)     : https://feeds.bbci.co.uk/news/rss.xml   (free)
                   https://feeds.reuters.com/reuters/topNews (free)
"""

import json
import time
import os
import re
from typing import Optional, Any, Tuple
from datetime import datetime, timezone

# ─────────────────────────────────────────────────────────────────────────────
# MODE DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _detect_mode() -> bool:
    """Return True = mock mode, False = live mode."""
    # Explicit env override
    env = os.environ.get("MLANG_MOCK", "").lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    # Auto-detect: try a lightweight network probe
    try:
        import urllib.request
        urllib.request.urlopen(
            "https://api.frankfurter.app/latest", timeout=3
        ).read()
        return False          # network works → live mode
    except Exception:
        return True           # no network → mock mode

MOCK_MODE: bool = _detect_mode()

# ─────────────────────────────────────────────────────────────────────────────
# CITATION METADATA
# ─────────────────────────────────────────────────────────────────────────────

class Citation:
    def __init__(self, source: str, url: str, fetched_at: float,
                 freshness: str = "live", note: str = "", offline: bool = False):
        self.source    = source
        self.url       = url
        self.fetched_at = fetched_at
        self.freshness = freshness
        self.note      = note
        self.offline   = offline

    def age_str(self) -> str:
        s = time.time() - self.fetched_at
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
        if self.offline:
            parts.append("⚠ offline — cached data")
        if self.note:
            parts.append(self.note)
        return "  (" + " | ".join(parts) + ")"

# ─────────────────────────────────────────────────────────────────────────────
# DUAL-LAYER CACHE  (in-memory + SQLite persistent)
# ─────────────────────────────────────────────────────────────────────────────

TTL = {
    "exchange_rate": 300,
    "stock":         60,
    "commodity":     300,
    "weather":       600,
    "population":    86400,
    "gdp":           86400,
    "news":          900,
    "default":       300,
}

class _MemCache:
    def __init__(self):
        self._store: dict = {}

    def get(self, key: str):
        e = self._store.get(key)
        if e is None: return None, None
        data, cit, exp = e
        if time.time() > exp:
            del self._store[key]; return None, None
        return data, cit

    def set(self, key, data, citation, ttl):
        self._store[key] = (data, citation, time.time() + ttl)

    def clear(self): self._store.clear()
    def size(self): return len(self._store)

_mem = _MemCache()

class _SQLiteCache:
    """Persistent cache in ~/.mlang/cache/live_data.db"""
    def __init__(self):
        self._db = None
        self._path = None
        try:
            from pathlib import Path
            cache_dir = Path.home() / ".mlang" / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._path = str(cache_dir / "live_data.db")
            self._init_db()
        except Exception:
            pass

    def _init_db(self):
        import sqlite3
        conn = sqlite3.connect(self._path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                key      TEXT PRIMARY KEY,
                data     TEXT NOT NULL,
                source   TEXT,
                url      TEXT,
                fetched  REAL,
                freshness TEXT,
                expires  REAL
            )
        """)
        conn.commit()
        conn.close()

    def get(self, key: str):
        if not self._path: return None, None
        try:
            import sqlite3
            conn = sqlite3.connect(self._path)
            row = conn.execute(
                "SELECT data, source, url, fetched, freshness FROM cache "
                "WHERE key=? AND expires>?", (key, time.time())
            ).fetchone()
            conn.close()
            if row:
                data = json.loads(row[0])
                cit = Citation(source=row[1], url=row[2],
                                fetched_at=row[3], freshness=row[4],
                                offline=True)
                return data, cit
        except Exception:
            pass
        return None, None

    def set(self, key, data, citation: Citation, ttl: int):
        if not self._path: return
        try:
            import sqlite3
            conn = sqlite3.connect(self._path)
            conn.execute("""
                INSERT OR REPLACE INTO cache
                (key, data, source, url, fetched, freshness, expires)
                VALUES (?,?,?,?,?,?,?)
            """, (key, json.dumps(data, default=str),
                  citation.source, citation.url, citation.fetched_at,
                  citation.freshness, time.time() + ttl))
            conn.commit()
            conn.close()
        except Exception:
            pass

    def prune(self):
        """Remove expired entries."""
        if not self._path: return
        try:
            import sqlite3
            conn = sqlite3.connect(self._path)
            conn.execute("DELETE FROM cache WHERE expires<?", (time.time(),))
            conn.commit()
            conn.close()
        except Exception:
            pass

_disk = _SQLiteCache()

def _cache_get(key):
    data, cit = _mem.get(key)
    if data is not None:
        return data, cit, False
    data, cit = _disk.get(key)
    if data is not None:
        return data, cit, True   # stale (from disk)
    return None, None, False

def _cache_set(key, data, citation, ttl):
    _mem.set(key, data, citation, ttl)
    _disk.set(key, data, citation, ttl)

# ─────────────────────────────────────────────────────────────────────────────
# RATE LIMITER
# ─────────────────────────────────────────────────────────────────────────────

class _RateLimiter:
    def __init__(self):
        self._last: dict = {}
        self._intervals = {
            "api.open-meteo.com":        1.0,
            "api.worldbank.org":         1.5,
            "api.frankfurter.app":       0.5,
            "open.er-api.com":           0.5,
            "query1.finance.yahoo.com":  2.0,
            "query2.finance.yahoo.com":  2.0,
            "feeds.bbci.co.uk":          3.0,
            "feeds.reuters.com":         3.0,
            "default":                   0.5,
        }

    def wait(self, domain: str):
        interval = self._intervals.get(domain, self._intervals["default"])
        elapsed  = time.time() - self._last.get(domain, 0)
        if elapsed < interval:
            time.sleep(interval - elapsed)
        self._last[domain] = time.time()

_rl = _RateLimiter()

# ─────────────────────────────────────────────────────────────────────────────
# REAL HTTP FETCHERS
# ─────────────────────────────────────────────────────────────────────────────

_HEADERS = {
    "User-Agent": "MLang/5.0 (educational; https://github.com/mlang)",
    "Accept":     "application/json, text/xml;q=0.9, */*;q=0.8",
}

def _fetch_json(url: str, params: dict = None, timeout: int = 8) -> Any:
    import urllib.request, urllib.parse
    if params:
        url += "?" + urllib.parse.urlencode(params)
    domain = url.split("/")[2]
    _rl.wait(domain)
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

def _fetch_text(url: str, timeout: int = 8) -> str:
    import urllib.request
    domain = url.split("/")[2]
    _rl.wait(domain)
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")

# ─────────────────────────────────────────────────────────────────────────────
# REAL FETCHERS — one per data source
# ─────────────────────────────────────────────────────────────────────────────

def fetch_exchange_rates_live() -> dict:
    """
    Frankfurter API — free, ECB data, no key needed.
    Returns rates relative to EUR.
    """
    data = _fetch_json("https://api.frankfurter.app/latest")
    # data = {"base":"EUR","date":"2024-01-15","rates":{...}}
    rates = {"base": "EUR", "rates": data.get("rates", {})}
    # Add EUR itself
    rates["rates"]["EUR"] = 1.0
    # Add USD/EUR inverse
    usd = rates["rates"].get("USD", 1.0874)
    rates["rates"]["USD"] = usd
    return rates

def fetch_worldbank_live(indicator: str, country_code: str,
                          year: int = None) -> dict:
    """
    World Bank API — free, no key.
    indicator: SP.POP.TOTL, NY.GDP.MKTP.CD, SL.UEM.TOTL.ZS, etc.
    """
    yr = year or "2023"
    url = (f"https://api.worldbank.org/v2/country/{country_code}"
           f"/indicator/{indicator}"
           f"?format=json&date={yr}&mrv=1")
    data = _fetch_json(url)
    # data = [metadata, [{"value": ..., "date": "2023", ...}]]
    if isinstance(data, list) and len(data) > 1:
        records = data[1]
        if records:
            return {"value": records[0].get("value"), "date": records[0].get("date")}
    return {}

def fetch_yahoo_finance_live(ticker: str) -> dict:
    """
    Yahoo Finance unofficial endpoint — no key needed.
    Returns price, change, volume.
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"interval": "1d", "range": "1d"}
    data = _fetch_json(url, params)
    meta = data.get("chart", {}).get("result", [{}])[0].get("meta", {})
    return {
        "price":  meta.get("regularMarketPrice"),
        "prev":   meta.get("previousClose") or meta.get("chartPreviousClose"),
        "volume": meta.get("regularMarketVolume"),
        "name":   meta.get("shortName") or meta.get("longName") or ticker,
    }

def fetch_openmeteo_live(lat: float, lon: float) -> dict:
    """
    Open-Meteo API — free, no key, WMO data.
    Returns current conditions + 3-day forecast.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude":             lat,
        "longitude":            lon,
        "current":              "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation_probability,wind_speed_10m,wind_direction_10m,weathercode",
        "daily":                "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weathercode",
        "timezone":             "auto",
        "forecast_days":        4,
        "wind_speed_unit":      "kmh",
    }
    return _fetch_json(url, params)

def fetch_news_live(source: str = "bbc") -> list:
    """
    RSS feeds from BBC/Reuters/AP — no key needed.
    Returns list of {title, source, time, url}.
    """
    feeds = {
        "bbc":     "https://feeds.bbci.co.uk/news/world/rss.xml",
        "reuters": "https://feeds.reuters.com/reuters/topNews",
        "ap":      "https://rsshub.app/ap/topics/apf-topnews",
    }
    url = feeds.get(source, feeds["bbc"])
    text = _fetch_text(url)
    items = []
    # Parse RSS items
    for m in re.finditer(
        r"<item>.*?<title>(.*?)</title>.*?<link>(.*?)</link>.*?<pubDate>(.*?)</pubDate>",
        text, re.DOTALL
    ):
        title = re.sub(r"<[^>]+>", "", m.group(1)).strip()
        link  = m.group(2).strip()
        pub   = m.group(3).strip()[:16]
        items.append({"title": title, "source": source.upper(),
                       "time": pub, "url": link})
        if len(items) >= 10:
            break
    return items

# ─────────────────────────────────────────────────────────────────────────────
# MOCK DATA (unchanged from Phase 4 — used as offline fallback)
# ─────────────────────────────────────────────────────────────────────────────

_MOCK_DATA = {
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
            "EUR": 1.0,
        },
    },
    "worldbank": {
        "IN": {"name":"India",         "population":1441719852,"gdp":3.736e12,"gdp_per_capita":2601, "unemployment":4.2,"inflation":5.4,"year":2023},
        "US": {"name":"United States", "population":334914895, "gdp":27.36e12,"gdp_per_capita":81695,"unemployment":3.6,"inflation":3.4,"year":2023},
        "CN": {"name":"China",         "population":1409670000,"gdp":17.79e12,"gdp_per_capita":12614,"unemployment":5.2,"inflation":0.2,"year":2023},
        "JP": {"name":"Japan",         "population":123294513, "gdp":4.213e12,"gdp_per_capita":34168,"unemployment":2.6,"inflation":3.3,"year":2023},
        "DE": {"name":"Germany",       "population":84607016,  "gdp":4.456e12,"gdp_per_capita":52824,"unemployment":3.0,"inflation":2.2,"year":2023},
        "GB": {"name":"United Kingdom","population":68350000,  "gdp":3.079e12,"gdp_per_capita":45295,"unemployment":4.2,"inflation":4.6,"year":2023},
        "FR": {"name":"France",        "population":68170228,  "gdp":3.031e12,"gdp_per_capita":44408,"unemployment":7.3,"inflation":2.6,"year":2023},
        "BR": {"name":"Brazil",        "population":215313498, "gdp":2.174e12,"gdp_per_capita":10296,"unemployment":7.8,"inflation":4.8,"year":2023},
        "CA": {"name":"Canada",        "population":40097761,  "gdp":2.140e12,"gdp_per_capita":53372,"unemployment":5.8,"inflation":3.4,"year":2023},
        "IT": {"name":"Italy",         "population":58870762,  "gdp":2.255e12,"gdp_per_capita":38290,"unemployment":6.7,"inflation":2.9,"year":2023},
        "KR": {"name":"South Korea",   "population":51712619,  "gdp":1.713e12,"gdp_per_capita":33147,"unemployment":2.7,"inflation":3.6,"year":2023},
        "AU": {"name":"Australia",     "population":26473055,  "gdp":1.723e12,"gdp_per_capita":65099,"unemployment":3.7,"inflation":3.8,"year":2023},
        "ES": {"name":"Spain",         "population":47910526,  "gdp":1.580e12,"gdp_per_capita":32987,"unemployment":12.1,"inflation":2.8,"year":2023},
        "MX": {"name":"Mexico",        "population":127504125, "gdp":1.322e12,"gdp_per_capita":10979,"unemployment":2.8,"inflation":4.7,"year":2023},
        "RU": {"name":"Russia",        "population":143826130, "gdp":1.863e12,"gdp_per_capita":12986,"unemployment":3.2,"inflation":7.4,"year":2023},
        "CH": {"name":"Switzerland",   "population":8776669,   "gdp":0.905e12,"gdp_per_capita":103132,"unemployment":2.1,"inflation":1.7,"year":2023},
        "WORLD": {"name":"World",      "population":8161972572,"gdp":105.4e12,"gdp_per_capita":13166,"year":2023},
    },
    "stocks": {
        "AAPL":  {"name":"Apple Inc.",          "price":189.30, "change":+1.24,"pct":+0.66,"volume":54832100},
        "MSFT":  {"name":"Microsoft Corp.",     "price":415.20, "change":+3.18,"pct":+0.77,"volume":21345600},
        "GOOGL": {"name":"Alphabet Inc.",       "price":175.84, "change":-0.92,"pct":-0.52,"volume":18234500},
        "AMZN":  {"name":"Amazon.com Inc.",     "price":198.60, "change":+2.34,"pct":+1.19,"volume":32156700},
        "META":  {"name":"Meta Platforms",      "price":527.34, "change":+8.21,"pct":+1.58,"volume":15678900},
        "TSLA":  {"name":"Tesla Inc.",          "price":248.42, "change":-3.84,"pct":-1.52,"volume":78234100},
        "NVDA":  {"name":"NVIDIA Corp.",        "price":875.35, "change":+15.42,"pct":+1.79,"volume":42156800},
        "JPM":   {"name":"JPMorgan Chase",      "price":197.84, "change":+0.93,"pct":+0.47,"volume":9234500},
        "V":     {"name":"Visa Inc.",           "price":279.12, "change":+1.47,"pct":+0.53,"volume":6123400},
        "NFLX":  {"name":"Netflix Inc.",        "price":634.21, "change":+9.84,"pct":+1.58,"volume":4123500},
        "NVDA":  {"name":"NVIDIA Corp.",        "price":875.35, "change":+15.42,"pct":+1.79,"volume":42156800},
        "^GSPC": {"name":"S&P 500",             "price":5218.19,"change":+23.41,"pct":+0.45,"volume":0},
        "^DJI":  {"name":"Dow Jones Industrial","price":38996.39,"change":+153.86,"pct":+0.40,"volume":0},
        "^IXIC": {"name":"Nasdaq Composite",    "price":16391.22,"change":+158.33,"pct":+0.98,"volume":0},
        "^FTSE": {"name":"FTSE 100",            "price":8242.68,"change":+31.42,"pct":+0.38,"volume":0},
        "^N225": {"name":"Nikkei 225",          "price":39523.55,"change":+498.12,"pct":+1.28,"volume":0},
    },
    "commodities": {
        "gold":       {"price":2651.40, "unit":"$/troy oz",    "symbol":"XAU"},
        "silver":     {"price":30.82,   "unit":"$/troy oz",    "symbol":"XAG"},
        "platinum":   {"price":1023.50, "unit":"$/troy oz",    "symbol":"XPT"},
        "palladium":  {"price":1012.30, "unit":"$/troy oz",    "symbol":"XPD"},
        "wti":        {"price":78.34,   "unit":"$/barrel",     "symbol":"WTI","name":"WTI Crude Oil"},
        "brent":      {"price":82.11,   "unit":"$/barrel",     "symbol":"BRENT","name":"Brent Crude Oil"},
        "oil":        {"price":78.34,   "unit":"$/barrel",     "symbol":"WTI","name":"WTI Crude Oil"},
        "natural gas":{"price":2.184,   "unit":"$/MMBtu",      "symbol":"NG"},
        "wheat":      {"price":548.25,  "unit":"cents/bushel", "symbol":"ZW"},
        "corn":       {"price":432.75,  "unit":"cents/bushel", "symbol":"ZC"},
        "coffee":     {"price":218.45,  "unit":"cents/lb",     "symbol":"KC"},
        "copper":     {"price":4.342,   "unit":"$/lb",         "symbol":"HG"},
        "bitcoin":    {"price":68234.50,"unit":"USD",          "symbol":"BTC"},
        "ethereum":   {"price":3512.80, "unit":"USD",          "symbol":"ETH"},
    },
    "weather": {
        "london":      {"temp":14,"feels_like":12,"humidity":72,"wind_kph":18,"wind_dir":"NW","condition":"Partly cloudy",   "rain_prob":25,"uv":3,"pressure":1013},
        "paris":       {"temp":16,"feels_like":14,"humidity":68,"wind_kph":14,"wind_dir":"W", "condition":"Mostly sunny",    "rain_prob":10,"uv":5,"pressure":1018},
        "new york":    {"temp":18,"feels_like":17,"humidity":58,"wind_kph":22,"wind_dir":"SW","condition":"Sunny",           "rain_prob":5, "uv":6,"pressure":1021},
        "tokyo":       {"temp":22,"feels_like":20,"humidity":65,"wind_kph":12,"wind_dir":"E", "condition":"Clear",           "rain_prob":8, "uv":7,"pressure":1015},
        "mumbai":      {"temp":32,"feels_like":37,"humidity":81,"wind_kph":18,"wind_dir":"SW","condition":"Humid, chance rain","rain_prob":40,"uv":9,"pressure":1008},
        "dubai":       {"temp":38,"feels_like":44,"humidity":61,"wind_kph":16,"wind_dir":"NW","condition":"Sunny and hot",   "rain_prob":2, "uv":11,"pressure":1003},
        "sydney":      {"temp":21,"feels_like":20,"humidity":62,"wind_kph":20,"wind_dir":"S", "condition":"Partly cloudy",   "rain_prob":15,"uv":6,"pressure":1017},
        "singapore":   {"temp":30,"feels_like":34,"humidity":83,"wind_kph":10,"wind_dir":"SE","condition":"Thundery showers","rain_prob":60,"uv":8,"pressure":1009},
        "beijing":     {"temp":25,"feels_like":24,"humidity":45,"wind_kph":14,"wind_dir":"N", "condition":"Hazy sunshine",   "rain_prob":12,"uv":5,"pressure":1016},
        "moscow":      {"temp":8, "feels_like":5, "humidity":74,"wind_kph":20,"wind_dir":"NE","condition":"Overcast",        "rain_prob":35,"uv":2,"pressure":1005},
        "cairo":       {"temp":34,"feels_like":36,"humidity":28,"wind_kph":16,"wind_dir":"N", "condition":"Sunny",           "rain_prob":1, "uv":10,"pressure":1012},
        "berlin":      {"temp":13,"feels_like":11,"humidity":70,"wind_kph":16,"wind_dir":"W", "condition":"Mostly cloudy",   "rain_prob":30,"uv":3,"pressure":1010},
        "toronto":     {"temp":15,"feels_like":13,"humidity":60,"wind_kph":24,"wind_dir":"W", "condition":"Partly cloudy",   "rain_prob":20,"uv":4,"pressure":1014},
        "los angeles": {"temp":24,"feels_like":23,"humidity":52,"wind_kph":14,"wind_dir":"W", "condition":"Mostly sunny",    "rain_prob":3, "uv":7,"pressure":1016},
        "seoul":       {"temp":19,"feels_like":17,"humidity":55,"wind_kph":18,"wind_dir":"N", "condition":"Partly cloudy",   "rain_prob":10,"uv":5,"pressure":1017},
        "chicago":     {"temp":12,"feels_like":9, "humidity":63,"wind_kph":32,"wind_dir":"NW","condition":"Mostly cloudy, windy","rain_prob":20,"uv":3,"pressure":1009},
        "rome":        {"temp":22,"feels_like":21,"humidity":55,"wind_kph":10,"wind_dir":"SW","condition":"Sunny",           "rain_prob":5, "uv":7,"pressure":1020},
        "madrid":      {"temp":24,"feels_like":23,"humidity":42,"wind_kph":12,"wind_dir":"N", "condition":"Sunny",           "rain_prob":4, "uv":8,"pressure":1019},
        "amsterdam":   {"temp":12,"feels_like":10,"humidity":75,"wind_kph":22,"wind_dir":"W", "condition":"Partly cloudy",   "rain_prob":30,"uv":3,"pressure":1012},
        "bangkok":     {"temp":33,"feels_like":39,"humidity":78,"wind_kph":10,"wind_dir":"S", "condition":"Hot, hazy",       "rain_prob":30,"uv":10,"pressure":1005},
        "istanbul":    {"temp":20,"feels_like":19,"humidity":60,"wind_kph":16,"wind_dir":"NE","condition":"Partly cloudy",   "rain_prob":15,"uv":5,"pressure":1015},
        "jakarta":     {"temp":31,"feels_like":36,"humidity":85,"wind_kph":8, "wind_dir":"W", "condition":"Tropical showers","rain_prob":55,"uv":8,"pressure":1007},
        "karachi":     {"temp":35,"feels_like":38,"humidity":62,"wind_kph":18,"wind_dir":"SW","condition":"Hot and sunny",   "rain_prob":5, "uv":10,"pressure":1003},
        "nairobi":     {"temp":22,"feels_like":21,"humidity":65,"wind_kph":12,"wind_dir":"SE","condition":"Mostly sunny",    "rain_prob":15,"uv":8,"pressure":1014},
        "miami":       {"temp":29,"feels_like":33,"humidity":78,"wind_kph":18,"wind_dir":"SE","condition":"Partly cloudy",   "rain_prob":30,"uv":9,"pressure":1013},
    },
    "news": [
        {"title":"Global AI regulation talks advance at UN summit","source":"Reuters","time":"2h ago","url":"https://reuters.com"},
        {"title":"Federal Reserve signals potential rate cuts later this year","source":"BBC News","time":"3h ago","url":"https://bbc.co.uk"},
        {"title":"Scientists achieve breakthrough in room-temperature superconductors","source":"Reuters","time":"4h ago","url":"https://reuters.com"},
        {"title":"European Parliament passes landmark AI Act","source":"BBC News","time":"5h ago","url":"https://bbc.co.uk"},
        {"title":"Global renewable energy capacity hits record 3,000 GW","source":"Reuters","time":"6h ago","url":"https://reuters.com"},
        {"title":"China launches next-generation space station module","source":"BBC News","time":"7h ago","url":"https://bbc.co.uk"},
        {"title":"Tech sector leads stock market gains as earnings beat forecasts","source":"Reuters","time":"9h ago","url":"https://reuters.com"},
        {"title":"NASA confirms water ice at Moon's south pole","source":"BBC News","time":"12h ago","url":"https://bbc.co.uk"},
    ],
}

def _mock_fetch(endpoint: str, params: dict = None) -> Any:
    if "ecb" in endpoint or "exchange" in endpoint or "frankfurter" in endpoint:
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
# PUBLIC FETCH API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_data(endpoint_key: str, url: str, params: dict = None,
               ttl_type: str = "default",
               source_name: str = "", freshness: str = "live") -> Tuple:
    """
    Fetch with dual-layer cache + live/mock/offline fallback.
    Returns (data, Citation) or (None, None).
    """
    cache_key = f"{url}:{json.dumps(params or {}, sort_keys=True)}"

    # 1. Check memory cache
    data, cit, from_disk = _cache_get(cache_key)
    if data is not None and not from_disk:
        return data, cit

    now = time.time()

    # 2. Try live fetch
    if not MOCK_MODE:
        try:
            if "rss" in url or url.endswith(".xml"):
                raw = _fetch_text(url)
                data = raw
            else:
                data = _fetch_json(url, params)
            cit = Citation(source=source_name or url, url=url,
                            fetched_at=now, freshness=freshness)
            ttl = TTL.get(ttl_type, TTL["default"])
            _cache_set(cache_key, data, cit, ttl)
            return data, cit
        except Exception:
            # Network failed — fall through to disk cache or mock
            pass

    # 3. Disk cache fallback (stale but better than nothing)
    if from_disk and data is not None:
        cit.offline = True
        return data, cit

    # 4. Mock data fallback
    data = _mock_fetch(endpoint_key, params)
    cit = Citation(source=source_name or "cached data", url=url,
                    fetched_at=now, freshness="mock",
                    offline=not MOCK_MODE)
    ttl = TTL.get(ttl_type, TTL["default"])
    _cache_set(cache_key, data, cit, ttl)
    return data, cit


def is_offline() -> bool:
    return MOCK_MODE


def clear_cache():
    _mem.clear()


def cache_stats() -> str:
    mode = "mock" if MOCK_MODE else "live"
    return f"Mode: {mode} | Memory cache: {_mem.size()} entries"
