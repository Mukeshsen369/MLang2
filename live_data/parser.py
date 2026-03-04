"""
MLang Phase 4 — Live Data Parser
==================================
Routes natural language queries to live data modules.
All 10 modules covered, with graceful degradation.
"""

import re
from typing import Optional


def solve_live(text: str) -> Optional[str]:
    """
    Parse text as a live data query.
    Returns result string, or None if not a live data query.
    """
    t = text.strip()
    tl = t.lower()

    # NEWS check (before exchange rates to avoid 'headlines' → currency parse)
    _news_kw = ['latest news', 'top news', 'breaking news', 'recent news',
                "today's news", 'headlines today', 'headlines now',
                'whats happening', "what's happening", 'in the news']
    if any(kw in tl for kw in _news_kw) or (
        'news' in tl and any(w in tl for w in ['about', 'on ', 'regarding'])
    ):
        topic = None
        m_t = re.search(r'news\s+(?:about|on|regarding)\s+(.+?)(?:\?|$)', tl)
        if m_t: topic = m_t.group(1).strip()
        from .news import latest_news
        return latest_news(topic)

    # ══ EXCHANGE RATES ═══════════════════════════════════════════════════════

    # "X to Y" or "X in Y" or "X/Y" exchange rate
    m = re.search(
        r'(?:convert\s+)?([\d.,]+(?:e[+-]?\d+)?)\s*'
        r'([A-Za-z€£¥₹₩$]{1,10})\s+'
        r'(?:to|in|into|→)\s+'
        r'([A-Za-z€£¥₹₩$]{2,20})',
        t, re.IGNORECASE
    )
    if m:
        try:
            amount = float(m.group(1).replace(",", ""))
            from_c = m.group(2)
            to_c   = m.group(3)
            from .exchange import exchange_rate
            return exchange_rate(from_c, to_c, amount)
        except Exception:
            pass

    # "USD to EUR" rate (no amount)
    m = re.match(
        r'^([A-Za-z€£¥₹₩$]{2,15})\s*(?:/|to|vs|versus)\s*([A-Za-z€£¥₹₩$]{2,15})\s*'
        r'(?:exchange rate|rate|price)?[?]?$',
        t, re.IGNORECASE
    )
    if m:
        from .exchange import exchange_rate
        return exchange_rate(m.group(1), m.group(2))

    # "exchange rate of X to Y" / "how many X in one Y" / "what is X worth in Y"
    m = re.search(
        r'(?:exchange rate|rate|worth|value)\s+(?:of\s+)?'
        r'([A-Za-z€£¥₹₩$]{2,15})\s+(?:in|to|vs)\s+([A-Za-z€£¥₹₩$]{2,15})',
        tl
    )
    if m:
        from .exchange import exchange_rate
        return exchange_rate(m.group(1), m.group(2))

    # "what is the euro / dollar / pound"
    m = re.search(
        r'(?:what is|value of|worth of)\s+(?:the\s+)?'
        r'(euro|dollar|pound|yen|franc|yuan|rupee|ruble|lira|won|peso)',
        tl
    )
    if m:
        currency_map = {
            "euro": ("EUR", "USD"), "dollar": ("USD", "EUR"),
            "pound": ("GBP", "USD"), "yen": ("JPY", "USD"),
            "franc": ("CHF", "EUR"), "yuan": ("CNY", "USD"),
            "rupee": ("INR", "USD"), "ruble": ("RUB", "USD"),
            "lira": ("TRY", "USD"), "won": ("KRW", "USD"),
            "peso": ("MXN", "USD"),
        }
        from_c, to_c = currency_map.get(m.group(1), ("USD", "EUR"))
        from .exchange import exchange_rate
        return exchange_rate(from_c, to_c)

    # "list currencies"
    if re.match(r'^list\s+(?:all\s+)?currencies', tl):
        from .exchange import list_currencies
        return list_currencies()

    # ══ POPULATION & DEMOGRAPHICS ═════════════════════════════════════════════

    m = re.search(r'population\s+(?:of\s+)?(.+?)(?:\?|$)', tl)
    if m:
        from .demographics import population
        country = m.group(1).strip().rstrip('?')
        return population(country)

    m = re.search(r'how many people\s+(?:live in|are in|in)\s+(.+?)(?:\?|$)', tl)
    if m:
        from .demographics import population
        return population(m.group(1).strip())

    m = re.search(r'(?:gdp|economy|economic)\s+(?:of\s+)?(.+?)(?:\?|$)', tl)
    if m and not re.search(r'formula|equation|calcul', tl):
        from .demographics import gdp
        return gdp(m.group(1).strip())

    m = re.search(r'unemployment\s+(?:rate\s+)?(?:in|of)\s+(.+?)(?:\?|$)', tl)
    if m:
        from .demographics import economic_indicator
        return economic_indicator(m.group(1).strip(), "unemployment")

    m = re.search(r'inflation\s+(?:rate\s+)?(?:in|of)\s+(.+?)(?:\?|$)', tl)
    if m and not re.search(r'formula|calcul|rate formula', tl):
        from .demographics import economic_indicator
        return economic_indicator(m.group(1).strip(), "inflation")

    m = re.search(r'(?:economy|economic summary)\s+(?:of\s+)?(.+?)(?:\?|$)', tl)
    if m:
        from .demographics import country_summary
        return country_summary(m.group(1).strip())

    # ══ STOCK PRICES ══════════════════════════════════════════════════════════

    m = re.search(r'(?:stock\s+)?price\s+(?:of\s+)?([A-Z]{1,5})\b', t)
    if m and not re.search(r'gold|silver|oil|wheat|corn|gas|copper', tl):
        from .stocks import stock_price
        return stock_price(m.group(1))

    m = re.search(
        r'(?:stock\s+price|share\s+price|price|ticker|quote)\s+(?:of\s+|for\s+)?'
        r'([A-Za-z&\s]{2,30}?)(?:\s+stock|\s+share|\s+today|\?|$)',
        tl
    )
    if m:
        name = m.group(1).strip()
        if name and not any(w in name for w in ["oil", "gold", "silver", "gas", "wheat", "corn"]):
            from .stocks import stock_price
            return stock_price(name)

    # Index queries
    index_keywords = ["s&p 500", "sp500", "dow jones", "nasdaq", "ftse", "nikkei",
                      "hang seng", "russell 2000", "market summary", "market today",
                      "stock market"]
    for kw in index_keywords:
        if kw in tl:
            if "summary" in tl or "today" in tl or kw == "market summary":
                from .stocks import market_summary
                return market_summary()
            from .stocks import stock_price
            return stock_price(kw)

    # Explicit ticker: AAPL, TSLA, NVDA etc.
    m = re.match(r'^([A-Z]{1,5}(?:\.[A-Z])?)\s*(?:price|stock|share|quote)?[?]?$', t.strip())
    if m:
        from .stocks import stock_price
        return stock_price(m.group(1))

    # ══ COMMODITY PRICES ══════════════════════════════════════════════════════

    commodity_keywords = [
        "gold price", "silver price", "platinum", "palladium",
        "oil price", "crude oil", "brent", "wti", "natural gas price",
        "wheat price", "corn price", "copper price", "coffee price",
        "bitcoin price", "btc", "ethereum price", "eth", "crypto",
        "commodity", "commodities",
    ]
    for kw in commodity_keywords:
        if kw in tl:
            if kw in ("commodity", "commodities"):
                from .commodities import metals_summary
                return metals_summary()
            if kw in ("oil price", "crude oil", "brent", "wti"):
                from .commodities import oil_prices
                return oil_prices()
            from .commodities import commodity_price
            return commodity_price(kw.replace(" price", ""))

    # "price of gold/silver/oil/..."
    m = re.search(r'price\s+(?:of\s+)?(\w[\w\s]{1,20}?)(?:\s*\?|$)', tl)
    if m:
        item = m.group(1).strip()
        commodity_items = ["gold", "silver", "oil", "platinum", "palladium",
                           "copper", "wheat", "corn", "bitcoin", "ethereum",
                           "natural gas", "gasoline", "coffee", "sugar", "cotton"]
        if any(c in item for c in commodity_items):
            from .commodities import commodity_price
            return commodity_price(item)

    # Metals summary
    if any(kw in tl for kw in ["precious metals", "metals price", "spot price"]):
        from .commodities import metals_summary
        return metals_summary()

    # ══ WEATHER ═══════════════════════════════════════════════════════════════

    m = re.search(r'weather\s+(?:in|for|at)\s+(.+?)(?:\?|today|now|$)', tl)
    if m:
        city = m.group(1).strip().rstrip("?")
        from .weather import current_weather
        return current_weather(city)

    m = re.search(r'(?:temperature|temp|how hot|how cold)\s+(?:in|at)\s+(.+?)(?:\?|$)', tl)
    if m:
        from .weather import current_weather
        return current_weather(m.group(1).strip())

    m = re.search(r'(?:will it rain|is it raining|rain|precipitation)\s+(?:in|at)\s+(.+?)(?:\?|$)', tl)
    if m:
        from .weather import current_weather
        return current_weather(m.group(1).strip())

    # "forecast for X" or "weather forecast X 3 days"
    m = re.search(r'(?:forecast|weather forecast)\s+(?:for\s+)?(.+?)(?:\s+(\d+)\s+days?)?\s*(?:\?|$)', tl)
    if m:
        city = m.group(1).strip()
        days = int(m.group(2)) if m.group(2) else 3
        from .weather import weather_forecast
        return weather_forecast(city, days)

    m = re.search(r'(?:humidity|wind|pressure)\s+(?:in|at)\s+(.+?)(?:\?|$)', tl)
    if m:
        from .weather import current_weather
        return current_weather(m.group(1).strip())

    # ══ NEWS ══════════════════════════════════════════════════════════════════

    if re.search(r'^(?:latest|top|breaking|recent|today\'?s?)\s+news', tl):
        m = re.search(r'news\s+(?:about|on|regarding)?\s+(.+?)(?:\?|$)', tl)
        topic = m.group(1).strip() if m else None
        from .news import latest_news
        return latest_news(topic)

    if re.search(r'news\s+(?:about|on|regarding)\s+', tl):
        m = re.search(r'news\s+(?:about|on|regarding)\s+(.+?)(?:\?|$)', tl)
        if m:
            from .news import latest_news
            return latest_news(m.group(1).strip())

    if re.search(r'headlines?\s+(?:today|now|latest|from)', tl):
        from .news import latest_news
        return latest_news()

    if re.search(r'what(?:\'s|\s+is)\s+(?:happening|in the news|going on)', tl):
        from .news import latest_news
        return latest_news()

    # "news from BBC/Reuters"
    m = re.search(r'news\s+from\s+(bbc|reuters|ap\b)', tl)
    if m:
        from .news import latest_news
        return latest_news()

    return None  # Not a live data query


# ─────────────────────────────────────────────────────────────────────────────
# GRACEFUL DEGRADATION
# ─────────────────────────────────────────────────────────────────────────────

def offline_message(query: str) -> str:
    """Return best offline answer with note when network unavailable."""
    tl = query.lower()

    if "population" in tl:
        return ("[Offline] Live population data unavailable.\n"
                "  World population is approximately 8.1 billion (2024 estimate).\n"
                "  Connect to network for country-specific current data.")

    if any(k in tl for k in ["exchange rate", "usd", "eur", "gbp", " to ", "convert"]):
        return ("[Offline] Live exchange rates unavailable.\n"
                "  Connect to network for rates from the European Central Bank.")

    if any(k in tl for k in ["stock", "price of", "dow", "nasdaq", "s&p"]):
        return ("[Offline] Live market data unavailable.\n"
                "  Connect to network for real-time stock prices.")

    if "weather" in tl:
        return ("[Offline] Live weather data unavailable.\n"
                "  Connect to network for current conditions from Open-Meteo.")

    if "news" in tl or "headline" in tl:
        return ("[Offline] Live news feed unavailable.\n"
                "  Connect to network for headlines from BBC and Reuters.")

    return ("[Offline] Live data unavailable.\n"
            "  Connect to network for current information.")

# ─────────────────────────────────────────────────────────────────────────────
# PATCH — fix missing patterns
# ─────────────────────────────────────────────────────────────────────────────

_orig_solve_live = solve_live

def solve_live(text: str):
    """Enhanced live data parser."""
    t = text.strip()
    tl = t.lower()

    # Crypto as commodity (before exchange)
    _crypto_kw = {'bitcoin': 'bitcoin', 'btc': 'bitcoin', 'ethereum': 'ethereum',
                  'eth': 'ethereum', 'crypto': 'bitcoin'}
    for kw, sym in _crypto_kw.items():
        if kw in tl and any(w in tl for w in ['price', 'rate', 'exchange', 'worth', 'cost', 'value', kw]):
            from .commodities import commodity_price
            return commodity_price(sym)

    # "Tesla stock price" / "Apple stock price" — company name before "stock"
    m = re.search(r'([A-Za-z&\s]{2,25}?)\s+(?:stock\s+price|share\s+price|stock|shares?)(?:\s+price)?(?:\s*\?|$)', tl)
    if m:
        name = m.group(1).strip()
        if name and not any(name == w or name.startswith(w+' ') or (' '+w+' ') in name for w in ['price', 'latest', 'current', 'the', 'what']):
            from .stocks import stock_price
            r = stock_price(name)
            if r and 'not found' not in r.lower():
                return r

    # "unemployment rate USA/US/Germany" (no preposition)
    m = re.search(r'unemployment\s+(?:rate\s+)?([A-Za-z]{2,30})(?:\s*\?|$)', tl)
    if m:
        country = m.group(1).strip()
        if country not in ('rate', 'in', 'of', 'the', 'is', 'for'):
            from .demographics import economic_indicator
            return economic_indicator(country, 'unemployment')

    # "inflation in/of/rate USA" without preposition
    m = re.search(r'inflation\s+(?:rate\s+)?([A-Za-z]{2,30})(?:\s*\?|$)', tl)
    if m:
        country = m.group(1).strip()
        if country not in ('rate', 'in', 'of', 'the', 'is', 'for', 'formula', 'calcul'):
            from .demographics import economic_indicator
            r = economic_indicator(country, 'inflation')
            if r: return r

    # Fall through to original
    return _orig_solve_live(text)


# ─────────────────────────────────────────────────────────────────────────────
# PATCH — Historical data routing
# ─────────────────────────────────────────────────────────────────────────────

_solve_live_prev2 = solve_live

def solve_live(text: str):
    """solve_live + historical data support."""
    # Try historical first (it has year ranges that distinguish from current)
    try:
        from live_data.historical import solve_historical
        r = solve_historical(text)
        if r:
            return r
    except Exception:
        pass
    return _solve_live_prev2(text)

