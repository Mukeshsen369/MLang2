"""
MLang Phase 4 — Stock Prices & Market Indices
===============================================
Source: Yahoo Finance (unofficial endpoint, delayed 15min)
Real URL: https://query1.finance.yahoo.com/v8/finance/chart/{ticker}
"""

import re
from .client_v2 import fetch_data

_YF_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"

# Company name → ticker
_TICKER_MAP = {
    "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL", "alphabet": "GOOGL",
    "amazon": "AMZN", "meta": "META", "facebook": "META", "tesla": "TSLA",
    "nvidia": "NVDA", "berkshire": "BRK.B", "jpmorgan": "JPM", "jp morgan": "JPM",
    "visa": "V", "walmart": "WMT", "johnson": "JNJ", "exxon": "XOM",
    "netflix": "NFLX", "amd": "AMD", "intel": "INTC", "paypal": "PYPL",
    "disney": "DIS", "boeing": "BA", "goldman sachs": "GS", "goldman": "GS",
    # Indices
    "s&p 500": "^GSPC", "sp500": "^GSPC", "s&p": "^GSPC", "spy": "^GSPC",
    "dow jones": "^DJI", "dow": "^DJI", "djia": "^DJI",
    "nasdaq": "^IXIC", "nasdaq composite": "^IXIC",
    "russell 2000": "^RUT", "russell": "^RUT",
    "ftse": "^FTSE", "ftse 100": "^FTSE",
    "nikkei": "^N225", "nikkei 225": "^N225",
    "hang seng": "^HSI", "hsi": "^HSI",
}


def _resolve_ticker(query: str) -> str:
    t = query.strip().lower()
    if t in _TICKER_MAP:
        return _TICKER_MAP[t]
    for k, v in _TICKER_MAP.items():
        if t in k or k in t:
            return v
    # If looks like ticker already
    if re.match(r'^[\^]?[A-Za-z.]{1,6}$', query.strip()):
        return query.strip().upper()
    return query.upper()


def _get_stocks() -> tuple:
    data, citation = fetch_data(
        endpoint_key="stocks",
        url=_YF_URL,
        ttl_type="stock",
        source_name="Yahoo Finance",
        freshness="15-min delayed",
    )
    return data, citation


def stock_price(query: str) -> str:
    ticker = _resolve_ticker(query)
    data, citation = _get_stocks()
    if data is None:
        return f"[Offline] Stock price unavailable for {ticker}."

    quote = data.get(ticker)
    if not quote:
        return f"Ticker not found: {ticker}. Try the stock symbol (e.g. AAPL, TSLA)."

    name   = quote["name"]
    price  = quote["price"]
    change = quote["change"]
    pct    = quote["pct"]
    volume = quote.get("volume", 0)

    sign = "▲" if change >= 0 else "▼"
    chg_str = f"{sign} {abs(change):.2f} ({abs(pct):.2f}%)"

    is_index = ticker.startswith("^")
    if is_index:
        result = (f"{name} ({ticker})\n"
                  f"  {price:,.2f}  {chg_str}")
    else:
        vol_str = f"  Volume: {volume:,}" if volume else ""
        result = (f"{name} ({ticker})\n"
                  f"  Price:  ${price:.2f}  {chg_str}"
                  f"{vol_str}")
    return result + "\n" + citation.format()


def market_summary() -> str:
    """Summary of major indices."""
    data, citation = _get_stocks()
    if data is None:
        return "[Offline] Market data unavailable."

    indices = ["^GSPC", "^DJI", "^IXIC", "^RUT"]
    lines = ["Market Summary:"]
    for idx in indices:
        q = data.get(idx)
        if q:
            sign = "▲" if q["change"] >= 0 else "▼"
            lines.append(f"  {q['name']:<26} {q['price']:>10,.2f}  "
                         f"{sign} {abs(q['change']):.2f} ({abs(q['pct']):.2f}%)")
    return "\n".join(lines) + "\n" + citation.format()
