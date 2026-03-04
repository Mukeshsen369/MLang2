"""
MLang Phase 4 — Exchange Rates
================================
Source: European Central Bank (free, no API key)
URL: https://api.exchangerate-eu.org/ecb/latest
"""

import re
from .client_v2 import fetch_data, Citation

_ECB_URL = "https://api.exchangerate-eu.org/ecb/latest"

# Common currency names → ISO codes
_CURRENCY_NAMES = {
    "dollar": "USD", "us dollar": "USD", "usd": "USD",
    "euro": "EUR", "euros": "EUR", "eur": "EUR",
    "pound": "GBP", "sterling": "GBP", "british pound": "GBP", "gbp": "GBP",
    "yen": "JPY", "japanese yen": "JPY", "jpy": "JPY",
    "swiss franc": "CHF", "franc": "CHF", "chf": "CHF",
    "australian dollar": "AUD", "aud": "AUD",
    "canadian dollar": "CAD", "cad": "CAD",
    "yuan": "CNY", "renminbi": "CNY", "rmb": "CNY", "cny": "CNY",
    "rupee": "INR", "indian rupee": "INR", "inr": "INR",
    "real": "BRL", "brl": "BRL",
    "peso": "MXN", "mexican peso": "MXN", "mxn": "MXN",
    "won": "KRW", "korean won": "KRW", "krw": "KRW",
    "krona": "SEK", "swedish krona": "SEK", "sek": "SEK",
    "krone": "NOK", "norwegian krone": "NOK", "nok": "NOK",
    "ruble": "RUB", "rouble": "RUB", "rub": "RUB",
    "lira": "TRY", "turkish lira": "TRY", "try": "TRY",
    "rand": "ZAR", "south african rand": "ZAR", "zar": "ZAR",
    "dirham": "AED", "uae dirham": "AED", "aed": "AED",
    "riyal": "SAR", "saudi riyal": "SAR", "sar": "SAR",
    "singapore dollar": "SGD", "sgd": "SGD",
    "hong kong dollar": "HKD", "hkd": "HKD",
    "thai baht": "THB", "baht": "THB", "thb": "THB",
    "shekel": "ILS", "ils": "ILS",
}

# Currency symbols → ISO codes
_SYMBOLS = {
    "$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR",
    "₩": "KRW", "₺": "TRY", "₽": "RUB", "₦": "NGN",
}


def _resolve_currency(text: str) -> str:
    """Resolve currency name, symbol, or code to ISO code."""
    t = text.strip()
    if t in _SYMBOLS:
        return _SYMBOLS[t]
    tl = t.lower()
    if tl in _CURRENCY_NAMES:
        return _CURRENCY_NAMES[tl]
    # Try direct ISO code (3 letters uppercase)
    if re.match(r'^[A-Za-z]{3}$', t):
        return t.upper()
    # Partial match
    for name, code in _CURRENCY_NAMES.items():
        if tl in name or name in tl:
            return code
    return t.upper()


def _get_rates() -> tuple:
    """Fetch ECB rates. Returns (rates_dict, citation) or (None, None)."""
    data, citation = fetch_data(
        endpoint_key="ecb_rates",
        url=_ECB_URL,
        ttl_type="exchange_rate",
        source_name="European Central Bank",
        freshness="updated daily",
    )
    if data is None:
        return None, None
    return data.get("rates", {}), citation


def exchange_rate(from_currency: str, to_currency: str, amount: float = 1.0) -> str:
    """
    Get exchange rate between two currencies.
    Returns formatted string with citation.
    """
    from_code = _resolve_currency(from_currency)
    to_code = _resolve_currency(to_currency)
    rates, citation = _get_rates()

    if rates is None:
        return _offline_rate(from_code, to_code, amount)

    # All rates are EUR-based. Convert via EUR.
    def to_eur(code, val):
        if code == "EUR":
            return val
        r = rates.get(code)
        if r:
            return val / r
        return None

    def from_eur(code, val):
        if code == "EUR":
            return val
        r = rates.get(code)
        if r:
            return val * r
        return None

    eur_amount = to_eur(from_code, amount)
    if eur_amount is None:
        return f"Unknown currency: {from_code}"

    result = from_eur(to_code, eur_amount)
    if result is None:
        return f"Unknown currency: {to_code}"

    # Format
    if amount == 1.0:
        rate_display = result
        if abs(result) >= 100:
            val_str = f"{result:,.4f}"
        elif abs(result) >= 1:
            val_str = f"{result:.6f}"
        else:
            val_str = f"{result:.8f}"
        header = f"1 {from_code} = {val_str} {to_code}"
    else:
        converted = result
        if abs(converted) >= 1000:
            val_str = f"{converted:,.2f}"
        else:
            val_str = f"{converted:.4f}"
        # Rate
        rate_1 = from_eur(to_code, to_eur(from_code, 1))
        header = f"{amount:g} {from_code} = {val_str} {to_code}  (rate: 1 {from_code} = {rate_1:.6g} {to_code})"

    return header + "\n" + citation.format()


def _offline_rate(from_code: str, to_code: str, amount: float) -> str:
    return (f"[Offline] Exchange rate {from_code}/{to_code} unavailable.\n"
            f"  Connect to network for live rates from the European Central Bank.")


def list_currencies() -> str:
    """List available currency codes."""
    rates, citation = _get_rates()
    if not rates:
        return "Exchange rate data unavailable."
    codes = sorted(rates.keys())
    return "Available currencies:\n  " + "  ".join(codes)
