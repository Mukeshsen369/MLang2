"""
MLang Phase 4 — Commodity Prices
==================================
Sources: Open Exchange Rates (metals), commodity public APIs
"""

from .client_v2 import fetch_data

_COMMODITY_URL = "https://api.metalpriceapi.com/v1/latest"

_ALIASES = {
    "crude": "wti", "crude oil": "wti", "petroleum": "wti",
    "gas": "natural gas", "lng": "natural gas",
    "xau": "gold", "xag": "silver", "xpt": "platinum", "xpd": "palladium",
    "btc": "bitcoin", "eth": "ethereum", "crypto": "bitcoin",
    "lumber": "lumber", "hg": "copper",
}


def _get_commodities() -> tuple:
    data, citation = fetch_data(
        endpoint_key="commodity",
        url=_COMMODITY_URL,
        ttl_type="commodity",
        source_name="Commodity Markets",
        freshness="15-min delayed",
    )
    return data, citation


def commodity_price(name: str) -> str:
    key = name.lower().strip()
    key = _ALIASES.get(key, key)

    data, citation = _get_commodities()
    if data is None:
        return f"[Offline] Commodity price unavailable for {name}."

    item = data.get(key)
    if not item:
        # Fuzzy search
        for k, v in data.items():
            if key in k or k in key:
                item = v; key = k; break

    if not item:
        available = ", ".join(sorted(data.keys()))
        return f"Commodity not found: {name}.\nAvailable: {available}"

    display_name = item.get("name", key.title())
    price  = item["price"]
    unit   = item["unit"]
    symbol = item.get("symbol", "")

    result = f"{display_name}"
    if symbol:
        result += f" ({symbol})"
    result += f"\n  Price: {price:,g} {unit}"
    return result + "\n" + citation.format()


def oil_prices() -> str:
    """Both WTI and Brent crude prices."""
    data, citation = _get_commodities()
    if data is None:
        return "[Offline] Oil prices unavailable."

    wti   = data.get("wti",   data.get("oil", {}))
    brent = data.get("brent", {})
    ng    = data.get("natural gas", {})

    lines = ["Energy Prices:"]
    if wti:
        lines.append(f"  WTI Crude:   ${wti['price']:.2f}/barrel")
    if brent:
        lines.append(f"  Brent Crude: ${brent['price']:.2f}/barrel")
    if ng:
        lines.append(f"  Natural Gas: ${ng['price']:.3f}/MMBtu")
    return "\n".join(lines) + "\n" + citation.format()


def metals_summary() -> str:
    """Precious metals summary."""
    data, citation = _get_commodities()
    if data is None:
        return "[Offline] Metals prices unavailable."

    metals = [("gold", "Gold (XAU)"), ("silver", "Silver (XAG)"),
              ("platinum", "Platinum (XPT)"), ("palladium", "Palladium (XPD)"),
              ("copper", "Copper (HG)")]
    lines = ["Precious/Industrial Metals:"]
    for key, label in metals:
        item = data.get(key)
        if item:
            lines.append(f"  {label:<22} {item['price']:>10,.2f} {item['unit']}")
    return "\n".join(lines) + "\n" + citation.format()
