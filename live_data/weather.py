"""
MLang Phase 4 — Weather
=========================
Source: Open-Meteo API (completely free, no API key required)
URL: https://api.open-meteo.com/v1/forecast
"""

import re
from .client_v2 import fetch_data

_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# City coordinates (lat, lon) for geocoding without API
_CITY_COORDS = {
    "london":      (51.5074, -0.1278), "paris":       (48.8566,  2.3522),
    "new york":    (40.7128,-74.0060), "tokyo":       (35.6762,139.6503),
    "beijing":     (39.9042,116.4074), "moscow":      (55.7558, 37.6176),
    "sydney":      (-33.8688,151.2093),"mumbai":      (19.0760, 72.8777),
    "dubai":       (25.2048, 55.2708), "singapore":   (1.3521,  103.8198),
    "berlin":      (52.5200, 13.4050), "rome":        (41.9028, 12.4964),
    "madrid":      (40.4168, -3.7038), "amsterdam":   (52.3676,  4.9041),
    "toronto":     (43.6532,-79.3832), "chicago":     (41.8781,-87.6298),
    "los angeles": (34.0522,-118.2437),"miami":       (25.7617,-80.1918),
    "hong kong":   (22.3193,114.1694), "seoul":       (37.5665,126.9780),
    "bangkok":     (13.7563,100.5018), "jakarta":     (-6.2088,106.8456),
    "nairobi":     (-1.2921, 36.8219), "lagos":       (6.5244,   3.3792),
    "cairo":       (30.0444, 31.2357), "cape town":   (-33.9249, 18.4241),
    "istanbul":    (41.0082, 28.9784), "karachi":     (24.8607, 67.0011),
    "dhaka":       (23.8103, 90.4125), "lahore":      (31.5204, 74.3587),
    "rio de janeiro":(-22.9068,-43.1729),"buenos aires":(-34.6037,-58.3816),
    "lima":        (-12.0464,-77.0428),"bogota":      (4.7110, -74.0721),
    "santiago":    (-33.4489,-70.6693),"mexico city": (19.4326,-99.1332),
    "johannesburg":(-26.2041, 28.0473),"addis ababa": (9.0320, 38.7469),
    "tehran":      (35.6892, 51.3890), "baghdad":     (33.3152, 44.3661),
    "riyadh":      (24.7136, 46.6753), "new delhi":   (28.6139, 77.2090),
    "delhi":       (28.6139, 77.2090), "bangalore":   (12.9716, 77.5946),
    "bengaluru":   (12.9716, 77.5946), "kolkata":     (22.5726, 88.3639),
    "chennai":     (13.0827, 80.2707), "hyderabad":   (17.3850, 78.4867),
    "kuala lumpur":(3.1390, 101.6869), "manila":      (14.5995,120.9842),
    "taipei":      (25.0330,121.5654), "osaka":       (34.6937,135.5023),
    "shanghai":    (31.2304,121.4737), "guangzhou":   (23.1291,113.2644),
    "shenzhen":    (22.5431,114.0579), "chongqing":   (29.4316,106.9123),
    "atlanta":     (33.7490,-84.3880), "boston":      (42.3601,-71.0589),
    "dallas":      (32.7767,-96.7970), "denver":      (39.7392,-104.9903),
    "houston":     (29.7604,-95.3698), "las vegas":   (36.1699,-115.1398),
    "phoenix":     (33.4484,-112.0740),"san francisco":(37.7749,-122.4194),
    "seattle":     (47.6062,-122.3321),"washington":  (38.9072,-77.0369),
    "vancouver":   (49.2827,-123.1207),"montreal":    (45.5017,-73.5673),
    "brussels":    (50.8503,  4.3517), "vienna":      (48.2082, 16.3738),
    "zurich":      (47.3769,  8.5417), "stockholm":   (59.3293, 18.0686),
    "oslo":        (59.9139, 10.7522), "helsinki":    (60.1699, 24.9384),
    "copenhagen":  (55.6761, 12.5683), "lisbon":      (38.7223, -9.1393),
    "athens":      (37.9838, 23.7275), "warsaw":      (52.2297, 21.0122),
    "prague":      (50.0755, 14.4378), "budapest":    (47.4979, 19.0402),
    "bucharest":   (44.4268, 26.1025), "kyiv":        (50.4501, 30.5234),
}

# WMO weather code descriptions
_WMO_CODES = {
    0:  "Clear sky",
    1:  "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Icy fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    77: "Snow grains",
    80: "Slight showers", 81: "Moderate showers", 82: "Violent showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail",
    99: "Thunderstorm with heavy hail",
}


def _resolve_city(query: str) -> tuple:
    """Return (lat, lon, display_name) or (None, None, None)."""
    q = query.lower().strip()
    if q in _CITY_COORDS:
        lat, lon = _CITY_COORDS[q]
        return lat, lon, query.title()
    # Partial match
    for city, (lat, lon) in _CITY_COORDS.items():
        if q in city or city in q:
            return lat, lon, city.title()
    # Try coordinate parse "lat,lon"
    m = re.match(r'(-?[\d.]+)\s*,\s*(-?[\d.]+)', q)
    if m:
        return float(m.group(1)), float(m.group(2)), query
    return None, None, None


def _get_weather_mock(city_key: str) -> dict:
    """Get mock weather for a city."""
    from .client_v2 import _MOCK_DATA
    w = _MOCK_DATA.get("weather", {})
    key = city_key.lower()
    if key in w:
        return w[key]
    # Fuzzy
    for k, v in w.items():
        if key in k or k in key:
            return v
    # Default
    return {"temp": 20, "feels_like": 19, "humidity": 60,
            "wind_kph": 15, "wind_dir": "N", "condition": "Partly cloudy",
            "rain_prob": 20, "uv": 4, "pressure": 1013}


def _wind_dir_symbol(direction: str) -> str:
    arrows = {"N": "↑", "NE": "↗", "E": "→", "SE": "↘",
              "S": "↓", "SW": "↙", "W": "←", "NW": "↖"}
    return arrows.get(direction.upper(), "")


def current_weather(city: str) -> str:
    lat, lon, display = _resolve_city(city)
    if lat is None:
        return f"City not found: {city}. Try a major city name."

    # In mock mode use mock data; in real mode call Open-Meteo
    from .client_v2 import MOCK_MODE
    if MOCK_MODE:
        w = _get_weather_mock(city)
        citation_str = "\n  (Source: Open-Meteo | mock data)"
    else:
        params = {
            "latitude": lat, "longitude": lon,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                       "wind_speed_10m,wind_direction_10m,weather_code,precipitation_probability",
            "wind_speed_unit": "kmh",
        }
        data, citation = fetch_data(
            endpoint_key="weather",
            url=_WEATHER_URL,
            params=params,
            ttl_type="weather",
            source_name="Open-Meteo",
            freshness="live",
        )
        if data is None:
            return f"[Offline] Weather unavailable for {display}."

        curr = data.get("current", {})
        code = curr.get("weather_code", 0)
        w = {
            "temp":       curr.get("temperature_2m", 0),
            "feels_like": curr.get("apparent_temperature", 0),
            "humidity":   curr.get("relative_humidity_2m", 0),
            "wind_kph":   curr.get("wind_speed_10m", 0),
            "condition":  _WMO_CODES.get(code, "Unknown"),
            "rain_prob":  curr.get("precipitation_probability", 0),
        }
        citation_str = "\n" + citation.format()

    arrow = _wind_dir_symbol(w.get("wind_dir", ""))
    result = (
        f"Weather — {display}\n"
        f"  {w['condition']}\n"
        f"  Temperature: {w['temp']}°C  (feels like {w['feels_like']}°C)\n"
        f"  Humidity:    {w['humidity']}%\n"
        f"  Wind:        {w['wind_kph']} km/h {arrow}{w.get('wind_dir','')}\n"
        f"  Rain chance: {w['rain_prob']}%\n"
        f"  Pressure:    {w.get('pressure', '—')} hPa"
    )
    return result + citation_str


def weather_forecast(city: str, days: int = 3) -> str:
    """Simple multi-day forecast (mock: slight temperature variation)."""
    _, _, display = _resolve_city(city)
    if display is None:
        return f"City not found: {city}."

    from .client_v2 import MOCK_MODE, _MOCK_DATA
    if not MOCK_MODE:
        return current_weather(city)  # Full forecast in production

    w = _get_weather_mock(city)
    import math
    conditions = ["☀", "⛅", "🌧", "🌩", "❄"]
    cond_map = {
        "sunny": "☀", "clear": "☀", "partly cloudy": "⛅",
        "overcast": "☁", "rain": "🌧", "drizzle": "🌧",
        "thundery": "🌩", "snow": "❄", "fog": "🌫",
        "humid": "💧", "hot": "☀", "windy": "💨",
    }

    def cond_icon(c):
        for k, v in cond_map.items():
            if k in c.lower():
                return v
        return "⛅"

    days = min(days, 7)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    import datetime
    today = datetime.date.today()

    lines = [f"Forecast — {display} ({days} days):"]
    for i in range(days):
        day = today + datetime.timedelta(days=i)
        day_name = day.strftime("%a %d %b")
        # Simulate variation
        temp_hi = w["temp"] + int(3 * math.sin(i + 1))
        temp_lo = temp_hi - 6
        rain = max(0, w["rain_prob"] + int(15 * math.sin(i * 1.7)))
        rain = min(rain, 99)
        icon = cond_icon(w["condition"])
        lines.append(f"  {day_name}  {icon}  {temp_lo}–{temp_hi}°C  {rain}% rain")

    lines.append("  (Source: Open-Meteo | mock data)")
    return "\n".join(lines)
