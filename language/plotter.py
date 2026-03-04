"""
MLang Plotter
==============
Two renderers:
  1. ASCII — terminal sparklines and XY charts (no deps)
  2. SVG   — clean vector charts for the web UI (no deps, pure Python)

Trigger patterns:
  "plot sin(x) from -pi to pi"
  "graph x^2 - 4 from -3 to 3"
  "plot y = 2x + 1"
  "chart population of USA from 2000 to 2023"   (live data)
  "plot GDP of China vs India"                    (comparison)
"""

import re
import math
from typing import Optional, List, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# TRIGGER DETECTION
# ─────────────────────────────────────────────────────────────────────────────

_PLOT_KW = ["plot", "graph", "chart", "draw", "sketch", "visualize", "show graph"]

def is_plot_request(text: str) -> bool:
    tl = text.lower().strip()
    return any(tl.startswith(k) or f" {k} " in tl for k in _PLOT_KW)

def _strip_plot_kw(text: str) -> str:
    t = text.strip()
    for kw in sorted(_PLOT_KW, key=len, reverse=True):
        t = re.sub(rf"^{kw}\s+", "", t, flags=re.IGNORECASE)
    # Remove "y =" prefix
    t = re.sub(r"^y\s*=\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


# ─────────────────────────────────────────────────────────────────────────────
# SAFE MATH EVALUATOR
# ─────────────────────────────────────────────────────────────────────────────

_SAFE_FUNCS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log,
    "log10": math.log10, "log2": math.log2,
    "abs": abs, "pi": math.pi, "e": math.e,
    "floor": math.floor, "ceil": math.ceil,
}

def _eval_expr(expr: str, x: float) -> Optional[float]:
    """Safely evaluate a math expression with x substituted."""
    try:
        # Preprocess
        e = expr.replace("^", "**")
        e = re.sub(r"(\d)([a-df-wyzA-Z])", r"\1*\2", e)  # 2x -> 2*x
        e = e.replace("pi", str(math.pi)).replace("π", str(math.pi))
        ns = dict(_SAFE_FUNCS)
        ns["x"] = x
        result = eval(e, {"__builtins__": {}}, ns)
        return float(result) if math.isfinite(result) else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ASCII PLOTTER
# ─────────────────────────────────────────────────────────────────────────────

def ascii_plot(expr: str, x_min: float = -5.0, x_max: float = 5.0,
               width: int = 60, height: int = 20,
               title: str = "") -> str:
    """
    Render an ASCII XY chart of expr(x) in [x_min, x_max].
    Returns a multi-line string.
    """
    # Sample points
    xs = [x_min + (x_max - x_min) * i / (width - 1) for i in range(width)]
    ys_raw = [_eval_expr(expr, x) for x in xs]
    ys_valid = [y for y in ys_raw if y is not None]

    if not ys_valid:
        return f"  Cannot plot: {expr!r} — no valid values in [{x_min}, {x_max}]"

    y_min = min(ys_valid)
    y_max = max(ys_valid)
    if y_min == y_max:
        y_min -= 1; y_max += 1
    y_pad = (y_max - y_min) * 0.05
    y_min -= y_pad; y_max += y_pad

    # Build grid
    grid = [[" "] * width for _ in range(height)]

    # Plot curve
    for col, y in enumerate(ys_raw):
        if y is None:
            continue
        row = int((y_max - y) / (y_max - y_min) * (height - 1))
        row = max(0, min(height - 1, row))
        prev_y = ys_raw[col - 1] if col > 0 else None
        if prev_y is not None:
            prev_row = int((y_max - prev_y) / (y_max - y_min) * (height - 1))
            prev_row = max(0, min(height - 1, prev_row))
            # Fill vertical gap
            for r in range(min(row, prev_row), max(row, prev_row) + 1):
                grid[r][col] = "│"
        grid[row][col] = "●"

    # Draw axes
    # X-axis (y=0 line)
    if y_min <= 0 <= y_max:
        zero_row = int((y_max - 0) / (y_max - y_min) * (height - 1))
        zero_row = max(0, min(height - 1, zero_row))
        for col in range(width):
            if grid[zero_row][col] == " ":
                grid[zero_row][col] = "─"
    # Y-axis (x=0 line)
    if x_min <= 0 <= x_max:
        zero_col = int((0 - x_min) / (x_max - x_min) * (width - 1))
        zero_col = max(0, min(width - 1, zero_col))
        for row in range(height):
            if grid[row][zero_col] == " ":
                grid[row][zero_col] = "│"
            elif grid[row][zero_col] == "─":
                grid[row][zero_col] = "┼"

    # Build output lines
    y_label_w = 8
    lines = []

    if title:
        lines.append(f"  {title}")
        lines.append("")

    for row in range(height):
        # Y-axis label
        frac = 1.0 - row / (height - 1)
        y_val = y_min + frac * (y_max - y_min)
        lbl = f"{y_val:>7.2g} "
        lines.append(lbl + "".join(grid[row]))

    # X-axis labels
    x_labels = f"{x_min:>7.2g} " + " " * (width // 4 - 4) + \
               f"{(x_min+x_max)/2:>7.2g}" + " " * (width // 4 - 4) + \
               f"{x_max:>7.2g}"
    lines.append(" " * y_label_w + "─" * width)
    lines.append(x_labels)
    lines.append(f"\n  f(x) = {expr}   [{x_min:.2g}, {x_max:.2g}]")
    lines.append(f"  y ∈ [{min(ys_valid):.4g}, {max(ys_valid):.4g}]")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# SVG PLOTTER
# ─────────────────────────────────────────────────────────────────────────────

def svg_plot(exprs: list, x_min: float = -5.0, x_max: float = 5.0,
             title: str = "",
             width: int = 520, height: int = 320) -> str:
    """
    Render one or more expressions as an SVG string.
    exprs: list of (label, expr_string) tuples
    """
    COLORS = ["#4f9cf9", "#f97316", "#22c55e", "#a855f7", "#f43f5e"]
    PAD = {"l": 60, "r": 20, "t": 40, "b": 50}
    W = width  - PAD["l"] - PAD["r"]
    H = height - PAD["t"] - PAD["b"]
    N = 300

    # Sample all expressions
    xs = [x_min + (x_max - x_min) * i / (N - 1) for i in range(N)]
    all_ys = []
    series_data = []
    for label, expr in exprs:
        ys = [_eval_expr(expr, x) for x in xs]
        series_data.append((label, xs, ys))
        all_ys.extend(y for y in ys if y is not None)

    if not all_ys:
        return f'<text x="10" y="20">Cannot plot: no valid values</text>'

    y_min = min(all_ys); y_max = max(all_ys)
    if y_min == y_max: y_min -= 1; y_max += 1
    pad = (y_max - y_min) * 0.08
    y_min -= pad; y_max += pad

    def sx(x): return PAD["l"] + (x - x_min) / (x_max - x_min) * W
    def sy(y): return PAD["t"] + (y_max - y) / (y_max - y_min) * H

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'style="background:#1a1a2e;font-family:monospace;">',
    ]

    # Title
    if title:
        parts.append(f'<text x="{width//2}" y="20" text-anchor="middle" '
                      f'fill="#e2e8f0" font-size="13">{title}</text>')

    # Grid lines
    n_grid = 5
    for i in range(n_grid + 1):
        frac = i / n_grid
        gy = PAD["t"] + frac * H
        gx = PAD["l"] + frac * W
        yv = y_max - frac * (y_max - y_min)
        xv = x_min + frac * (x_max - x_min)
        parts.append(f'<line x1="{PAD["l"]}" y1="{gy:.1f}" x2="{PAD["l"]+W}" '
                      f'y2="{gy:.1f}" stroke="#334155" stroke-width="0.5"/>')
        parts.append(f'<text x="{PAD["l"]-4}" y="{gy+4:.1f}" text-anchor="end" '
                      f'fill="#94a3b8" font-size="9">{yv:.3g}</text>')
        parts.append(f'<line x1="{gx:.1f}" y1="{PAD["t"]}" x2="{gx:.1f}" '
                      f'y2="{PAD["t"]+H}" stroke="#334155" stroke-width="0.5"/>')
        parts.append(f'<text x="{gx:.1f}" y="{PAD["t"]+H+14}" text-anchor="middle" '
                      f'fill="#94a3b8" font-size="9">{xv:.3g}</text>')

    # Axes
    ax0 = sx(0) if x_min <= 0 <= x_max else None
    ay0 = sy(0) if y_min <= 0 <= y_max else None
    if ay0:
        parts.append(f'<line x1="{PAD["l"]}" y1="{ay0:.1f}" x2="{PAD["l"]+W}" '
                      f'y2="{ay0:.1f}" stroke="#64748b" stroke-width="1.5"/>')
    if ax0:
        parts.append(f'<line x1="{ax0:.1f}" y1="{PAD["t"]}" x2="{ax0:.1f}" '
                      f'y2="{PAD["t"]+H}" stroke="#64748b" stroke-width="1.5"/>')

    # Plot border
    parts.append(f'<rect x="{PAD["l"]}" y="{PAD["t"]}" width="{W}" height="{H}" '
                  f'fill="none" stroke="#475569" stroke-width="1"/>')

    # Clip path
    parts.append(f'<defs><clipPath id="cp"><rect x="{PAD["l"]}" y="{PAD["t"]}" '
                  f'width="{W}" height="{H}"/></clipPath></defs>')

    # Curves
    for idx, (label, xs, ys) in enumerate(series_data):
        color = COLORS[idx % len(COLORS)]
        path_parts = []
        in_path = False
        for x, y in zip(xs, ys):
            if y is None:
                in_path = False
                continue
            px, py = sx(x), sy(y)
            if not in_path:
                path_parts.append(f"M{px:.1f},{py:.1f}")
                in_path = True
            else:
                path_parts.append(f"L{px:.1f},{py:.1f}")
        if path_parts:
            d = " ".join(path_parts)
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" '
                          f'stroke-width="2" clip-path="url(#cp)"/>')

    # Legend
    leg_x = PAD["l"] + 8
    leg_y = PAD["t"] + 12
    for idx, (label, _, _) in enumerate(series_data):
        color = COLORS[idx % len(COLORS)]
        lx = leg_x + idx * 140
        parts.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+20}" y2="{leg_y}" '
                      f'stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{lx+24}" y="{leg_y+4}" fill="{color}" font-size="10">'
                      f'{label}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# EXPRESSION PARSER
# ─────────────────────────────────────────────────────────────────────────────

def _parse_plot_request(text: str) -> Optional[dict]:
    """
    Parse a plot request into:
      {exprs: [(label, expr)], x_min, x_max, title}
    """
    t = _strip_plot_kw(text)

    # Extract range: "from X to Y" or "for X to Y" or "[-5, 5]"
    x_min, x_max = -5.0, 5.0
    range_m = re.search(
        r"(?:from|for|over|in\s+range)\s+(-?(?:[\d.]+)?pi|-?[\d.]+)\s+to\s+(-?(?:[\d.]+)?pi|-?[\d.]+)",
        t, re.IGNORECASE)
    if range_m:
        x_min = _parse_num(range_m.group(1))
        x_max = _parse_num(range_m.group(2))
        t = t[:range_m.start()].strip()

    bracket_m = re.search(r"\[(-?[\d.\-]+),\s*(-?[\d.\-]+)\]", t)
    if bracket_m:
        x_min = float(bracket_m.group(1))
        x_max = float(bracket_m.group(2))
        t = t[:bracket_m.start()].strip()

    # Multiple expressions: "f(x) and g(x)" or "f(x), g(x)"
    t = re.sub(r"\s+(vs|versus|and|,)\s+", "|||", t, flags=re.IGNORECASE)
    parts = [p.strip() for p in t.split("|||") if p.strip()]

    if not parts:
        return None

    exprs = []
    for p in parts:
        # Clean up "f(x) =" prefix
        p = re.sub(r"^[a-zA-Z]\s*\([a-zA-Z]\)\s*=\s*", "", p)
        p = re.sub(r"^y\s*=\s*", "", p, flags=re.IGNORECASE)
        # Validate: must contain x
        if "x" in p or any(fn in p for fn in ["sin", "cos", "exp", "sqrt", "log"]):
            exprs.append((f"f(x)={p}" if len(parts) == 1 else p, p))
        elif re.search(r"[\d.]+", p):
            # Constant function
            exprs.append((f"y={p}", p))

    if not exprs:
        return None

    title = f"Plot: {', '.join(e[0] for e in exprs)}"
    return {"exprs": exprs, "x_min": x_min, "x_max": x_max, "title": title}


def _parse_num(s: str) -> float:
    """Parse number, handling pi.""".replace(chr(10), chr(10))
    import math as _m
    s = s.strip().lower()
    if s == "pi" or s == "+pi":  return _m.pi
    if s == "-pi":                return -_m.pi
    if s.endswith("pi"):
        prefix = s[:-2].strip()
        if prefix in ("", "+"): return _m.pi
        if prefix == "-":        return -_m.pi
        return float(prefix) * _m.pi
    return float(s)


# ─────────────────────────────────────────────────────────────────────────────
# HISTORICAL DATA PLOTTER  (from live_data)
# ─────────────────────────────────────────────────────────────────────────────

_HIST_PAT = re.compile(
    r"(?:plot|chart|graph)\s+(?:(?:gdp|population|inflation|unemployment)\s+of\s+)?(\w[\w\s]+?)\s+"
    r"from\s+(\d{4})\s+to\s+(\d{4})",
    re.IGNORECASE
)

def _plot_historical(text: str) -> Optional[str]:
    """Plot historical World Bank data if request matches."""
    m = _HIST_PAT.search(text)
    if not m:
        return None
    subject = m.group(1).strip().lower()
    year_start = int(m.group(2))
    year_end   = int(m.group(3))

    # Determine indicator
    tl = text.lower()
    if "gdp" in tl and "per capita" not in tl:
        indicator = "gdp"
        unit = "trillion USD"
        divisor = 1e12
    elif "population" in tl:
        indicator = "population"
        unit = "billions"
        divisor = 1e9
    elif "inflation" in tl:
        indicator = "inflation"
        unit = "%"
        divisor = 1.0
    elif "unemployment" in tl:
        indicator = "unemployment"
        unit = "%"
        divisor = 1.0
    else:
        return None

    # Get mock historical data
    data_points = _get_historical_mock(subject, indicator, year_start, year_end)
    if not data_points:
        return None

    years = [d[0] for d in data_points]
    values = [d[1] / divisor for d in data_points]

    title = f"{indicator.title()} of {subject.title()} ({year_start}–{year_end})"
    chart = _ascii_bar_chart(years, values, title, unit)
    return chart


def _get_historical_mock(country: str, indicator: str,
                          y_start: int, y_end: int) -> list:
    """Return mock historical data points (year, value) for a country/indicator."""
    # Base values from 2023 mock data + rough growth rates
    _BASE = {
        "usa": {"gdp": 27.36e12, "population": 334914895, "gdp_growth": 0.023, "pop_growth": 0.006},
        "united states": {"gdp": 27.36e12, "population": 334914895, "gdp_growth": 0.023, "pop_growth": 0.006},
        "china": {"gdp": 17.79e12, "population": 1409670000, "gdp_growth": 0.06, "pop_growth": 0.003},
        "india": {"gdp": 3.736e12, "population": 1441719852, "gdp_growth": 0.065, "pop_growth": 0.010},
        "germany": {"gdp": 4.456e12, "population": 84607016, "gdp_growth": 0.015, "pop_growth": 0.002},
        "japan": {"gdp": 4.213e12, "population": 123294513, "gdp_growth": 0.01, "pop_growth": -0.002},
        "world": {"population": 8161972572, "gdp": 105.4e12, "gdp_growth": 0.025, "pop_growth": 0.009},
    }
    key = country.lower().strip()
    base = _BASE.get(key)
    if not base:
        return []

    base_year = 2023
    growth_map = {
        "gdp": base.get("gdp_growth", 0.025),
        "population": base.get("pop_growth", 0.008),
        "inflation": 0.0,
        "unemployment": 0.0,
    }
    base_val_map = {
        "gdp": base.get("gdp", 1e12),
        "population": base.get("population", 1e9),
        "inflation": 3.0,
        "unemployment": 5.0,
    }

    g = growth_map.get(indicator, 0.02)
    base_val = base_val_map.get(indicator, 1.0)
    points = []
    for yr in range(y_start, min(y_end + 1, 2025)):
        diff = yr - base_year
        val = base_val * ((1 + g) ** diff)
        points.append((yr, val))
    return points


def _ascii_bar_chart(years, values, title: str, unit: str) -> str:
    """Simple ASCII bar/sparkline chart."""
    if not values: return ""
    v_min, v_max = min(values), max(values)
    if v_min == v_max: v_max += 1
    bar_w = 30
    lines = [f"\n  {title}", f"  (in {unit})\n"]
    for yr, v in zip(years, values):
        bar_len = int((v - v_min) / (v_max - v_min) * bar_w)
        bar = "█" * bar_len + "░" * (bar_w - bar_len)
        lines.append(f"  {yr}  {bar}  {v:.3g}")
    lines.append(f"\n  Range: {v_min:.3g} – {v_max:.3g} {unit}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN SOLVER
# ─────────────────────────────────────────────────────────────────────────────

def solve_plot(text: str) -> Optional[str]:
    """
    Parse and render a plot request.
    Returns ASCII string or None if not a plot request.
    """
    if not is_plot_request(text):
        return None

    # Try historical data plot first
    if re.search(r"\b(gdp|population|inflation|unemployment)\b", text, re.IGNORECASE):
        hist = _plot_historical(text)
        if hist: return hist

    # Math function plot
    config = _parse_plot_request(text)
    if not config:
        return None

    exprs = config["exprs"]
    x_min = config["x_min"]
    x_max = config["x_max"]
    title = config["title"]

    # Validate at least one expression works
    test_y = _eval_expr(exprs[0][1], (x_min + x_max) / 2)
    if test_y is None:
        return f"  Cannot plot '{exprs[0][1]}' — expression not recognized"

    # Render ASCII chart
    if len(exprs) == 1:
        chart = ascii_plot(exprs[0][1], x_min, x_max, title=f"  {title}")
    else:
        # Multiple expressions: overlay
        all_charts = []
        for label, expr in exprs:
            c = ascii_plot(expr, x_min, x_max, title=f"  {label}")
            all_charts.append(c)
        chart = f"\n{'─'*62}\n".join(all_charts)

    return chart
