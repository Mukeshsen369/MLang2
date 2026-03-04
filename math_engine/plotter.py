"""
MLang Plotting Engine
=====================
Pure Python plotting — no matplotlib needed.
Produces ASCII charts (terminal) and SVG (web UI / file).

Triggers:
  "plot sin(x) from -pi to pi"
  "graph x^2 - 4 from -3 to 3"
  "plot sin(x) and cos(x)"
  "bar chart: A=10, B=25, C=15"
  "histogram of 1,2,2,3,3,3,4,4,5"
  "scatter: (1,2),(3,4),(5,1)"
  "GDP of USA from 2000 to 2023"     (data series)
"""

import re
import math
from typing import Optional, List, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# TRIGGER DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def detect_plot_query(text: str) -> Optional[dict]:
    """Parse a plot query into a spec dict or return None."""
    t = text.strip()
    tl = t.lower()

    # Bar chart: "bar chart: A=10, B=25"
    if re.search(r"bar\s+chart", tl):
        m = re.findall(r"([A-Za-z][A-Za-z0-9_\s]*)\s*=\s*([\d.+-]+)", t)
        if m:
            return {"type": "bar", "data": [(k.strip(), float(v)) for k,v in m]}

    # Histogram: "histogram of 1,2,2,3,3"
    m = re.search(r"histogram\s+(?:of\s+)?([\d,.\s]+)", tl)
    if m:
        vals = [float(x.strip()) for x in m.group(1).split(",") if x.strip()]
        return {"type": "histogram", "data": vals}

    # Scatter: "scatter: (1,2),(3,4)"
    if "scatter" in tl:
        pts = re.findall(r"\(\s*([\d.+-]+)\s*,\s*([\d.+-]+)\s*\)", t)
        if pts:
            return {"type": "scatter", "data": [(float(x), float(y)) for x,y in pts]}

    # Function plot(s): "plot sin(x) and cos(x) from -pi to pi"
    m_fn = re.search(
        r"(?:plot|graph|draw|sketch|visualize)\s+(.+?)(?:\s+from\s+([\S]+)\s+to\s+([\S]+))?$",
        t, re.IGNORECASE
    )
    if m_fn:
        expr_part = m_fn.group(1).strip()
        x_min_str = m_fn.group(2)
        x_max_str = m_fn.group(3)

        # Parse bounds
        try:
            x_min = _eval_bound(x_min_str) if x_min_str else -6.28
            x_max = _eval_bound(x_max_str) if x_max_str else 6.28
        except Exception:
            x_min, x_max = -6.28, 6.28

        # Split multiple functions "sin(x) and cos(x)"
        fns_raw = re.split(r"\s+and\s+|\s*,\s*", expr_part, flags=re.IGNORECASE)
        fns = [f.strip() for f in fns_raw if f.strip()]

        return {"type": "function", "exprs": fns, "xmin": x_min, "xmax": x_max}

    return None


def _eval_bound(s: str) -> float:
    s = s.strip()
    s = s.replace("pi", str(math.pi)).replace("e", str(math.e))
    s = s.replace("^", "**")
    return float(eval(s, {"__builtins__": {}}, {"sqrt": math.sqrt, "pi": math.pi, "e": math.e}))


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION EVALUATOR
# ─────────────────────────────────────────────────────────────────────────────

def _safe_eval_fn(expr: str, x: float) -> Optional[float]:
    """Evaluate a math expression string at x."""
    expr = (expr
            .replace("^", "**")
            .replace("pi", str(math.pi))
            .replace("e^", f"{math.e}**"))
    safe_globals = {"__builtins__": {}}
    safe_locals = {
        "x": x, "pi": math.pi, "e": math.e,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "asin": math.asin, "acos": math.acos, "atan": math.atan,
        "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
        "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
        "exp": math.exp, "abs": abs, "floor": math.floor, "ceil": math.ceil,
    }
    try:
        result = eval(expr, safe_globals, safe_locals)
        if isinstance(result, (int, float)) and math.isfinite(result):
            return float(result)
    except Exception:
        pass
    return None


def _sample_fn(expr: str, x_min: float, x_max: float, n: int = 200) -> List[Tuple[float, Optional[float]]]:
    """Sample function at n points."""
    pts = []
    step = (x_max - x_min) / (n - 1)
    for i in range(n):
        x = x_min + i * step
        y = _safe_eval_fn(expr, x)
        pts.append((x, y))
    return pts


# ─────────────────────────────────────────────────────────────────────────────
# ASCII CHART
# ─────────────────────────────────────────────────────────────────────────────

def _ascii_function_plot(exprs: List[str], x_min: float, x_max: float,
                          width: int = 72, height: int = 24) -> str:
    """Render function(s) as ASCII art."""
    CHARS = ["*", "+", "o", "#", "@"]

    all_series = [_sample_fn(e, x_min, x_max, width) for e in exprs]

    # Find y range
    all_y = [y for series in all_series for _, y in series if y is not None]
    if not all_y:
        return "No plottable values in range."
    y_min, y_max = min(all_y), max(all_y)
    if y_max == y_min:
        y_min -= 1; y_max += 1
    y_pad = (y_max - y_min) * 0.08
    y_min -= y_pad; y_max += y_pad

    # Build grid
    grid = [[" "] * width for _ in range(height)]

    def to_row(y):
        return int((y_max - y) / (y_max - y_min) * (height - 1))

    # Draw axes
    zero_row = to_row(0) if y_min <= 0 <= y_max else None
    zero_col = int((-x_min) / (x_max - x_min) * (width - 1)) if x_min <= 0 <= x_max else None

    if zero_row is not None and 0 <= zero_row < height:
        for c in range(width):
            grid[zero_row][c] = "─"
    if zero_col is not None and 0 <= zero_col < width:
        for r in range(height):
            grid[r][zero_col] = "│"
    if zero_row is not None and zero_col is not None:
        if 0 <= zero_row < height and 0 <= zero_col < width:
            grid[zero_row][zero_col] = "┼"

    # Plot each series
    for si, series in enumerate(all_series):
        ch = CHARS[si % len(CHARS)]
        prev_row = None
        for ci, (x, y) in enumerate(series):
            if y is None or ci >= width:
                prev_row = None
                continue
            row = to_row(y)
            if 0 <= row < height:
                # Draw vertical line between prev and current for continuity
                if prev_row is not None:
                    r_lo, r_hi = min(row, prev_row), max(row, prev_row)
                    for r in range(r_lo, r_hi + 1):
                        if grid[r][ci] in (" ", "─", "│", "┼"):
                            grid[r][ci] = ch
                else:
                    grid[row][ci] = ch
            prev_row = row

    # Build output
    lines = []
    label_w = 8
    y_ticks = [y_max, (y_max + y_min) / 2, y_min]
    tick_rows = [0, height // 2, height - 1]

    for r, row in enumerate(grid):
        label = ""
        if r in tick_rows:
            idx = tick_rows.index(r)
            label = f"{y_ticks[idx]:>{label_w - 1}.3g} "
        else:
            label = " " * label_w
        lines.append(label + "".join(row))

    # X-axis labels
    x_lo = f"{x_min:.3g}"
    x_mid = f"{(x_min + x_max) / 2:.3g}"
    x_hi = f"{x_max:.3g}"
    mid_pos = label_w + width // 2 - len(x_mid) // 2
    x_line = " " * label_w + x_lo + " " * (mid_pos - label_w - len(x_lo)) + x_mid
    x_line += " " * (label_w + width - len(x_line) - len(x_hi)) + x_hi
    lines.append(x_line)

    # Legend
    legend = "  ".join(f"{CHARS[i % len(CHARS)]} = {e}" for i, e in enumerate(exprs))
    lines.append(f"\n  Legend: {legend}")

    return "\n".join(lines)


def _ascii_bar_chart(data: List[Tuple[str, float]], width: int = 50) -> str:
    """ASCII horizontal bar chart."""
    if not data:
        return "No data."
    max_val = max(abs(v) for _, v in data)
    max_label = max(len(k) for k, _ in data)
    lines = []
    for label, val in data:
        bar_len = int(abs(val) / max_val * width) if max_val else 0
        bar = "█" * bar_len
        lines.append(f"  {label:>{max_label}}  {bar}  {val:g}")
    return "\n".join(lines)


def _ascii_histogram(data: List[float], bins: int = 10, width: int = 50) -> str:
    """ASCII histogram."""
    if not data:
        return "No data."
    mn, mx = min(data), max(data)
    if mx == mn:
        return f"All values = {mn}"
    bin_size = (mx - mn) / bins
    counts = [0] * bins
    for v in data:
        b = min(int((v - mn) / bin_size), bins - 1)
        counts[b] += 1
    max_count = max(counts) or 1
    lines = [f"  n={len(data)}  range=[{mn:g}, {mx:g}]  bins={bins}"]
    for i, c in enumerate(counts):
        lo = mn + i * bin_size
        hi = lo + bin_size
        bar = "█" * int(c / max_count * width)
        lines.append(f"  [{lo:6.3g},{hi:6.3g})  {bar}  {c}")
    return "\n".join(lines)


def _ascii_scatter(data: List[Tuple[float, float]], width: int = 60, height: int = 20) -> str:
    """ASCII scatter plot."""
    if not data:
        return "No data."
    xs = [p[0] for p in data]
    ys = [p[1] for p in data]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_max == x_min: x_min -= 1; x_max += 1
    if y_max == y_min: y_min -= 1; y_max += 1

    grid = [[" "] * width for _ in range(height)]
    for px, py in data:
        c = int((px - x_min) / (x_max - x_min) * (width - 1))
        r = int((y_max - py) / (y_max - y_min) * (height - 1))
        if 0 <= r < height and 0 <= c < width:
            grid[r][c] = "●"

    lines = []
    for r, row in enumerate(grid):
        if r == 0:
            lines.append(f"  {y_max:6.3g} │" + "".join(row))
        elif r == height - 1:
            lines.append(f"  {y_min:6.3g} │" + "".join(row))
        else:
            lines.append(f"         │" + "".join(row))
    lines.append(f"         └" + "─" * width)
    lines.append(f"  {x_min:6.3g}" + " " * (width // 2 - 6) + f"{x_max:6.3g}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# SVG CHART  (returned as string, rendered in web UI)
# ─────────────────────────────────────────────────────────────────────────────

def _svg_function_plot(exprs: List[str], x_min: float, x_max: float,
                        w: int = 600, h: int = 350) -> str:
    """Generate SVG for function plot(s)."""
    COLORS = ["#4FC3F7", "#81C784", "#FFB74D", "#F06292", "#CE93D8"]
    PAD = {"l": 55, "r": 15, "t": 20, "b": 45}
    pw = w - PAD["l"] - PAD["r"]
    ph = h - PAD["t"] - PAD["b"]

    all_series = [_sample_fn(e, x_min, x_max, 300) for e in exprs]
    all_y = [y for s in all_series for _, y in s if y is not None]
    if not all_y:
        return "<svg><text>No data</text></svg>"
    y_min, y_max = min(all_y), max(all_y)
    if y_max == y_min:
        y_min -= 1; y_max += 1
    pad_y = (y_max - y_min) * 0.08
    y_min -= pad_y; y_max += pad_y

    def cx(xv): return PAD["l"] + (xv - x_min) / (x_max - x_min) * pw
    def cy(yv): return PAD["t"] + (y_max - yv) / (y_max - y_min) * ph

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'style="background:#1a1a2e;font-family:monospace;font-size:11px">']

    # Grid lines
    for yt in [y_min, (y_min+y_max)/2, y_max]:
        y = cy(yt)
        parts.append(f'<line x1="{PAD["l"]}" y1="{y:.1f}" x2="{PAD["l"]+pw}" y2="{y:.1f}" '
                     f'stroke="#333" stroke-width="1"/>')
        parts.append(f'<text x="{PAD["l"]-5}" y="{y+4:.1f}" fill="#888" text-anchor="end">{yt:.3g}</text>')

    for xt in [x_min, (x_min+x_max)/2, x_max]:
        x = cx(xt)
        parts.append(f'<line x1="{x:.1f}" y1="{PAD["t"]}" x2="{x:.1f}" y2="{PAD["t"]+ph}" '
                     f'stroke="#333" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{h-8}" fill="#888" text-anchor="middle">{xt:.3g}</text>')

    # Axes
    if y_min <= 0 <= y_max:
        y0 = cy(0)
        parts.append(f'<line x1="{PAD["l"]}" y1="{y0:.1f}" x2="{PAD["l"]+pw}" y2="{y0:.1f}" '
                     f'stroke="#555" stroke-width="1.5"/>')
    if x_min <= 0 <= x_max:
        x0 = cx(0)
        parts.append(f'<line x1="{x0:.1f}" y1="{PAD["t"]}" x2="{x0:.1f}" y2="{PAD["t"]+ph}" '
                     f'stroke="#555" stroke-width="1.5"/>')

    # Plot each function
    for si, (series, expr) in enumerate(zip(all_series, exprs)):
        color = COLORS[si % len(COLORS)]
        points = []
        for x, y in series:
            if y is not None:
                points.append(f"{cx(x):.1f},{cy(y):.1f}")
            elif points:
                if len(points) > 1:
                    parts.append(f'<polyline points="{" ".join(points)}" '
                                 f'fill="none" stroke="{color}" stroke-width="2"/>')
                points = []
        if len(points) > 1:
            parts.append(f'<polyline points="{" ".join(points)}" '
                         f'fill="none" stroke="{color}" stroke-width="2"/>')

    # Legend
    for i, expr in enumerate(exprs):
        lx = PAD["l"] + i * 160
        parts.append(f'<line x1="{lx}" y1="12" x2="{lx+20}" y2="12" '
                     f'stroke="{COLORS[i % len(COLORS)]}" stroke-width="2"/>')
        parts.append(f'<text x="{lx+25}" y="16" fill="#ccc">{expr}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bar_chart(data: List[Tuple[str, float]], w: int = 500, h: int = 300) -> str:
    """SVG bar chart."""
    if not data: return "<svg><text>No data</text></svg>"
    PAD = {"l": 40, "r": 20, "t": 20, "b": 50}
    pw = w - PAD["l"] - PAD["r"]
    ph = h - PAD["t"] - PAD["b"]
    COLORS = ["#4FC3F7","#81C784","#FFB74D","#F06292","#CE93D8","#80DEEA"]

    max_val = max(abs(v) for _,v in data) or 1
    bar_w = pw / len(data) * 0.7
    gap   = pw / len(data) * 0.3 / 2

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'style="background:#1a1a2e;font-family:monospace;font-size:11px">']

    base_y = PAD["t"] + ph
    for i, (label, val) in enumerate(data):
        bar_h = abs(val) / max_val * ph
        x = PAD["l"] + i * (pw / len(data)) + gap
        y = base_y - bar_h
        color = COLORS[i % len(COLORS)]
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
                     f'fill="{color}" rx="3"/>')
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{base_y + 15}" fill="#888" '
                     f'text-anchor="middle">{label}</text>')
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{y - 4:.1f}" fill="#ccc" '
                     f'text-anchor="middle">{val:g}</text>')

    # Baseline
    parts.append(f'<line x1="{PAD["l"]}" y1="{base_y}" x2="{w - PAD["r"]}" y2="{base_y}" '
                 f'stroke="#555" stroke-width="1.5"/>')
    parts.append("</svg>")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def solve_plot(text: str, output: str = "ascii") -> Optional[str]:
    """
    Parse and render a plot query.
    output: "ascii" (terminal), "svg" (web UI)
    Returns rendered string or None.
    """
    spec = detect_plot_query(text)
    if not spec:
        return None

    kind = spec["type"]

    if kind == "function":
        exprs = spec["exprs"]
        x_min, x_max = spec["xmin"], spec["xmax"]
        if output == "svg":
            svg = _svg_function_plot(exprs, x_min, x_max)
            return f"__SVG__\n{svg}"
        else:
            header = f"  Plot of {', '.join(exprs)}  [{x_min:.3g}, {x_max:.3g}]\n"
            return header + _ascii_function_plot(exprs, x_min, x_max)

    elif kind == "bar":
        data = spec["data"]
        if output == "svg":
            svg = _svg_bar_chart(data)
            return f"__SVG__\n{svg}"
        else:
            header = "  Bar Chart\n"
            return header + _ascii_bar_chart(data)

    elif kind == "histogram":
        data = spec["data"]
        header = "  Histogram\n"
        return header + _ascii_histogram(data)

    elif kind == "scatter":
        data = spec["data"]
        header = "  Scatter Plot\n"
        return header + _ascii_scatter(data)

    return None
