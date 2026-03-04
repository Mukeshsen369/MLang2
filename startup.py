"""
MLang Startup Banner & Health Check
=====================================
Verifies all 4 phases load cleanly and prints a status banner.

Usage:
  from startup import print_banner, health_check
"""

import sys
import time
from typing import Optional

VERSION = "5.0.0"

_PHASES = [
    (1, "Mathematics",  "math_engine.parser",    "solve_math"),
    (2, "Knowledge",    "knowledge.parser",       "solve_knowledge"),
    (3, "Language",     "language.phase3",        "solve_phase3"),
    (4, "Live Data",    "live_data.parser",       "solve_live"),
]

ANSI = {
    "green":  "\033[92m",
    "yellow": "\033[93m",
    "red":    "\033[91m",
    "cyan":   "\033[96m",
    "bold":   "\033[1m",
    "dim":    "\033[2m",
    "reset":  "\033[0m",
}

def _c(text, *codes, use_color=True):
    if not use_color:
        return text
    prefix = "".join(ANSI.get(c, "") for c in codes)
    return f"{prefix}{text}{ANSI['reset']}"


def health_check(use_color: bool = True) -> dict:
    """
    Import-test all 4 phases. Returns:
      {
        "ok": bool,
        "phases": {1: {"ok": True, "ms": 45}, ...},
        "version": "5.0.0",
        "mock_mode": bool,
      }
    """
    results = {}
    all_ok = True

    for phase_num, name, module, fn_name in _PHASES:
        t0 = time.time()
        ok = False
        try:
            mod = __import__(module, fromlist=[fn_name])
            getattr(mod, fn_name)       # verify callable exists
            ok = True
        except Exception as e:
            ok = False
        ms = int((time.time() - t0) * 1000)
        results[phase_num] = {"name": name, "ok": ok, "ms": ms}
        if not ok:
            all_ok = False

    # Check mock mode
    mock_mode = True
    try:
        from live_data.client import MOCK_MODE
        mock_mode = MOCK_MODE
    except Exception:
        pass

    return {
        "ok": all_ok,
        "phases": results,
        "version": VERSION,
        "mock_mode": mock_mode,
    }


def print_banner(port: Optional[int] = None, use_color: bool = True):
    """Print the MLang startup banner with phase status."""
    hc = health_check(use_color=use_color)

    width = 58
    bar   = "─" * width
    dbar  = "═" * width

    print()
    print(_c(f"╔{dbar}╗", "cyan", use_color=use_color))
    title = f"  MLang  v{VERSION}  —  Universal Deterministic Problem Solver  "
    print(_c(f"║{title:<{width}}║", "cyan", "bold", use_color=use_color))
    print(_c(f"╚{dbar}╝", "cyan", use_color=use_color))
    print()

    # Phase status
    for phase_num, info in hc["phases"].items():
        name   = info["name"]
        ok     = info["ok"]
        ms     = info["ms"]
        symbol = _c("✓", "green", use_color=use_color) if ok \
                 else _c("✗", "red",   use_color=use_color)
        status = _c("ready", "green", use_color=use_color) if ok \
                 else _c("FAILED", "red", use_color=use_color)
        ms_str = _c(f"({ms}ms)", "dim", use_color=use_color)
        label  = f"Phase {phase_num} ({name})"
        print(f"  {symbol}  {label:<28}  {status}  {ms_str}")

    # Mock mode indicator
    if hc["mock_mode"]:
        note = _c("(mock data — set MLANG_MOCK=0 for live)", "dim", use_color=use_color)
        print(f"\n  Live Data:  {_c('mock mode', 'yellow', use_color=use_color)}  {note}")
    else:
        print(f"\n  Live Data:  {_c('live', 'green', use_color=use_color)}")

    # Server URL
    if port:
        url = _c(f"http://localhost:{port}", "cyan", use_color=use_color)
        print(f"  Server:     {url}")

    print()
    if not hc["ok"]:
        print(_c("  ⚠  One or more phases failed to load.", "red", "bold",
                 use_color=use_color))
        print()

    return hc


def print_shutdown(use_color: bool = True):
    print(_c("\nMLang shutting down. Goodbye.", "dim", use_color=use_color))
