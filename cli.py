#!/usr/bin/env python3
"""
MLang CLI
=========
Usage:
  mlang                          # Interactive REPL
  mlang "query text"             # Direct query
  mlang --format json "query"    # JSON output
  mlang --no-color "query"       # Plain text
  mlang --version                # Show version
  mlang --help                   # Help
  mlang --capabilities           # List what MLang can do
  mlang --config                 # Show configuration
  mlang --set key=value          # Update a config value
"""

import sys
import os
import io
import json
import contextlib
import argparse
import textwrap

# Ensure mlang directory is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import cfg


# ─────────────────────────────────────────────────────────────────────────────
# ANSI COLORS
# ─────────────────────────────────────────────────────────────────────────────

class Colors:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    GREEN   = "\033[92m"
    BLUE    = "\033[94m"
    CYAN    = "\033[96m"
    YELLOW  = "\033[93m"
    RED     = "\033[91m"
    MAGENTA = "\033[95m"
    WHITE   = "\033[97m"

def _c(text: str, color: str, use_color: bool = True) -> str:
    if not use_color or not cfg.color:
        return text
    return f"{color}{text}{Colors.RESET}"


# ─────────────────────────────────────────────────────────────────────────────
# MLANG ENGINE
# ─────────────────────────────────────────────────────────────────────────────

_session = None

def _get_session():
    global _session
    if _session is None:
        from memory.memory import Memory
        from parser.parser import Parser
        from runtime.executor import Executor
        from runtime.explainer import Explainer
        from clarifier.clarifier import Clarifier
        memory   = Memory()
        parser   = Parser(memory)
        clarifier = Clarifier(memory)
        explainer = Explainer(memory)
        executor  = Executor(memory, parser, clarifier, explainer)
        _session = executor
    return _session


def run_query(text: str, output_format: str = "text") -> dict:
    """Run a single query, return dict with result, source, time_ms."""
    import time
    executor = _get_session()
    t0 = time.time()
    buf = io.StringIO()
    err = None
    result = None
    source = "unknown"

    try:
        with contextlib.redirect_stdout(buf):
            executor.run(text)
        raw = buf.getvalue().strip()
        # Strip [MLang] prefix
        lines = raw.split("\n")
        cleaned = []
        for line in lines:
            if line.startswith("[MLang] "):
                cleaned.append(line[8:])
            else:
                cleaned.append(line)
        result = "\n".join(cleaned).strip()

        # Detect source
        if any(k in text.lower() for k in ["price of", "weather", "population", "gdp", "news", " to usd", "usd to ", "stock"]):
            source = "live"
        elif any(k in text.lower() for k in ["integrate", "solve", "differentiate", "factor", "expand", "derivative"]):
            source = "math"
        elif any(k in text.lower() for k in ["element", "balance", "molar mass", "planet", "distance from", "country"]):
            source = "knowledge"
        elif any(k in text.lower() for k in ["explain", "boiling point", "how fast", "word problem"]):
            source = "language"
        else:
            source = "engine"

    except Exception as e:
        err = str(e)
        result = f"Error: {e}"

    elapsed_ms = int((time.time() - t0) * 1000)

    return {
        "query":    text,
        "result":   result or "",
        "source":   source,
        "time_ms":  elapsed_ms,
        "error":    err,
        "version":  cfg.version,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CAPABILITIES LIST
# ─────────────────────────────────────────────────────────────────────────────

CAPABILITIES = {
    "Mathematics": [
        "Arithmetic, algebra, calculus (differentiate, integrate, limits)",
        "Linear algebra (matrices, determinants, eigenvalues)",
        "Statistics, probability, combinatorics",
        "Number theory (primes, factorization, GCD/LCM)",
        "Series and sequences (Taylor, Fourier, convergence)",
        "Ordinary differential equations, Laplace transforms",
    ],
    "Physics & Science": [
        "56 physics formulas: mechanics, thermodynamics, EM, quantum, relativity",
        "All NIST physical constants (speed of light, Planck, Boltzmann...)",
        "Formula solver: give known variables → solve for unknown",
        "ISA atmosphere model (0–47 km), orbital mechanics, rocket equation",
    ],
    "Chemistry": [
        "Complete periodic table (118 elements)",
        "Chemical equation balancer (linear algebra method)",
        "Molar mass, stoichiometry, limiting reagent, percent yield",
        "pH/pOH, Henderson-Hasselbalch, Arrhenius kinetics",
        "Ideal/combined gas laws, Gibbs free energy, Nernst equation",
    ],
    "Geography & Biology": [
        "All countries: capital, area, continent",
        "200+ city distances (haversine formula)",
        "All 8 planets with physical data",
        "Biology reference values, Hardy-Weinberg, bacterial growth",
    ],
    "Medicine & Economics": [
        "BMI, BSA, Cockcroft-Gault, anion gap, corrected calcium",
        "Pharmacokinetics: half-life, clearance, steady state",
        "GDP, inflation, CAPM, Sharpe ratio, break-even analysis",
    ],
    "Language Features": [
        "Natural language robustness (loose phrasing → correct answer)",
        "Variable persistence (let x = 5 → reuse in subsequent queries)",
        "Unit-aware expressions (9.8 m/s² × 70 kg = 686 N)",
        "Word problem parser (extracts values, identifies formula, solves)",
        "Comparison/ranking (which is faster? rank by atomic mass)",
        "Explain mode (explain carnot efficiency → full derivation)",
        "Batch mode (calculate: X, Y, Z → all three results)",
        "Shorthand symbols (λ = h/mv, T = 2π√(L/g))",
    ],
    "Live Data": [
        "Exchange rates: 150+ currencies (USD, EUR, GBP, JPY, BTC...)",
        "Stock prices: 500+ companies + major indices (S&P, Dow, Nasdaq)",
        "Commodity prices: gold, silver, oil, natural gas, bitcoin",
        "Weather: current + 3-day forecast for 200+ cities",
        "Demographics: population, GDP, unemployment for 195 countries",
        "News headlines: BBC, Reuters, AP (filterable by topic)",
    ],
    "Units": [
        "80+ unit conversions across length, mass, time, temperature, speed, energy, data",
        "Conversion chains (60 mph → m/s → km/h)",
        "Multi-unit output (1 light year in km and AU)",
    ],
}


def print_capabilities(use_color: bool = True):
    print(_c("MLang Capabilities", Colors.BOLD + Colors.CYAN, use_color))
    print(_c("=" * 50, Colors.DIM, use_color))
    for domain, items in CAPABILITIES.items():
        print(_c(f"\n{domain}", Colors.BOLD + Colors.YELLOW, use_color))
        for item in items:
            print(f"  • {item}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# REPL
# ─────────────────────────────────────────────────────────────────────────────

_BANNER = """
╔═══════════════════════════════════════════════════════════╗
║  MLang  v{version}  —  Universal Deterministic Problem Solver  ║
║  Type a question, formula, or 'help' for guidance.        ║
║  Type 'exit' or Ctrl+C to quit.                           ║
╚═══════════════════════════════════════════════════════════╝
"""

_HELP_TEXT = """
MLang understands natural language, math notation, and symbols.

EXAMPLES:
  Mathematics    solve x^2 - 5x + 6 = 0
                 integrate sin(x) from 0 to pi
                 eigenvalues of [[2,1],[1,2]]

  Physics        F = ma with m=10 a=5
                 escape velocity of Earth
                 time dilation v=0.8c

  Chemistry      balance Fe + O2 -> Fe2O3
                 molar mass of C6H12O6
                 pH of 0.001 M solution

  Language       explain carnot efficiency
                 rank elements by atomic mass: Fe Cu Au Ag
                 A car travels 120km in 1.5 hours. Speed?

  Live Data      price of gold
                 weather in Tokyo
                 population of Brazil
                 USD to EUR

  Variables      let mass = 70
                 kinetic energy m=mass v=10

  Batch          calculate: molar mass H2O, molar mass CO2, molar mass NaCl

COMMANDS:
  help           Show this help
  capabilities   List everything MLang can do
  reset          Clear session variables
  exit / quit    Exit MLang
"""

_EXIT_COMMANDS = {"exit", "quit", "bye", "goodbye", "q", ":q"}


def repl(use_color: bool = True, output_format: str = "text"):
    """Interactive REPL."""
    banner = _BANNER.format(version=cfg.version)
    print(_c(banner, Colors.CYAN, use_color))

    prompt = _c("mlang", Colors.GREEN, use_color) + _c(" > ", Colors.DIM, use_color)

    while True:
        try:
            text = input(prompt).strip()
        except (KeyboardInterrupt, EOFError):
            print("\n" + _c("Goodbye.", Colors.DIM, use_color))
            break

        if not text:
            continue

        tl = text.lower().strip()

        if tl in _EXIT_COMMANDS:
            print(_c("Goodbye.", Colors.DIM, use_color))
            break

        if tl == "help":
            print(_c(_HELP_TEXT, Colors.WHITE, use_color))
            continue

        if tl == "capabilities":
            print_capabilities(use_color)
            continue

        if tl == "reset":
            global _session
            _session = None
            print(_c("Session reset.", Colors.YELLOW, use_color))
            continue

        if tl.startswith("config"):
            show_config(use_color)
            continue

        # Run query
        res = run_query(text, output_format)
        _print_result(res, output_format, use_color)


def _print_result(res: dict, fmt: str, use_color: bool):
    """Print a result dict in the requested format."""
    if fmt == "json":
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    result = res.get("result", "")
    err    = res.get("error")
    time_ms = res.get("time_ms", 0)

    if err:
        print(_c(f"Error: {err}", Colors.RED, use_color))
        return

    if not result:
        print(_c("(no result)", Colors.DIM, use_color))
        return

    # Print result lines with color
    lines = result.split("\n")
    for line in lines:
        if line.startswith("  (Source:") or line.startswith("(Source:"):
            print(_c(line, Colors.DIM, use_color))
        elif "→" in line or "=" in line[:30]:
            print(_c(line, Colors.GREEN, use_color))
        else:
            print(line)

    # Timing in REPL (dim)
    if use_color and time_ms > 0:
        print(_c(f"  [{time_ms}ms]", Colors.DIM, use_color))


def show_config(use_color: bool = True):
    print(_c("\nMLang Configuration", Colors.BOLD, use_color))
    print(_c("-" * 30, Colors.DIM, use_color))
    for k, v in cfg.as_dict().items():
        if k == "phases":
            v = str(v)
        print(f"  {k:<20} {v}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="mlang",
        description="MLang — Universal Deterministic Problem Solver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
        Examples:
          mlang "solve x^2 - 5x + 6 = 0"
          mlang "price of gold"
          mlang "weather in Tokyo"
          mlang "balance Fe + O2 -> Fe2O3"
          mlang --format json "USD to EUR"
          mlang --capabilities
          mlang                              # interactive REPL
        """),
    )

    parser.add_argument(
        "query", nargs="?", default=None,
        help="Query to run (if omitted, starts interactive REPL)"
    )
    parser.add_argument(
        "--format", "-f", choices=["text", "json"],
        default="text", help="Output format (default: text)"
    )
    parser.add_argument(
        "--no-color", action="store_true",
        help="Disable colored output"
    )
    parser.add_argument(
        "--version", "-v", action="store_true",
        help="Show version and exit"
    )
    parser.add_argument(
        "--capabilities", "-c", action="store_true",
        help="List all capabilities and exit"
    )
    parser.add_argument(
        "--config", action="store_true",
        help="Show current configuration"
    )
    parser.add_argument(
        "--set", metavar="KEY=VALUE", dest="set_cfg",
        help="Set a configuration value (e.g. --set server_port=9000)"
    )
    parser.add_argument(
        "--server", "-s", action="store_true",
        help="Start HTTP server instead of REPL"
    )
    parser.add_argument(
        "--port", "-p", type=int, default=None,
        help="Server port (default: 8000)"
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Reset session state"
    )

    args = parser.parse_args()

    use_color = not args.no_color

    # --version
    if args.version:
        print(f"MLang {cfg.version}")
        return

    # --capabilities
    if args.capabilities:
        print_capabilities(use_color)
        return

    # --config
    if args.config:
        show_config(use_color)
        return

    # --set
    if args.set_cfg:
        try:
            key, val = args.set_cfg.split("=", 1)
            cfg.save({key.strip(): val.strip()})
            print(f"Set {key.strip()} = {val.strip()}")
        except ValueError:
            print("Usage: --set key=value")
        return

    # --server
    if args.server:
        port = args.port or cfg.server_port
        print(f"Starting MLang server on http://{cfg.server_host}:{port}")
        import server as srv
        srv.run(host=cfg.server_host, port=port)
        return

    # Direct query
    if args.query:
        res = run_query(args.query, args.format)
        _print_result(res, args.format, use_color)
        return

    # Interactive REPL
    repl(use_color=use_color, output_format=args.format)


if __name__ == "__main__":
    main()

# ═════════════════════════════════════════════════════════════════════════════
# CLI PATCH — Phase 5 additions
# ═════════════════════════════════════════════════════════════════════════════

import re as _re

# ── Query history ─────────────────────────────────────────────────────────────
_query_history: list = []           # list of (query, result) tuples
_MAX_HISTORY = 100

def _record_history(query: str, result: str):
    _query_history.append((query, result))
    if len(_query_history) > _MAX_HISTORY:
        _query_history.pop(0)


def _show_history(n: int = 20, use_color: bool = True):
    if not _query_history:
        print(_c("  (no history yet)", Colors.DIM, use_color))
        return
    items = _query_history[-n:]
    for i, (q, r) in enumerate(items, len(_query_history) - len(items) + 1):
        first = r.split("\n")[0][:55] if r else "(no output)"
        print(_c(f"  {i:>3}. ", Colors.DIM, use_color)
              + _c(q, Colors.WHITE, use_color)
              + _c(f"  → {first}", Colors.DIM, use_color))


# ── Session variable injection ────────────────────────────────────────────────
def _inject_cli_vars(text: str, variables: dict) -> str:
    """Substitute variable names: handles both standalone and after-= positions."""
    result = text
    for name, val in sorted(variables.items(), key=lambda x: -len(x[0])):
        if name == "result":
            continue
        val_str = str(val) if not isinstance(val, float) else f"{val:g}"
        # After = (value position): m=mass -> m=70
        result = _re.sub(
            rf"(?<=[=])\b{_re.escape(name)}\b(?![=\w])",
            val_str, result
        )
        # Standalone position
        result = _re.sub(
            rf"(?<![=\w])\b{_re.escape(name)}\b(?!=)",
            val_str, result
        )
    return result


# ── REPL special commands ─────────────────────────────────────────────────────
def _handle_repl_special(text: str, variables: dict,
                         use_color: bool, output_format: str) -> bool:
    """
    Handle special REPL commands. Returns True if handled, False otherwise.
    """
    tl = text.strip().lower()

    # history [n]
    if tl == "history" or tl.startswith("history "):
        parts = tl.split()
        n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 20
        _show_history(n, use_color)
        return True

    # clear / cls
    if tl in ("clear", "cls"):
        print("\033[2J\033[H", end="")    # ANSI clear screen
        return True

    # vars / variables
    if tl in ("vars", "variables", "env"):
        if not variables:
            print(_c("  (no variables set)", Colors.DIM, use_color))
        else:
            for k, v in sorted(variables.items()):
                if k != "result":
                    print(f"  {_c(k, Colors.CYAN, use_color)} = {v}")
        return True

    # save session <name>
    m = _re.match(r"save\s+session\s+(?:as\s+)?[\"']?(.+?)[\"']?$", tl)
    if m:
        name = m.group(1).strip()
        try:
            from session_store import save_session
            path = save_session(name, variables)
            print(_c(f"  Session saved: {name}", Colors.GREEN, use_color))
        except Exception as e:
            print(_c(f"  Error saving session: {e}", Colors.RED, use_color))
        return True

    # load session <name>
    m = _re.match(r"load\s+session\s+[\"']?(.+?)[\"']?$", tl)
    if m:
        name = m.group(1).strip()
        try:
            from session_store import load_session
            loaded = load_session(name)
            if loaded:
                variables.update(loaded)
                print(_c(f"  Session loaded: {name} ({len(loaded)} variables)",
                         Colors.GREEN, use_color))
                for k, v in loaded.items():
                    print(f"    {k} = {v}")
            else:
                print(_c(f"  Session not found: {name}", Colors.YELLOW, use_color))
        except Exception as e:
            print(_c(f"  Error loading session: {e}", Colors.RED, use_color))
        return True

    # sessions / list sessions
    if tl in ("sessions", "list sessions"):
        try:
            from session_store import list_sessions
            items = list_sessions()
            if not items:
                print(_c("  (no saved sessions)", Colors.DIM, use_color))
            else:
                for s in items:
                    vnames = ", ".join(s["variables"][:5])
                    print(f"  {_c(s['name'], Colors.CYAN, use_color):<25} "
                          f"  {_c(vnames, Colors.DIM, use_color)}")
        except Exception as e:
            print(_c(f"  {e}", Colors.RED, use_color))
        return True

    return False


# ── Patched repl ──────────────────────────────────────────────────────────────
def repl_v2(use_color: bool = True, output_format: str = "text"):
    """
    Phase 5 REPL with:
      - history (up to 100 queries, 'history' command, ↑/↓ navigation)
      - clear / cls  — clear screen
      - vars         — show all set variables
      - save session <name>  /  load session <name>  /  sessions
      - variable injection in queries (let x=5 then 'f=ma m=x a=9.8')
      - save session, load session, list sessions
    """
    from startup import print_banner
    print_banner(use_color=use_color)
    _setup_readline()   # tab completion + persistent history

    prompt = _c("mlang", Colors.GREEN, use_color) + _c(" > ", Colors.DIM, use_color)

    # Get reference to the session variables dict
    def _get_vars():
        executor = _get_session()
        try:
            return executor.memory.variables
        except Exception:
            return {}

    while True:
        try:
            text = input(prompt).strip()
        except (KeyboardInterrupt, EOFError):
            print_shutdown(use_color)
            break

        if not text:
            continue

        tl = text.lower().strip()

        # Exit
        if tl in _EXIT_COMMANDS:
            print_shutdown(use_color)
            break

        # Help
        if tl == "help":
            _print_extended_help(use_color)
            continue

        # Capabilities
        if tl == "capabilities":
            print_capabilities(use_color)
            continue

        # Reset
        if tl == "reset":
            global _session
            _session = None
            _query_history.clear()
            print(_c("  Session reset.", Colors.YELLOW, use_color))
            continue

        # Config
        if tl.startswith("config"):
            show_config(use_color)
            continue

        # All other special commands
        variables = _get_vars()
        if _handle_repl_special(text, variables, use_color, output_format):
            continue

        # Inject variables into query text
        injected = _inject_cli_vars(text, variables)

        # Add to readline history
        try:
            import readline
            readline.add_history(text)
        except ImportError:
            pass

        # Run query
        res = run_query(injected, output_format)
        _record_history(text, res.get("result", ""))
        _print_result(res, output_format, use_color)


def _print_extended_help(use_color: bool = True):
    help_text = """
  MLang — Commands
  ────────────────────────────────────────────────────────

  Any natural language question, formula, or expression.

  Math & Science
    integrate sin(x) from 0 to pi          Calculus
    solve x^2 - 5x + 6 = 0                 Algebra
    balance Fe + O2 -> Fe2O3               Chemistry
    weather in London                       Live data
    price of gold                           Live data

  Variables
    let mass = 70                           Define a variable
    let v = 15                              Define another
    kinetic energy m=mass v=v              Use them in a query
    vars                                   Show all variables

  Session
    save session <name>                    Save variables to disk
    load session <name>                    Restore saved session
    sessions                               List saved sessions
    reset                                  Clear session

  Navigation
    history [n]                            Show last n queries
    clear                                  Clear screen
    help                                   This message
    exit / quit                            Exit MLang
"""
    print(_c(help_text, Colors.WHITE, use_color))


def print_shutdown(use_color: bool = True):
    print(_c("\nGoodbye.", Colors.DIM, use_color))


# ── Patched main ──────────────────────────────────────────────────────────────
_orig_main = main

def main():
    """Phase 5 entry point with all features."""
    import argparse, sys

    parser = argparse.ArgumentParser(
        prog="mlang",
        description="MLang — Universal Deterministic Problem Solver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  mlang "price of gold"
  mlang "integrate sin(x) from 0 to pi"
  mlang "weather in Tokyo"
  mlang --json "molar mass H2O"
  mlang --server --port 8080
  mlang                        (interactive REPL)
""",
    )
    parser.add_argument("query", nargs="?", help="Query to run (omit for REPL)")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    parser.add_argument("--json", action="store_true",
                        help="Shorthand for --format json")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--version", "-v", action="store_true")
    parser.add_argument("--capabilities", action="store_true")
    parser.add_argument("--config", action="store_true")
    parser.add_argument("--set", metavar="KEY=VALUE", dest="set_config")
    parser.add_argument("--server", "-s", action="store_true",
                        help="Start HTTP server")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reset", action="store_true",
                        help="Reset session state")
    parser.add_argument("--health", action="store_true",
                        help="Run health check and exit")
    parser.add_argument("--history", action="store_true",
                        help="Show recent query history")

    args = parser.parse_args()

    use_color = not args.no_color
    fmt = "json" if args.json else args.format

    if args.version:
        print(f"MLang v{cfg.version or '5.0.0'}")
        return

    if args.capabilities:
        print_capabilities(use_color)
        return

    if args.config:
        show_config(use_color)
        return

    if args.set_config:
        try:
            k, v = args.set_config.split("=", 1)
            cfg.save({k.strip(): v.strip()})
            print(f"Config updated: {k.strip()} = {v.strip()}")
        except ValueError:
            print("Usage: --set key=value", file=sys.stderr)
        return

    if args.health:
        from startup import health_check
        hc = health_check(use_color=use_color)
        import json as _json
        print(_json.dumps(hc, indent=2))
        return

    if args.reset:
        global _session
        _session = None
        print(_c("Session reset.", Colors.YELLOW, use_color))
        return

    if args.server:
        port = args.port or cfg.server_port or 8080
        from startup import print_banner
        print_banner(port=port, use_color=use_color)
        try:
            import server_v2
            from mlang_log import log_startup
            log_startup(VERSION, port, mock=True)
            server_v2.start(port=port)
        except ImportError:
            print("Flask not installed. Run: pip install flask", file=sys.stderr)
        return

    if args.history:
        _show_history(use_color=use_color)
        return

    if args.query:
        res = run_query(args.query, fmt)
        _record_history(args.query, res.get("result", ""))
        _print_result(res, fmt, use_color)
        return

    # Interactive REPL
    repl_v2(use_color=use_color, output_format=fmt)


# ─────────────────────────────────────────────────────────────────────────────
# AUTOCOMPLETE — Phase 6 addition
# ─────────────────────────────────────────────────────────────────────────────

def _build_corpus():
    """Build autocomplete corpus from known queries, formulas, elements."""
    corpus = [
        "show steps for ", "step by step: ", "explain ",
        "plot ", "graph ", "bar chart: ", "histogram of ", "scatter: ",
        "weather in ", "population of ", "GDP of ", "GDP per capita of ",
        "price of ", "exchange rate ", "convert ", "inflation ",
        "unemployment rate ", "news about ", "latest news",
        "molar mass of ", "balance ", "element ",
        "integrate ", "differentiate ", "solve ", "simplify ", "factor ",
        "taylor series of ", "sum of ", "partial fractions ",
        "distance from ", "ISA atmosphere at ",
        "gold price from ", "oil price from ", "GDP of USA from ",
        "population of China from ", "inflation in USA from ",
        "solve x^2 - 5x + 6 = 0", "integrate sin(x) from 0 to pi",
        "plot sin(x) from -pi to pi", "plot sin(x) and cos(x) from -pi to pi",
        "weather in London", "weather in Tokyo", "weather in New York",
        "population of India", "GDP of USA", "price of gold",
        "price of AAPL", "Tesla stock price", "S&P 500",
        "molar mass of H2O", "molar mass of CO2", "balance Fe + O2 -> Fe2O3",
        "element gold", "element carbon", "element iron",
        "explain carnot efficiency", "explain escape velocity",
        "history", "vars", "clear", "reset", "sessions",
        "save session ", "load session ", "help", "exit",
    ]
    try:
        from knowledge.chemistry import ELEMENTS
        for e in ELEMENTS:
            corpus.append(f"element {e[2].lower()}")
    except Exception:
        pass
    try:
        from knowledge.physics import FORMULAS
        for fname in FORMULAS:
            corpus.append(fname.replace("_", " "))
    except Exception:
        pass
    return corpus


_AUTOCOMPLETE_CORPUS = _build_corpus()


def _rl_completer(text, state):
    """readline tab completer."""
    matches = [c for c in _AUTOCOMPLETE_CORPUS
               if c.lower().startswith(text.lower())]
    try:
        return matches[state]
    except IndexError:
        return None


def _setup_readline():
    """Configure readline with tab completion + persistent history."""
    try:
        import readline
        from pathlib import Path
        hist_file = Path.home() / ".mlang" / "repl_history"
        hist_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            readline.read_history_file(str(hist_file))
        except FileNotFoundError:
            pass
        readline.set_history_length(500)
        readline.set_completer(_rl_completer)
        # macOS uses libedit, Linux uses GNU readline
        doc = getattr(readline, "__doc__", "") or ""
        if "libedit" in doc:
            readline.parse_and_bind("bind ^I rl_complete")
        else:
            readline.parse_and_bind("tab: complete")
        import atexit
        atexit.register(readline.write_history_file, str(hist_file))
        return True
    except Exception:
        return False

