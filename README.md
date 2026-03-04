# MLang — Universal Deterministic Problem Solver

A self-contained, zero-hallucination scientific calculator and knowledge engine. Every answer is computed, fetched from an authoritative source, or says it doesn't know. No guessing.

```
mlang "integrate sin(x) from 0 to pi"
→  ∫ sin(x) dx = 2

mlang "molar mass of C6H12O6"
→  180.156 g/mol

mlang "price of gold"
→  Gold (XAU): $2,651.40/troy oz  (Source: Commodity Markets)

mlang "show steps for x^2 - 5x + 6 = 0"
→  Step 1 — Factor: (x−3)(x−2) = 0
   Step 2 — x = 2 or x = 3

mlang "US inflation from 1970 to 1985"
→  1974: +11.0%   1979: +11.3%   1980: +13.5%  ...
```

---

## Install

**Requirements:** Python 3.10+

```bash
git clone https://github.com/yourname/mlang
cd mlang
bash install.sh
```

Or manually:

```bash
pip install sympy flask requests
pip install -e .
```

---

## Usage

### Command line

```bash
# One-shot query
mlang "solve x^2 - 5x + 6 = 0"

# JSON output (for scripting)
mlang --json "GDP of China in 2008"

# Interactive REPL
mlang

# Start HTTP server + Web UI
mlang --server --port 8080

# Health check (all 4 phases)
mlang --health
```

### Interactive REPL

```
mlang > let mass = 70
mlang > let v = 15
mlang > kinetic energy m=mass v=v
mlang > history
mlang > save session physics-hw
mlang > explain carnot efficiency
mlang > clear
mlang > exit
```

### HTTP API

```bash
# Start server
mlang --server --port 8080

# Query
curl -X POST http://localhost:8080/api/run \
  -H "Content-Type: application/json" \
  -d '{"code": "weather in Tokyo"}'

# Batch
curl -X POST http://localhost:8080/api/batch \
  -H "Content-Type: application/json" \
  -d '{"queries": ["molar mass H2O", "molar mass CO2"]}'

# Health
curl http://localhost:8080/api/health
```

Open `http://localhost:8080` in your browser for the Web UI.

---

## What It Can Do

### Phase 1 — Mathematics
- Calculus: `integrate x^2 * sin(x) from 0 to pi`, `derivative of x^3 * ln(x)`
- Algebra: `solve 2x^2 + 3x - 2 = 0`, `factor x^3 - 8`
- Linear algebra: `determinant of [[1,2],[3,4]]`, `eigenvalues of [[2,1],[1,2]]`
- Number theory: `prime factorization of 360`, `gcd(48, 18)`
- Statistics: `mean of [3,7,2,9,1,5]`, `standard deviation`
- Series: `sum of n^2 for n=1 to 100`, `taylor series of e^x`

### Phase 2 — Knowledge
- Chemistry: `molar mass of C6H12O6`, `balance Fe + O2 -> Fe2O3`, `pH of 0.01M HCl`
- Physics: `escape velocity`, `carnot efficiency Tc=300 Th=600`, `de broglie m=9.1e-31 v=1e6`
- Electrochemistry: `nernst equation E0=0.34 n=2 Q=0.01`, `RC time constant R=1000 C=470e-6`
- Nuclear: `radioactive decay N0=1000 t=5 T_half=3`, `binding energy A=56 Z=26`
- Aerospace: `ISA atmosphere at 10000 m`, `orbital velocity at 400 km`
- Geography: `distance from London to Paris`, `area of Brazil`

### Phase 3 — Language
- Natural language: `how fast to escape earth gravity`, `boiling point of water`
- Step-by-step: `show steps for 2x^2 + 3x - 2 = 0`, `differentiate step by step x^3 * sin(x)`
- Comparison: `which is faster sound or light`, `compare mass of Earth and Jupiter`
- Ranking: `rank elements by atomic mass: Fe Cu Au Ag`
- Unit-aware: `9.8 m/s^2 * 70 kg`, `60 mph to m/s then to km/h`
- Variables: `let g = 9.81`, then use `g` in any formula
- Explain mode: `explain carnot efficiency`, `explain escape velocity`
- Plotting: `plot sin(x) from -pi to pi`, `graph x^2 - 4x + 3`
- Batch: `calculate: molar mass H2O, molar mass CO2, molar mass NaCl`

### Phase 4 — Live Data *(requires network)*
- Exchange rates: `USD to EUR`, `convert 1000 USD to JPY`
- Stocks: `price of AAPL`, `Tesla stock price`, `S&P 500`
- Weather: `weather in London`, `forecast Paris 3 days`
- Demographics: `population of India`, `GDP of Germany`, `unemployment rate USA`
- Commodities: `price of gold`, `oil price`, `bitcoin price`
- News: `latest news`, `news about AI`
- Historical: `gold price in 2008`, `US inflation from 1970 to 1985`, `GDP of China 1990 to 2023`

---

## Live Data Setup

Live data works in **mock mode** by default (returns realistic sample data). To enable real fetching:

```bash
export MLANG_MOCK=0
mlang "price of gold"
```

No API keys needed for:
- Exchange rates (European Central Bank)
- Weather (Open-Meteo)
- Demographics (World Bank)
- News (BBC/Reuters/AP RSS)

Optional API keys (set in `~/.mlang/config.json`) for:
- Stocks: Alpha Vantage or Yahoo Finance unofficial endpoint
- Commodities: Open Exchange Rates

---

## Configuration

Settings file: `~/.mlang/config.json`

```json
{
  "server_port": 8080,
  "mock_live_data": true,
  "color": true,
  "log_level": "WARNING"
}
```

Environment variables:
```bash
MLANG_PORT=8080        # server port
MLANG_MOCK=0           # disable mock data (enable real fetching)
MLANG_NO_COLOR=1       # disable ANSI colors
MLANG_LOG_LEVEL=INFO   # log verbosity
```

CLI config:
```bash
mlang --config             # show current config
mlang --set mock_live_data=false
```

---

## File Structure

```
mlang/
├── main.py                    # Entry point (python3 main.py)
├── cli.py                     # CLI: one-shot, REPL, --server, --health
├── server_v2.py               # Flask HTTP API + Web UI
├── config.py                  # Config loader (file + env vars)
├── startup.py                 # Health check + startup banner
├── mlang_log.py               # Rotating log (~/.mlang/logs/)
├── session_store.py           # Named sessions (~/.mlang/sessions/)
├── requirements.txt
├── pyproject.toml             # pip install -e .
│
├── math_engine/
│   ├── parser.py              # 46 math domains
│   ├── units.py               # Unit conversion + dimensional analysis
│   └── steps.py               # Math step-by-step (internal)
│
├── knowledge/
│   ├── parser.py              # Knowledge router
│   ├── physics.py             # 82+ formulas, 25 constants
│   └── chemistry.py           # 118 elements, equation balancer
│
├── language/
│   ├── phase3.py              # 12 NL features
│   ├── steps.py               # Step-by-step solver
│   └── plotter.py             # ASCII plots
│
├── live_data/
│   ├── parser.py              # NL router for live queries
│   ├── client_v2.py           # HTTP client + SQLite cache
│   ├── cache_db.py            # Persistent cache
│   ├── exchange.py            # Currency exchange
│   ├── stocks.py              # Stock prices + indices
│   ├── weather.py             # Weather + forecast
│   ├── demographics.py        # Population, GDP, indicators
│   ├── commodities.py         # Metals, energy, crypto
│   ├── news.py                # Headlines
│   └── historical.py          # 50+ years of economic data
│
├── runtime/
│   └── executor.py            # Master router across all phases
│
└── tests/
    └── test_all.py            # 112 tests (stdlib unittest, no pytest needed)
```

---

## Running Tests

```bash
python3 tests/test_all.py          # all 112 tests
python3 tests/test_all.py -v       # verbose
python3 tests/test_all.py TestPhase1   # single class
```

Expected: `112/112 passing`

---

## Design Principles

**Deterministic.** Given the same input, always the same output. No language model inference in the answer path.

**Cited.** Every live data answer ends with `(Source: X | freshness | timestamp)`. Every computed answer shows the formula used.

**Honest.** If MLang doesn't know, it says so. It never guesses a number, invents a fact, or extrapolates beyond what it has.

**No dependencies beyond the list.** The entire math engine runs on sympy. The knowledge engine is embedded data. Live data uses only stdlib + requests. No CUDA, no model weights, no cloud services required.

---

## License

MIT — use freely, modify freely, ship freely.
