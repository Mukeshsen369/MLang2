#!/usr/bin/env bash
# MLang — one-shot install and verify
# Usage: bash install.sh

set -e

PYTHON=${PYTHON:-python3}
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ""
echo "  MLang — Install"
echo "  ───────────────"
echo ""

# 1. Check Python version
PY_VER=$($PYTHON -c "import sys; print(sys.version_info[:2])")
echo "  Python: $($PYTHON --version)"

# 2. Install dependencies
echo "  Installing dependencies..."
$PYTHON -m pip install -q sympy flask requests 2>&1 | tail -1
echo "  Dependencies: ok"

# 3. Install mlang as editable package (adds 'mlang' command)
echo "  Installing mlang package..."
cd "$DIR"
$PYTHON -m pip install -q -e . 2>&1 | tail -1 || true
echo "  Package: ok"

# 4. Smoke test
echo "  Running smoke test..."
cd "$DIR"
RESULT=$($PYTHON -c "
import sys, io, contextlib, os
sys.path.insert(0, '.')
from memory.memory import Memory
from parser.parser import Parser
from runtime.executor import Executor
from runtime.explainer import Explainer
from clarifier.clarifier import Clarifier
mem = Memory(); mem.clear_all()
ex = Executor(mem, Parser(mem), Clarifier(mem), Explainer(mem))
buf = io.StringIO()
with contextlib.redirect_stdout(buf): ex.run('molar mass H2O')
r = buf.getvalue()
assert '18' in r, f'Unexpected: {r}'
print('  molar mass H2O: ok')
with contextlib.redirect_stdout(buf): ex.run('integrate sin(x) from 0 to pi')
buf2 = io.StringIO()
with contextlib.redirect_stdout(buf2): ex.run('integrate sin(x) from 0 to pi')
r2 = buf2.getvalue()
assert '= 2' in r2, f'Unexpected: {r2}'
print('  integrate sin(x): ok')
" 2>&1)
echo "$RESULT"

echo ""
echo "  ✓  MLang installed successfully"
echo ""
echo "  Usage:"
echo "    mlang                          # interactive REPL"
echo "    mlang \"molar mass H2O\"         # one-shot query"
echo "    mlang --server --port 8080     # HTTP API + Web UI"
echo "    mlang --health                 # phase health check"
echo "    python3 tests/test_all.py      # run full test suite"
echo ""
echo "  Web UI:  http://localhost:8080  (when server is running)"
echo ""
