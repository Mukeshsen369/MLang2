# MLang - Quickstart

## Install
pip install sympy flask requests

## Run
cd mlang
python3 main.py

## Try
molar mass of C6H12O6
integrate sin(x) from 0 to pi
show steps for x^2 - 5x + 6 = 0
weather in Tokyo
plot sin(x)
gold price in 2008
explain carnot efficiency

## One-shot
python3 main.py "balance Fe + O2 -> Fe2O3"

## Web UI
python3 main.py --server --port 8080
open http://localhost:8080

## Tests
python3 tests/test_all.py
# Expected: 112/112 passing
