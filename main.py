#!/usr/bin/env python3
"""
MLang - Universal Deterministic Problem Solver
Entry point. Run this file or use the 'mlang' command after pip install.

  python3 main.py                     # interactive REPL
  python3 main.py "molar mass H2O"    # one-shot query  
  python3 main.py --server            # HTTP API + Web UI at :8080
  python3 main.py --health            # check all phases load
  python3 main.py --json "query"      # JSON output
  python3 main.py --help              # all options
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    from cli import main
    main()
