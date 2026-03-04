#!/usr/bin/env python3
# mlang/server.py — MLang Web Server
# Serves the playground UI and handles execution API calls.

import sys, os, json, io, contextlib, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from memory.memory import Memory
from parser.parser import Parser
from runtime.explainer import Explainer
from runtime.executor import Executor
from clarifier.clarifier import Clarifier

# ─────────────────────────────────────────
# GLOBAL SESSION STATE (one session per server run)
# ─────────────────────────────────────────

class Session:
    def __init__(self):
        self.memory    = Memory()
        self.parser    = Parser(self.memory)
        self.clarifier = Clarifier(self.memory)
        self.explainer = Explainer(self.memory)
        self.executor  = Executor(self.memory, self.parser, self.clarifier, self.explainer)

SESSION = Session()


def run_mlang(code: str) -> dict:
    """Execute MLang code, return JSON-serializable result."""
    # Handle multi-line (newline = program block)
    lines = [l.rstrip() for l in code.split("\n")]
    code = code.strip()

    buf = io.StringIO()
    error = None
    try:
        with contextlib.redirect_stdout(buf):
            SESSION.executor.run(code)
    except Exception as e:
        error = str(e)
        tb = traceback.format_exc()

    output = buf.getvalue().rstrip()

    # Build memory snapshot for display
    mem = {}
    if SESSION.memory.all_variables():
        mem["variables"] = {k: v for k, v in SESSION.memory.all_variables().items()
                            if not k.startswith("_")}
    if SESSION.memory.all_lists():
        mem["lists"] = {k: v for k, v in SESSION.memory.all_lists().items()}
    if SESSION.memory.all_tables():
        mem["tables"] = {k: {"rows": len(v), "cols": list(v[0].keys()) if v else []}
                         for k, v in SESSION.memory.all_tables().items()}

    return {
        "output": output,
        "error": error,
        "memory": mem,
        "ok": error is None
    }


def reset_session():
    global SESSION
    SESSION = Session()
    return {"ok": True, "message": "Session reset."}


# ─────────────────────────────────────────
# HTTP REQUEST HANDLER
# ─────────────────────────────────────────

class MLangHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # Silence default logging

    def do_OPTIONS(self):
        self._cors()
        self.end_headers()

    def _cors(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            self._serve_ui()
        elif path == "/api/memory":
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            mem = {
                "variables": {k: v for k, v in SESSION.memory.all_variables().items() if not k.startswith("_")},
                "lists": SESSION.memory.all_lists(),
                "tables": {k: {"rows": len(v), "cols": list(v[0].keys()) if v else []}
                           for k, v in SESSION.memory.all_tables().items()},
            }
            self.wfile.write(json.dumps(mem).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")

        self._cors()
        self.send_header("Content-Type", "application/json")
        self.end_headers()

        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            data = {}

        if path == "/api/run":
            code = data.get("code", "").strip()
            if not code:
                result = {"output": "", "error": "No code provided", "ok": False}
            else:
                result = run_mlang(code)

        elif path == "/api/reset":
            result = reset_session()

        else:
            result = {"error": f"Unknown endpoint: {path}", "ok": False}

        self.wfile.write(json.dumps(result).encode())

    def _serve_ui(self):
        html = get_ui_html()
        self._cors()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html.encode())))
        self.end_headers()
        self.wfile.write(html.encode())


# ─────────────────────────────────────────
# UI HTML (single file, all inline)
# ─────────────────────────────────────────

def get_ui_html():
    return '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MLang Playground</title>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&family=Syne:wght@400;600;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:      #0a0a0f;
    --surface: #12121a;
    --border:  #1e1e2e;
    --accent:  #7c6af7;
    --accent2: #46d4a0;
    --accent3: #f0a04b;
    --warn:    #e05c5c;
    --text:    #e8e8f0;
    --muted:   #6060a0;
    --code:    #c0c0e8;
    --mono:    "JetBrains Mono", monospace;
    --sans:    "Syne", sans-serif;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    height: 100vh;
    display: grid;
    grid-template-rows: 52px 1fr;
    grid-template-columns: 1fr 320px;
    overflow: hidden;
  }

  /* ── HEADER ── */
  header {
    grid-column: 1 / -1;
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 0 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .logo {
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.5px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .logo span { font-weight: 300; opacity: 0.6; }
  .tagline { font-size: 12px; color: var(--muted); letter-spacing: 0.5px; }
  .spacer { flex: 1; }
  .status-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--accent2);
    box-shadow: 0 0 8px var(--accent2);
    animation: pulse 2s infinite;
  }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
  .status-text { font-size: 12px; color: var(--muted); font-family: var(--mono); }
  .btn-reset {
    padding: 6px 14px;
    background: transparent;
    border: 1px solid var(--border);
    border-radius: 6px;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 11px;
    cursor: pointer;
    transition: all .2s;
    letter-spacing: 0.5px;
  }
  .btn-reset:hover { border-color: var(--warn); color: var(--warn); }

  /* ── MAIN EDITOR AREA ── */
  .editor-area {
    display: grid;
    grid-template-rows: 1fr auto 280px;
    border-right: 1px solid var(--border);
    overflow: hidden;
  }

  /* HISTORY */
  #history {
    overflow-y: auto;
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    scroll-behavior: smooth;
  }
  #history::-webkit-scrollbar { width: 4px; }
  #history::-webkit-scrollbar-track { background: transparent; }
  #history::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

  .history-entry { display: flex; flex-direction: column; gap: 6px; }
  .entry-input {
    font-family: var(--mono);
    font-size: 13px;
    color: var(--accent);
    display: flex;
    align-items: flex-start;
    gap: 8px;
  }
  .entry-input::before {
    content: "›";
    color: var(--accent2);
    font-size: 16px;
    line-height: 1.2;
    flex-shrink: 0;
  }
  .entry-output {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--code);
    white-space: pre-wrap;
    line-height: 1.7;
    padding: 10px 14px;
    background: rgba(124,106,247,0.05);
    border-left: 2px solid var(--border);
    border-radius: 0 6px 6px 0;
  }
  .entry-output.error {
    color: var(--warn);
    background: rgba(224,92,92,0.05);
    border-left-color: var(--warn);
  }
  .entry-output .line-result  { color: var(--accent2); }
  .entry-output .line-action  { color: var(--accent3); }
  .entry-output .line-true    { color: var(--accent2); }
  .entry-output .line-false   { color: var(--warn); }
  .entry-output .line-rule    { color: var(--accent); font-style: italic; }
  .entry-output .line-header  { color: var(--text); font-weight: 500; }

  .empty-state {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 16px;
    color: var(--muted);
  }
  .empty-state h2 { font-size: 28px; font-weight: 800; color: var(--text); }
  .empty-state p  { font-size: 14px; max-width: 440px; text-align: center; line-height: 1.6; }
  .examples-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    max-width: 540px;
    margin-top: 8px;
  }
  .example-chip {
    padding: 7px 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--accent);
    cursor: pointer;
    text-align: center;
    transition: all .15s;
  }
  .example-chip:hover {
    background: rgba(124,106,247,0.1);
    border-color: var(--accent);
    transform: translateY(-1px);
  }

  /* DIVIDER */
  .editor-divider {
    height: 1px;
    background: var(--border);
    position: relative;
  }
  .editor-divider::after {
    content: "INPUT";
    position: absolute;
    right: 16px;
    top: -9px;
    font-size: 9px;
    font-family: var(--mono);
    letter-spacing: 2px;
    color: var(--muted);
    background: var(--bg);
    padding: 0 6px;
  }

  /* INPUT PANEL */
  .input-panel {
    padding: 16px 20px;
    background: var(--surface);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  #editor {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    font-family: var(--mono);
    font-size: 13px;
    color: var(--text);
    resize: none;
    height: 120px;
    outline: none;
    line-height: 1.7;
    transition: border-color .2s;
    tab-size: 2;
  }
  #editor:focus { border-color: var(--accent); }
  #editor::placeholder { color: var(--muted); }

  .input-actions {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .btn-run {
    padding: 10px 24px;
    background: linear-gradient(135deg, var(--accent), #5a4dd4);
    border: none;
    border-radius: 8px;
    color: white;
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition: all .2s;
    display: flex;
    align-items: center;
    gap: 8px;
    letter-spacing: 0.3px;
  }
  .btn-run:hover { transform: translateY(-1px); box-shadow: 0 4px 20px rgba(124,106,247,0.4); }
  .btn-run:active { transform: translateY(0); }
  .btn-run .shortcut {
    font-size: 10px;
    opacity: 0.6;
    background: rgba(255,255,255,0.1);
    padding: 2px 6px;
    border-radius: 4px;
  }

  .hint { font-size: 11px; color: var(--muted); font-family: var(--mono); }

  /* ── SIDEBAR ── */
  .sidebar {
    display: grid;
    grid-template-rows: auto 1fr auto;
    overflow: hidden;
    background: var(--surface);
  }

  .sidebar-section {
    padding: 14px 16px;
    border-bottom: 1px solid var(--border);
    overflow-y: auto;
  }
  .sidebar-section:last-child { border-bottom: none; }
  .sidebar-section h3 {
    font-size: 9px;
    font-family: var(--mono);
    letter-spacing: 2.5px;
    color: var(--muted);
    margin-bottom: 10px;
    text-transform: uppercase;
  }

  /* MEMORY PANEL */
  .memory-panel { overflow-y: auto; padding: 14px 16px; }
  .mem-empty { font-size: 12px; color: var(--muted); font-family: var(--mono); }
  .mem-group { margin-bottom: 12px; }
  .mem-group-label {
    font-size: 9px;
    font-family: var(--mono);
    letter-spacing: 2px;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 6px;
  }
  .mem-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 5px 8px;
    border-radius: 6px;
    margin-bottom: 3px;
    cursor: pointer;
    transition: background .15s;
  }
  .mem-item:hover { background: rgba(124,106,247,0.1); }
  .mem-key {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--accent);
  }
  .mem-val {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--code);
    max-width: 140px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .mem-badge {
    font-size: 9px;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: var(--mono);
  }
  .badge-list  { background: rgba(70,212,160,0.15); color: var(--accent2); }
  .badge-table { background: rgba(240,160,75,0.15);  color: var(--accent3); }

  /* QUICK REFERENCE */
  .ref-panel { padding: 14px 16px; overflow-y: auto; flex: 1; }
  .ref-panel h3 {
    font-size: 9px;
    font-family: var(--mono);
    letter-spacing: 2.5px;
    color: var(--muted);
    margin-bottom: 10px;
    text-transform: uppercase;
  }
  .ref-category { margin-bottom: 14px; }
  .ref-category h4 {
    font-size: 10px;
    color: var(--accent3);
    font-family: var(--mono);
    margin-bottom: 6px;
    letter-spacing: 1px;
  }
  .ref-item {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    line-height: 1.9;
    cursor: pointer;
    transition: color .15s;
    display: block;
  }
  .ref-item:hover { color: var(--accent2); }
  .ref-item .op { color: var(--code); }

  /* LOADING */
  .running-indicator {
    position: fixed;
    bottom: 20px;
    left: 50%;
    transform: translateX(-50%) translateY(60px);
    background: var(--surface);
    border: 1px solid var(--accent);
    border-radius: 24px;
    padding: 10px 20px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--accent);
    display: flex;
    align-items: center;
    gap: 10px;
    transition: transform .3s cubic-bezier(.175,.885,.32,1.275);
    z-index: 100;
  }
  .running-indicator.visible { transform: translateX(-50%) translateY(0); }
  .spinner {
    width: 14px; height: 14px;
    border: 2px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin .6s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* SCROLLBAR */
  #history, .memory-panel, .ref-panel {
    scrollbar-width: thin;
    scrollbar-color: var(--border) transparent;
  }
</style>
</head>
<body>

<header>
  <div class="logo">ML<span>ang</span></div>
  <div class="tagline">Universal Conversational Language</div>
  <div class="spacer"></div>
  <div class="status-dot"></div>
  <div class="status-text" id="status-text">ready</div>
  <button class="btn-reset" onclick="resetSession()">↺ reset</button>
</header>

<div class="editor-area">
  <div id="history">
    <div class="empty-state" id="empty-state">
      <h2>MLang</h2>
      <p>A language that understands you. Write in plain English, run real programs, compute anything.</p>
      <div class="examples-grid">
        <div class="example-chip" onclick="runExample(this)">factorial of 10</div>
        <div class="example-chip" onclick="runExample(this)">x = 5; x += 3; print x</div>
        <div class="example-chip" onclick="runExample(this)">sin of 45</div>
        <div class="example-chip" onclick="runExample(this)">create list scores = 72, 85, 91, 63, 99</div>
        <div class="example-chip" onclick="runExample(this)">25 percent of 200</div>
        <div class="example-chip" onclick="runExample(this)">for i from 1 to 5, print i</div>
        <div class="example-chip" onclick="runExample(this)">fibonacci of 20</div>
        <div class="example-chip" onclick="runExample(this)">convert 100 celsius to fahrenheit</div>
        <div class="example-chip" onclick="runExample(this)">bmi 70 1.75</div>
      </div>
    </div>
  </div>

  <div class="editor-divider"></div>

  <div class="input-panel">
    <textarea id="editor"
      placeholder="Write in plain English... or code. Both work.&#10;&#10;e.g.  create list prices = 120, 85, 200, 45, 310&#10;       filter prices > 100&#10;       average of prices"
      spellcheck="false"></textarea>
    <div class="input-actions">
      <button class="btn-run" onclick="runCode()">
        ▶ Run
        <span class="shortcut">⌘↵</span>
      </button>
      <span class="hint">Shift+Enter for new line · Enter to run</span>
    </div>
  </div>
</div>

<div class="sidebar">
  <div class="memory-panel" id="memory-panel" style="grid-row:1;overflow-y:auto;padding:14px 16px;border-bottom:1px solid var(--border)">
    <h3>Memory</h3>
    <div id="memory-content"><span class="mem-empty">Nothing stored yet.</span></div>
  </div>

  <div class="ref-panel" id="ref-panel" style="overflow-y:auto">
    <h3>Quick Reference</h3>

    <div class="ref-category">
      <h4>VARIABLES</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">x = 42</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">x = 5, y = 10, z = 3</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">increase x by 5</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">multiply score by 2</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">double result</span></span>
    </div>

    <div class="ref-category">
      <h4>LISTS</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">create list scores = 10, 20, 30</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">add 50 to scores</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">sort scores</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">filter scores > 50</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">average of scores</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">take scores | filter > 40 | sort | top 3</span></span>
    </div>

    <div class="ref-category">
      <h4>LOOPS</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">for i from 1 to 10, print i</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">for each item in scores, print item</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">while x is below 100, increase x by 7</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">repeat 5 times: roll dice</span></span>
    </div>

    <div class="ref-category">
      <h4>CONDITIONS</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">if x > 10, turn on fan</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">if x > 5 and x < 100, print x</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">if score > 90, turn on alarm, otherwise turn off alarm</span></span>
    </div>

    <div class="ref-category">
      <h4>FUNCTIONS</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">define area(r) as: return 3.14159 * r * r</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">area(5)</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">define greet(name) as: print hello name</span></span>
    </div>

    <div class="ref-category">
      <h4>RULES & EVENTS</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">whenever temp changes, if temp > 35, turn on fan</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">when score exceeds 100, turn on celebration</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">when fuel goes below 20, turn on warning</span></span>
    </div>

    <div class="ref-category">
      <h4>MATH & SCIENCE</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">factorial of 12</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">sqrt of 144</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">sin of 45</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">25 percent of 200</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">compound interest 1000 5 12 3</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">convert 100 celsius to fahrenheit</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">bmi 75 1.80</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">days until 2026-12-31</span></span>
    </div>

    <div class="ref-category">
      <h4>KNOWLEDGE</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">tell me about DNA</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">what is gravity</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">explain black holes</span></span>
    </div>

    <div class="ref-category">
      <h4>TABLES</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">create table students with columns name, grade</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">add row to students: name=Alice, grade=92</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">query students where grade > 80</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">show students</span></span>
    </div>

    <div class="ref-category">
      <h4>META</h4>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">show all</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">why did you do that</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">show rules</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">show events</span></span>
      <span class="ref-item" onclick="insertRef(this)"><span class="op">help</span></span>
    </div>
  </div>
</div>

<div class="running-indicator" id="running">
  <div class="spinner"></div>
  Running...
</div>

<script>
const SERVER = '';  // empty = same origin
let history_count = 0;

async function runCode() {
  const editor = document.getElementById('editor');
  const code = editor.value.trim();
  if (!code) return;

  showRunning(true);
  setStatus('running...');

  try {
    const res = await fetch(SERVER + '/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({code})
    });
    const data = await res.json();

    addHistoryEntry(code, data.output, data.error);
    updateMemory(data.memory || {});

    if (data.ok) {
      setStatus('ok');
      editor.value = '';
    } else {
      setStatus('error');
    }
  } catch(e) {
    addHistoryEntry(code, '', 'Connection error: ' + e.message);
    setStatus('error');
  }

  showRunning(false);
  editor.focus();
}

function addHistoryEntry(code, output, error) {
  const hist = document.getElementById('history');
  const empty = document.getElementById('empty-state');
  if (empty) empty.remove();

  const entry = document.createElement('div');
  entry.className = 'history-entry';

  const inputEl = document.createElement('div');
  inputEl.className = 'entry-input';
  inputEl.textContent = code;
  entry.appendChild(inputEl);

  if (output || error) {
    const outEl = document.createElement('div');
    outEl.className = 'entry-output' + (error ? ' error' : '');

    const text = error ? (output ? output + '\\nError: ' + error : 'Error: ' + error) : output;
    outEl.innerHTML = colorizeOutput(text);
    entry.appendChild(outEl);
  }

  hist.appendChild(entry);
  hist.scrollTop = hist.scrollHeight;
  history_count++;
}

function colorizeOutput(text) {
  if (!text) return '';
  return text.split('\\n').map(line => {
    const l = line.trim();
    // Color coding by pattern
    if (l.includes('✓') || l.includes('TRUE') || l.includes('turned ON') || l.includes('triggered'))
      return `<span class="line-true">${esc(line)}</span>`;
    if (l.includes('✗') || l.includes('FALSE'))
      return `<span class="line-false">${esc(line)}</span>`;
    if (l.includes('[Rule') || l.includes('[Event') || l.includes('[pipeline]') || l.includes('[Iter') || l.includes('[Run'))
      return `<span class="line-rule">${esc(line)}</span>`;
    if (l.startsWith('[MLang]') || l.startsWith('[File]') || l.startsWith('[Rules]') || l.startsWith('[Events]'))
      return `<span class="line-header">${esc(line)}</span>`;
    if (l.includes('=') && l.includes('→'))
      return `<span class="line-result">${esc(line)}</span>`;
    return esc(line);
  }).join('\\n');
}

function esc(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function updateMemory(mem) {
  const el = document.getElementById('memory-content');
  const parts = [];

  if (mem.variables && Object.keys(mem.variables).length) {
    parts.push('<div class="mem-group"><div class="mem-group-label">Variables</div>');
    for (const [k,v] of Object.entries(mem.variables)) {
      parts.push(`<div class="mem-item" onclick="insertText('what is ${k}')">
        <span class="mem-key">${esc(k)}</span>
        <span class="mem-val">${esc(String(v))}</span>
      </div>`);
    }
    parts.push('</div>');
  }

  if (mem.lists && Object.keys(mem.lists).length) {
    parts.push('<div class="mem-group"><div class="mem-group-label">Lists</div>');
    for (const [k,v] of Object.entries(mem.lists)) {
      parts.push(`<div class="mem-item" onclick="insertText('show ${k}')">
        <span class="mem-key">${esc(k)}</span>
        <span class="mem-badge badge-list">${v.length} items</span>
      </div>`);
    }
    parts.push('</div>');
  }

  if (mem.tables && Object.keys(mem.tables).length) {
    parts.push('<div class="mem-group"><div class="mem-group-label">Tables</div>');
    for (const [k,v] of Object.entries(mem.tables)) {
      parts.push(`<div class="mem-item" onclick="insertText('show ${k}')">
        <span class="mem-key">${esc(k)}</span>
        <span class="mem-badge badge-table">${v.rows}r × ${v.cols.length}c</span>
      </div>`);
    }
    parts.push('</div>');
  }

  el.innerHTML = parts.length ? parts.join('') : '<span class="mem-empty">Nothing stored yet.</span>';
}

async function resetSession() {
  await fetch(SERVER + '/api/reset', {method:'POST'});
  document.getElementById('history').innerHTML =
    `<div class="empty-state" id="empty-state">
      <h2>MLang</h2>
      <p>Session reset. Memory cleared.</p>
    </div>`;
  document.getElementById('memory-content').innerHTML =
    '<span class="mem-empty">Nothing stored yet.</span>';
  setStatus('reset');
}

function runExample(el) {
  document.getElementById('editor').value = el.textContent;
  runCode();
}

function insertRef(el) {
  const code = el.querySelector('.op').textContent;
  insertText(code);
}

function insertText(text) {
  const ed = document.getElementById('editor');
  const s = ed.selectionStart, e = ed.selectionEnd;
  const cur = ed.value;
  ed.value = cur.substring(0, s) + (s > 0 && !cur.substring(0,s).endsWith('\\n') ? '\\n' : '') + text;
  ed.focus();
}

function setStatus(s) {
  const el = document.getElementById('status-text');
  el.textContent = s;
  el.style.color = s === 'ok' ? 'var(--accent2)' : s === 'error' ? 'var(--warn)' : 'var(--muted)';
}

function showRunning(v) {
  document.getElementById('running').classList.toggle('visible', v);
}

// Keyboard: Enter = run, Shift+Enter = new line
document.getElementById('editor').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    runCode();
  }
  if ((e.key === 'Enter' && e.metaKey) || (e.key === 'Enter' && e.ctrlKey)) {
    e.preventDefault();
    runCode();
  }
});
</script>
</body>
</html>'''


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

def start(port=7842):
    server = HTTPServer(("", port), MLangHandler)
    print(f"[MLang Server] Listening on http://localhost:{port}")
    print(f"               Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[MLang Server] Stopped.")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 7842
    start(port)
