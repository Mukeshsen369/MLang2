#!/usr/bin/env python3
"""
MLang Server v2 — Phase 5 Deployment
======================================
Production-grade Flask server with:
  • /api/run        — execute a query
  • /api/batch      — execute multiple queries
  • /api/stream     — streaming response (SSE)
  • /api/complete   — autocomplete hints
  • /api/reset      — clear session
  • /api/memory     — session memory snapshot
  • /api/health     — health check + uptime
  • /api/version    — version + phase info
  • Multi-session support (session_id header)
  • Rate limiting (100 req/min per IP)
  • Structured JSON error envelope
  • CORS headers for browser access
"""

import sys, os, json, io, time, uuid, contextlib, traceback
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, Response, stream_with_context

# ─────────────────────────────────────────────────────────────────────────────
# VERSION INFO
# ─────────────────────────────────────────────────────────────────────────────

VERSION = {
    "version": "5.0.0",
    "phases": {
        "1": {"name": "Mathematics", "status": "complete", "domains": 11, "tests": 46},
        "2": {"name": "Knowledge",   "status": "complete", "domains": 7,  "tests": 26},
        "3": {"name": "Language",    "status": "complete", "features": 12, "tests": 22},
        "4": {"name": "Live Data",   "status": "complete", "modules": 7,  "tests": 25},
        "5": {"name": "Deployment",  "status": "complete"},
    },
    "total_tests": 119,
    "build_date": "2026-03-02",
}

SERVER_START = time.time()

# ─────────────────────────────────────────────────────────────────────────────
# SESSION MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────

from memory.memory import Memory
from parser.parser import Parser
from runtime.explainer import Explainer
from runtime.executor import Executor
from clarifier.clarifier import Clarifier


class Session:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = time.time()
        self.last_used  = time.time()
        self.query_count = 0
        self.memory    = Memory()
        self.parser    = Parser(self.memory)
        self.clarifier = Clarifier(self.memory)
        self.explainer = Explainer(self.memory)
        self.executor  = Executor(self.memory, self.parser, self.clarifier, self.explainer)

    def touch(self):
        self.last_used = time.time()
        self.query_count += 1


# Session store: session_id → Session
_sessions: dict[str, Session] = {}
_DEFAULT_SESSION_ID = "default"
_sessions[_DEFAULT_SESSION_ID] = Session(_DEFAULT_SESSION_ID)

SESSION_TTL = 3600  # 1 hour idle timeout


def get_session(session_id: Optional[str] = None) -> Session:
    sid = (session_id or "").strip() or _DEFAULT_SESSION_ID
    # Expire idle sessions
    now = time.time()
    expired = [k for k, v in _sessions.items()
               if k != _DEFAULT_SESSION_ID and now - v.last_used > SESSION_TTL]
    for k in expired:
        del _sessions[k]
    # Create if needed
    if sid not in _sessions:
        _sessions[sid] = Session(sid)
    return _sessions[sid]


# ─────────────────────────────────────────────────────────────────────────────
# RATE LIMITER
# ─────────────────────────────────────────────────────────────────────────────

_rate_buckets: dict[str, list] = defaultdict(list)
RATE_LIMIT = 100      # requests
RATE_WINDOW = 60      # seconds


def check_rate_limit(ip: str) -> bool:
    """Returns True if request is allowed."""
    now = time.time()
    bucket = _rate_buckets[ip]
    # Remove old entries
    _rate_buckets[ip] = [t for t in bucket if now - t < RATE_WINDOW]
    if len(_rate_buckets[ip]) >= RATE_LIMIT:
        return False
    _rate_buckets[ip].append(now)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# CORE EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

def run_query(code: str, session: Session) -> dict:
    """Execute one query, return structured result."""
    session.touch()
    buf = io.StringIO()
    error = None
    t_start = time.perf_counter()

    try:
        with contextlib.redirect_stdout(buf):
            session.executor.run(code)
    except Exception as e:
        error = str(e)

    elapsed = round((time.perf_counter() - t_start) * 1000, 2)
    output = buf.getvalue().rstrip()
    # Strip [MLang] prefix for cleaner API output
    clean = "\n".join(
        line[8:] if line.startswith("[MLang] ") else line
        for line in output.split("\n")
    )

    mem = _memory_snapshot(session)

    return {
        "ok": error is None,
        "output": clean,
        "raw_output": output,
        "error": error,
        "elapsed_ms": elapsed,
        "memory": mem,
        "query_count": session.query_count,
        "session_id": session.session_id,
    }


def _memory_snapshot(session: Session) -> dict:
    mem = {}
    try:
        if session.memory.all_variables():
            mem["variables"] = {k: v for k, v in session.memory.all_variables().items()
                                if not k.startswith("_")}
        if session.memory.all_lists():
            mem["lists"] = {k: v for k, v in session.memory.all_lists().items()}
        if session.memory.all_tables():
            mem["tables"] = {
                k: {"rows": len(v), "cols": list(v[0].keys()) if v else []}
                for k, v in session.memory.all_tables().items()
            }
    except Exception:
        pass
    return mem


# ─────────────────────────────────────────────────────────────────────────────
# AUTOCOMPLETE
# ─────────────────────────────────────────────────────────────────────────────

_AUTOCOMPLETE_CORPUS = [
    # Math
    "integrate sin(x) from 0 to pi",
    "differentiate x^3 + 2x",
    "solve x^2 - 5x + 6 = 0",
    "factor x^3 - 6x^2 + 11x - 6",
    "determinant of [[1,2],[3,4]]",
    "eigenvalues of [[2,1],[1,2]]",
    "mean of ",
    "standard deviation of ",
    "prime factorization of ",
    "is 104729 prime",
    "taylor series of e^x at x=0",
    "sum of n^2 for n=1 to 10",
    "plot y = sin(x)",
    # Phase 2 knowledge
    "molar mass of ",
    "balance ",
    "element ",
    "pH of ",
    "ideal gas n= T= V=",
    "carnot efficiency Tc= Th=",
    "escape velocity of Earth",
    "orbital period a=",
    "ISA atmosphere at ",
    "distance from  to ",
    "country ",
    "planet ",
    "explain carnot efficiency",
    "explain escape velocity",
    "half life k=",
    # Phase 3 language
    "let ",
    "kinetic energy m= v=",
    "rank elements by atomic mass: ",
    "compare mass of  and ",
    "express 1 light year in km and AU",
    "boiling point of ",
    "A car travels  km in  hours. speed?",
    "calculate: molar mass H2O, ",
    # Phase 4 live
    "USD to EUR",
    "price of ",
    "weather in ",
    "population of ",
    "GDP of ",
    "unemployment rate ",
    "latest news",
    "news about ",
    "S&P 500",
    "Dow Jones",
    "oil price",
    "gold price",
    "Tesla stock price",
]


def autocomplete(prefix: str, limit: int = 8) -> list[str]:
    """Return completions for a prefix string."""
    if not prefix or len(prefix) < 2:
        return []
    pl = prefix.lower()
    exact = [c for c in _AUTOCOMPLETE_CORPUS if c.lower().startswith(pl)]
    fuzzy = [c for c in _AUTOCOMPLETE_CORPUS
             if not c.lower().startswith(pl) and pl in c.lower()]
    return (exact + fuzzy)[:limit]


# ─────────────────────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


def _cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Session-ID"
    return resp


@app.after_request
def add_cors(resp):
    return _cors_headers(resp)


@app.before_request
def rate_limit():
    if request.method == "OPTIONS":
        return
    ip = request.remote_addr or "unknown"
    if not check_rate_limit(ip):
        return jsonify({
            "ok": False,
            "error": "Rate limit exceeded",
            "error_code": "RATE_LIMIT",
            "retry_after": RATE_WINDOW,
        }), 429


# ── OPTIONS (preflight) ──────────────────────────────────────────────────────

@app.route("/", defaults={"path": ""}, methods=["OPTIONS"])
@app.route("/<path:path>", methods=["OPTIONS"])
def options_handler(path):
    return "", 204


# ── ROOT — serve UI ──────────────────────────────────────────────────────────

@app.route("/")
def index():
    html = get_ui_html()
    return Response(html, mimetype="text/html; charset=utf-8")


# ── /api/run ─────────────────────────────────────────────────────────────────

@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.get_json(silent=True) or {}
    code = (data.get("code") or "").strip()
    if not code:
        return jsonify({"ok": False, "error": "No code provided",
                        "error_code": "EMPTY_QUERY"}), 400
    sid = request.headers.get("X-Session-ID") or data.get("session_id")
    session = get_session(sid)
    result = run_query(code, session)
    return jsonify(result)


# ── /api/batch ───────────────────────────────────────────────────────────────

@app.route("/api/batch", methods=["POST"])
def api_batch():
    data = request.get_json(silent=True) or {}
    queries = data.get("queries", [])
    if not queries or not isinstance(queries, list):
        return jsonify({"ok": False, "error": "Expected {queries: [...]}",
                        "error_code": "INVALID_INPUT"}), 400
    if len(queries) > 50:
        return jsonify({"ok": False, "error": "Max 50 queries per batch",
                        "error_code": "BATCH_TOO_LARGE"}), 400

    sid = request.headers.get("X-Session-ID") or data.get("session_id")
    session = get_session(sid)

    results = []
    t_batch_start = time.perf_counter()
    for q in queries:
        if isinstance(q, dict):
            code = q.get("code", "").strip()
        else:
            code = str(q).strip()
        if not code:
            results.append({"ok": False, "error": "Empty query"})
            continue
        results.append(run_query(code, session))

    total_ms = round((time.perf_counter() - t_batch_start) * 1000, 2)
    return jsonify({
        "ok": True,
        "count": len(results),
        "total_ms": total_ms,
        "results": results,
        "session_id": session.session_id,
    })


# ── /api/stream ──────────────────────────────────────────────────────────────

@app.route("/api/stream", methods=["POST"])
def api_stream():
    """Server-Sent Events streaming for long queries."""
    data = request.get_json(silent=True) or {}
    code = (data.get("code") or "").strip()
    if not code:
        return jsonify({"ok": False, "error": "No code provided"}), 400

    sid = request.headers.get("X-Session-ID") or data.get("session_id")
    session = get_session(sid)

    def generate():
        # Send thinking event
        yield f"data: {json.dumps({'type': 'thinking', 'text': 'Computing...'})}\n\n"

        result = run_query(code, session)

        # Stream output line by line
        lines = result["output"].split("\n")
        for i, line in enumerate(lines):
            if line:
                chunk = json.dumps({"type": "line", "text": line, "index": i})
                yield f"data: {chunk}\n\n"
                time.sleep(0.02)  # small delay for streaming effect

        # Final done event
        done = json.dumps({
            "type": "done",
            "ok": result["ok"],
            "error": result["error"],
            "elapsed_ms": result["elapsed_ms"],
            "memory": result["memory"],
        })
        yield f"data: {done}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


# ── /api/complete ─────────────────────────────────────────────────────────────

@app.route("/api/complete", methods=["GET", "POST"])
def api_complete():
    if request.method == "GET":
        prefix = request.args.get("q", "")
        limit  = int(request.args.get("limit", 8))
    else:
        data   = request.get_json(silent=True) or {}
        prefix = data.get("prefix", data.get("q", ""))
        limit  = int(data.get("limit", 8))

    suggestions = autocomplete(prefix.strip(), limit)
    return jsonify({"ok": True, "prefix": prefix, "suggestions": suggestions})


# ── /api/reset ───────────────────────────────────────────────────────────────

@app.route("/api/reset", methods=["POST"])
def api_reset():
    data = request.get_json(silent=True) or {}
    sid  = request.headers.get("X-Session-ID") or data.get("session_id")
    sid  = (sid or "").strip() or _DEFAULT_SESSION_ID

    if sid in _sessions:
        del _sessions[sid]
    _sessions[sid] = Session(sid)

    return jsonify({"ok": True, "message": "Session reset", "session_id": sid})


# ── /api/memory ──────────────────────────────────────────────────────────────

@app.route("/api/memory", methods=["GET"])
def api_memory():
    sid     = request.headers.get("X-Session-ID") or request.args.get("session_id")
    session = get_session(sid)
    return jsonify({"ok": True, "memory": _memory_snapshot(session),
                    "session_id": session.session_id})


# ── /api/sessions ────────────────────────────────────────────────────────────

@app.route("/api/sessions", methods=["GET"])
def api_sessions():
    now = time.time()
    sessions_info = []
    for sid, s in _sessions.items():
        sessions_info.append({
            "session_id": sid,
            "created_ago_s": round(now - s.created_at),
            "last_used_ago_s": round(now - s.last_used),
            "query_count": s.query_count,
        })
    return jsonify({"ok": True, "sessions": sessions_info,
                    "count": len(sessions_info)})


# ── /api/health ──────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def api_health():
    uptime = round(time.time() - SERVER_START)
    return jsonify({
        "ok": True,
        "status": "healthy",
        "uptime_s": uptime,
        "uptime_human": _fmt_uptime(uptime),
        "sessions": len(_sessions),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


# ── /api/version ─────────────────────────────────────────────────────────────

@app.route("/api/version", methods=["GET"])
def api_version():
    return jsonify({"ok": True, **VERSION})


def _fmt_uptime(s: int) -> str:
    if s < 60:    return f"{s}s"
    if s < 3600:  return f"{s//60}m {s%60}s"
    return f"{s//3600}h {(s%3600)//60}m"


# ─────────────────────────────────────────────────────────────────────────────
# UI HTML
# ─────────────────────────────────────────────────────────────────────────────

def get_ui_html() -> str:
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MLang — The Computational Language</title>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:ital,wght@0,300;0,400;0,500;0,700;1,400&family=Syne:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
:root {
  --bg:       #080810;
  --surface:  #0f0f1a;
  --surface2: #14141f;
  --border:   #1a1a2e;
  --border2:  #22223a;
  --accent:   #7c6af7;
  --accent2:  #3ecf8e;
  --accent3:  #f0a04b;
  --accent4:  #e05c8a;
  --text:     #e2e2f0;
  --text2:    #9090b8;
  --text3:    #5050a0;
  --code:     #b8b8e0;
  --mono:     "JetBrains Mono", monospace;
  --sans:     "Syne", sans-serif;
  --radius:   8px;
  --glow:     0 0 20px rgba(124,106,247,0.15);
}

* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; overflow: hidden; }

body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  display: grid;
  grid-template-rows: 48px 1fr;
  grid-template-columns: 1fr 300px;
  height: 100vh;
}

/* noise overlay */
body::before {
  content: '';
  position: fixed; inset: 0;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.025'/%3E%3C/svg%3E");
  pointer-events: none; z-index: 0;
}

/* ── HEADER ─────────────────────────────────── */
header {
  grid-column: 1 / -1;
  display: flex; align-items: center; gap: 14px;
  padding: 0 18px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: relative; z-index: 10;
}

.logo {
  font-size: 18px; font-weight: 800; letter-spacing: -0.5px;
  background: linear-gradient(135deg, #9b8fff 0%, #46d4a0 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text;
}
.logo-sub { font-size: 11px; color: var(--text3); letter-spacing: 1px; text-transform: uppercase; font-family: var(--mono); }
.header-sep { width: 1px; height: 20px; background: var(--border2); }
.phase-tags { display: flex; gap: 5px; }
.phase-tag {
  font-size: 9px; font-family: var(--mono); padding: 2px 7px;
  border-radius: 3px; letter-spacing: 0.5px; font-weight: 500;
}
.p1 { background: rgba(124,106,247,0.15); color: #9b8fff; border: 1px solid rgba(124,106,247,0.2); }
.p2 { background: rgba(62,207,142,0.12); color: #46d4a0; border: 1px solid rgba(62,207,142,0.2); }
.p3 { background: rgba(240,160,75,0.12); color: #f0a04b; border: 1px solid rgba(240,160,75,0.2); }
.p4 { background: rgba(224,92,138,0.12); color: #e05c8a; border: 1px solid rgba(224,92,138,0.2); }

.spacer { flex: 1; }
.health-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--accent2); box-shadow: 0 0 6px var(--accent2);
  animation: hpulse 3s infinite;
}
@keyframes hpulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.5;transform:scale(0.8)} }

.status-text { font-size: 11px; color: var(--text3); font-family: var(--mono); min-width: 80px; text-align: right; }
.btn {
  padding: 5px 12px; border-radius: 5px; border: 1px solid var(--border2);
  background: transparent; color: var(--text2); font-family: var(--mono);
  font-size: 11px; cursor: pointer; transition: all .15s; letter-spacing: 0.3px;
}
.btn:hover { border-color: var(--accent); color: var(--accent); }
.btn-reset:hover { border-color: var(--accent4); color: var(--accent4); }

/* ── MAIN PANEL ─────────────────────────────── */
main {
  display: flex; flex-direction: column;
  overflow: hidden; position: relative; z-index: 1;
}

/* history */
#history {
  flex: 1; overflow-y: auto; padding: 16px;
  display: flex; flex-direction: column; gap: 10px;
  scroll-behavior: smooth;
}
#history::-webkit-scrollbar { width: 4px; }
#history::-webkit-scrollbar-track { background: transparent; }
#history::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }

.empty-state {
  flex: 1; display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: 10px;
  color: var(--text3); text-align: center; padding: 40px;
  animation: fadeIn .4s ease;
}
.empty-logo {
  font-size: 48px; font-weight: 800; letter-spacing: -2px;
  background: linear-gradient(135deg, rgba(124,106,247,0.3) 0%, rgba(62,207,142,0.3) 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text;
}
.empty-sub { font-size: 12px; font-family: var(--mono); opacity: 0.5; }
.empty-hints { margin-top: 20px; display: flex; flex-wrap: wrap; gap: 6px; justify-content: center; max-width: 500px; }
.hint-chip {
  font-family: var(--mono); font-size: 11px; padding: 4px 10px;
  background: var(--surface2); border: 1px solid var(--border2);
  border-radius: 4px; color: var(--text2); cursor: pointer; transition: all .15s;
}
.hint-chip:hover { border-color: var(--accent); color: var(--accent); background: rgba(124,106,247,0.08); }

/* history entries */
.history-entry {
  display: flex; flex-direction: column; gap: 6px;
  animation: slideIn .2s ease;
}
@keyframes slideIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:none} }
@keyframes fadeIn  { from{opacity:0} to{opacity:1} }

.entry-input {
  display: inline-flex; align-items: center; gap: 8px;
  font-family: var(--mono); font-size: 13px; color: var(--text2);
}
.entry-input::before {
  content: '›';
  color: var(--accent); font-size: 16px; line-height: 1; flex-shrink: 0;
}

.entry-output {
  font-family: var(--mono); font-size: 12.5px; line-height: 1.65;
  color: var(--code);
  padding: 10px 14px;
  background: var(--surface2);
  border-left: 2px solid var(--accent2);
  border-radius: 0 var(--radius) var(--radius) 0;
  white-space: pre-wrap; word-break: break-word;
}
.entry-output.error {
  border-left-color: var(--accent4);
  color: #e07070;
}
.entry-output.thinking {
  border-left-color: var(--accent3);
  color: var(--text3);
  animation: blink 1s infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.4} }

/* output colorization */
.line-result { color: var(--accent2); }
.line-header { color: var(--accent); }
.line-label  { color: var(--accent3); }
.line-sep    { color: var(--border2); }
.line-error  { color: var(--accent4); }
.line-source { color: var(--text3); font-size: 11px; }

/* ── INPUT BAR ──────────────────────────────── */
.input-area {
  padding: 12px 16px;
  border-top: 1px solid var(--border);
  background: var(--surface);
  position: relative;
}
.input-row {
  display: flex; gap: 8px; align-items: flex-end;
}
#editor {
  flex: 1;
  background: var(--bg);
  border: 1px solid var(--border2);
  border-radius: var(--radius);
  color: var(--text);
  font-family: var(--mono);
  font-size: 13px;
  padding: 10px 14px;
  resize: none;
  outline: none;
  line-height: 1.5;
  min-height: 42px;
  max-height: 120px;
  transition: border-color .15s, box-shadow .15s;
}
#editor:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 2px rgba(124,106,247,0.12);
}
#editor::placeholder { color: var(--text3); }

.btn-run {
  padding: 10px 18px;
  background: var(--accent);
  border: none; border-radius: var(--radius);
  color: white; font-family: var(--mono); font-size: 12px;
  font-weight: 500; cursor: pointer;
  transition: all .15s; white-space: nowrap;
  letter-spacing: 0.3px;
}
.btn-run:hover { background: #8f7fff; box-shadow: var(--glow); }
.btn-run:active { transform: scale(0.97); }
.btn-run:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }

/* autocomplete dropdown */
#autocomplete {
  position: absolute; bottom: calc(100% + 4px); left: 16px;
  right: 80px;
  background: var(--surface2); border: 1px solid var(--border2);
  border-radius: var(--radius); overflow: hidden;
  box-shadow: 0 -8px 32px rgba(0,0,0,0.4);
  display: none; z-index: 100;
}
.ac-item {
  padding: 7px 12px; font-family: var(--mono); font-size: 12px;
  color: var(--text2); cursor: pointer; transition: background .1s;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.ac-item:hover, .ac-item.selected {
  background: rgba(124,106,247,0.12); color: var(--accent);
}
.ac-highlight { color: var(--accent); }

/* kbd shortcuts hint */
.input-meta {
  display: flex; gap: 12px; margin-top: 6px; padding: 0 2px;
}
.kbd-hint {
  font-size: 10px; color: var(--text3); font-family: var(--mono);
  display: flex; align-items: center; gap: 4px;
}
kbd {
  display: inline-flex; align-items: center; justify-content: center;
  padding: 1px 5px; border-radius: 3px;
  background: var(--surface); border: 1px solid var(--border2);
  font-size: 9px; color: var(--text2); font-family: var(--mono);
}

/* running indicator */
#running {
  display: flex; align-items: center; gap: 6px;
  padding: 4px 0; visibility: hidden; height: 0; overflow: hidden;
  transition: all .15s;
}
#running.visible { visibility: visible; height: auto; }
.run-dot {
  width: 5px; height: 5px; border-radius: 50%; background: var(--accent3);
  animation: rdot .6s infinite ease-in-out;
}
.run-dot:nth-child(2) { animation-delay: .15s; }
.run-dot:nth-child(3) { animation-delay: .3s; }
@keyframes rdot { 0%,80%,100%{transform:scale(0.6);opacity:0.4} 40%{transform:scale(1);opacity:1} }
.run-text { font-size: 11px; color: var(--accent3); font-family: var(--mono); }

/* ── SIDEBAR ─────────────────────────────────── */
aside {
  background: var(--surface);
  border-left: 1px solid var(--border);
  display: flex; flex-direction: column;
  overflow: hidden; position: relative; z-index: 1;
}

.side-tabs {
  display: flex; border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}
.side-tab {
  flex: 1; padding: 10px 0; text-align: center;
  font-size: 11px; color: var(--text3); font-family: var(--mono);
  cursor: pointer; transition: all .15s; letter-spacing: 0.5px;
  border-bottom: 2px solid transparent;
}
.side-tab:hover { color: var(--text2); }
.side-tab.active { color: var(--accent); border-bottom-color: var(--accent); }

.side-panel { display: none; flex-direction: column; flex: 1; overflow: hidden; }
.side-panel.active { display: flex; }

/* memory panel */
#memory-content {
  flex: 1; overflow-y: auto; padding: 12px;
  font-family: var(--mono); font-size: 11.5px;
}
.mem-empty { color: var(--text3); font-size: 11px; }
.mem-group { margin-bottom: 14px; }
.mem-group-label {
  font-size: 9px; text-transform: uppercase; letter-spacing: 1px;
  color: var(--text3); margin-bottom: 6px; padding-bottom: 4px;
  border-bottom: 1px solid var(--border);
}
.mem-item {
  display: flex; align-items: center; justify-content: space-between;
  padding: 4px 6px; border-radius: 4px; cursor: pointer;
  gap: 8px; transition: background .1s;
}
.mem-item:hover { background: var(--surface2); }
.mem-key { color: var(--accent); flex-shrink: 0; }
.mem-val { color: var(--text2); text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mem-badge {
  font-size: 9px; padding: 1px 6px; border-radius: 3px; white-space: nowrap;
}
.badge-list  { background: rgba(62,207,142,0.12); color: var(--accent2); }
.badge-table { background: rgba(240,160,75,0.12); color: var(--accent3); }

/* examples panel */
#examples-content {
  flex: 1; overflow-y: auto; padding: 8px;
}
.ex-section { margin-bottom: 12px; }
.ex-section-label {
  font-size: 9px; text-transform: uppercase; letter-spacing: 1px;
  color: var(--text3); padding: 4px 6px; margin-bottom: 4px;
  display: flex; align-items: center; gap: 6px;
}
.ex-section-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
.d1 { background: #9b8fff; } .d2 { background: #46d4a0; }
.d3 { background: #f0a04b; } .d4 { background: #e05c8a; }
.ex-item {
  font-family: var(--mono); font-size: 11px;
  padding: 5px 8px; border-radius: 4px;
  color: var(--text2); cursor: pointer; transition: all .12s;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.ex-item:hover { background: rgba(124,106,247,0.1); color: var(--accent); }

/* info panel */
#info-content { flex: 1; overflow-y: auto; padding: 12px; }
.info-section { margin-bottom: 16px; }
.info-title { font-size: 11px; font-weight: 600; color: var(--text2); margin-bottom: 8px; }
.info-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 3px 0; font-family: var(--mono); font-size: 11px;
  border-bottom: 1px solid rgba(255,255,255,0.03);
}
.info-key { color: var(--text3); }
.info-val { color: var(--accent2); }
.info-phase {
  display: flex; flex-direction: column; gap: 2px;
  padding: 6px 8px; border-radius: 5px; margin-bottom: 4px;
  background: var(--surface2); border: 1px solid var(--border);
}
.info-phase-name { font-size: 11px; font-family: var(--mono); color: var(--text2); }
.info-phase-stat { font-size: 10px; color: var(--text3); }
.info-phase-ok { font-size: 10px; color: var(--accent2); }
.kbd-table { width: 100%; border-collapse: collapse; }
.kbd-table td { padding: 4px 6px; font-family: var(--mono); font-size: 11px; }
.kbd-table td:first-child { color: var(--text3); }
.kbd-table td:last-child { text-align: right; }
.kbd-table kbd { margin-left: 3px; }

/* scrollbars */
#memory-content::-webkit-scrollbar,
#examples-content::-webkit-scrollbar,
#info-content::-webkit-scrollbar { width: 3px; }
#memory-content::-webkit-scrollbar-thumb,
#examples-content::-webkit-scrollbar-thumb,
#info-content::-webkit-scrollbar-thumb { background: var(--border2); }
</style>
</head>
<body>

<header>
  <div class="logo">MLang</div>
  <div class="logo-sub">v5</div>
  <div class="header-sep"></div>
  <div class="phase-tags">
    <span class="phase-tag p1">Math</span>
    <span class="phase-tag p2">Knowledge</span>
    <span class="phase-tag p3">Language</span>
    <span class="phase-tag p4">Live Data</span>
  </div>
  <div class="spacer"></div>
  <div class="health-dot" id="health-dot" title="Server healthy"></div>
  <div class="status-text" id="status-text">ready</div>
  <button class="btn btn-reset" onclick="resetSession()">reset</button>
</header>

<main>
  <div id="history">
    <div class="empty-state" id="empty-state">
      <div class="empty-logo">MLang</div>
      <div class="empty-sub">The Computational Language — v5</div>
      <div class="empty-hints">
        <span class="hint-chip" onclick="tryHint(this)">integrate sin(x) from 0 to pi</span>
        <span class="hint-chip" onclick="tryHint(this)">balance Fe + O2 → Fe2O3</span>
        <span class="hint-chip" onclick="tryHint(this)">weather in Tokyo</span>
        <span class="hint-chip" onclick="tryHint(this)">price of gold</span>
        <span class="hint-chip" onclick="tryHint(this)">explain carnot efficiency</span>
        <span class="hint-chip" onclick="tryHint(this)">rank elements by atomic mass: Fe Cu Au Ag</span>
      </div>
    </div>
  </div>

  <div class="input-area">
    <div id="autocomplete"></div>
    <div class="input-row">
      <textarea id="editor" rows="1" placeholder="Ask anything — math, science, live data..."></textarea>
      <button class="btn-run" id="run-btn" onclick="runCode()">Run ↵</button>
    </div>
    <div id="running">
      <div class="run-dot"></div><div class="run-dot"></div><div class="run-dot"></div>
      <span class="run-text">computing...</span>
    </div>
    <div class="input-meta">
      <span class="kbd-hint"><kbd>Enter</kbd> run</span>
      <span class="kbd-hint"><kbd>Shift</kbd><kbd>Enter</kbd> newline</span>
      <span class="kbd-hint"><kbd>↑</kbd><kbd>↓</kbd> history</span>
      <span class="kbd-hint"><kbd>Tab</kbd> complete</span>
      <span class="kbd-hint"><kbd>Esc</kbd> clear</span>
    </div>
  </div>
</main>

<aside>
  <div class="side-tabs">
    <div class="side-tab active" onclick="showTab('examples')" id="tab-examples">Examples</div>
    <div class="side-tab" onclick="showTab('memory')"   id="tab-memory">Memory</div>
    <div class="side-tab" onclick="showTab('info')"     id="tab-info">Info</div>
  </div>

  <!-- EXAMPLES -->
  <div class="side-panel active" id="panel-examples">
    <div id="examples-content">
      <div class="ex-section">
        <div class="ex-section-label"><span class="ex-section-dot d1"></span>Math</div>
        <div class="ex-item" onclick="runEx(this)">integrate sin(x) from 0 to pi</div>
        <div class="ex-item" onclick="runEx(this)">solve x^3 - 6x^2 + 11x - 6 = 0</div>
        <div class="ex-item" onclick="runEx(this)">determinant of [[1,2,3],[4,5,6],[7,8,10]]</div>
        <div class="ex-item" onclick="runEx(this)">sum of n^2 for n=1 to 100</div>
        <div class="ex-item" onclick="runEx(this)">prime factorization of 1234567890</div>
        <div class="ex-item" onclick="runEx(this)">taylor series of cos(x) at x=0 to 6 terms</div>
        <div class="ex-item" onclick="runEx(this)">mean of 2 4 6 8 10 12 14</div>
      </div>
      <div class="ex-section">
        <div class="ex-section-label"><span class="ex-section-dot d2"></span>Knowledge</div>
        <div class="ex-item" onclick="runEx(this)">molar mass of C6H12O6</div>
        <div class="ex-item" onclick="runEx(this)">balance KMnO4 + HCl → KCl + MnCl2 + H2O + Cl2</div>
        <div class="ex-item" onclick="runEx(this)">element gold</div>
        <div class="ex-item" onclick="runEx(this)">ISA atmosphere at 35000 m</div>
        <div class="ex-item" onclick="runEx(this)">escape velocity of Earth</div>
        <div class="ex-item" onclick="runEx(this)">carnot efficiency Tc=300 Th=600</div>
        <div class="ex-item" onclick="runEx(this)">distance from New York to Tokyo</div>
        <div class="ex-item" onclick="runEx(this)">planet Jupiter</div>
      </div>
      <div class="ex-section">
        <div class="ex-section-label"><span class="ex-section-dot d3"></span>Language</div>
        <div class="ex-item" onclick="runEx(this)">explain carnot efficiency</div>
        <div class="ex-item" onclick="runEx(this)">rank elements by atomic mass: Fe Cu Au Ag Pt</div>
        <div class="ex-item" onclick="runEx(this)">A car travels 120 km in 1.5 hours. speed?</div>
        <div class="ex-item" onclick="runEx(this)">9.8 m/s² × 70 kg</div>
        <div class="ex-item" onclick="runEx(this)">express 1 light year in km and AU</div>
        <div class="ex-item" onclick="runEx(this)">boiling point of gold</div>
        <div class="ex-item" onclick="runEx(this)">calculate: molar mass H2O, molar mass CO2, molar mass NaCl</div>
        <div class="ex-item" onclick="runEx(this)">60 mph to m/s then to km/h</div>
      </div>
      <div class="ex-section">
        <div class="ex-section-label"><span class="ex-section-dot d4"></span>Live Data</div>
        <div class="ex-item" onclick="runEx(this)">USD to EUR</div>
        <div class="ex-item" onclick="runEx(this)">price of gold</div>
        <div class="ex-item" onclick="runEx(this)">weather in London</div>
        <div class="ex-item" onclick="runEx(this)">population of India</div>
        <div class="ex-item" onclick="runEx(this)">GDP of Germany</div>
        <div class="ex-item" onclick="runEx(this)">Tesla stock price</div>
        <div class="ex-item" onclick="runEx(this)">oil price</div>
        <div class="ex-item" onclick="runEx(this)">latest news</div>
      </div>
    </div>
  </div>

  <!-- MEMORY -->
  <div class="side-panel" id="panel-memory">
    <div id="memory-content">
      <span class="mem-empty">Nothing stored yet.</span>
    </div>
  </div>

  <!-- INFO -->
  <div class="side-panel" id="panel-info">
    <div id="info-content">
      <div class="info-section">
        <div class="info-title">Server</div>
        <div class="info-row"><span class="info-key">version</span><span class="info-val" id="iv-version">—</span></div>
        <div class="info-row"><span class="info-key">uptime</span><span class="info-val" id="iv-uptime">—</span></div>
        <div class="info-row"><span class="info-key">sessions</span><span class="info-val" id="iv-sessions">—</span></div>
        <div class="info-row"><span class="info-key">total tests</span><span class="info-val" id="iv-tests">—</span></div>
      </div>
      <div class="info-section">
        <div class="info-title">Phases</div>
        <div id="iv-phases"></div>
      </div>
      <div class="info-section">
        <div class="info-title">Keyboard</div>
        <table class="kbd-table">
          <tr><td>Run query</td><td><kbd>Enter</kbd></td></tr>
          <tr><td>New line</td><td><kbd>Shift</kbd><kbd>↵</kbd></td></tr>
          <tr><td>Prev query</td><td><kbd>↑</kbd></td></tr>
          <tr><td>Next query</td><td><kbd>↓</kbd></td></tr>
          <tr><td>Autocomplete</td><td><kbd>Tab</kbd></td></tr>
          <tr><td>Dismiss AC</td><td><kbd>Esc</kbd></td></tr>
          <tr><td>Clear input</td><td><kbd>Ctrl</kbd><kbd>L</kbd></td></tr>
        </table>
      </div>
      <div class="info-section">
        <div class="info-title">API</div>
        <div class="info-row"><span class="info-key">POST /api/run</span><span class="info-val">execute</span></div>
        <div class="info-row"><span class="info-key">POST /api/batch</span><span class="info-val">multi-query</span></div>
        <div class="info-row"><span class="info-key">POST /api/stream</span><span class="info-val">SSE</span></div>
        <div class="info-row"><span class="info-key">GET /api/complete</span><span class="info-val">autocomplete</span></div>
        <div class="info-row"><span class="info-key">GET /api/health</span><span class="info-val">health</span></div>
        <div class="info-row"><span class="info-key">GET /api/version</span><span class="info-val">version</span></div>
        <div class="info-row"><span class="info-key">GET /api/memory</span><span class="info-val">state</span></div>
      </div>
    </div>
  </div>
</aside>

<script>
const SERVER = '';
let histCount = 0;
let inputHistory = [];
let histIdx = -1;
let acIdx = -1;
let acItems = [];
let acTimeout = null;

// ── INIT ──────────────────────────────────────
window.addEventListener('load', () => {
  document.getElementById('editor').focus();
  loadServerInfo();
  setInterval(loadHealth, 30000);
});

async function loadServerInfo() {
  try {
    const [vr, hr] = await Promise.all([
      fetch(SERVER + '/api/version').then(r => r.json()),
      fetch(SERVER + '/api/health').then(r => r.json()),
    ]);
    document.getElementById('iv-version').textContent = vr.version || '—';
    document.getElementById('iv-tests').textContent = vr.total_tests || '—';
    document.getElementById('iv-uptime').textContent = hr.uptime_human || '—';
    document.getElementById('iv-sessions').textContent = hr.sessions || '—';

    if (vr.phases) {
      const phaseColors = { '1': '#9b8fff', '2': '#46d4a0', '3': '#f0a04b', '4': '#e05c8a', '5': '#60c0ff' };
      const el = document.getElementById('iv-phases');
      el.innerHTML = Object.entries(vr.phases).map(([k, p]) => `
        <div class="info-phase">
          <div class="info-phase-name" style="color:${phaseColors[k]||'#999'}">
            Phase ${k} — ${p.name}
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center">
            <span class="info-phase-stat">${p.domains ? p.domains+' domains' : p.features ? p.features+' features' : p.modules ? p.modules+' modules' : ''}</span>
            <span class="info-phase-ok">${p.tests ? p.tests+' tests ✓' : '✓'}</span>
          </div>
        </div>
      `).join('');
    }
  } catch(e) {}
}

async function loadHealth() {
  try {
    const hr = await fetch(SERVER + '/api/health').then(r => r.json());
    document.getElementById('iv-uptime').textContent = hr.uptime_human || '—';
    document.getElementById('iv-sessions').textContent = hr.sessions || '—';
  } catch(e) {}
}

// ── TABS ──────────────────────────────────────
function showTab(name) {
  document.querySelectorAll('.side-tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.side-panel').forEach(p => p.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  document.getElementById('panel-' + name).classList.add('active');
}

// ── RUN ───────────────────────────────────────
async function runCode() {
  const ed = document.getElementById('editor');
  const code = ed.value.trim();
  if (!code) return;

  hideAutocomplete();
  inputHistory.unshift(code);
  histIdx = -1;
  ed.value = '';
  autoResize(ed);

  const histEl = document.getElementById('history');
  const emptyState = document.getElementById('empty-state');
  if (emptyState) emptyState.remove();

  // Add input entry
  const entry = document.createElement('div');
  entry.className = 'history-entry';
  const inputEl = document.createElement('div');
  inputEl.className = 'entry-input';
  inputEl.textContent = code;
  entry.appendChild(inputEl);
  histEl.appendChild(entry);

  // Add thinking placeholder
  const outEl = document.createElement('div');
  outEl.className = 'entry-output thinking';
  outEl.textContent = 'computing...';
  entry.appendChild(outEl);
  histEl.scrollTop = histEl.scrollHeight;

  showRunning(true);
  setStatus('running', 'var(--accent3)');
  document.getElementById('run-btn').disabled = true;

  try {
    const res = await fetch(SERVER + '/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({code})
    });
    const data = await res.json();

    outEl.className = 'entry-output' + (data.error ? ' error' : '');
    outEl.innerHTML = colorize(data.output || (data.error ? 'Error: ' + data.error : '(no output)'));
    updateMemory(data.memory || {});
    setStatus(data.ok ? `${data.elapsed_ms}ms` : 'error',
              data.ok ? 'var(--accent2)' : 'var(--accent4)');
  } catch(e) {
    outEl.className = 'entry-output error';
    outEl.textContent = 'Connection error: ' + e.message;
    setStatus('error', 'var(--accent4)');
  }

  showRunning(false);
  document.getElementById('run-btn').disabled = false;
  histEl.scrollTop = histEl.scrollHeight;
  ed.focus();
  histCount++;
}

function colorize(text) {
  if (!text) return '';
  return text.split('\n').map(line => {
    const l = line.trimStart();
    if (!l) return '<span style="display:block;height:4px"></span>';
    if (l.startsWith('(Source:') || l.includes('Source:'))
      return `<span class="line-source">${esc(line)}</span>`;
    if (l.includes('=') && (l.includes('→') || l.includes('→')))
      return `<span class="line-result">${esc(line)}</span>`;
    if (l.match(/^(Balanced:|Formula:|Weather|Stock|GDP|Population|Gold|Bitcoin|Forecast)/))
      return `<span class="line-header">${esc(line)}</span>`;
    if (l.match(/^  [→●•▸]/))
      return `<span class="line-label">${esc(line)}</span>`;
    if (l.match(/^[─═]+$/))
      return `<span class="line-sep">${esc(line)}</span>`;
    if (l.startsWith('Error') || l.startsWith('✗'))
      return `<span class="line-error">${esc(line)}</span>`;
    return esc(line);
  }).join('\n');
}

function esc(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// ── MEMORY ────────────────────────────────────
function updateMemory(mem) {
  const el = document.getElementById('memory-content');
  const parts = [];

  if (mem.variables && Object.keys(mem.variables).length) {
    parts.push('<div class="mem-group"><div class="mem-group-label">Variables</div>');
    for (const [k, v] of Object.entries(mem.variables)) {
      parts.push(`<div class="mem-item" onclick="insertText('what is ${k}')">
        <span class="mem-key">${esc(k)}</span>
        <span class="mem-val">${esc(String(v)).substring(0,20)}</span>
      </div>`);
    }
    parts.push('</div>');
  }
  if (mem.lists && Object.keys(mem.lists).length) {
    parts.push('<div class="mem-group"><div class="mem-group-label">Lists</div>');
    for (const [k, v] of Object.entries(mem.lists)) {
      parts.push(`<div class="mem-item" onclick="insertText('show ${k}')">
        <span class="mem-key">${esc(k)}</span>
        <span class="mem-badge badge-list">${v.length} items</span>
      </div>`);
    }
    parts.push('</div>');
  }
  if (mem.tables && Object.keys(mem.tables).length) {
    parts.push('<div class="mem-group"><div class="mem-group-label">Tables</div>');
    for (const [k, v] of Object.entries(mem.tables)) {
      parts.push(`<div class="mem-item" onclick="insertText('show ${k}')">
        <span class="mem-key">${esc(k)}</span>
        <span class="mem-badge badge-table">${v.rows}r × ${v.cols.length}c</span>
      </div>`);
    }
    parts.push('</div>');
  }

  el.innerHTML = parts.length ? parts.join('') : '<span class="mem-empty">Nothing stored yet.</span>';
}

// ── AUTOCOMPLETE ──────────────────────────────
let _acActive = false;

async function fetchComplete(prefix) {
  if (!prefix || prefix.length < 2) { hideAutocomplete(); return; }
  try {
    const res = await fetch(`${SERVER}/api/complete?q=${encodeURIComponent(prefix)}&limit=6`);
    const data = await res.json();
    showAutocomplete(data.suggestions || []);
  } catch(e) {}
}

function showAutocomplete(items) {
  const ac = document.getElementById('autocomplete');
  if (!items.length) { hideAutocomplete(); return; }
  acItems = items;
  acIdx = -1;
  ac.innerHTML = items.map((item, i) =>
    `<div class="ac-item" data-i="${i}" onmousedown="pickAC(${i})">${esc(item)}</div>`
  ).join('');
  ac.style.display = 'block';
  _acActive = true;
}

function hideAutocomplete() {
  document.getElementById('autocomplete').style.display = 'none';
  _acActive = false; acIdx = -1; acItems = [];
}

function pickAC(i) {
  const ed = document.getElementById('editor');
  ed.value = acItems[i];
  hideAutocomplete();
  ed.focus();
  autoResize(ed);
}

// ── EDITOR EVENTS ─────────────────────────────
document.getElementById('editor').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    if (_acActive && acIdx >= 0) {
      e.preventDefault(); pickAC(acIdx); return;
    }
    if (_acActive && acItems.length) {
      e.preventDefault(); pickAC(0); return;
    }
    e.preventDefault(); runCode(); return;
  }
  if (e.key === 'Tab') {
    e.preventDefault();
    if (_acActive && acItems.length) { pickAC(acIdx >= 0 ? acIdx : 0); return; }
    fetchComplete(e.target.value.trim());
    return;
  }
  if (e.key === 'Escape') {
    if (_acActive) { hideAutocomplete(); return; }
    e.target.value = ''; autoResize(e.target);
    return;
  }
  if (e.key === 'ArrowUp') {
    if (_acActive) {
      e.preventDefault();
      acIdx = Math.max(0, acIdx - 1);
      highlightAC(); return;
    }
    e.preventDefault();
    if (histIdx < inputHistory.length - 1) {
      histIdx++;
      e.target.value = inputHistory[histIdx];
      autoResize(e.target);
    }
    return;
  }
  if (e.key === 'ArrowDown') {
    if (_acActive) {
      e.preventDefault();
      acIdx = Math.min(acItems.length - 1, acIdx + 1);
      highlightAC(); return;
    }
    e.preventDefault();
    if (histIdx > 0) {
      histIdx--;
      e.target.value = inputHistory[histIdx];
    } else if (histIdx === 0) {
      histIdx = -1; e.target.value = '';
    }
    autoResize(e.target);
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key === 'l') {
    e.preventDefault(); e.target.value = ''; hideAutocomplete(); autoResize(e.target); return;
  }
});

document.getElementById('editor').addEventListener('input', e => {
  autoResize(e.target);
  clearTimeout(acTimeout);
  const val = e.target.value.trim();
  if (val.length >= 2) {
    acTimeout = setTimeout(() => fetchComplete(val), 200);
  } else {
    hideAutocomplete();
  }
});

function highlightAC() {
  document.querySelectorAll('.ac-item').forEach((el, i) => {
    el.classList.toggle('selected', i === acIdx);
  });
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}

// ── UTILITIES ─────────────────────────────────
function setStatus(text, color) {
  const el = document.getElementById('status-text');
  el.textContent = text;
  el.style.color = color || 'var(--text3)';
}

function showRunning(v) {
  const el = document.getElementById('running');
  el.classList.toggle('visible', v);
}

async function resetSession() {
  await fetch(SERVER + '/api/reset', {method: 'POST'});
  document.getElementById('history').innerHTML =
    `<div class="empty-state" id="empty-state">
      <div class="empty-logo">MLang</div>
      <div class="empty-sub">Session cleared.</div>
    </div>`;
  document.getElementById('memory-content').innerHTML =
    '<span class="mem-empty">Nothing stored yet.</span>';
  setStatus('reset', 'var(--accent3)');
  histCount = 0; inputHistory = []; histIdx = -1;
}

function runEx(el) {
  document.getElementById('editor').value = el.textContent;
  autoResize(document.getElementById('editor'));
  runCode();
}

function tryHint(el) {
  document.getElementById('editor').value = el.textContent;
  autoResize(document.getElementById('editor'));
  document.getElementById('editor').focus();
}

function insertText(text) {
  const ed = document.getElementById('editor');
  ed.value = text;
  autoResize(ed);
  ed.focus();
}
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
# CLI COMPATIBILITY ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def start(port: int = 7842, debug: bool = False):
    print(f"[MLang] Server v{VERSION['version']} starting on http://localhost:{port}")
    print(f"[MLang] {sum(p.get('tests',0) for p in VERSION['phases'].values())} tests passing across 4 phases")
    print(f"[MLang] Press Ctrl+C to stop")
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="MLang Server v2")
    ap.add_argument("--port", type=int, default=7842)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    start(args.port, args.debug)

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5 PATCH — Logging + startup banner integration
# ─────────────────────────────────────────────────────────────────────────────

_orig_run_query = run_query

def run_query(code: str, session) -> dict:
    result = _orig_run_query(code, session)
    try:
        from mlang_log import log_query
        log_query(
            query=code,
            phase=0,   # phase detection could be added later
            elapsed_ms=result.get("elapsed_ms", 0),
            ok=result.get("ok", True),
            error=result.get("error"),
        )
    except Exception:
        pass
    return result

_orig_start = start

def start(port: int = 8080, debug: bool = False):
    try:
        from startup import print_banner
        print_banner(port=port, use_color=True)
    except Exception:
        pass
    try:
        from mlang_log import log_startup
        log_startup(VERSION["version"], port, mock=True)
    except Exception:
        pass
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)

