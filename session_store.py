"""
MLang Session Persistence
=========================
Save and load named sessions to ~/.mlang/sessions/.
Each session stores its variable dict as JSON.

Usage:
  from session_store import save_session, load_session, list_sessions
"""

import json
import re
from pathlib import Path
from datetime import datetime, timezone

_SESSION_DIR = Path.home() / ".mlang" / "sessions"


def _session_path(name: str) -> Path:
    # Sanitize name: alphanumeric, dash, underscore only
    safe = re.sub(r"[^\w\-]", "_", name)[:64]
    return _SESSION_DIR / f"{safe}.json"


def save_session(name: str, variables: dict) -> str:
    """Save variables dict as a named session. Returns path."""
    _SESSION_DIR.mkdir(parents=True, exist_ok=True)
    p = _session_path(name)
    data = {
        "name": name,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "variables": {k: v for k, v in variables.items() if k != "result"},
    }
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(p)


def load_session(name: str) -> dict:
    """Load a named session. Returns variables dict or empty dict."""
    p = _session_path(name)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data.get("variables", {})
    except Exception:
        return {}


def list_sessions() -> list:
    """Return list of saved session names with metadata."""
    if not _SESSION_DIR.exists():
        return []
    sessions = []
    for p in sorted(_SESSION_DIR.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            sessions.append({
                "name": data.get("name", p.stem),
                "saved_at": data.get("saved_at", ""),
                "variables": list(data.get("variables", {}).keys()),
            })
        except Exception:
            pass
    return sessions


def delete_session(name: str) -> bool:
    """Delete a named session. Returns True if deleted."""
    p = _session_path(name)
    if p.exists():
        p.unlink()
        return True
    return False
