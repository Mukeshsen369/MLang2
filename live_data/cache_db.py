"""
MLang Persistent Cache — SQLite backend
=========================================
Replaces the in-memory TTL cache in live_data/client.py.
Survives restarts. Lets you query stale data offline.

Tables:
  cache(key TEXT PK, value TEXT, cached_at REAL, ttl_s INTEGER)

Usage:
  from live_data.cache_db import get_cached, set_cached, clear_expired
"""

import sqlite3
import json
import time
from pathlib import Path
from typing import Optional, Any

_CACHE_DIR = Path.home() / ".mlang" / "cache"
_CACHE_DB  = _CACHE_DIR / "live_data.db"

_DDL = """
CREATE TABLE IF NOT EXISTS mlang_cache (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    cached_at  REAL NOT NULL,
    ttl_s      INTEGER NOT NULL DEFAULT 300,
    hits       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_mlang_cache_at ON mlang_cache(cached_at);
"""

def _conn() -> sqlite3.Connection:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(_CACHE_DB), check_same_thread=False)
    c.executescript(_DDL)
    c.commit()
    return c


def get_cached(key: str) -> Optional[str]:
    """Return cached value if still fresh, else None."""
    try:
        with _conn() as c:
            row = c.execute(
                "SELECT value, cached_at, ttl_s FROM mlang_cache WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            value, cached_at, ttl_s = row
            age = time.time() - cached_at
            if age > ttl_s:
                return None      # stale
            # Update hit counter
            c.execute("UPDATE mlang_cache SET hits = hits + 1 WHERE key = ?", (key,))
            return value
    except Exception:
        return None


def get_stale(key: str) -> Optional[tuple]:
    """Return (value, age_seconds) even if stale — for offline fallback."""
    try:
        with _conn() as c:
            row = c.execute(
                "SELECT value, cached_at FROM mlang_cache WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            value, cached_at = row
            age = time.time() - cached_at
            return (value, age)
    except Exception:
        return None


def set_cached(key: str, value: str, ttl_s: int = 300):
    """Store value with TTL."""
    try:
        with _conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO mlang_cache(key, value, cached_at, ttl_s, hits) "
                "VALUES (?, ?, ?, ?, 0)",
                (key, value, time.time(), ttl_s)
            )
    except Exception:
        pass


def clear_expired():
    """Delete all entries past their TTL."""
    try:
        with _conn() as c:
            now = time.time()
            deleted = c.execute(
                "DELETE FROM mlang_cache WHERE (? - cached_at) > ttl_s", (now,)
            ).rowcount
            return deleted
    except Exception:
        return 0


def clear_all():
    """Wipe entire cache."""
    try:
        with _conn() as c:
            c.execute("DELETE FROM mlang_cache")
            return True
    except Exception:
        return False


def stats() -> dict:
    """Return cache statistics."""
    try:
        with _conn() as c:
            total = c.execute("SELECT COUNT(*) FROM mlang_cache").fetchone()[0]
            fresh = c.execute(
                "SELECT COUNT(*) FROM mlang_cache WHERE (? - cached_at) <= ttl_s",
                (time.time(),)
            ).fetchone()[0]
            hits = c.execute("SELECT SUM(hits) FROM mlang_cache").fetchone()[0] or 0
            size = _CACHE_DB.stat().st_size if _CACHE_DB.exists() else 0
            return {
                "total_entries": total,
                "fresh_entries": fresh,
                "stale_entries": total - fresh,
                "total_hits": hits,
                "db_size_kb": round(size / 1024, 1),
                "db_path": str(_CACHE_DB),
            }
    except Exception:
        return {}


def cached(key: str, ttl_s: int = 300):
    """Decorator: cache a function's string return value."""
    def decorator(fn):
        def wrapper(*args, **kwargs):
            result = get_cached(key)
            if result is not None:
                return result
            result = fn(*args, **kwargs)
            if result is not None:
                set_cached(key, result, ttl_s)
            return result
        return wrapper
    return decorator
