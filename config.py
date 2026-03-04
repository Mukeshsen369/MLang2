"""
MLang Configuration System
===========================
Reads from (in order of precedence):
  1. Environment variables  (MLANG_*)
  2. ~/.mlang/config.json
  3. Defaults

Access anywhere:  from config import cfg
"""

import os
import json
from pathlib import Path

_CONFIG_DIR  = Path.home() / ".mlang"
_CONFIG_FILE = _CONFIG_DIR / "config.json"

_DEFAULTS = {
    "network":        True,         # Enable live data fetching
    "mock_live_data": True,         # Use mock data when network off
    "cache_dir":      str(_CONFIG_DIR / "cache"),
    "log_level":      "WARNING",
    "server_host":    "127.0.0.1",
    "server_port":    8000,
    "rate_limit":     60,           # requests per minute
    "output_format":  "text",       # "text" | "json"
    "color":          True,
    "version":        "1.0.0",
    "phases":         [1, 2, 3, 4],
}

_ENV_MAP = {
    "MLANG_NETWORK":        ("network",        bool),
    "MLANG_MOCK":           ("mock_live_data", bool),
    "MLANG_CACHE_DIR":      ("cache_dir",      str),
    "MLANG_LOG_LEVEL":      ("log_level",      str),
    "MLANG_HOST":           ("server_host",    str),
    "MLANG_PORT":           ("server_port",    int),
    "MLANG_RATE_LIMIT":     ("rate_limit",     int),
    "MLANG_FORMAT":         ("output_format",  str),
    "MLANG_COLOR":          ("color",          bool),
}


def _load() -> dict:
    cfg = dict(_DEFAULTS)
    # File overrides
    if _CONFIG_FILE.exists():
        try:
            with open(_CONFIG_FILE) as f:
                file_cfg = json.load(f)
            cfg.update(file_cfg)
        except Exception:
            pass
    # Env overrides
    for env_key, (cfg_key, typ) in _ENV_MAP.items():
        val = os.environ.get(env_key)
        if val is not None:
            if typ == bool:
                cfg[cfg_key] = val.lower() in ("1", "true", "yes")
            else:
                try:
                    cfg[cfg_key] = typ(val)
                except Exception:
                    pass
    return cfg


class _Config:
    def __init__(self):
        self._data = _load()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self._data.get(name)

    def get(self, key, default=None):
        return self._data.get(key, default)

    def save(self, updates: dict):
        """Persist updates to ~/.mlang/config.json."""
        _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        existing = {}
        if _CONFIG_FILE.exists():
            try:
                with open(_CONFIG_FILE) as f:
                    existing = json.load(f)
            except Exception:
                pass
        existing.update(updates)
        with open(_CONFIG_FILE, "w") as f:
            json.dump(existing, f, indent=2)
        self._data.update(updates)

    def reload(self):
        self._data = _load()

    def as_dict(self) -> dict:
        return dict(self._data)


cfg = _Config()
