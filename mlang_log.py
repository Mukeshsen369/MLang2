"""
MLang Logging
=============
Structured logging to ~/.mlang/logs/mlang.log
  - Rotating: 10MB max, 3 files retained
  - Format: ISO timestamp | level | query | phase | elapsed_ms
  - Access: from mlang_log import log
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime, timezone

_LOG_DIR  = Path.home() / ".mlang" / "logs"
_LOG_FILE = _LOG_DIR / "mlang.log"
_MAX_BYTES = 10 * 1024 * 1024   # 10 MB
_BACKUP_COUNT = 3

# ── Formatter ────────────────────────────────────────────────────────────────

class _MLangFormatter(logging.Formatter):
    def format(self, record):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        level = record.levelname[:5].upper()
        msg = record.getMessage()
        return f"{ts} [{level}] {msg}"

# ── Setup ─────────────────────────────────────────────────────────────────────

def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("mlang")
    if logger.handlers:
        return logger                    # already configured

    logger.setLevel(logging.DEBUG)

    # File handler (always DEBUG+)
    try:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(
            _LOG_FILE, maxBytes=_MAX_BYTES,
            backupCount=_BACKUP_COUNT, encoding="utf-8"
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(_MLangFormatter())
        logger.addHandler(fh)
    except Exception:
        pass  # never crash if logging is broken

    # Console handler (WARNING+ only)
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(_MLangFormatter())
    logger.addHandler(ch)

    return logger

_logger = _setup_logger()

# ── Public API ────────────────────────────────────────────────────────────────

def log_query(query: str, phase: int, elapsed_ms: float,
              ok: bool = True, error: str = None):
    """Log a completed query."""
    status = "OK" if ok else "ERR"
    msg = f'query={query!r:<45} phase={phase} elapsed={elapsed_ms:.1f}ms status={status}'
    if error:
        msg += f' error={error!r}'
    if ok:
        _logger.info(msg)
    else:
        _logger.error(msg)

def log_startup(version: str, port: int, mock: bool):
    """Log server startup."""
    mode = "mock" if mock else "live"
    _logger.info(f"MLang {version} starting — port={port} mode={mode}")

def log_shutdown():
    _logger.info("MLang server shutting down")

def log_error(msg: str, exc: Exception = None):
    if exc:
        _logger.error(f"{msg}: {type(exc).__name__}: {exc}")
    else:
        _logger.error(msg)

def log_info(msg: str):
    _logger.info(msg)

def get_log_path() -> str:
    return str(_LOG_FILE)

def get_recent_logs(n: int = 20) -> list:
    """Return last n log lines as list of strings."""
    try:
        if _LOG_FILE.exists():
            lines = _LOG_FILE.read_text(encoding="utf-8").splitlines()
            return lines[-n:]
    except Exception:
        pass
    return []
