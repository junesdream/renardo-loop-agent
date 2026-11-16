"""SQLite file location and connections for the long-term memory.

One file holds both the LangGraph checkpoints (SqliteSaver tables) and the session index
(sessions.py). The path comes from RENARDO_MEMORY_DB (environment or .env), so tests can point
it at tmp_path; the default is data/memory/checkpoints.sqlite (git-ignored).
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_ENV_VAR = "RENARDO_MEMORY_DB"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "memory" / "checkpoints.sqlite"
BUSY_TIMEOUT_S = 10.0  # Wait for the other connection (checkpointer vs. index) instead of failing

_lock = threading.Lock()
_checkpointers: dict[Path, SqliteSaver] = {}


def db_path(path: str | Path | None = None) -> Path:
    """The memory DB file: explicit path, else RENARDO_MEMORY_DB, else the default."""
    if path is not None:
        return Path(path)
    load_dotenv()  # Never overrides variables that are already set (e.g. by tests)
    configured = os.getenv(DB_ENV_VAR, "").strip()
    if not configured:
        return DEFAULT_DB_PATH
    path = Path(configured).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path  # Relative to the project, not the cwd


def open_connection(path: str | Path | None = None) -> sqlite3.Connection:
    """A new connection that may be used from Streamlit's script threads.

    check_same_thread=False is safe because every user guards its connection with a lock
    (SqliteSaver has its own; sessions.py uses one per connection).
    """
    target = db_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(target), check_same_thread=False, timeout=BUSY_TIMEOUT_S)


def get_checkpointer(path: str | Path | None = None) -> SqliteSaver:
    """One SqliteSaver per DB file and process, shared by all sessions (tables created once)."""
    target = db_path(path).resolve()
    with _lock:
        saver = _checkpointers.get(target)
        if saver is None:
            saver = SqliteSaver(open_connection(target))
            saver.setup()
            _checkpointers[target] = saver
        return saver
