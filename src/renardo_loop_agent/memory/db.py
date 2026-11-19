"""SQLite file location and connections for the long-term memory.

One file holds the LangGraph checkpoints (SqliteSaver tables), the long-term store of kept
loops (SqliteStore, loops.py) and the session index (sessions.py). The path comes from RENARDO_MEMORY_DB (environment or .env), so tests can point
it at tmp_path; the default is data/memory/checkpoints.sqlite (git-ignored).
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_ENV_VAR = "RENARDO_MEMORY_DB"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "memory" / "checkpoints.sqlite"
BUSY_TIMEOUT_S = 10.0  # Wait for the other connection (checkpointer vs. index) instead of failing

# Long-term memory is per user: namespaces ("user", <user_id>, <kind>). Data from before login
# existed belongs to DEFAULT_USER (its namespaces were already ("user", "default", ...)).
# user_id always comes from the logged-in session (auth.py / CLI --user), never from the LLM.
DEFAULT_USER = "default"
USER_ID_PATTERN = re.compile(r"[a-z0-9_-]{3,32}")

_lock = threading.Lock()
_checkpointers: dict[Path, SqliteSaver] = {}
_stores: dict[Path, SqliteStore] = {}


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


def check_user_id(user_id: str) -> str:
    """The user_id if it is a valid name (auth.py rules), else ValueError: a namespace or SQL
    filter is never built from an unchecked value."""
    if not isinstance(user_id, str) or not USER_ID_PATTERN.fullmatch(user_id):
        raise ValueError(f"Invalid user id {user_id!r}")
    return user_id


def user_namespace(user_id: str, kind: str) -> tuple[str, str, str]:
    """("user", <user_id>, <kind>), e.g. ("user", "alice", "loops")."""
    return ("user", check_user_id(user_id), kind)


def open_connection(path: str | Path | None = None, autocommit: bool = False) -> sqlite3.Connection:
    """A new connection that may be used from Streamlit's script threads.

    check_same_thread=False is safe because every user guards its connection with a lock
    (SqliteSaver and SqliteStore have their own; sessions.py uses one per connection).
    autocommit=True (isolation_level=None) is what SqliteStore expects: it runs BEGIN/COMMIT itself.
    """
    target = db_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if autocommit:
        return sqlite3.connect(
            str(target), check_same_thread=False, timeout=BUSY_TIMEOUT_S, isolation_level=None
        )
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


def get_store(path: str | Path | None = None) -> SqliteStore:
    """One SqliteStore (long-term memory) per DB file and process, tables created once."""
    target = db_path(path).resolve()
    with _lock:
        store = _stores.get(target)
        if store is None:
            store = SqliteStore(open_connection(target, autocommit=True))
            store.setup()
            _stores[target] = store
        return store
