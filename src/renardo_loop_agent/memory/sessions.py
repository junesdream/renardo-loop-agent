"""Session index: one row per conversation (thread_id), in the same SQLite file as the checkpoints.

The checkpoints hold the full graph state; this table only lists the sessions for the UI:
thread_id, the owner (user_id), a title (the first user prompt, shortened) and when the session
was created and last used. All SQL for the index lives here.

Every session belongs to one user: lists, opening and deleting only see the user's own sessions.
Rows from before login existed get user_id 'default' (column added by migration, no data loss).
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from renardo_loop_agent.memory import db
from renardo_loop_agent.memory.db import DEFAULT_USER, check_user_id

TITLE_CHARS = 60
DEFAULT_LIMIT = 30

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    thread_id  TEXT PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    user_id    TEXT NOT NULL DEFAULT 'default'
)
"""
# Tables from before login have no user_id column: add it, old rows become the default user's
_MIGRATE_USER = "ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'"
_USER_INDEX = "CREATE INDEX IF NOT EXISTS sessions_user ON sessions (user_id, updated_at)"

_lock = threading.Lock()  # Guards _connections and every statement on them
_connections: dict[Path, sqlite3.Connection] = {}


@dataclass(frozen=True)
class SessionInfo:
    """One entry of the session index (timestamps are ISO 8601 in UTC)."""

    thread_id: str
    title: str
    created_at: str
    updated_at: str
    user_id: str = DEFAULT_USER


def _now() -> str:
    """Current UTC time; tests replace it for a fixed order."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def make_title(text: str) -> str:
    """One line, at most TITLE_CHARS characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= TITLE_CHARS else flat[: TITLE_CHARS - 1] + "…"


def _connection(path: str | Path | None) -> sqlite3.Connection:
    """The cached index connection for this DB file (call with _lock held)."""
    target = db.db_path(path).resolve()
    conn = _connections.get(target)
    if conn is None:
        conn = db.open_connection(target)
        conn.row_factory = sqlite3.Row
        conn.execute(_SCHEMA)
        migrate(conn)
        conn.commit()
        _connections[target] = conn
    return conn


def migrate(conn: sqlite3.Connection) -> bool:
    """Add the user_id column to a table from before login (old rows: 'default'); True if added."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
    added = "user_id" not in columns
    if added:
        conn.execute(_MIGRATE_USER)
    conn.execute(_USER_INDEX)
    return added


def _row_to_info(row: sqlite3.Row) -> SessionInfo:
    return SessionInfo(
        thread_id=row["thread_id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        user_id=row["user_id"],
    )


def create(
    thread_id: str, title: str = "", db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> SessionInfo:
    """Add a session of `user_id` (no-op if it exists) and return its entry."""
    now = _now()
    with _lock:
        conn = _connection(db_path)
        conn.execute(
            "INSERT OR IGNORE INTO sessions (thread_id, title, created_at, updated_at, user_id) VALUES (?, ?, ?, ?, ?)",
            (thread_id, make_title(title), now, now, check_user_id(user_id)),
        )
        conn.commit()
    info = get(thread_id, db_path=db_path)
    assert info is not None
    return info


def touch(
    thread_id: str, title: str | None = None, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> None:
    """Mark the session as used now; set the title if it has none yet. Creates missing entries
    (owned by `user_id`); the owner of an existing entry never changes."""
    now = _now()
    new_title = make_title(title) if title else ""
    with _lock:
        conn = _connection(db_path)
        conn.execute(
            """
            INSERT INTO sessions (thread_id, title, created_at, updated_at, user_id) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                updated_at = excluded.updated_at,
                title = CASE WHEN sessions.title = '' THEN excluded.title ELSE sessions.title END
            """,
            (thread_id, new_title, now, now, check_user_id(user_id)),
        )
        conn.commit()


def list_sessions(
    limit: int = DEFAULT_LIMIT, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> list[SessionInfo]:
    """Sessions of `user_id`, most recently used first."""
    with _lock:
        rows = (
            _connection(db_path)
            .execute(
                "SELECT * FROM sessions WHERE user_id = ? "
                "ORDER BY updated_at DESC, created_at DESC, rowid DESC LIMIT ?",
                (check_user_id(user_id), limit),
            )
            .fetchall()
        )
    return [_row_to_info(row) for row in rows]


def owned_by(thread_id: str, user_id: str, db_path: str | Path | None = None) -> bool:
    """True if the session exists and belongs to `user_id`."""
    info = get(thread_id, db_path=db_path)
    return info is not None and info.user_id == check_user_id(user_id)


def get(thread_id: str, db_path: str | Path | None = None) -> SessionInfo | None:
    """One session entry, or None."""
    with _lock:
        row = _connection(db_path).execute("SELECT * FROM sessions WHERE thread_id = ?", (thread_id,)).fetchone()
    return _row_to_info(row) if row is not None else None


def delete_session(thread_id: str, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER) -> bool:
    """Delete a session of `user_id`: all its checkpoints and its index entry. True if the entry
    existed. Another user's session is never touched (False, nothing deleted).

    Long-term memory (kept loops, recent proposals, taste) is not touched; it is cleared only
    with Clear memory (memory/context.py).
    """
    if not owned_by(thread_id, user_id, db_path=db_path):
        return False
    db.get_checkpointer(db_path).delete_thread(thread_id)  # Checkpoints first: no orphaned state
    with _lock:
        conn = _connection(db_path)
        deleted = conn.execute("DELETE FROM sessions WHERE thread_id = ?", (thread_id,)).rowcount
        conn.commit()
    return deleted > 0
