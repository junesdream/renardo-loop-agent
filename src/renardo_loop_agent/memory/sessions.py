"""Session index: one row per conversation (thread_id), in the same SQLite file as the checkpoints.

The checkpoints hold the full graph state; this table only lists the sessions for the UI:
thread_id, the owner (user_id), a title (the first user prompt, shortened) and when the session
was created and last used. All SQL for the index lives here.

Every session belongs to one user: lists, opening and deleting only see the user's own sessions.
Rows from before login existed get user_id 'default' (column added by migration, no data loss).

A user can rename a session (Step 46): the custom title is a separate nullable column, so the
first prompt (title) stays and NULL means "show the default label". Renaming never changes
updated_at, so the list order stays.

Step 1.5 (API): two more columns. `favorite` (0 / 1) marks a session; the list can put favorites
first. Marking never changes updated_at. `settings` holds the session's agent settings as JSON
(model, temperature, max tokens, tone, explanation, tools); NULL means "today's defaults".
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from renardo_loop_agent.memory import db
from renardo_loop_agent.memory.db import DEFAULT_USER, check_user_id

TITLE_CHARS = 60
CUSTOM_TITLE_CHARS = 80
DEFAULT_LIMIT = 30

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    thread_id  TEXT PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    user_id    TEXT NOT NULL DEFAULT 'default',
    custom_title TEXT,
    favorite   INTEGER NOT NULL DEFAULT 0,
    settings   TEXT
)
"""
# Tables from before login have no user_id column: add it, old rows become the default user's
_MIGRATE_USER = "ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'"
_USER_INDEX = "CREATE INDEX IF NOT EXISTS sessions_user ON sessions (user_id, updated_at)"
# Tables from before Step 46 have no custom_title column: add it, old rows get NULL (default label)
_MIGRATE_CUSTOM_TITLE = "ALTER TABLE sessions ADD COLUMN custom_title TEXT"
# Tables from before the API (Step 1.5) have no favorite / settings columns: old rows are no
# favorite (0) and have no stored settings (NULL)
_MIGRATE_FAVORITE = "ALTER TABLE sessions ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0"
_MIGRATE_SETTINGS = "ALTER TABLE sessions ADD COLUMN settings TEXT"
_FAVORITE_INDEX = "CREATE INDEX IF NOT EXISTS sessions_user_fav ON sessions (user_id, favorite, updated_at)"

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
    custom_title: str | None = None  # Set by the user (rename); None: the default label
    favorite: bool = False
    settings: dict[str, Any] | None = None  # The session's agent settings; None: not stored yet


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
    """Add the columns an older table lacks, each only if it is missing: user_id (from before
    login, old rows: 'default'), custom_title (from before Step 46, old rows: NULL), favorite and
    settings (from before the API, old rows: 0 / NULL). True if user_id was added. Additive and
    idempotent: no data is changed, so it is safe to run on every connection."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
    added = "user_id" not in columns
    if added:
        conn.execute(_MIGRATE_USER)
    if "custom_title" not in columns:
        conn.execute(_MIGRATE_CUSTOM_TITLE)
    if "favorite" not in columns:
        conn.execute(_MIGRATE_FAVORITE)
    if "settings" not in columns:
        conn.execute(_MIGRATE_SETTINGS)
    conn.execute(_USER_INDEX)
    conn.execute(_FAVORITE_INDEX)
    return added


def _load_settings(raw: str | None) -> dict[str, Any] | None:
    """The stored settings JSON as a dict; None if there is none or it is not a JSON object."""
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _row_to_info(row: sqlite3.Row) -> SessionInfo:
    return SessionInfo(
        thread_id=row["thread_id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        user_id=row["user_id"],
        custom_title=row["custom_title"],
        favorite=bool(row["favorite"]),
        settings=_load_settings(row["settings"]),
    )


def clean_custom_title(title: str | None) -> str | None:
    """One line, stripped, at most CUSTOM_TITLE_CHARS characters; None for an empty title."""
    flat = " ".join(str(title or "").split())
    return flat[:CUSTOM_TITLE_CHARS] or None


def rename(
    thread_id: str, title: str | None, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> bool:
    """Set the custom title of a session of `user_id` (an empty title resets it to the default
    label). True if the session exists and belongs to the user; another user's session is never
    changed. updated_at stays, so the list order does not change."""
    custom = clean_custom_title(title)
    with _lock:
        conn = _connection(db_path)
        changed = conn.execute(
            "UPDATE sessions SET custom_title = ? WHERE thread_id = ? AND user_id = ?",
            (custom, thread_id, check_user_id(user_id)),
        ).rowcount
        conn.commit()
    return changed > 0


def set_favorite(
    thread_id: str, favorite: bool, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> bool:
    """Mark or unmark a session of `user_id` as favorite. True if the session exists and belongs
    to the user (also when the flag does not change); another user's session is never changed.
    updated_at stays, so the list order within the group does not change."""
    with _lock:
        conn = _connection(db_path)
        changed = conn.execute(
            "UPDATE sessions SET favorite = ? WHERE thread_id = ? AND user_id = ?",
            (1 if favorite else 0, thread_id, check_user_id(user_id)),
        ).rowcount
        conn.commit()
    return changed > 0


def set_settings(
    thread_id: str, settings: dict[str, Any] | None, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> bool:
    """Store the agent settings (a JSON object; None clears them) of a session of `user_id`.
    True if the session exists and belongs to the user. updated_at stays."""
    raw = json.dumps(settings, ensure_ascii=False, sort_keys=True) if settings is not None else None
    with _lock:
        conn = _connection(db_path)
        changed = conn.execute(
            "UPDATE sessions SET settings = ? WHERE thread_id = ? AND user_id = ?",
            (raw, thread_id, check_user_id(user_id)),
        ).rowcount
        conn.commit()
    return changed > 0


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
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
    *,
    user_id: str = DEFAULT_USER,
    favorites_first: bool = False,
) -> list[SessionInfo]:
    """Sessions of `user_id`, most recently used first; with favorites_first the favorites come
    first (each group newest first)."""
    order = "ORDER BY updated_at DESC, created_at DESC, rowid DESC"
    if favorites_first:
        order = "ORDER BY favorite DESC, updated_at DESC, created_at DESC, rowid DESC"
    with _lock:
        rows = (
            _connection(db_path)
            .execute(f"SELECT * FROM sessions WHERE user_id = ? {order} LIMIT ?", (check_user_id(user_id), limit))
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
