"""Local user accounts: register and verify, stored in SQLite.

The users table lives in the memory DB (memory/db.py: data/memory/, git-ignored; RENARDO_MEMORY_DB
in tests). Passwords are never stored: only a PBKDF2-HMAC-SHA256 hash with a random 16-byte salt
and PBKDF2_ITERATIONS rounds (both stored per user, so the count can be raised later), compared
in constant time. The standard library only, no new dependency.

The user name is the user_id of everything per user (kept loops, taste, openings, recent
proposals, sessions). Data from before login belongs to "default": whoever registers "default"
(or uses the CLI without --user) sees it.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from renardo_loop_agent.memory import db

PBKDF2_ITERATIONS = 210_000  # OWASP minimum for PBKDF2-HMAC-SHA256 is 210k (task: >= 200k)
SALT_BYTES = 16
HASH_NAME = "sha256"
USERNAME_MIN, USERNAME_MAX = 3, 32
PASSWORD_MIN = 8
PASSWORD_MAX = 1024  # Long inputs would only cost hashing time

INVALID_NAME = (
    f"The user name must be {USERNAME_MIN}-{USERNAME_MAX} characters: lowercase letters, digits, '_' or '-'."
)
SHORT_PASSWORD = f"The password must be at least {PASSWORD_MIN} characters."
LONG_PASSWORD = f"The password must be at most {PASSWORD_MAX} characters."
TAKEN = "This user name is taken. Choose another one or log in."

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id       TEXT PRIMARY KEY,
    password_hash BLOB NOT NULL,
    salt          BLOB NOT NULL,
    iterations    INTEGER NOT NULL,
    created_at    TEXT NOT NULL
)
"""

_lock = threading.Lock()  # Guards _connections and every statement on them
_connections: dict[Path, sqlite3.Connection] = {}
# Compared against when the user does not exist, so an unknown name takes as long as a wrong password
_DUMMY_SALT = secrets.token_bytes(SALT_BYTES)


class AuthError(ValueError):
    """A registration was refused (invalid name, short password, name taken)."""


def normalize_username(username: str) -> str:
    """Trimmed and lowercase ('  Alice ' -> 'alice')."""
    return str(username).strip().lower()


def validate_username(username: str) -> str:
    """The normalized name, or AuthError with INVALID_NAME."""
    name = normalize_username(username)
    if not db.USER_ID_PATTERN.fullmatch(name):
        raise AuthError(INVALID_NAME)
    return name


def hash_password(password: str, salt: bytes, iterations: int = PBKDF2_ITERATIONS) -> bytes:
    return hashlib.pbkdf2_hmac(HASH_NAME, password.encode("utf-8"), salt, iterations)


def _connection(path: str | Path | None) -> sqlite3.Connection:
    """The cached connection for this DB file (call with _lock held)."""
    target = db.db_path(path).resolve()
    conn = _connections.get(target)
    if conn is None:
        conn = db.open_connection(target)
        conn.execute(_SCHEMA)
        conn.commit()
        _connections[target] = conn
    return conn


def register(username: str, password: str, db_path: str | Path | None = None) -> str:
    """Create a user; returns the user_id (the normalized name). Raises AuthError."""
    name = validate_username(username)
    if len(password) < PASSWORD_MIN:
        raise AuthError(SHORT_PASSWORD)
    if len(password) > PASSWORD_MAX:
        raise AuthError(LONG_PASSWORD)
    salt = secrets.token_bytes(SALT_BYTES)
    digest = hash_password(password, salt)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with _lock:
        conn = _connection(db_path)
        try:
            conn.execute(
                "INSERT INTO users (user_id, password_hash, salt, iterations, created_at) VALUES (?, ?, ?, ?, ?)",
                (name, digest, salt, PBKDF2_ITERATIONS, now),
            )
        except sqlite3.IntegrityError:
            raise AuthError(TAKEN) from None
        conn.commit()
    return name


def verify(username: str, password: str, db_path: str | Path | None = None) -> str | None:
    """The user_id if name and password match, else None (same answer and about the same time
    for an unknown user and a wrong password)."""
    name = normalize_username(username)
    row = None
    if db.USER_ID_PATTERN.fullmatch(name) and len(password) <= PASSWORD_MAX:
        with _lock:
            row = (
                _connection(db_path)
                .execute("SELECT password_hash, salt, iterations FROM users WHERE user_id = ?", (name,))
                .fetchone()
            )
    if row is None:
        hmac.compare_digest(hash_password(password[:PASSWORD_MAX], _DUMMY_SALT), b"\0" * 32)
        return None
    stored, salt, iterations = bytes(row[0]), bytes(row[1]), int(row[2])
    return name if hmac.compare_digest(hash_password(password, salt, iterations), stored) else None


def user_exists(username: str, db_path: str | Path | None = None) -> bool:
    name = normalize_username(username)
    with _lock:
        return _connection(db_path).execute("SELECT 1 FROM users WHERE user_id = ?", (name,)).fetchone() is not None
