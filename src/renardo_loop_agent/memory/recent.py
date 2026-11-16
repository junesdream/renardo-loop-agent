"""Recent proposals: every validated submission, so the agent does not repeat itself.

Stored in the SqliteStore (memory/db.py) under ("user", "default", "recent"), across all
sessions; only the last MAX_RECENT entries are kept. Two codes count as the same loop when
their normalized form (comments and whitespace outside strings removed) is equal.
"""

from __future__ import annotations

import io
import re
import time
import tokenize
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from renardo_loop_agent.memory import db

NAMESPACE = ("user", "default", "recent")
MAX_RECENT = 20
_SEARCH_LIMIT = 1000  # More than ever stored; the store pages by limit

_SKIPPED_TOKENS = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
}


def normalize_code(code: str) -> str:
    """Code without comments and whitespace; whitespace inside strings stays (a space is a rest
    in play patterns)."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return re.sub(r"#[^\n]*|\s+", "", code)  # Not valid Python: plain fallback
    return "".join(token.string for token in tokens if token.type not in _SKIPPED_TOKENS)


def _now() -> str:
    """Current UTC time; tests replace it."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_key() -> str:
    """Sortable by insertion time (nanoseconds), unique even within the same nanosecond."""
    return f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"


def add(code: str, style: str, db_path: str | Path | None = None) -> None:
    """Store a validated proposal and drop everything beyond the newest MAX_RECENT."""
    store = db.get_store(db_path)
    value: dict[str, Any] = {
        "code": code,
        "style": style,
        "created_at": _now(),
        "normalized": normalize_code(code),
    }
    store.put(NAMESPACE, _new_key(), value, index=False)
    keys = sorted((item.key for item in store.search(NAMESPACE, limit=_SEARCH_LIMIT)), reverse=True)
    for key in keys[MAX_RECENT:]:
        store.delete(NAMESPACE, key)


def list_recent(limit: int = MAX_RECENT, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Recent proposals, newest first."""
    items = db.get_store(db_path).search(NAMESPACE, limit=_SEARCH_LIMIT)
    return [item.value for item in sorted(items, key=lambda item: item.key, reverse=True)[:limit]]


def is_recent(code: str, db_path: str | Path | None = None) -> bool:
    """True if the normalized code equals one of the last MAX_RECENT proposals (exact match)."""
    normalized = normalize_code(code)
    return any(
        (entry.get("normalized") or normalize_code(str(entry.get("code", "")))) == normalized
        for entry in list_recent(MAX_RECENT, db_path=db_path)
    )


def clear(db_path: str | Path | None = None) -> int:
    """Delete all recent proposals; returns how many."""
    store = db.get_store(db_path)
    items = store.search(NAMESPACE, limit=_SEARCH_LIMIT)
    for item in items:
        store.delete(NAMESPACE, item.key)
    return len(items)
