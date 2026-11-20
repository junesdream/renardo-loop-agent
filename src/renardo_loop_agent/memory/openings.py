"""Recent openings: the first proposal of every loop session and of section 1 of every
arrangement (Decision 36, variety C).

Stored in the SqliteStore under ("user", <user_id>, "openings"), next to the recent proposals.
The next opening gets the last ones of the same style as context ("sound clearly different"),
and a proposal that is almost the same as one of them gets exactly one retry.
"""

from __future__ import annotations

import difflib
import itertools
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from renardo_loop_agent.memory import db
from renardo_loop_agent.memory.recent import normalize_code
from renardo_loop_agent.rag.sound_library import STYLE_ALIASES, STYLES

KIND = "openings"
NAMESPACE = db.user_namespace(db.DEFAULT_USER, KIND)  # The default user's (data from before login)
MAX_OPENINGS = 30  # Kept overall; the context uses the last OPENINGS_IN_CONTEXT of one style
OPENINGS_IN_CONTEXT = 3
SIMILARITY_LIMIT = 0.9  # Above this, an opening counts as too similar to a recent one
UNKNOWN_STYLE = "unknown"
_SEARCH_LIMIT = 1000


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_key() -> str:
    """Sortable by insertion time (nanoseconds), unique even within the same nanosecond."""
    return f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"


def opening_similarity(a: str, b: str) -> float:
    """Similarity of two codes from 0 to 1: difflib ratio of the normalized code (comments and
    whitespace outside strings ignored), so formatting alone never makes codes different."""
    return difflib.SequenceMatcher(None, normalize_code(a), normalize_code(b)).ratio()


def request_style(text: str) -> str | None:
    """The first style named in a request ('a dark acid loop' -> 'acid'); None if none."""
    words = re.findall(r"[a-z]+", text.lower())
    candidates = [f"{a}_{b}" for a, b in itertools.pairwise(words)] + words
    for word in candidates:
        style = STYLE_ALIASES.get(word, word)
        if style in STYLES:
            return style
    return None


def add(
    code: str, style: str | None, db_path: str | Path | None = None, *, user_id: str = db.DEFAULT_USER
) -> None:
    """Store an opening of `user_id` and drop everything beyond their newest MAX_OPENINGS."""
    store = db.get_store(db_path)
    namespace = db.user_namespace(user_id, KIND)
    value: dict[str, Any] = {"code": code, "style": style or UNKNOWN_STYLE, "created_at": _now()}
    store.put(namespace, _new_key(), value, index=False)
    keys = sorted((item.key for item in store.search(namespace, limit=_SEARCH_LIMIT)), reverse=True)
    for key in keys[MAX_OPENINGS:]:
        store.delete(namespace, key)


def list_openings(
    style: str | None = None,
    limit: int = OPENINGS_IN_CONTEXT,
    db_path: str | Path | None = None,
    *,
    user_id: str = db.DEFAULT_USER,
) -> list[dict[str, Any]]:
    """The newest openings of `user_id` in `style` (all styles if None), newest first."""
    items = sorted(
        db.get_store(db_path).search(db.user_namespace(user_id, KIND), limit=_SEARCH_LIMIT),
        key=lambda item: item.key,
        reverse=True,
    )
    values = [item.value for item in items if style is None or item.value.get("style") == style]
    return values[:limit]


def too_similar(code: str, openings: list[dict[str, Any]]) -> bool:
    """True if `code` is more than SIMILARITY_LIMIT similar to one of the openings."""
    return any(opening_similarity(code, str(o.get("code", ""))) > SIMILARITY_LIMIT for o in openings)


def clear(db_path: str | Path | None = None, *, user_id: str = db.DEFAULT_USER) -> int:
    """Delete the openings of `user_id` (other users keep theirs); returns how many."""
    store = db.get_store(db_path)
    namespace = db.user_namespace(user_id, KIND)
    items = store.search(namespace, limit=_SEARCH_LIMIT)
    for item in items:
        store.delete(namespace, item.key)
    return len(items)
