"""API step 1.5: sessions.favorite and sessions.settings (memory/sessions.py, agent/session.py):
migration, ownership, list order. The HTTP side is in tests/api/test_sessions.py."""

from __future__ import annotations

import itertools
import sqlite3
from pathlib import Path

import pytest

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent.session import SESSION_NOT_FOUND
from renardo_loop_agent.memory import sessions


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = itertools.count(1)
    monkeypatch.setattr(sessions, "_now", lambda: f"2026-12-01T10:00:{next(counter):02d}+00:00")


def reconnect() -> None:
    """Like an app restart: the next call opens a new connection (and runs migrate() again)."""
    with sessions._lock:
        for conn in sessions._connections.values():
            conn.close()
        sessions._connections.clear()


def columns(path: Path) -> list[str]:
    return [row[1] for row in sqlite3.connect(str(path)).execute("PRAGMA table_info(sessions)")]


def indexes(path: Path) -> set[str]:
    return {row[1] for row in sqlite3.connect(str(path)).execute("PRAGMA index_list(sessions)")}


# ---------------------------------------------------------------- migration


@pytest.mark.parametrize("stage", ["before_login", "before_rename", "before_api"])
def test_old_tables_are_migrated_twice_without_losing_data(tmp_path: Path, stage: str) -> None:
    path = tmp_path / "old.sqlite"
    extra = {"before_login": "", "before_rename": ", user_id TEXT NOT NULL DEFAULT 'default'",
             "before_api": ", user_id TEXT NOT NULL DEFAULT 'default', custom_title TEXT"}[stage]
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE sessions (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', "
        f"created_at TEXT NOT NULL, updated_at TEXT NOT NULL{extra})"
    )
    conn.execute("INSERT INTO sessions (thread_id, title, created_at, updated_at) VALUES ('t1', 'Old loop', '2026-01-01', '2026-01-02')")
    conn.commit()
    conn.close()

    [info] = sessions.list_sessions(db_path=path)  # First migration
    assert (info.thread_id, info.title, info.updated_at) == ("t1", "Old loop", "2026-01-02")
    assert (info.favorite, info.settings, info.custom_title, info.user_id) == (False, None, None, "default")
    assert sessions.set_favorite("t1", True, db_path=path) is True

    reconnect()  # Second migration, on the already migrated table
    [again] = sessions.list_sessions(db_path=path)
    assert again.favorite is True and again.updated_at == "2026-01-02"
    cols = columns(path)
    assert all(cols.count(name) == 1 for name in ("favorite", "settings", "custom_title", "user_id"))
    assert {"sessions_user", "sessions_user_fav"} <= indexes(path)


def test_migrate_on_a_current_table_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "new.sqlite"
    sessions.create("t1", db_path=path)
    before = columns(path)
    conn = sqlite3.connect(str(path))
    assert sessions.migrate(conn) is False  # user_id already there
    assert sessions.migrate(conn) is False
    assert columns(path) == before == ["thread_id", "title", "created_at", "updated_at", "user_id", "custom_title", "favorite", "settings"]


def test_new_rows_default_to_no_favorite_and_no_settings() -> None:
    info = sessions.create("t1", user_id="alice")
    assert (info.favorite, info.settings) == (False, None)


# ---------------------------------------------------------------- favorite


def test_set_favorite_keeps_updated_at_and_title() -> None:
    sessions.create("t1", title="Raw kick", user_id="alice")
    before = sessions.get("t1")
    assert sessions.set_favorite("t1", True, user_id="alice") is True
    on = sessions.get("t1")
    assert on.favorite is True  # type: ignore[union-attr]
    assert (on.updated_at, on.title, on.created_at) == (before.updated_at, before.title, before.created_at)  # type: ignore[union-attr]
    assert sessions.set_favorite("t1", True, user_id="alice") is True  # Same value again: still found
    assert sessions.set_favorite("t1", False, user_id="alice") is True
    assert sessions.get("t1").favorite is False  # type: ignore[union-attr]


def test_touch_keeps_favorite_and_settings() -> None:
    sessions.create("t1", user_id="alice")
    sessions.set_favorite("t1", True, user_id="alice")
    sessions.set_settings("t1", {"tone": "formal"}, user_id="alice")
    sessions.touch("t1", title="First prompt", user_id="alice")
    info = sessions.get("t1")
    assert (info.favorite, info.settings, info.title) == (True, {"tone": "formal"}, "First prompt")  # type: ignore[union-attr]


def test_set_favorite_is_owner_only() -> None:
    sessions.create("t1", user_id="alice")
    assert sessions.set_favorite("t1", True, user_id="bobby") is False
    assert sessions.set_favorite("missing", True, user_id="alice") is False
    assert sessions.get("t1").favorite is False  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        sessions.set_favorite("t1", True, user_id="Not A User")


def test_list_favorites_first() -> None:
    for name in ("a", "b", "c"):
        sessions.create(name, title=name, user_id="alice")
    sessions.set_favorite("a", True, user_id="alice")
    assert [s.thread_id for s in sessions.list_sessions(user_id="alice")] == ["c", "b", "a"]  # Default order
    assert [s.thread_id for s in sessions.list_sessions(user_id="alice", favorites_first=True)] == ["a", "c", "b"]
    sessions.set_favorite("c", True, user_id="alice")
    assert [s.thread_id for s in sessions.list_sessions(user_id="alice", favorites_first=True)] == ["c", "a", "b"]


def test_session_layer_favorite_results() -> None:
    sessions.create("t1", user_id="alice")
    assert session_mod.set_favorite("t1", True, user_id="alice") == "OK: session marked as favorite."
    assert session_mod.set_favorite("t1", False, user_id="alice") == "OK: favorite removed."
    assert session_mod.set_favorite("t1", True, user_id="bobby") == SESSION_NOT_FOUND
    assert session_mod.set_favorite("nope", True, user_id="alice") == SESSION_NOT_FOUND
    sessions.create("t2", user_id="alice")
    session_mod.set_favorite("t2", True, user_id="alice")
    assert next(s.thread_id for s in session_mod.list_sessions(user_id="alice", favorites_first=True)) == "t2"


# ---------------------------------------------------------------- settings


def test_settings_roundtrip_and_owner_only() -> None:
    sessions.create("t1", user_id="alice")
    settings = {"model": "openai/gpt-4.1", "temperature": 0.3, "tools": ["play_code"], "tone": "für Ünïcode"}
    assert sessions.set_settings("t1", settings, user_id="alice") is True
    assert sessions.get("t1").settings == settings  # type: ignore[union-attr]
    assert sessions.set_settings("t1", {"tone": "x"}, user_id="bobby") is False
    assert sessions.get("t1").settings == settings  # type: ignore[union-attr]
    assert sessions.set_settings("t1", None, user_id="alice") is True
    assert sessions.get("t1").settings is None  # type: ignore[union-attr]


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", '"text"', ""])
def test_unreadable_settings_count_as_none(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "s.sqlite"
    sessions.create("t1", db_path=path)
    conn = sqlite3.connect(str(path))
    conn.execute("UPDATE sessions SET settings = ?", (raw,))
    conn.commit()
    conn.close()
    reconnect()
    assert sessions.get("t1", db_path=path).settings is None  # type: ignore[union-attr]
