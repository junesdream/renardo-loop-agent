"""Step 46: renaming sessions. Storage (memory/sessions.py, incl. the migration of an old table),
the list label (agent/session.py) and the session API. The UI flow is in test_app.py."""

from __future__ import annotations

import itertools
import sqlite3
from pathlib import Path

import pytest

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent.session import SESSION_NOT_FOUND
from renardo_loop_agent.memory import sessions
from renardo_loop_agent.memory.sessions import SessionInfo

ARRANGE_VALUES = {"mode": "arrange", "arrange_request": {"style": "hypnotic", "minutes": 3}}


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """sessions._now() returns increasing fixed timestamps."""
    handed: list[str] = []
    counter = itertools.count(1)

    def now() -> str:
        handed.append(f"2026-11-21T10:00:{next(counter):02d}+00:00")
        return handed[-1]

    monkeypatch.setattr(sessions, "_now", now)
    return handed


def reconnect() -> None:
    """Like an app restart: the next call opens a new connection to the same file."""
    with sessions._lock:
        for conn in sessions._connections.values():
            conn.close()
        sessions._connections.clear()


# ---------------------------------------------------------------- storage


def test_rename_and_reload_shows_the_new_title(clock: list[str]) -> None:
    sessions.create("old", title="Make a raw kick", user_id="alice")
    sessions.create("new", title="Explain pentatonic scale", user_id="alice")
    before = sessions.get("old")

    assert sessions.rename("old", "  Pentatonic jam  ", user_id="alice") is True
    reconnect()
    info = sessions.get("old")
    assert info is not None and info.custom_title == "Pentatonic jam"
    assert info.title == "Make a raw kick"  # The first prompt stays
    assert before is not None and info.updated_at == before.updated_at  # Order unchanged
    assert [s.thread_id for s in sessions.list_sessions(user_id="alice")] == ["new", "old"]
    assert session_mod.session_label(info, {}).startswith("🔁 Pentatonic jam · ")


def test_empty_title_resets_to_the_default_label(clock: list[str]) -> None:
    sessions.create("t1", title="Make a raw kick")
    sessions.rename("t1", "My loop")
    assert sessions.rename("t1", "   ") is True
    info = sessions.get("t1")
    assert info is not None and info.custom_title is None
    assert session_mod.session_label(info, {}).startswith("🔁 Make a raw kick · ")


def test_custom_title_is_one_line_of_at_most_80_characters(clock: list[str]) -> None:
    sessions.create("t1", title="Kick")
    sessions.rename("t1", "x" * 100)
    info = sessions.get("t1")
    assert info is not None and info.custom_title == "x" * sessions.CUSTOM_TITLE_CHARS == "x" * 80
    sessions.rename("t1", "  two\n  lines ")
    info = sessions.get("t1")
    assert info is not None and info.custom_title == "two lines"


def test_other_users_session_cannot_be_renamed(clock: list[str]) -> None:
    sessions.create("t1", title="Alice's loop", user_id="alice")
    assert sessions.rename("t1", "Hacked", user_id="bob") is False
    assert sessions.rename("missing", "Name", user_id="alice") is False
    info = sessions.get("t1")
    assert info is not None and info.custom_title is None
    assert session_mod.rename_session("t1", "Hacked", user_id="bob") == SESSION_NOT_FOUND


@pytest.mark.parametrize("with_user_column", [True, False])
def test_old_table_without_the_column_is_migrated(tmp_path: Path, with_user_column: bool) -> None:
    """A DB from before Step 46 (and one from before login): the column is added once, old
    rows keep working with the default label."""
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(str(path))
    user_column = ", user_id TEXT NOT NULL DEFAULT 'default'" if with_user_column else ""
    conn.execute(
        "CREATE TABLE sessions (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', "
        f"created_at TEXT NOT NULL, updated_at TEXT NOT NULL{user_column})"
    )
    conn.execute(
        "INSERT INTO sessions (thread_id, title, created_at, updated_at) "
        "VALUES ('old-thread', 'Old loop', '2026-01-01', '2026-01-02')"
    )
    conn.commit()
    conn.close()

    [info] = sessions.list_sessions(db_path=path, user_id="default")
    assert (info.thread_id, info.title, info.custom_title) == ("old-thread", "Old loop", None)
    assert sessions.rename("old-thread", "Renamed", db_path=path) is True
    assert sessions.get("old-thread", db_path=path).custom_title == "Renamed"  # type: ignore[union-attr]

    # Running the migration again (another connection) changes nothing
    reconnect()
    columns = [row[1] for row in sqlite3.connect(str(path)).execute("PRAGMA table_info(sessions)")]
    assert columns.count("custom_title") == 1
    assert sessions.get("old-thread", db_path=path).custom_title == "Renamed"  # type: ignore[union-attr]


# ---------------------------------------------------------------- label and API


def test_markdown_in_titles_is_escaped() -> None:
    info = SessionInfo("t1", "Kick", "2026-11-21T10:00:00+00:00", "2026-11-21T10:00:00+00:00",
                       custom_title="**bold** [link](http://x) :red[c] `code` a_b")
    title = session_mod.session_label(info, {}).removeprefix("🔁 ").split(" · ")[0]
    assert title == r"\*\*bold\*\* \[link\](http://x) :red\[c\] \`code\` a\_b"
    # The first prompt is escaped too
    plain = SessionInfo("t2", "make it **loud**", "2026-11-21T10:00:00+00:00", "2026-11-21T10:00:00+00:00")
    assert session_mod.session_label(plain, {}).startswith(r"🔁 make it \*\*loud\*\* · ")


def test_custom_title_of_an_arrangement_keeps_icon_stage_and_date() -> None:
    info = SessionInfo("t1", "Plan a 3-minute hypnotic techno track.", "2026-11-21T10:00:00+00:00",
                       "2026-11-21T10:00:00+00:00", custom_title="Friday set")
    label = session_mod.session_label(info, ARRANGE_VALUES)
    assert label.startswith("🎼 Friday set · plan · ")
    default = session_mod.session_label(SessionInfo("t2", "x", info.created_at, info.updated_at), ARRANGE_VALUES)
    assert default.startswith("🎼 hypnotic · 3 min · plan · ")


def test_rename_session_api_messages(clock: list[str]) -> None:
    sessions.create("t1", title="Kick", user_id="alice")
    assert session_mod.rename_session("t1", "Acid jam", user_id="alice") == "OK: session renamed."
    assert session_mod.rename_session("t1", "", user_id="alice") == "OK: session name reset."
