"""Session endpoints (step 1.5): list order, ownership, rename, favorite, settings, delete."""

from __future__ import annotations

import itertools
import json
import sqlite3
from pathlib import Path

import pytest
from api_helpers import assert_error
from fastapi.testclient import TestClient

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.api.locks import session_locks
from renardo_loop_agent.core import settings as core_settings
from renardo_loop_agent.core.ui_defaults import default_session_settings
from renardo_loop_agent.memory import sessions as session_index

pytestmark = pytest.mark.usefixtures("fake_llm")

SESSIONS = "/api/v1/sessions"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """session_index._now() hands out increasing timestamps, so the order is fixed."""
    counter = itertools.count(1)
    monkeypatch.setattr(session_index, "_now", lambda: f"2026-12-01T10:00:{next(counter):02d}+00:00")


def add(thread_id: str, title: str = "a prompt", user_id: str = "alice") -> None:
    """A used session in the index (title set), without running the agent."""
    session_index.create(thread_id, user_id=user_id)
    if title:
        session_index.touch(thread_id, title=title, user_id=user_id)


def ids(response) -> list[str]:  # type: ignore[no-untyped-def]
    assert response.status_code == 200, response.text
    return [entry["id"] for entry in response.json()]


def stored_settings(memory_db: Path, thread_id: str) -> dict | None:  # type: ignore[type-arg]
    row = sqlite3.connect(str(memory_db)).execute("SELECT settings FROM sessions WHERE thread_id = ?", (thread_id,)).fetchone()
    return json.loads(row[0]) if row and row[0] else None


# ---------------------------------------------------------------- list


def test_list_needs_login(client: TestClient) -> None:
    assert_error(client.get(SESSIONS), 401, "not_authenticated")


def test_list_is_empty_and_hides_untitled_sessions(alice: TestClient) -> None:
    assert alice.get(SESSIONS).json() == []
    add("hidden", title="")  # Never used: no first prompt
    assert alice.get(SESSIONS).json() == []


def test_list_order_favorites_first_then_newest(alice: TestClient) -> None:
    for name in ("s1", "s2", "s3", "s4"):  # s4 is the newest
        add(name)
    assert ids(alice.get(SESSIONS)) == ["s4", "s3", "s2", "s1"]
    assert alice.patch(f"{SESSIONS}/s1", json={"favorite": True}).status_code == 200
    assert alice.patch(f"{SESSIONS}/s3", json={"favorite": True}).status_code == 200
    assert ids(alice.get(SESSIONS)) == ["s3", "s1", "s4", "s2"]
    assert alice.patch(f"{SESSIONS}/s3", json={"favorite": False}).status_code == 200
    assert ids(alice.get(SESSIONS)) == ["s1", "s4", "s3", "s2"]


def test_list_entry_fields(alice: TestClient) -> None:
    add("s1", title="Make a raw kick")
    [entry] = alice.get(SESSIONS).json()
    assert entry["id"] == "s1" and entry["title"] == "Make a raw kick"
    assert entry["custom_title"] is None and entry["favorite"] is False
    assert entry["created_at"] <= entry["updated_at"]
    assert set(entry) == {"id", "title", "custom_title", "favorite", "mode", "stage", "created_at", "updated_at"}


def test_list_shows_mode_and_stage_of_an_arrangement(alice: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    add("arr")
    add("loop")
    values = {"arr": {"mode": "arrange", "arrange_request": {"style": "hypnotic", "minutes": 3}}, "loop": {"mode": "loop"}}
    monkeypatch.setattr(session_mod, "session_values", lambda thread_id, db_path=None: values[thread_id])
    entries = {e["id"]: e for e in alice.get(SESSIONS).json()}
    assert (entries["arr"]["mode"], entries["arr"]["stage"]) == ("arrange", "plan")
    assert (entries["loop"]["mode"], entries["loop"]["stage"]) == ("loop", None)


def test_list_limit(alice: TestClient) -> None:
    for name in ("s1", "s2", "s3"):
        add(name)
    assert ids(alice.get(SESSIONS, params={"limit": 2})) == ["s3", "s2"]
    assert alice.get(SESSIONS, params={"limit": 0}).status_code == 422


# ---------------------------------------------------------------- ownership


def test_other_users_sessions_are_not_listed_and_give_404(alice: TestClient, bob: TestClient) -> None:
    add("mine", title="alice only")
    add("theirs", title="bob only", user_id="bobby")
    assert ids(alice.get(SESSIONS)) == ["mine"]
    assert ids(bob.get(SESSIONS)) == ["theirs"]

    url = f"{SESSIONS}/mine"
    assert_error(bob.get(url), 404, "session_not_found")
    assert_error(bob.patch(url, json={"title": "stolen", "favorite": True}), 404, "session_not_found")
    assert_error(bob.delete(url), 404, "session_not_found")
    assert_error(alice.get(f"{SESSIONS}/unknown"), 404, "session_not_found")
    # The 404s changed nothing
    entry = alice.get(SESSIONS).json()[0]
    assert (entry["custom_title"], entry["favorite"]) == (None, False)
    assert alice.get(url).status_code == 200


def test_session_routes_need_login(client: TestClient) -> None:
    add("s1")
    for response in (client.get(f"{SESSIONS}/s1"), client.patch(f"{SESSIONS}/s1", json={"favorite": True}),
                     client.delete(f"{SESSIONS}/s1"), client.post(SESSIONS, json={})):
        assert_error(response, 401, "not_authenticated")


# ---------------------------------------------------------------- rename and favorite


def test_rename_and_reset(alice: TestClient) -> None:
    add("s1", title="Make a raw kick")
    response = alice.patch(f"{SESSIONS}/s1", json={"title": "  Friday   set "})
    assert response.status_code == 200
    assert response.json()["custom_title"] == "Friday set"
    assert response.json()["title"] == "Make a raw kick"  # The first prompt stays
    assert alice.patch(f"{SESSIONS}/s1", json={"title": ""}).json()["custom_title"] is None


def test_favorite_toggle_keeps_updated_at(alice: TestClient) -> None:
    add("s1")
    before = alice.get(SESSIONS).json()[0]["updated_at"]
    on = alice.patch(f"{SESSIONS}/s1", json={"favorite": True}).json()
    assert on["favorite"] is True and on["updated_at"] == before
    off = alice.patch(f"{SESSIONS}/s1", json={"favorite": False}).json()
    assert off["favorite"] is False and off["updated_at"] == before
    assert session_index.get("s1").updated_at == before  # type: ignore[union-attr]


def test_patch_without_changes_is_refused(alice: TestClient) -> None:
    add("s1")
    assert_error(alice.patch(f"{SESSIONS}/s1", json={}), 422, "validation_error")
    assert_error(alice.patch(f"{SESSIONS}/s1", json={"title": None}), 422, "validation_error")
    assert_error(alice.patch(f"{SESSIONS}/s1", json={"colour": "red"}), 422, "validation_error")


# ---------------------------------------------------------------- settings


def test_create_with_defaults(alice: TestClient, memory_db: Path) -> None:
    response = alice.post(SESSIONS, json={})
    assert response.status_code == 201
    body = response.json()
    expected = {**default_session_settings(), "tools": list(default_session_settings()["tools"])}
    assert body["settings"] == expected
    assert (body["messages"], body["payload"], body["status"], body["mode"]) == ([], None, None, None)
    assert body["usage"]["cost_usd"] == 0 and body["usage"]["budget_usd"] == core_settings.DEFAULT_MAX_SESSION_COST_USD
    assert stored_settings(memory_db, body["id"]) == expected
    assert session_index.get(body["id"]).user_id == "alice"  # type: ignore[union-attr]


def test_create_stores_the_settings_and_get_returns_them(alice: TestClient, memory_db: Path) -> None:
    sent = {"model": "openai/gpt-4.1", "temperature": 0.3, "max_tokens": 2048, "explanation": "detailed",
            "tone": "formal", "language": "de", "tools": ["play_code", "search_sounds", "search_sounds"]}
    created = alice.post(SESSIONS, json={"settings": sent})
    assert created.status_code == 201, created.text
    expected = {**sent, "tools": ["search_sounds", "play_code"]}  # Canonical order, no duplicates
    assert created.json()["settings"] == expected
    assert stored_settings(memory_db, created.json()["id"]) == expected
    assert alice.get(f"{SESSIONS}/{created.json()['id']}").json()["settings"] == expected


def test_partial_settings_use_the_defaults_for_the_rest(alice: TestClient) -> None:
    settings = alice.post(SESSIONS, json={"settings": {"tone": "concise"}}).json()["settings"]
    assert settings["tone"] == "concise"
    assert settings["temperature"] == core_settings.DEFAULT_TEMPERATURE


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        ({"model": "no/such-model"}, "settings.model"),
        ({"tools": ["search_sounds", "rm_rf"]}, "settings.tools"),
    ],
)
def test_unknown_model_or_tool_is_refused(alice: TestClient, settings: dict, field: str) -> None:  # type: ignore[type-arg]
    error = assert_error(alice.post(SESSIONS, json={"settings": settings}), 422, "validation_error")
    assert error["details"] == {"field": field}
    assert alice.get(SESSIONS).json() == []


@pytest.mark.parametrize(
    "settings",
    [{"temperature": 1.5}, {"temperature": -0.1}, {"max_tokens": 10}, {"max_tokens": 10**6}, {"tone": "rude"},
     {"explanation": "long"}, {"tools": "play_code"}, {"surprise": True}, {"language": "fr"}],
)
def test_out_of_range_settings_are_refused(alice: TestClient, settings: dict) -> None:  # type: ignore[type-arg]
    assert_error(alice.post(SESSIONS, json={"settings": settings}), 422, "validation_error")


def test_a_session_without_stored_settings_uses_the_defaults(alice: TestClient) -> None:
    add("legacy")  # Like a session from before the API: settings NULL
    assert session_index.get("legacy").settings is None  # type: ignore[union-attr]
    settings = alice.get(f"{SESSIONS}/legacy").json()["settings"]
    assert settings == {**default_session_settings(), "tools": list(default_session_settings()["tools"])}


def test_patch_settings_merges_into_the_stored_ones(alice: TestClient, memory_db: Path) -> None:
    created = alice.post(SESSIONS, json={"settings": {"tone": "formal", "temperature": 0.2}}).json()
    response = alice.patch(f"{SESSIONS}/{created['id']}", json={"settings": {"temperature": 0.9, "tools": ["play_code"]}})
    assert response.status_code == 200
    settings = alice.get(f"{SESSIONS}/{created['id']}").json()["settings"]
    assert (settings["tone"], settings["temperature"], settings["tools"]) == ("formal", 0.9, ["play_code"])
    assert stored_settings(memory_db, created["id"]) == settings


def test_invalid_patch_changes_nothing(alice: TestClient) -> None:
    add("s1")
    response = alice.patch(f"{SESSIONS}/s1", json={"title": "new name", "favorite": True, "settings": {"model": "nope"}})
    assert_error(response, 422, "validation_error")
    entry = alice.get(SESSIONS).json()[0]
    assert (entry["custom_title"], entry["favorite"]) == (None, False)


def test_changing_settings_and_deleting_wait_for_a_running_session(alice: TestClient) -> None:
    add("s1")
    with session_locks.hold("s1"):  # A run is active on this session
        assert_error(alice.patch(f"{SESSIONS}/s1", json={"settings": {"tone": "formal"}}), 409, "session_busy")
        assert_error(alice.delete(f"{SESSIONS}/s1"), 409, "session_busy")
        assert alice.patch(f"{SESSIONS}/s1", json={"favorite": True}).status_code == 200  # No run needed
    assert alice.delete(f"{SESSIONS}/s1").status_code == 204


# ---------------------------------------------------------------- read and delete


def test_get_session_shape(alice: TestClient) -> None:
    created = alice.post(SESSIONS, json={}).json()
    body = alice.get(f"{SESSIONS}/{created['id']}").json()
    assert set(body) == {"id", "title", "custom_title", "favorite", "mode", "stage", "created_at", "updated_at", "settings",
                         "messages", "payload", "status", "last_error", "arrangement", "plugin_actions", "usage"}
    assert body == created


def test_delete_removes_the_session(alice: TestClient) -> None:
    add("s1")
    add("s2")
    response = alice.delete(f"{SESSIONS}/s1")
    assert response.status_code == 204 and response.content == b""
    assert ids(alice.get(SESSIONS)) == ["s2"]
    assert_error(alice.get(f"{SESSIONS}/s1"), 404, "session_not_found")
    assert_error(alice.delete(f"{SESSIONS}/s1"), 404, "session_not_found")
    assert session_index.get("s1") is None


# ---------------------------------------------------------------- a stored model that is no longer offered


def store(thread_id: str, settings: dict) -> None:  # type: ignore[type-arg]
    assert session_index.set_settings(thread_id, settings, user_id="alice")


def test_a_stored_retired_model_reads_as_the_current_default(alice: TestClient, memory_db: Path) -> None:
    add("old")
    store("old", {**default_session_settings(), "tools": list(default_session_settings()["tools"]), "model": "google/gemini-2.5-flash", "tone": "formal"})
    settings = alice.get(f"{SESSIONS}/old").json()["settings"]
    assert settings["model"] == default_session_settings()["model"]  # The default, not the retired model
    assert settings["tone"] == "formal"  # Everything else stored stays


def test_a_stored_retired_model_does_not_block_other_changes(alice: TestClient, memory_db: Path) -> None:
    add("old")
    store("old", {"model": "google/gemini-2.5-flash", "tone": "formal"})
    response = alice.patch(f"{SESSIONS}/old", json={"settings": {"temperature": 0.4}})
    assert response.status_code == 200, response.text  # Was: 422 "Unknown model"
    saved = stored_settings(memory_db, "old")
    assert saved is not None and saved["model"] == default_session_settings()["model"] and saved["temperature"] == 0.4
    assert_error(alice.patch(f"{SESSIONS}/old", json={"settings": {"model": "no/such-model"}}), 422, "validation_error")  # Asked for: still refused


def test_a_run_uses_the_default_for_a_stored_retired_model(alice: TestClient) -> None:
    from renardo_loop_agent.api import session_settings

    add("old")
    store("old", {"model": "google/gemini-2.5-flash"})
    info = session_index.get("old")
    assert info is not None
    assert session_settings.effective_settings(info.settings)["model"] == default_session_settings()["model"]
