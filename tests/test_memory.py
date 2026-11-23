"""Tests for long-term memory: session index, persistent checkpoints, restoring sessions."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent.prompts import (
    PLAY_ERROR_TEMPLATE,
    REJECT_WITHOUT_COMMENT,
    REMINDER,
)
from renardo_loop_agent.agent.session import (
    create_session,
    history_from_messages,
    restore_session,
    run_until_interrupt,
    start_input,
)
from renardo_loop_agent.agent.state import SUBMIT_OK_TEXT
from renardo_loop_agent.memory import db, sessions

GOOD_CODE = 'k1 >> play("x...x...x...x...", dur=1/4)'
SECOND_CODE = GOOD_CODE + "\nh1 >> play('-.-.', dur=1/2)"
_ids = itertools.count()


# ---------------------------------------------------------------- session index


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """sessions._now() returns increasing fixed timestamps; returns the ones handed out."""
    handed: list[str] = []
    counter = itertools.count(1)

    def now() -> str:
        handed.append(f"2026-11-16T10:00:{next(counter):02d}+00:00")
        return handed[-1]

    monkeypatch.setattr(sessions, "_now", now)
    return handed


def test_db_path_comes_from_the_environment(memory_db: Path) -> None:
    assert db.db_path() == memory_db
    assert db.db_path("/explicit/file.sqlite") == Path("/explicit/file.sqlite")


def test_relative_env_path_is_relative_to_the_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(db.DB_ENV_VAR, "data/memory/x.sqlite")
    assert db.db_path() == db.PROJECT_ROOT / "data" / "memory" / "x.sqlite"


def test_create_and_get(clock: list[str], memory_db: Path) -> None:
    info = sessions.create("t1", title="Make a hypnotic techno loop")
    assert info == sessions.SessionInfo("t1", "Make a hypnotic techno loop", clock[0], clock[0])
    assert sessions.get("t1") == info
    assert sessions.get("missing") is None
    assert memory_db.exists()


def test_create_twice_keeps_the_first_entry(clock: list[str]) -> None:
    first = sessions.create("t1", title="First")
    assert sessions.create("t1", title="Second") == first


def test_touch_sets_title_once_and_updates_time(clock: list[str]) -> None:
    sessions.create("t1")
    sessions.touch("t1", title="Make a hypnotic   techno\nloop")
    info = sessions.get("t1")
    assert info is not None and info.title == "Make a hypnotic techno loop"
    assert info.updated_at == clock[-1] and info.created_at == clock[0]

    sessions.touch("t1", title="Add a bass")  # The first prompt stays the title
    info = sessions.get("t1")
    assert info is not None and info.title == "Make a hypnotic techno loop"
    assert info.updated_at == clock[-1]


def test_touch_creates_a_missing_entry(clock: list[str]) -> None:
    sessions.touch("new", title="Kick only")
    info = sessions.get("new")
    assert info is not None and info.title == "Kick only"


def test_long_titles_are_shortened() -> None:
    title = sessions.make_title("word " * 40)
    assert len(title) == sessions.TITLE_CHARS
    assert title.endswith("…")


def test_list_newest_first(clock: list[str]) -> None:
    sessions.create("old", title="Old")
    sessions.create("new", title="New")
    assert [s.thread_id for s in sessions.list_sessions()] == ["new", "old"]

    sessions.touch("old")  # Used again: moves to the top
    assert [s.thread_id for s in sessions.list_sessions()] == ["old", "new"]
    assert [s.thread_id for s in sessions.list_sessions(limit=1)] == ["old"]


def test_explicit_db_path_is_a_separate_index(tmp_path: Path, clock: list[str]) -> None:
    other = tmp_path / "other.sqlite"
    sessions.create("a", title="A", db_path=other)
    assert sessions.get("a") is None
    assert sessions.get("a", db_path=other) is not None


def test_index_and_checkpoints_share_one_file(memory_db: Path) -> None:
    import sqlite3

    sessions.create("t1", title="Kick")
    db.get_checkpointer()
    tables = {row[0] for row in sqlite3.connect(memory_db).execute("SELECT name FROM sqlite_master")}
    assert {"sessions", "checkpoints"} <= tables


# ---------------------------------------------------------------- persistent sessions


class ScriptedModel(BaseChatModel):
    """Returns pre-defined AIMessages in order."""

    responses: list[AIMessage] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # type: ignore[override]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def submit(code: str = GOOD_CODE, explanation: str = "Kick added.", next_idea: str = "Add a bass.") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "submit_code",
                "args": {"code": code, "explanation": explanation, "next_idea": next_idea},
                "id": f"call_{next(_ids)}",
            }
        ],
    )


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    """create_session uses one shared ScriptedModel instead of a real LLM."""
    model = ScriptedModel()
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: model)
    return model


def test_new_session_creates_an_index_entry(scripted: ScriptedModel) -> None:
    session = create_session()
    info = sessions.get(session.thread_id)
    assert info is not None and info.title == ""


def test_first_prompt_becomes_the_title(scripted: ScriptedModel) -> None:
    scripted.responses = [submit()]
    session = create_session()
    run_until_interrupt(session, start_input("Make a hypnotic techno loop with kick and snare"))
    info = sessions.get(session.thread_id)
    assert info is not None and info.title == "Make a hypnotic techno loop with kick and snare"


def test_session_survives_a_new_session_object(scripted: ScriptedModel) -> None:
    """The checkpoint is in SQLite: a new graph/session object with the same thread sees it."""
    scripted.responses = [submit()]
    first = create_session()
    _, payload = run_until_interrupt(first, start_input("Make a raw kick"))
    assert payload is not None and payload["type"] == "confirm"

    db._checkpointers.clear()  # Like a restart: a new connection to the same file
    reopened = create_session(thread_id=first.thread_id)
    assert reopened.graph is not first.graph
    values = reopened.graph.get_state(reopened.config).values
    assert values["code"] == GOOD_CODE
    assert values["status"] == "awaiting_confirmation"

    # The reopened session can be resumed from the pending code card
    scripted.responses = [submit(SECOND_CODE, explanation="Hats added.")]
    _, payload = run_until_interrupt(reopened, session_mod.confirm_resume("reject", "Add hats"))
    assert payload is not None and payload["code"] == SECOND_CODE


def test_reopening_restores_history_and_pending_code_card(scripted: ScriptedModel) -> None:
    scripted.responses = [submit(), submit(SECOND_CODE, explanation="Hats added.", next_idea="Add a bass.")]
    session = create_session()
    run_until_interrupt(session, start_input("Make a raw kick"))
    run_until_interrupt(session, session_mod.confirm_resume("reject", "Add hats"))

    restored = restore_session(create_session(thread_id=session.thread_id))

    assert restored.payload is not None
    assert restored.payload["type"] == "confirm"
    assert restored.payload["code"] == SECOND_CODE
    assert restored.status == "awaiting_confirm"  # Same convention as the app: awaiting_<payload type>
    assert restored.messages == [
        {"role": "user", "text": "Make a raw kick"},
        # Step 54: the decided proposal keeps its player bullet (code part only: the scripted
        # LLM sent no player_notes), like the chat history in the app
        {
            "role": "assistant",
            "text": 'Kick added.\n\n- **k1 · kick (play)**  \n  *Code:* `play, pattern "x...x...x...x...", dur 1/4`'
            "\n\n*Next idea: Add a bass.*",
            # Step 58: the code as the user got it, with the loop tempo ("raw" default 135) on
            # top, and the tempo line below the text
            "code": f"Clock.bpm = 135\n{GOOD_CODE}",
            "note": "⏱ Tempo: 135 BPM - style default",
        },
        {"role": "user", "text": "Add hats"},
        # The second proposal is pending: shown by the code card, not in the history
    ]


def test_reopening_restores_pending_feedback(scripted: ScriptedModel) -> None:
    scripted.responses = [submit()]
    session = create_session()
    run_until_interrupt(session, start_input("Make a raw kick"))
    run_until_interrupt(session, session_mod.confirm_resume("copy"))

    restored = restore_session(create_session(thread_id=session.thread_id))
    assert restored.payload == {"type": "feedback"}
    assert restored.status == "awaiting_feedback"
    # Decided proposal is in the history (Step 58: with the loop tempo on top)
    assert restored.messages[-1]["code"] == f"Clock.bpm = 135\n{GOOD_CODE}"


def test_reopening_a_finished_session(scripted: ScriptedModel) -> None:
    scripted.responses = [submit()]
    session = create_session()
    run_until_interrupt(session, start_input("Make a raw kick"))
    run_until_interrupt(session, session_mod.confirm_resume("copy"))
    run_until_interrupt(session, session_mod.feedback_resume("done"))

    restored = restore_session(create_session(thread_id=session.thread_id))
    assert restored.payload is None
    assert restored.status == "done"


def test_list_sessions_via_session_layer(scripted: ScriptedModel) -> None:
    scripted.responses = [submit()]
    session = create_session()
    run_until_interrupt(session, start_input("Make a raw kick"))
    assert next(s.thread_id for s in session_mod.list_sessions()) == session.thread_id


# ---------------------------------------------------------------- history_from_messages


def test_history_skips_tools_failed_submissions_and_internal_messages() -> None:
    failed = submit("import os")
    passed = submit(explanation="Kick added.", next_idea="")
    reply = AIMessage(
        content="",
        tool_calls=[{"name": "reply_only", "args": {"message": "Thanks! Bass next?"}, "id": "r1"}],
    )
    search = AIMessage(content="", tool_calls=[{"name": "search_sounds", "args": {"query": "kick"}, "id": "s1"}])
    messages = [
        HumanMessage(content="Make a kick"),
        search,
        ToolMessage(content="[...]", tool_call_id="s1"),
        failed,
        ToolMessage(content="The code was rejected for these reasons: ...", tool_call_id=failed.tool_calls[0]["id"]),
        HumanMessage(content=REMINDER),
        passed,
        ToolMessage(content=SUBMIT_OK_TEXT, tool_call_id=passed.tool_calls[0]["id"]),
        HumanMessage(content=PLAY_ERROR_TEMPLATE.format(error="ERROR [code]: boom")),
        HumanMessage(content=REJECT_WITHOUT_COMMENT),
        HumanMessage(content="Nice"),
        reply,
        ToolMessage(content="Reply shown to the user.", tool_call_id="r1"),
    ]
    assert history_from_messages(messages) == [
        {"role": "user", "text": "Make a kick"},
        {"role": "assistant", "text": "Kick added.", "code": GOOD_CODE},
        {"role": "user", "text": "Reject"},
        {"role": "user", "text": "Nice"},
        {"role": "assistant", "text": "Thanks! Bass next?"},
    ]


# ---------------------------------------------------------------- delete sessions


def test_delete_removes_index_entry_and_checkpoints(scripted: ScriptedModel) -> None:
    scripted.responses = [submit(), submit(SECOND_CODE)]
    doomed = create_session()
    run_until_interrupt(doomed, start_input("Make a raw kick"))
    other = create_session()
    run_until_interrupt(other, start_input("Make an acid bass"))
    saver = db.get_checkpointer()
    assert saver.get_tuple(doomed.config) is not None

    assert session_mod.delete_session(doomed.thread_id) == "OK: session deleted."

    assert sessions.get(doomed.thread_id) is None
    assert saver.get_tuple(doomed.config) is None  # All checkpoints of the thread are gone
    assert list(saver.list({"configurable": {"thread_id": doomed.thread_id}})) == []
    # The other session is untouched
    assert sessions.get(other.thread_id) is not None
    assert create_session(thread_id=other.thread_id).graph.get_state(other.config).values["code"] == SECOND_CODE


def test_delete_unknown_session_is_harmless() -> None:
    assert sessions.delete_session("missing") is False


def test_delete_keeps_kept_loops(scripted: ScriptedModel) -> None:
    from renardo_loop_agent.memory import loops

    scripted.responses = [submit()]
    session = create_session()
    run_until_interrupt(session, start_input("Make a raw kick"))
    run_until_interrupt(session, session_mod.confirm_resume("keep"))
    assert len(loops.list_kept_loops()) == 1

    session_mod.delete_session(session.thread_id)

    assert len(loops.list_kept_loops()) == 1  # Long-term memory stays
    assert session_mod.taste_profile().kept_count == 1


def test_delete_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    def broken(thread_id: str, db_path: Any = None, user_id: str = "default") -> bool:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(session_mod.session_index, "delete_session", broken)
    assert session_mod.delete_session("t1").startswith("ERROR: could not delete session")


# ---------------------------------------------------------------- Step 45: one session per conversation

BASS_CODE = SECOND_CODE + "\nb1 >> bass([0, 3], dur=1/2)"
DARK_BASS_CODE = SECOND_CODE + "\nb1 >> bass([0, 3], dur=1/2, lpf=600)"


def user_texts(session: Any) -> list[str]:
    messages = session.graph.get_state(session.config).values["messages"]
    return [str(m.content) for m in messages if isinstance(m, HumanMessage)]


def test_follow_ups_after_keep_and_a_reject_comment_stay_in_one_session(scripted: ScriptedModel) -> None:
    scripted.responses = [submit(), submit(SECOND_CODE), submit(BASS_CODE), submit(DARK_BASS_CODE)]
    session = create_session()
    run_until_interrupt(session, start_input("Make a raw kick"))
    run_until_interrupt(session, session_mod.confirm_resume("keep"))
    run_until_interrupt(session, session_mod.feedback_resume("Add hats"))  # The next idea, typed in
    run_until_interrupt(session, session_mod.confirm_resume("keep"))
    run_until_interrupt(session, session_mod.feedback_resume("Add a bass"))
    _, payload = run_until_interrupt(session, session_mod.confirm_resume("reject", "make the bass darker"))
    assert payload is not None and payload["code"] == DARK_BASS_CODE

    [entry] = session_mod.list_sessions()
    assert entry.thread_id == session.thread_id
    assert entry.title == "Make a raw kick"  # The label stays the first prompt
    assert user_texts(session) == ["Make a raw kick", "Add hats", "Add a bass", "make the bass darker"]

    # Restore (a new session object for the same thread, like opening it from the list)
    restored = session_mod.restore_session(create_session(thread_id=session.thread_id))
    texts = [m["text"] for m in restored.messages if m["role"] == "user"]
    assert all(any(t in text for text in texts) for t in ("Make a raw kick", "Add hats", "Add a bass"))
    assert restored.payload is not None and restored.payload["code"] == DARK_BASS_CODE


def test_message_after_a_failed_turn_continues_the_thread(scripted: ScriptedModel) -> None:
    scripted.responses = [submit(), *(submit("import os") for _ in range(3)), submit(SECOND_CODE)]
    session = create_session()
    run_until_interrupt(session, start_input("Make a raw kick"))
    run_until_interrupt(session, session_mod.confirm_resume("keep"))
    _, payload = run_until_interrupt(session, session_mod.feedback_resume("Add hats"))
    assert payload is None  # Three bad submits: the turn failed and the graph ended
    values = session.graph.get_state(session.config).values
    assert values["status"] == "failed"

    graph_input = session_mod.continue_input(session, "Add hats please")
    assert graph_input is not None
    _, payload = run_until_interrupt(session, graph_input)
    assert payload is not None and payload["code"] == SECOND_CODE

    values = session.graph.get_state(session.config).values
    assert values["kick_fixed"] is True  # The Keep before the failed turn still counts
    assert values["mod_base"] == GOOD_CODE  # The loop before the turn is still the current one
    assert values["attempts"] == 0
    assert user_texts(session) == ["Make a raw kick", "Add hats", "Add hats please"]
    assert [s.thread_id for s in session_mod.list_sessions()] == [session.thread_id]


def test_continue_input_is_none_for_a_fresh_thread(scripted: ScriptedModel) -> None:
    assert session_mod.continue_input(create_session(), "Make a raw kick") is None


# Clearly different from GOOD_CODE: recent proposals and openings are per user, not per session,
# so the same code in the second session would be rejected as a repeat
ACID_CODE = 'k1 >> play("V...V...V...V...", dur=1/4, sample=2)\nb1 >> bass([0, 3, 7, 5], dur=1/4, lpf=900)'


def test_new_session_gets_its_own_entry(scripted: ScriptedModel) -> None:
    scripted.responses = [submit(), submit(ACID_CODE)]
    first = create_session()
    run_until_interrupt(first, start_input("Make a raw kick"))
    second = create_session()
    run_until_interrupt(second, start_input("Make an acid bass"))
    assert second.thread_id != first.thread_id
    assert {s.title for s in session_mod.list_sessions()} == {"Make a raw kick", "Make an acid bass"}

