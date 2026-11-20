"""Tests for long-term memory in the agent: recent proposals, repeat check, taste, context, clearing."""

from __future__ import annotations

import itertools
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command
from pydantic import Field

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent import tools
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.agent.prompts import (
    LANGUAGE_INSTRUCTION_PREFIX,
    MEMORY_CONTEXT_PREFIX,
    VARIATION_INSTRUCTION_PREFIX,
)
from renardo_loop_agent.memory import context, db, loops, recent, sessions
from renardo_loop_agent.memory.context import DUPLICATE_ERROR, LongTermMemory
from renardo_loop_agent.memory.taste import TasteProfile, compute_taste, describe
from renardo_loop_agent.rag.indexer import USER_LOOPS_COLLECTION, get_client
from renardo_loop_agent.rag.search import SoundHit

KICK = 'k1 >> play("x...x...x...x...", dur=1/4)'
HATS = "h1 >> play('-.-.', dur=1/2)"
BASS = "b1 >> bass([0, 3], dur=1/2)"
_ids = itertools.count()


def loop_code(n: int) -> str:
    """Different valid loops: the hats pattern changes with n."""
    return f"{KICK}\nh1 >> play('{'-' * (n % 7 + 1)}.', dur=1/4)\nb1 >> bass([0, {n}], dur=1/2)"


class ScriptedModel(BaseChatModel):
    """Returns pre-defined AIMessages in order and records what it received."""

    responses: list[AIMessage] = Field(default_factory=list)
    received: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # type: ignore[override]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.received.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def submit(code: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "submit_code",
                "args": {"code": code, "explanation": "A loop.", "next_idea": "Add a pad."},
                "id": f"call_{next(_ids)}",
            }
        ],
    )


def search(style: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "search_sounds", "args": {"query": "kick", "style": style}, "id": f"call_{next(_ids)}"}],
    )


@pytest.fixture(autouse=True)
def no_rag(monkeypatch: pytest.MonkeyPatch) -> None:
    hit = SoundHit(id="lib", style="hypnotic", instrument="kick", description="Kick", code=KICK, distance=0.1)
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: [hit])


def start(model: ScriptedModel, memory: LongTermMemory | None = None) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    graph = build_graph(chat_model=model, memory=memory or LongTermMemory())
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    return graph, config, graph.invoke(initial_state("Hypnotic techno loop"), config)


def memory_messages(messages: list[BaseMessage]) -> list[str]:
    return [
        str(m.content)
        for m in messages
        if isinstance(m, HumanMessage) and str(m.content).startswith(MEMORY_CONTEXT_PREFIX)
    ]


def keep(code: str, style: str, prompt: str = "Make a loop") -> None:
    state = {"messages": [HumanMessage(content=prompt), search(style)], "code": code, "explanation": "Liked it."}
    assert loops.save_kept_loop(state, f"thread-{next(_ids)}") is not None


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Increasing created_at values for kept loops and recent proposals."""
    counter = itertools.count(1)
    now = lambda: f"2026-11-17T10:{next(counter):02d}:00+00:00"
    monkeypatch.setattr(loops, "_now", now)
    monkeypatch.setattr(recent, "_now", now)


# ---------------------------------------------------------------- part 3: recent proposals


def test_normalize_removes_comments_and_whitespace_but_keeps_strings() -> None:
    a = 'k1 >> play("x... x...", dur=1/4)  # kick\n\n'
    b = '# my loop\nk1>>play( "x... x...",dur = 1/4 )'
    assert recent.normalize_code(a) == recent.normalize_code(b)
    # A space inside a pattern is a rest: different loop
    assert recent.normalize_code('k1 >> play("x...")') != recent.normalize_code('k1 >> play("x. ..")')


def test_recent_list_is_capped_at_20_newest_first() -> None:
    for n in range(25):
        recent.add(loop_code(n), "hypnotic")
    entries = recent.list_recent()
    assert len(entries) == recent.MAX_RECENT == 20
    assert entries[0]["code"] == loop_code(24)
    assert entries[-1]["code"] == loop_code(5)
    assert {"code", "style", "created_at"} <= set(entries[0])
    assert len(db.get_store().search(recent.NAMESPACE, limit=100)) == 20  # Older ones are deleted
    assert not recent.is_recent(loop_code(0))  # Dropped out of the last 20
    assert recent.is_recent(loop_code(5))


def test_validated_proposals_are_recorded_with_style() -> None:
    model = ScriptedModel(responses=[search("acid"), submit(loop_code(1))])
    start(model)
    [entry] = recent.list_recent()
    assert entry["code"] == loop_code(1)
    assert entry["style"] == "acid"


def test_failed_validation_is_not_recorded() -> None:
    model = ScriptedModel(responses=[submit("import os"), submit(loop_code(1))])
    start(model)
    assert [e["code"] for e in recent.list_recent()] == [loop_code(1)]


def test_identical_code_is_rejected_and_a_changed_one_passes() -> None:
    recent.add(loop_code(1), "hypnotic")
    same_but_reformatted = loop_code(1).replace(" >> ", ">>") + "  # same loop"
    model = ScriptedModel(responses=[submit(same_but_reformatted), submit(loop_code(2))])
    graph, config, result = start(model)

    errors = [str(m.content) for m in model.received[1] if isinstance(m, ToolMessage)]
    assert errors[-1] == DUPLICATE_ERROR
    assert result["__interrupt__"][0].value["code"] == loop_code(2)  # Changed version passed
    assert graph.get_state(config).values["attempts"] == 1
    assert recent.list_recent()[0]["code"] == loop_code(2)


def test_repeat_across_reject_is_rejected() -> None:
    model = ScriptedModel(responses=[submit(loop_code(1)), submit(loop_code(1)), submit(loop_code(3))])
    graph, config, _ = start(model)
    result = graph.invoke(Command(resume={"decision": "reject", "comment": "Different"}), config)

    assert result["__interrupt__"][0].value["code"] == loop_code(3)
    errors = [str(m.content) for m in model.received[2] if isinstance(m, ToolMessage)]
    assert DUPLICATE_ERROR in errors


# ---------------------------------------------------------------- context messages


def test_context_contains_recent_loops_taste_and_examples(clock: None) -> None:
    keep(loop_code(10), "hypnotic", "Hypnotic loop")
    keep(loop_code(11), "acid", "Acid loop")
    for n in range(4):
        recent.add(loop_code(n), "hypnotic")

    model = ScriptedModel(responses=[submit(loop_code(20))])
    start(model)
    sent = model.received[0]
    recent_msg, taste_msg = memory_messages(sent)

    # Recent: the newest 3 of 4, with their style
    assert recent_msg.startswith(f"{MEMORY_CONTEXT_PREFIX} Recent loops (do not repeat them)")
    assert all(loop_code(n) in recent_msg for n in (1, 2, 3))
    assert loop_code(0) not in recent_msg
    assert "style: hypnotic" in recent_msg

    # Taste + the 2 newest kept loops as examples
    assert taste_msg.startswith(f"{MEMORY_CONTEXT_PREFIX} User taste: 2 kept loops")
    assert "favourite styles: acid (1), hypnotic (1)" in taste_msg
    assert "kick (2)" in taste_msg
    assert "Examples this user liked:" in taste_msg
    assert taste_msg.index(loop_code(11)) < taste_msg.index(loop_code(10))  # Newest first
    assert "style: acid" in taste_msg

    # Transient and before the variation and language messages; never stored
    prefixes = [str(m.content).split("]")[0] + "]" for m in sent[-4:]]
    assert prefixes == [MEMORY_CONTEXT_PREFIX, MEMORY_CONTEXT_PREFIX, VARIATION_INSTRUCTION_PREFIX, LANGUAGE_INSTRUCTION_PREFIX]


def test_memory_messages_are_not_stored_in_state() -> None:
    keep(loop_code(10), "hypnotic")
    model = ScriptedModel(responses=[submit(loop_code(20))])
    graph, config, _ = start(model)
    stored = graph.get_state(config).values["messages"]
    assert not any(str(m.content).startswith(MEMORY_CONTEXT_PREFIX) for m in stored)


def test_empty_memory_sends_no_memory_messages() -> None:
    model = ScriptedModel(responses=[submit(loop_code(1)), submit(loop_code(2))])
    graph, config, _ = start(model)
    assert memory_messages(model.received[0]) == []

    # After one validated proposal: recent loops, but still no taste (nothing kept)
    graph.invoke(Command(resume={"decision": "reject"}), config)
    [only] = memory_messages(model.received[1])
    assert "Recent loops" in only and "User taste" not in only


def test_disabled_memory_does_nothing() -> None:
    keep(loop_code(10), "hypnotic")
    recent.add(loop_code(1), "hypnotic")
    model = ScriptedModel(responses=[submit(loop_code(1))])
    start(model, memory=LongTermMemory(enabled=False))
    assert memory_messages(model.received[0]) == []
    assert len(recent.list_recent()) == 1  # Not recorded, and the repeat was accepted


# ---------------------------------------------------------------- part 4: taste profile


def test_profile_counts_styles_instruments_and_kept_loops() -> None:
    kept = [  # Newest first
        {"code": "c5", "style": "hypnotic", "instruments": ["kick", "hihat", "bass"]},
        {"code": "c4", "style": "acid", "instruments": ["kick", "bass", "bass"]},
        {"code": "c3", "style": "hypnotic", "instruments": ["kick"]},
        {"code": "c2", "style": "unknown", "instruments": ["pluck"]},
        {"code": "c1", "style": "detroit", "instruments": []},
        {"code": "c0", "style": "raw", "instruments": ["kick"]},
    ]
    profile = compute_taste(kept)
    assert profile.kept_count == 6
    assert profile.top_styles == [("hypnotic", 2), ("acid", 1), ("detroit", 1)]  # "unknown" left out
    assert profile.top_instruments[:2] == [("kick", 4), ("bass", 2)]  # Once per loop
    assert ("pluck", 1) in profile.top_instruments
    assert profile.examples == [{"code": "c5", "style": "hypnotic"}, {"code": "c4", "style": "acid"}]
    assert describe(profile).startswith("6 kept loops; favourite styles: hypnotic (2), acid (1), detroit (1)")


def test_profile_of_nothing_is_empty() -> None:
    profile = compute_taste([])
    assert profile.empty and profile == TasteProfile()
    assert context.taste_text(profile) is None
    assert describe(compute_taste([{"code": "c", "style": "acid", "instruments": []}])) == (
        "1 kept loop; favourite styles: acid (1)"
    )


def test_load_taste_reads_kept_loops_newest_first(clock: None) -> None:
    keep(loop_code(1), "hypnotic")
    keep(loop_code(2), "acid")
    keep(loop_code(3), "hypnotic")
    profile = session_mod.taste_profile()
    assert profile.kept_count == 3
    assert profile.top_styles[0] == ("hypnotic", 2)
    assert [e["code"] for e in profile.examples] == [loop_code(3), loop_code(2)]


# ---------------------------------------------------------------- clear memory


def collection_names(chroma_path: Path) -> list[str]:
    """Collection names (Chroma versions return names or Collection objects)."""
    return [getattr(c, "name", c) for c in get_client(chroma_path).list_collections()]


def test_clear_memory_removes_loops_and_recent_but_keeps_sessions(user_loop_index: Path) -> None:
    sessions.create("t-session", title="Hypnotic loop")
    keep(loop_code(1), "hypnotic")
    recent.add(loop_code(2), "acid")
    assert USER_LOOPS_COLLECTION in collection_names(user_loop_index)

    assert session_mod.clear_memory() == "OK: memory cleared (1 kept loops, 1 recent proposals)."

    assert loops.list_kept_loops() == []
    assert recent.list_recent() == []
    assert USER_LOOPS_COLLECTION not in collection_names(user_loop_index)
    assert session_mod.taste_profile().empty
    assert sessions.get("t-session") is not None  # Sessions stay


def test_clear_memory_keeps_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedModel(responses=[submit(loop_code(1))])
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: model)
    agent_session = session_mod.create_session()
    session_mod.run_until_interrupt(agent_session, session_mod.start_input("Kick"))

    context.clear_memory()

    assert agent_session.graph.get_state(agent_session.config).values["code"] == loop_code(1)


def test_clear_memory_on_empty_memory() -> None:
    assert context.clear_memory() == (0, 0)


def test_clear_memory_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(context.loops, "clear_kept_loops", broken)
    assert session_mod.clear_memory().startswith("ERROR: could not clear memory")


# ---------------------------------------------------------------- read failures


@pytest.fixture
def broken_store(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(path: Any = None) -> Any:
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(db, "get_store", broken)


def test_read_failure_does_not_break_the_agent(broken_store: None, caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel(responses=[submit(loop_code(1))])
    graph, config, result = start(model)

    assert result["__interrupt__"][0].value["code"] == loop_code(1)  # Validated and shown as usual
    assert memory_messages(model.received[0]) == []
    assert "Could not read" in caplog.text

    # Keep and the next turn still work
    model.responses = [submit(loop_code(2))]
    graph.invoke(Command(resume={"decision": "keep"}), config)
    # loop_code(2) changes hats and bass, so the comment names both (modification policy)
    result = graph.invoke(Command(resume={"feedback": "Change the hats and the bass"}), config)
    assert result["__interrupt__"][0].value["code"] == loop_code(2)


def test_read_failure_gives_an_empty_taste(broken_store: None) -> None:
    assert session_mod.taste_profile().empty
    assert LongTermMemory().context_messages() == []
    assert LongTermMemory().is_recent_duplicate(loop_code(1)) is False
