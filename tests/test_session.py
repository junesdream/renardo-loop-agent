"""Tests for the shared session logic (no network, no Renardo, no LLM)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from renardo_loop_agent import session as session_mod
from renardo_loop_agent.graph import REPLY_TOOL_NAME
from renardo_loop_agent.session import (
    RECURSION_LIMIT,
    Event,
    Session,
    confirm_resume,
    create_session,
    feedback_resume,
    format_events,
    run_until_interrupt,
)

# ---------------------------------------------------------------- format_events


def test_format_events_tool_call_skips_reply_only() -> None:
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_sounds", "args": {"query": "kick"}, "id": "1"},
            {"name": REPLY_TOOL_NAME, "args": {"message": "hi"}, "id": "2"},
        ],
    )
    events = format_events("agent", {"messages": [message]})
    assert events == [Event("agent", "tool_call", 'search_sounds({"query": "kick"})')]


def test_format_events_tool_result_only_from_tools_node() -> None:
    message = ToolMessage(content="OK\n  done", tool_call_id="1")
    assert format_events("tools", {"messages": [message]}) == [Event("tools", "tool_result", "OK done")]
    assert format_events("validate", {"messages": [message]}) == []


def test_format_events_reply() -> None:
    events = format_events("reply", {"messages": [], "reply": "Nice! Add a bass next?"})
    assert events == [Event("reply", "reply", "Nice! Add a bass next?")]


def test_format_events_error_only_from_error_nodes() -> None:
    assert format_events("validate", {"last_error": "syntax error"}) == [
        Event("validate", "error", "syntax error")
    ]
    assert format_events("agent", {"last_error": "syntax error"}) == []


def test_format_events_empty_update() -> None:
    assert format_events("agent", None) == []
    assert format_events("agent", {}) == []


# ---------------------------------------------------------------- resume values


@pytest.mark.parametrize("decision", ["play", "copy", "keep"])
def test_confirm_resume_play_copy(decision: str) -> None:
    command = confirm_resume(decision)
    assert isinstance(command, Command)
    assert command.resume == {"decision": decision}


def test_confirm_resume_reject_with_comment() -> None:
    assert confirm_resume("reject", "  darker ").resume == {"decision": "reject", "comment": "darker"}
    assert confirm_resume("reject").resume == {"decision": "reject", "comment": ""}


def test_confirm_resume_invalid_decision() -> None:
    with pytest.raises(ValueError):
        confirm_resume("maybe")


def test_feedback_resume_text() -> None:
    assert feedback_resume(" add a bass ").resume == {"feedback": "add a bass"}


@pytest.mark.parametrize("text", ["done", "Done", "  DONE  "])
def test_feedback_resume_done(text: str) -> None:
    assert feedback_resume(text).resume == {"done": True}


@pytest.mark.parametrize("text", ["", "   "])
def test_feedback_resume_empty_raises(text: str) -> None:
    with pytest.raises(ValueError):
        feedback_resume(text)


# ---------------------------------------------------------------- create_session


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the LLM and build_graph with fakes that record their arguments."""
    calls: dict[str, Any] = {}

    def fake_chat_model(model: str | None = None, temperature: float = 0.7) -> str:
        calls["model"] = model
        calls["temperature"] = temperature
        return "fake-model"

    def fake_build_graph(**kwargs: Any) -> str:
        calls["build"] = kwargs
        return "fake-graph"

    monkeypatch.setattr(session_mod.llm, "get_chat_model", fake_chat_model)
    monkeypatch.setattr(session_mod, "build_graph", fake_build_graph)
    return calls


def test_create_session_config(captured: dict[str, Any]) -> None:
    first = create_session(model="some/model", temperature=0.2)
    second = create_session()
    assert first.graph == "fake-graph"
    assert first.config["recursion_limit"] == RECURSION_LIMIT
    assert first.config["configurable"]["thread_id"]
    assert first.config["configurable"]["thread_id"] != second.config["configurable"]["thread_id"]


def test_create_session_passes_model_and_tools(captured: dict[str, Any]) -> None:
    create_session(model="some/model", temperature=0.2)
    assert captured["model"] == "some/model"
    assert captured["temperature"] == 0.2
    assert captured["build"]["chat_model"] == "fake-model"
    assert captured["build"]["enabled_tools"] is None
    assert captured["build"]["checkpointer"] is not None


def test_create_session_without_play_drops_play_code(captured: dict[str, Any]) -> None:
    create_session(play_enabled=False)
    tools = captured["build"]["enabled_tools"]
    assert "play_code" not in tools
    assert "search_sounds" in tools

    create_session(play_enabled=False, enabled_tools={"search_docs", "play_code"})
    assert captured["build"]["enabled_tools"] == {"search_docs"}


# ---------------------------------------------------------------- run_until_interrupt


class FakeGraph:
    """Yields the given chunks from stream()."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[Any, dict[str, Any], str]] = []

    def stream(self, graph_input: Any, config: dict[str, Any], stream_mode: str = "values") -> Any:
        self.calls.append((graph_input, config, stream_mode))
        yield from self.chunks


def make_session(chunks: list[dict[str, Any]]) -> Session:
    return Session(graph=FakeGraph(chunks), config={"configurable": {"thread_id": "t"}})


def test_run_until_interrupt_returns_payload() -> None:
    payload = {"type": "feedback"}
    session = make_session(
        [
            {"reply": {"reply": "Hello"}},
            {"__interrupt__": (SimpleNamespace(value=payload),)},
            {"reply": {"reply": "never reached"}},
        ]
    )
    seen: list[Event] = []
    events, result = run_until_interrupt(session, {"messages": []}, on_event=seen.append)
    assert result == payload
    assert events == [Event("reply", "reply", "Hello")]
    assert seen == events
    assert session.graph.calls[0][2] == "updates"


def test_run_until_interrupt_returns_none_when_ended() -> None:
    session = make_session([{"validate": {"last_error": "bad code"}}, {"feedback": {"status": "done"}}])
    events, result = run_until_interrupt(session, None)
    assert result is None
    assert events == [Event("validate", "error", "bad code")]


def test_create_session_passes_explanation(captured: dict[str, Any]) -> None:
    create_session()
    assert captured["build"]["explanation"] == "short"
    create_session(explanation="detailed")
    assert captured["build"]["explanation"] == "detailed"



# ---------------------------------------------------------------- final_state


def test_final_state_contains_next_idea() -> None:
    values = {
        "status": "done",
        "last_error": None,
        "code": 'k1 >> play("x...")',
        "next_idea": "Add a bass.",
        "messages": [],
    }
    graph = SimpleNamespace(get_state=lambda config: SimpleNamespace(values=values))
    state = session_mod.final_state(Session(graph=graph, config={}))
    assert state == {
        "status": "done",
        "last_error": None,
        "code": 'k1 >> play("x...")',
        "next_idea": "Add a bass.",
    }



# ---------------------------------------------------------------- play_code


def test_play_code_calls_the_play_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    def invoke(args: dict[str, Any]) -> str:
        sent.append(args)
        return "OK: code is playing."

    monkeypatch.setitem(session_mod.TOOL_REGISTRY, "play_code", SimpleNamespace(invoke=invoke))
    assert session_mod.play_code('k1 >> play("x...")') == "OK: code is playing."
    assert session_mod.play_code('h1 >> play("-.-.")', kick_rule="none") == "OK: code is playing."
    assert sent == [
        {"code": 'k1 >> play("x...")', "kick_rule": "four_on_floor"},
        {"code": 'h1 >> play("-.-.")', "kick_rule": "none"},
    ]


def test_is_code_error_separates_code_and_environment_errors() -> None:
    code_errors = [
        "ERROR [code]: Renardo reported an error:\nNameError: name 'x' is not defined",
        "ERROR [code]: The code was rejected for these reasons:\n- Line 1 (import): ...",
    ]
    env_errors = [
        "ERROR: SuperCollider is not running.",
        "ERROR: Renardo runtime not ready after 15.0 s",
        "ERROR: Renardo reported an error: SuperCollider unreachable",  # From an exception message
    ]
    for result in code_errors:
        assert session_mod.is_error(result) and session_mod.is_code_error(result)
    for result in env_errors:
        assert session_mod.is_error(result) and not session_mod.is_code_error(result)
    assert not session_mod.is_error("OK: code is playing.")
    assert not session_mod.is_code_error("OK: code is playing.")



# ---------------------------------------------------------------- runtime_running


def test_runtime_running_never_creates_a_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = session_mod.runner_provider
    monkeypatch.setattr(provider, "_runner", None)
    assert session_mod.runtime_running() is False
    assert provider.peek() is None  # Still no runner


@pytest.mark.parametrize("running", [True, False])
def test_runtime_running_reports_existing_runner(monkeypatch: pytest.MonkeyPatch, running: bool) -> None:
    monkeypatch.setattr(session_mod.runner_provider, "_runner", SimpleNamespace(is_running=running))
    assert session_mod.runtime_running() is running
