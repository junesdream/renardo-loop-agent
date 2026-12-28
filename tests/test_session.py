"""Tests for the shared session logic (no network, no Renardo, no LLM)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from helpers import (  # Shared scripted LLM and message helpers
    ScriptedModel,
    ai,
    call,
    submit,
)
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from pydantic import ValidationError

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent.session import (
    RECURSION_LIMIT,
    Event,
    Session,
    arrange_input,
    arrangement_progress,
    arrangement_values,
    check_plan_edit,
    confirm_resume,
    create_session,
    feedback_resume,
    format_events,
    last_played_code,
    plan_approve,
    plan_edit,
    plan_reject,
    plan_value,
    play_section,
    restore_session,
    retry_section,
    run_until_interrupt,
    section_feedback,
    start_arrangement,
)
from renardo_loop_agent.agent.state import (
    ARRANGEMENT_DONE,
    KICK_RESTORED_NOTE,
    MAX_ATTEMPTS,
    REPLY_TOOL_NAME,
    SECTION_FAILED,
)
from renardo_loop_agent.memory import sessions as session_index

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

    def fake_chat_model(model: str | None = None, temperature: float = 0.7, max_tokens: int | None = None) -> str:
        calls["model"] = model
        calls["temperature"] = temperature
        calls["max_tokens"] = max_tokens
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


class TrackedStreamGraph:
    """stream() records whether the generator ran to its end or was closed early (GeneratorExit,
    which LangSmith reports as a failed run)."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.yielded = 0
        self.finished = False
        self.closed_early = False

    def stream(self, graph_input: Any, config: dict[str, Any], stream_mode: str = "values") -> Iterator[dict[str, Any]]:
        try:
            for chunk in self.chunks:
                self.yielded += 1
                yield chunk
            self.finished = True
        except GeneratorExit:
            self.closed_early = True
            raise


def tracked_session(chunks: list[dict[str, Any]]) -> tuple[Session, TrackedStreamGraph]:
    graph = TrackedStreamGraph(chunks)
    return Session(graph=graph, config={"configurable": {"thread_id": "t"}}), graph


def test_stream_is_consumed_to_the_end_at_an_interrupt() -> None:
    payload = {"type": "confirm"}
    session, graph = tracked_session(
        [{"reply": {"reply": "Hello"}}, {"__interrupt__": (SimpleNamespace(value=payload),)}]
    )
    events, result = run_until_interrupt(session, {"messages": []})
    assert result == payload
    assert events == [Event("reply", "reply", "Hello")]
    assert graph.finished and not graph.closed_early  # No GeneratorExit inside the traced run


def test_stream_is_drained_after_an_interrupt_without_new_events() -> None:
    """Chunks after the interrupt are read (no early close) but ignored, as before."""
    first, second = {"type": "feedback"}, {"type": "confirm"}
    session, graph = tracked_session(
        [
            {"__interrupt__": (SimpleNamespace(value=first),)},
            {"reply": {"reply": "after the interrupt"}},
            {"__interrupt__": (SimpleNamespace(value=second),)},
        ]
    )
    seen: list[Event] = []
    events, result = run_until_interrupt(session, {"messages": []}, on_event=seen.append)
    assert result == first
    assert events == [] and seen == []
    assert graph.yielded == 3 and graph.finished and not graph.closed_early


def test_stream_is_consumed_to_the_end_without_an_interrupt() -> None:
    session, graph = tracked_session([{"validate": {"last_error": "bad code"}}, {"feedback": {"status": "done"}}])
    events, result = run_until_interrupt(session, None)
    assert result is None
    assert events == [Event("validate", "error", "bad code")]
    assert graph.finished and not graph.closed_early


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


# ---------------------------------------------------------------- arrangements

# 3 minutes at 130 BPM = 98 bars: main 48, breakdown 16 without kick, main 32
SECTIONS = [
    {"name": "main", "bars": 48, "layers": ["kick", "hihat"]},
    {"name": "breakdown", "bars": 16, "layers": ["hihat"], "kick_rule": "none"},
    {"name": "main", "bars": 32, "layers": ["kick", "bass"]},
]
S1 = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
S2 = 'k1.stop()\nh1 >> play("-.-.", dur=1/4)'
S3 = 'k1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'


def plan_message(sections: list[dict[str, Any]] | None = None) -> AIMessage:
    args = {"style": "hypnotic", "bpm": 130, "minutes": 3, "sections": sections or SECTIONS}
    return ai(call("submit_plan", **args, explanation="Groove, breakdown, groove."))


def arrange_session(
    monkeypatch: pytest.MonkeyPatch, *responses: AIMessage, thread_id: str | None = None
) -> tuple[Session, ScriptedModel]:
    """A real session (graph + SQLite checkpointer in tmp) on a scripted LLM."""
    model = ScriptedModel(responses=list(responses))
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: model)
    return create_session(thread_id=thread_id), model


def values_of(session: Session) -> dict[str, Any]:
    return session.graph.get_state(session.config).values


def test_start_arrangement_stops_at_the_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = arrange_session(monkeypatch, plan_message())
    events, payload = start_arrangement(session, "hypnotic", 3)
    assert payload is not None and payload["type"] == "plan"
    assert len(payload["timing"]) == 3
    assert payload["explanation"] == "Groove, breakdown, groove."
    assert any(e.kind == "tool_call" and e.text.startswith("submit_plan(") for e in events)
    info = session_index.get(session.thread_id)
    assert info is not None and info.title.startswith("Plan a 3-minute hypnotic")


def test_start_arrangement_rejects_an_invalid_request(monkeypatch: pytest.MonkeyPatch) -> None:
    session, model = arrange_session(monkeypatch)
    with pytest.raises(ValidationError):
        start_arrangement(session, "polka", 3)
    assert model.received == []


def test_plan_approve_builds_the_first_section(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = arrange_session(monkeypatch, plan_message(), submit(S1))
    start_arrangement(session, "hypnotic", 3)
    _, payload = run_until_interrupt(session, plan_approve())
    assert payload is not None and payload["type"] == "confirm"
    assert payload["code"] == S1


def test_plan_reject_asks_the_planner_again(monkeypatch: pytest.MonkeyPatch) -> None:
    session, model = arrange_session(monkeypatch, plan_message(), plan_message())
    start_arrangement(session, "hypnotic", 3)
    _, payload = run_until_interrupt(session, plan_reject("Longer breakdown"))
    assert payload is not None and payload["type"] == "plan"
    assert "Longer breakdown" in [str(m.content) for m in model.received[1]]


def test_plan_edit_invalid_then_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    session, model = arrange_session(monkeypatch, plan_message(), submit(S1))
    _, payload = start_arrangement(session, "hypnotic", 3)
    assert payload is not None
    no_main = {**payload["plan"], "sections": [{**sec, "name": "build"} if sec["name"] == "main" else sec for sec in payload["plan"]["sections"]]}
    _, payload = run_until_interrupt(session, plan_edit(no_main))
    assert payload is not None and payload["type"] == "plan"
    assert payload["errors"] == ["The plan needs at least one 'main' section."]
    assert len(model.received) == 1  # No LLM call for an edit
    edited = {**payload["plan"], "sections": [*SECTIONS[:2], {**SECTIONS[2], "layers": ["kick", "bass", "synth"]}]}
    _, payload = run_until_interrupt(session, plan_edit(edited))
    assert payload is not None and payload["type"] == "confirm"
    assert values_of(session)["plan"]["sections"][2]["layers"] == ["kick", "bass", "synth"]


def test_plan_value_builds_the_resume_values() -> None:
    assert plan_value("approve") == {"action": "approve"}
    assert plan_value("reject", comment="  darker ") == {"action": "reject", "comment": "darker"}
    assert plan_value("edit", plan={"style": "acid"}) == {"action": "edit", "plan": {"style": "acid"}}
    assert plan_approve().resume == {"action": "approve"}
    assert plan_reject().resume == {"action": "reject", "comment": ""}
    with pytest.raises(ValueError):
        plan_value("play")
    with pytest.raises(ValueError):
        plan_value("edit")


@pytest.mark.parametrize("state", [None, {}, {"mode": "loop", "plan": {"sections": []}}, {"messages": []}])
def test_arrangement_progress_is_none_in_loop_mode(state: dict[str, Any] | None) -> None:
    assert arrangement_progress(state) is None


def test_arrangement_progress_while_planning() -> None:
    progress = arrangement_progress({"mode": "arrange", "plan": None, "status": "running"})
    assert progress is not None
    assert progress["plan"] is None
    assert progress["timing"] == []
    assert progress["current"] is None
    assert progress["done"] is False


def test_arrangement_progress_during_and_after_the_arrangement(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = arrange_session(monkeypatch, plan_message(), submit(S1), submit(S2), submit(S3))
    start_arrangement(session, "hypnotic", 3)
    run_until_interrupt(session, plan_approve())
    run_until_interrupt(session, confirm_resume("keep"))
    progress = arrangement_progress(values_of(session))
    assert progress is not None
    assert len(progress["timing"]) == 3
    assert progress["section_codes"] == [S1]
    current = progress["current"]
    assert (current["number"], current["total"], current["name"]) == (2, 3, "breakdown")
    assert (current["start_bar"], current["end_bar"], current["bars"]) == (49, 64, 16)
    assert current["kick_rule"] == "none"
    assert round(current["start_s"], 2) == round(48 * 4 * 60 / 130, 2)
    assert progress["done"] is False
    run_until_interrupt(session, confirm_resume("keep"))
    events, payload = run_until_interrupt(session, confirm_resume("keep"))
    assert payload is None
    assert any(e.kind == "info" and "Arrangement finished" in e.text for e in events)
    progress = arrangement_progress(values_of(session))
    assert progress is not None
    assert progress["done"] is True
    assert progress["current"] is None
    assert progress["status"] == ARRANGEMENT_DONE
    assert progress["section_codes"] == [S1, S2, S3]


# ---------------------------------------------------------------- play_section


@pytest.fixture
def playback(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """play_code / stop_playback without Renardo; returns what play_code received."""
    sent: list[dict[str, Any]] = []

    def play(args: dict[str, Any]) -> str:
        sent.append(args)
        return "ERROR [code]: broken" if "broken" in args["code"] else "OK: code is playing."

    monkeypatch.setitem(session_mod.TOOL_REGISTRY, "play_code", SimpleNamespace(invoke=play))
    monkeypatch.setitem(session_mod.TOOL_REGISTRY, "stop_playback", SimpleNamespace(invoke=lambda args: "OK: playback stopped."))
    session_mod.stop_playback()  # Start with nothing playing
    yield sent
    session_mod.stop_playback()


def stub_session(codes: list[str]) -> Session:
    """A session whose state holds the accepted sections (no graph run needed)."""
    values = {"mode": "arrange", "plan": {"sections": SECTIONS}, "section_codes": codes, "section_index": len(codes)}
    graph = SimpleNamespace(get_state=lambda config: SimpleNamespace(values=values))
    return Session(graph=graph, config={"configurable": {"thread_id": "stub"}})


def test_play_section_stops_players_when_jumping(playback: list[dict[str, Any]]) -> None:
    session = stub_session([S1, S2, S3])
    assert play_section(session, 0).startswith("OK")
    assert play_section(session, 2).startswith("OK")
    assert playback[0] == {"code": S1, "kick_rule": "four_on_floor", "stop_lines": []}
    assert playback[1] == {"code": S3, "kick_rule": "four_on_floor", "stop_lines": ["h1.stop()"]}
    assert last_played_code() == S3


def test_play_section_passes_the_section_kick_rule(playback: list[dict[str, Any]]) -> None:
    session = stub_session([S1, S2, S3])
    play_section(session, 0)
    play_section(session, 1)
    assert playback[1] == {"code": S2, "kick_rule": "none", "stop_lines": []}  # S2 stops k1 itself


def test_play_section_after_stop_playback_has_no_stop_lines(playback: list[dict[str, Any]]) -> None:
    session = stub_session([S1, S2, S3])
    play_section(session, 0)
    session_mod.stop_playback()
    assert last_played_code() == ""
    play_section(session, 2)
    assert playback[1]["code"] == S3
    assert playback[1]["stop_lines"] == []


def test_play_code_is_remembered_for_play_section(playback: list[dict[str, Any]]) -> None:
    session_mod.play_code(S1)
    assert last_played_code() == S1
    play_section(stub_session([S1, S2, S3]), 2)
    assert playback[1]["code"] == S3
    assert playback[1]["stop_lines"] == ["h1.stop()"]


def test_failed_play_keeps_the_last_played_code(playback: list[dict[str, Any]]) -> None:
    session_mod.play_code(S1)
    assert session_mod.play_code("broken").startswith("ERROR")
    assert last_played_code() == S1


def test_play_section_without_accepted_code_is_an_error(playback: list[dict[str, Any]]) -> None:
    assert play_section(stub_session([S1]), 2).startswith("ERROR: section 3")
    assert playback == []


# ---------------------------------------------------------------- restore in the middle of an arrangement


def test_restore_session_with_an_open_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = arrange_session(monkeypatch, plan_message())
    start_arrangement(session, "hypnotic", 3)
    reopened, _ = arrange_session(monkeypatch, submit(S1), thread_id=session.thread_id)
    restored = restore_session(reopened)
    assert restored.payload is not None and restored.payload["type"] == "plan"
    assert restored.status == "awaiting_plan"
    assert restored.arrangement is not None
    assert restored.arrangement["plan"]["sections"][1]["kick_rule"] == "none"
    assert restored.messages == [{"role": "user", "text": "Plan a 3-minute hypnotic techno track."}]
    _, payload = run_until_interrupt(reopened, plan_approve())  # The reopened session goes on
    assert payload is not None and payload["code"] == S1


def test_restore_session_after_section_two(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = arrange_session(monkeypatch, plan_message(), submit(S1), submit(S2), submit(S3))
    start_arrangement(session, "hypnotic", 3)
    run_until_interrupt(session, plan_approve())
    run_until_interrupt(session, confirm_resume("keep"))
    run_until_interrupt(session, confirm_resume("keep"))
    reopened, _ = arrange_session(monkeypatch, thread_id=session.thread_id)
    restored = restore_session(reopened)
    assert restored.payload is not None and restored.payload["type"] == "confirm"
    assert restored.payload["code"] == S3
    assert restored.arrangement is not None
    assert restored.arrangement["current"]["number"] == 3
    assert restored.arrangement["section_codes"] == [S1, S2]
    assert restored.messages[0]["role"] == "user"
    assert restored.messages[1] == {"role": "assistant", "text": "Groove, breakdown, groove."}
    assert [m.get("code") for m in restored.messages if m.get("code")] == [S1, S2]  # S3 is on the card


# ---------------------------------------------------------------- failed section: retry and restore

BLOCKED = 'k1 >> play("x...x...x...x...", dur=1/4)\nimport os'


def fail_section_one(monkeypatch: pytest.MonkeyPatch, *more: AIMessage) -> tuple[Session, dict[str, Any] | None]:
    """An arrangement whose first section is blocked MAX_ATTEMPTS times."""
    blocked = [submit(BLOCKED) for _ in range(MAX_ATTEMPTS)]
    session, _ = arrange_session(monkeypatch, plan_message(), *blocked, *more)
    start_arrangement(session, "hypnotic", 3)
    events, payload = run_until_interrupt(session, plan_approve())
    assert sum(event.kind == "error" for event in events) == MAX_ATTEMPTS
    return session, payload


def test_failed_section_does_not_end_the_arrangement(monkeypatch: pytest.MonkeyPatch) -> None:
    session, payload = fail_section_one(monkeypatch)
    assert payload is not None and payload["type"] == SECTION_FAILED
    assert payload["section"] == 1
    assert "Imports are not allowed" in payload["error"]
    assert values_of(session)["status"] == SECTION_FAILED
    assert session.graph.get_state(session.config).next == ("section_failed",)


def test_retry_section_resets_the_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = fail_section_one(monkeypatch, submit(S1))
    assert values_of(session)["attempts"] == MAX_ATTEMPTS
    _, payload = run_until_interrupt(session, retry_section("simpler please"))
    assert payload is not None and payload["type"] == "confirm"
    assert payload["code"] == S1
    values = values_of(session)
    assert values["attempts"] == 0
    assert values["section_index"] == 0
    assert values["section_comments"] == ["simpler please"]


def test_retry_section_value() -> None:
    assert retry_section().resume == {"action": "retry", "comment": ""}
    assert retry_section("  louder  ").resume == {"action": "retry", "comment": "louder"}


def test_restore_session_with_a_failed_section(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = fail_section_one(monkeypatch)
    reopened, _ = arrange_session(monkeypatch, submit(S1), thread_id=session.thread_id)
    restored = restore_session(reopened)
    assert restored.status == SECTION_FAILED
    assert restored.last_error is not None and "Imports are not allowed" in restored.last_error
    assert restored.payload is not None and restored.payload["type"] == SECTION_FAILED
    assert restored.arrangement is not None and restored.arrangement["current"]["number"] == 1
    _, payload = run_until_interrupt(reopened, retry_section())  # The reopened session goes on
    assert payload is not None and payload["code"] == S1
    history = restore_session(reopened).messages
    assert {"role": "user", "text": "Retry"} in history


def test_format_events_reports_a_restored_kick() -> None:
    events = format_events("validate", {"kick_restored": True, "status": "awaiting_confirmation"})
    assert events == [Event("validate", "info", KICK_RESTORED_NOTE)]
    assert format_events("validate", {"kick_restored": False}) == []


# ---------------------------------------------------------------- restored history after a kick repair

KICK_SECTIONS = [
    {"name": "main", "bars": 48, "layers": ["kick", "hihat"]},
    {"name": "main", "bars": 48, "layers": ["kick", "hihat", "bass"]},
]
CHANGED_KICK = 'k1 >> play("V...V...V...V...", dur=1/4)\nh1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
REPAIRED = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'


def test_restored_history_shows_the_repaired_code(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = arrange_session(monkeypatch, plan_message(KICK_SECTIONS), submit(S1), submit(CHANGED_KICK))
    start_arrangement(session, "hypnotic", 3)
    run_until_interrupt(session, plan_approve())
    events, payload = run_until_interrupt(session, confirm_resume("keep"))
    assert payload is not None and payload["code"] == REPAIRED
    assert Event("validate", "info", KICK_RESTORED_NOTE) in events
    run_until_interrupt(session, confirm_resume("keep"))

    reopened, _ = arrange_session(monkeypatch, thread_id=session.thread_id)
    restored = restore_session(reopened)
    shown = [m["code"] for m in restored.messages if m.get("code")]
    assert shown == [S1, REPAIRED]  # Not the LLM's V... kick
    assert any(m.get("code") == REPAIRED and "Kick kept from the previous section." in m["text"] for m in restored.messages)


# ---------------------------------------------------------------- helpers for the UI


def test_arrange_input_validates_the_request() -> None:
    graph_input = arrange_input("acid", 4, bpm=140)
    assert graph_input["mode"] == "arrange"
    assert graph_input["arrange_request"] == {"style": "acid", "minutes": 4.0, "bpm": 140, "block_bars": 16, "form": "standard"}  # Step 73 + 76 defaults
    with pytest.raises(ValidationError):
        arrange_input("polka", 4)


def test_check_plan_edit_reports_plan_problems() -> None:
    plan = {"style": "hypnotic", "bpm": 130, "minutes": 3, "sections": SECTIONS}
    assert check_plan_edit(plan) == []
    no_main = {**plan, "sections": [{"name": "intro", "bars": 96, "layers": ["pad"], "kick_rule": "none"}]}
    assert "The plan needs at least one 'main' section." in check_plan_edit(no_main)
    bad_bars = {**plan, "sections": [{"name": "main", "bars": 5, "layers": ["kick"]}]}
    assert any("multiple of 4" in error for error in check_plan_edit(bad_bars))


def test_section_feedback_keeps_done_as_text() -> None:
    assert section_feedback(" done ").resume == {"feedback": "done"}
    with pytest.raises(ValueError):
        section_feedback("   ")


def test_arrangement_values_and_progress_include_section_comments(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = arrange_session(monkeypatch, plan_message(), submit(S1), submit(S1))
    start_arrangement(session, "hypnotic", 3)
    run_until_interrupt(session, plan_approve())
    run_until_interrupt(session, confirm_resume("reject", "darker hats"))
    values = arrangement_values(session)
    assert values["section_comments"] == ["darker hats"]
    progress = arrangement_progress(values)
    assert progress is not None and progress["section_comments"] == ["darker hats"]


def test_restore_session_in_loop_mode_has_no_arrangement() -> None:
    graph = SimpleNamespace(get_state=lambda config: SimpleNamespace(interrupts=(), values={"messages": [], "status": "done"}))
    restored = restore_session(Session(graph=graph, config={"configurable": {"thread_id": "x"}}))
    assert restored.arrangement is None
    assert restored.status == "done"


# ---------------------------------------------------------------- events of the planner


def test_format_events_for_planner_nodes() -> None:
    plan_call = AIMessage(content="", tool_calls=[{"name": "submit_plan", "args": {"style": "acid"}, "id": "p1"}])
    assert format_events("planner", {"plan_messages": [plan_call]}) == [Event("planner", "tool_call", 'submit_plan({"style": "acid"})')]
    result = ToolMessage(content="[hits]", tool_call_id="s1")
    assert format_events("plan_tools", {"plan_messages": [result]}) == [Event("plan_tools", "tool_result", "[hits]")]
    assert format_events("plan_check", {"last_error": "no main"}) == [Event("plan_check", "error", "no main")]
    done = format_events("next_section", {"status": ARRANGEMENT_DONE})
    assert [e.kind for e in done] == ["info"]


def test_parallel_play_section_and_stop_playback_keep_a_consistent_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two threads (like two Streamlit browser sessions) play sections and stop at the same time.

    The fake runner checks that no two sends overlap; at the end the remembered code matches the
    last thing that really happened (a played section or a stop)."""
    lock_free = threading.Lock()  # Held while a send runs; a second concurrent send would fail
    history: list[str] = []  # What the runtime saw, in order
    errors: list[BaseException] = []

    def send(code: str) -> str:
        if not lock_free.acquire(blocking=False):
            raise AssertionError("two sends overlapped")
        try:
            time.sleep(0.001)  # Make overlaps likely if the session did not serialize them
            history.append(code)
        finally:
            lock_free.release()
        return "OK: done."

    monkeypatch.setitem(session_mod.TOOL_REGISTRY, "play_code", SimpleNamespace(invoke=lambda args: send(args["code"])))
    monkeypatch.setitem(session_mod.TOOL_REGISTRY, "stop_playback", SimpleNamespace(invoke=lambda args: send("STOP")))
    session = stub_session([S1, S2, S3])
    session_mod.stop_playback()
    history.clear()

    def worker(indexes: list[int]) -> None:
        try:
            for index in indexes * 20:
                play_section(session, index)
                if index == 2:
                    session_mod.stop_playback()
        except Exception as exc:  # Collected and re-raised in the main thread  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=([0, 2],)), threading.Thread(target=worker, args=([1, 0],))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert len(history) == 2 * 40 + 20  # 80 plays + 20 stops, none lost
    last = history[-1]
    expected = "" if last == "STOP" else next(code for code in (S1, S2, S3) if last.endswith(code))
    assert last_played_code() == expected
    session_mod.stop_playback()


# ---------------------------------------------------------------- Decision 36: seed


def test_set_seed_makes_variations_and_sound_sampling_reproducible(monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.agent import tools, variation

    monkeypatch.setattr(variation, "variation_rng", variation.variation_rng)  # Restored afterwards
    monkeypatch.setattr(tools, "sound_rng", tools.sound_rng)
    session_mod.set_seed(42)
    first = (variation.pick_variations(opening=True), tools.sound_rng.random())
    session_mod.set_seed(42)
    assert (variation.pick_variations(opening=True), tools.sound_rng.random()) == first


# ---------------------------------------------------------------- session list labels (no LLM)

from renardo_loop_agent.memory.sessions import SessionInfo

LOOP_INFO = SessionInfo("t-loop", "Make a raw techno kick", "2026-11-18T09:00:00+00:00", "2026-11-18T09:30:00+00:00")
ARR_INFO = SessionInfo("t-arr", "Plan a 3-minute hypnotic techno track.", "2026-11-17T09:00:00+00:00", "2026-11-17T09:30:00+00:00")
SIX = [{"name": "main", "bars": 16, "layers": ["kick"]}] * 6


def arranged(status: str, index: int = 2) -> dict[str, Any]:
    return {"mode": "arrange", "status": status, "plan": {"style": "hypnotic", "minutes": 3, "bpm": 130, "sections": SIX}, "section_index": index}


@pytest.mark.parametrize(
    ("values", "label"),
    [
        ({}, "🔁 Make a raw techno kick · 18.11."),
        ({"mode": "loop", "status": "done"}, "🔁 Make a raw techno kick · 18.11."),
        (
            {"mode": "arrange", "status": "awaiting_plan", "plan": None, "arrange_request": {"style": "acid", "minutes": 4.0}},
            "🎼 acid · 4 min · plan · 18.11.",
        ),
        (arranged("awaiting_confirmation"), "🎼 hypnotic · 3 min · section 3/6 · 18.11."),
        (arranged("section_failed"), "🎼 hypnotic · 3 min · section 3/6 failed · 18.11."),
        (arranged("arrangement_done", index=6), "🎼 hypnotic · 3 min · done · 18.11."),
    ],
)
def test_session_label_shows_mode_and_state(values: dict[str, Any], label: str) -> None:
    assert session_mod.session_label(LOOP_INFO, values) == label


def test_session_label_shortens_long_loop_titles() -> None:
    info = SessionInfo("t", "x" * 80, "2026-11-18T09:00:00+00:00", "2026-11-18T09:30:00+00:00")
    title = session_mod.session_label(info, {}).removeprefix("🔁 ").split(" · ")[0]
    assert len(title) == session_mod.LABEL_TITLE_CHARS and title.endswith("…")


def test_session_label_reads_the_saved_arrangement_state(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = arrange_session(monkeypatch, plan_message(), submit(S1), thread_id="t-arr")
    start_arrangement(session, "hypnotic", 3)
    assert session_mod.session_label(ARR_INFO).startswith("🎼 hypnotic · 3 min · plan · ")
    run_until_interrupt(session, plan_approve())
    assert session_mod.session_label(ARR_INFO).startswith("🎼 hypnotic · 3 min · section 1/3 · ")


def test_session_values_of_an_unknown_thread_are_empty() -> None:
    assert session_mod.session_values("never-used") == {}
