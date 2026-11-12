"""Tests for the LangGraph agent (scripted fake LLM, fake runner, no network)."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command
from pydantic import Field

from renardo_loop_agent import tools
from renardo_loop_agent.graph import MAX_ATTEMPTS, build_graph, initial_state
from renardo_loop_agent.prompts import REMINDER
from renardo_loop_agent.rag.search import SoundHit
from renardo_loop_agent.renardo_runner import RunResult

GOOD_CODE = 'k1 >> play("x...x...x...x...", dur=1/4)'
BAD_CODE = "import os"
_ids = itertools.count()


def call(name: str, **args: Any) -> dict[str, Any]:
    """A tool call dict with a unique id."""
    return {"name": name, "args": args, "id": f"call_{next(_ids)}"}


def ai(*tool_calls: dict[str, Any], content: str = "") -> AIMessage:
    """An AIMessage with the given tool calls."""
    return AIMessage(content=content, tool_calls=list(tool_calls))


def submit(code: str = GOOD_CODE, explanation: str = "Kick added.") -> AIMessage:
    """An AIMessage that calls submit_code."""
    return ai(call("submit_code", code=code, explanation=explanation))


class ScriptedModel(BaseChatModel):
    """Returns pre-defined AIMessages in order and records what it received."""

    responses: list[AIMessage] = Field(default_factory=list)
    received: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # type: ignore[override]
        self.bound_tool_names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.received.append(list(messages))
        if not self.responses:
            raise AssertionError("ScriptedModel ran out of responses")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


class FakeRunner:
    """Records sent code; returns a configurable RunResult."""

    def __init__(self) -> None:
        self.result = RunResult(ok=True, stdout="", stderr="")
        self.is_running = False
        self.sent: list[str] = []

    def start(self) -> None:
        self.is_running = True

    def send(self, code: str) -> RunResult:
        self.sent.append(code)
        return self.result


@pytest.fixture
def fake_runner() -> Iterator[FakeRunner]:
    runner = FakeRunner()
    tools.set_runner(runner)
    yield runner
    tools.set_runner(None)


@pytest.fixture(autouse=True)
def fake_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """search_sounds returns one fixed hit, no Chroma needed."""

    def search(query: str, **kwargs: Any) -> list[SoundHit]:
        return [
            SoundHit(
                id="raw_kick_01",
                style="raw",
                instrument="kick",
                bpm=135,
                description="Hard kick",
                code=GOOD_CODE,
                distance=0.1,
            )
        ]

    monkeypatch.setattr(tools.rag_search, "search_sounds", search)


def start(model: ScriptedModel, play_enabled: bool = True, code: str = "", **kwargs: Any) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Build the graph, run the first message and return (graph, config, result)."""
    graph = build_graph(chat_model=model, **kwargs)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    result = graph.invoke(initial_state("Make a raw techno kick", code=code, play_enabled=play_enabled), config)
    return graph, config, result


def interrupt_value(result: dict[str, Any]) -> dict[str, Any]:
    """Payload of the pending interrupt."""
    assert "__interrupt__" in result, "graph did not stop at an interrupt"
    return result["__interrupt__"][0].value


def resume(graph: Any, config: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    return graph.invoke(Command(resume=value), config)


# ---------------------------------------------------------------- tools given to the LLM


def test_play_code_is_never_bound() -> None:
    model = ScriptedModel()
    build_graph(chat_model=model)
    assert "play_code" not in model.bound_tool_names
    assert "stop_playback" not in model.bound_tool_names
    assert "save_track" not in model.bound_tool_names
    assert set(model.bound_tool_names) == {"search_sounds", "search_docs", "validate_code", "submit_code"}


def test_only_enabled_tools_are_bound() -> None:
    model = ScriptedModel()
    build_graph(chat_model=model, enabled_tools={"search_sounds", "play_code"})
    assert set(model.bound_tool_names) == {"search_sounds", "submit_code"}


# ---------------------------------------------------------------- happy paths


def test_search_then_submit_reaches_confirm(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[ai(call("search_sounds", query="raw kick")), submit()])
    graph, config, result = start(model)

    payload = interrupt_value(result)
    assert payload == {
        "type": "confirm",
        "code": GOOD_CODE,
        "explanation": "Kick added.",
        "play_enabled": True,
    }
    # The search result went back to the LLM as a ToolMessage
    second_call = model.received[1]
    assert any(isinstance(m, ToolMessage) and "raw_kick_01" in str(m.content) for m in second_call)
    state = graph.get_state(config).values
    assert state["status"] == "awaiting_confirmation"
    assert fake_runner.sent == []


def test_play_then_done(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, result = start(model)

    result = resume(graph, config, {"decision": "play"})
    assert interrupt_value(result) == {"type": "feedback"}
    assert fake_runner.sent == [GOOD_CODE]

    result = resume(graph, config, {"done": True})
    assert "__interrupt__" not in result
    assert result["status"] == "done"
    assert result["code"] == GOOD_CODE


def test_copy_skips_play(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)
    result = resume(graph, config, {"decision": "copy"})
    assert interrupt_value(result) == {"type": "feedback"}
    assert fake_runner.sent == []


def test_play_disabled_is_treated_as_copy(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, result = start(model, play_enabled=False)
    assert interrupt_value(result)["play_enabled"] is False

    result = resume(graph, config, {"decision": "play"})
    assert interrupt_value(result) == {"type": "feedback"}
    assert fake_runner.sent == []


def test_reject_comment_becomes_user_message(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)
    resume(graph, config, {"decision": "reject", "comment": "Too boring"})

    messages = graph.get_state(config).values["messages"]
    assert isinstance(messages[-1], HumanMessage)
    assert messages[-1].content == "Too boring"


def test_feedback_resets_attempts_and_goes_back_to_agent(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit(BAD_CODE), submit(), submit(GOOD_CODE + "\nb1 >> bass([0])")])
    graph, config, _ = start(model)
    assert graph.get_state(config).values["attempts"] == 1

    resume(graph, config, {"decision": "copy"})
    result = resume(graph, config, {"feedback": "Add a bass"})

    assert interrupt_value(result)["type"] == "confirm"
    assert "b1 >> bass" in interrupt_value(result)["code"]
    state = graph.get_state(config).values
    assert state["attempts"] == 0
    assert any(isinstance(m, HumanMessage) and m.content == "Add a bass" for m in model.received[-1])


def test_current_code_is_given_as_context(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit()])
    start(model, code="h1 >> play('-.-.')")
    system_text = str(model.received[0][0].content)
    assert "h1 >> play('-.-.')" in system_text


# ---------------------------------------------------------------- retries


def test_invalid_code_retries_then_fails() -> None:
    model = ScriptedModel(responses=[submit(BAD_CODE) for _ in range(MAX_ATTEMPTS)])
    _graph, _config, result = start(model)

    assert "__interrupt__" not in result
    assert result["status"] == "failed"
    assert result["attempts"] == MAX_ATTEMPTS
    assert result["code"] == ""  # Invalid code is never stored
    assert "Imports are not allowed" in (result["last_error"] or "")


def test_guard_feedback_is_sent_back_to_agent() -> None:
    model = ScriptedModel(responses=[submit(BAD_CODE), submit()])
    _graph, _config, result = start(model)

    assert interrupt_value(result)["code"] == GOOD_CODE
    feedback = [m for m in model.received[1] if isinstance(m, ToolMessage)]
    assert "Imports are not allowed" in str(feedback[-1].content)


def test_no_tool_call_adds_reminder() -> None:
    model = ScriptedModel(responses=[ai(content="Here is a kick: ..."), submit()])
    graph, config, result = start(model)

    assert interrupt_value(result)["type"] == "confirm"
    assert any(isinstance(m, HumanMessage) and m.content == REMINDER for m in model.received[1])
    assert graph.get_state(config).values["attempts"] == 1


def test_no_tool_call_three_times_fails() -> None:
    model = ScriptedModel(responses=[ai(content="no tools") for _ in range(MAX_ATTEMPTS)])
    _, _, result = start(model)
    assert result["status"] == "failed"


def test_play_error_goes_back_to_agent(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: name 'plucky' is not defined")
    model = ScriptedModel(responses=[submit(), submit()])
    graph, config, _ = start(model)

    result = resume(graph, config, {"decision": "play"})
    # Back at confirm with the second submission
    assert interrupt_value(result)["type"] == "confirm"
    assert graph.get_state(config).values["attempts"] == 1
    error_messages = [m for m in model.received[1] if isinstance(m, HumanMessage)]
    assert "NameError" in str(error_messages[-1].content)


def test_play_error_three_times_fails(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: boom")
    model = ScriptedModel(responses=[submit() for _ in range(MAX_ATTEMPTS)])
    graph, config, _ = start(model)

    result: dict[str, Any] = {}
    for _ in range(MAX_ATTEMPTS):
        result = resume(graph, config, {"decision": "play"})
    assert result["status"] == "failed"
    assert len(fake_runner.sent) == MAX_ATTEMPTS
