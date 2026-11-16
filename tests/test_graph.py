"""Tests for the LangGraph agent (scripted fake LLM, fake runner, no network)."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command
from pydantic import Field

from renardo_loop_agent import tools, variation
from renardo_loop_agent.graph import (
    DECISIONS,
    EXPLANATION_FIELD_TEXT,
    MAX_ATTEMPTS,
    NEXT_IDEA_FIELD_TEXT,
    build_graph,
    initial_state,
    language_message,
)
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.prompts import (
    EXPLANATION_RULES,
    FIELD_LANGUAGE_RULE,
    LANGUAGE_INSTRUCTION_PREFIX,
    LANGUAGE_RULE,
    REJECT_WITHOUT_COMMENT,
    REMINDER,
    SYSTEM_PROMPT,
    VARIATION_INSTRUCTION_PREFIX,
    VARIATION_RULE,
    build_system_prompt,
)
from renardo_loop_agent.rag.search import SoundHit
from renardo_loop_agent.renardo_runner import RunResult

GOOD_CODE = 'k1 >> play("x...x...x...x...", dur=1/4)'
TRANSIENT_PREFIXES = (LANGUAGE_INSTRUCTION_PREFIX, VARIATION_INSTRUCTION_PREFIX)
BAD_CODE = "import os"
_ids = itertools.count()


def call(name: str, **args: Any) -> dict[str, Any]:
    """A tool call dict with a unique id."""
    return {"name": name, "args": args, "id": f"call_{next(_ids)}"}


def ai(*tool_calls: dict[str, Any], content: str = "") -> AIMessage:
    """An AIMessage with the given tool calls."""
    return AIMessage(content=content, tool_calls=list(tool_calls))


NEXT_IDEA = "Add a rolling acid bassline."


def is_transient(message: Any) -> bool:
    """Language and variation messages: sent with each LLM call, never stored."""
    return str(message.content).startswith(TRANSIENT_PREFIXES)


def real_user_messages(messages: list[Any]) -> list[HumanMessage]:
    """HumanMessages without the transient language / variation messages."""
    return [m for m in messages if isinstance(m, HumanMessage) and not is_transient(m)]


def submit(code: str = GOOD_CODE, explanation: str = "Kick added.", next_idea: str = NEXT_IDEA) -> AIMessage:
    """An AIMessage that calls submit_code."""
    return ai(call("submit_code", code=code, explanation=explanation, next_idea=next_idea))


class ScriptedModel(BaseChatModel):
    """Returns pre-defined AIMessages in order and records what it received."""

    responses: list[AIMessage] = Field(default_factory=list)
    received: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)
    bound_tool_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # type: ignore[override]
        functions = [convert_to_openai_tool(t)["function"] for t in tools]
        self.bound_tool_names = [f["name"] for f in functions]
        self.bound_tool_schemas = {f["name"]: f for f in functions}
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
def no_long_term_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests submit the same code several times and count the messages the LLM gets;
    long-term memory (repeat check, memory context) is tested in test_memory_context.py."""
    monkeypatch.setattr(memory_context, "default_memory", lambda: memory_context.LongTermMemory(enabled=False))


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
    assert set(model.bound_tool_names) == {
        "search_sounds",
        "search_docs",
        "validate_code",
        "submit_code",
        "reply_only",
    }


def test_only_enabled_tools_are_bound() -> None:
    model = ScriptedModel()
    build_graph(chat_model=model, enabled_tools={"search_sounds", "play_code"})
    assert set(model.bound_tool_names) == {"search_sounds", "submit_code", "reply_only"}


# ---------------------------------------------------------------- happy paths


def test_search_then_submit_reaches_confirm(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[ai(call("search_sounds", query="raw kick")), submit()])
    graph, config, result = start(model)

    payload = interrupt_value(result)
    assert payload == {
        "type": "confirm",
        "code": GOOD_CODE,
        "explanation": "Kick added.",
        "next_idea": NEXT_IDEA,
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


def test_keep_is_handled_like_copy(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)
    result = resume(graph, config, {"decision": "keep"})

    assert interrupt_value(result) == {"type": "feedback"}
    assert fake_runner.sent == []  # No second play: the UI already previewed it
    assert graph.get_state(config).values["decision"] == "keep"


def test_keep_is_a_valid_decision() -> None:
    assert DECISIONS == ("play", "copy", "keep", "reject")


def test_invalid_decision_raises(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)
    with pytest.raises(ValueError):
        resume(graph, config, {"decision": "maybe"})


SECOND_CODE = GOOD_CODE + "\nh1 >> play('-.-.', dur=1/2)"


def test_reject_comment_leads_to_new_proposal(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit(), submit(SECOND_CODE, explanation="Hats added.")])
    graph, config, _ = start(model)
    result = resume(graph, config, {"decision": "reject", "comment": "Too boring"})

    # The agent ran again right away and stopped at a new confirm
    payload = interrupt_value(result)
    assert payload["type"] == "confirm"
    assert payload["code"] == SECOND_CODE
    assert len(model.received) == 2
    # Last real user message (before the transient variation and language messages) is the comment
    assert real_user_messages(model.received[-1])[-1].content == "Too boring"
    assert fake_runner.sent == []


def test_reject_without_comment_uses_default_text(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit(), submit(SECOND_CODE)])
    graph, config, _ = start(model)
    resume(graph, config, {"decision": "reject"})

    assert real_user_messages(model.received[-1])[-1].content == REJECT_WITHOUT_COMMENT


def test_reject_resets_attempts(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit(BAD_CODE), submit(), submit(SECOND_CODE)])
    graph, config, _ = start(model)
    assert graph.get_state(config).values["attempts"] == 1

    result = resume(graph, config, {"decision": "reject", "comment": "Different groove"})
    assert interrupt_value(result)["code"] == SECOND_CODE
    state = graph.get_state(config).values
    assert state["attempts"] == 0
    assert state["status"] == "awaiting_confirmation"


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


def test_kick_that_breaks_four_on_the_floor_goes_back_to_agent() -> None:
    broken_kick = 'k1 >> play("x...x...x...x...", dur=[1/4, 1/4, 1/2, 1/4])'
    model = ScriptedModel(responses=[submit(broken_kick), submit()])
    graph, config, result = start(model)

    # The validation error went back to the LLM, which then submitted a steady kick
    assert interrupt_value(result)["code"] == GOOD_CODE
    errors = [str(m.content) for m in model.received[1] if isinstance(m, ToolMessage)]
    assert "breaks four-on-the-floor" in errors[-1]
    assert "(style)" in errors[-1]
    assert graph.get_state(config).values["attempts"] == 1


def test_play_error_goes_back_to_agent(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: name 'plucky' is not defined")
    model = ScriptedModel(responses=[submit(), submit()])
    graph, config, _ = start(model)

    result = resume(graph, config, {"decision": "play"})
    # Back at confirm with the second submission
    assert interrupt_value(result)["type"] == "confirm"
    assert graph.get_state(config).values["attempts"] == 1
    # The last HumanMessage is the transient language message, so skip it
    error_messages = [
        m
        for m in model.received[1]
        if isinstance(m, HumanMessage) and not is_transient(m)
    ]
    assert "NameError" in str(error_messages[-1].content)


def test_play_code_error_and_environment_error_both_count_as_errors(fake_runner: FakeRunner) -> None:
    """'ERROR [code]: ...' (Renardo error) and 'ERROR: ...' (environment) both go back to the agent."""

    def play_errors(call_index: int) -> list[str]:
        return [
            str(m.content)
            for m in model.received[call_index]
            if isinstance(m, HumanMessage) and not is_transient(m)
        ]

    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: boom")
    model = ScriptedModel(responses=[submit(), submit(), submit()])
    graph, config, _ = start(model)

    resume(graph, config, {"decision": "play"})
    assert "ERROR [code]: Renardo reported an error" in play_errors(1)[-1]

    def fail() -> None:
        raise RuntimeError("SuperCollider is not running.")

    fake_runner.is_running = False
    fake_runner.start = fail  # type: ignore[method-assign]
    result = resume(graph, config, {"decision": "play"})

    assert interrupt_value(result)["type"] == "confirm"  # Back at the agent, not awaiting feedback
    assert "ERROR: SuperCollider is not running." in play_errors(2)[-1]
    assert graph.get_state(config).values["attempts"] == 2


def test_play_error_three_times_fails(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: boom")
    model = ScriptedModel(responses=[submit() for _ in range(MAX_ATTEMPTS)])
    graph, config, _ = start(model)

    result: dict[str, Any] = {}
    for _ in range(MAX_ATTEMPTS):
        result = resume(graph, config, {"decision": "play"})
    assert result["status"] == "failed"
    assert len(fake_runner.sent) == MAX_ATTEMPTS


# ---------------------------------------------------------------- reply_only


def reply_only(message: str = "Thanks! Shall we add a bass next?") -> AIMessage:
    """An AIMessage that calls reply_only."""
    return ai(call("reply_only", message=message))


def test_reply_only_skips_validate_and_keeps_state(fake_runner: FakeRunner) -> None:
    # First turn: a kick is submitted, played, and the user praises it
    model = ScriptedModel(responses=[submit(BAD_CODE), submit(), reply_only()])
    graph, config, _ = start(model)
    resume(graph, config, {"decision": "play"})
    attempts_before = graph.get_state(config).values["attempts"]
    assert attempts_before == 1  # From the invalid first submission

    result = resume(graph, config, {"feedback": "very nice!"})

    # Waits for the next input instead of asking to confirm new code
    assert interrupt_value(result) == {"type": "feedback"}
    state = graph.get_state(config).values
    assert state["reply"] == "Thanks! Shall we add a bass next?"
    assert state["code"] == GOOD_CODE
    assert state["status"] == "awaiting_feedback"
    # Feedback resets attempts to 0; reply_only itself must not count an attempt
    assert state["attempts"] == 0
    assert fake_runner.sent == [GOOD_CODE]  # Nothing played again


def test_reply_only_does_not_count_an_attempt() -> None:
    model = ScriptedModel(responses=[ai(content="no tools"), reply_only()])
    graph, config, result = start(model, code=GOOD_CODE)

    assert interrupt_value(result) == {"type": "feedback"}
    state = graph.get_state(config).values
    assert state["attempts"] == 1  # Only the reminder counted
    assert state["code"] == GOOD_CODE
    assert state["last_error"] is None
    # reply_only got a ToolMessage answer, no validation feedback
    tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [m.content for m in tool_messages] == ["Reply shown to the user."]


def test_reply_only_then_new_request_continues(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[reply_only(), submit()])
    graph, config, _ = start(model)

    result = resume(graph, config, {"feedback": "ok, add a kick"})
    assert interrupt_value(result)["type"] == "confirm"
    assert graph.get_state(config).values["reply"] is None


def test_submit_wins_over_reply_only_in_same_message() -> None:
    model = ScriptedModel(
        responses=[ai(call("reply_only", message="hi"), call("submit_code", code=GOOD_CODE, explanation="Kick", next_idea=NEXT_IDEA))]
    )
    graph, config, result = start(model)
    assert interrupt_value(result)["type"] == "confirm"
    tool_messages = [m for m in graph.get_state(config).values["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2  # Both tool calls are answered


# ---------------------------------------------------------------- prompt


def test_system_prompt_contains_language_rule() -> None:
    assert LANGUAGE_RULE == (
        "Always write your explanation in the language of the user's most recent message. "
        "If the language is unclear, use English. Never switch to another language."
    )
    assert LANGUAGE_RULE in SYSTEM_PROMPT
    assert "user's language." not in SYSTEM_PROMPT  # Old vague rule is gone
    assert "reply_only" in SYSTEM_PROMPT


def test_agent_sends_language_rule_to_llm() -> None:
    model = ScriptedModel(responses=[reply_only()])
    start(model)
    assert LANGUAGE_RULE in str(model.received[0][0].content)


@pytest.mark.parametrize(("tool_name", "field"), [("submit_code", "explanation"), ("reply_only", "message")])
def test_tool_schema_fields_contain_language_rule(tool_name: str, field: str) -> None:
    model = ScriptedModel()
    build_graph(chat_model=model)

    schema = model.bound_tool_schemas[tool_name]["parameters"]
    description = schema["properties"][field]["description"]
    assert FIELD_LANGUAGE_RULE == "Write this in the language of the user's most recent message (English if unclear)."
    assert FIELD_LANGUAGE_RULE in description


# ---------------------------------------------------------------- reply language


def start_with(model: ScriptedModel, text: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Like start(), but with a custom first user message."""
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    return graph, config, graph.invoke(initial_state(text), config)


def test_language_instruction_is_last_and_transient() -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start_with(model, "Add a deep rolling bassline to the loop")

    last = model.received[0][-1]
    assert isinstance(last, HumanMessage)
    assert last.content == language_message("en")
    assert str(last.content).startswith("[Language instruction, not a user request] Reply language")
    # The only SystemMessage is the main prompt at the start
    assert [type(m) for m in model.received[0]].count(SystemMessage) == 1
    # The instruction is never stored in state
    stored = graph.get_state(config).values["messages"]
    assert not any(str(m.content).startswith(LANGUAGE_INSTRUCTION_PREFIX) for m in stored)


def test_reply_language_follows_user_and_keeps_on_short_text(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit(), submit(), reply_only("Danke! Als Nächstes ein Synth?")])
    graph, config, _ = start_with(model, "Add a deep rolling bassline to the loop")
    assert graph.get_state(config).values["reply_language"] == "en"

    resume(graph, config, {"decision": "copy"})
    resume(graph, config, {"feedback": "Füge einen tiefen Bass hinzu und mach ihn dunkler"})
    assert graph.get_state(config).values["reply_language"] == "de"
    assert model.received[-1][-1].content == language_message("de")

    resume(graph, config, {"decision": "copy"})
    resume(graph, config, {"feedback": "ok"})
    assert graph.get_state(config).values["reply_language"] == "de"
    assert model.received[-1][-1].content == language_message("de")
    # The stored history only holds real user messages
    stored = graph.get_state(config).values["messages"]
    assert not any(str(m.content).startswith(LANGUAGE_INSTRUCTION_PREFIX) for m in stored)

def test_system_prompt_contains_player_name_rule() -> None:
    assert "Player names have exactly 2 characters" in SYSTEM_PROMPT
    assert "sn1" in SYSTEM_PROMPT


# ---------------------------------------------------------------- persona and explanation level


@pytest.mark.parametrize("level", ["short", "detailed"])
def test_build_graph_sends_explanation_level(level: str) -> None:
    model = ScriptedModel(responses=[reply_only()])
    start(model, explanation=level)
    system = str(model.received[0][0].content)
    assert system.startswith(build_system_prompt(level))  # type: ignore[arg-type]
    assert EXPLANATION_RULES[level] in system


def test_build_graph_default_explanation_is_short() -> None:
    model = ScriptedModel(responses=[reply_only()])
    start(model)
    assert EXPLANATION_RULES["short"] in str(model.received[0][0].content)


def test_build_graph_unknown_explanation_raises() -> None:
    with pytest.raises(ValueError):
        build_graph(chat_model=ScriptedModel(), explanation="verbose")  # type: ignore[arg-type]


def test_submit_explanation_description_has_no_fixed_length() -> None:
    model = ScriptedModel()
    build_graph(chat_model=model)
    schema = model.bound_tool_schemas["submit_code"]["parameters"]
    description = schema["properties"]["explanation"]["description"]

    assert description == f"{EXPLANATION_FIELD_TEXT} {FIELD_LANGUAGE_RULE}"
    assert description.startswith(
        "Explanation of the change. Its length follows the explanation level in the system prompt."
    )
    assert "End with one concrete idea" not in description  # Now its own field: next_idea
    assert "1-3" not in description
    assert not re.search(r"\d+\s*(-|to)\s*\d+\s+sentences|\bsentences?\b", description)



# ---------------------------------------------------------------- next_idea


def test_submit_schema_requires_next_idea() -> None:
    model = ScriptedModel()
    build_graph(chat_model=model)
    schema = model.bound_tool_schemas["submit_code"]["parameters"]

    assert "next_idea" in schema["required"]
    assert {"code", "explanation", "next_idea"} <= set(schema["required"])
    description = schema["properties"]["next_idea"]["description"]
    assert description.startswith(
        "One concrete idea for the next variation of this loop, in one sentence."
    )
    assert NEXT_IDEA_FIELD_TEXT in description
    assert FIELD_LANGUAGE_RULE in description


def test_next_idea_is_stored_in_state(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit(next_idea="  Layer a dark pad.  ")])
    graph, config, result = start(model)

    assert interrupt_value(result)["next_idea"] == "Layer a dark pad."  # Stripped
    state = graph.get_state(config).values
    assert state["next_idea"] == "Layer a dark pad."
    assert state["explanation"] == "Kick added."


def test_initial_state_has_empty_next_idea() -> None:
    assert initial_state("hi")["next_idea"] == ""


@pytest.mark.parametrize("bad_args", [{}, {"next_idea": "   "}])
def test_submit_without_next_idea_is_an_error_and_retries(bad_args: dict[str, Any]) -> None:
    invalid = ai(call("submit_code", code=GOOD_CODE, explanation="Kick", **bad_args))
    model = ScriptedModel(responses=[invalid, submit()])
    graph, config, result = start(model)

    # No crash: the error went back to the LLM, which then submitted a valid call
    assert interrupt_value(result)["type"] == "confirm"
    error_messages = [m for m in model.received[1] if isinstance(m, ToolMessage)]
    assert error_messages and str(error_messages[-1].content).startswith("ERROR:")
    assert "next_idea" in str(error_messages[-1].content)
    state = graph.get_state(config).values
    assert state["attempts"] == 1
    assert state["next_idea"] == NEXT_IDEA


def test_submit_without_next_idea_fails_after_max_attempts() -> None:
    invalid = [ai(call("submit_code", code=GOOD_CODE, explanation="Kick")) for _ in range(MAX_ATTEMPTS)]
    model = ScriptedModel(responses=invalid)
    graph, config, result = start(model)

    assert "__interrupt__" not in result
    state = graph.get_state(config).values
    assert state["status"] == "failed"
    assert state["last_error"].startswith("ERROR:")
    assert "next_idea" in state["last_error"]


# ---------------------------------------------------------------- variations


@pytest.fixture
def scripted_variations(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """pick_variations returns ['v1a', 'v1b'], then ['v2a', 'v2b'], ...; returns the picks made."""
    picks: list[list[str]] = []

    def pick(rng: Any = None) -> list[str]:
        n = len(picks) + 1
        picks.append([f"v{n}a", f"v{n}b"])
        return picks[-1]

    monkeypatch.setattr(variation, "pick_variations", pick)
    return picks


def variation_messages(messages: list[Any]) -> list[str]:
    return [
        str(m.content)
        for m in messages
        if isinstance(m, HumanMessage) and str(m.content).startswith(VARIATION_INSTRUCTION_PREFIX)
    ]


def test_variation_instruction_reaches_the_llm(scripted_variations: list[list[str]]) -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)

    sent = model.received[0]
    expected = variation.variation_message(["v1a", "v1b"])
    # Second to last, right before the language message
    assert sent[-2].content == expected
    assert isinstance(sent[-2], HumanMessage)
    assert str(sent[-1].content).startswith(LANGUAGE_INSTRUCTION_PREFIX)
    assert "Apply these variations to the snippets" in expected
    assert "- v1a\n- v1b" in expected
    # Never stored in the history
    stored = graph.get_state(config).values["messages"]
    assert not any(is_transient(m) for m in stored)


def test_real_directives_reach_the_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    import random

    monkeypatch.setattr(variation, "variation_rng", random.Random(7))
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)

    directives = graph.get_state(config).values["variations"]
    assert len(directives) in (2, 3)
    assert all(d in variation.VARIATION_DIRECTIVES for d in directives)
    [message] = variation_messages(model.received[0])
    assert all(d in message for d in directives)


def test_variations_stay_the_same_during_retries(
    fake_runner: FakeRunner, scripted_variations: list[list[str]]
) -> None:
    # validate retry (blocked code), then a play error retry, all for the same proposal
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: boom")
    model = ScriptedModel(responses=[submit(BAD_CODE), submit(), submit()])
    graph, config, _ = start(model)
    resume(graph, config, {"decision": "play"})

    assert len(model.received) == 3
    expected = variation.variation_message(["v1a", "v1b"])
    for sent in model.received:
        assert variation_messages(sent) == [expected]
    assert scripted_variations == [["v1a", "v1b"]]  # Picked once
    assert graph.get_state(config).values["variations"] == ["v1a", "v1b"]


def test_variations_stay_the_same_after_a_reminder(scripted_variations: list[list[str]]) -> None:
    model = ScriptedModel(responses=[ai(content="Here is a loop"), submit()])
    start(model)
    assert [variation_messages(sent) for sent in model.received] == [
        [variation.variation_message(["v1a", "v1b"])]
    ] * 2


def test_reject_picks_new_variations(fake_runner: FakeRunner, scripted_variations: list[list[str]]) -> None:
    model = ScriptedModel(responses=[submit(), submit(SECOND_CODE)])
    graph, config, _ = start(model)
    resume(graph, config, {"decision": "reject", "comment": "Too boring"})

    assert graph.get_state(config).values["variations"] == ["v2a", "v2b"]
    assert variation_messages(model.received[-1]) == [variation.variation_message(["v2a", "v2b"])]


def test_feedback_picks_new_variations(fake_runner: FakeRunner, scripted_variations: list[list[str]]) -> None:
    model = ScriptedModel(responses=[submit(), submit(SECOND_CODE)])
    graph, config, _ = start(model)
    resume(graph, config, {"decision": "copy"})
    resume(graph, config, {"feedback": "Add a bass"})

    assert graph.get_state(config).values["variations"] == ["v2a", "v2b"]
    assert variation_messages(model.received[-1]) == [variation.variation_message(["v2a", "v2b"])]


def test_new_request_picks_new_variations(scripted_variations: list[list[str]]) -> None:
    """Every new session / user request starts with its own pick."""
    first = initial_state("Make a hypnotic techno loop")
    second = initial_state("Make a hypnotic techno loop")
    assert first["variations"] == ["v1a", "v1b"]
    assert second["variations"] == ["v2a", "v2b"]


def test_no_variation_message_without_directives() -> None:
    model = ScriptedModel(responses=[submit()])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke({**initial_state("Make a kick"), "variations": []}, config)
    assert variation_messages(model.received[0]) == []


def test_system_prompt_keeps_variation_rule_and_explains_the_message() -> None:
    assert VARIATION_RULE in SYSTEM_PROMPT
    assert VARIATION_INSTRUCTION_PREFIX in SYSTEM_PROMPT
