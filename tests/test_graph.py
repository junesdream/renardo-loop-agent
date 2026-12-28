"""Tests for the LangGraph agent (scripted fake LLM, fake runner, no network)."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from typing import Any

import pytest
from helpers import GOOD_CODE, NEXT_IDEA, ScriptedModel, ai, call, submit
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command
from pydantic import Field, ValidationError

from renardo_loop_agent.agent import tools, variation
from renardo_loop_agent.agent.graph import (
    build_graph,
    initial_arrange_state,
    initial_state,
)
from renardo_loop_agent.agent.graph_tools import (
    EXPLANATION_FIELD_TEXT,
    NEXT_IDEA_FIELD_TEXT,
    submit_plan_tool,
)
from renardo_loop_agent.agent.nodes.arrangement import (
    section_comments_of,
    with_section_comment,
)
from renardo_loop_agent.agent.nodes.loop import language_message
from renardo_loop_agent.agent.nodes.planner import plan_language_message
from renardo_loop_agent.agent.prompts import (
    EXPLANATION_RULES,
    FIELD_LANGUAGE_RULE,
    LANGUAGE_INSTRUCTION_PREFIX,
    LANGUAGE_RULE,
    NO_PREVIOUS_SECTION,
    NO_SECTION_COMMENT,
    PLAN_CONTEXT_PREFIX,
    PLAN_REJECT_WITHOUT_COMMENT,
    PLAN_REMINDER,
    PLAN_TOOL_LIMIT,
    REJECT_WITHOUT_COMMENT,
    REMINDER,
    SECTION_COMMENTS_HEADER,
    SECTION_CONTEXT_PREFIX,
    SECTION_KICK_RULES,
    SECTION_RETRY_WITHOUT_COMMENT,
    SYSTEM_PROMPT,
    VARIATION_INSTRUCTION_PREFIX,
    VARIATION_RULE,
    build_planner_prompt,
    build_system_prompt,
)
from renardo_loop_agent.agent.state import (
    ARRANGEMENT_DONE,
    DECISIONS,
    KICK_RESTORED_NOTE,
    KICK_RESTORED_TEXT,
    MAX_ATTEMPTS,
    MAX_PLAN_ATTEMPTS,
    MAX_PLAN_TOOL_ROUNDS,
    SECTION_FAILED,
)
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.music import playback
from renardo_loop_agent.music.arrangement import template_plan
from renardo_loop_agent.music.renardo_runner import RunResult
from renardo_loop_agent.rag.search import SoundHit

TRANSIENT_PREFIXES = (LANGUAGE_INSTRUCTION_PREFIX, VARIATION_INSTRUCTION_PREFIX)
BAD_CODE = "import os"
_ids = itertools.count()  # Unique thread ids


def is_transient(message: Any) -> bool:
    """Language and variation messages: sent with each LLM call, never stored."""
    return str(message.content).startswith(TRANSIENT_PREFIXES)


def real_user_messages(messages: list[Any]) -> list[HumanMessage]:
    """HumanMessages without the transient language / variation messages."""
    return [m for m in messages if isinstance(m, HumanMessage) and not is_transient(m)]


class FakeRunner:
    """Records sent code; returns a configurable RunResult."""

    def __init__(self) -> None:
        self.result = RunResult(ok=True, stdout="", stderr="")
        self.is_running = False
        self.started = 0  # start() calls
        self.sent: list[str] = []

    def start(self) -> None:
        self.started += 1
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
def nothing_playing() -> Iterator[None]:
    """playback remembers the playing code at module level: every test starts with nothing playing."""
    playback.set_last_played("")
    yield
    playback.set_last_played("")


@pytest.fixture(autouse=True)
def no_long_term_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests submit the same code several times and count the messages the LLM gets;
    long-term memory (repeat check, memory context) is tested in test_memory_context.py."""
    monkeypatch.setattr(
        memory_context, "default_memory", lambda *args, **kwargs: memory_context.LongTermMemory(enabled=False)
    )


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


# Step 58: "Make a raw techno kick" names the raw style, whose default tempo (135) goes first
# Step 58 fix: the runtime gets update_tempo_now (Clock.bpm = N only schedules for the next bar)
RAW_TEMPO = "Clock.update_tempo_now(135)"
PLAN_TEMPO = "Clock.update_tempo_now(130)"  # The test plans have 130 BPM; arrangement sections play at it (Step 58)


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
        "lookup_style_info",
        "scale_notes",  # Example plugin (llm_tool, default_enabled)
        "mix_review",  # Mix plugin (llm_tool, default_enabled)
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
        # Step 54: the first proposal gets a note for every player; the scripted LLM sent no
        # player_notes, so the note has only the code part from the diff
        "player_notes": [
            {"player": "k1", "instrument": "kick", "synth": "play", "why": "", "code": 'play, pattern "x...x...x...x...", dur 1/4'}
        ],
        "restored_players": [],  # Step 55: nothing restored on a first proposal
        "direction_fixes": [],  # Step 56: no direction word in a first request
        "restored_params": [],  # Step 57: no direction-only request, nothing reset
        "kick_rhythm_fix": None,  # Step 59: "x...x...x...x..." at dur 1/4 is one kick per beat
        # Step 58: "Make a raw techno kick" names the raw style: its default tempo
        "tempo": {"bpm": 135, "source": "style_default", "style": "raw"},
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
    # Step 58: the loop tempo first ("raw" style default, 135 BPM), then the code
    assert fake_runner.sent == [RAW_TEMPO, GOOD_CODE]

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
    # The answer keeps h1: the request targets the kick only (modification policy)
    model = ScriptedModel(responses=[submit("h1 >> play('-.-.')\n" + GOOD_CODE)])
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


def test_kick_that_breaks_four_on_the_floor_is_repaired() -> None:
    """Step 59: before, the guard error went back to the LLM (one attempt). Now validate computes
    the kick onsets (0, 1, 2.25, 3.25 here) and repairs the kick to one per beat, no attempt."""
    broken_kick = 'k1 >> play("x...x...x...x...", dur=[1/4, 1/4, 1/2, 1/4])'
    model = ScriptedModel(responses=[submit(broken_kick), submit()])
    graph, config, result = start(model)

    payload = interrupt_value(result)
    assert payload["code"] == 'k1 >> play("x", dur=1)'
    assert payload["kick_rhythm_fix"]["player"] == "k1"
    assert len(model.received) == 1  # No retry round
    assert graph.get_state(config).values["attempts"] == 0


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


def test_code_error_goes_to_the_agent_but_environment_error_back_to_the_user(fake_runner: FakeRunner) -> None:
    """'ERROR [code]: ...' (Renardo error) goes back to the agent and counts; 'ERROR: ...'
    (environment) is shown on the same proposal: no retry, no attempt (Decision 36)."""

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

    payload = interrupt_value(result)
    assert payload["type"] == "confirm"  # The same proposal again, with the error
    assert payload["play_error"] == "ERROR: SuperCollider is not running."
    assert len(model.received) == 2  # No new LLM call
    assert graph.get_state(config).values["attempts"] == 1


def test_play_error_three_times_fails(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: boom")
    model = ScriptedModel(responses=[submit() for _ in range(MAX_ATTEMPTS)])
    graph, config, _ = start(model)

    result: dict[str, Any] = {}
    for _ in range(MAX_ATTEMPTS):
        result = resume(graph, config, {"decision": "play"})
    assert result["status"] == "failed"
    # Step 58: every play sends the tempo line first, then the code
    assert fake_runner.sent == [RAW_TEMPO, GOOD_CODE] * MAX_ATTEMPTS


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
    assert fake_runner.sent == [RAW_TEMPO, GOOD_CODE]  # Nothing played again (Step 58: tempo first)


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

    def pick(rng: Any = None, **kwargs: Any) -> list[str]:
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
    # The first proposal also varies the kick: one KICK directive first
    assert len(directives) in (3, 4)
    assert directives[0] in variation.KICK_DIRECTIVES
    assert all(d in variation.VARIATION_DIRECTIVES for d in directives[1:])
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
    resume(graph, config, {"feedback": "Add hats"})  # SECOND_CODE adds h1 (modification policy)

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


# ---------------------------------------------------------------- arrangement mode: planner


class RecordingModel(ScriptedModel):
    """ScriptedModel that keeps the tool names of every bind_tools() call."""

    bindings: list[list[str]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> RecordingModel:  # type: ignore[override]
        super().bind_tools(tools, **kwargs)
        self.bindings.append(list(self.bound_tool_names))
        return self


def plan_args(style: str = "hypnotic", minutes: float = 6, bpm: int | None = None, **changes: Any) -> dict[str, Any]:
    """A valid plan (the style template) as submit_plan arguments, with optional changes."""
    args = template_plan(style, minutes, bpm).model_dump(mode="json")  # type: ignore[arg-type]
    args["explanation"] = "Long hypnotic arc."
    args.update(changes)
    return args


def submit_plan(**args: Any) -> AIMessage:
    return ai(call("submit_plan", **(args or plan_args())))


def without_main() -> dict[str, Any]:
    """A plan that fails check_plan: no 'main' section."""
    args = plan_args()
    args["sections"] = [{**s, "name": "build"} if s["name"] == "main" else s for s in args["sections"]]
    return args


def start_arrange(model: ScriptedModel, **kwargs: Any) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Build the graph, start an arrangement session and return (graph, config, result)."""
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    result = graph.invoke(initial_arrange_state(kwargs.pop("style", "hypnotic"), kwargs.pop("minutes", 6), **kwargs), config)
    return graph, config, result


def text_of(messages: list[BaseMessage]) -> str:
    return "\n".join(str(m.content) for m in messages)


def test_planner_binding_has_search_style_info_and_submit_plan() -> None:
    model = RecordingModel()
    build_graph(chat_model=model)
    assert model.bindings[0] == ["search_sounds", "lookup_style_info", "submit_plan"]
    assert "submit_plan" not in model.bindings[-1]  # The loop agent never gets submit_plan
    # The loop agent also gets LLM plugin tools (scale_notes); the planner does not
    assert set(model.bindings[-1]) == {
        "search_sounds", "search_docs", "validate_code", "lookup_style_info", "submit_code", "reply_only",
        "scale_notes", "mix_review",
    }


def test_planner_binding_without_search_sounds() -> None:
    model = RecordingModel()
    build_graph(chat_model=model, enabled_tools={"validate_code"})
    assert model.bindings[0] == ["submit_plan"]


def test_submit_plan_schema_has_plan_and_explanation() -> None:
    schema = convert_to_openai_tool(submit_plan_tool)["function"]["parameters"]
    assert {"style", "bpm", "minutes", "sections", "explanation"} <= set(schema["properties"])
    assert FIELD_LANGUAGE_RULE in schema["properties"]["explanation"]["description"]


def test_arrange_reaches_plan_interrupt_with_timing() -> None:
    model = ScriptedModel(responses=[submit_plan()])
    graph, config, result = start_arrange(model)
    payload = interrupt_value(result)
    assert payload["type"] == "plan"
    assert payload["explanation"] == "Long hypnotic arc."
    assert payload["errors"] == []
    assert payload["plan"]["style"] == "hypnotic"
    timing = payload["timing"]
    assert len(timing) == len(payload["plan"]["sections"])
    assert timing[0]["start_bar"] == 1 and timing[0]["start_s"] == 0
    assert timing[1]["start_bar"] == timing[0]["end_bar"] + 1
    state = graph.get_state(config).values
    assert state["status"] == "awaiting_plan"
    assert state["messages"] == []  # The planner never writes into the loop agent's messages


def test_planner_gets_prompt_template_rules_and_language_last() -> None:
    model = ScriptedModel(responses=[submit_plan()])
    start_arrange(model)
    sent = model.received[0]
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == build_planner_prompt()
    context = sent[-2]
    assert str(context.content).startswith(PLAN_CONTEXT_PREFIX)
    assert '"style": "hypnotic"' in str(context.content)  # Template as JSON
    assert "at least one section is 'main'" in str(context.content).lower()
    assert sent[-1].content == plan_language_message("en")
    assert "submit_plan.explanation" in str(sent[-1].content)


def test_plan_context_and_language_messages_are_not_stored() -> None:
    model = ScriptedModel(responses=[submit_plan()])
    graph, config, _ = start_arrange(model)
    stored = text_of(graph.get_state(config).values["plan_messages"])
    assert PLAN_CONTEXT_PREFIX not in stored
    assert LANGUAGE_INSTRUCTION_PREFIX not in stored


def test_planner_reply_language_follows_the_user() -> None:
    model = ScriptedModel(responses=[submit_plan()])
    start_arrange(model, user_message="Bitte plane einen hypnotischen Track mit langem Breakdown")
    assert model.received[0][-1].content == plan_language_message("de")


def test_approve_stores_plan_and_starts_the_first_section() -> None:
    model = ScriptedModel(responses=[submit_plan(), submit(SECTION_ONE)])  # Intro: kick + hihat
    graph, config, result = start_arrange(model)
    payload = interrupt_value(result)
    result = resume(graph, config, {"action": "approve"})
    assert interrupt_value(result)["type"] == "confirm"  # Section 1 proposal
    state = graph.get_state(config).values
    assert state["plan"] == payload["plan"]
    assert state["section_index"] == 0
    assert state["section_codes"] == []
    assert state["section_stops"] == []


def test_search_round_then_submit() -> None:
    model = ScriptedModel(responses=[ai(call("search_sounds", query="hypnotic pad")), submit_plan()])
    _graph, _config, result = start_arrange(model)
    assert interrupt_value(result)["type"] == "plan"
    second = model.received[1]
    assert any(isinstance(m, ToolMessage) and "raw_kick_01" in str(m.content) for m in second)


def test_plan_check_error_goes_back_with_the_error_text() -> None:
    model = ScriptedModel(responses=[submit_plan(**without_main()), submit_plan()])
    graph, config, result = start_arrange(model)
    assert interrupt_value(result)["type"] == "plan"
    feedback = [m for m in model.received[1] if isinstance(m, ToolMessage)]
    assert len(feedback) == 1
    assert "The plan was rejected" in str(feedback[0].content)
    assert "at least one 'main'" in str(feedback[0].content)
    assert graph.get_state(config).values["plan_attempts"] == 1


def test_invalid_plan_schema_is_an_error() -> None:
    args = plan_args()
    args["sections"][0]["bars"] = 6  # Not a multiple of 4
    model = ScriptedModel(responses=[submit_plan(**args), submit_plan()])
    start_arrange(model)
    feedback = text_of([m for m in model.received[1] if isinstance(m, ToolMessage)])
    assert "multiple of 4" in feedback


def test_plan_must_keep_the_requested_style_and_length() -> None:
    other = plan_args("acid", 6)
    model = ScriptedModel(responses=[submit_plan(**other), submit_plan()])
    start_arrange(model)
    feedback = text_of([m for m in model.received[1] if isinstance(m, ToolMessage)])
    assert "Keep the requested style 'hypnotic'" in feedback


def test_three_failed_plans_use_the_template() -> None:
    model = ScriptedModel(responses=[submit_plan(**without_main()) for _ in range(MAX_PLAN_ATTEMPTS)])
    graph, config, result = start_arrange(model)
    payload = interrupt_value(result)
    assert len(model.received) == MAX_PLAN_ATTEMPTS
    assert payload["plan"] == template_plan("hypnotic", 6).model_dump(mode="json")
    assert "standard hypnotic template" in payload["explanation"]
    assert graph.get_state(config).values["plan_attempts"] == MAX_PLAN_ATTEMPTS


def test_no_tool_call_reminds_the_planner() -> None:
    model = ScriptedModel(responses=[ai(content="Here is my plan: intro, main, outro."), submit_plan()])
    graph, config, result = start_arrange(model)
    assert interrupt_value(result)["type"] == "plan"
    assert model.received[1][-3].content == PLAN_REMINDER  # Before the transient context + language
    assert graph.get_state(config).values["plan_attempts"] == 1


def test_too_many_search_rounds_force_a_submit() -> None:
    searches = [ai(call("search_sounds", query=f"q{i}")) for i in range(MAX_PLAN_TOOL_ROUNDS + 1)]
    model = ScriptedModel(responses=[*searches, submit_plan()])
    graph, config, result = start_arrange(model)
    assert interrupt_value(result)["type"] == "plan"
    last = model.received[-1]
    assert PLAN_TOOL_LIMIT in text_of(last)
    skipped = [m for m in last if isinstance(m, ToolMessage) and "round limit" in str(m.content)]
    assert len(skipped) == 1  # The open call of the last search round got an answer
    assert graph.get_state(config).values["plan_attempts"] == 1


def test_reject_comment_reaches_the_planner() -> None:
    model = ScriptedModel(responses=[submit_plan(**without_main()), submit_plan(), submit_plan()])
    graph, config, result = start_arrange(model)
    assert graph.get_state(config).values["plan_attempts"] == 1
    result = resume(graph, config, {"action": "reject", "comment": "Make the breakdown longer"})
    assert interrupt_value(result)["type"] == "plan"
    third = model.received[2]
    assert any(isinstance(m, HumanMessage) and m.content == "Make the breakdown longer" for m in third)
    assert graph.get_state(config).values["plan_attempts"] == 0


def test_arrange_reject_without_comment_uses_default_text() -> None:
    model = ScriptedModel(responses=[submit_plan(), submit_plan()])
    graph, config, _ = start_arrange(model)
    resume(graph, config, {"action": "reject"})
    assert any(m.content == PLAN_REJECT_WITHOUT_COMMENT for m in model.received[1] if isinstance(m, HumanMessage))


def test_valid_edit_is_approved_without_planner_call() -> None:
    model = ScriptedModel(responses=[submit_plan(), submit(SECTION_ONE)])  # Intro: kick + hihat
    graph, config, _ = start_arrange(model)
    edited = template_plan("hypnotic", 8).model_dump(mode="json")  # The user may change the length
    result = resume(graph, config, {"action": "edit", "plan": edited})
    assert interrupt_value(result)["type"] == "confirm"
    assert graph.get_state(config).values["plan"] == edited
    # Call 1: the planner; call 2: the agent for section 1 (no second planner call)
    assert len(model.received) == 2
    assert isinstance(model.received[1][0], SystemMessage)
    assert model.received[1][0].content != build_planner_prompt()


def test_invalid_edit_shows_the_plan_again_with_errors() -> None:
    model = ScriptedModel(responses=[submit_plan()])
    graph, config, result = start_arrange(model)
    original = interrupt_value(result)["plan"]
    edited = {**original, "sections": [{**s, "name": "build"} if s["name"] == "main" else s for s in original["sections"]]}
    result = resume(graph, config, {"action": "edit", "plan": edited})
    payload = interrupt_value(result)
    assert payload["type"] == "plan"
    assert payload["errors"] == ["The plan needs at least one 'main' section."]
    assert payload["plan"] == original  # The last valid plan stays
    assert len(model.received) == 1  # No LLM call


def test_edit_that_fails_validation_shows_errors() -> None:
    model = ScriptedModel(responses=[submit_plan()])
    graph, config, result = start_arrange(model)
    result = resume(graph, config, {"action": "edit", "plan": {"style": "hypnotic"}})
    payload = interrupt_value(result)
    assert payload["errors"]
    assert len(model.received) == 1


def test_invalid_plan_action_raises() -> None:
    model = ScriptedModel(responses=[submit_plan()])
    graph, config, _ = start_arrange(model)
    with pytest.raises(ValueError, match="Invalid plan action"):
        resume(graph, config, {"action": "play"})


def test_initial_arrange_state_validates_the_request() -> None:
    with pytest.raises(ValidationError):
        initial_arrange_state("polka", 6)
    with pytest.raises(ValidationError):
        initial_arrange_state("hypnotic", 11)
    state = initial_arrange_state("detroit", 4, bpm=126)
    assert state["mode"] == "arrange"
    assert state["arrange_request"] == {"style": "detroit", "minutes": 4, "bpm": 126, "block_bars": 16, "form": "standard"}  # Step 73 + 76 defaults
    assert real_user_messages(state["plan_messages"])


def test_requested_bpm_is_used_for_the_template() -> None:
    model = ScriptedModel(responses=[submit_plan(**plan_args("hypnotic", 6, 140))])
    start_arrange(model, bpm=140)
    assert "140 BPM" in str(model.received[0][-2].content)


def test_loop_mode_starts_with_the_agent() -> None:
    model = ScriptedModel(responses=[submit()])
    _, _, result = start(model)
    assert interrupt_value(result)["type"] == "confirm"
    assert initial_state("x")["mode"] == "loop"


def test_state_without_new_fields_still_runs(fake_runner: FakeRunner) -> None:
    """A checkpoint from before Step 29 has no mode / plan fields: it is a loop session."""
    old_keys = {"mode", "arrange_request", "plan", "plan_attempts", "section_index", "section_codes"}
    old_state = {k: v for k, v in initial_state("Make a raw techno kick").items() if k not in old_keys}
    model = ScriptedModel(responses=[submit(), submit(code='k1 >> play("X...X...X...X...", dur=1/4)')])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    assert interrupt_value(graph.invoke(old_state, config))["type"] == "confirm"
    assert interrupt_value(resume(graph, config, {"decision": "copy"}))["type"] == "feedback"
    assert interrupt_value(resume(graph, config, {"feedback": "harder kick"}))["type"] == "confirm"
    values = graph.get_state(config).values
    assert "mode" not in values
    assert "plan" not in values


# ---------------------------------------------------------------- arrangement mode: sections

# 3 minutes at 130 BPM = 98 bars: a 88-bar main and an 8-bar breakdown without kick
SECTION_ONE = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
SECTION_TWO = 'h1 >> play("-.-.", dur=1/4)'  # Drops k1: section_stops gets k1.stop()
HALF_TIME_KICK = 'k1 >> play("x.......", dur=1/4)\nh1 >> play("..-.", dur=1/4)'


def two_section_plan() -> AIMessage:
    """submit_plan with a main section and a breakdown with kick_rule 'none'."""
    return submit_plan(
        style="hypnotic",
        bpm=130,
        minutes=3,
        explanation="Main, then a short breakdown.",
        sections=[
            {"name": "main", "bars": 88, "layers": ["kick", "hihat"], "notes": "Steady groove."},
            {"name": "breakdown", "bars": 8, "layers": ["hihat"], "kick_rule": "none"},
        ],
    )


def start_sections(model: ScriptedModel, **kwargs: Any) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Start an arrangement of the two-section plan and approve it: returns the section 1 result.
    The model's first response must be two_section_plan(). Step 73: planned in 8-bar blocks, the
    block size the 88/8 plan fits (the default of 16 would send it back to the planner)."""
    graph = build_graph(chat_model=model, **kwargs)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3, block_bars=8), config)
    return graph, config, resume(graph, config, {"action": "approve"})


def section_message(messages: list[BaseMessage]) -> str:
    found = [str(m.content) for m in messages if str(m.content).startswith(SECTION_CONTEXT_PREFIX)]
    assert len(found) == 1, "expected exactly one section message"
    return found[0]


def tool_texts(messages: list[BaseMessage]) -> str:
    return "\n".join(str(m.content) for m in messages if isinstance(m, ToolMessage))


class RecordingMemory:
    """Long-term memory double: says every code is a recent duplicate and records all calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def remember_kept(self, state: dict[str, Any], thread_id: str) -> None:
        self.calls.append("remember_kept")

    def record_proposal(self, code: str, messages: list[Any]) -> None:
        self.calls.append("record_proposal")

    def is_recent_duplicate(self, code: str) -> bool:
        self.calls.append("is_recent_duplicate")
        return True

    def context_messages(self) -> list[str]:
        self.calls.append("context_messages")
        return []

    def recent_openings(self, style: str | None) -> list[dict[str, Any]]:
        self.calls.append("recent_openings")
        return []

    def record_opening(self, code: str, style: str | None) -> None:
        self.calls.append("record_opening")


def test_arrangement_runs_all_sections_until_done() -> None:
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_TWO)])
    graph, config, result = start_sections(model)
    assert interrupt_value(result)["code"] == SECTION_ONE
    result = resume(graph, config, {"decision": "keep"})
    assert interrupt_value(result)["code"] == SECTION_TWO
    result = resume(graph, config, {"decision": "keep"})
    assert "__interrupt__" not in result
    snapshot = graph.get_state(config)
    assert snapshot.next == ()
    state = snapshot.values
    assert state["status"] == ARRANGEMENT_DONE
    assert state["section_index"] == 2
    assert state["section_codes"] == [SECTION_ONE, SECTION_TWO]
    assert state["section_stops"] == [[], ["k1.stop()"]]


def test_section_stop_lines_skip_players_the_code_stops() -> None:
    stopped = "k1.stop()\n" + SECTION_TWO
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(stopped)])
    graph, config, _ = start_sections(model)
    resume(graph, config, {"decision": "keep"})
    resume(graph, config, {"decision": "keep"})
    assert graph.get_state(config).values["section_stops"] == [[], []]


def test_copy_accepts_a_section() -> None:
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_TWO)])
    graph, config, _ = start_sections(model)
    result = resume(graph, config, {"decision": "copy"})
    assert interrupt_value(result)["code"] == SECTION_TWO
    assert graph.get_state(config).values["section_codes"] == [SECTION_ONE]


def test_play_is_a_preview_and_returns_to_hitl_for_the_same_section(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_TWO)])
    graph, config, first = start_sections(model)
    assert interrupt_value(first)["played"] is False
    result = resume(graph, config, {"decision": "play"})
    assert fake_runner.sent == [PLAN_TEMPO, SECTION_ONE]  # Step 58: the plan's tempo first
    payload = interrupt_value(result)
    assert payload["type"] == "confirm"
    assert payload["code"] == SECTION_ONE  # Same section, same proposal
    assert payload["played"] is True
    state = graph.get_state(config).values
    assert state["section_index"] == 0
    assert state.get("section_codes") in (None, [])
    assert len(model.received) == 2  # No new LLM call for a preview

    result = resume(graph, config, {"decision": "play"})  # Play again: still the same section
    assert fake_runner.sent == [PLAN_TEMPO, SECTION_ONE, PLAN_TEMPO, SECTION_ONE]
    assert interrupt_value(result)["code"] == SECTION_ONE

    result = resume(graph, config, {"decision": "keep"})  # Keep accepts it
    assert interrupt_value(result)["code"] == SECTION_TWO
    assert interrupt_value(result)["played"] is False
    assert graph.get_state(config).values["section_codes"] == [SECTION_ONE]


def test_preview_after_reject_stops_the_players_of_the_rejected_preview(fake_runner: FakeRunner) -> None:
    with_pad = SECTION_ONE + "\np1 >> pluck([0, 3], dur=4)"
    model = ScriptedModel(responses=[two_section_plan(), submit(with_pad), submit(SECTION_ONE)])
    graph, config, first = start_sections(model)
    assert interrupt_value(first)["code"] == with_pad
    resume(graph, config, {"decision": "play"})  # p1 now plays
    result = resume(graph, config, {"decision": "reject", "comment": "no pad"})
    assert interrupt_value(result)["code"] == SECTION_ONE  # New proposal without p1
    resume(graph, config, {"decision": "play"})
    assert fake_runner.sent == [PLAN_TEMPO, with_pad, PLAN_TEMPO, "p1.stop()\n" + SECTION_ONE]  # Step 58: tempo first
    assert playback.last_played_code() == SECTION_ONE


def test_loop_mode_play_sends_only_the_code(fake_runner: FakeRunner) -> None:
    """Loop mode is unchanged: no stop lines, even if another code with other players played."""
    playback.set_last_played("p1 >> pluck([0, 3], dur=4)")
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)
    result = resume(graph, config, {"decision": "play"})
    assert interrupt_value(result)["type"] == "feedback"
    assert fake_runner.sent == [RAW_TEMPO, GOOD_CODE]  # Step 58: the tempo line, still no stop lines
    assert playback.last_played_code() == GOOD_CODE


def test_reject_after_play_preview_stays_in_the_same_section(fake_runner: FakeRunner) -> None:
    other = 'k1 >> play("X...X...X...X...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(other)])
    graph, config, _ = start_sections(model)
    resume(graph, config, {"decision": "play"})
    result = resume(graph, config, {"decision": "reject", "comment": "harder kick"})
    assert interrupt_value(result)["code"] == other
    assert interrupt_value(result)["played"] is False
    assert graph.get_state(config).values["section_index"] == 0


def test_play_error_in_a_section_goes_back_to_the_agent(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: boom")
    # The fix is still section 1 (main: kick + hihat), so it keeps both players
    fixed = SECTION_ONE.replace('"..-."', '"-.-."')
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(fixed)])
    graph, config, _ = start_sections(model)
    result = resume(graph, config, {"decision": "play"})
    assert interrupt_value(result)["code"] == fixed  # The agent's fix for the same section
    errors = [str(m.content) for m in model.received[2] if "Renardo reported an error" in str(m.content)]
    assert errors and "NameError: boom" in errors[-1]
    state = graph.get_state(config).values
    assert state["section_index"] == 0
    assert state["attempts"] == 1


def test_section_message_reaches_the_agent() -> None:
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_TWO)])
    graph, config, _ = start_sections(model)
    first = section_message(model.received[1])
    assert "Build section 1/2" in first
    assert "main, bars 1-88" in first
    assert "Steady groove." in first
    assert SECTION_KICK_RULES["four_on_floor"] in first
    assert NO_PREVIOUS_SECTION in first
    resume(graph, config, {"decision": "keep"})
    sent = model.received[2]
    second = section_message(sent)
    assert "Build section 2/2" in second
    assert "breakdown, bars 89-96" in second
    assert SECTION_KICK_RULES["none"] in second
    assert "overrides the four-on-the-floor rule" in second
    assert SECTION_ONE in second  # The previous section is the base
    assert sent[-1].content == language_message("en")  # Language stays last


def test_section_message_names_the_style_and_keeps_existing_players() -> None:
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE)])
    start_sections(model)
    message = section_message(model.received[1])
    assert "use style='hypnotic' in search_sounds" in message
    assert (
        "Keep the existing players of the previous section unchanged (especially the kick) unless "
        "this section's layers or kick_rule require a change; only add or remove layers."
    ) in message


def searched_styles(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Replace the sound search; returns the style filter of every search."""
    styles: list[str | None] = []

    def search(query: str, **kwargs: Any) -> list[SoundHit]:
        styles.append(kwargs.get("style"))
        return []

    monkeypatch.setattr(tools.rag_search, "search_sounds", search)
    return styles


def test_search_sounds_in_a_section_uses_the_plan_style(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing, 'techno' or unknown style -> the plan's style; another valid style is kept."""
    styles = searched_styles(monkeypatch)
    model = ScriptedModel(
        responses=[
            two_section_plan(),
            ai(call("search_sounds", query="kick")),
            ai(call("search_sounds", query="kick", style="techno")),
            ai(call("search_sounds", query="kick", style="polka")),
            ai(call("search_sounds", query="kick", style="detroit")),
            submit(SECTION_ONE),
        ]
    )
    _graph, _config, result = start_sections(model)
    assert interrupt_value(result)["code"] == SECTION_ONE
    assert styles == ["hypnotic", "hypnotic", "hypnotic", "detroit"]


def test_search_sounds_in_the_planner_uses_the_requested_style(monkeypatch: pytest.MonkeyPatch) -> None:
    styles = searched_styles(monkeypatch)
    model = ScriptedModel(responses=[ai(call("search_sounds", query="pad", style="techno")), submit_plan()])
    start_arrange(model)
    assert styles == ["hypnotic"]


def test_search_sounds_in_loop_mode_keeps_no_style(monkeypatch: pytest.MonkeyPatch) -> None:
    styles = searched_styles(monkeypatch)
    start(ScriptedModel(responses=[ai(call("search_sounds", query="kick", style="techno")), submit()]))
    assert styles == [None]


def test_search_sounds_schema_has_no_state() -> None:
    model = ScriptedModel()
    build_graph(chat_model=model)
    assert "state" not in model.bound_tool_schemas["search_sounds"]["parameters"]["properties"]


def test_section_message_is_not_stored_and_replaces_memory_context() -> None:
    memory = RecordingMemory()
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE)])
    graph, config, _ = start_sections(model, memory=memory)
    stored = "\n".join(str(m.content) for m in graph.get_state(config).values["messages"])
    assert SECTION_CONTEXT_PREFIX not in stored
    assert "context_messages" not in memory.calls


def test_free_section_message_overrides_four_on_the_floor() -> None:
    plan = plan_args("hypnotic", 3)
    plan["sections"] = [{"name": "main", "bars": 96, "layers": ["kick", "hihat"], "kick_rule": "free"}]
    model = ScriptedModel(responses=[submit_plan(**plan), submit(HALF_TIME_KICK)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    result = resume(graph, config, {"action": "approve"})
    assert SECTION_KICK_RULES["free"] in section_message(model.received[1])
    assert interrupt_value(result)["code"] == HALF_TIME_KICK  # A half-time kick passes validate


def test_no_kick_section_rejects_a_kick_then_accepts_code_without() -> None:
    model = ScriptedModel(
        responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_ONE), submit(SECTION_TWO)]
    )
    graph, config, _ = start_sections(model)
    result = resume(graph, config, {"decision": "keep"})
    assert interrupt_value(result)["code"] == SECTION_TWO
    assert "This section must not contain a kick" in tool_texts(model.received[3])
    assert graph.get_state(config).values["attempts"] == 1


def test_four_on_the_floor_section_repairs_a_half_time_kick() -> None:
    """Step 59: before, the guard rejected the half-time kick and the LLM had to retry. Now the
    kick is repaired to one per beat in four_on_floor sections, without an attempt."""
    model = ScriptedModel(responses=[two_section_plan(), submit(HALF_TIME_KICK), submit(SECTION_ONE)])
    graph, config, result = start_sections(model)
    payload = interrupt_value(result)
    assert payload["code"] == 'k1 >> play("x", dur=1)\nh1 >> play("..-.", dur=1/4)'
    assert payload["kick_rhythm_fix"] is not None
    assert len(model.received) == 2  # Plan and one section proposal: no retry
    assert graph.get_state(config).values["attempts"] == 0


def test_validate_code_tool_uses_the_section_kick_rule() -> None:
    """The LLM passes kick_rule='free' in section 2 ('none'): it is ignored, the state wins."""
    model = ScriptedModel(
        responses=[
            two_section_plan(),
            submit(SECTION_ONE),
            ai(call("validate_code", code=SECTION_ONE, kick_rule="free")),
            submit(SECTION_TWO),
        ]
    )
    graph, config, _ = start_sections(model)
    resume(graph, config, {"decision": "keep"})
    result_text = str([m for m in model.received[3] if isinstance(m, ToolMessage)][-1].content)
    assert result_text.startswith("ERROR [code]")
    assert "This section must not contain a kick" in result_text


def test_validate_code_schema_has_no_kick_rule_or_state() -> None:
    model = ScriptedModel()
    build_graph(chat_model=model)
    parameters = model.bound_tool_schemas["validate_code"]["parameters"]
    assert set(parameters["properties"]) == {"code"}


def test_attempts_are_reset_for_each_section() -> None:
    model = ScriptedModel(
        responses=[two_section_plan(), submit(BAD_CODE), submit(SECTION_ONE), submit(SECTION_TWO)]
    )
    graph, config, _ = start_sections(model)
    assert graph.get_state(config).values["attempts"] == 1
    resume(graph, config, {"decision": "keep"})
    state = graph.get_state(config).values
    assert state["section_index"] == 1
    assert state["attempts"] == 0


def test_section_reject_stays_in_the_same_section() -> None:
    model = ScriptedModel(
        responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_ONE), submit(SECTION_TWO)]
    )
    graph, config, _ = start_sections(model)
    result = resume(graph, config, {"decision": "reject", "comment": "More open hats"})
    assert interrupt_value(result)["type"] == "confirm"
    state = graph.get_state(config).values
    assert state["section_index"] == 0
    assert state["section_codes"] == []
    retry = model.received[2]
    assert "Build section 1/2" in section_message(retry)
    assert any(isinstance(m, HumanMessage) and m.content == "More open hats" for m in retry)
    result = resume(graph, config, {"decision": "keep"})
    assert interrupt_value(result)["code"] == SECTION_TWO


def test_arrangement_skips_duplicate_check_and_memory_writes() -> None:
    memory = RecordingMemory()  # Reports every code as a recent duplicate
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_TWO)])
    graph, config, result = start_sections(model, memory=memory)
    assert interrupt_value(result)["code"] == SECTION_ONE  # Not rejected as a duplicate
    resume(graph, config, {"decision": "keep"})
    resume(graph, config, {"decision": "keep"})
    assert graph.get_state(config).values["status"] == ARRANGEMENT_DONE
    # Only the opening of section 1 touches the memory (Decision 36 C); no duplicate check,
    # no recent proposals, no memory context
    assert memory.calls == ["recent_openings", "recent_openings", "record_opening"]


def test_keep_hook_is_not_called_in_arrangement_mode() -> None:
    kept: list[str] = []
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_TWO)])
    graph, config, _ = start_sections(model, keep_loop=lambda state, thread_id: kept.append(state["code"]))
    resume(graph, config, {"decision": "keep"})
    assert kept == []


def test_loop_mode_still_uses_the_duplicate_check_and_memory() -> None:
    memory = RecordingMemory()
    model = ScriptedModel(responses=[submit() for _ in range(MAX_ATTEMPTS)])
    start(model, memory=memory)
    assert "is_recent_duplicate" in memory.calls
    assert "context_messages" in memory.calls


def test_section_variations_follow_the_kick_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    rules: list[str] = []

    def pick(rng: Any = None, kick_rule: str = "four_on_floor", **kwargs: Any) -> list[str]:
        rules.append(kick_rule)
        return [f"directive for {kick_rule}"]

    monkeypatch.setattr(variation, "pick_variations", pick)
    model = ScriptedModel(responses=[two_section_plan(), submit(SECTION_ONE), submit(SECTION_TWO)])
    graph, config, _ = start_sections(model)
    resume(graph, config, {"decision": "keep"})
    assert rules == ["four_on_floor", "none"]
    assert "directive for none" in text_of(model.received[2])


# ---------------------------------------------------------------- arrangement: kick continuity, comments, next_idea

KICK_LINE = 'k1 >> play("x...x...x...x...", dur=1/4)'
BUILD_CODE = KICK_LINE + '\nh1 >> play("..-.", dur=1/4)'
MAIN_SAME_KICK = KICK_LINE + '\nh1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
MAIN_REFORMATTED_KICK = "k1 >> play('x...x...x...x...',  dur=1 / 4)\nh1 >> play(\"..-.\", dur=1/4)\nb1 >> bass([0, 3])"
MAIN_CHANGED_KICK = 'k1 >> play("X...X...X...X...", dur=1/4)\nh1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'


def build_main_plan() -> AIMessage:
    """Two sections that both keep a four-on-the-floor kick (98 bars = 3 minutes at 130 BPM)."""
    return submit_plan(
        style="hypnotic",
        bpm=130,
        minutes=3,
        explanation="Build, then main.",
        sections=[
            {"name": "build", "bars": 32, "layers": ["kick", "hihat"]},
            {"name": "main", "bars": 64, "layers": ["kick", "hihat", "bass"]},
        ],
    )


def section_submit(code: str) -> AIMessage:
    """submit_code without next_idea, as allowed in arrangement mode."""
    return ai(call("submit_code", code=code, explanation="Section done."))


def start_build_main(model: ScriptedModel) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Approve build_main_plan() and keep the build section: returns the main section result."""
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    resume(graph, config, {"action": "approve"})
    return graph, config, resume(graph, config, {"decision": "keep"})


def test_changed_kick_in_the_next_section_is_restored_from_the_previous_section() -> None:
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_CHANGED_KICK)])
    graph, config, result = start_build_main(model)
    payload = interrupt_value(result)
    assert payload["code"] == MAIN_SAME_KICK  # Same place, previous kick line
    assert payload["explanation"] == f"Section done. {KICK_RESTORED_TEXT}"
    state = graph.get_state(config).values
    assert state["attempts"] == 0  # The repair is no attempt
    assert state["kick_restored"] is True
    assert len(model.received) == 3  # No retry round for the LLM
    assert KICK_RESTORED_NOTE in tool_texts(graph.get_state(config).values["messages"])
    assert "Keep the kick line identical" not in tool_texts(graph.get_state(config).values["messages"])


def test_dropped_kick_in_the_next_section_is_inserted_at_the_top() -> None:
    no_kick = 'h1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(no_kick)])
    graph, config, result = start_build_main(model)
    assert interrupt_value(result)["code"] == f"{KICK_LINE}\n{no_kick}"
    assert graph.get_state(config).values["attempts"] == 0


def test_stopped_kick_in_the_next_section_is_restored() -> None:
    stopped = 'k1.stop()\nh1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(stopped)])
    _graph, _config, result = start_build_main(model)
    assert interrupt_value(result)["code"] == f'{KICK_LINE}\nh1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'


def test_restored_kick_code_with_dangerous_content_is_still_blocked() -> None:
    dangerous = 'k1 >> play("V...V...V...V...", dur=1/4)\nimport os'
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(dangerous), section_submit(MAIN_SAME_KICK)]
    )
    graph, config, result = start_build_main(model)
    assert interrupt_value(result)["code"] == MAIN_SAME_KICK
    feedback = tool_texts(model.received[3])
    assert "Imports are not allowed" in feedback
    assert graph.get_state(config).values["attempts"] == 1  # A blocked submission still counts


@pytest.mark.parametrize("main_code", [MAIN_SAME_KICK, MAIN_REFORMATTED_KICK])
def test_identical_kick_line_passes_ast_normalized(main_code: str) -> None:
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(main_code)])
    graph, config, result = start_build_main(model)
    assert interrupt_value(result)["code"] == main_code  # Not rewritten
    assert interrupt_value(result)["explanation"] == "Section done."
    state = graph.get_state(config).values
    assert state["attempts"] == 0
    assert state["kick_restored"] is False


def test_first_section_may_choose_any_kick() -> None:
    # Section 1 is "build" (kick + hihat): a different kick, but no bass player
    build_other_kick = 'k1 >> play("X...X...X...X...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
    model = ScriptedModel(responses=[build_main_plan(), section_submit(build_other_kick)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    result = resume(graph, config, {"action": "approve"})
    assert interrupt_value(result)["code"] == build_other_kick


@pytest.mark.parametrize("comment", ["make the kick harder please", "Die Bassdrum soll härter sein", "more bd"])
def test_comment_about_the_kick_allows_a_kick_change(comment: str) -> None:
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_SAME_KICK), section_submit(MAIN_CHANGED_KICK)]
    )
    graph, config, _ = start_build_main(model)
    result = resume(graph, config, {"decision": "reject", "comment": comment})
    assert interrupt_value(result)["code"] == MAIN_CHANGED_KICK  # No repair
    state = graph.get_state(config).values
    assert state["section_comments"] == [comment]
    assert state["attempts"] == 0
    assert state["kick_restored"] is False


def test_comment_without_the_kick_keeps_the_kick_by_repair() -> None:
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_SAME_KICK), section_submit(MAIN_CHANGED_KICK)]
    )
    graph, config, _ = start_build_main(model)
    result = resume(graph, config, {"decision": "reject", "comment": "louder hats"})
    assert interrupt_value(result)["code"] == MAIN_SAME_KICK
    assert graph.get_state(config).values["attempts"] == 0


def test_section_comments_are_cleared_for_the_next_section() -> None:
    # Reject in section 1 ("build": kick + hihat): the new proposal is a build code too
    harder_build = 'k1 >> play("X...X...X...X...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(harder_build), section_submit(MAIN_SAME_KICK)]
    )
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    resume(graph, config, {"action": "approve"})
    resume(graph, config, {"decision": "reject", "comment": "make the kick harder please"})
    assert graph.get_state(config).values["section_comments"] == ["make the kick harder please"]
    resume(graph, config, {"decision": "keep"})
    assert graph.get_state(config).values["section_comments"] == []


def test_section_message_lists_all_comments_with_their_rules() -> None:
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_SAME_KICK), section_submit(MAIN_SAME_KICK)]
    )
    graph, config, _ = start_build_main(model)
    assert NO_SECTION_COMMENT in section_message(model.received[2])
    resume(graph, config, {"decision": "reject", "comment": "add a pad"})
    message = section_message(model.received[3])
    assert f"{SECTION_COMMENTS_HEADER}\n1. add a pad" in message
    assert "Fulfil all of these wishes at the same time" in message
    assert "if two comments contradict each other, the newer one wins" in message
    assert (
        "The user's latest comment has priority over the plan's layers for this section (e.g. remove "
        "the kick, add a layer). The kick_rule still applies: a 'none' section must never get a kick."
    ) in message
    assert "refers to a layer this section does not have, say so explicitly in the explanation" in message
    assert "answer it with reply_only and do not change the code" in message


def test_question_in_a_section_gets_a_reply_and_keeps_the_proposal() -> None:
    model = ScriptedModel(
        responses=[
            build_main_plan(),
            section_submit(BUILD_CODE),
            section_submit(MAIN_SAME_KICK),
            reply_only("The bass clashes with the hats."),
        ]
    )
    graph, config, _ = start_build_main(model)
    result = resume(graph, config, {"decision": "reject", "comment": "what is wrong?"})
    payload = interrupt_value(result)
    assert payload["type"] == "confirm"  # Back to keep / reject for the same proposal
    assert payload["code"] == MAIN_SAME_KICK
    assert payload["played"] is False
    state = graph.get_state(config).values
    assert state["reply"] == "The bass clashes with the hats."
    assert state["section_index"] == 1
    assert state["code"] == MAIN_SAME_KICK
    result = resume(graph, config, {"decision": "keep"})  # Keep still works after the reply
    assert "__interrupt__" not in result
    assert graph.get_state(config).values["section_codes"] == [BUILD_CODE, MAIN_SAME_KICK]


def test_reply_before_a_section_proposal_waits_for_feedback() -> None:
    model = ScriptedModel(responses=[build_main_plan(), reply_only("Which sound do you want?"), section_submit(BUILD_CODE)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    result = resume(graph, config, {"action": "approve"})
    assert interrupt_value(result)["type"] == "feedback"
    result = resume(graph, config, {"feedback": "a dark rolling kick"})
    assert interrupt_value(result)["code"] == BUILD_CODE
    assert graph.get_state(config).values["section_index"] == 0


def test_section_submit_without_next_idea_is_accepted() -> None:
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    result = resume(graph, config, {"action": "approve"})
    assert interrupt_value(result)["code"] == BUILD_CODE
    assert interrupt_value(result)["next_idea"] == ""
    assert "Field required" not in tool_texts(model.received[-1])
    assert graph.get_state(config).values["attempts"] == 0


def test_short_comment_keeps_the_english_reply_language() -> None:
    """Regression from the CLI test: a short comment after an English history stays English."""
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_SAME_KICK), section_submit(MAIN_SAME_KICK)]
    )
    graph, config, _ = start_build_main(model)
    assert graph.get_state(config).values["reply_language"] == "en"
    resume(graph, config, {"decision": "reject", "comment": "bass synth arpeggio up"})
    assert graph.get_state(config).values["reply_language"] == "en"
    assert model.received[-1][-1].content == language_message("en")


def test_arrangement_without_request_text_starts_in_english() -> None:
    assert initial_arrange_state("hypnotic", 3)["reply_language"] == "en"
    assert initial_arrange_state("hypnotic", 3, user_message="   ")["reply_language"] == "en"


# ---------------------------------------------------------------- arrangement: done and empty reject comments


def test_done_in_section_feedback_is_a_comment_not_the_end() -> None:
    model = ScriptedModel(responses=[build_main_plan(), reply_only("Which kick do you want?"), section_submit(BUILD_CODE)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    assert interrupt_value(resume(graph, config, {"action": "approve"}))["type"] == "feedback"
    result = resume(graph, config, {"done": True})
    assert interrupt_value(result)["code"] == BUILD_CODE  # The arrangement goes on
    state = graph.get_state(config).values
    assert state["status"] != "done"
    assert state["section_comments"] == ["done"]
    assert any(isinstance(m, HumanMessage) and m.content == "done" for m in model.received[-1])


def test_done_in_loop_feedback_still_ends_the_session(fake_runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)
    assert interrupt_value(resume(graph, config, {"decision": "copy"}))["type"] == "feedback"
    result = resume(graph, config, {"done": True})
    assert "__interrupt__" not in result
    assert graph.get_state(config).values["status"] == "done"


def test_reject_without_comment_keeps_the_section_comments() -> None:
    """The kick comment stays in the list, so the kick change stays allowed after a bare reject."""
    other_change = MAIN_CHANGED_KICK.replace("bass([0, 3]", "bass([0, 5]")
    model = ScriptedModel(
        responses=[
            build_main_plan(),
            section_submit(BUILD_CODE),
            section_submit(MAIN_SAME_KICK),
            section_submit(MAIN_CHANGED_KICK),  # Allowed: the comment asks for a kick change
            section_submit(other_change),  # Still allowed after a reject without comment
        ]
    )
    graph, config, _ = start_build_main(model)
    result = resume(graph, config, {"decision": "reject", "comment": "make the kick harder please"})
    assert interrupt_value(result)["code"] == MAIN_CHANGED_KICK
    result = resume(graph, config, {"decision": "reject"})
    state = graph.get_state(config).values
    assert state["section_comments"] == ["make the kick harder please"]
    assert interrupt_value(result)["code"] == other_change
    assert state["kick_restored"] is False


# ---------------------------------------------------------------- arrangement: collected section comments


def test_two_section_comments_are_both_kept_and_sent() -> None:
    """CLI test 3: the hi-hat wish must survive the later kick wish."""
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_SAME_KICK), section_submit(MAIN_SAME_KICK), section_submit(MAIN_SAME_KICK)]
    )
    graph, config, _ = start_build_main(model)
    first, second = "please remove the hi-hat in this section", "make the kick softer and a bit deeper please"
    resume(graph, config, {"decision": "reject", "comment": first})
    resume(graph, config, {"decision": "reject", "comment": second})
    assert graph.get_state(config).values["section_comments"] == [first, second]
    message = section_message(model.received[-1])
    assert f"1. {first}\n2. {second}" in message


def test_section_comments_of_reads_an_old_single_comment() -> None:
    assert section_comments_of({"section_comment": "louder hats"}) == ["louder hats"]  # type: ignore[typeddict-item]
    assert section_comments_of({"section_comment": None}) == []  # type: ignore[typeddict-item]
    assert section_comments_of({}) == []  # type: ignore[typeddict-item]
    assert section_comments_of({"section_comments": ["a"], "section_comment": "old"}) == ["a"]  # type: ignore[typeddict-item]
    assert with_section_comment({"section_comment": "a"}, "b") == {"section_comments": ["a", "b"]}  # type: ignore[typeddict-item]


def test_old_checkpoint_with_section_comment_still_runs() -> None:
    """A state from before the comment list (only section_comment, no section_comments) loads and
    runs; its comment is read as the first item of the list."""
    old_state = {k: v for k, v in initial_arrange_state("hypnotic", 3).items() if k != "section_comments"}
    old_state["section_comment"] = "make the kick harder please"
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_CHANGED_KICK)]
    )
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(old_state, config)
    assert "section_comments" not in graph.get_state(config).values
    assert section_comments_of(graph.get_state(config).values) == ["make the kick harder please"]
    resume(graph, config, {"action": "approve"})  # next_section clears both fields
    result = resume(graph, config, {"decision": "keep"})
    assert interrupt_value(result)["code"] == MAIN_SAME_KICK  # Old comment cleared: kick repaired
    values = graph.get_state(config).values
    assert values["section_comments"] == []
    assert values.get("section_comment") is None


# ---------------------------------------------------------------- arrangement: failed section


BLOCKED_SECTION = 'k1 >> play("x...x...x...x...", dur=1/4)\nimport os'


def fail_first_section(*responses: AIMessage) -> tuple[Any, dict[str, Any], dict[str, Any], ScriptedModel]:
    """Section 1 is blocked MAX_ATTEMPTS times; returns graph, config, result and the model."""
    blocked = [section_submit(BLOCKED_SECTION) for _ in range(MAX_ATTEMPTS)]
    model = ScriptedModel(responses=[build_main_plan(), *blocked, *responses])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    return graph, config, resume(graph, config, {"action": "approve"}), model


def test_failed_section_keeps_the_arrangement_active() -> None:
    graph, config, result, _ = fail_first_section()
    payload = interrupt_value(result)
    assert payload["type"] == SECTION_FAILED
    assert payload["section"] == 1
    assert "Imports are not allowed" in payload["error"]
    snapshot = graph.get_state(config)
    assert snapshot.next == ("section_failed",)  # Paused, not ended
    assert snapshot.values["status"] == SECTION_FAILED
    assert "Imports are not allowed" in snapshot.values["last_error"]
    assert snapshot.values["attempts"] == MAX_ATTEMPTS


def test_retry_after_a_failed_section_resets_the_attempts() -> None:
    graph, config, _, model = fail_first_section(section_submit(BUILD_CODE))
    result = resume(graph, config, {"action": "retry", "comment": "keep it simple"})
    assert interrupt_value(result)["code"] == BUILD_CODE
    state = graph.get_state(config).values
    assert state["attempts"] == 0
    assert state["status"] == "awaiting_confirmation"
    assert state["section_index"] == 0  # Same section
    assert state["section_comments"] == ["keep it simple"]
    assert any(isinstance(m, HumanMessage) and m.content == "keep it simple" for m in model.received[-1])


def test_retry_without_comment_uses_the_default_text() -> None:
    graph, config, _, model = fail_first_section(section_submit(BUILD_CODE))
    result = resume(graph, config, {"action": "retry"})
    assert interrupt_value(result)["code"] == BUILD_CODE
    assert graph.get_state(config).values["section_comments"] == []
    assert any(
        isinstance(m, HumanMessage) and m.content == SECTION_RETRY_WITHOUT_COMMENT for m in model.received[-1]
    )


def test_failed_section_can_fail_again_and_be_retried() -> None:
    blocked_again = [section_submit(BLOCKED_SECTION) for _ in range(MAX_ATTEMPTS)]
    graph, config, _, _ = fail_first_section(*blocked_again, section_submit(BUILD_CODE))
    result = resume(graph, config, {"action": "retry"})
    assert interrupt_value(result)["type"] == SECTION_FAILED
    result = resume(graph, config, {"action": "retry"})
    assert interrupt_value(result)["code"] == BUILD_CODE


def test_invalid_section_action_is_an_error() -> None:
    graph, config, _, _ = fail_first_section()
    with pytest.raises(ValueError, match="Invalid section action"):
        resume(graph, config, {"action": "skip"})


# ---------------------------------------------------------------- Decision 36: kick after the breakdown

BREAKDOWN_KICK = 'k1 >> play("x...x...x...x...", dur=1/4, lpf=900)'
GROOVE_CODE = BREAKDOWN_KICK + '\nh1 >> play("..-.", dur=1/4)'
BREAKDOWN_CODE = 'k1.stop()\nh1 >> play("-.-.", dur=1/4)'
AFTER_BREAKDOWN_NEW_KICK = 'k1 >> play("V...V...V...V...", dur=1/4)\nh1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'


def groove_break_groove_plan() -> AIMessage:
    """main (kick) - breakdown (no kick) - main (kick, bass): 96 bars = 3 min at 130 BPM."""
    return submit_plan(
        style="hypnotic",
        bpm=130,
        minutes=3,
        explanation="Groove, break, groove.",
        sections=[
            {"name": "main", "bars": 48, "layers": ["kick", "hihat"]},
            {"name": "breakdown", "bars": 16, "layers": ["hihat"], "kick_rule": "none"},
            {"name": "main", "bars": 32, "layers": ["kick", "hihat", "bass"]},
        ],
    )


def run_to_section_three(*section_three: AIMessage) -> tuple[Any, dict[str, Any], dict[str, Any], ScriptedModel]:
    model = ScriptedModel(
        responses=[groove_break_groove_plan(), section_submit(GROOVE_CODE), section_submit(BREAKDOWN_CODE), *section_three]
    )
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    resume(graph, config, {"action": "approve"})
    resume(graph, config, {"decision": "keep"})
    return graph, config, resume(graph, config, {"decision": "keep"}), model


def test_kick_after_the_breakdown_is_the_kick_before_it() -> None:
    graph, config, result, _ = run_to_section_three(section_submit(AFTER_BREAKDOWN_NEW_KICK))
    code = interrupt_value(result)["code"]
    assert code.splitlines()[0] == BREAKDOWN_KICK  # From section 1, not the breakdown
    assert graph.get_state(config).values["kick_restored"] is True


def test_kick_after_the_breakdown_may_change_when_a_comment_asks() -> None:
    graph, config, _, _ = run_to_section_three(
        section_submit(AFTER_BREAKDOWN_NEW_KICK.replace("V...", "x...")), section_submit(AFTER_BREAKDOWN_NEW_KICK)
    )
    result = resume(graph, config, {"decision": "reject", "comment": "a harder kick after the break"})
    assert interrupt_value(result)["code"] == AFTER_BREAKDOWN_NEW_KICK


# ---------------------------------------------------------------- Decision 36: explanation after a kick repair


@pytest.mark.parametrize(
    ("explanation", "expected"),
    [
        ("I made the kick harder. Added a rolling bass.", f"Added a rolling bass. {KICK_RESTORED_TEXT}"),
        ("Changed k1 to a V sample. The bass rolls.", f"The bass rolls. {KICK_RESTORED_TEXT}"),
        ("New bass drum sound.", KICK_RESTORED_TEXT),
        ("", KICK_RESTORED_TEXT),
    ],
)
def test_kick_sentences_are_dropped_from_the_explanation(explanation: str, expected: str) -> None:
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), ai(call("submit_code", code=MAIN_CHANGED_KICK, explanation=explanation))]
    )
    _graph, _config, result = start_build_main(model)
    assert interrupt_value(result)["explanation"] == expected


# ---------------------------------------------------------------- Decision 36: plan layers


def test_missing_plan_layer_is_a_retry() -> None:
    kick_and_hats = KICK_LINE + '\nh1 >> play("..-.", dur=1/4)'  # Main also plans a bass
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(kick_and_hats), section_submit(MAIN_SAME_KICK)]
    )
    graph, config, result = start_build_main(model)
    assert interrupt_value(result)["code"] == MAIN_SAME_KICK
    assert "Section plan requires layer 'bass' (player b1) but it is missing." in tool_texts(model.received[3])
    assert graph.get_state(config).values["attempts"] == 1


def test_comment_allows_leaving_out_a_plan_layer() -> None:
    kick_and_hats = KICK_LINE + '\nh1 >> play("..-.", dur=1/4)'
    model = ScriptedModel(
        responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_SAME_KICK), section_submit(kick_and_hats)]
    )
    graph, config, _ = start_build_main(model)
    result = resume(graph, config, {"decision": "reject", "comment": "no bass in this part please"})
    assert interrupt_value(result)["code"] == kick_and_hats
    assert graph.get_state(config).values["attempts"] == 0


def test_unplanned_layer_is_a_retry() -> None:
    with_synth = BUILD_CODE + "\ns1 >> pluck([0, 2], dur=1/2)"  # Build plans kick + hihat only
    model = ScriptedModel(responses=[build_main_plan(), section_submit(with_synth), section_submit(BUILD_CODE)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    result = resume(graph, config, {"action": "approve"})
    assert interrupt_value(result)["code"] == BUILD_CODE
    assert "Layer 'synth' (player s1) is not in this section's plan" in tool_texts(model.received[2])


def test_comment_allows_an_unplanned_layer() -> None:
    with_synth = BUILD_CODE + "\ns1 >> pluck([0, 2], dur=1/2)"
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(with_synth)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    resume(graph, config, {"action": "approve"})
    result = resume(graph, config, {"decision": "reject", "comment": "add a little synth lead"})
    assert interrupt_value(result)["code"] == with_synth


def test_stop_lines_of_unplanned_layers_are_allowed() -> None:
    with_stop = BUILD_CODE + "\nb1.stop()\ns1.stop()"
    model = ScriptedModel(responses=[build_main_plan(), section_submit(with_stop)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    result = resume(graph, config, {"action": "approve"})
    assert interrupt_value(result)["code"] == with_stop


def test_loop_mode_has_no_layer_check() -> None:
    model = ScriptedModel(responses=[submit(GOOD_CODE + "\ns1 >> pluck([0, 2], dur=1/2)")])
    _graph, _config, result = start(model)
    assert interrupt_value(result)["type"] == "confirm"


def test_section_message_names_the_player_of_each_layer() -> None:
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    resume(graph, config, {"action": "approve"})
    assert "Layers in this section: kick (k1), hihat (h1)." in section_message(model.received[1])


# ---------------------------------------------------------------- Decision 36: SuperCollider server down


def test_server_down_sends_nothing_and_uses_no_attempt(fake_runner: FakeRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.music import sc_server

    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: False)
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    resume(graph, config, {"action": "approve"})
    result = resume(graph, config, {"decision": "play"})
    payload = interrupt_value(result)
    assert payload["code"] == BUILD_CODE  # Same proposal
    assert payload["play_error"] == f"ERROR: {sc_server.SERVER_NOT_RUNNING}"
    assert payload["played"] is False
    assert fake_runner.sent == []
    assert fake_runner.started == 0
    assert len(model.received) == 2  # Not sent to the LLM
    assert graph.get_state(config).values["attempts"] == 0

    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: True)
    result = resume(graph, config, {"decision": "play"})  # SuperCollider started: works now
    assert interrupt_value(result)["played"] is True
    assert "play_error" not in interrupt_value(result)
    assert fake_runner.sent == [PLAN_TEMPO, BUILD_CODE]  # Step 58: only now, with the server up, tempo then code


def test_server_down_in_loop_mode_keeps_the_proposal(fake_runner: FakeRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.music import sc_server

    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: False)
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = start(model)
    result = resume(graph, config, {"decision": "play"})
    assert interrupt_value(result)["type"] == "confirm"
    assert sc_server.SERVER_NOT_RUNNING in interrupt_value(result)["play_error"]
    assert fake_runner.sent == []
    assert graph.get_state(config).values["attempts"] == 0


# ---------------------------------------------------------------- Decision 36: variation from the first proposal


def test_first_loop_proposal_varies_the_kick_until_the_first_keep(
    fake_runner: FakeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(variation, "variation_rng", variation.variation_rng)  # Restored afterwards
    variation.set_seed(3)
    state = initial_state("Make a hypnotic techno loop")
    assert state["variations"][0] in variation.KICK_DIRECTIVES
    variation.set_seed(3)
    assert initial_state("Make a hypnotic techno loop")["variations"] == state["variations"]  # Seeded

    # The reject comment targets the kick (modification policy, Step 44), so the answer changes only the kick
    other_kick = 'k1 >> play("X...X...X...X...", dur=1/4)'
    model = ScriptedModel(responses=[submit(), submit(other_kick), submit(other_kick + "\nh1 >> play('-')")])
    graph, config, _ = start(model)
    resume(graph, config, {"decision": "reject", "comment": "other kick"})
    assert graph.get_state(config).values["variations"][0] in variation.KICK_DIRECTIVES  # Not kept yet
    resume(graph, config, {"decision": "keep"})
    resume(graph, config, {"feedback": "Add hats please"})
    later = graph.get_state(config).values["variations"]
    assert graph.get_state(config).values["kick_fixed"] is True
    assert not any(d in variation.KICK_DIRECTIVES for d in later)


def test_section_one_varies_the_kick_and_later_sections_keep_it(monkeypatch: pytest.MonkeyPatch) -> None:
    picks: list[dict[str, Any]] = []

    def pick(rng: Any = None, kick_rule: str = "four_on_floor", **kwargs: Any) -> list[str]:
        picks.append({"kick_rule": kick_rule, **kwargs})
        return ["directive"]

    monkeypatch.setattr(variation, "pick_variations", pick)
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_SAME_KICK)])
    start_build_main(model)
    assert picks[0] == {"kick_rule": "four_on_floor", "opening": True, "kick_fixed": False}
    assert picks[1] == {"kick_rule": "four_on_floor", "opening": False, "kick_fixed": True}


# ---------------------------------------------------------------- Decision 36: recent openings


class OpeningsMemory(RecordingMemory):
    """Memory double with stored openings and no duplicate check."""

    def __init__(self, openings: list[dict[str, Any]] | None = None) -> None:
        super().__init__()
        self.openings = list(openings or [])
        self.recorded: list[tuple[str, str | None]] = []
        self.styles: list[str | None] = []

    def is_recent_duplicate(self, code: str) -> bool:
        return False

    def recent_openings(self, style: str | None) -> list[dict[str, Any]]:
        self.styles.append(style)
        return list(self.openings)

    def record_opening(self, code: str, style: str | None) -> None:
        self.recorded.append((code, style))


def test_first_loop_proposal_is_stored_as_opening() -> None:
    memory = OpeningsMemory()
    model = ScriptedModel(responses=[submit(), submit(SECOND_CODE)])
    graph, config, _ = start(model, memory=memory)
    assert memory.recorded == [(GOOD_CODE, "raw")]  # Style from "Make a raw techno kick"
    assert graph.get_state(config).values["opening_done"] is True
    resume(graph, config, {"decision": "reject", "comment": "other"})
    assert len(memory.recorded) == 1  # Only the first proposal is an opening


def test_opening_gets_the_recent_openings_of_its_style() -> None:
    memory = OpeningsMemory([{"style": "acid", "code": SECOND_CODE}])
    model = ScriptedModel(responses=[submit()])
    graph = build_graph(chat_model=model, memory=memory)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_state("Make an acid techno loop"), config)
    assert memory.styles[0] == "acid"
    texts = text_of(model.received[0])
    assert "Recent openings in this style" in texts
    assert SECOND_CODE in texts


def test_too_similar_opening_gets_exactly_one_retry() -> None:
    memory = OpeningsMemory([{"style": "hypnotic", "code": GOOD_CODE + "  # old"}])
    model = ScriptedModel(responses=[submit(), submit()])
    graph = build_graph(chat_model=model, memory=memory)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    result = graph.invoke(initial_state("Make a hypnotic techno loop"), config)
    assert interrupt_value(result)["code"] == GOOD_CODE  # Accepted after the one retry
    assert "too similar to a recent loop" in tool_texts(model.received[1])
    state = graph.get_state(config).values
    assert state["opening_retried"] is True
    assert state["attempts"] == 1
    assert len(model.received) == 2


def test_later_proposals_have_no_openings_check() -> None:
    memory = OpeningsMemory([{"style": "hypnotic", "code": SECOND_CODE}])
    model = ScriptedModel(responses=[submit(), submit(SECOND_CODE)])
    graph, config, _ = start(model, memory=memory)
    result = resume(graph, config, {"decision": "reject"})
    assert interrupt_value(result)["code"] == SECOND_CODE
    assert "Recent openings" not in text_of(model.received[1])


def test_arrangement_openings_only_for_section_one() -> None:
    memory = OpeningsMemory([{"style": "hypnotic", "code": "h1 >> play('-')"}])
    model = ScriptedModel(responses=[build_main_plan(), section_submit(BUILD_CODE), section_submit(MAIN_SAME_KICK)])
    graph = build_graph(chat_model=model, memory=memory)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    resume(graph, config, {"action": "approve"})
    resume(graph, config, {"decision": "keep"})
    assert "Recent openings" in text_of(model.received[1])  # Section 1
    assert "Recent openings" not in text_of(model.received[2])  # Section 2: Decision 31
    assert memory.recorded == [(BUILD_CODE, "hypnotic")]
    assert "context_messages" not in memory.calls


# ---------------------------------------------------------------- Step 49: invalid graph tool arguments


def test_missing_next_idea_error_names_every_required_argument() -> None:
    invalid = ai(call("submit_code", code=GOOD_CODE, explanation="Kick"))
    model = ScriptedModel(responses=[invalid, submit()])
    graph, config, result = start(model)
    assert interrupt_value(result)["type"] == "confirm"
    error = [m for m in model.received[1] if isinstance(m, ToolMessage)][-1]
    text = str(error.content)
    assert text.startswith("ERROR: next_idea: Field required")
    assert "Call submit_code again with ALL required arguments" in text
    assert all(f"{name} (" in text for name in ("code", "explanation", "next_idea"))
    assert graph.get_state(config).values["attempts"] == 1


@pytest.mark.parametrize("bad_args", [{}, {"message": "   "}, {"message": 42}])
def test_invalid_reply_only_goes_back_to_the_llm(bad_args: dict[str, Any]) -> None:
    model = ScriptedModel(responses=[ai(call("reply_only", **bad_args)), reply_only("Hi! Shall we add a bass?")])
    graph, config, result = start(model)

    assert interrupt_value(result) == {"type": "feedback"}
    state = graph.get_state(config).values
    assert state["reply"] == "Hi! Shall we add a bass?"  # Never an empty reply
    assert state["attempts"] == 1
    error = [m for m in model.received[1] if isinstance(m, ToolMessage)][-1]
    assert str(error.content).startswith("ERROR:")
    assert "Call reply_only again with ALL required arguments" in str(error.content)
    assert "message (" in str(error.content)  # The required argument is named with its description


def test_invalid_reply_only_fails_after_max_attempts_without_a_crash() -> None:
    model = ScriptedModel(responses=[ai(call("reply_only")) for _ in range(MAX_ATTEMPTS)])
    graph, config, result = start(model)
    assert "__interrupt__" not in result
    state = graph.get_state(config).values
    assert state["status"] == "failed"
    assert "reply_only" in state["last_error"]
    assert len(model.received) == MAX_ATTEMPTS


def test_invalid_submit_plan_goes_back_to_the_planner() -> None:
    broken = plan_args()
    del broken["sections"]
    model = ScriptedModel(responses=[submit_plan(**broken), submit_plan()])
    graph, config, result = start_arrange(model)
    assert interrupt_value(result)["type"] == "plan"
    assert graph.get_state(config).values["plan_attempts"] == 1
    feedback = tool_texts(model.received[1])
    assert "sections" in feedback
    assert "Call submit_plan again with ALL required arguments" in feedback


def test_invalid_section_submit_goes_back_to_the_agent() -> None:
    model = ScriptedModel(responses=[build_main_plan(), ai(call("submit_code", explanation="Section done.")), section_submit(BUILD_CODE)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"t{next(_ids)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    result = resume(graph, config, {"action": "approve"})
    assert interrupt_value(result)["code"] == BUILD_CODE
    assert graph.get_state(config).values["attempts"] == 1
    assert "Call submit_code again with ALL required arguments" in tool_texts(model.received[-1])


# ---------------------------------------------------------------- Step 73: bars per section


def test_planner_must_keep_the_block_size() -> None:
    """24/56/40 bars in a 16-bar request go back to the planner; the second plan in blocks passes."""
    odd = plan_args(sections=[
        {"name": "intro", "bars": 24, "layers": ["hihat"], "kick_rule": "none"},
        {"name": "main", "bars": 112, "layers": ["kick", "bass"], "kick_rule": "four_on_floor"},
        {"name": "outro", "bars": 56, "layers": ["hihat"], "kick_rule": "none"},
    ])  # 192 bars: the length is right, only the block size is not
    model = ScriptedModel(responses=[submit_plan(**odd), submit_plan()])
    graph, config, result = start_arrange(model, block_bars=16)
    payload = interrupt_value(result)
    assert payload["type"] == "plan"
    assert all(section["bars"] % 16 == 0 for section in payload["plan"]["sections"])
    feedback = text_of(model.received[1])
    assert "Section 1 (intro) has 24 bars" in feedback and "multiple of 16" in feedback
    assert graph.get_state(config).values["plan_attempts"] == 1


def test_plan_payload_has_the_block_size_and_the_requested_length() -> None:
    model = ScriptedModel(responses=[submit_plan(**plan_args(minutes=6))])
    _, _, result = start_arrange(model, minutes=6, block_bars=16)
    payload = interrupt_value(result)
    assert payload["block_bars"] == 16
    assert payload["requested_minutes"] == 6
