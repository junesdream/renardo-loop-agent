"""Tests for the Language setting (Step 74): a fixed language replaces the detected one in the
agent's and the planner's language message; "auto" keeps the detection; starter prompts follow
the setting; the setting is a session setting (defaults, validation)."""

from __future__ import annotations

from typing import Any

import pytest
from helpers import GOOD_CODE, ScriptedModel, ai, call, submit
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from renardo_loop_agent.agent import genres
from renardo_loop_agent.agent.graph import build_graph
from renardo_loop_agent.agent.language import (
    AUTO_LANGUAGE,
    LANGUAGE_SETTINGS,
    reply_language,
    setting_label,
)
from renardo_loop_agent.agent.nodes.common import build_context
from renardo_loop_agent.agent.nodes.loop import language_message, make_agent
from renardo_loop_agent.agent.nodes.planner import plan_language_message
from renardo_loop_agent.agent.state import initial_arrange_state
from renardo_loop_agent.api.schemas.sessions import SessionSettingsIn
from renardo_loop_agent.core.ui_defaults import (
    default_session_settings,
    loop_starter_prompt,
)
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory.openings import request_style
from renardo_loop_agent.music import tempo
from renardo_loop_agent.music.arrangement import template_plan


def no_memory() -> memory_context.LongTermMemory:
    return memory_context.LongTermMemory(enabled=False)


# ---------------------------------------------------------------- the setting


def test_choices_are_auto_english_german() -> None:
    assert LANGUAGE_SETTINGS == ("auto", "en", "de")
    assert [setting_label(code) for code in LANGUAGE_SETTINGS] == ["Auto", "English", "Deutsch"]


@pytest.mark.parametrize(
    ("setting", "detected", "expected"),
    [("de", "en", "de"), ("en", "ko", "en"), ("auto", "ko", "ko"), (None, "it", "it"), ("auto", None, "en"),
     ("xx", "de", "de")],
)
def test_a_fixed_language_wins_over_the_detected_one(setting: str | None, detected: str | None, expected: str) -> None:
    assert reply_language(setting, detected) == expected


def test_an_unknown_setting_is_refused_when_the_graph_is_built() -> None:
    with pytest.raises(ValueError, match="language setting"):
        build_context(chat_model=ScriptedModel(), memory=no_memory(), language="fr")


def test_the_setting_is_a_session_setting_with_auto_as_default() -> None:
    assert default_session_settings()["language"] == AUTO_LANGUAGE
    assert SessionSettingsIn(language="de").language == "de"
    with pytest.raises(ValidationError):
        SessionSettingsIn(language="ko")  # type: ignore[arg-type]  # Not offered yet


# ---------------------------------------------------------------- agent and planner


def agent_language(monkeypatch: pytest.MonkeyPatch, setting: str, detected: str) -> str:
    """The language message the agent node sends last, for a state whose detected language is
    `detected`, mid-turn (a tool result came back)."""
    model = ScriptedModel(responses=[submit()])
    ctx = build_context(chat_model=model, memory=no_memory(), language=setting)
    search = call("search_sounds", query="kick")
    messages: list[AnyMessage] = [HumanMessage(content="dark loop"), ai(search), ToolMessage(content="kick", tool_call_id=search["id"])]
    state: dict[str, Any] = {
        "messages": messages, "code": GOOD_CODE, "opening_done": True, "reply_language": detected, "mode": "loop",
    }
    make_agent(ctx)(state, {"configurable": {"thread_id": "t"}})
    return str(model.received[-1][-1].content)


def test_agent_answers_in_the_fixed_language(monkeypatch: pytest.MonkeyPatch) -> None:
    """The language message covers the reply, the explanation and the player notes (they are
    fields of the same submit_code / reply_only call)."""
    assert agent_language(monkeypatch, "de", detected="en") == language_message("de")


def test_auto_keeps_the_detected_language(monkeypatch: pytest.MonkeyPatch) -> None:
    assert agent_language(monkeypatch, "auto", detected="ko") == language_message("ko")


@pytest.mark.parametrize(("setting", "expected"), [("de", "de"), ("auto", "en")])
def test_planner_writes_the_plan_text_in_the_setting(setting: str, expected: str) -> None:
    args = {**template_plan("hypnotic", 6).model_dump(mode="json"), "explanation": "Langer Bogen."}
    model = ScriptedModel(responses=[ai(call("submit_plan", **args))])
    graph = build_graph(chat_model=model, enabled_tools=set(), memory=no_memory(), language=setting)
    graph.invoke(initial_arrange_state("hypnotic", 6), {"configurable": {"thread_id": f"lang-{setting}"}})
    assert model.received[0][-1].content == plan_language_message(expected)


# ---------------------------------------------------------------- starter prompts


def test_starter_prompt_follows_the_language() -> None:
    assert loop_starter_prompt("hypnotic", "de") == "hypnotic Techno-Loop mit 130 bpm"
    assert loop_starter_prompt("hypnotic", "en") == "hypnotic techno loop at 130 bpm"
    assert loop_starter_prompt("hypnotic") == loop_starter_prompt("hypnotic", "auto") == "hypnotic techno loop at 130 bpm"
    assert loop_starter_prompt("berlin_minimal", "de") == "berlin minimal Techno-Loop mit 126 bpm"


@pytest.mark.parametrize("language", LANGUAGE_SETTINGS)
def test_every_starter_prompt_is_read_like_the_english_one(language: str) -> None:
    """Style lookup, tempo detection and the genre check must understand it in every language."""
    text = loop_starter_prompt("hypnotic", language)
    assert request_style(text) == "hypnotic"
    assert tempo.bpm_from_text(text) == 130
    assert genres.unsupported_genre(text) is None
