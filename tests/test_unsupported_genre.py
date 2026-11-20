"""Tests for the unsupported genre check (genres.py and the graph's first-request reply)."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from helpers import GOOD_CODE, ScriptedModel, ai, call, submit
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langgraph.types import Command

from renardo_loop_agent.agent.genres import (
    UNSUPPORTED_GENRES,
    supported_styles_text,
    unsupported_genre,
    unsupported_genre_message,
)
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.rag.sound_library import STYLES

_ids = itertools.count()


class FailingModel(ScriptedModel):
    """Fails the test if the graph calls the LLM at all."""

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise AssertionError("The LLM must not be called for an unsupported genre")


def run_first(model: ScriptedModel, text: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"genre{next(_ids)}"}}
    return graph, config, graph.invoke(initial_state(text, play_enabled=False), config)


# ---------------------------------------------------------------- detection


@pytest.mark.parametrize("text", ["Make a polka loop", "Polka please", "POLKA beat with accordion"])
def test_polka_is_unsupported(text: str) -> None:
    assert unsupported_genre(text) == "polka"


@pytest.mark.parametrize(
    "text",
    [
        "techno with jazz chords",
        "hypnotic kick and hi-hat",
        "rocking bass",
        "an acid loop with a rock feel",  # A supported style wins
        "berlin minimal with jazz stabs",  # Style alias (two words)
        "",
    ],
)
def test_not_triggered(text: str) -> None:
    assert unsupported_genre(text) is None


def test_multi_word_and_hyphenated_genres() -> None:
    assert unsupported_genre("a drum  and bass loop") == "drum and bass"
    assert unsupported_genre("some Hip-Hop drums") == "hip-hop"
    assert unsupported_genre("bossa nova vibes") == "bossa nova"


def test_first_genre_in_text_is_reported() -> None:
    assert unsupported_genre("jazz or maybe rock") == "jazz"


def test_ambiguous_words_are_not_in_the_list() -> None:
    for word in ("house", "ambient", "dub", "electro", "minimal", "acid", "industrial", "pop"):
        assert word not in UNSUPPORTED_GENRES


def test_message_lists_all_supported_styles() -> None:
    message = unsupported_genre_message("polka")
    assert message.startswith("Polka isn't supported yet.")
    assert "techno loop inspired by polka" in message
    for style in STYLES:
        assert style.replace("_", " ") in message
    assert supported_styles_text() in message


# ---------------------------------------------------------------- graph


def test_graph_replies_without_llm_call() -> None:
    model = FailingModel()
    graph, config, result = run_first(model, "Make a polka loop")

    assert result["__interrupt__"][0].value == {"type": "feedback"}
    state = graph.get_state(config).values
    assert state["reply"] == unsupported_genre_message("polka")
    for style in STYLES:
        assert style.replace("_", " ") in state["reply"]
    assert state["attempts"] == 0
    assert state["code"] == ""
    assert state["status"] == "awaiting_feedback"


def test_session_continues_after_unsupported_genre() -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config, _ = run_first(model, "Polka")
    assert model.received == []  # No LLM call for the first request

    result = graph.invoke(Command(resume={"feedback": "ok, a hypnotic techno kick then"}), config)

    assert result["__interrupt__"][0].value["type"] == "confirm"
    assert graph.get_state(config).values["code"] == GOOD_CODE


def test_follow_up_with_genre_word_is_not_checked() -> None:
    # First a valid request with a proposal, then a comment that names a genre
    model = ScriptedModel(responses=[submit(), ai(call("reply_only", message="Which fill?"))])
    graph, config, _ = run_first(model, "Make a raw techno kick")
    graph.invoke(Command(resume={"decision": "copy"}), config)

    graph.invoke(Command(resume={"feedback": "add a rock drum fill"}), config)

    assert len(model.received) == 2  # The comment went to the LLM
    assert graph.get_state(config).values["reply"] == "Which fill?"


def test_first_message_with_existing_code_is_not_checked() -> None:
    model = ScriptedModel(responses=[ai(call("reply_only", message="More rock how?"))])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"genre{next(_ids)}"}}
    graph.invoke(initial_state("make it more rock", code=GOOD_CODE, play_enabled=False), config)
    assert len(model.received) == 1
    assert graph.get_state(config).values["reply"] == "More rock how?"
