"""Tests for LangSmith observability: switch, run config (tags, metadata, thread_id kept), the
wrapped embeddings client, and that tests never send traces (no network)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import openai
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command
from langsmith import utils as langsmith_utils

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent.graph import initial_arrange_state, initial_state
from renardo_loop_agent.agent.session import Session
from renardo_loop_agent.core import llm, observability
from renardo_loop_agent.core.observability import (
    APP_TAG,
    merge_config,
    run_config,
    tracing_enabled,
)


def tracing(monkeypatch: pytest.MonkeyPatch, flag: str, key: str) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", flag)
    monkeypatch.setenv("LANGSMITH_API_KEY", key)


# ---------------------------------------------------------------- never during pytest


def test_pytest_runs_with_tracing_off() -> None:
    """conftest.py switches tracing off before the package is imported and in every test."""
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert not tracing_enabled()
    assert not langsmith_utils.tracing_is_enabled()


# ---------------------------------------------------------------- tracing_enabled


@pytest.mark.parametrize("flag", ["true", "TRUE", "1", "yes"])
def test_tracing_enabled_with_flag_and_key(monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    tracing(monkeypatch, flag, "lsv2-test-key")
    assert tracing_enabled()


@pytest.mark.parametrize(("flag", "key"), [("false", "lsv2-test-key"), ("", "lsv2-test-key"), ("true", ""), ("true", "   ")])
def test_tracing_disabled_without_flag_or_key(monkeypatch: pytest.MonkeyPatch, flag: str, key: str) -> None:
    tracing(monkeypatch, flag, key)
    assert not tracing_enabled()


def test_status_line_shows_switch_and_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    assert observability.status_line() == "Tracing: off · project renardo-loop-agent"
    tracing(monkeypatch, "true", "lsv2-test-key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "my-project")
    assert observability.status_line() == "Tracing: on · project my-project"


# ---------------------------------------------------------------- run_config / merge_config


def test_run_config_has_run_name_tags_and_metadata() -> None:
    config = run_config("thread-1", "arrange", "openai/gpt-4.1", tone="formal", explanation="detailed")
    assert config["run_name"] == "renardo-arrange"
    assert config["tags"] == ["arrange", "openai/gpt-4.1", APP_TAG]
    assert config["metadata"] == {
        "thread_id": "thread-1",
        "mode": "arrange",
        "model": "openai/gpt-4.1",
        "tone": "formal",
        "explanation_level": "detailed",
    }


def test_run_config_user_id_only_when_given() -> None:
    assert "user_id" not in run_config("t", "loop", "m")["metadata"]
    assert run_config("t", "loop", "m", user_id="default")["metadata"]["user_id"] == "default"
    assert run_config("t", "help", "m", run_name="renardo-help")["run_name"] == "renardo-help"


def test_merge_config_keeps_thread_id_and_recursion_limit() -> None:
    base = {"configurable": {"thread_id": "thread-9"}, "recursion_limit": 50, "tags": ["loop"]}
    merged = merge_config(base, run_config("thread-9", "loop", "openai/gpt-4.1-mini"))
    assert merged["configurable"] == {"thread_id": "thread-9"}
    assert merged["recursion_limit"] == 50
    assert merged["tags"] == ["loop", "openai/gpt-4.1-mini", APP_TAG]  # No duplicate "loop"
    assert merged["metadata"]["thread_id"] == "thread-9"
    assert merged["run_name"] == "renardo-loop"
    assert base == {"configurable": {"thread_id": "thread-9"}, "recursion_limit": 50, "tags": ["loop"]}  # Unchanged


def test_merge_config_never_replaces_configurable() -> None:
    merged = merge_config({"configurable": {"thread_id": "a"}}, {"configurable": {"thread_id": "b"}, "tags": []})
    assert merged["configurable"] == {"thread_id": "a"}


# ---------------------------------------------------------------- graph runs and help calls


class RecordingGraph:
    """stream() records the config; get_state() returns the saved mode."""

    def __init__(self, mode: str = "loop") -> None:
        self.configs: list[dict[str, Any]] = []
        self.mode = mode

    def stream(self, graph_input: Any, config: dict[str, Any], stream_mode: str = "values") -> Any:
        self.configs.append(config)
        return iter([])

    def get_state(self, config: dict[str, Any]) -> Any:
        return type("Snapshot", (), {"values": {"mode": self.mode}})()


def traced_session(graph: Any) -> Session:
    return Session(
        graph=graph,
        config={"configurable": {"thread_id": "thread-t"}, "recursion_limit": 50},
        model="openai/gpt-4.1",
        tone="concise",
        explanation="detailed",
    )


def test_graph_run_gets_tags_metadata_and_keeps_thread_id() -> None:
    graph = RecordingGraph()
    session_mod.run_until_interrupt(traced_session(graph), initial_state("Make a kick"))
    config = graph.configs[0]
    assert config["configurable"] == {"thread_id": "thread-t"}  # Checkpointer still finds the thread
    assert config["recursion_limit"] == 50
    assert config["tags"] == ["loop", "openai/gpt-4.1", APP_TAG]
    assert config["metadata"]["tone"] == "concise"
    assert config["metadata"]["explanation_level"] == "detailed"


def test_arrangement_run_is_tagged_arrange() -> None:
    graph = RecordingGraph()
    session_mod.run_until_interrupt(traced_session(graph), initial_arrange_state("hypnotic", 3))
    assert "arrange" in graph.configs[0]["tags"]
    assert graph.configs[0]["run_name"] == "renardo-arrange"


def test_resumed_run_takes_the_mode_from_the_saved_state() -> None:
    graph = RecordingGraph(mode="arrange")
    session_mod.run_until_interrupt(traced_session(graph), Command(resume={"action": "approve"}))
    assert graph.configs[0]["metadata"]["mode"] == "arrange"


def test_help_call_is_traced_with_help_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    configs: list[Any] = []

    class Model:
        def invoke(self, messages: list[Any], config: Any = None) -> AIMessage:
            configs.append(config)
            return AIMessage(content="Use Save.")

    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: Model())
    session_mod.ask_help(traced_session(RecordingGraph()), "How do I save?")
    [config] = configs
    assert config["run_name"] == "renardo-help"
    assert config["tags"] == ["help", "openai/gpt-4.1", APP_TAG]
    assert config["metadata"]["thread_id"] == "thread-t"


# ---------------------------------------------------------------- embeddings client


def test_openai_client_unwrapped_when_tracing_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm, "load_dotenv", lambda *args, **kwargs: False)
    client = llm.get_openai_client()
    assert type(client) is openai.OpenAI  # No behavior change when off


def test_openai_client_wrapped_when_tracing_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    import langsmith.wrappers

    wrapped: list[Any] = []
    monkeypatch.setattr(langsmith.wrappers, "wrap_openai", lambda client: wrapped.append(client) or "wrapped-client")
    tracing(monkeypatch, "true", "lsv2-test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm, "load_dotenv", lambda *args, **kwargs: False)
    assert llm.get_openai_client() == "wrapped-client"
    assert isinstance(wrapped[0], openai.OpenAI)


# ---------------------------------------------------------------- configuration


def test_env_example_has_langsmith_placeholders() -> None:
    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "LANGSMITH_TRACING=false" in text
    assert "LANGSMITH_API_KEY=\n" in text  # Placeholder only, no key
    assert "LANGSMITH_PROJECT=renardo-loop-agent" in text
