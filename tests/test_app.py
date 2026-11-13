"""Tests for the Streamlit UI with a fake session layer (no LLM, no Renardo, no network)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from renardo_loop_agent import session as session_mod
from renardo_loop_agent.llm import LLMConfigError
from renardo_loop_agent.session import Event

APP = str(Path(__file__).resolve().parents[1] / "src" / "renardo_loop_agent" / "app.py")
TIMEOUT = 30  # The first run imports langgraph & co.

CODE = 'k1 >> play("x...x...", dur=1/4)'
IDEA = "Add a rolling acid bassline."
CONFIRM = {
    "type": "confirm",
    "code": CODE,
    "explanation": "A hard raw kick.",
    "next_idea": IDEA,
    "play_enabled": True,
}
FEEDBACK = {"type": "feedback"}


class FakeAgent:
    """Stands in for the functions of renardo_loop_agent.session that touch the graph."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.inputs: list[Any] = []
        self.results: list[tuple[list[Event], dict[str, Any] | None, dict[str, Any]]] = []
        self.state: dict[str, Any] = {"status": "running", "last_error": None, "code": "", "next_idea": ""}
        self.config_error = False

    def create_session(self, **kwargs: Any) -> Any:
        if self.config_error:
            raise LLMConfigError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.created.append(kwargs)
        return SimpleNamespace(graph=None, config={"configurable": {"thread_id": "fake"}})

    def start_input(self, text: str, play_enabled: bool = True) -> dict[str, Any]:
        return {"text": text, "play_enabled": play_enabled}

    def run_until_interrupt(self, session: Any, graph_input: Any, on_event: Any = None) -> Any:
        self.inputs.append(graph_input)
        events, payload, state = self.results.pop(0)
        self.state.update(state)
        for event in events:
            if on_event is not None:
                on_event(event)
        return events, payload

    def final_state(self, session: Any) -> dict[str, Any]:
        return dict(self.state)

    def queue(self, payload: dict[str, Any] | None, events: list[Event] | None = None, **state: Any) -> None:
        """Script the result of the next run_until_interrupt call."""
        self.results.append((events or [], payload, state))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeAgent:
    """Patch the session layer; confirm_resume / feedback_resume stay real."""
    agent = FakeAgent()
    for name in ("create_session", "start_input", "run_until_interrupt", "final_state"):
        monkeypatch.setattr(session_mod, name, getattr(agent, name))
    monkeypatch.setattr(session_mod, "stop_playback", lambda: "OK: playback stopped.")
    monkeypatch.setattr(session_mod, "save_code", lambda code, name: f"OK: saved to outputs/{name}.py")
    return agent


def start_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    return at


def send(at: AppTest, text: str) -> None:
    at.chat_input[0].set_value(text).run()
    assert not at.exception


def at_code_card(fake: FakeAgent) -> AppTest:
    """App with one prompt sent and the code card showing."""
    at = start_app()
    fake.queue(
        CONFIRM,
        events=[Event("agent", "tool_call", 'search_sounds({"query": "raw kick"})')],
        status="awaiting_confirmation",
        code=CODE,
        next_idea=IDEA,
    )
    send(at, "Make a raw techno kick")
    return at


def last_resume(fake: FakeAgent) -> Any:
    return fake.inputs[-1].resume


# ---------------------------------------------------------------- layout


def test_sidebar_settings_tools_and_buttons(fake: FakeAgent) -> None:
    at = start_app()

    assert at.text_input(key="model").value
    assert at.slider(key="temperature").value == 0.7
    assert at.radio(key="explanation").value == "short"
    assert list(at.radio(key="explanation").options) == ["short", "detailed"]
    for name in ("search_sounds", "search_docs", "validate_code"):
        assert at.checkbox(key=f"tool_{name}").value is True
    assert at.toggle(key="play_enabled").value is True

    for key in ("new_session", "stop", "save"):
        assert at.button(key=key) is not None
    assert at.button(key="save").disabled  # No code yet
    assert at.title[0].value == "Renardo Loop Agent"


def test_new_session_uses_sidebar_settings(fake: FakeAgent) -> None:
    at = start_app()
    at.checkbox(key="tool_search_docs").uncheck()
    at.toggle(key="play_enabled").set_value(False)
    at.radio(key="explanation").set_value("detailed")
    at.button(key="new_session").click().run()

    created = fake.created[-1]
    assert created["play_enabled"] is False
    assert created["explanation"] == "detailed"
    assert created["temperature"] == 0.7
    assert "search_docs" not in created["enabled_tools"]
    assert {"search_sounds", "validate_code"} <= created["enabled_tools"]


# ---------------------------------------------------------------- confirm


def test_prompt_shows_code_card_with_next_idea(fake: FakeAgent) -> None:
    at = at_code_card(fake)

    assert fake.inputs[0] == {"text": "Make a raw techno kick", "play_enabled": True}
    assert at.code[0].value == CODE
    assert any(info.value == f"Next idea: {IDEA}" for info in at.info)
    assert at.button(key="play") is not None
    assert not at.button(key="save").disabled  # Now there is code


def test_chat_input_disabled_while_code_card_pending(fake: FakeAgent) -> None:
    at = start_app()
    assert not at.chat_input[0].disabled

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "Make a kick")
    assert at.chat_input[0].disabled

    fake.queue(FEEDBACK, status="awaiting_feedback")
    at.button(key="copy").click().run()
    assert not at.chat_input[0].disabled


def test_copy_resumes_with_copy(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    at.button(key="copy").click().run()

    assert not at.exception
    assert last_resume(fake) == {"decision": "copy"}
    assert not at.code  # The card is gone
    assert any("Give feedback in the chat" in caption.value for caption in at.caption)


def test_reject_resumes_with_comment(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    comment_box = next(w for w in at.text_input if (w.key or "").startswith("reject_comment"))
    comment_box.set_value("darker please")
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    at.button(key="reject").click().run()

    assert not at.exception
    assert last_resume(fake) == {"decision": "reject", "comment": "darker please"}


# ---------------------------------------------------------------- feedback


def test_feedback_text_resumes_with_feedback(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    at.button(key="copy").click().run()

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "add a bass")
    assert last_resume(fake) == {"feedback": "add a bass"}
    assert len(fake.created) == 1  # Same session, no new one


def test_try_next_idea_sends_idea_as_feedback(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    at.button(key="copy").click().run()

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    at.button(key="try_next_idea").click().run()
    assert last_resume(fake) == {"feedback": IDEA}


def test_done_ends_session(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    at.button(key="copy").click().run()

    fake.queue(None, status="done")
    at.button(key="done").click().run()

    assert not at.exception
    assert last_resume(fake) == {"done": True}
    assert at.success


def test_failed_status_shows_error(fake: FakeAgent) -> None:
    at = start_app()
    fake.queue(None, status="failed", last_error="code guard rejected the code")
    send(at, "Make a kick")
    assert any("code guard rejected the code" in error.value for error in at.error)


# ---------------------------------------------------------------- errors


def test_missing_api_key_shows_error(fake: FakeAgent) -> None:
    fake.config_error = True
    at = start_app()
    send(at, "Make a kick")

    assert not at.exception
    assert any("OPENROUTER_API_KEY" in error.value for error in at.error)
    assert fake.inputs == []  # The agent never ran
