"""Tests for the Streamlit UI with a fake session layer (no LLM, no Renardo, no network)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent.session import Event, RestoredSession
from renardo_loop_agent.core.llm import LLMConfigError
from renardo_loop_agent.core.rate_limit import RateLimitExceededError
from renardo_loop_agent.memory.sessions import SessionInfo
from renardo_loop_agent.memory.taste import TasteProfile
from renardo_loop_agent.music.arrangement import load_templates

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
    """Stands in for the functions of renardo_loop_agent.agent.session that touch the graph."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.inputs: list[Any] = []
        self.results: list[tuple[list[Event], dict[str, Any] | None, dict[str, Any]]] = []
        self.state: dict[str, Any] = {"status": "running", "last_error": None, "code": "", "next_idea": ""}
        self.config_error = False
        self.played: list[str] = []
        self.played_bpm: list[int | None] = []
        self.play_result = "OK: code is playing."
        self.stops = 0
        self.log: list[str] = []  # Order of create_session / stop_playback calls
        self.runtime = False  # Whether a Renardo runtime "exists"
        self.sessions: list[SessionInfo] = []  # What list_sessions returns
        self.restored: dict[str, RestoredSession] = {}  # restore_session result per thread_id
        self.taste = TasteProfile()  # What taste_profile returns
        self.cleared = 0  # clear_memory calls
        self.deleted: list[str] = []  # delete_session calls
        self.renamed: list[tuple[str, str | None]] = []  # rename_session calls
        self.actions: list[tuple[str, Any]] = []  # What plugin_actions returns (feedback buttons)
        self.values: dict[str, Any] = {}  # Graph state values (arrangement_values)
        self.played_sections: list[int] = []  # play_section calls
        self.users: list[str] = []  # user_id of every per-user call (sessions, taste, memory)
        self.ran: set[int] = set()  # id() of the session objects that ran a turn (have history)
        self.history_threads: set[str] = set()  # Saved threads with a conversation (opened ones)

    def create_session(self, **kwargs: Any) -> Any:
        if self.config_error:
            raise LLMConfigError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.created.append(kwargs)
        self.log.append("create")
        thread_id = kwargs.get("thread_id") or "fake"
        return SimpleNamespace(graph=None, config={"configurable": {"thread_id": thread_id}})

    def list_sessions(self, limit: int = 30, user_id: str = "default") -> list[SessionInfo]:
        self.users.append(user_id)
        return list(self.sessions)

    def taste_profile(self, user_id: str = "default") -> TasteProfile:
        self.users.append(user_id)
        return self.taste

    def clear_memory(self, user_id: str = "default") -> str:
        self.users.append(user_id)
        self.cleared += 1
        self.taste = TasteProfile()
        return "OK: memory cleared (2 kept loops, 5 recent proposals)."

    def rename_session(self, thread_id: str, title: str | None, user_id: str = "default") -> str:
        self.users.append(user_id)
        self.renamed.append((thread_id, title))
        custom = " ".join(str(title or "").split())[:80] or None
        self.sessions = [dataclasses.replace(s, custom_title=custom) if s.thread_id == thread_id else s for s in self.sessions]
        return "OK: session renamed." if custom else "OK: session name reset."

    def delete_session(self, thread_id: str, user_id: str = "default") -> str:
        self.users.append(user_id)
        self.deleted.append(thread_id)
        self.log.append(f"delete {thread_id}")
        self.sessions = [s for s in self.sessions if s.thread_id != thread_id]
        return "OK: session deleted."

    def restore_session(self, session: Any) -> RestoredSession:
        self.log.append("restore")
        return self.restored[session.config["configurable"]["thread_id"]]

    def plugin_actions(self, session: Any) -> list[tuple[str, Any]]:
        return list(self.actions)

    def start_input(self, text: str, play_enabled: bool = True) -> dict[str, Any]:
        return {"text": text, "play_enabled": play_enabled}

    def continue_input(self, session: Any, text: str) -> dict[str, Any] | None:
        thread_id = session.config["configurable"]["thread_id"]
        if id(session) in self.ran or thread_id in self.history_threads:
            return {"continue": text, "thread_id": thread_id}
        return None

    def run_until_interrupt(self, session: Any, graph_input: Any, on_event: Any = None) -> Any:
        self.inputs.append(graph_input)
        if isinstance(self.results[0], BaseException):  # e.g. the rate limit: raised before the graph runs
            raise self.results.pop(0)
        if session is not None:
            self.ran.add(id(session))
        events, payload, state = self.results.pop(0)
        self.state.update(state)
        for event in events:
            if on_event is not None:
                on_event(event)
        return events, payload

    def final_state(self, session: Any) -> dict[str, Any]:
        # The same keys as session.final_state: a fuller fake hid that the app read loop_bpm
        # from it (Step 58 bug: ▶ Play sent no tempo)
        keys = ("status", "last_error", "code", "next_idea")
        return {key: self.state.get(key, "unknown" if key == "status" else "" if key in ("code", "next_idea") else None) for key in keys}

    def loop_tempo(self, session: Any) -> dict[str, Any] | None:
        value = self.state.get("loop_bpm")  # Like session.loop_tempo: the state's loop tempo
        return value if isinstance(value, dict) else None

    def play_code(self, code: str, bpm: int | None = None) -> str:
        self.played.append(code)
        self.played_bpm.append(bpm)  # Step 58: the loop tempo the app sends first
        return self.play_result

    def arrangement_values(self, session: Any) -> dict[str, Any]:
        return dict(self.values)

    def play_section(self, session: Any, index: int) -> str:
        self.played_sections.append(index)
        return "OK: code is playing."

    def runtime_running(self) -> bool:
        return self.runtime

    def stop_playback(self) -> str:
        self.stops += 1
        self.log.append("stop")
        return "OK: playback stopped."

    def queue_error(self, error: BaseException) -> None:
        """Script the next run_until_interrupt call to raise `error`."""
        self.results.append(error)  # type: ignore[arg-type]

    def queue(self, payload: dict[str, Any] | None, events: list[Event] | None = None, **state: Any) -> None:
        """Script the result of the next run_until_interrupt call."""
        self.results.append((events or [], payload, state))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeAgent:
    """Patch the session layer; confirm_resume / feedback_resume stay real."""
    agent = FakeAgent()
    for name in (
        "create_session",
        "start_input",
        "continue_input",
        "run_until_interrupt",
        "final_state",
        "loop_tempo",
        "play_code",
        "stop_playback",
        "runtime_running",
        "list_sessions",
        "restore_session",
        "taste_profile",
        "clear_memory",
        "delete_session",
        "rename_session",
        "plugin_actions",
        "arrangement_values",
        "play_section",
    ):
        monkeypatch.setattr(session_mod, name, getattr(agent, name))
    monkeypatch.setattr(session_mod, "save_code", lambda code, name, session=None: f"OK: saved to outputs/{name}.py")
    monkeypatch.setenv("DEV_MODE", "true")  # Most tests use the developer settings (model, tools)
    monkeypatch.setenv("CHAT_MODEL", "openai/gpt-4.1-mini")  # Independent of a local .env
    return agent


TEST_USER = "tester"


def start_app(user_id: str | None = TEST_USER) -> AppTest:
    """The app, logged in as `user_id` (None: the login screen)."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    if user_id is not None:
        at.session_state["user_id"] = user_id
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


CARD_BUTTONS = ("play", "copy", "keep", "reject")


def base_key(key: str) -> str:
    """Card buttons have per-card keys like 'keep_3'; map them back to 'keep'."""
    name, _, suffix = key.rpartition("_")
    return name if name in CARD_BUTTONS and suffix.isdigit() else key


def button_keys(at: AppTest) -> set[str]:
    return {base_key(button.key) for button in at.button if button.key}


def card_button(at: AppTest, name: str) -> Any:
    """The card button `name` of the card currently shown."""
    matches = [b for b in at.button if b.key and base_key(b.key) == name and b.key != name]
    assert len(matches) == 1, f"expected one {name!r} card button, found {[b.key for b in matches]}"
    return matches[0]


# ---------------------------------------------------------------- layout


def test_sidebar_settings_tools_and_buttons(fake: FakeAgent) -> None:
    at = start_app()

    assert at.selectbox(key="model").value == "openai/gpt-4.1-mini"
    assert at.slider(key="temperature").value == 0.7
    assert at.slider(key="max_tokens").value == 4096
    assert at.radio(key="explanation").value == "short"
    assert list(at.radio(key="explanation").options) == ["short", "detailed"]
    assert at.radio(key="tone").value == "friendly"
    for name in ("search_sounds", "search_docs", "validate_code", "play_code", "save_track"):
        assert at.checkbox(key=f"tool_{name}").value is True

    for key in ("new_session", "save"):
        assert at.button(key=key) is not None
    assert "stop" not in button_keys(at)  # Playback bar only after a play (Step 51)
    assert at.button(key="save").disabled  # No code yet
    assert at.title[0].value == "Renardo Loop Agent"


def test_plugin_tool_has_its_own_switch(fake: FakeAgent) -> None:
    """Plugins appear as switches marked "(plugin)" and toggle like the core tools."""
    at = start_app()
    switch = at.checkbox(key="tool_scale_notes")
    assert switch.value is True  # default_enabled
    assert switch.label == "scale_notes (plugin)"
    at.button(key="new_session").click().run()
    assert "scale_notes" in fake.created[-1]["enabled_tools"]

    at = start_app()
    at.checkbox(key="tool_scale_notes").uncheck()
    at.button(key="new_session").click().run()
    assert "scale_notes" not in fake.created[-1]["enabled_tools"]
    assert "search_sounds" in fake.created[-1]["enabled_tools"]


def test_new_session_uses_sidebar_settings(fake: FakeAgent) -> None:
    at = start_app()
    at.checkbox(key="tool_search_docs").uncheck()
    at.checkbox(key="tool_play_code").uncheck()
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
    assert card_button(at, "play") is not None
    assert not at.button(key="save").disabled  # Now there is code


def test_chat_input_disabled_while_code_card_pending(fake: FakeAgent) -> None:
    at = start_app()
    assert not at.chat_input[0].disabled

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "Make a kick")
    assert at.chat_input[0].disabled

    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()
    assert not at.chat_input[0].disabled


def test_copy_resumes_with_copy(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()

    assert not at.exception
    assert last_resume(fake) == {"decision": "copy"}
    assert "copy" not in button_keys(at)  # The card is gone
    assert [c.value for c in at.code] == [CODE]  # Only the decided proposal in the history
    assert any("Give feedback in the chat" in caption.value for caption in at.caption)


def test_reject_resumes_with_comment(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    comment_box = next(w for w in at.text_input if (w.key or "").startswith("reject_comment"))
    comment_box.set_value("darker please")
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    card_button(at, "reject").click().run()

    assert not at.exception
    assert last_resume(fake) == {"decision": "reject", "comment": "darker please"}


# ---------------------------------------------------------------- feedback


def test_feedback_text_resumes_with_feedback(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "add a bass")
    assert last_resume(fake) == {"feedback": "add a bass"}
    assert len(fake.created) == 1  # Same session, no new one


def test_try_next_idea_sends_idea_as_feedback(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    at.button(key="try_next_idea").click().run()
    assert last_resume(fake) == {"feedback": IDEA}


def test_done_ends_session(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()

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



# ---------------------------------------------------------------- D: wrapped code


def test_code_card_wraps_long_lines(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    assert at.code[0].proto.wrap_lines is True


# ---------------------------------------------------------------- Step 54: per-player notes

NOTES = [
    {"player": "k1", "instrument": "kick", "synth": "play", "why": "A hard raw pulse.", "code": 'play, pattern "x...x...", dur 1/4'},
    {"player": "b1", "instrument": "bass", "synth": "bass", "why": "", "code": "lpf 1200 → 400"},
]
NOTE_BULLETS = (
    "- **k1 · kick (play)** A hard raw pulse.  \n  *Code:* `play, pattern \"x...x...\", dur 1/4`\n"
    "- **b1 · bass (bass)**  \n  *Code:* `lpf 1200 → 400`"
)


def test_code_card_and_history_show_one_bullet_per_player(fake: FakeAgent) -> None:
    at = start_app()
    fake.queue({**CONFIRM, "player_notes": NOTES}, status="awaiting_confirmation", code=CODE, next_idea=IDEA)
    send(at, "Make a raw techno kick")
    markdown = [m.value for m in at.markdown]
    # The explanation sentence, then the bullets below it
    assert markdown.index("A hard raw kick.") < markdown.index(NOTE_BULLETS)

    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()
    assert not at.exception
    proposal = [m.markdown[0].value for m in at.chat_message][1]
    assert proposal == f"A hard raw kick.\n\n{NOTE_BULLETS}\n\n*Next idea: {IDEA}*"  # Same bullets in the history


def test_restored_players_are_a_small_line_on_the_card_and_in_the_history(fake: FakeAgent) -> None:
    """Step 55: the restore note is a caption, not part of the agent's explanation."""
    at = start_app()
    restored = [{"player": "h1", "instrument": "hihat"}]
    fake.queue({**CONFIRM, "restored_players": restored}, status="awaiting_confirmation", code=CODE, next_idea=IDEA)
    send(at, "Make a raw techno kick")
    line = "🔒 Unchanged (not requested): h1 (hihat)"
    assert [c.value for c in at.caption].count(line) == 1
    assert not any("Unchanged" in m.value for m in at.markdown)

    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()
    assert not at.exception
    proposal = at.chat_message[1]
    assert proposal.markdown[0].value == f"A hard raw kick.\n\n*Next idea: {IDEA}*"
    assert proposal.caption[0].value == line  # Same line in the history


def test_direction_fix_is_a_small_line_on_the_card_and_in_the_history(fake: FakeAgent) -> None:
    """Step 56: 🔧 line below the 🔒 line, both as captions, the same in the history."""
    at = start_app()
    fixes = [{"player": "h1", "param": "amp", "old": "[0.5, 1]", "new": "[0.32, 0.64]", "word": "quieter"}]
    restored = [{"player": "k1", "instrument": "kick"}]
    payload = {**CONFIRM, "restored_players": restored, "direction_fixes": fixes}
    fake.queue(payload, status="awaiting_confirmation", code=CODE, next_idea=IDEA)
    send(at, "make the hi-hats a bit quieter")
    lines = ["🔒 Unchanged (not requested): k1 (kick)", "🔧 Direction fixed: h1 amp [0.5, 1] → [0.32, 0.64] (quieter)"]
    captions = [c.value for c in at.caption]
    assert captions.index(lines[0]) < captions.index(lines[1])

    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()
    assert not at.exception
    assert [c.value for c in at.chat_message[1].caption] == lines


def test_reset_parameters_line_on_the_card_and_in_the_history(fake: FakeAgent) -> None:
    """Step 57: direction-only request; empty explanation, 🔒 parameter line, then the 🔧 line."""
    at = start_app()
    payload = {
        **CONFIRM,
        "explanation": "",
        "restored_params": [{"player": "h1", "params": ["pattern", "dur", "sample"]}],
        "direction_fixes": [{"player": "h1", "param": "amp", "old": "[0.5, 1]", "new": "[0.32, 0.64]", "word": "leiser"}],
    }
    fake.queue(payload, status="awaiting_confirmation", code=CODE, next_idea=IDEA)
    send(at, "mach die Hi-Hats etwas leiser")
    lines = [
        "🔒 Unchanged - not requested: h1 pattern, dur, sample",
        "🔧 Direction fixed: h1 amp [0.5, 1] → [0.32, 0.64] (leiser)",
    ]
    captions = [c.value for c in at.caption]
    assert captions.index(lines[0]) < captions.index(lines[1])

    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()
    assert not at.exception
    assert [c.value for c in at.chat_message[1].caption] == lines


def test_loop_tempo_on_the_card_in_play_save_and_history(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    """Step 58: the card shows (and copies) the code with Clock.bpm on top, ▶ Play sends the
    tempo, Save gets the tempo line, the history keeps both."""
    saved: list[str] = []
    monkeypatch.setattr(session_mod, "save_code", lambda code, name, session=None: saved.append(code) or "OK: saved")
    loop_bpm = {"bpm": 135, "source": "message", "style": "deep"}
    at = start_app()
    fake.queue({**CONFIRM, "tempo": loop_bpm}, status="awaiting_confirmation", code=CODE, next_idea=IDEA, loop_bpm=loop_bpm)
    send(at, "deep techno loop in 135 bpm")
    with_tempo = f"Clock.bpm = 135\n{CODE}"
    assert at.code[0].value == with_tempo
    assert "⏱ Tempo: 135 BPM - from your message" in [c.value for c in at.caption]

    card_button(at, "play").click().run()
    assert fake.played == [CODE] and fake.played_bpm == [135]  # The tempo goes separately, first

    at.button(key="save").click().run()
    assert saved == [with_tempo]

    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "keep").click().run()
    assert not at.exception
    proposal = at.chat_message[1]
    assert proposal.code[0].value == with_tempo
    assert "⏱ Tempo: 135 BPM - from your message" in [c.value for c in proposal.caption]


def test_kick_fixed_line_on_the_card_and_in_the_history(fake: FakeAgent) -> None:
    """Step 59: 🔧 Kick fixed line below the explanation, the same in the history."""
    at = start_app()
    fix = {"player": "k1", "pattern": "V", "dur": "1/4", "onsets": [0.0, 0.25]}
    fake.queue({**CONFIRM, "kick_rhythm_fix": fix}, status="awaiting_confirmation", code=CODE, next_idea=IDEA)
    send(at, "Make a raw techno kick")
    assert "🔧 Kick fixed: one kick per beat" in [c.value for c in at.caption]
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()
    assert not at.exception
    assert "🔧 Kick fixed: one kick per beat" in [c.value for c in at.chat_message[1].caption]


def test_duplicate_dead_end_is_an_info_not_an_error(fake: FakeAgent) -> None:
    """Step 59: only repeats in every attempt: an info box in the chat, the feedback panel, the
    loop stays playable (Play again), no red 'The agent stopped'."""
    from renardo_loop_agent.agent.state import NO_VARIATION_NOTICE

    fake.runtime = True
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "play").click().run()  # Preview: the loop plays
    fake.queue(FEEDBACK, events=[Event("validate", "notice", NO_VARIATION_NOTICE)], status="awaiting_feedback", code=CODE)
    card_button(at, "keep").click().run()
    send(at, "beat in 135bpm")
    assert not at.exception
    assert NO_VARIATION_NOTICE in [i.value for i in at.info]
    assert not any("The agent stopped" in e.value for e in at.error)


def test_restored_session_history_shows_the_note_line(fake: FakeAgent) -> None:
    fake.sessions = [T1]
    note = "🔒 Unchanged (not requested): c1 (percussion)"
    fake.restored["t1"] = RestoredSession(
        messages=[
            {"role": "user", "text": "Add a pad"},
            {"role": "assistant", "text": "A soft pad.", "code": CODE, "note": note},
        ],
        payload=FEEDBACK,
        status="awaiting_feedback",
    )
    at = start_app()
    session_buttons(at)["t1"].click().run()
    assert not at.exception
    assert at.chat_message[1].caption[0].value == note


def test_code_card_without_player_notes_shows_no_bullets(fake: FakeAgent) -> None:
    """Payloads of checkpoints from before Step 54 have no player_notes."""
    at = at_code_card(fake)
    assert not any("*Code:*" in m.value for m in at.markdown)


# ---------------------------------------------------------------- B: reject -> new proposal


def test_reject_leads_to_new_code_card(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    new_code = CODE + "\nh1 >> play('-.-.')"
    fake.queue({**CONFIRM, "code": new_code}, status="awaiting_confirmation", code=new_code)
    card_button(at, "reject").click().run()

    assert not at.exception
    assert last_resume(fake) == {"decision": "reject", "comment": ""}
    assert at.code[-1].value == new_code  # A new proposal (the card comes after the history)
    assert at.chat_input[0].disabled
    assert "try_next_idea" not in button_keys(at)


# ---------------------------------------------------------------- A: play = preview, then keep / reject


def test_play_previews_without_resuming(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    runs_before = len(fake.inputs)
    card_button(at, "play").click().run()

    assert not at.exception
    assert fake.played == [CODE]
    assert len(fake.inputs) == runs_before  # The graph was not resumed
    assert at.code[0].value == CODE  # The card is still there
    keys = button_keys(at)
    assert {"keep", "reject"} <= keys
    assert "play" not in keys and "copy" not in keys


def test_keep_resumes_with_keep(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "keep").click().run()

    assert not at.exception
    assert last_resume(fake) == {"decision": "keep"}
    assert fake.played == [CODE]  # Played once, during the preview


def test_reject_after_preview(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    card_button(at, "reject").click().run()
    assert last_resume(fake) == {"decision": "reject", "comment": ""}


def test_preview_error_is_shown_and_prefills_comment(fake: FakeAgent) -> None:
    fake.play_result = "ERROR [code]: Renardo reported an error: NameError"
    at = at_code_card(fake)
    card_button(at, "play").click().run()

    assert not at.exception
    assert any("NameError" in error.value for error in at.error)
    comment_box = next(w for w in at.text_input if (w.key or "").startswith("reject_comment"))
    assert "NameError" in comment_box.value

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    card_button(at, "reject").click().run()
    assert "NameError" in last_resume(fake)["comment"]


SC_ERROR = "ERROR: SuperCollider is not running. Start SuperCollider and run Renardo.start()."


def reject_comment_box(at: AppTest) -> Any:
    return next(w for w in at.text_input if (w.key or "").startswith("reject_comment"))


def test_failed_preview_shows_play_keep_reject(fake: FakeAgent) -> None:
    fake.play_result = SC_ERROR
    at = at_code_card(fake)
    card_button(at, "play").click().run()

    assert not at.exception
    keys = button_keys(at)
    assert {"play", "keep", "reject"} <= keys
    assert "copy" not in keys


def test_play_retries_failed_preview(fake: FakeAgent) -> None:
    fake.play_result = SC_ERROR
    at = at_code_card(fake)
    card_button(at, "play").click().run()

    fake.play_result = "OK: code is playing."  # E.g. the user started SuperCollider
    runs_before = len(fake.inputs)
    card_button(at, "play").click().run()

    assert not at.exception
    assert fake.played == [CODE, CODE]
    assert len(fake.inputs) == runs_before  # Still only a preview
    assert not any("Preview failed" in error.value for error in at.error)
    keys = button_keys(at)
    assert {"keep", "reject"} <= keys
    assert "play" not in keys  # Successful preview: Keep / Reject only, as before


def test_successful_preview_has_no_play_button(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    assert "play" not in button_keys(at)
    assert reject_comment_box(at).value == ""


def test_environment_error_does_not_prefill_comment(fake: FakeAgent) -> None:
    fake.play_result = SC_ERROR
    at = at_code_card(fake)
    card_button(at, "play").click().run()

    assert any("SuperCollider is not running" in error.value for error in at.error)
    assert reject_comment_box(at).value == ""

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    card_button(at, "reject").click().run()
    assert last_resume(fake) == {"decision": "reject", "comment": ""}


def test_retry_with_code_error_prefills_comment(fake: FakeAgent) -> None:
    fake.play_result = SC_ERROR
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    assert reject_comment_box(at).value == ""

    fake.play_result = "ERROR [code]: Renardo reported an error:\nNameError: name 'plucky' is not defined"
    card_button(at, "play").click().run()

    assert not at.exception
    assert "NameError" in reject_comment_box(at).value


def test_keep_after_failed_preview(fake: FakeAgent) -> None:
    fake.play_result = SC_ERROR
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "keep").click().run()

    assert not at.exception
    assert last_resume(fake) == {"decision": "keep"}


# ---------------------------------------------------------------- C: play again after stop


def test_play_again_after_stop(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    assert "play_again" not in button_keys(at)  # Already playing

    at.button(key="stop").click().run()
    assert fake.stops == 1
    assert "play_again" in button_keys(at)

    at.button(key="play_again").click().run()
    assert not at.exception
    assert fake.played == [CODE, CODE]
    assert "play_again" not in button_keys(at)


def test_play_again_hidden_without_code(fake: FakeAgent) -> None:
    at = start_app()
    at.button(key="new_session").click().run()
    assert "play_again" not in button_keys(at)


def test_play_again_hidden_when_play_is_off(fake: FakeAgent) -> None:
    at = start_app()
    at.checkbox(key="tool_play_code").uncheck()
    at.button(key="new_session").click().run()
    fake.queue({**CONFIRM, "play_enabled": False}, status="awaiting_confirmation", code=CODE)
    send(at, "Make a kick")

    assert "play" not in button_keys(at)
    assert "play_again" not in button_keys(at)



# ---------------------------------------------------------------- bug fixes from the manual test


def test_new_session_stops_playback_first(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    assert at.session_state.playing is True

    at.button(key="new_session").click().run()

    assert not at.exception
    assert fake.stops == 1
    assert fake.log[-2:] == ["stop", "create"]  # Stop before the new session is built
    assert at.session_state.playing is False
    assert at.session_state.messages == []


def test_new_session_without_session_does_not_stop(fake: FakeAgent) -> None:
    at = start_app()
    at.button(key="new_session").click().run()
    assert fake.stops == 0


def test_preview_keep_works_on_card_after_reject(fake: FakeAgent) -> None:
    """card 1 -> Play -> Reject with comment -> card 2 -> Play -> Keep / Reject -> Keep."""
    at = at_code_card(fake)
    first_play = card_button(at, "play").key
    card_button(at, "play").click().run()
    assert {"keep", "reject"} <= button_keys(at)

    comment_box = next(w for w in at.text_input if (w.key or "").startswith("reject_comment"))
    comment_box.set_value("darker please")
    code2 = CODE + "\nh1 >> play('-.-.')"
    fake.queue({**CONFIRM, "code": code2}, status="awaiting_confirmation", code=code2)
    card_button(at, "reject").click().run()
    assert last_resume(fake) == {"decision": "reject", "comment": "darker please"}

    # Card 2: fresh buttons with their own keys
    assert at.code[-1].value == code2
    assert {"play", "copy", "reject"} <= button_keys(at)
    assert card_button(at, "play").key != first_play

    card_button(at, "play").click().run()
    assert not at.exception
    assert fake.played == [CODE, code2]
    keys = button_keys(at)
    assert {"keep", "reject"} <= keys
    assert "play" not in keys and "copy" not in keys

    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "keep").click().run()
    assert last_resume(fake) == {"decision": "keep"}



# ---------------------------------------------------------------- page reload and history


def test_first_run_stops_running_runtime(fake: FakeAgent) -> None:
    fake.runtime = True  # A loop from a previous page is still playing
    at = start_app()
    assert fake.stops == 1

    at.run()  # Later reruns of the same browser session do not stop again
    assert fake.stops == 1


def test_first_run_without_runtime_does_not_stop(fake: FakeAgent) -> None:
    start_app()
    assert fake.stops == 0


def test_history_renders_decided_code_with_wrapped_lines(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()

    assistant = [m for m in at.chat_message if m.name == "assistant"]
    assert assistant, "the decided proposal is in the history"
    history_code = assistant[-1].code
    assert len(history_code) == 1
    assert history_code[0].value == CODE
    assert history_code[0].proto.wrap_lines is True
    assert history_code[0].proto.language == "python"
    assert "```" not in assistant[-1].markdown[0].value  # No Markdown code block any more


# ---------------------------------------------------------------- sessions (long-term memory)

T1 = SessionInfo("t1", "Hypnotic loop with kick and snare", "2026-11-15T09:00:00+00:00", "2026-11-15T09:30:00+00:00")
T2 = SessionInfo("t2", "Acid bassline", "2026-11-16T08:00:00+00:00", "2026-11-16T08:10:00+00:00")
UNTITLED = SessionInfo("t3", "", "2026-11-16T09:00:00+00:00", "2026-11-16T09:00:00+00:00")


def session_buttons(at: AppTest) -> dict[str, Any]:
    return {b.key.removeprefix("session_"): b for b in at.button if (b.key or "").startswith("session_")}


def test_sidebar_lists_saved_sessions(fake: FakeAgent) -> None:
    fake.sessions = [T2, T1, UNTITLED]
    at = start_app()

    buttons = session_buttons(at)
    assert list(buttons) == ["t2", "t1"]  # Newest first; never-used untitled sessions are hidden
    assert buttons["t1"].label.startswith("🔁 Hypnotic loop with kick and snare · ")  # Loop session
    assert [e.label for e in at.sidebar.expander if e.label.startswith("Sessions")] == ["Sessions (2)"]


def test_sidebar_without_sessions_shows_hint(fake: FakeAgent) -> None:
    at = start_app()
    assert session_buttons(at) == {}
    assert any("No saved sessions yet" in c.value for c in at.sidebar.caption)


def test_opening_a_session_restores_history_and_code_card(fake: FakeAgent) -> None:
    fake.sessions = [T1]
    fake.restored["t1"] = RestoredSession(
        messages=[
            {"role": "user", "text": "Hypnotic loop with kick and snare"},
            {"role": "assistant", "text": "First idea.", "code": "k1 >> play('x...', dur=1/4)"},
            {"role": "user", "text": "Add hats"},
        ],
        payload=CONFIRM,
        status="awaiting_confirm",
    )
    at = start_app()
    session_buttons(at)["t1"].click().run()

    assert not at.exception
    assert fake.created[-1]["thread_id"] == "t1"
    assert [m.markdown[0].value for m in at.chat_message] == [
        "Hypnotic loop with kick and snare",
        "First idea.",
        "Add hats",
    ]
    # The pending proposal is back as a code card
    assert any(c.value == CODE for c in at.code)
    assert card_button(at, "play") is not None
    assert at.chat_input[0].disabled
    # The open session is marked and cannot be opened again
    assert session_buttons(at)["t1"].disabled

    # Deciding resumes the reopened thread
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "copy").click().run()
    assert last_resume(fake) == {"decision": "copy"}


def test_opening_a_session_restores_pending_feedback(fake: FakeAgent) -> None:
    fake.sessions = [T1]
    fake.restored["t1"] = RestoredSession(
        messages=[{"role": "user", "text": "Kick"}], payload=FEEDBACK, status="awaiting_feedback"
    )
    fake.state["next_idea"] = IDEA
    at = start_app()
    session_buttons(at)["t1"].click().run()

    assert "try_next_idea" in button_keys(at)
    assert not at.chat_input[0].disabled


def test_opening_a_session_stops_playback_first(fake: FakeAgent) -> None:
    fake.sessions = [T1, T2]
    fake.restored["t2"] = RestoredSession(status="done")
    at = at_code_card(fake)
    card_button(at, "play").click().run()  # Something is playing
    fake.log.clear()

    session_buttons(at)["t2"].click().run()

    assert not at.exception
    assert fake.log == ["stop", "create", "restore"]
    assert any("Session finished" in s.value for s in at.success)


def test_rename_button_input_save_shows_the_new_title(fake: FakeAgent) -> None:
    fake.sessions = [T2, T1]
    at = start_app()
    at.button(key="rename_session_t1").click().run()

    field = at.text_input(key="rename_input_t1")
    assert field.value == "Hypnotic loop with kick and snare"  # Starts with the current name
    assert "rename_input_t2" not in {w.key for w in at.text_input}  # Only for that entry
    field.set_value("Late night **hypnotic**").run()
    at.button(key="rename_save_t1").click().run()

    assert not at.exception
    assert fake.renamed == [("t1", "Late night **hypnotic**")]
    assert fake.users[-1] == TEST_USER  # Only the logged-in user's session
    buttons = session_buttons(at)
    assert list(buttons) == ["t2", "t1"]  # Order unchanged
    assert buttons["t1"].label.startswith(r"🔁 Late night \*\*hypnotic\*\* · ")  # Escaped
    assert "rename_input_t1" not in {w.key for w in at.text_input}  # Form closed
    assert fake.created == []  # No session opened or created


def test_rename_cancel_and_empty_save(fake: FakeAgent) -> None:
    fake.sessions = [dataclasses.replace(T1, custom_title="Old name")]
    at = start_app()
    at.button(key="rename_session_t1").click().run()
    at.button(key="rename_cancel_t1").click().run()
    assert fake.renamed == []
    assert session_buttons(at)["t1"].label.startswith("🔁 Old name · ")

    at.button(key="rename_session_t1").click().run()
    assert at.text_input(key="rename_input_t1").value == "Old name"
    at.text_input(key="rename_input_t1").set_value("").run()
    at.button(key="rename_save_t1").click().run()
    assert fake.renamed == [("t1", "")]
    assert session_buttons(at)["t1"].label.startswith("🔁 Hypnotic loop with kick and snare · ")  # Default again


# ---------------------------------------------------------------- Step 48: mix review


def at_feedback(fake: FakeAgent) -> AppTest:
    """App after Play + Keep: the feedback panel shows."""
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "keep").click().run()
    return at


def test_mix_button_sends_the_mix_message(fake: FakeAgent) -> None:
    from renardo_loop_agent.plugins import mix_review

    fake.actions = [("mix_review", mix_review.register().action)]
    at = at_feedback(fake)
    button = at.button(key="plugin_action_mix_review")
    assert button.label == "🎚️ Mix"

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    button.click().run()
    assert not at.exception
    assert last_resume(fake) == {"feedback": "Check and fix the mix"}
    assert "Check and fix the mix" in [m.markdown[0].value for m in at.chat_message]


def test_mix_chat_phrase_goes_to_the_agent_as_feedback(fake: FakeAgent) -> None:
    at = at_feedback(fake)
    fake.queue(FEEDBACK, status="awaiting_feedback", events=[Event("reply", "reply", "The mix looks balanced.")])
    send(at, "mische den Loop")
    assert last_resume(fake) == {"feedback": "mische den Loop"}
    assert "The mix looks balanced." in [m.markdown[0].value for m in at.chat_message]


def test_no_mix_button_when_the_plugin_is_off(fake: FakeAgent) -> None:
    fake.actions = []
    at = at_feedback(fake)
    assert "plugin_action_mix_review" not in button_keys(at)


# ---------------------------------------------------------------- Step 47: rate limit


def test_rate_limited_chat_message_shows_a_warning_and_keeps_the_state(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "keep").click().run()
    chat_before = [m.markdown[0].value for m in at.chat_message]

    fake.queue_error(RateLimitExceededError(10, 42))
    send(at, "Add hats")

    assert any("Rate limit reached" in w.value and "42 s" in w.value for w in at.warning)
    assert not any("Rate limit" in e.value for e in at.error)  # A warning, not a failed session
    assert [m.markdown[0].value for m in at.chat_message] == chat_before  # "Add hats" taken back
    assert "try_next_idea" in button_keys(at)  # Still waiting for feedback
    assert not at.chat_input[0].disabled

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)  # Sending again works
    send(at, "Add hats")
    assert last_resume(fake) == {"feedback": "Add hats"}
    assert not any("Rate limit" in w.value for w in at.warning)  # Shown once


def test_rate_limited_reject_keeps_the_code_card(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    chat_before = [m.markdown[0].value for m in at.chat_message]
    fake.queue_error(RateLimitExceededError(10, 5))
    card_button(at, "reject").click().run()

    assert any("Rate limit reached" in w.value for w in at.warning)
    assert any(c.value == CODE for c in at.code)  # The proposal is still there
    assert card_button(at, "reject") is not None
    assert [m.markdown[0].value for m in at.chat_message] == chat_before
    assert at.session_state["status"] == "awaiting_confirm"


# ---------------------------------------------------------------- Step 51: sidebar and playback bar


def many_sessions(count: int) -> list[SessionInfo]:
    """`count` titled sessions, newest first (s00 is the newest)."""
    return [
        SessionInfo(f"s{i:02d}", f"Loop {i:02d}", "2026-11-20T09:00:00+00:00", f"2026-11-21T{23 - i:02d}:00:00+00:00")
        for i in range(count)
    ]


def sessions_expander(at: AppTest) -> Any:
    [expander] = [e for e in at.sidebar.expander if e.label.startswith("Sessions")]
    return expander


def test_sessions_are_in_an_expander_expanded_without_an_open_session(fake: FakeAgent) -> None:
    fake.sessions = [T2, T1]
    at = start_app()
    expander = sessions_expander(at)
    assert expander.label == "Sessions (2)"
    assert expander.proto.expanded is True  # No open session yet
    assert set(session_buttons(at)) == {"t2", "t1"}

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "Make a raw techno kick")  # Now a session is open
    assert sessions_expander(at).proto.expanded is False


def test_eight_newest_sessions_then_show_all(fake: FakeAgent) -> None:
    fake.sessions = many_sessions(11)
    at = start_app()
    assert sessions_expander(at).label == "Sessions (11)"
    assert list(session_buttons(at)) == [f"s{i:02d}" for i in range(8)]
    toggle = at.toggle(key="sessions_show_all")
    assert toggle.label == "Show all (11)"

    toggle.set_value(True).run()
    assert list(session_buttons(at)) == [f"s{i:02d}" for i in range(11)]
    # Rename and delete still work for an entry beyond the first eight
    at.button(key="rename_session_s10").click().run()
    at.text_input(key="rename_input_s10").set_value("Old jam").run()
    at.button(key="rename_save_s10").click().run()
    assert fake.renamed == [("s10", "Old jam")]
    at.button(key="delete_session_s09").click().run()
    at.button(key="delete_yes_s09").click().run()
    assert fake.deleted == ["s09"]


def test_no_show_all_toggle_for_eight_or_fewer(fake: FakeAgent) -> None:
    fake.sessions = many_sessions(8)
    at = start_app()
    assert len(session_buttons(at)) == 8
    assert not [t for t in at.toggle if t.key == "sessions_show_all"]


def test_open_session_beyond_the_first_eight_stays_visible_and_highlighted(fake: FakeAgent) -> None:
    fake.sessions = many_sessions(10)
    fake.restored["s09"] = RestoredSession(messages=[{"role": "user", "text": "Loop 09"}], status="done")
    at = start_app()
    at.toggle(key="sessions_show_all").set_value(True).run()
    session_buttons(at)["s09"].click().run()
    at.toggle(key="sessions_show_all").set_value(False).run()

    buttons = session_buttons(at)
    assert list(buttons) == [*(f"s{i:02d}" for i in range(8)), "s09"]
    assert buttons["s09"].disabled and buttons["s09"].proto.type == "primary"


def test_playback_bar_is_hidden_until_something_played(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    assert "stop" not in button_keys(at) and "play_again" not in button_keys(at)

    card_button(at, "play").click().run()
    assert "stop" in button_keys(at)
    assert "stop" not in {b.key for b in at.sidebar.button}  # In the main area, not the sidebar
    assert "record_loop" in button_keys(at)  # The loop recorder is part of the bar

    at.button(key="stop").click().run()
    assert {"stop", "play_again"} <= button_keys(at)  # A loop was played: the bar stays


def test_playback_bar_shows_while_the_runtime_is_up(fake: FakeAgent) -> None:
    """E.g. after a section preview that played through the graph."""
    fake.runtime = True
    at = start_app()
    assert "stop" in button_keys(at)
    assert "play_again" not in button_keys(at)  # No loop yet


def test_playback_bar_is_reset_by_a_new_session(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    card_button(at, "play").click().run()
    at.button(key="new_session").click().run()
    assert "stop" not in button_keys(at)


def test_new_session_creates_a_new_thread(fake: FakeAgent) -> None:
    at = start_app()
    at.button(key="new_session").click().run()
    assert fake.created[-1]["thread_id"] is None


# ---------------------------------------------------------------- Step 45: one session per conversation


def test_chat_after_a_failed_turn_continues_the_same_session(fake: FakeAgent) -> None:
    """The live-test bug: after a failed turn the next chat message started a new thread."""
    at = start_app()
    fake.queue(None, status="failed", last_error="This loop is identical to a recent one.")
    send(at, "Make a pentatonic bassline")
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "Add a soft snare with ghost notes")

    assert len(fake.created) == 1  # No second session
    assert fake.inputs[0] == {"text": "Make a pentatonic bassline", "play_enabled": True}
    assert fake.inputs[1] == {"continue": "Add a soft snare with ghost notes", "thread_id": "fake"}
    assert [m.markdown[0].value for m in at.chat_message][:2] == [
        "Make a pentatonic bassline",
        "Add a soft snare with ghost notes",
    ]


def test_chat_after_done_continues_the_same_session(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    card_button(at, "play").click().run()  # Real UI flow: Keep appears only after the preview
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "keep").click().run()
    assert last_resume(fake) == {"decision": "keep"}
    fake.queue(None, status="done")
    at.button(key="done").click().run()

    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "Add a subtle pad")
    assert len(fake.created) == 1
    assert fake.inputs[-1] == {"continue": "Add a subtle pad", "thread_id": "fake"}


def test_opened_failed_session_continues_in_that_session(fake: FakeAgent) -> None:
    fake.sessions = [T1]
    fake.history_threads = {"t1"}
    fake.restored["t1"] = RestoredSession(
        messages=[{"role": "user", "text": "Kick"}], status="failed", last_error="boom"
    )
    at = start_app()
    session_buttons(at)["t1"].click().run()
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "Try again with hats")

    assert [c["thread_id"] for c in fake.created] == ["t1"]
    assert fake.inputs[-1] == {"continue": "Try again with hats", "thread_id": "t1"}


def test_new_session_then_prompt_starts_a_fresh_thread(fake: FakeAgent) -> None:
    at = start_app()
    fake.queue(None, status="failed", last_error="boom")
    send(at, "Make a kick")
    at.button(key="new_session").click().run()
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    send(at, "Make an acid bass")

    assert len(fake.created) == 2
    assert fake.created[-1]["thread_id"] is None
    assert fake.inputs[-1] == {"text": "Make an acid bass", "play_enabled": True}  # A first message again


# ---------------------------------------------------------------- your taste / clear memory

TASTE = TasteProfile(
    kept_count=4,
    top_styles=[("hypnotic", 3), ("acid", 1)],
    top_instruments=[("kick", 4), ("hihat", 3), ("bass", 2)],
    examples=[{"code": CODE, "style": "hypnotic"}],
)


def sidebar_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.sidebar.markdown) + "\n".join(c.value for c in at.sidebar.caption)


def test_taste_section_shows_the_profile(fake: FakeAgent) -> None:
    fake.taste = TASTE
    at = start_app()
    text = sidebar_text(at)
    assert any(h.value == "Your taste" for h in at.sidebar.header)
    assert "**4** kept loops" in text
    assert "Styles: hypnotic (3), acid (1)" in text
    assert "Instruments: kick (4), hihat (3), bass (2)" in text


def test_taste_section_hint_when_empty(fake: FakeAgent) -> None:
    at = start_app()
    assert "Keep loops you like and the agent learns your taste." in sidebar_text(at)


def test_clear_memory_needs_confirmation(fake: FakeAgent) -> None:
    fake.taste = TASTE
    at = start_app()
    at.button(key="clear_memory").click().run()

    assert fake.cleared == 0  # Only asked
    assert any("Sessions stay" in w.value for w in at.sidebar.warning)
    at.button(key="clear_memory_cancel").click().run()
    assert fake.cleared == 0
    assert "clear_memory" in button_keys(at)

    at.button(key="clear_memory").click().run()
    at.button(key="clear_memory_yes").click().run()
    assert not at.exception
    assert fake.cleared == 1
    assert "Keep loops you like" in sidebar_text(at)
    assert "clear_memory_yes" not in button_keys(at)


# ---------------------------------------------------------------- delete sessions


def test_delete_needs_confirmation_and_cancel_does_nothing(fake: FakeAgent) -> None:
    fake.sessions = [T1, T2]
    at = start_app()
    at.button(key="delete_session_t1").click().run()

    assert fake.deleted == []
    assert any("Kept loops and your taste stay" in w.value for w in at.sidebar.warning)
    at.button(key="delete_cancel_t1").click().run()

    assert fake.deleted == []
    assert "delete_yes_t1" not in button_keys(at)
    assert list(session_buttons(at)) == ["t1", "t2"]


def test_delete_other_session_keeps_the_open_one(fake: FakeAgent) -> None:
    fake.sessions = [T1, T2]
    at = at_code_card(fake)  # Open session "fake" with a pending card
    creates = len(fake.created)
    at.button(key="delete_session_t2").click().run()
    at.button(key="delete_yes_t2").click().run()

    assert not at.exception
    assert fake.deleted == ["t2"]
    assert list(session_buttons(at)) == ["t1"]  # Other sessions stay
    assert len(fake.created) == creates  # No new session
    assert at.code[0].value == CODE  # The open session's card is still there
    assert fake.stops == 0


def test_deleting_the_open_session_starts_a_new_one(fake: FakeAgent) -> None:
    fake.sessions = [T1]
    fake.restored["t1"] = RestoredSession(messages=[{"role": "user", "text": "Old prompt"}], status="done")
    at = start_app()
    session_buttons(at)["t1"].click().run()  # Open t1
    assert [m.markdown[0].value for m in at.chat_message] == ["Old prompt"]
    fake.log.clear()

    at.button(key="delete_session_t1").click().run()
    at.button(key="delete_yes_t1").click().run()

    assert not at.exception
    assert fake.log == ["stop", "create", "delete t1"]  # Playback stopped, new session, then delete
    assert fake.created[-1]["thread_id"] is None
    assert len(at.chat_message) == 0  # Fresh, empty chat
    assert "t1" not in session_buttons(at)


def test_delete_keeps_taste(fake: FakeAgent) -> None:
    fake.sessions = [T1]
    fake.taste = TASTE
    at = start_app()
    at.button(key="delete_session_t1").click().run()
    at.button(key="delete_yes_t1").click().run()
    assert fake.cleared == 0
    assert "**4** kept loops" in sidebar_text(at)


# ---------------------------------------------------------------- arrangement mode

ARR_SECTIONS = [
    {"name": "main", "bars": 48, "layers": ["kick", "hihat"], "kick_rule": "four_on_floor", "notes": ""},
    {"name": "breakdown", "bars": 16, "layers": ["hihat"], "kick_rule": "none", "notes": ""},
    {"name": "main", "bars": 32, "layers": ["kick", "bass"], "kick_rule": "four_on_floor", "notes": ""},
]
ARR_PLAN = {"style": "hypnotic", "bpm": 130, "minutes": 3.0, "sections": ARR_SECTIONS}
SECTION_ONE = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
SECTION_TWO = 'h1 >> play("-.-.", dur=1/4)'
SECTION_THREE = 'k1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'


def plan_payload(errors: list[str] | None = None) -> dict[str, Any]:
    timing = [
        {"index": 1, "name": "main", "start_bar": 1, "end_bar": 48, "start_s": 0.0, "duration_s": 88.6},
        {"index": 2, "name": "breakdown", "start_bar": 49, "end_bar": 64, "start_s": 88.6, "duration_s": 29.5},
        {"index": 3, "name": "main", "start_bar": 65, "end_bar": 96, "start_s": 118.2, "duration_s": 59.1},
    ]
    return {"type": "plan", "plan": ARR_PLAN, "timing": timing, "explanation": "Groove, break, groove.", "errors": errors or []}


def arrangement_values(index: int, codes: list[str], status: str = "awaiting_confirmation", **extra: Any) -> dict[str, Any]:
    return {
        "mode": "arrange",
        "status": status,
        "plan": ARR_PLAN,
        "plan_explanation": "Groove, break, groove.",
        "section_index": index,
        "section_codes": codes,
        "section_stops": [[] for _ in codes],
        **extra,
    }


def arrangement_app(fake: FakeAgent) -> AppTest:
    """App switched to arrangement mode (new session, start form)."""
    at = start_app()
    at.radio(key="mode").set_value("Arrangement").run()
    assert not at.exception
    return at


def at_section(fake: FakeAgent, payload: dict[str, Any] | None, values: dict[str, Any], infos: list[str] | None = None) -> AppTest:
    """Arrangement mode with a given interrupt payload and graph state."""
    at = arrangement_app(fake)
    fake.values = values
    at.session_state["payload"] = payload
    at.session_state["infos"] = infos or []
    at.run()
    assert not at.exception
    return at


def keyed(at: AppTest, prefix: str) -> Any:
    """The one button whose key starts with `prefix` (section card keys end with the card id)."""
    matches = [b for b in at.button if b.key and b.key.startswith(prefix)]
    assert len(matches) == 1, f"expected one {prefix!r} button, found {[b.key for b in matches]}"
    return matches[0]


def test_switching_to_arrangement_stops_music_and_starts_a_new_session(fake: FakeAgent) -> None:
    at = at_code_card(fake)  # A loop session exists
    created = len(fake.created)
    at.radio(key="mode").set_value("Arrangement").run()
    assert not at.exception
    assert len(fake.created) == created + 1
    assert fake.log[-2:] == ["stop", "create"]  # Music stopped before the new session
    assert at.button(key="arr_plan") is not None
    assert at.selectbox(key="arr_style").value in load_templates()
    assert at.slider(key="arr_minutes").value == 6
    assert not at.chat_input  # No loop chat in arrangement mode

    at.radio(key="mode").set_value("Loop").run()
    assert len(fake.created) == created + 2
    assert at.chat_input


def test_start_form_plans_with_own_bpm(fake: FakeAgent) -> None:
    at = arrangement_app(fake)
    at.selectbox(key="arr_style").set_value("acid")
    at.slider(key="arr_minutes").set_value(4)
    at.checkbox(key="arr_custom_bpm").check().run()
    at.number_input(key="arr_bpm").set_value(140)
    fake.queue(plan_payload(), status="awaiting_plan")
    at.button(key="arr_plan").click().run()
    assert not at.exception
    graph_input = fake.inputs[-1]
    assert graph_input["mode"] == "arrange"
    assert graph_input["arrange_request"] == {"style": "acid", "minutes": 4.0, "bpm": 140, "block_bars": 16, "form": "standard"}


def test_start_form_plans_with_the_chosen_form(fake: FakeAgent) -> None:
    """Step 76: the Form dropdown (labels, Standard first) reaches the request and the chat line."""
    at = arrangement_app(fake)
    box = at.selectbox(key="arr_form")
    assert box.value == "standard"
    assert box.options == ["Standard", "Rolling DJ tool", "Peak time", "Long journey", "Short edit"]
    box.set_value("long_journey").run()
    assert any("Your length is 6 min" in c.value for c in at.caption)  # Typical length: 8-10 min
    at.selectbox(key="arr_style").set_value("deep")
    fake.queue(plan_payload(), status="awaiting_plan")
    at.button(key="arr_plan").click().run()
    assert not at.exception
    assert fake.inputs[-1]["arrange_request"]["form"] == "long_journey"
    assert any("(Long journey)" in m["text"] for m in at.session_state["messages"])


def test_plan_is_shown_and_approved(fake: FakeAgent) -> None:
    at = arrangement_app(fake)
    fake.queue(plan_payload(), status="awaiting_plan")
    at.button(key="arr_plan").click().run()
    assert at.dataframe  # The plan table
    assert any("Groove, break, groove." in m.value for m in at.markdown)
    for key in ("plan_approve", "plan_edit", "plan_reject"):
        assert at.button(key=key) is not None

    fake.values = arrangement_values(0, [])
    fake.queue({**CONFIRM, "code": SECTION_ONE, "played": False}, status="awaiting_confirmation")
    at.button(key="plan_approve").click().run()
    assert not at.exception
    assert last_resume(fake) == {"action": "approve"}
    assert any(code.value == SECTION_ONE for code in at.code)
    assert keyed(at, "section_keep_0_") is not None


def test_plan_reject_sends_the_comment(fake: FakeAgent) -> None:
    at = at_section(fake, plan_payload(), {})
    at.text_input(key="plan_reject_comment").set_value("longer breakdown")
    fake.queue(plan_payload(), status="awaiting_plan")
    at.button(key="plan_reject").click().run()
    assert last_resume(fake) == {"action": "reject", "comment": "longer breakdown"}


def test_plan_editor_shows_errors_of_an_invalid_plan(fake: FakeAgent) -> None:
    at = at_section(fake, plan_payload(), {})
    at.button(key="plan_edit").click().run()
    assert not at.exception
    assert at.button(key="plan_apply") is not None
    # No 'main' section: reported, nothing is sent. Step 73: 16 bars are not "too short", the
    # length follows the bars
    at.session_state["plan_draft"] = [{"name": "intro", "bars": 16, "layers": ["pad"], "kick_rule": "none"}]
    at.run()
    inputs = len(fake.inputs)
    at.button(key="plan_apply").click().run()
    assert not at.exception
    errors = " ".join(e.value for e in at.error)
    assert "at least one 'main' section" in errors
    assert "too short" not in errors
    assert len(fake.inputs) == inputs


def test_plan_editor_sends_a_valid_edit(fake: FakeAgent) -> None:
    at = at_section(fake, plan_payload(), {})
    at.button(key="plan_edit").click().run()
    fake.values = arrangement_values(0, [])
    fake.queue({**CONFIRM, "code": SECTION_ONE, "played": False}, status="awaiting_confirmation")
    at.button(key="plan_apply").click().run()
    assert not at.exception
    resume = last_resume(fake)
    assert resume["action"] == "edit"
    assert [s["name"] for s in resume["plan"]["sections"]] == ["main", "breakdown", "main"]


def test_section_cards_show_done_current_and_pending(fake: FakeAgent) -> None:
    payload = {**CONFIRM, "code": SECTION_TWO, "explanation": "Hats only.", "played": False}
    values = arrangement_values(1, [SECTION_ONE], section_comments=["remove the kick"])
    at = at_section(fake, payload, values, infos=["kick line restored from previous section"])
    codes = [code.value for code in at.code]
    assert SECTION_ONE in codes and SECTION_TWO in codes
    assert all(code.proto.wrap_lines for code in at.code)
    assert any(info.value == "kick line restored from previous section" for info in at.info)
    assert any("1. remove the kick" in caption.value for caption in at.caption)
    assert "Section 2/3" in at.get("progress")[0].proto.text

    at.button(key="play_section_0").click().run()
    assert fake.played_sections == [0]


def test_arrangement_progress_shows_the_plan_tempo(fake: FakeAgent) -> None:
    """Step 58: the sections play at the plan's tempo; the progress says so."""
    payload = {**CONFIRM, "code": SECTION_TWO, "explanation": "Hats only.", "played": False}
    at = at_section(fake, payload, arrangement_values(1, [SECTION_ONE]))
    assert "⏱ Tempo: 130 BPM - from the plan" in [c.value for c in at.caption]


def test_section_keep_and_reject(fake: FakeAgent) -> None:
    payload = {**CONFIRM, "code": SECTION_TWO, "played": False}
    at = at_section(fake, payload, arrangement_values(1, [SECTION_ONE]))
    fake.queue({**CONFIRM, "code": SECTION_THREE, "played": False}, status="awaiting_confirmation")
    keyed(at, "section_keep_1_").click().run()
    assert last_resume(fake) == {"decision": "keep"}

    at = at_section(fake, payload, arrangement_values(1, [SECTION_ONE]))
    at.text_input(key=keyed(at, "section_reject_1_").key.replace("section_reject", "section_reject_comment")).set_value("no hats")
    fake.queue({**CONFIRM, "code": SECTION_TWO, "played": False}, status="awaiting_confirmation")
    keyed(at, "section_reject_1_").click().run()
    assert last_resume(fake) == {"decision": "reject", "comment": "no hats"}


def test_section_play_then_play_again(fake: FakeAgent) -> None:
    payload = {**CONFIRM, "code": SECTION_TWO, "played": False}
    at = at_section(fake, payload, arrangement_values(1, [SECTION_ONE]))
    assert keyed(at, "section_play_1_").label == "▶ Play"
    fake.queue({**payload, "played": True}, status="awaiting_confirmation")
    keyed(at, "section_play_1_").click().run()
    assert last_resume(fake) == {"decision": "play"}
    assert keyed(at, "section_play_1_").label == "▶ Play again"


def test_failed_section_offers_retry_and_quit(fake: FakeAgent) -> None:
    payload = {"type": "section_failed", "error": "Imports are not allowed", "section": 2}
    at = at_section(fake, payload, arrangement_values(1, [SECTION_ONE], status="section_failed"))
    assert any("Imports are not allowed" in e.value for e in at.error)
    at.text_input(key=keyed(at, "retry_section_1_").key.replace("retry_section", "retry_comment")).set_value("simpler")
    fake.queue({**CONFIRM, "code": SECTION_TWO, "played": False}, status="awaiting_confirmation")
    keyed(at, "retry_section_1_").click().run()
    assert last_resume(fake) == {"action": "retry", "comment": "simpler"}

    at = at_section(fake, payload, arrangement_values(1, [SECTION_ONE], status="section_failed"))
    created = len(fake.created)
    keyed(at, "quit_arrangement_1_").click().run()
    assert len(fake.created) == created + 1  # Fresh session, the old one stays in the list


def test_finished_arrangement_offers_both_downloads(fake: FakeAgent) -> None:
    values = arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done")
    at = at_section(fake, None, values)
    assert any("Arrangement finished" in s.value for s in at.success)
    downloads = at.get("download_button")
    labels = {d.proto.label for d in downloads}
    assert {"Download JSON", "Download .py"} <= labels


def test_partial_export_while_building(fake: FakeAgent) -> None:
    at = at_section(fake, {**CONFIRM, "code": SECTION_TWO, "played": False}, arrangement_values(1, [SECTION_ONE]))
    assert {"Download JSON", "Download .py"} <= {d.proto.label for d in at.get("download_button")}
    assert any("Partial export" in c.value for c in at.caption)


def test_opening_an_arrangement_session_switches_to_arrangement_mode(fake: FakeAgent) -> None:
    fake.sessions = [SessionInfo(thread_id="arr1", title="Plan a 3-minute hypnotic track", created_at="2026-11-16T09:00:00+00:00", updated_at="2026-11-16T09:30:00+00:00")]
    payload = {"type": "section_failed", "error": "boom", "section": 2}
    fake.restored["arr1"] = RestoredSession(
        messages=[{"role": "user", "text": "Plan a 3-minute hypnotic track"}],
        payload=payload,
        status="section_failed",
        last_error="boom",
        arrangement={"mode": "arrange"},
    )
    fake.values = arrangement_values(1, [SECTION_ONE], status="section_failed")
    at = start_app()
    at.button(key="session_arr1").click().run()
    assert not at.exception
    assert at.radio(key="mode").value == "Arrangement"
    assert any("boom" in e.value for e in at.error)
    assert keyed(at, "retry_section_1_") is not None


# ---------------------------------------------------------------- Decision 36: plan editor and play errors


def test_plan_editor_removes_kick_from_a_no_kick_section(fake: FakeAgent) -> None:
    at = at_section(fake, plan_payload(), {})
    at.button(key="plan_edit").click().run()
    draft = [
        {"name": "main", "bars": 48, "layers": ["kick", "hihat"], "kick_rule": "four_on_floor"},
        {"name": "breakdown", "bars": 16, "layers": ["kick", "hihat"], "kick_rule": "none"},
        {"name": "main", "bars": 32, "layers": ["kick", "bass"], "kick_rule": "four_on_floor"},
    ]
    at.session_state["plan_draft"] = draft
    at.run()
    fake.values = arrangement_values(0, [])
    fake.queue({**CONFIRM, "code": SECTION_ONE, "played": False}, status="awaiting_confirmation")
    at.button(key="plan_apply").click().run()
    assert not at.exception
    resume = last_resume(fake)
    assert resume["action"] == "edit"
    assert resume["plan"]["sections"][1]["layers"] == ["hihat"]  # No error, kick removed
    assert any("Removed 'kick' from the layers of section 2" in info.value for info in at.info)
    assert not at.error


def test_section_card_shows_a_play_error(fake: FakeAgent) -> None:
    error = "ERROR: SuperCollider server is not running – run Renardo.start; in SuperCollider and try again."
    payload = {**CONFIRM, "code": SECTION_TWO, "played": False, "play_error": error}
    at = at_section(fake, payload, arrangement_values(1, [SECTION_ONE]))
    assert any(e.value == error for e in at.error)
    assert keyed(at, "section_play_1_").label == "▶ Play"


def test_play_section_error_is_shown(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    error = "ERROR: SuperCollider server is not running – run Renardo.start; in SuperCollider and try again."
    monkeypatch.setattr(session_mod, "play_section", lambda session, index: error)
    at = at_section(fake, {**CONFIRM, "code": SECTION_TWO, "played": False}, arrangement_values(1, [SECTION_ONE]))
    at.button(key="play_section_0").click().run()
    assert any(e.value == error for e in at.error)


# ---------------------------------------------------------------- auto-play and recording


class IdlePlayer:
    """Stands in for autoplay.player in the UI: records start / cancel, never runs."""

    def __init__(self, error: str | None = None) -> None:
        self.error = error
        self.started: list[Any] = []
        self.cancelled = 0
        self.running = False

    def start(self, cues: Any, on_finish: Any = None) -> str | None:
        self.started.append(cues)
        return self.error

    def cancel(self) -> None:
        self.cancelled += 1

    def status(self) -> Any:
        from renardo_loop_agent.music.autoplay import Status

        return Status()


class DoneRecording:
    """A finished recording with real (tiny) files."""

    def __init__(self, folder: Path, warnings: list[str] | None = None) -> None:
        import threading

        from renardo_loop_agent.music.recording import RecordingResult

        folder.mkdir(parents=True, exist_ok=True)
        wav, mp3 = folder / "take.wav", folder / "take.mp3"
        wav.write_bytes(b"RIFF....WAVE")
        mp3.write_bytes(b"ID3")
        self.path = folder / "take.aiff"
        self.done = threading.Event()
        self.done.set()
        self.result = RecordingResult(files=[wav, mp3], warnings=warnings or [])

    def cancel(self) -> None:
        pass


@pytest.fixture(autouse=True)
def native_save_dialog(monkeypatch: pytest.MonkeyPatch) -> None:
    """The recording UI shows the native Save buttons (as on macOS), whatever the test machine is."""
    from renardo_loop_agent.ui import save_dialog

    monkeypatch.setattr(save_dialog, "available", lambda *args, **kwargs: True)


@pytest.fixture
def idle_player(monkeypatch: pytest.MonkeyPatch) -> IdlePlayer:
    from renardo_loop_agent.music import autoplay

    player = IdlePlayer()
    monkeypatch.setattr(autoplay, "player", player)
    return player


def test_perform_buttons_appear_from_one_finished_section(fake: FakeAgent, idle_player: IdlePlayer) -> None:
    payload = {**CONFIRM, "code": SECTION_ONE, "played": False}
    at = at_section(fake, payload, arrangement_values(0, []))
    assert not [b for b in at.button if b.key in ("auto_play", "record_arrangement", "perf_stop")]

    at = at_section(fake, {**CONFIRM, "code": SECTION_TWO, "played": False}, arrangement_values(1, [SECTION_ONE]))
    for key in ("auto_play", "record_arrangement", "perf_stop"):
        assert at.button(key=key) is not None
    assert at.button(key="perf_stop").disabled  # Nothing runs yet


def test_auto_play_button_starts_the_player(fake: FakeAgent, idle_player: IdlePlayer) -> None:
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="auto_play").click().run()
    assert not at.exception
    [cues] = idle_player.started
    assert [cue.code.splitlines()[-1] for cue in cues][:1] == [SECTION_ONE.splitlines()[-1]]


def test_auto_play_error_is_shown(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.music import autoplay

    monkeypatch.setattr(autoplay, "player", IdlePlayer(error="SuperCollider server is not running – run Renardo.start;"))
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="auto_play").click().run()
    assert any("SuperCollider server is not running" in e.value for e in at.error)


def test_record_arrangement_offers_downloads_and_audio(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from renardo_loop_agent.music import recording

    monkeypatch.setattr(recording, "record_arrangement", lambda values: DoneRecording(tmp_path, ["lameenc note"]))
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="record_arrangement").click().run()
    assert not at.exception
    assert {b.label for b in save_buttons(at)} == {"Save WAV…", "Save MP3…"}
    assert recording_downloads(at) == []  # No browser downloads on macOS
    assert at.get("audio")
    assert any(w.value == "lameenc note" for w in at.warning)


def test_record_arrangement_error_is_shown(fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.music import recording

    def refuse(values: Any) -> Any:
        raise recording.RecordingError("SuperCollider server is not running")

    monkeypatch.setattr(recording, "record_arrangement", refuse)
    at = at_section(fake, None, arrangement_values(1, [SECTION_ONE]))
    at.button(key="record_arrangement").click().run()
    assert any("SuperCollider server is not running" in e.value for e in at.error)


RECORDING_DOWNLOAD_KEY = "_recording_download_"  # ui_recording fallback: f"{key_prefix}_download_{kind}"
RECORDING_SAVE_KEY = "_recording_save_"  # ui_recording: f"{key_prefix}_save_{kind}"


def save_buttons(at: AppTest) -> list[Any]:
    """The "Save WAV…" / "Save MP3…" buttons of a finished recording."""
    return [b for b in at.button if RECORDING_SAVE_KEY in (b.key or "")]


def recording_downloads(at: AppTest) -> list[Any]:
    """Only the recording download buttons (arrangement_recording_download_wav, ...), not the
    export buttons (JSON, .py). A widget key ends the element id."""
    return [
        d
        for d in at.get("download_button")
        if RECORDING_DOWNLOAD_KEY in (getattr(d, "key", None) or d.proto.id)
    ]


def test_record_arrangement_error_hides_audio_and_downloads_of_the_previous_take(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A RecordingError on the next take: only st.error, no player or downloads of the old take."""
    from renardo_loop_agent.music import recording

    monkeypatch.setattr(recording, "record_arrangement", lambda values: DoneRecording(tmp_path))
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="record_arrangement").click().run()
    assert at.get("audio")  # The first take worked
    # The filter finds the Save buttons, so the empty list below means they are gone
    assert {b.label for b in save_buttons(at)} == {"Save WAV…", "Save MP3…"}

    def refuse(values: Any) -> Any:
        raise recording.RecordingError("SuperCollider did not finish writing the recording")

    monkeypatch.setattr(recording, "record_arrangement", refuse)
    at.button(key="record_arrangement").click().run()
    assert not at.exception
    assert any("did not finish writing" in e.value for e in at.error)
    assert not at.get("audio")
    assert save_buttons(at) == []


def test_failed_recording_result_shows_only_the_error(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A recording that ends with an error (e.g. empty AIFF kept on disk): no player, no downloads."""
    from renardo_loop_agent.music import recording

    def failed(values: Any) -> DoneRecording:
        rec = DoneRecording(tmp_path)
        rec.result.error = recording.EMPTY_RECORDING
        return rec

    monkeypatch.setattr(recording, "record_arrangement", failed)
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="record_arrangement").click().run()
    assert not at.exception
    assert any(e.value == recording.EMPTY_RECORDING for e in at.error)
    assert not at.get("audio")
    assert save_buttons(at) == []


def test_unexpected_recording_error_is_shown_and_logged(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Not a RecordingError (e.g. a bug): still a clear st.error and a traceback in the log."""
    from renardo_loop_agent.music import recording

    def broken(values: Any) -> Any:
        raise RuntimeError("thread exploded")

    monkeypatch.setattr(recording, "record_arrangement", broken)
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="record_arrangement").click().run()
    assert not at.exception
    assert any("RuntimeError: thread exploded" in e.value for e in at.error)
    assert any(r.exc_info is not None and r.levelname == "ERROR" for r in caplog.records)


def test_recording_thread_error_is_shown(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The background thread ended with an exception (Recording._complete's error result)."""
    from renardo_loop_agent.music import recording

    def failed(values: Any) -> DoneRecording:
        rec = DoneRecording(tmp_path)
        rec.result.error = "Recording failed (RuntimeError: boom). Details are in the terminal."
        rec.result.files = []
        return rec

    monkeypatch.setattr(recording, "record_arrangement", failed)
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="record_arrangement").click().run()
    assert any("RuntimeError: boom" in e.value for e in at.error)


def test_finished_recording_without_result_is_not_silent(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from renardo_loop_agent.music import recording
    from renardo_loop_agent.ui import recording as ui_recording

    def no_result(values: Any) -> DoneRecording:
        rec = DoneRecording(tmp_path)
        rec.result = None
        return rec

    monkeypatch.setattr(recording, "record_arrangement", no_result)
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="record_arrangement").click().run()
    assert any(e.value == ui_recording.NO_RESULT for e in at.error)


def test_new_browser_session_shows_the_latest_recording(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The result of a recording outlives the browser session that started it (reload)."""
    from renardo_loop_agent.music import recording

    monkeypatch.setattr(recording, "_latest", DoneRecording(tmp_path))
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    assert {b.label for b in save_buttons(at)} == {"Save WAV…", "Save MP3…"}


def test_perform_area_has_no_recordings_list(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Earlier files in outputs/recordings are not listed (and never touched): nothing is offered
    for download without a recording of this session."""
    from renardo_loop_agent.agent import tools

    monkeypatch.setattr(tools, "TRACKS_DIR", tmp_path / "outputs")
    folder = tmp_path / "outputs" / "recordings"
    folder.mkdir(parents=True)
    (folder / "old_take.wav").write_bytes(b"x" * 2048)
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    assert not any("Recordings" in m.value for m in at.markdown)
    assert not any("old_take.wav" in c.value for c in at.caption)
    assert save_buttons(at) == [] and recording_downloads(at) == []
    assert (folder / "old_take.wav").read_bytes() == b"x" * 2048


def recorded_app(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AppTest:
    """A finished arrangement take whose files lie in the (test) temp recordings folder."""
    from renardo_loop_agent.music import recording

    monkeypatch.setattr(recording, "_temp_dir", tmp_path)
    monkeypatch.setattr(recording, "record_arrangement", lambda values: DoneRecording(tmp_path / "take1"))
    at = at_section(fake, None, arrangement_values(3, [SECTION_ONE, SECTION_TWO, SECTION_THREE], status="arrangement_done"))
    at.button(key="record_arrangement").click().run()
    assert not at.exception
    return at


def test_save_button_opens_the_dialog_and_reports_the_path(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from renardo_loop_agent.ui import save_dialog

    asked: list[Path] = []
    monkeypatch.setattr(save_dialog, "save_as", lambda path: asked.append(path) or Path("/Users/me/Music/set.wav"))
    at = recorded_app(fake, monkeypatch, tmp_path)
    at.button(key="arrangement_recording_save_wav").click().run()
    assert asked == [tmp_path / "take1" / "take.wav"]
    assert any(s.value == "Saved to /Users/me/Music/set.wav" for s in at.success)


def test_cancelled_save_shows_an_info(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from renardo_loop_agent.ui import recording as ui_recording
    from renardo_loop_agent.ui import save_dialog

    monkeypatch.setattr(save_dialog, "save_as", lambda path: None)
    at = recorded_app(fake, monkeypatch, tmp_path)
    at.button(key="arrangement_recording_save_mp3").click().run()
    assert any(i.value == ui_recording.CANCELLED_TEXT for i in at.info)
    # Only the save message must be missing; "Arrangement finished" is also a success box
    assert not any("Saved to" in s.value for s in at.success)


def test_failed_save_shows_an_error(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from renardo_loop_agent.ui import save_dialog

    def broken(path: Path) -> Path:
        raise save_dialog.SaveDialogError("The Save dialog failed: -1700")

    monkeypatch.setattr(save_dialog, "save_as", broken)
    at = recorded_app(fake, monkeypatch, tmp_path)
    at.button(key="arrangement_recording_save_wav").click().run()
    assert any("Saving failed: The Save dialog failed: -1700" in e.value for e in at.error)


def test_without_macos_the_files_are_offered_as_downloads(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from renardo_loop_agent.ui import recording as ui_recording
    from renardo_loop_agent.ui import save_dialog

    monkeypatch.setattr(save_dialog, "available", lambda *args, **kwargs: False)
    at = recorded_app(fake, monkeypatch, tmp_path)
    assert save_buttons(at) == []
    assert {d.proto.label for d in recording_downloads(at)} == {"Download WAV", "Download MP3"}
    assert any(c.value == ui_recording.FALLBACK_NOTE for c in at.caption)


def test_new_recording_deletes_the_previous_temp_take(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from renardo_loop_agent.music import recording

    at = recorded_app(fake, monkeypatch, tmp_path)
    first = [tmp_path / "take1" / "take.wav", tmp_path / "take1" / "take.mp3"]
    assert all(path.exists() for path in first)

    monkeypatch.setattr(recording, "record_arrangement", lambda values: DoneRecording(tmp_path / "take2"))
    at.button(key="record_arrangement").click().run()
    assert not at.exception
    assert not any(path.exists() for path in first)  # Only the latest take per session
    assert (tmp_path / "take2" / "take.wav").exists()


def test_loop_record_button_records_the_playing_loop(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from renardo_loop_agent.music import recording

    seconds: list[float] = []
    monkeypatch.setattr(recording, "record_loop", lambda s: seconds.append(s) or DoneRecording(tmp_path))
    at = at_code_card(fake)
    assert not [b for b in at.button if b.key == "record_loop"]  # Nothing plays yet
    at.session_state["playing"] = True
    at.run()
    assert at.button(key="record_loop").label == "⏺ Record loop (30 s)"
    at.button(key="record_loop").click().run()
    assert not at.exception
    assert seconds == [30.0]
    assert {b.label for b in save_buttons(at)} == {"Save WAV…", "Save MP3…"}
    assert recording_downloads(at) == []


def test_loop_take_length_can_be_chosen_up_to_10_minutes(
    fake: FakeAgent, idle_player: IdlePlayer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Step 75: the length box offers 30 s to 10 min; the button and the take follow the choice."""
    from renardo_loop_agent.music import recording

    seconds: list[float] = []
    monkeypatch.setattr(recording, "record_loop", lambda s: seconds.append(s) or DoneRecording(tmp_path))
    at = at_code_card(fake)
    at.session_state["playing"] = True
    at.run()
    box = at.selectbox(key="record_loop_seconds")
    assert box.options == ["30 s", "1 min", "2 min", "5 min", "10 min"]
    box.set_value(600.0).run()
    assert at.button(key="record_loop").label == "⏺ Record loop (10 min)"
    at.button(key="record_loop").click().run()
    assert not at.exception
    assert seconds == [600.0]


# ---------------------------------------------------------------- settings package: developer settings


def tracked_session(monkeypatch: pytest.MonkeyPatch, fake: FakeAgent, saved: dict[str, Any], budget: float = 0.5) -> None:
    """create_session returns a session with a real UsageTracker (tokens and cost in the sidebar)."""
    from renardo_loop_agent.core.usage import UsageTracker

    def create(**kwargs: Any) -> Any:
        fake.created.append(kwargs)
        tracker = UsageTracker("openai/gpt-4.1-mini", budget, saved=saved)
        return SimpleNamespace(graph=None, config={"configurable": {"thread_id": "fake"}}, usage=tracker)

    monkeypatch.setattr(session_mod, "create_session", create)


def test_developer_settings_hidden_without_dev_mode(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEV_MODE", "false")
    at = start_app()
    assert not [s for s in at.selectbox if s.key == "model"]
    assert not [s for s in at.slider if s.key in ("temperature", "max_tokens")]
    assert not [c for c in at.checkbox if c.key and c.key.startswith("tool_")]
    assert at.radio(key="tone").value == "friendly"  # User functions stay in the sidebar
    assert at.radio(key="explanation").value == "short"

    at.button(key="new_session").click().run()
    created = fake.created[-1]
    assert created["model"] == "openai/gpt-4.1-mini"
    assert created["temperature"] == 0.7
    assert created["max_tokens"] == 4096
     # Core tools + plugin tools enabled by default (scale_notes from plugins/)
    assert {
        "search_sounds", "search_docs", "validate_code", "play_code", "save_track", "lookup_style_info", "stop_playback",
        "scale_notes", "mix_review",
    } == created["enabled_tools"]
    assert created["play_enabled"] is True


def test_developer_settings_are_not_in_the_user_sidebar(fake: FakeAgent) -> None:
    at = start_app()
    sidebar_keys = {w.key for w in [*at.sidebar.selectbox, *at.sidebar.slider, *at.sidebar.checkbox] if w.key}
    assert not sidebar_keys & {"model", "temperature", "max_tokens"}
    assert not [key for key in sidebar_keys if key.startswith("tool_")]
    assert at.selectbox(key="model") is not None  # In the main-area expander instead


def test_model_dropdown_offers_the_model_choices_with_prices(fake: FakeAgent) -> None:
    from renardo_loop_agent.core import settings
    from renardo_loop_agent.ui import dev as ui_dev

    at = start_app()
    labels = list(at.selectbox(key="model").options)  # Formatted labels
    assert labels == [ui_dev.model_label(model) for model in settings.app_model_choices()]
    assert not any("judge" in label for label in labels)  # The evaluation's judge is not offered
    default = settings.MODEL_CHOICES[settings.DEFAULT_MODEL]  # The default comes first, with its prices
    assert labels[0].startswith(f"{default.label} · ${default.input_usd_per_m:.2f} / ${default.output_usd_per_m:.2f}")
    assert "(default)" in labels[0]


def test_model_from_env_outside_the_choices_is_offered_too(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_MODEL", "someone/custom-model")
    at = start_app()
    assert at.selectbox(key="model").value == "someone/custom-model"
    assert "price unknown" in at.selectbox(key="model").options[-1]


def test_chosen_model_and_max_tokens_reach_the_session(fake: FakeAgent) -> None:
    at = start_app()
    at.selectbox(key="model").set_value("openai/gpt-4.1")
    at.slider(key="max_tokens").set_value(1024)
    at.slider(key="temperature").set_value(0.3)
    at.button(key="new_session").click().run()
    created = fake.created[-1]
    assert created["model"] == "openai/gpt-4.1"
    assert created["max_tokens"] == 1024
    assert created["temperature"] == 0.3


def test_developer_settings_show_the_system_prompt_read_only(fake: FakeAgent) -> None:
    from renardo_loop_agent.agent import prompts

    at = start_app()
    at.radio(key="tone").set_value("concise").run()
    view = at.text_area(key="system_prompt_view")
    assert view.proto.disabled  # Read-only
    assert view.value == prompts.effective_system_prompt("short", "concise", "")  # No session yet: next settings
    assert at.text_area(key="planner_prompt_view").value == prompts.build_planner_prompt("concise")
    assert not at.code  # No st.code: the code card stays the first code block


def test_prompt_view_shows_what_the_open_sessions_agent_gets(fake: FakeAgent) -> None:
    """Same builder as the agent node, with the settings the session was built with and its code."""
    from renardo_loop_agent.agent import prompts

    fake.state["code"] = CODE
    at = start_app()
    at.radio(key="tone").set_value("formal")
    at.radio(key="explanation").set_value("detailed")
    at.button(key="new_session").click().run()
    expected = prompts.effective_system_prompt("detailed", "formal", CODE)
    assert at.text_area(key="system_prompt_view").value == expected

    at.radio(key="tone").set_value("concise").run()  # Not applied until the next session
    assert at.text_area(key="system_prompt_view").value == expected
    at.button(key="new_session").click().run()
    assert at.text_area(key="system_prompt_view").value == prompts.effective_system_prompt("detailed", "concise", CODE)


def test_tone_choice_reaches_the_session(fake: FakeAgent) -> None:
    at = start_app()
    assert list(at.radio(key="tone").options) == ["formal", "friendly", "concise"]
    at.radio(key="tone").set_value("formal")
    at.button(key="new_session").click().run()
    assert fake.created[-1]["tone"] == "formal"


def test_language_choice_reaches_the_session(fake: FakeAgent) -> None:
    """Step 74: a session setting like the tone; the UI itself stays English."""
    at = start_app()
    assert list(at.radio(key="language").options) == ["Auto", "English", "Deutsch"]
    assert at.radio(key="language").value == "auto"
    at.radio(key="language").set_value("de")
    at.button(key="new_session").click().run()
    assert fake.created[-1]["language"] == "de"


def test_starter_prompt_is_written_in_the_chosen_language(fake: FakeAgent) -> None:
    at = start_app()
    at.radio(key="language").set_value("de").run()
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE, next_idea=IDEA)
    at.button(key="genre_hypnotic").click().run()
    assert not at.exception
    assert fake.inputs[-1]["text"] == "hypnotic Techno-Loop mit 130 bpm"


def test_save_track_switch_off_disables_save(fake: FakeAgent) -> None:
    fake.state["code"] = CODE
    at = start_app()
    at.button(key="new_session").click().run()
    assert not at.button(key="save").disabled  # Code and save_track on

    at.checkbox(key="tool_save_track").uncheck()
    at.button(key="new_session").click().run()
    assert "save_track" not in fake.created[-1]["enabled_tools"]
    assert at.button(key="save").disabled


def test_play_code_switch_off_means_copy_mode(fake: FakeAgent) -> None:
    at = start_app()
    at.checkbox(key="tool_play_code").uncheck()
    at.button(key="new_session").click().run()
    created = fake.created[-1]
    assert created["play_enabled"] is False
    assert not {"play_code", "stop_playback"} & created["enabled_tools"]


# ---------------------------------------------------------------- settings package: help, rating, usage


def test_help_shows_quickstart_and_asks_the_guide(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.agent import prompts

    asked: list[str] = []
    monkeypatch.setattr(session_mod, "ask_help", lambda session, q: asked.append(q) or "Click Save in the sidebar.")
    at = start_app()
    assert any(m.value == prompts.QUICKSTART for m in at.markdown)
    assert at.button(key="help_ask").disabled  # No question yet

    at.text_input(key="help_question").input("How do I save a loop?").run()
    at.button(key="help_ask").click().run()
    assert not at.exception
    assert asked == ["How do I save a loop?"]
    assert any(i.value == "Click Save in the sidebar." for i in at.info)
    assert fake.created  # A session was built for the guide (its tokens count there)


def test_help_shows_the_budget_error(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    def over_budget(session: Any, question: str) -> str:
        from renardo_loop_agent.core.usage import BudgetExceededError

        raise BudgetExceededError("Cost limit reached: test")

    monkeypatch.setattr(session_mod, "ask_help", over_budget)
    at = start_app()
    at.text_input(key="help_question").input("Hi?").run()
    at.button(key="help_ask").click().run()
    assert any("Cost limit reached" in e.value for e in at.error)


def test_kept_loop_gets_stars_and_the_rating_is_stored(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    rated: list[tuple[str, int]] = []
    monkeypatch.setattr(session_mod, "rate_loop", lambda session, code, stars: rated.append((code, stars)) or "OK: rated.")
    at = at_code_card(fake)
    assert not at.feedback  # No stars before Keep
    card_button(at, "play").click().run()
    fake.queue(FEEDBACK, status="awaiting_feedback")
    card_button(at, "keep").click().run()

    assert len(at.feedback) == 1
    at.feedback[0].set_value(3).run()  # Index 3 = 4 stars
    assert not at.exception
    assert rated == [(CODE, 4)]


def test_rejected_proposal_gets_no_stars(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE)
    card_button(at, "reject").click().run()
    assert not at.feedback


def test_sidebar_shows_tokens_and_estimated_cost(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    tracked_session(monkeypatch, fake, {"input_tokens": 1200, "output_tokens": 300, "cost_usd": 0.00096, "calls": 2})
    at = start_app()
    at.button(key="new_session").click().run()
    text = sidebar_text(at)
    assert "Tokens: **1,200** in · **300** out" in text
    assert "Estimated cost: **$0.0010** of $0.50" in text
    assert any(h.value == "Usage" for h in at.sidebar.header)


def test_budget_reached_blocks_the_chat_with_a_clear_message(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    tracked_session(monkeypatch, fake, {"input_tokens": 10, "output_tokens": 10, "cost_usd": 0.6, "calls": 3})
    at = start_app()
    at.button(key="new_session").click().run()
    assert any("Cost limit reached" in e.value for e in at.error)
    assert at.chat_input[0].proto.disabled
    assert "Cost limit reached" in at.chat_input[0].proto.placeholder


def test_budget_error_during_a_run_is_shown_not_a_crash(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.core.usage import UsageTracker

    tracker = UsageTracker("openai/gpt-4.1-mini", 0.01)

    def create(**kwargs: Any) -> Any:
        return SimpleNamespace(graph=None, config={"configurable": {"thread_id": "fake"}}, usage=tracker)

    def run(session: Any, graph_input: Any, on_event: Any = None) -> Any:
        tracker.cost_usd = 0.02  # The budget runs out during the run; the graph raises before the LLM call
        from renardo_loop_agent.core.usage import BudgetExceededError

        raise BudgetExceededError(tracker.message())

    monkeypatch.setattr(session_mod, "create_session", create)
    monkeypatch.setattr(session_mod, "run_until_interrupt", run)
    at = start_app()
    send(at, "Make a kick")
    assert not at.exception
    assert at.session_state["status"] == "budget_exceeded"
    assert any("Cost limit reached" in e.value for e in at.error)



def test_developer_settings_show_the_tracing_status(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    at = start_app()
    assert any(c.value == "Tracing: off · project renardo-loop-agent" for c in at.caption)


# ---------------------------------------------------------------- users: login, logout, per-user calls


def test_login_is_required_before_the_app(fake: FakeAgent) -> None:
    at = start_app(user_id=None)
    assert at.button(key="login_button") is not None
    assert at.button(key="signup_button") is not None
    assert not at.chat_input  # No app before login
    assert not [b for b in at.button if b.key == "new_session"]
    assert fake.created == [] and fake.users == []  # No session, no memory read


def test_sign_up_logs_in_and_logout_returns_to_the_login(fake: FakeAgent) -> None:
    at = start_app(user_id=None)
    at.text_input(key="signup_name").input("Alice")
    at.text_input(key="signup_password").input("correct horse battery")
    at.text_input(key="signup_password2").input("correct horse battery")
    at.button(key="signup_button").click().run()
    assert not at.exception
    assert at.session_state["user_id"] == "alice"
    assert any(c.value == "Logged in as **alice**" for c in at.sidebar.caption)
    assert at.button(key="new_session") is not None

    at.button(key="logout").click().run()
    assert not at.exception
    assert "user_id" not in at.session_state
    assert at.button(key="login_button") is not None
    assert not at.chat_input


def test_login_with_an_existing_account(fake: FakeAgent) -> None:
    from renardo_loop_agent.core import auth

    auth.register("bob", "correct horse battery")
    at = start_app(user_id=None)
    at.text_input(key="login_name").input("bob")
    at.text_input(key="login_password").input("correct horse battery")
    at.button(key="login_button").click().run()
    assert at.session_state["user_id"] == "bob"


def test_wrong_password_shows_an_error(fake: FakeAgent) -> None:
    from renardo_loop_agent.core import auth

    auth.register("bob", "correct horse battery")
    at = start_app(user_id=None)
    at.text_input(key="login_name").input("bob")
    at.text_input(key="login_password").input("wrong password")
    at.button(key="login_button").click().run()
    assert "user_id" not in at.session_state or at.session_state["user_id"] is None
    assert any("wrong password" in e.value for e in at.error)


def test_sign_up_errors_are_shown(fake: FakeAgent) -> None:
    at = start_app(user_id=None)
    at.text_input(key="signup_name").input("x")
    at.text_input(key="signup_password").input("correct horse battery")
    at.text_input(key="signup_password2").input("correct horse battery")
    at.button(key="signup_button").click().run()
    assert any("3-32 characters" in e.value for e in at.error)
    at.text_input(key="signup_name").input("alice")
    at.text_input(key="signup_password2").input("something else entirely")
    at.button(key="signup_button").click().run()
    assert any("do not match" in e.value for e in at.error)


def test_all_per_user_calls_use_the_logged_in_user(fake: FakeAgent) -> None:
    fake.sessions = [SessionInfo("t1", "Old loop", "2026-11-17T09:00:00+00:00", "2026-11-17T09:00:00+00:00")]
    at = start_app(user_id="carol")
    at.button(key="new_session").click().run()
    assert fake.created[-1]["user_id"] == "carol"
    at.button(key="clear_memory").click().run()
    at.button(key="clear_memory_yes").click().run()
    at.button(key="delete_session_t1").click().run()
    at.button(key="delete_yes_t1").click().run()
    assert fake.users and set(fake.users) == {"carol"}  # Sessions, taste, Clear memory, delete


# ---------------------------------------------------------------- blocked models: clear UI messages


def test_blocked_model_error_is_clear_in_the_chat(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    from helpers import provider_error

    def blocked(session: Any, graph_input: Any, on_event: Any = None) -> Any:
        raise provider_error(404, "Model blocked by guardrail")

    def create(**kwargs: Any) -> Any:
        fake.created.append(kwargs)
        return SimpleNamespace(graph=None, config={"configurable": {"thread_id": "fake"}}, model="google/gemini-2.5-flash")

    monkeypatch.setattr(session_mod, "create_session", create)
    monkeypatch.setattr(session_mod, "run_until_interrupt", blocked)
    at = start_app()
    send(at, "Make a kick")
    assert not at.exception
    errors = " ".join(e.value for e in at.error)
    assert "The model `google/gemini-2.5-flash` is blocked by the provider for this API key" in errors
    assert "NotFoundError" not in errors and "Traceback" not in errors


def test_blocked_model_error_is_clear_in_the_help_guide(fake: FakeAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    from helpers import provider_error

    def blocked(session: Any, question: str) -> str:
        raise provider_error(404, "Model blocked by guardrail")

    monkeypatch.setattr(session_mod, "ask_help", blocked)
    at = start_app()
    at.text_input(key="help_question").input("How do I save?").run()
    at.button(key="help_ask").click().run()
    errors = " ".join(e.value for e in at.error)
    assert "is blocked by the provider for this API key" in errors and "NotFoundError" not in errors


# ---------------------------------------------------------------- start screen: style overview


def genre_keys(at: AppTest) -> set[str]:
    return {b.key for b in at.button if b.key and b.key.startswith("genre_")}


def test_empty_loop_session_shows_one_card_per_style(fake: FakeAgent) -> None:
    from renardo_loop_agent.core.ui_defaults import style_overview

    at = start_app()
    assert any(s.value == "What do you want to make?" for s in at.subheader)
    styles = style_overview()
    assert genre_keys(at) == {f"genre_{info.name}" for info in styles}
    captions = [c.value for c in at.caption]
    for info in styles:  # Description and typical BPM on every card
        assert info.description in captions
        assert f"typically {info.bpm} BPM" in captions
    assert at.chat_input  # Typing still works


def test_clicking_a_loop_card_sends_the_starter_prompt_like_a_chat_message(fake: FakeAgent) -> None:
    at = start_app()
    fake.queue(CONFIRM, status="awaiting_confirmation", code=CODE, next_idea=IDEA)
    at.button(key="genre_hypnotic").click().run()
    assert not at.exception
    assert fake.inputs[-1]["text"] == "hypnotic techno loop at 130 bpm"
    assert at.chat_message[0].markdown[0].value == "hypnotic techno loop at 130 bpm"
    assert {"play", "copy", "reject"} <= button_keys(at)  # The usual proposal card
    assert genre_keys(at) == set()  # The session has messages now: no overview


def test_the_loop_overview_is_gone_after_a_typed_message_too(fake: FakeAgent) -> None:
    at = at_code_card(fake)
    assert genre_keys(at) == set()


def test_the_arrangement_form_shows_the_cards_and_a_click_preselects_the_style(fake: FakeAgent) -> None:
    at = arrangement_app(fake)
    assert genre_keys(at) >= {"genre_acid", "genre_detroit"}
    assert at.selectbox(key="arr_style").value == "hypnotic"
    at.slider(key="arr_minutes").set_value(4).run()

    at.button(key="genre_acid").click().run()
    assert not at.exception
    assert at.selectbox(key="arr_style").value == "acid"
    assert at.slider(key="arr_minutes").value == 4  # The user still sets the length
    assert fake.inputs == []  # Nothing is planned by a click

    fake.queue(plan_payload(), status="awaiting_plan")
    at.button(key="arr_plan").click().run()
    assert fake.inputs[-1]["arrange_request"] == {"style": "acid", "minutes": 4.0, "bpm": None, "block_bars": 16, "form": "standard"}
    assert genre_keys(at) == set()  # The plan is showing, no overview


# ---------------------------------------------------------------- models: a leftover value never blocks the page


def test_a_model_choice_from_before_the_list_changed_falls_back_to_the_default(fake: FakeAgent) -> None:
    from renardo_loop_agent.core import ui_defaults

    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["user_id"] = TEST_USER
    at.session_state["model"] = "google/gemini-2.5-flash"  # Retired: not in the list any more
    at.run()
    assert not at.exception
    assert at.selectbox(key="model").value == ui_defaults.usable_model(None)


def test_a_provider_404_in_a_turn_tells_where_to_pick_another_model(fake: FakeAgent) -> None:
    from helpers import provider_error

    at = start_app()
    error = provider_error(404, "No endpoints found for this model")
    fake.queue_error(error)
    send(at, "Make a raw techno kick")
    shown = " ".join(e.value for e in at.error)
    assert "was not found at the provider" in shown and "Developer settings" in shown
