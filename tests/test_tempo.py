"""Step 58: tempo in loop mode. The app reads the tempo from the user's messages (or uses the
style's default), sends Clock.bpm before the loop code, and puts the tempo line on top of the code
the user gets. The LLM writes no tempo; arrangement mode is unchanged."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from helpers import ScriptedModel, ai, call
from langchain_core.messages import AIMessage
from langgraph.types import Command

from renardo_loop_agent.agent import player_notes, prompts, tools
from renardo_loop_agent.agent.graph import (
    build_graph,
    initial_arrange_state,
    initial_state,
)
from renardo_loop_agent.agent.session import history_from_messages
from renardo_loop_agent.memory.context import LongTermMemory
from renardo_loop_agent.music import playback, tempo
from renardo_loop_agent.music.arrangement import load_templates
from renardo_loop_agent.music.renardo_runner import RunResult

CODE = 'k1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
DEEP_BPM = load_templates()["deep"].default_bpm
LIVE = "deep techno loop with a warm rolling bass and soft hi-hats in 135 bpm"

_threads = itertools.count()


# ---------------------------------------------------------------- detection and defaults


@pytest.mark.parametrize(
    ("text", "bpm"),
    [
        (LIVE, 135),
        ("135BPM", 135),
        ("ein Loop bei 128 bpm", 128),
        ("BPM: 140 bitte", 140),
        ("135 bpm i said to you!", 135),
        ("first 130 bpm, no, 140 bpm", 140),  # The newest one wins
        ("a loop at 250 bpm", None),  # Outside 60..200: ignored
        ("a loop at 59 bpm", None),
        ("a loop at 1350 bpm", None),
        ("a deep techno loop", None),
    ],
)
def test_bpm_from_text(text: str, bpm: int | None) -> None:
    assert tempo.bpm_from_text(text) == bpm


def test_initial_tempo_from_the_message_or_the_style() -> None:
    assert initial_state(LIVE)["loop_bpm"] == {"bpm": 135, "source": "message", "style": "deep"}
    assert initial_state("a deep techno loop")["loop_bpm"] == {"bpm": DEEP_BPM, "source": "style_default", "style": "deep"}
    assert initial_state("a techno loop")["loop_bpm"] == {"bpm": 120, "source": "style_default", "style": None}
    assert initial_state("a loop at 250 bpm")["loop_bpm"]["bpm"] == 120  # Ignored, default


def test_later_messages() -> None:
    style_default = {"bpm": DEEP_BPM, "source": "style_default", "style": "deep"}
    from_message = {"bpm": 135, "source": "message", "style": "deep"}
    assert tempo.loop_tempo("135 bpm i said to you!", None, style_default) == from_message
    assert tempo.loop_tempo("more bass", None, from_message) == from_message  # A message tempo stays
    assert tempo.loop_tempo("make it acid", "acid", from_message) == from_message
    acid = load_templates()["acid"].default_bpm
    assert tempo.loop_tempo("make it acid", "acid", style_default) == {"bpm": acid, "source": "style_default", "style": "acid"}


def test_arrangement_mode_has_no_loop_tempo() -> None:
    assert "loop_bpm" not in initial_arrange_state("hypnotic", 3)


# ---------------------------------------------------------------- code and lines


def test_with_tempo_puts_the_line_on_top_and_drops_an_llm_tempo() -> None:
    assert tempo.with_tempo(CODE, {"bpm": 135}) == f"Clock.bpm = 135\n{CODE}"
    assert tempo.with_tempo(f"Clock.bpm = 128\n{CODE}", {"bpm": 135}) == f"Clock.bpm = 135\n{CODE}"
    assert tempo.with_tempo(CODE, None) == CODE  # Arrangement mode, old checkpoints
    assert tempo.with_tempo("", {"bpm": 135}) == ""
    assert tempo.strip_tempo(f"Clock.bpm = 128\n{CODE}", keep_lines=True) == f"\n{CODE}"  # Same line numbers


def test_tempo_line() -> None:
    assert tempo.tempo_line({"bpm": 135, "source": "message"}) == "⏱ Tempo: 135 BPM - from your message"
    assert tempo.tempo_line({"bpm": 124, "source": "style_default"}) == "⏱ Tempo: 124 BPM - style default"
    assert tempo.tempo_line(None) == "" and tempo.tempo_line({"bpm": 999}) == ""


def test_prompt_tells_the_llm_not_to_write_a_tempo() -> None:
    assert prompts.TEMPO_RULE in prompts.build_system_prompt()
    assert "never write Clock.bpm" in prompts.TEMPO_RULE


# ---------------------------------------------------------------- playback


def test_playback_sends_the_tempo_before_the_code(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(playback, "send_app_code", lambda code, playing=None: calls.append(("app", code)) or "OK: sent.")
    fake_play = SimpleNamespace(invoke=lambda args: calls.append(("play_code", args["code"])) or "OK: code is playing.")
    monkeypatch.setitem(tools.TOOL_REGISTRY, "play_code", fake_play)
    playback.set_last_played("")
    assert playback.play(f"Clock.bpm = 90\n{CODE}", bpm=135) == "OK: code is playing."
    # The app's tempo first; the LLM's own tempo line is blanked, so Renardo's line numbers match
    assert calls == [("app", "Clock.update_tempo_now(135)"), ("play_code", f"\n{CODE}")]
    calls.clear()
    playback.play(CODE)  # Without bpm (arrangement mode): only the code, as before
    assert calls == [("play_code", CODE)]
    playback.set_last_played("")


class FakeRunner:
    def __init__(self) -> None:
        self.is_running = False
        self.sent: list[str] = []

    def start(self) -> None:
        self.is_running = True

    def send(self, code: str) -> RunResult:
        self.sent.append(code)
        return RunResult(ok=True, stdout="", stderr="")


@pytest.fixture
def runner() -> Iterator[FakeRunner]:
    fake = FakeRunner()
    tools.set_runner(fake)
    playback.set_last_played("")
    yield fake
    tools.set_runner(None)
    playback.set_last_played("")


def submit(code: str = CODE) -> AIMessage:
    return ai(call("submit_code", code=code, explanation="A deep loop.", next_idea="Add a pad."))


def start(model: ScriptedModel, text: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"tempo-{next(_threads)}"}}
    result = graph.invoke(initial_state(text), config)
    return graph, config, result["__interrupt__"][0].value


def test_graph_live_case_plays_at_the_requested_tempo(runner: FakeRunner) -> None:
    graph, config, payload = start(ScriptedModel(responses=[submit(f"Clock.bpm = 120\n{CODE}")]), LIVE)
    assert payload["tempo"] == {"bpm": 135, "source": "message", "style": "deep"}
    assert player_notes.status_lines(payload)[-1] == "⏱ Tempo: 135 BPM - from your message"
    graph.invoke(Command(resume={"decision": "play"}), config)
    assert runner.sent == ["Clock.update_tempo_now(135)", f"\n{CODE}"]  # The LLM's 120 never reaches Renardo
    # History: the code with the app's tempo on top, and the tempo line
    proposal = [m for m in history_from_messages(graph.get_state(config).values["messages"]) if m.get("code")][-1]
    assert proposal["code"] == f"Clock.bpm = 135\n{CODE}"
    assert proposal["note"] == "⏱ Tempo: 135 BPM - from your message"


def test_graph_reject_comment_sets_the_tempo(runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit(), submit(CODE.replace("dur=1/2", "dur=1/4"))])
    graph, config, payload = start(model, "deep techno loop with a warm rolling bass")
    assert payload["tempo"]["bpm"] == DEEP_BPM
    result = graph.invoke(Command(resume={"decision": "reject", "comment": "135 bpm i said to you!"}), config)
    assert result["__interrupt__"][0].value["tempo"] == {"bpm": 135, "source": "message", "style": "deep"}
    graph.invoke(Command(resume={"decision": "play"}), config)
    assert runner.sent[0] == "Clock.update_tempo_now(135)"


def test_graph_chat_message_after_keep_sets_the_tempo(runner: FakeRunner) -> None:
    model = ScriptedModel(responses=[submit(), submit(CODE.replace("dur=1/2", "dur=1/4"))])
    graph, config, _ = start(model, "a deep techno loop")
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": "mach den Bass schneller bei 128 bpm"}), config)
    assert result["__interrupt__"][0].value["tempo"] == {"bpm": 128, "source": "message", "style": "deep"}


# ---------------------------------------------------------------- Step 58 follow-up: checks first, arrangement tempo


@pytest.fixture
def server_down(monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.music import sc_server

    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: False)


def test_server_down_sends_nothing_on_every_loop_play_path(runner: FakeRunner, server_down: None) -> None:
    """▶ Play on the card and Play again use session.play_code; the graph uses playback.play."""
    from renardo_loop_agent.agent import session as session_mod

    assert session_mod.play_code(CODE, bpm=135).startswith("ERROR: ")
    assert playback.play(CODE, bpm=135).startswith("ERROR: ")
    assert runner.sent == []  # Not even the tempo line
    assert runner.is_running is False  # The runtime was not started for it


def test_blocked_code_sends_no_tempo(runner: FakeRunner) -> None:
    assert playback.play('import os\nk1 >> play("x...x...x...x...", dur=1/4)', bpm=135).startswith("ERROR [code]")
    assert runner.sent == []


def plan_session(codes: list[str], bpm: int = 128) -> Any:
    from renardo_loop_agent.agent.session import Session

    plan = {
        "style": "hypnotic",
        "bpm": bpm,
        "minutes": 3,
        "sections": [{"name": "main", "bars": 48, "layers": ["kick"]}, {"name": "main", "bars": 48, "layers": ["kick"]}],
    }
    values = {"mode": "arrange", "plan": plan, "section_codes": codes, "section_index": len(codes)}
    graph = SimpleNamespace(get_state=lambda config: SimpleNamespace(values=values))
    return Session(graph=graph, config={"configurable": {"thread_id": "tempo-plan"}})


SECTION = 'k1 >> play("x...x...x...x...", dur=1/4)'


def test_play_section_sends_the_plan_tempo_before_the_code(runner: FakeRunner) -> None:
    from renardo_loop_agent.agent.session import play_section

    assert play_section(plan_session([SECTION]), 0) == "OK: code is playing."
    assert runner.sent == ["Clock.update_tempo_now(128)", SECTION]


def test_play_section_with_the_server_down_sends_nothing(runner: FakeRunner, server_down: None) -> None:
    from renardo_loop_agent.agent.session import play_section

    assert play_section(plan_session([SECTION]), 0).startswith("ERROR: ")
    assert runner.sent == []


def test_auto_play_and_recording_cues_start_with_the_plan_tempo() -> None:
    """record_arrangement and auto-play both send build_cues()."""
    from renardo_loop_agent.music import autoplay

    values = plan_session([SECTION, SECTION]).graph.get_state(None).values
    cues = autoplay.build_cues(values)
    assert cues[0].code == f"Clock.update_tempo_now(128)\n{SECTION}" and cues[0].playing == SECTION
    assert all("Clock.bpm" not in cue.code for cue in cues[1:])


def test_auto_play_with_the_server_down_sends_nothing() -> None:
    from renardo_loop_agent.music import autoplay, sc_server

    sent: list[str] = []
    player = autoplay.AutoPlayer(send=lambda code, playing: sent.append(code) or "OK", server_check=lambda: False)
    values = plan_session([SECTION]).graph.get_state(None).values
    assert player.start(autoplay.build_cues(values)) == sc_server.SERVER_NOT_RUNNING
    assert sent == []


def test_plan_tempo_line() -> None:
    assert tempo.plan_tempo({"plan": {"bpm": 130}}) == {"bpm": 130, "source": "plan"}
    assert tempo.tempo_line(tempo.plan_tempo({"plan": {"bpm": 130}})) == "⏱ Tempo: 130 BPM - from the plan"
    assert tempo.plan_tempo({"plan": None}) is None and tempo.plan_tempo({}) is None


# ---------------------------------------------------------------- Step 58 bug: the tempo did not reach Renardo


def test_runtime_gets_update_tempo_now_not_the_bpm_setter() -> None:
    """Renardo's Clock.bpm = N only schedules the change for the next bar (and Clock.clear()
    drops it); the app sends the immediate update_tempo_now. Code the user gets keeps Clock.bpm."""
    assert tempo.runtime_tempo_code(100) == "Clock.update_tempo_now(100)"
    assert tempo.with_tempo(CODE, {"bpm": 100}).startswith("Clock.bpm = 100\n")


def test_app_play_path_sends_the_session_tempo(runner: FakeRunner) -> None:
    """The live bug: ▶ Play / Play again read the tempo from final_state(), which has no
    loop_bpm, so no tempo was sent. app.play now uses session.loop_tempo(); this runs the same
    calls on a real graph state."""
    from renardo_loop_agent.agent import session as session_mod
    from renardo_loop_agent.agent.session import Session

    graph, config, payload = start(ScriptedModel(responses=[submit()]), "a deep techno loop in 100 bpm")
    session = Session(graph=graph, config=config)
    assert "loop_bpm" not in session_mod.final_state(session)  # Why the old path sent nothing
    assert session_mod.loop_tempo(session) == {"bpm": 100, "source": "message", "style": "deep"}
    assert payload["tempo"] == session_mod.loop_tempo(session)

    bpm = tempo.tempo_bpm(session_mod.loop_tempo(session))
    assert session_mod.play_code(payload["code"], bpm=bpm) == "OK: code is playing."
    assert runner.sent == ["Clock.update_tempo_now(100)", CODE]  # Exactly this instruction, first


def test_loop_tempo_is_none_without_one() -> None:
    from renardo_loop_agent.agent import session as session_mod
    from renardo_loop_agent.agent.session import Session

    for values in ({}, {"mode": "arrange", "plan": {"bpm": 130}}, {"loop_bpm": "broken"}):
        graph = SimpleNamespace(get_state=lambda config, values=values: SimpleNamespace(values=values))
        assert session_mod.loop_tempo(Session(graph=graph, config={})) is None
