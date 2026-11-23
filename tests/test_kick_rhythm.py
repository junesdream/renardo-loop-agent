"""Step 59: kick rhythm check (exactly one kick per beat for four_on_floor, repaired in code) and
no dead end when every attempt of a turn is only a repeat of a recent loop."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import pytest
from helpers import ScriptedModel, ai, call
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from renardo_loop_agent.agent import kick_rhythm, player_notes, tools
from renardo_loop_agent.agent.graph import (
    build_graph,
    initial_arrange_state,
    initial_state,
)
from renardo_loop_agent.agent.session import Event, format_events, history_from_messages
from renardo_loop_agent.agent.state import MAX_ATTEMPTS, NO_VARIATION_NOTICE
from renardo_loop_agent.memory.context import DUPLICATE_ERROR, LongTermMemory
from renardo_loop_agent.music import playback
from renardo_loop_agent.music.renardo_runner import RunResult
from renardo_loop_agent.security.code_guard import (
    check_code,
    is_four_on_the_floor,
    kick_onsets,
)

_threads = itertools.count()

# ---------------------------------------------------------------- onsets


@pytest.mark.parametrize(
    ("pattern", "durs", "onsets"),
    [
        ("x...x...x...x...", [1 / 4], [0.0, 1.0, 2.0, 3.0]),
        ("x", [1.0], [0.0, 1.0, 2.0, 3.0]),
        ("V", [1 / 4], [i / 4 for i in range(16)]),  # The live case: four kicks per beat
        ("x.", [0.5], [0.0, 1.0, 2.0, 3.0]),
        ("x...", [1 / 4, 1 / 4, 1 / 2, 1 / 4], [0.0, 1.25, 2.5, 3.75]),  # Cyclic dur list
        ("x.......", [1 / 4], [0.0, 2.0]),  # Half time
        ("V...V...V...V.x.", [1 / 4], [0.0, 1.0, 2.0, 3.0, 3.5]),  # A ghost kick between beats
    ],
)
def test_kick_onsets(pattern: str, durs: list[float], onsets: list[float]) -> None:
    assert kick_onsets(pattern, durs) == onsets
    assert is_four_on_the_floor(onsets) is (onsets == [0.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize("pattern", ["x[xx]", "(x.)x", "<x.>", "{x.}", "x-x-", ""])
def test_brackets_and_mixed_patterns_are_skipped(pattern: str) -> None:
    assert kick_onsets(pattern, [1 / 4]) is None


# ---------------------------------------------------------------- repair


def test_repair_keeps_the_kick_character_and_every_other_argument() -> None:
    code = "k1 >> play('V', dur=1/4, amp=0.9, sample=2)\nh1 >> play(\"-.-.\", dur=1/4)"
    fixed, fix = kick_rhythm.repair(code)
    assert fixed == "k1 >> play('V', dur=1, amp=0.9, sample=2)\nh1 >> play(\"-.-.\", dur=1/4)"
    assert fix is not None and fix["player"] == "k1" and fix["dur"] == "1/4"
    assert check_code(fixed).ok


def test_repair_without_dur_and_in_an_every_chain() -> None:
    assert kick_rhythm.repair('k1 >> play("x.......")')[0] == 'k1 >> play("x")'
    chained = 'k1 >> play("X.X.", dur=1/4).every(4, "stutter")'
    assert kick_rhythm.repair(chained)[0] == 'k1 >> play("X", dur=1).every(4, "stutter")'


@pytest.mark.parametrize(
    "code",
    [
        'k1 >> play("x...x...x...x...", dur=1/4)',  # Already one per beat
        'k1 >> play("x[xx]", dur=1)',  # Brackets: skipped
        'k1 >> play("V", dur=var([1/4, 1/2]))',  # dur not plain numbers: skipped
        'h1 >> play("-.-.", dur=1/4)',  # No kick
    ],
)
def test_nothing_to_repair(code: str) -> None:
    assert kick_rhythm.repair(code) == (code, None)


# ---------------------------------------------------------------- graph


def submit(code: str, explanation: str = "A steady kick.", notes: list[dict[str, str]] | None = None) -> AIMessage:
    args: dict[str, Any] = {"code": code, "explanation": explanation, "next_idea": "Add hats."}
    if notes is not None:
        args["player_notes"] = notes
    return ai(call("submit_code", **args))


LIVE = 'k1 >> play("V", dur=1/4, amp=0.9)\nb1 >> bass([0, 3], dur=1/2)'
REPAIRED = 'k1 >> play("V", dur=1, amp=0.9)\nb1 >> bass([0, 3], dur=1/2)'
KICK_NOTE = {"player": "k1", "instrument": "kick", "why": "A steady four-on-the-floor pulse."}


def test_loop_mode_repairs_the_live_kick() -> None:
    model = ScriptedModel(responses=[submit(LIVE, notes=[KICK_NOTE])])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"kick-{next(_threads)}"}}
    payload = graph.invoke(initial_state("A loop with kick and bass"), config)["__interrupt__"][0].value
    assert payload["code"] == REPAIRED
    assert payload["kick_rhythm_fix"]["player"] == "k1"
    kick_note = next(n for n in payload["player_notes"] if n["player"] == "k1")
    assert kick_note["why"] == ""  # The note described the kick the LLM wrote
    assert "🔧 Kick fixed: one kick per beat" in player_notes.status_lines(payload)
    values = graph.get_state(config).values
    assert values["attempts"] == 0 and len(model.received) == 1  # No attempt, no retry
    entry = [m for m in history_from_messages(values["messages"]) if m.get("code")][-1]
    assert "🔧 Kick fixed: one kick per beat" in entry["note"]


def arrangement(kick_rule: str, code: str) -> dict[str, Any]:
    plan = {
        "style": "hypnotic",
        "bpm": 130,
        "minutes": 3,
        "explanation": "One section.",
        "sections": [{"name": "main", "bars": 96, "layers": ["kick"], "kick_rule": kick_rule}],
    }
    model = ScriptedModel(responses=[ai(call("submit_plan", **plan)), submit(code)])
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"kick-{next(_threads)}"}}
    graph.invoke(initial_arrange_state("hypnotic", 3), config)
    return graph.invoke(Command(resume={"action": "approve"}), config)["__interrupt__"][0].value


def test_arrangement_four_on_floor_section_is_repaired() -> None:
    payload = arrangement("four_on_floor", 'k1 >> play("V", dur=1/4)')
    assert payload["code"] == 'k1 >> play("V", dur=1)'
    assert payload["kick_rhythm_fix"] is not None


def test_arrangement_free_section_is_not_touched() -> None:
    payload = arrangement("free", 'k1 >> play("V", dur=1/4)')
    assert payload["code"] == 'k1 >> play("V", dur=1/4)'
    assert payload["kick_rhythm_fix"] is None


# ---------------------------------------------------------------- duplicates: no dead end


class RepeatMemory(LongTermMemory):
    """The long-term memory off, except that every proposal after the first is a repeat."""

    def __init__(self) -> None:
        super().__init__(enabled=False)
        self.calls = 0

    def is_recent_duplicate(self, code: str) -> bool:
        self.calls += 1
        return self.calls > 1


A = 'k1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
B = A.replace("dur=1/2", "dur=1/4")


def kept_loop_then(resume: dict[str, Any]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Loop A is proposed and kept (Keep) or proposed and rejected (resume is the reject); then
    the LLM answers three times with the same (already recent) loop."""
    model = ScriptedModel(responses=[submit(A), *(submit(B) for _ in range(MAX_ATTEMPTS))])
    graph = build_graph(chat_model=model, memory=RepeatMemory())
    config = {"configurable": {"thread_id": f"dup-{next(_threads)}"}}
    graph.invoke(initial_state("a deep techno loop"), config)
    if resume.get("decision") == "reject":
        result = graph.invoke(Command(resume=resume), config)
    else:
        graph.invoke(Command(resume={"decision": "keep"}), config)
        result = graph.invoke(Command(resume=resume), config)
    return graph, config, result


@pytest.mark.parametrize("resume", [{"feedback": "beat in 135bpm"}, {"decision": "reject", "comment": "beat in 135bpm"}])
def test_only_duplicates_end_in_the_feedback_state_without_an_error(resume: dict[str, Any]) -> None:
    graph, config, result = kept_loop_then(resume)
    assert result["__interrupt__"][0].value == {"type": "feedback"}
    values = graph.get_state(config).values
    assert values["status"] == "awaiting_feedback"
    assert values["last_error"] is None
    assert values["code"] == A  # The loop from before stays
    texts = [str(m.content) for m in values["messages"] if isinstance(m, ToolMessage)]
    assert texts.count(DUPLICATE_ERROR) == MAX_ATTEMPTS  # Every attempt was only a repeat
    history = history_from_messages(values["messages"])
    assert history[-1] == {"role": "assistant", "text": NO_VARIATION_NOTICE, "info": True}


def test_events_show_the_notice_not_an_error() -> None:
    update = {"messages": [AIMessage(content=NO_VARIATION_NOTICE, name="app_notice")], "last_error": None}
    assert format_events("validate", update) == [Event("validate", "notice", NO_VARIATION_NOTICE)]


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


def test_the_loop_stays_playable(runner: FakeRunner) -> None:
    graph, config, _ = kept_loop_then({"feedback": "beat in 135bpm"})
    code = graph.get_state(config).values["code"]
    assert playback.play(code) == "OK: code is playing."  # What Play again sends
    assert runner.sent == [A]


def test_other_errors_still_fail() -> None:
    """A guard error among the attempts: not only duplicates, so the turn fails as before."""
    model = ScriptedModel(responses=[submit(A), submit("import os"), submit(B), submit(B)])
    graph = build_graph(chat_model=model, memory=RepeatMemory())
    config = {"configurable": {"thread_id": f"dup-{next(_threads)}"}}
    graph.invoke(initial_state("a deep techno loop"), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": "beat in 135bpm"}), config)
    assert result["status"] == "failed"
    assert graph.get_state(config).values["last_error"] == DUPLICATE_ERROR
