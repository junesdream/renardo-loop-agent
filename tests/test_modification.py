"""Regression tests for the modification policy (Step 36): a comment on the current loop changes
only the targeted instruments. Unit tests of modification.py and graph tests with a scripted
model: one fix hint, then the untargeted players are restored from the previous loop."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from helpers import ScriptedModel, ai, call
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from renardo_loop_agent.agent import modification, prompts
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.agent.state import PLAYERS_RESTORED_NOTE, SUBMIT_OK_TEXT
from renardo_loop_agent.memory.context import LongTermMemory
from renardo_loop_agent.security.code_guard import check_code

KICK = 'k1 >> play("x...x...x...x...", dur=1/4)'
HATS = 'h1 >> play("..-...-...-...-.", dur=1/4)'
BASS = "b1 >> bass([0, 3], dur=1/2, lpf=1200)"
BASE = f'{KICK}\n{HATS}\n{BASS}'

DARK_BASS = "b1 >> bass([0, 3], dur=1/2, lpf=400)"
NEW_KICK = 'k1 >> play("V...V...V...V...", dur=1/4, sample=3)'
# "Make the bass darker." answered with a darker bass AND a new kick (the eval finding)
BASS_AND_KICK = f'{NEW_KICK}\n{HATS}\n{DARK_BASS}'

_threads = itertools.count()


def submit(code: str, explanation: str = "Darker bass.") -> Any:
    return ai(call("submit_code", code=code, explanation=explanation, next_idea="Add a pad."))


def feedback_turn(comment: str, *proposals: str) -> tuple[ScriptedModel, Any, dict[str, Any], dict[str, Any]]:
    """BASE is proposed and kept, then `comment` is sent; `proposals` answer it in order.
    Returns (model, graph, config, result of the feedback run)."""
    model = ScriptedModel(responses=[submit(BASE, "Kick, hats and bass."), *(submit(code) for code in proposals)])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mod-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats and bass", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": comment}), config)
    return model, graph, config, result


def proposal(result: dict[str, Any]) -> dict[str, Any]:
    assert "__interrupt__" in result, "graph did not stop at an interrupt"
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "confirm"
    return payload


# ---------------------------------------------------------------- unit: targets and changes


@pytest.mark.parametrize(
    ("comment", "targets"),
    [
        ("Make the bass darker.", ["bass"]),
        ("more hats please", ["hihat"]),
        ("Mach den Bass dunkler", ["bass"]),
        ("The bass drum is too loud", ["kick"]),  # Kick words win over "bass"
        ("Make a completely new loop", []),  # Whole new loop: no restriction
        ("Sounds great, a bit more energy", []),  # No target: no restriction
    ],
)
def test_restriction_from_the_comment(comment: str, targets: list[str]) -> None:
    assert modification.restriction_for(comment, BASE) == targets


def test_bass_darker_flags_the_kick_but_not_hats_or_bass() -> None:
    assert modification.unrequested_changes(BASE, BASS_AND_KICK, ["bass"]) == ["k1"]
    # Spacing and quote style are not a change
    assert modification.unrequested_changes(BASE, BASE.replace('"', "'"), ["bass"]) == []


def test_restore_puts_back_untargeted_players_and_keeps_the_code_valid() -> None:
    added_synth = BASS_AND_KICK + "\ns1 >> pluck([0, 2], dur=1/2)"
    changed = modification.unrequested_changes(BASE, added_synth, ["bass"])
    assert changed == ["k1", "s1"]
    restored = modification.restore_players(BASE, added_synth, changed)
    assert restored == f'{KICK}\n{HATS}\n{DARK_BASS}'  # Kick back, new synth gone, bass kept
    assert check_code(restored).ok
    assert modification.unrequested_changes(BASE, restored, ["bass"]) == []


def test_more_hats_keeps_the_bass() -> None:
    more_hats = f'{KICK}\nh1 >> play("-.-.-.-.-.-.-.-.", dur=1/4)\n{DARK_BASS}'
    assert modification.unrequested_changes(BASE, more_hats, ["hihat"]) == ["b1"]
    restored = modification.restore_players(BASE, more_hats, ["b1"])
    assert restored is not None and BASS in restored and DARK_BASS not in restored
    assert 'h1 >> play("-.-.-.-.-.-.-.-.", dur=1/4)' in restored  # The requested change stays


def test_agent_prompt_has_the_modification_policy() -> None:
    prompt = prompts.build_system_prompt()
    assert prompts.MODIFICATION_POLICY in prompt
    assert "keep every other player line exactly" in prompt


# ---------------------------------------------------------------- graph: hint, then restore


def test_bass_darker_gets_one_hint_then_kick_and_hats_are_restored() -> None:
    model, graph, config, result = feedback_turn("Make the bass darker.", BASS_AND_KICK, BASS_AND_KICK)
    payload = proposal(result)
    assert payload["code"] == f'{KICK}\n{HATS}\n{DARK_BASS}'  # k1 and h1 as before, bass darker
    assert check_code(payload["code"]).ok
    values = graph.get_state(config).values
    assert values["players_restored"] == ["k1"]
    hints = [m for m in values["messages"] if isinstance(m, ToolMessage) and "asked only about: bass" in str(m.content)]
    assert len(hints) == 1  # Exactly one fix hint
    assert any(PLAYERS_RESTORED_NOTE in str(m.content) for m in values["messages"] if isinstance(m, ToolMessage))
    assert len(model.received) == 3  # Base proposal, ignored hint, restored proposal


def test_hint_followed_means_no_restore() -> None:
    _, graph, config, result = feedback_turn("Make the bass darker.", BASS_AND_KICK, f'{KICK}\n{HATS}\n{DARK_BASS}')
    assert proposal(result)["code"] == f'{KICK}\n{HATS}\n{DARK_BASS}'
    assert graph.get_state(config).values["players_restored"] == []


def test_full_new_loop_is_not_restricted() -> None:
    new_loop = f'{NEW_KICK}\nh1 >> play("-.-.", dur=1/4)\n{DARK_BASS}'
    model, graph, config, result = feedback_turn("Make a completely new loop", new_loop)
    assert proposal(result)["code"] == new_loop  # Accepted on the first submit, nothing restored
    values = graph.get_state(config).values
    assert values["mod_targets"] == []
    assert len(model.received) == 2
    ok = [m for m in values["messages"] if isinstance(m, ToolMessage) and str(m.content) == SUBMIT_OK_TEXT]
    assert len(ok) == 2


def test_first_message_about_an_existing_loop_is_restricted_too() -> None:
    """The evaluation's follow-up case starts a session with code and 'Make the bass darker.'."""
    model = ScriptedModel(responses=[submit(BASS_AND_KICK), submit(BASS_AND_KICK)])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mod-{next(_threads)}"}}
    result = graph.invoke(initial_state("Make the bass darker.", code=BASE, play_enabled=False), config)
    assert proposal(result)["code"] == f'{KICK}\n{HATS}\n{DARK_BASS}'
