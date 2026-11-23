"""Step 56: direction guard (quieter / louder / darker / brighter on a named instrument),
deterministic instrument labels, explanation length per level and the parameter-name rule."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from helpers import ScriptedModel, ai, call
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from renardo_loop_agent.agent import direction, player_notes, prompts
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.agent.session import history_from_messages
from renardo_loop_agent.agent.state import DIRECTION_FIXED_NOTE
from renardo_loop_agent.memory.context import LongTermMemory
from renardo_loop_agent.security.code_guard import check_code

KICK = 'k1 >> play("x...x...x...x...", dur=1/4)'
HATS = 'h1 >> play("-.-.-.-.", dur=1/4, amp=[0.4, 0.8])'
LOUD_HATS = 'h1 >> play("-.-.-.-.", dur=1/4, amp=[0.5, 1])'
BASS = "b1 >> bass([0, 3], dur=1/2, lpf=1200, amp=0.9)"
BASE = f"{KICK}\n{HATS}\n{BASS}"
QUIETER = "make the hi-hats a bit quieter"

_threads = itertools.count()


def with_hats(hats: str) -> str:
    return BASE.replace(HATS, hats)


def with_bass(bass: str) -> str:
    return BASE.replace(BASS, bass)


# ---------------------------------------------------------------- unit: the guard


def test_live_case_quieter_hats_that_got_louder_are_fixed_from_the_old_value() -> None:
    code, fixes = direction.guard(BASE, with_hats(LOUD_HATS), [QUIETER])
    assert code == with_hats('h1 >> play("-.-.-.-.", dur=1/4, amp=[0.32, 0.64])')  # Old [0.4, 0.8] x 0.8
    assert fixes == [{"player": "h1", "param": "amp", "old": "[0.5, 1]", "new": "[0.32, 0.64]", "word": "quieter"}]
    assert check_code(code).ok


@pytest.mark.parametrize("comment", [QUIETER, "mach die Hi-Hats leiser", "the hats less loud", "lower the volume of the hats"])
def test_unchanged_value_is_fixed_too(comment: str) -> None:
    code, fixes = direction.guard(BASE, BASE, [comment])
    assert "amp=[0.32, 0.64]" in code and len(fixes) == 1


def test_value_moved_the_requested_way_stays() -> None:
    quieter = with_hats('h1 >> play("-.-.-.-.", dur=1/4, amp=[0.3, 0.6])')
    assert direction.guard(BASE, quieter, [QUIETER]) == (quieter, [])
    darker = with_bass("b1 >> bass([0, 3], dur=1/2, lpf=400, amp=0.9)")
    assert direction.guard(BASE, darker, ["Mach den Bass dunkler"]) == (darker, [])


@pytest.mark.parametrize(
    ("comment", "bass", "fixed"),
    [
        ("make the bass louder", BASS, "amp=1"),  # 0.9 x 1.2 = 1.08 -> at most 1.0
        ("make the bass lauter", BASS, "amp=1"),
        ("make the bass darker", BASS, "lpf=840"),  # 1200 x 0.7
        ("make the bass brighter", BASS, "lpf=1680"),  # 1200 x 1.4
        ("den Bass heller", BASS, "lpf=1680"),
        ("make the bass darker", BASS.replace("lpf=1200", "lpf=120"), "lpf=100"),  # 84 -> at least 100
        ("make the bass brighter", BASS.replace("lpf=1200", "lpf=18000"), "lpf=20000"),  # 25200 -> at most 20000
    ],
)
def test_directions_factors_and_limits(comment: str, bass: str, fixed: str) -> None:
    code, fixes = direction.guard(with_bass(bass), with_bass(bass), [comment])
    assert fixed in code and len(fixes) == 1


def test_a_value_at_its_limit_is_not_fixed() -> None:
    at_max = with_bass(BASS.replace("amp=0.9", "amp=1"))
    assert direction.guard(at_max, at_max, ["make the bass louder"]) == (at_max, [])


def test_linvar_bounds_are_moved_and_n_stays() -> None:
    ramp = with_bass(BASS.replace("lpf=1200", "lpf=linvar([600, 1400], 32)"))
    code, fixes = direction.guard(ramp, ramp, ["make the bass darker"])
    assert "lpf=linvar([420, 980], 32)" in code and fixes[0]["new"] == "linvar([420, 980], 32)"
    sine = with_bass(BASS.replace("lpf=1200", "lpf=sinvar([600, 1400], 16)"))
    assert "lpf=sinvar([840, 1960], 16)" in direction.guard(sine, sine, ["make the bass brighter"])[0]


@pytest.mark.parametrize("value", ["var([400, 800])", "P[400, 800]", "linvar([400, 800, 1200], 8)", "800 + 200"])
def test_unknown_forms_are_skipped(value: str) -> None:
    code = with_bass(BASS.replace("lpf=1200", f"lpf={value}"))
    assert direction.guard(code, code, ["make the bass darker"]) == (code, [])


def test_a_value_not_set_before_is_skipped() -> None:
    without_lpf = with_bass("b1 >> bass([0, 3], dur=1/2, amp=0.9)")
    with_lpf = with_bass("b1 >> bass([0, 3], dur=1/2, amp=0.9, lpf=5000)")
    assert direction.guard(without_lpf, with_lpf, ["make the bass darker"]) == (with_lpf, [])


@pytest.mark.parametrize("comment", ["make it darker", "make it quieter", "more energy", "make the hats softer"])
def test_no_guard_without_instrument_or_for_softer(comment: str) -> None:
    assert direction.guard(BASE, with_hats(LOUD_HATS), [comment]) == (with_hats(LOUD_HATS), [])


def test_only_the_named_players_are_guarded() -> None:
    louder_bass = with_bass(BASS.replace("amp=0.9", "amp=1"))
    code, fixes = direction.guard(BASE, louder_bass, [QUIETER])
    assert [f["player"] for f in fixes] == ["h1"]  # The unchanged hats are fixed ...
    assert "amp=1" in code  # ... the louder bass is not named, so it stays


def test_later_comment_wins_and_both_directions_in_one_comment_are_ignored() -> None:
    assert direction.requested_directions(["make the hats quieter", "no, the hats louder"]) == {
        ("hihat", "amp"): (1, "louder")
    }
    assert direction.requested_directions(["hats not louder but quieter"]) == {}


# ---------------------------------------------------------------- graph


def submit(code: str, explanation: str = "Quieter hats.", notes: list[dict[str, str]] | None = None) -> AIMessage:
    args: dict[str, Any] = {"code": code, "explanation": explanation, "next_idea": "Add a pad."}
    if notes is not None:
        args["player_notes"] = notes
    return ai(call("submit_code", **args))


def run(answer: AIMessage, comment: str = QUIETER, decision: str = "keep", level: str = "short") -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """BASE is proposed and decided, then `comment` (chat message after Keep, or Reject comment)
    is answered with `answer`. Returns (graph, config, payload)."""
    model = ScriptedModel(responses=[submit(BASE, "The loop."), answer])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False), explanation=level)  # type: ignore[arg-type]
    config = {"configurable": {"thread_id": f"dir-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats and bass", play_enabled=False), config)
    if decision == "reject":
        result = graph.invoke(Command(resume={"decision": "reject", "comment": comment}), config)
    else:
        graph.invoke(Command(resume={"decision": "keep"}), config)
        result = graph.invoke(Command(resume={"feedback": comment}), config)
    assert len(model.received) == 2  # The fix is no attempt: no retry round
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "confirm"
    return graph, config, payload


FIX = {"player": "h1", "param": "amp", "old": "[0.5, 1]", "new": "[0.32, 0.64]", "word": "quieter"}
FIX_LINE = "🔧 Direction fixed: h1 amp [0.5, 1] → [0.32, 0.64] (quieter)"
# Step 58: every loop proposal gets the tempo line last; "A loop with kick, hats and bass" names
# no style and the scripted LLM searches nothing, so the default of 120 BPM applies
TEMPO_LINE = "⏱ Tempo: 120 BPM - style default"


@pytest.mark.parametrize("decision", ["keep", "reject"])
def test_graph_fixes_the_live_case_for_chat_messages_and_reject_comments(decision: str) -> None:
    graph, config, payload = run(submit(with_hats(LOUD_HATS)), decision=decision)
    assert payload["code"] == with_hats('h1 >> play("-.-.-.-.", dur=1/4, amp=[0.32, 0.64])')
    assert payload["direction_fixes"] == [FIX]
    values = graph.get_state(config).values
    assert values["direction_fixes"] == [FIX] and values["attempts"] == 0
    # The bullet's code part shows the fixed value
    assert payload["player_notes"][0]["code"] == "amp [0.4, 0.8] → [0.32, 0.64]"
    assert any(DIRECTION_FIXED_NOTE in str(m.content) for m in values["messages"] if isinstance(m, ToolMessage))
    entry = [m for m in history_from_messages(values["messages"]) if m.get("note")][-1]  # The latest proposal
    assert entry["note"] == f"{FIX_LINE}\n{TEMPO_LINE}"
    assert player_notes.status_lines(payload) == [FIX_LINE, TEMPO_LINE]


def test_graph_right_direction_has_no_fix() -> None:
    _, _, payload = run(submit(with_hats('h1 >> play("-.-.-.-.", dur=1/4, amp=[0.3, 0.6])')))
    assert payload["direction_fixes"] == []
    assert player_notes.status_lines(payload) == [TEMPO_LINE]  # Step 58: only the tempo line


def test_graph_without_instrument_has_no_guard() -> None:
    _, _, payload = run(submit(with_hats(LOUD_HATS)), comment="make it quieter")
    assert payload["direction_fixes"] == [] and LOUD_HATS in payload["code"]


def test_restored_and_direction_lines_together() -> None:
    lines = player_notes.status_lines(
        {"restored_players": [{"player": "k1", "instrument": "kick"}], "direction_fixes": [FIX]}
    )
    assert lines == ["🔒 Unchanged (not requested): k1 (kick)", FIX_LINE]
    assert player_notes.status_lines({"direction_fixes": [{"player": "h1"}]}) == []  # Incomplete entry


# ---------------------------------------------------------------- labels, explanation length, prompt


def test_instrument_label_comes_from_the_prefix() -> None:
    """Live: b1 was shown as 'jbass (jbass)'."""
    jbass = with_bass("b1 >> jbass([0, 3], dur=1/2, lpf=1200, amp=0.9)")
    note = {"player": "b1", "instrument": "jbass", "why": "A round, warm bass."}
    _, _, payload = run(submit(jbass, "A rounder bass.", [note]), comment="a rounder bass")
    [built] = payload["player_notes"]
    assert (built["instrument"], built["synth"]) == ("bass", "jbass")
    assert "**b1 · bass (jbass)**" in player_notes.notes_markdown(payload["player_notes"])


def test_llm_label_is_the_fallback_for_an_unknown_prefix() -> None:
    from renardo_loop_agent.agent.graph_tools import PlayerNote

    notes = player_notes.build_player_notes("", "p1 >> pluck([0])", [PlayerNote(player="p1", instrument="pluck", why="x")])
    assert notes[0]["instrument"] == "pluck"


THREE = "Softer hats for space. The kick drives the groove. The bass rolls underneath."


@pytest.mark.parametrize(("level", "expected"), [("short", "Softer hats for space."), ("detailed", "Softer hats for space. The kick drives the groove.")])
def test_explanation_is_cut_to_the_level(level: str, expected: str) -> None:
    quieter = with_hats('h1 >> play("-.-.-.-.", dur=1/4, amp=[0.3, 0.6])')
    _, _, payload = run(submit(quieter, THREE), level=level)
    assert payload["explanation"] == expected
    assert prompts.EXPLANATION_SENTENCES_BY_LEVEL == {"short": 1, "detailed": 2}


def test_mix_turns_are_not_cut() -> None:
    """Mix turns keep their deterministic multi-line explanation (tests/test_mix_review.py)."""
    from renardo_loop_agent.agent import modification

    assert modification.first_sentences(THREE, 2) == "Softer hats for space. The kick drives the groove."
    assert modification.first_sentences("", 1) == ""


@pytest.mark.parametrize("level", ["short", "detailed"])
def test_parameter_names_are_never_translated(level: str) -> None:
    prompt = prompts.build_system_prompt(level)  # type: ignore[arg-type]
    assert prompts.PARAMETER_NAMES_RULE in prompt
    for name in ("dur", "lpf", "hpf", "amp", "sus", "oct", "room", "mix", "pan"):
        assert name in prompts.PARAMETER_NAMES
    assert "never translate" in prompts.PARAMETER_NAMES_RULE and "`dur`" in prompts.PARAMETER_NAMES_RULE


# ---------------------------------------------------------------- Step 57: direction-only requests


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("mach die Hi-Hats etwas leiser", True),
        ("make the bass darker", True),
        ("make the hi-hats a bit quieter", True),
        ("mach den Bass dunkler und wärmer", False),  # A second wish
        ("make the bass darker and add swing", False),
        ("make it darker", False),  # No instrument
        ("make h1 quieter", False),  # Player name: in doubt False
        ("make the hats", False),  # No direction
    ],
)
def test_direction_only_detection(comment: str, expected: bool) -> None:
    assert direction.is_direction_only(comment) is expected


LEISER = "mach die Hi-Hats etwas leiser"
# Live: louder, a new pattern, dur and sample
LIVE_ANSWER = 'h1 >> play("--[--]-", dur=1/8, amp=[0.5, 1], sample=2)'
LIVE_NOTE = {"player": "h1", "instrument": "hihat", "why": "A busier rhythm with a brighter sample."}
PARAMS_LINE = "🔒 Unchanged - not requested: h1 pattern, dur, sample"
LEISER_FIX_LINE = "🔧 Direction fixed: h1 amp [0.5, 1] → [0.32, 0.64] (leiser)"


@pytest.mark.parametrize("decision", ["keep", "reject"])
def test_live_case_only_amp_changes(decision: str) -> None:
    answer = submit(with_hats(LIVE_ANSWER), "Busier hats with a new sample.", [LIVE_NOTE])
    graph, config, payload = run(answer, comment=LEISER, decision=decision)
    # Old line plus the fixed amp: pattern, dur and sample are back
    assert payload["code"] == with_hats('h1 >> play("-.-.-.-.", dur=1/4, amp=[0.32, 0.64])')
    assert payload["restored_params"] == [{"player": "h1", "params": ["pattern", "dur", "sample"]}]
    assert payload["explanation"] == ""  # The LLM text described the reset changes
    assert payload["player_notes"] == [
        {"player": "h1", "instrument": "hihat", "synth": "play", "why": "", "code": "amp [0.4, 0.8] → [0.32, 0.64]"}
    ]
    assert player_notes.status_lines(payload) == [PARAMS_LINE, LEISER_FIX_LINE, TEMPO_LINE]
    values = graph.get_state(config).values
    assert values["restored_params"] == payload["restored_params"] and values["attempts"] == 0
    entry = [m for m in history_from_messages(values["messages"]) if m.get("note")][-1]  # The latest proposal
    assert entry["note"] == f"{PARAMS_LINE}\n{LEISER_FIX_LINE}\n{TEMPO_LINE}"


def test_right_direction_without_extra_changes_keeps_the_llm_text() -> None:
    quieter = 'h1 >> play("-.-.-.-.", dur=1/4, amp=[0.3, 0.6])'
    _, _, payload = run(submit(with_hats(quieter), "Quieter hats.", [LIVE_NOTE]), comment=LEISER)
    assert payload["code"] == with_hats(quieter)
    assert payload["explanation"] == "Quieter hats."
    assert payload["player_notes"][0]["why"] == LIVE_NOTE["why"]
    assert payload["restored_params"] == [] and payload["direction_fixes"] == []


def test_right_direction_with_extra_changes_keeps_the_llm_value_and_resets_the_rest() -> None:
    answer = 'h1 >> play("--[--]-", dur=1/8, amp=[0.3, 0.6])'
    _, _, payload = run(submit(with_hats(answer), "Busier, quieter hats."), comment=LEISER)
    assert payload["code"] == with_hats('h1 >> play("-.-.-.-.", dur=1/4, amp=[0.3, 0.6])')  # The LLM's amp stays
    assert payload["direction_fixes"] == []
    assert payload["restored_params"] == [{"player": "h1", "params": ["pattern", "dur"]}]
    assert payload["explanation"] == ""


def test_requests_with_more_wishes_are_not_direction_only() -> None:
    """'... und wärmer': Step 56 still fixes the direction, but nothing else is reset."""
    answer = submit(with_hats(LIVE_ANSWER), "Busier hats.")
    _, _, payload = run(answer, comment="mach die Hi-Hats leiser und knackiger")
    assert "--[--]-" in payload["code"] and "amp=[0.32, 0.64]" in payload["code"]
    assert payload["restored_params"] == []
    assert payload["explanation"] == "Busier hats."


# Loop without amp on the hats and without lpf on the bass
PLAIN = BASE.replace(HATS, 'h1 >> play("-.-.-.-.", dur=1/4)').replace(BASS, "b1 >> bass([0, 3], dur=1/2)")


def test_fallback_missing_amp_counts_as_1() -> None:
    code, fixes = direction.guard(PLAIN, PLAIN, ["make the hi-hats quieter"], fallback=True)
    assert 'h1 >> play("-.-.-.-.", dur=1/4, amp=0.8)' in code
    assert fixes == [{"player": "h1", "param": "amp", "old": "not set", "new": "0.8", "word": "quieter"}]
    assert direction.guard(PLAIN, PLAIN, ["make the hi-hats quieter"]) == (PLAIN, [])  # Step 56: skipped


def test_fallback_missing_lpf() -> None:
    # darker, neither the loop nor the LLM sets lpf: 2000
    code, fixes = direction.guard(PLAIN, PLAIN, ["make the bass darker"], fallback=True)
    assert "b1 >> bass([0, 3], dur=1/2, lpf=2000)" in code and fixes[0]["new"] == "2000"
    # darker, the LLM sets lpf: its value stays
    llm = PLAIN.replace("dur=1/2)", "dur=1/2, lpf=900)")
    assert direction.guard(PLAIN, llm, ["make the bass darker"], fallback=True) == (llm, [])
    # brighter without lpf: nothing to do
    assert direction.guard(PLAIN, PLAIN, ["make the bass brighter"], fallback=True) == (PLAIN, [])


def test_graph_fallback_amp_in_a_direction_only_turn() -> None:
    model = ScriptedModel(responses=[submit(PLAIN, "The loop."), submit(PLAIN, "Quieter hats.")])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"dir-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats and bass", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": LEISER}), config)
    payload = result["__interrupt__"][0].value
    assert 'h1 >> play("-.-.-.-.", dur=1/4, amp=0.8)' in payload["code"]
    assert player_notes.status_lines(payload) == ["🔧 Direction fixed: h1 amp not set → 0.8 (leiser)", TEMPO_LINE]
    assert payload["explanation"] == ""


def test_params_line_format() -> None:
    reset = [{"player": "h1", "params": ["pattern", "dur"]}, {"player": "b1", "params": ["removed"]}]
    assert player_notes.params_line(reset) == "🔒 Unchanged - not requested: h1 pattern, dur; b1 removed"
    assert player_notes.params_line([]) == "" and player_notes.params_line(None) == ""
