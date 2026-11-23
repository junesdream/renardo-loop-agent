"""Step 54: per-player explanation in loop mode. submit_code.player_notes (schema), the notes
validate builds (restored and unchanged players dropped, code part from the diff, code part
alone without an LLM note), the shared formatters (chat history, CLI) and old checkpoints
without the field. The code card rendering is tested in test_app.py."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from helpers import ScriptedModel, ai, call
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import ValidationError

from renardo_loop_agent.agent import player_notes, prompts
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.agent.graph_tools import (
    WHY_MAX_WORDS,
    WHY_MAX_WORDS_CONTEXT,
    PlayerNote,
    SectionCodeArgs,
    SubmitCodeArgs,
)
from renardo_loop_agent.agent.session import history_from_messages
from renardo_loop_agent.agent.state import SUBMIT_OK_TEXT
from renardo_loop_agent.memory.context import LongTermMemory

KICK = 'k1 >> play("x...x...x...x...", dur=1/4)'
HATS = 'h1 >> play("..-...-...-...-.", dur=1/4)'
BASS = "b1 >> bass([0, 3], dur=1/2, lpf=1200)"
DARK_BASS = "b1 >> bass([0, 3], dur=1/2, lpf=400)"
PERC = 'c1 >> play("....u.......u...", dur=1/4, amp=0.6)'
BUSY_PERC = 'c1 >> play("..u...u...u.u...", dur=1/4, amp=0.7)'
PAD = "a1 >> pads([0, 2, 4], dur=8, amp=0.4)"
BASE = f"{KICK}\n{HATS}\n{BASS}"
PAD_BASE = f"{BASE}\n{PERC}"
IDEA = "Add a soft synth pad to create atmosphere and depth."
PAD_WHY = "Soft sustained chords that fill the space behind the drums, warm and slow, typical for deep hypnotic techno."

_threads = itertools.count()


def note(player: str, instrument: str, why: str) -> dict[str, str]:
    return {"player": player, "instrument": instrument, "why": why}


def submit(code: str, explanation: str, notes: list[dict[str, str]] | None = None) -> AIMessage:
    args: dict[str, Any] = {"code": code, "explanation": explanation, "next_idea": "Add a pad."}
    if notes is not None:
        args["player_notes"] = notes
    return ai(call("submit_code", **args))


def payload_of(result: dict[str, Any]) -> dict[str, Any]:
    assert "__interrupt__" in result, "graph did not stop at an interrupt"
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "confirm"
    return payload


def feedback_turn(base: str, comment: str, answer: AIMessage) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """`base` is proposed and kept, then `comment` is answered with `answer`."""
    model = ScriptedModel(responses=[submit(base, "The loop."), answer])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"notes-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats, bass and percussion", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": comment}), config)
    assert len(model.received) == 2  # Notes are built in code: no retry
    return graph, config, payload_of(result)


# ---------------------------------------------------------------- schema


def test_player_notes_default_to_an_empty_list() -> None:
    """Arrangement mode, old checkpoints and the evaluation send no player_notes."""
    args = {"code": KICK, "explanation": "A kick.", "next_idea": "Add hats."}
    assert SubmitCodeArgs.model_validate(args).player_notes == []
    assert SectionCodeArgs.model_validate({"code": KICK, "explanation": "A kick."}).player_notes == []
    schema = SubmitCodeArgs.model_json_schema()
    assert "player_notes" in schema["properties"]
    assert "player_notes" not in schema["required"]


def test_player_note_validation() -> None:
    assert PlayerNote(player="A1 (pad)", instrument=" pad ", why="  Warm   chords. ").model_dump() == {
        "player": "a1",
        "instrument": "pad",
        "why": "Warm chords.",
    }
    with pytest.raises(ValidationError):
        PlayerNote(player="pad", instrument="pad", why="Warm chords.")  # No player name
    with pytest.raises(ValidationError):
        PlayerNote(player="a1", instrument="pad", why="   ")
    long_why = " ".join(f"w{i}" for i in range(WHY_MAX_WORDS + 10))
    cut = PlayerNote(player="a1", instrument="pad", why=long_why).why
    assert cut.endswith(" …") and len(cut.removesuffix(" …").split()) == WHY_MAX_WORDS  # Cut, no retry
    # An invalid note makes the whole submit_code call invalid (Step 49 error path)
    with pytest.raises(ValidationError):
        SubmitCodeArgs.model_validate(
            {"code": KICK, "explanation": "x", "next_idea": "y", "player_notes": [{"player": "a1"}]}
        )


# ---------------------------------------------------------------- built notes


def test_new_and_changed_players_get_a_code_part_and_unchanged_ones_no_note() -> None:
    code = f"{KICK}\n{HATS}\n{DARK_BASS}\n{PAD}"
    notes = [
        PlayerNote(player="a1", instrument="pad", why=PAD_WHY),
        PlayerNote(player="k1", instrument="kick", why="The steady pulse."),  # Unchanged: dropped
    ]
    assert player_notes.build_player_notes(BASE, code, notes) == [
        {"player": "b1", "instrument": "bass", "synth": "bass", "why": "", "code": "lpf 1200 → 400"},
        {"player": "a1", "instrument": "pad", "synth": "pads", "why": PAD_WHY, "code": "pads, notes [0, 2, 4], dur 8, amp 0.4"},
    ]


def test_first_proposal_notes_every_player_and_a_missing_note_shows_only_the_code_part() -> None:
    model = ScriptedModel(
        responses=[submit(BASE, "A rolling groove.", [note("k1", "kick", "Four-on-the-floor pulse that drives the loop.")])]
    )
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"notes-{next(_threads)}"}}
    payload = payload_of(graph.invoke(initial_state("A loop with kick, hats and bass", play_enabled=False), config))
    assert payload["explanation"] == "A rolling groove."
    assert payload["player_notes"] == [
        {
            "player": "k1",
            "instrument": "kick",
            "synth": "play",
            "why": "Four-on-the-floor pulse that drives the loop.",
            "code": 'play, pattern "x...x...x...x...", dur 1/4',
        },
        {"player": "h1", "instrument": "hihat", "synth": "play", "why": "", "code": 'play, pattern "..-...-...-...-.", dur 1/4'},
        {"player": "b1", "instrument": "bass", "synth": "bass", "why": "", "code": "bass, notes [0, 3], dur 1/2, lpf 1200"},
    ]
    assert graph.get_state(config).values["player_notes"] == payload["player_notes"]


def test_restore_drops_the_notes_of_restored_players() -> None:
    answer = submit(
        f"{KICK}\n{HATS}\n{BASS}\n{BUSY_PERC}\n{PAD}",
        "A soft pad for depth.",
        [note("a1", "pad", PAD_WHY), note("c1", "percussion", "Busier snare for more drive.")],
    )
    graph, config, payload = feedback_turn(PAD_BASE, IDEA, answer)
    assert graph.get_state(config).values["players_restored"] == ["c1"]
    assert payload["code"] == f"{PAD_BASE}\n{PAD}"
    assert [n["player"] for n in payload["player_notes"]] == ["a1"]  # No note for the restored c1
    assert payload["player_notes"][0]["why"] == PAD_WHY
    assert "Busier" not in player_notes.notes_markdown(payload["player_notes"])


def test_notes_are_stored_with_the_accepted_submit_call_for_the_history() -> None:
    answer = submit(f"{KICK}\n{HATS}\n{DARK_BASS}", "Darker bass.", [note("b1", "bass", "Deeper and rounder low end.")])
    graph, config, payload = feedback_turn(BASE, "Make the bass darker.", answer)
    history = history_from_messages(graph.get_state(config).values["messages"])
    assert history[-1]["text"] == (
        "Darker bass.\n\n- **b1 · bass (bass)** Deeper and rounder low end.  \n  *Code:* `lpf 1200 → 400`"
        "\n\n*Next idea: Add a pad.*"
    )
    assert payload["player_notes"][0]["code"] == "lpf 1200 → 400"


# ---------------------------------------------------------------- formatters and old checkpoints


BUILT = [
    {"player": "a1", "instrument": "pad", "synth": "pads", "why": PAD_WHY, "code": "pads, notes [0, 2, 4], dur 8"},
    {"player": "b1", "instrument": "bass", "synth": "bass", "why": "", "code": "lpf 1200 → 400"},
]


def test_markdown_and_cli_text() -> None:
    assert player_notes.notes_markdown(BUILT) == (
        f"- **a1 · pad (pads)** {PAD_WHY}  \n  *Code:* `pads, notes [0, 2, 4], dur 8`\n"
        "- **b1 · bass (bass)**  \n  *Code:* `lpf 1200 → 400`"
    )
    assert player_notes.notes_text(BUILT) == (
        f"- a1 · pad (pads): {PAD_WHY}\n    Code: pads, notes [0, 2, 4], dur 8\n- b1 · bass (bass)\n    Code: lpf 1200 → 400"
    )
    assert player_notes.proposal_markdown("A pad.", []) == "A pad."


def test_old_checkpoints_and_raw_notes_show_the_explanation_only() -> None:
    """Submit args from before Step 54 have no player_notes; raw LLM notes (arrangement mode)
    have no code part. Neither is shown as bullets, and nothing fails."""
    old = ai(call("submit_code", code=KICK, explanation="A kick.", next_idea=""))
    raw = ai(call("submit_code", code=KICK, explanation="A section.", next_idea="", player_notes=[note("k1", "kick", "x")]))
    messages = [
        HumanMessage(content="Make a kick"),
        old,
        ToolMessage(content=SUBMIT_OK_TEXT, tool_call_id=old.tool_calls[0]["id"]),
        raw,
        ToolMessage(content=SUBMIT_OK_TEXT, tool_call_id=raw.tool_calls[0]["id"]),
    ]
    assert [m["text"] for m in history_from_messages(messages)] == ["Make a kick", "A kick.", "A section."]
    assert player_notes.notes_markdown(None) == "" and player_notes.notes_text("broken") == ""


# ---------------------------------------------------------------- Step 55: restored players as a line, why per level


def test_restored_players_are_a_payload_field_and_a_history_note() -> None:
    answer = submit(f"{KICK}\n{HATS}\n{BASS}\n{BUSY_PERC}\n{PAD}", "A soft pad for depth. Made the snare busier.")
    graph, config, payload = feedback_turn(PAD_BASE, IDEA, answer)
    assert payload["explanation"] == "A soft pad for depth."  # No "Kept unchanged ..." sentence
    assert payload["restored_players"] == [{"player": "c1", "instrument": "percussion"}]
    assert graph.get_state(config).values["restored_players"] == payload["restored_players"]
    # Step 58: every loop proposal also has the tempo line; the restore line comes first
    entry = [m for m in history_from_messages(graph.get_state(config).values["messages"]) if m.get("note")][-1]
    assert entry["note"] == "🔒 Unchanged (not requested): c1 (percussion)\n⏱ Tempo: 120 BPM - style default"
    assert "Unchanged" not in entry["text"] and "Kept unchanged" not in entry["text"]


def test_no_restore_means_no_restored_players() -> None:
    answer = submit(f"{KICK}\n{HATS}\n{DARK_BASS}", "Darker bass.")
    graph, config, payload = feedback_turn(BASE, "Make the bass darker.", answer)
    assert payload["restored_players"] == []
    # Step 58: the tempo line is there, but no 🔒 line
    assert not any("🔒" in m.get("note", "") for m in history_from_messages(graph.get_state(config).values["messages"]))


def test_restored_line_format() -> None:
    restored = [{"player": "h1", "instrument": "hihat"}, {"player": "p1", "instrument": ""}]
    assert player_notes.restored_line(restored) == "🔒 Unchanged (not requested): h1 (hihat), p1"
    assert player_notes.restored_line([]) == "" and player_notes.restored_line(None) == ""


def test_old_checkpoint_with_the_restore_sentence_stays_readable() -> None:
    """Before Step 55 the note was a sentence in the explanation and there was no field."""
    text = "A soft pad. Kept unchanged as you asked only about synth, pad: c1 (percussion)."
    old = ai(call("submit_code", code=f"{PAD_BASE}\n{PAD}", explanation=text, next_idea=""))
    messages = [HumanMessage(content=IDEA), old, ToolMessage(content=SUBMIT_OK_TEXT, tool_call_id=old.tool_calls[0]["id"])]
    assert history_from_messages(messages)[1] == {"role": "assistant", "text": text, "code": f"{PAD_BASE}\n{PAD}"}


LONG_WHY = " ".join(f"w{i}" for i in range(60))


@pytest.mark.parametrize(("level", "limit"), [("short", 30), ("detailed", 50)])
def test_why_is_cut_at_the_limit_of_the_explanation_level(level: str, limit: int) -> None:
    assert prompts.WHY_MAX_WORDS_BY_LEVEL[level] == limit
    model = ScriptedModel(responses=[submit(BASE, "A groove.", [note("k1", "kick", LONG_WHY)])])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False), explanation=level)  # type: ignore[arg-type]
    config = {"configurable": {"thread_id": f"notes-{next(_threads)}"}}
    payload = payload_of(graph.invoke(initial_state("A loop with kick, hats and bass", play_enabled=False), config))
    why = payload["player_notes"][0]["why"]
    assert why.endswith(" …") and len(why.removesuffix(" …").split()) == limit


def test_why_limit_from_the_validation_context() -> None:
    args = {"code": KICK, "explanation": "x", "next_idea": "y", "player_notes": [note("k1", "kick", LONG_WHY)]}
    detailed = SubmitCodeArgs.model_validate(args, context={WHY_MAX_WORDS_CONTEXT: 50}).player_notes[0].why
    assert len(detailed.removesuffix(" …").split()) == 50
    assert len(SubmitCodeArgs.model_validate(args).player_notes[0].why.removesuffix(" …").split()) == WHY_MAX_WORDS
