"""Regression tests for the modification policy (Step 36): a comment on the current loop changes
only the targeted instruments. Unit tests of modification.py and graph tests with a scripted
model: a proposal with the requested change gets the untargeted players restored at once
(Step 52); otherwise one fix hint, then the untargeted players are restored from the previous loop."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from helpers import ScriptedModel, ai, call
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from renardo_loop_agent.agent import modification, player_notes, prompts
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.agent.nodes import validate as validate_node
from renardo_loop_agent.agent.state import PLAYERS_RESTORED_NOTE, SUBMIT_OK_TEXT
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory.context import LongTermMemory
from renardo_loop_agent.security.code_guard import GuardIssue, GuardResult, check_code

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


def test_bass_darker_restores_kick_and_hats_at_once() -> None:
    """Step 52: the darker bass is there, so the kick is restored without a fix hint."""
    model, graph, config, result = feedback_turn("Make the bass darker.", BASS_AND_KICK, BASS_AND_KICK)
    payload = proposal(result)
    assert payload["code"] == f'{KICK}\n{HATS}\n{DARK_BASS}'  # k1 and h1 as before, bass darker
    assert check_code(payload["code"]).ok
    values = graph.get_state(config).values
    assert values["players_restored"] == ["k1"]
    hints = [m for m in values["messages"] if isinstance(m, ToolMessage) and "asked only about: bass" in str(m.content)]
    assert len(hints) == 0  # No fix hint: the requested change is there
    assert any(PLAYERS_RESTORED_NOTE in str(m.content) for m in values["messages"] if isinstance(m, ToolMessage))
    assert len(model.received) == 2  # Base proposal, restored proposal (no retry)


def test_extra_change_is_restored_immediately() -> None:
    """Step 52: the darker bass is there, so the extra kick change is restored at once. The second
    scripted answer (one that would follow a hint) is never requested."""
    model, graph, config, result = feedback_turn("Make the bass darker.", BASS_AND_KICK, f'{KICK}\n{HATS}\n{DARK_BASS}')
    payload = proposal(result)
    assert payload["code"] == f'{KICK}\n{HATS}\n{DARK_BASS}'
    assert graph.get_state(config).values["players_restored"] == ["k1"]
    assert len(model.received) == 2  # Base proposal + one call for the feedback turn: no hint turn
    # Step 55: the restore is its own payload field (UI line), no longer a sentence in the text
    assert payload["restored_players"] == [{"player": "k1", "instrument": "kick"}]
    assert "Kept unchanged" not in payload["explanation"]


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


# ---------------------------------------------------------------- Step 44: live test bugs

PAD = "a1 >> pads([0, 2], dur=8)"
PLUCK = "s1 >> pluck([0, 2, 4], dur=1/2)"
PAD_BASE = f"{KICK}\n{HATS}\n{PAD}\n{PLUCK}"
SECOND_PLUCK = "s2 >> pluck([4, 7], dur=1/4)"
SAMPLE_KICK = 'k1 >> play("x...x...x...x...", dur=1/4, sample=2)'
# Bug 1 + 2: s2 added, but also a new kick and the pad gone
BUG_ANSWER = f"{SAMPLE_KICK}\n{HATS}\n{PLUCK}\n{SECOND_PLUCK}"
BUG_COMMENT = "add another pentatoic melodie synth part over the frist melodie line"


def turn(base: str, comment: str, *proposals: str, decision: str = "keep") -> tuple[ScriptedModel, Any, dict[str, Any], dict[str, Any]]:
    """`base` is proposed and kept (or copied), then `comment` is sent as feedback; `proposals`
    answer it in order. Returns (model, graph, config, result of the feedback run)."""
    model = ScriptedModel(responses=[submit(base, "The loop."), *(submit(code) for code in proposals)])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mod-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats, pad and pluck", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": decision}), config)
    result = graph.invoke(Command(resume={"feedback": comment}), config)
    return model, graph, config, result


@pytest.mark.parametrize(
    ("comment", "targets"),
    [
        (BUG_COMMENT, ["synth"]),  # Typos around a known word
        ("the sytnh is too loud", ["synth"]),  # Typo in the instrument word itself
        ("more snaer please", ["percussion"]),
        ("Füge eine Melodie hinzu", ["synth"]),  # German
        ("Die Melodie soll heller klingen", ["synth"]),
        ("noch eine Fläche dazu", ["pad"]),
        ("bring in a pluck", ["synth"]),
        ("an arp over the lead", ["synth"]),
        ("let it rise, shake it up", []),  # Everyday words are no typo of an instrument word
        ("a sweet chorus feel", []),
    ],
)
def test_typos_aliases_and_german_words(comment: str, targets: list[str]) -> None:
    assert modification.restriction_for(comment, BASE) == targets


@pytest.mark.parametrize(
    ("comment", "targets"),
    [
        ("add something dreamy on top", [modification.NEW_LAYER]),
        ("Füge etwas Verträumtes hinzu", [modification.NEW_LAYER]),
        ("add more energy", []),  # "add more ..." changes the loop, it is no new layer
        ("make it darker", []),  # No instrument, no add: no restriction (documented)
    ],
)
def test_add_request_without_instrument_is_a_new_layer(comment: str, targets: list[str]) -> None:
    assert modification.restriction_for(comment, BASE) == targets


def test_new_layer_allows_new_players_and_protects_every_existing_one() -> None:
    added = f'{KICK}\nh1 >> play("-.-.", dur=1/4)\n{BASS}\np1 >> pluck([0])\n{SECOND_PLUCK}'
    with_unknown = f"{BASE}\np1 >> pluck([0])"
    # h1 changed: flagged; s2 is new: allowed; p1 (unknown layer) existed and is unchanged
    assert modification.unrequested_changes(with_unknown, added, [modification.NEW_LAYER]) == ["h1"]
    assert "a new layer" in modification.modification_hint([modification.NEW_LAYER], ["h1"])


def test_removed_player_is_flagged_unless_the_user_asked() -> None:
    without_pad = f"{KICK}\n{HATS}\n{PLUCK}"
    stopped_pad = f"{KICK}\n{HATS}\na1.stop()\n{PLUCK}"
    assert modification.removed_players(PAD_BASE, without_pad, ["make it darker"]) == ["a1"]
    assert modification.removed_players(PAD_BASE, stopped_pad, ["make it darker"]) == ["a1"]
    assert modification.removed_players(PAD_BASE, without_pad, ["remove the pad"]) == []
    assert modification.removed_players(PAD_BASE, without_pad, ["Nimm die Fläche raus"]) == []
    assert modification.removed_players(PAD_BASE, without_pad, ["stop a1"]) == []
    assert modification.removed_players(PAD_BASE, without_pad, ["remove the hats"]) == ["a1"]  # Other layer
    restored = modification.restore_players(PAD_BASE, without_pad, ["a1"])
    assert restored is not None and PAD in restored and check_code(restored).ok


def test_kick_is_fixed_after_keep_unless_the_comment_names_it() -> None:
    new_kick = PAD_BASE.replace(KICK, SAMPLE_KICK)
    assert modification.kick_changes(PAD_BASE, new_kick, ["add a soft snare"], kick_fixed=True) == ["k1"]
    assert modification.kick_changes(PAD_BASE, new_kick, ["add a soft snare"], kick_fixed=False) == []
    assert modification.kick_changes(PAD_BASE, new_kick, ["make the kick harder"], kick_fixed=True) == []
    assert modification.kick_changes(PAD_BASE, PAD_BASE.replace('"', "'"), ["x"], kick_fixed=True) == []


def test_graph_feedback_with_typos_restores_pad_and_kick() -> None:
    """Bug 1 + 2 as a chat message: only s2 may be added."""
    _, graph, config, result = turn(PAD_BASE, BUG_COMMENT, BUG_ANSWER, BUG_ANSWER)
    payload = proposal(result)
    assert payload["code"] == f"{PAD}\n{KICK}\n{HATS}\n{PLUCK}\n{SECOND_PLUCK}"  # Removed pad back at the top
    assert check_code(payload["code"]).ok
    assert graph.get_state(config).values["players_restored"] == ["a1", "k1"]
    # Step 55: field instead of the "Kept unchanged ..." sentence
    assert payload["restored_players"] == [{"player": "a1", "instrument": "pad"}, {"player": "k1", "instrument": "kick"}]
    assert "Kept unchanged" not in payload["explanation"]


def test_graph_reject_comment_follows_the_same_policy() -> None:
    """Bug 1 + 2 as it happened: the comment came with Reject on a proposal of an unrestricted
    turn, and was ignored by the policy. The rejected proposal is the base now."""
    model = ScriptedModel(responses=[submit(PAD_BASE, "The loop."), submit(BUG_ANSWER), submit(BUG_ANSWER)])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mod-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats, pad and pluck", play_enabled=False), config)
    result = graph.invoke(Command(resume={"decision": "reject", "comment": BUG_COMMENT}), config)
    payload = proposal(result)
    assert payload["code"] == f"{PAD}\n{KICK}\n{HATS}\n{PLUCK}\n{SECOND_PLUCK}"
    values = graph.get_state(config).values
    assert values["mod_targets"] == ["synth"]
    assert values["mod_base"] == PAD_BASE
    assert values["players_restored"] == ["a1", "k1"]
    assert [r["player"] for r in payload["restored_players"]] == ["a1", "k1"]  # Step 55: field, not text
    assert len(model.received) == 2  # Proposal, restored proposal (s2 added: restored at once, Step 52)


def test_graph_add_request_without_instrument_keeps_every_existing_player() -> None:
    changed_hats = f'{KICK}\nh1 >> play("-.-.", dur=1/4)\n{BASS}\n{PLUCK}'
    _, graph, config, result = turn(BASE, "add something dreamy", changed_hats, changed_hats)
    assert proposal(result)["code"] == f"{BASE}\n{PLUCK}"  # Hats back, the new pluck stays
    values = graph.get_state(config).values
    assert values["mod_targets"] == [modification.NEW_LAYER]
    assert values["players_restored"] == ["h1"]


def test_graph_unrequested_removal_is_restored_without_targets() -> None:
    darker = f"{KICK}\n{HATS}\ns1 >> pluck([0, 2, 4], dur=1/2, lpf=800)"
    _, graph, config, result = turn(PAD_BASE, "make it darker", darker, darker)
    payload = proposal(result)
    assert PAD in payload["code"] and "lpf=800" in payload["code"]
    assert graph.get_state(config).values["players_restored"] == ["a1"]
    # Step 55: also without targets the restore is the field, not a sentence
    assert payload["restored_players"] == [{"player": "a1", "instrument": "pad"}]
    assert "Kept unchanged" not in payload["explanation"]


def test_graph_explicit_remove_the_pad_is_allowed() -> None:
    without_pad = f"{KICK}\n{HATS}\n{PLUCK}"
    model, graph, config, result = turn(PAD_BASE, "remove the pad", without_pad)
    assert proposal(result)["code"] == without_pad  # Accepted on the first submit
    assert graph.get_state(config).values["players_restored"] == []
    assert len(model.received) == 2


def test_graph_kick_stays_after_keep_on_a_request_without_the_kick() -> None:
    """Bug 3: 'add a soft snare' after Keep changed the kick sample."""
    snare = 'c1 >> play("....u.......u...", dur=1/4, amp=0.6)'
    answer = f"{PAD_BASE.replace(KICK, SAMPLE_KICK)}\n{snare}"
    _, graph, config, result = turn(PAD_BASE, "add a soft snare", answer, answer)
    assert proposal(result)["code"] == f"{PAD_BASE}\n{snare}"
    assert graph.get_state(config).values["players_restored"] == ["k1"]


def test_graph_kick_stays_after_keep_also_without_targets() -> None:
    answer = PAD_BASE.replace(KICK, SAMPLE_KICK).replace(PLUCK, "s1 >> pluck([0, 2, 4], dur=1/2, lpf=800)")
    _, graph, config, result = turn(PAD_BASE, "make it darker", answer, answer)
    assert KICK in proposal(result)["code"] and "lpf=800" in proposal(result)["code"]
    assert graph.get_state(config).values["players_restored"] == ["k1"]


def test_graph_make_the_kick_harder_is_allowed_after_keep() -> None:
    harder = PAD_BASE.replace(KICK, 'k1 >> play("X...X...X...X...", dur=1/4)')
    model, graph, config, result = turn(PAD_BASE, "make the kick harder", harder)
    assert proposal(result)["code"] == harder
    assert graph.get_state(config).values["players_restored"] == []
    assert len(model.received) == 2


def test_graph_kick_may_change_before_the_first_keep() -> None:
    """Decision 35: the kick varies until the first Keep (Copy does not fix it)."""
    answer = PAD_BASE.replace(KICK, SAMPLE_KICK)
    model, _, _, result = turn(PAD_BASE, "make it darker", answer, decision="copy")
    assert proposal(result)["code"] == answer
    assert len(model.received) == 2


# ---------------------------------------------------------------- Step 52: restore at once when the request is met

PERC = 'c1 >> play("....u.......u...", dur=1/4, amp=0.6)'
BUSY_PERC = 'c1 >> play("..u...u...u.u...", dur=1/4, amp=0.7)'
BUSY_HATS = 'h1 >> play("-.-.-.-.-.-.-.-.", dur=1/4)'
SOFT_PAD = "a1 >> pads([0, 2, 4], dur=8, amp=0.4)"
OTHER_PAD = "a1 >> pads([0, 3, 5], dur=8, amp=0.3)"
# The session of the LangSmith trace: k1, b1, h1, c1
TRACE_BASE = f"{KICK}\n{BASS}\n{HATS}\n{PERC}"
IDEA = "Add a soft synth pad to create atmosphere and depth."
# Submit 1: pad added, but c1 changed as well
PAD_AND_PERC = f"{KICK}\n{BASS}\n{HATS}\n{BUSY_PERC}\n{SOFT_PAD}"
PAD_ONLY = f"{TRACE_BASE}\n{SOFT_PAD}"
# Submits 2 and 3: hats changed instead, pad missing (restored, this was the base: a duplicate)
HATS_NO_PAD = TRACE_BASE.replace(HATS, BUSY_HATS)


def tool_texts(graph: Any, config: dict[str, Any]) -> list[str]:
    return [str(m.content) for m in graph.get_state(config).values["messages"] if isinstance(m, ToolMessage)]


def test_restore_unrequested_keeps_the_request_and_puts_back_the_rest() -> None:
    targets = modification.restriction_for(IDEA, TRACE_BASE)
    assert targets == ["synth", "pad"]
    assert modification.policy_violations(TRACE_BASE, PAD_AND_PERC, targets, [IDEA], kick_fixed=True) == ["c1"]
    assert modification.restore_unrequested(TRACE_BASE, PAD_AND_PERC, ["c1"], targets) == PAD_ONLY
    # The requested change is missing after the restore: no immediate restore
    assert modification.restore_unrequested(TRACE_BASE, HATS_NO_PAD, ["h1"], targets) is None
    # No targets ("make it darker"): the old path (hint, then restore)
    assert modification.restore_unrequested(TRACE_BASE, PAD_AND_PERC, ["c1"], []) is None


def test_requested_change_counts_targeted_layers_and_new_layers_only() -> None:
    assert modification.requested_change_made(TRACE_BASE, PAD_ONLY, ["pad"])
    assert not modification.requested_change_made(TRACE_BASE, PAD_ONLY, ["bass"])
    assert not modification.requested_change_made(TRACE_BASE, TRACE_BASE, ["pad"])
    assert modification.requested_change_made(TRACE_BASE, PAD_ONLY, [modification.NEW_LAYER])
    # An edited existing player is no new layer
    assert not modification.requested_change_made(TRACE_BASE, HATS_NO_PAD, [modification.NEW_LAYER])


def test_graph_next_idea_trace_is_accepted_at_once_with_c1_restored() -> None:
    """The LangSmith trace: Next idea "Add a soft synth pad ..." in a session with k1, b1, h1, c1.
    Before: hint for c1, then the hats changed instead (restored = the base = a duplicate) twice,
    and the agent stopped. Now the first proposal is accepted with c1 put back, no attempt used."""
    model = ScriptedModel(
        responses=[
            submit(TRACE_BASE, "Kick, bass, hats and snare."),
            submit(PAD_AND_PERC, "Added a soft pad for atmosphere and depth. Made the snare busier."),
            submit(HATS_NO_PAD, "Busier hats."),
            submit(HATS_NO_PAD, "Busier hats."),
        ]
    )
    graph = build_graph(chat_model=model, memory=LongTermMemory())  # Repeat check on, as live
    config = {"configurable": {"thread_id": f"mod-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, bass, hats and snare", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": IDEA}), config)

    payload = proposal(result)  # Before the fix: no interrupt, status "failed"
    assert payload["code"] == PAD_ONLY  # Pad added, c1 exactly as before
    assert check_code(payload["code"]).ok
    # Step 55: the "Kept unchanged" sentence moved into restored_players (a UI line)
    assert payload["explanation"] == "Added a soft pad for atmosphere and depth."
    assert payload["restored_players"] == [{"player": "c1", "instrument": "percussion"}]
    values = graph.get_state(config).values
    assert values["status"] == "awaiting_confirmation"
    assert values["players_restored"] == ["c1"]
    assert values["attempts"] == 0
    texts = tool_texts(graph, config)
    assert not any("asked only about" in t for t in texts)  # No hint to the LLM
    assert not any(t == memory_context.DUPLICATE_ERROR for t in texts)
    assert any(PLAYERS_RESTORED_NOTE in t for t in texts)
    assert len(model.received) == 2  # Base proposal and the one accepted proposal: no retry


def test_graph_restore_with_invalid_code_keeps_the_hint_path(monkeypatch: pytest.MonkeyPatch) -> None:
    real_check = validate_node.check_code

    def check(code: str, **kwargs: Any) -> GuardResult:
        if code == PAD_ONLY:  # The restored code fails the guard
            return GuardResult(ok=False, issues=[GuardIssue(kind="name", message="Unknown synth", line=5)])
        return real_check(code, **kwargs)

    monkeypatch.setattr(validate_node, "check_code", check)
    following = f"{TRACE_BASE}\n{OTHER_PAD}"
    model, graph, config, result = turn(TRACE_BASE, IDEA, PAD_AND_PERC, following)
    assert proposal(result)["code"] == following
    assert graph.get_state(config).values["players_restored"] == []
    hints = [t for t in tool_texts(graph, config) if "asked only about: synth, pad" in t]
    assert len(hints) == 1
    assert len(model.received) == 3  # Proposal, hint, proposal that follows it


def test_graph_missing_request_keeps_the_hint_path() -> None:
    perc_only = TRACE_BASE.replace(PERC, BUSY_PERC)  # c1 changed, no pad
    model, graph, config, result = turn(TRACE_BASE, IDEA, perc_only, PAD_ONLY)
    assert proposal(result)["code"] == PAD_ONLY
    assert graph.get_state(config).values["players_restored"] == []
    hints = [t for t in tool_texts(graph, config) if "asked only about: synth, pad" in t and "c1 (percussion)" in t]
    assert len(hints) == 1
    assert len(model.received) == 3


# ---------------------------------------------------------------- Steps 53-54: requested change explained from the diff
# Step 54 moved the Step 53 diff sentence out of the explanation into the per-player notes
# (state["player_notes"], payload["player_notes"]): the explanation after a restore is the
# remaining LLM sentences plus the "Kept unchanged" note again, the code facts are in the notes.
# Step 55 moved the "Kept unchanged" note into payload["restored_players"] (a UI line).


def explained_turn(base: str, comment: str, code: str, explanation: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """`base` is proposed and kept, then `comment` is answered with `code` and `explanation`.
    Returns (graph, config, proposal payload)."""
    model = ScriptedModel(responses=[submit(base, "The loop."), submit(code, explanation)])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mod-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats, bass and percussion", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": comment}), config)
    assert len(model.received) == 2  # No hint turn in these cases
    return graph, config, proposal(result)


def test_code_parts_for_added_changed_and_removed_players() -> None:
    """Step 53 tested whole sentences ('Added a1 (pad): ...'); Step 54 shows the same facts as
    the code part of a player note, so the test checks code_part."""
    new_pad = f"{BASE}\na1 >> pads([0, 2, 4, 5], dur=8, amp=0.3, scale=Scale.minor)"
    assert modification.code_part(BASE, new_pad, "a1") == "pads, notes [0, 2, 4, 5], dur 8, amp 0.3, Scale.minor"
    loud = BASE.replace(BASS, "b1 >> bass([0, 3], dur=1/2, lpf=350, amp=0.8)")
    quiet = BASE.replace(BASS, "b1 >> bass([0, 3], dur=1/2, lpf=250, amp=0.6)")
    assert modification.code_part(loud, quiet, "b1") == "lpf 350 → 250, amp 0.8 → 0.6"
    assert modification.code_part(BASE, f"{KICK}\n{BASS}", "h1") == "removed"


def test_live_case_pad_sentence_dropped_with_c1_is_explained_from_the_diff() -> None:
    """Live test: the only LLM sentence named the pad and c1 together, so it was dropped with the
    restored c1. Step 53 put a diff sentence into the explanation; Step 54 shows the pad as a
    player note with its code part instead (no LLM note here: only the code part)."""
    graph, config, payload = explained_turn(
        TRACE_BASE, IDEA, PAD_AND_PERC, "Added a soft pad for atmosphere and depth and made the snare in c1 busier."
    )
    assert payload["code"] == PAD_ONLY
    assert graph.get_state(config).values["players_restored"] == ["c1"]
    assert payload["explanation"] == ""  # Step 55: the only sentence was dropped, the note is a field now
    assert payload["restored_players"] == [{"player": "c1", "instrument": "percussion"}]
    assert payload["player_notes"] == [
        {"player": "a1", "instrument": "pad", "synth": "pads", "why": "", "code": "pads, notes [0, 2, 4], dur 8, amp 0.4"}
    ]
    assert "busier" not in payload["explanation"]  # Nothing about the restored c1 change


def test_pad_explained_in_its_own_sentence_gets_no_diff_sentence() -> None:
    _, _, payload = explained_turn(
        TRACE_BASE, IDEA, PAD_AND_PERC, "Added a soft pad for atmosphere and depth. Made the snare busier."
    )
    assert payload["explanation"] == "Added a soft pad for atmosphere and depth."  # Step 55: note is a field
    assert "Added a1" not in payload["explanation"]
    assert [note["player"] for note in payload["player_notes"]] == ["a1"]  # The note, not a sentence


def test_changed_requested_player_is_explained_with_old_and_new_values() -> None:
    """Step 53 expected 'Changed b1 (bass): lpf 1200 → 400.' in the explanation; Step 54 has
    the old → new values in the code part of the b1 note."""
    graph, config, payload = explained_turn(BASE, "Make the bass darker.", BASS_AND_KICK, "Punchier kick for more drive.")
    assert payload["code"] == f"{KICK}\n{HATS}\n{DARK_BASS}"
    assert graph.get_state(config).values["players_restored"] == ["k1"]
    assert payload["explanation"] == ""  # Step 55: the kick sentence was dropped, the note is a field now
    assert payload["restored_players"] == [{"player": "k1", "instrument": "kick"}]
    assert [(n["player"], n["code"]) for n in payload["player_notes"]] == [("b1", "lpf 1200 → 400")]


def test_explanation_without_restore_stays_unchanged() -> None:
    graph, config, payload = explained_turn(
        BASE, "Make the bass darker.", f"{KICK}\n{HATS}\n{DARK_BASS}", "Lower filter for a warmer sound."
    )
    assert graph.get_state(config).values["players_restored"] == []
    assert payload["explanation"] == "Lower filter for a warmer sound."  # No diff sentence, no note


# ---------------------------------------------------------------- Step 59: add requests protect existing players

HATS_SAMPLE = 'h1 >> play("..-...-...-...-.", dur=1/4, sample=1, amp=0.6)'
KICK_HATS = f"{KICK}\n{HATS_SAMPLE}"
ROLLING_BASS = "b1 >> bass([0, 0, 3, 0], dur=1/4, lpf=900)"
# Live: the bass is new, but h1 got another sample and amp because "hats" is in the text
LIVE_ADD = "Add a deep, rolling bassline to complement the hypnotic kick and hats"
CHANGED_HATS = 'h1 >> play("..-...-...-...-.", dur=1/4, sample=4, amp=0.8)'


@pytest.mark.parametrize(
    ("comment", "targets"),
    [
        (LIVE_ADD, ["bass"]),  # kick and hats are context
        ("Introduce a warm pad to support the kick and hats.", ["pad"]),  # A Next idea text
        ("add a pad", ["pad"]),
        ("add a bass and make the hats quieter", ["hihat", "bass"]),  # Explicit change: allowed
        ("Füge einen Bass hinzu und mach die Hi-Hats leiser", ["hihat", "bass"]),
        ("add more hats", ["hihat"]),  # No new layer: as before
        ("add something dreamy", [modification.NEW_LAYER]),  # No instrument: as before
    ],
)
def test_add_request_targets_only_the_new_layer(comment: str, targets: list[str]) -> None:
    assert modification.restriction_for(comment, KICK_HATS) == targets


def add_turn(comment: str, answer: str, decision: str = "keep") -> tuple[Any, dict[str, Any]]:
    """KICK_HATS is proposed and kept (or rejected with `comment`), then answered with `answer`."""
    model = ScriptedModel(responses=[submit(KICK_HATS, "Kick and hats."), submit(answer, "A rolling bass.")])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mod-{next(_threads)}"}}
    graph.invoke(initial_state("A hypnotic loop with kick and hats", play_enabled=False), config)
    if decision == "reject":
        result = graph.invoke(Command(resume={"decision": "reject", "comment": comment}), config)
    else:
        graph.invoke(Command(resume={"decision": "keep"}), config)
        result = graph.invoke(Command(resume={"feedback": comment}), config)
    assert len(model.received) == 2  # Restored at once (Step 52): no hint round
    return graph.get_state(config).values, proposal(result)


@pytest.mark.parametrize("decision", ["keep", "reject"])
def test_graph_live_add_restores_the_hats(decision: str) -> None:
    """Chat message / Next idea after Keep, and the same text as a Reject comment."""
    values, payload = add_turn(LIVE_ADD, f"{KICK}\n{CHANGED_HATS}\n{ROLLING_BASS}", decision)
    assert payload["code"] == f"{KICK_HATS}\n{ROLLING_BASS}"  # b1 new, h1 exactly as before
    assert values["mod_targets"] == ["bass"]
    assert payload["restored_players"] == [{"player": "h1", "instrument": "hihat"}]
    assert "🔒 Unchanged (not requested): h1 (hihat)" in player_notes.status_lines(payload)


def test_graph_add_with_an_explicit_change_keeps_it() -> None:
    quieter = 'h1 >> play("..-...-...-...-.", dur=1/4, sample=1, amp=0.4)'
    values, payload = add_turn("add a bass and make the hats quieter", f"{KICK}\n{quieter}\n{ROLLING_BASS}")
    assert payload["code"] == f"{KICK}\n{quieter}\n{ROLLING_BASS}"  # Both changes stay
    assert values["mod_targets"] == ["hihat", "bass"]
    assert payload["restored_players"] == []
