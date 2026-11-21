"""Step 48: mix review plugin. The rules (each fires, all quiet on a clean loop), the tool, the turn
hook, the mix-only policy in validate (graph level, scripted model), the "balanced" reply without an
LLM call and the plugin switch. The button and chat trigger in the UI are in test_app.py."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from helpers import ScriptedModel, ai, call
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from renardo_loop_agent.agent import modification, tools
from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.memory.context import LongTermMemory
from renardo_loop_agent.plugins import TurnPlan
from renardo_loop_agent.plugins import mix_review as mix

KICK = 'k1 >> play("x...x...x...x...", dur=1/4, amp=1)'
CLEAN = f'Scale.default = Scale.minor\n{KICK}\nh1 >> play("..-.", dur=1/4, amp=0.5)\nc1 >> play("....o.......o...", dur=1/4, amp=0.6)\nb1 >> bass([0, 3], dur=1/2, amp=0.8, lpf=1200)\na1 >> pads([0, 2], dur=8, amp=0.35, hpf=250, room=0.6, mix=0.4)\ns1 >> pluck([0, 2, 4], dur=1/2, amp=0.6, hpf=300, pan=-0.4)\ns2 >> pluck([4, 7], dur=1/4, amp=0.5, hpf=300, pan=0.4)'
_threads = itertools.count()


def issues(code: str) -> list[mix.Issue]:
    found = mix.review(code)
    assert found is not None
    return found


def rules_for(code: str, player: str) -> list[str]:
    return [i.rule for i in issues(code) if i.player.split(" ")[0] == player]


# ---------------------------------------------------------------- rules


def test_clean_loop_has_no_issues() -> None:
    assert issues(CLEAN) == []


@pytest.mark.parametrize(
    ("line", "player", "suggestion"),
    [
        ('h1 >> play("..-.", dur=1/4, amp=0.5)', "h1", "amp=0.7"),  # Made loud below: amp=0.9
        ("a1 >> pads([0, 2], dur=8, amp=0.35, hpf=250, room=0.6, mix=0.4)", "a1", "amp=0.4"),
    ],
)
def test_r1_quiet_roles(line: str, player: str, suggestion: str) -> None:
    loud = line.replace("amp=0.5", "amp=0.9").replace("amp=0.35", "amp=0.6")
    found = [i for i in issues(CLEAN.replace(line, loud)) if i.rule == "R1" and i.player.startswith(player)]
    assert len(found) == 1 and found[0].suggestion == suggestion


def test_r1_nothing_louder_than_the_kick() -> None:
    code = CLEAN.replace(KICK, 'k1 >> play("x...x...x...x...", dur=1/4, amp=0.5)')
    found = [i for i in issues(code) if i.rule == "R1" and i.player.startswith("b1")]
    assert found and "louder than the kick" in found[0].reason
    assert found[0].suggestion == "amp=0.4"  # Kick amp 0.5 x KICK_HEADROOM 0.8


def test_r1_too_many_hot_players() -> None:
    code = (
        CLEAN.replace("amp=0.8, lpf=1200", "amp=0.95, lpf=1200")
        .replace("amp=0.6, hpf=300, pan=-0.4", "amp=0.9, hpf=300, pan=-0.4")
    )
    hot = [i for i in issues(code) if i.rule == "R1" and "at once" in i.reason]
    assert len(hot) == 1 and hot[0].player == "k1, b1, s1"


def test_r2_low_end() -> None:
    code = CLEAN.replace(", hpf=250", "").replace(", lpf=1200", "").replace("hpf=300, pan=0.4", "hpf=100, pan=0.4")
    assert "R2" in rules_for(code, "a1")  # Pad without hpf
    assert "R2" in rules_for(code, "b1")  # Bass without lpf
    assert "R2" in rules_for(code, "s2")  # hpf 100 < MIN_HPF 150
    assert "R2" not in rules_for(code, "s1")


def test_r3_dry_low_end() -> None:
    code = CLEAN.replace(KICK, 'k1 >> play("x...x...x...x...", dur=1/4, amp=1, room=0.5)').replace(
        "lpf=1200)", "lpf=1200, echo=0.25)"
    )
    kick = [i for i in issues(code) if i.rule == "R3" and i.player.startswith("k1")]
    bass = [i for i in issues(code) if i.rule == "R3" and i.player.startswith("b1")]
    assert kick[0].suggestion == "room=0" and bass[0].suggestion == "echo=0"
    assert "R3" not in rules_for(CLEAN, "a1")  # Reverb on the pad is fine


def test_r4_center() -> None:
    code = CLEAN.replace(KICK, 'k1 >> play("x...x...x...x...", dur=1/4, amp=1, pan=[-0.5, 0.5])').replace(
        "lpf=1200)", "lpf=1200, pan=0.3)"
    )
    assert "R4" in rules_for(code, "k1") and "R4" in rules_for(code, "b1")


def test_r5_masking() -> None:
    code = CLEAN.replace(", pan=-0.4", "").replace(", pan=0.4", "")
    found = [i for i in issues(code) if i.rule == "R5"]
    assert len(found) == 1 and found[0].player.startswith("s2")
    assert found[0].suggestion == "pan=-0.4 on s1, pan=0.4 on s2"
    other_octave = code.replace("pluck([4, 7], dur=1/4,", "pluck([4, 7], dur=1/4, oct=6,")
    assert [i for i in issues(other_octave) if i.rule == "R5"] == []


def test_r6_scale_clash() -> None:
    code = CLEAN.replace("pads([0, 2], dur=8,", "pads([0, 2], dur=8, scale=Scale.majorPentatonic,").replace(
        "pluck([0, 2, 4], dur=1/2,", "pluck([0, 2, 4], dur=1/2, scale=Scale.minorPentatonic,"
    )
    found = {i.player.split(" ")[0]: i.suggestion for i in issues(code) if i.rule == "R6"}
    assert found == {"a1": "scale=Scale.minor", "s1": "scale=Scale.minor"}  # Scale.default wins
    assert "scale" in mix.allowed_params(issues(code))
    assert "scale" not in mix.allowed_params([])


def test_attribute_lines_count_too() -> None:
    code = CLEAN + "\nh1.amp = 0.95"
    assert "R1" in rules_for(code, "h1")


def test_unparsable_code() -> None:
    assert mix.review("k1 >> play(") is None


# ---------------------------------------------------------------- tool and turn hook


def test_tool_output() -> None:
    tool = tools.TOOL_REGISTRY["mix_review"]
    dirty = CLEAN.replace(", lpf=1200", "")
    assert tool.invoke({"code": CLEAN}) == "OK: The mix looks balanced. (no issues)"
    text = tool.invoke({"code": dirty})
    assert text.startswith("Mix issues (fix them only with amp, echo, hpf, lpf, mix, pan, room):")
    assert "- R2 b1 (bass): no lpf" in text and "-> lpf=1200" in text
    assert tool.invoke({"code": "k1 >> play("}).startswith("ERROR")
    assert mix.mix_review_tool(state={"code": dirty}) == text  # Default: the current loop
    assert mix.mix_review_tool(state={"code": ""}).startswith("ERROR")


@pytest.mark.parametrize(
    ("message", "taken"),
    [
        ("mix it", True),
        ("Fix the mix please", True),
        ("check the mix", True),
        ("Check and fix the mix", True),  # The button's message
        ("Mische den Loop", True),
        ("more reverb mix on the pad", False),
        ("add a hi-hat", False),
    ],
)
def test_mix_phrases(message: str, taken: bool) -> None:
    assert (mix.turn_hook(message, CLEAN) is not None) is taken


def test_turn_hook_plans() -> None:
    assert mix.turn_hook("fix the mix", CLEAN) == TurnPlan(reply=mix.BALANCED_REPLY, label="mix")
    assert mix.turn_hook("fix the mix", "").reply == mix.NO_LOOP_REPLY  # type: ignore[union-attr]
    plan = mix.turn_hook("fix the mix", CLEAN.replace(", lpf=1200", ""))
    assert plan is not None and plan.reply is None
    assert plan.allowed_params == mix.MIX_PARAMS
    assert "R2 b1 (bass)" in str(plan.hint) and "R2: hpf=200 on a1" in str(plan.hint)


# ---------------------------------------------------------------- mix-only policy (unit)


def test_param_violations() -> None:
    allowed = mix.MIX_PARAMS
    base = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)\na1 >> pads([0, 2], dur=8)'
    only_mix = base.replace('dur=1/4)\nh1', 'dur=1/4, amp=1)\nh1').replace("dur=8)", "dur=8, amp=0.35, hpf=200)") + "\nh1.amp = 0.6"
    assert modification.param_violations(base, only_mix, allowed) == []
    new_pattern = base.replace('"..-."', '"-.-."')
    assert modification.param_violations(base, new_pattern, allowed) == ["h1"]
    assert modification.param_violations(base, base + "\ns1 >> pluck([0])", allowed) == ["s1"]  # Added
    assert modification.param_violations(base, base.replace("\na1 >> pads([0, 2], dur=8)", ""), allowed) == ["a1"]
    other_synth = base.replace("pads(", "blip(")
    assert modification.param_violations(base, other_synth, allowed) == ["a1"]
    with_scale = base.replace("dur=8)", "dur=8, scale=Scale.minor)")
    assert modification.param_violations(base, with_scale, allowed) == ["a1"]  # scale not allowed here
    assert modification.param_violations(base, with_scale, allowed | {"scale"}) == []


# ---------------------------------------------------------------- graph


DIRTY = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4, amp=0.9)\na1 >> pads([0, 2], dur=8)'
FIXED = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4, amp=0.6)\na1 >> pads([0, 2], dur=8, amp=0.35, hpf=200)'
FIXED_EXPLANATION = "R1: amp=0.6 on h1 so the hats sit under the kick. R1: amp=0.35 on a1. R2: hpf=200 on a1 to free the low end."


def submit(code: str, explanation: str = FIXED_EXPLANATION) -> Any:
    return ai(call("submit_code", code=code, explanation=explanation, next_idea="Add a bass."))


def mix_turn(base: str, message: str, *proposals: str, enabled: set[str] | None = None) -> tuple[ScriptedModel, Any, dict[str, Any], dict[str, Any]]:
    """`base` is proposed and kept, then `message` is sent as feedback; `proposals` answer it."""
    model = ScriptedModel(responses=[submit(base, "The loop."), *(submit(code) for code in proposals)])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False), enabled_tools=enabled)
    config = {"configurable": {"thread_id": f"mix-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats and pad", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": message}), config)
    return model, graph, config, result


def test_mix_turn_with_only_mix_changes_is_accepted() -> None:
    model, graph, config, result = mix_turn(DIRTY, "Check and fix the mix", FIXED)
    payload = result["__interrupt__"][0].value
    assert payload["code"] == FIXED
    # Step 50: built in code from the diff, one line per change with rule id and reason; the
    # LLM's sentences name players / rule ids, so they are not appended
    assert payload["explanation"] == (
        "- R1 h1 (hihat): amp 0.9 → 0.6 – hihat ≤ 0.7\n"
        "- R1 a1 (pad): amp not set → 0.35 – pad ≤ 0.4\n"
        "- R2 a1 (pad): hpf not set → 200 – hpf ≥ 150 frees the low end"
    )
    values = graph.get_state(config).values
    assert values["turn_plan"]["plugin"] == "mix_review"
    assert values["players_restored"] == []
    assert len(model.received) == 2
    assert any("[Mix review" in str(m.content) and "R2 a1 (pad)" in str(m.content) for m in model.received[1])


def test_mix_turn_keeps_the_mix_values_of_a_changed_line_and_drops_the_rest() -> None:
    """Step 50: parameter-level merge instead of whole-line restore, without a fix hint."""
    changed = FIXED.replace('"..-."', '"-.-."') + "\ns1 >> pluck([0, 2], dur=1/2, hpf=300)"
    model, graph, config, result = mix_turn(DIRTY, "fix the mix", changed)
    payload = result["__interrupt__"][0].value
    # h1 keeps its pattern but gets the new amp (an R1 fix); s1 (new player) is dropped
    assert payload["code"] == FIXED
    values = graph.get_state(config).values
    assert values["players_restored"] == ["h1", "s1"]
    assert values["attempts"] == 0 and len(model.received) == 2  # Accepted on the first submit
    assert "- R1 h1 (hihat): amp 0.9 → 0.6 – hihat ≤ 0.7" in payload["explanation"]
    assert payload["explanation"].endswith("Changes outside the mix fixes were undone on: h1 (hihat), s1 (synth).")


def test_balanced_loop_gets_a_reply_without_an_llm_call() -> None:
    model, graph, config, result = mix_turn(CLEAN, "mix it")
    assert result["__interrupt__"][0].value == {"type": "feedback"}  # No new proposal
    values = graph.get_state(config).values
    assert values["reply"] == mix.BALANCED_REPLY
    assert values["code"] == CLEAN
    assert len(model.received) == 1  # Only the first proposal called the LLM


def test_next_normal_turn_ends_the_mix_plan() -> None:
    _model, graph, config, _ = mix_turn(DIRTY, "fix the mix", FIXED, FIXED + "\ns1 >> pluck([0, 2], dur=1/2, hpf=300)")
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": "add a pluck synth"}), config)
    assert "s1 >> pluck" in result["__interrupt__"][0].value["code"]  # A new player is fine again
    assert graph.get_state(config).values["turn_plan"] is None


def test_switched_off_plugin_takes_no_turn_and_no_button() -> None:
    enabled = set(tools.default_tool_names()) - {"mix_review"}
    model, graph, config, result = mix_turn(CLEAN, "mix it", CLEAN.replace("amp=0.5", "amp=0.4"), enabled=enabled)
    assert result["__interrupt__"][0].value["type"] == "confirm"  # The agent answered normally
    assert graph.get_state(config).values["turn_plan"] is None
    assert len(model.received) == 2

    session_off = type("S", (), {"enabled_tools": frozenset(enabled)})()
    session_on = type("S", (), {"enabled_tools": frozenset(tools.default_tool_names())})()
    assert session_mod.plugin_actions(session_off) == []
    assert [name for name, _ in session_mod.plugin_actions(session_on)] == ["mix_review"]


def test_mix_review_is_an_llm_tool_and_on_by_default() -> None:
    assert "mix_review" in tools.plugin_llm_tool_names()
    assert "mix_review" in tools.default_tool_names()
    assert ("mix_review", mix.turn_hook) in tools.plugin_turn_hooks({"mix_review"})
    assert tools.plugin_turn_hooks(set()) == []


def test_turn_plan_needs_a_reply_or_a_hint() -> None:
    with pytest.raises(ValueError):
        TurnPlan(label="empty")


# ---------------------------------------------------------------- Step 49: missing next_idea in a mix turn


def test_mix_hint_asks_for_explanation_and_next_idea() -> None:
    hint = mix.mix_hint(issues(CLEAN.replace(", lpf=1200", "")))
    assert "submit_code like every proposal, with ALL three arguments" in hint
    assert "explanation (each change with its rule id" in hint
    assert "next_idea (one concrete idea for the next step" in hint


def test_mix_turn_without_next_idea_is_retried_not_stopped() -> None:
    """Live test: the mix turn ended with "ERROR: next_idea: Field required" after three such submits."""
    no_idea = ai(call("submit_code", code=FIXED, explanation=FIXED_EXPLANATION))
    model = ScriptedModel(responses=[submit(DIRTY, "The loop."), no_idea, submit(FIXED)])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mix-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats and pad", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": "Check and fix the mix"}), config)

    payload = result["__interrupt__"][0].value
    assert payload["code"] == FIXED and payload["next_idea"] == "Add a bass."
    values = graph.get_state(config).values
    assert values["attempts"] == 1
    error = [m for m in values["messages"] if isinstance(m, ToolMessage) and str(m.content).startswith("ERROR")]
    assert len(error) == 1 and "next_idea (" in str(error[0].content)
    assert any("[Mix review" in str(m.content) for m in model.received[2])  # The hint stays for the retry


def test_mix_turn_fails_cleanly_after_three_missing_next_ideas() -> None:
    no_idea = [ai(call("submit_code", code=FIXED, explanation=FIXED_EXPLANATION)) for _ in range(3)]
    model = ScriptedModel(responses=[submit(DIRTY, "The loop."), *no_idea])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mix-{next(_threads)}"}}
    graph.invoke(initial_state("A loop with kick, hats and pad", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": "fix the mix"}), config)  # No exception

    assert "__interrupt__" not in result
    values = graph.get_state(config).values
    assert values["status"] == "failed" and values["attempts"] == 3
    assert "Call submit_code again" in values["last_error"]
    assert values["code"] == DIRTY  # The kept loop is untouched


# ---------------------------------------------------------------- Step 50: live test loop

LIVE = 'Clock.bpm = 124\nk1 >> play("V", dur=1, amp=[1, 0.8, 0.9, 0.8], lpf=2000)\nh1 >> play("-.-.-.-.-.-.-.-[--]", sample=1, dur=[1/8, 1/8, 1/4, 1/8, 1/8, 1/4, 1/8, 1/8], amp=0.7, hpf=3500, lpf=linvar([4000, 8500], [24, 8]), pan=linvar([-0.8, 0.8], 16))\nc1 >> play("....*...o...*..u", dur=1/4, echo=0.25, room=0.4, mix=0.3, pan=[-0.3, 0.3], amp=[0.8, 0.4, 0.5])\nb1 >> bass([0, 2, 0, 4, 2, 4], dur=[1/4, 1/4, 1/2, 1/4, 1/4, 1/4], oct=4, sus=0.3, lpf=linvar([400, 1200], 32), scale=Scale.minorPentatonic, amp=0.9)'
LIVE_C1_FIXED = LIVE.replace("amp=[0.8, 0.4, 0.5]", "amp=0.7")
LIVE_B1_ONLY = LIVE.replace("scale=Scale.minorPentatonic, amp=0.9", "scale=Scale.minorPentatonic, amp=[0.9, 0.6]")
C1_LINE = "- R1 c1 (percussion): amp [0.8, 0.4, 0.5] → 0.7 – percussion ≤ 0.7"


def test_live_loop_has_exactly_the_c1_issue() -> None:
    found = issues(LIVE)
    assert [i.text() for i in found] == ["R1 c1 (percussion): amp 0.8 is above 0.7 for a percussion -> amp=0.7"]
    assert mix.allowed_changes(found) == {"c1": {"amp": "0.7"}}


def test_live_proposal_that_only_changes_b1_gets_a_hint_then_the_fix_is_applied() -> None:
    """Live proposal 1: only b1 amp changed (no rule asks for it)."""
    model, graph, config, result = mix_turn(LIVE, "Check and fix the mix", LIVE_B1_ONLY, LIVE_B1_ONLY)
    payload = result["__interrupt__"][0].value
    assert payload["code"] == LIVE_C1_FIXED  # b1 as before, c1 fixed by the suggested value
    values = graph.get_state(config).values
    assert values["players_restored"] == ["b1"]
    assert values["attempts"] == 1 and len(model.received) == 3
    hints = [m for m in values["messages"] if isinstance(m, ToolMessage) and "changes none of the parameters" in str(m.content)]
    assert len(hints) == 1 and "c1 amp (suggested 0.7)" in str(hints[0].content)
    assert payload["explanation"] == (
        f"{C1_LINE}\n\n"
        "The proposal fixed none of the mix issues, so the suggested values were applied. "
        "Changes outside the mix fixes were undone on: b1 (bass)."
    )


def test_live_proposal_with_the_c1_fix_and_an_unrelated_change() -> None:
    """Live proposal 2 (c1 amp=0.7) plus an h1 change: the c1 fix stays, the rest is undone."""
    proposal = LIVE_C1_FIXED.replace("sample=1", "sample=2")
    model = ScriptedModel(responses=[submit(LIVE, "The loop."), submit(proposal, "R1: c1 amp to 0.7. The groove stays the same.")])
    graph = build_graph(chat_model=model, memory=LongTermMemory(enabled=False))
    config = {"configurable": {"thread_id": f"mix-{next(_threads)}"}}
    graph.invoke(initial_state("A detroit loop", play_enabled=False), config)
    graph.invoke(Command(resume={"decision": "keep"}), config)
    result = graph.invoke(Command(resume={"feedback": "mix the loop"}), config)

    payload = result["__interrupt__"][0].value
    assert payload["code"] == LIVE_C1_FIXED
    assert graph.get_state(config).values["players_restored"] == ["h1"]
    assert payload["explanation"] == (
        f"{C1_LINE}\n\nChanges outside the mix fixes were undone on: h1 (hihat).\n\nThe groove stays the same."
    )
    assert issues(payload["code"]) == []  # Nothing still open


def test_live_partial_fix_lists_what_is_still_open() -> None:
    partial = LIVE.replace("amp=[0.8, 0.4, 0.5]", "amp=[0.75, 0.4, 0.5]")
    _, _, _, result = mix_turn(LIVE, "fix the mix", partial)
    explanation = result["__interrupt__"][0].value["explanation"]
    assert explanation.startswith("- R1 c1 (percussion): amp [0.8, 0.4, 0.5] → [0.75, 0.4, 0.5] – percussion ≤ 0.7")
    assert "Still open:\n- R1 c1 (percussion): amp 0.75 is above 0.7 for a percussion -> amp=0.7" in explanation


def test_explain_turn_is_built_from_the_diff() -> None:
    assert mix.explain_turn(LIVE, LIVE_C1_FIXED) == C1_LINE
    assert mix.explain_turn(LIVE, LIVE) == "No mix value changed.\n\nStill open:\n- " + issues(LIVE)[0].text()


# ---------------------------------------------------------------- Step 50: merge (unit)


def test_merge_keeps_formatting_and_only_allowed_values() -> None:
    base = LIVE + "  # Fläche später"
    proposal = (
        base.replace("amp=[0.8, 0.4, 0.5]", "amp = 0.7")  # Allowed (c1 amp), other spacing
        .replace('"....*', '"o...*')  # c1 pattern: dropped
        .replace("Clock.bpm = 124", "Clock.bpm = 130")  # Non-player line: dropped
        .replace("amp=0.9)", "amp=0.5)")  # b1: not allowed
    )
    merged = modification.merge_param_changes(base, proposal, {"c1": {"amp": "0.7"}})
    assert merged is not None
    code, undone = merged
    assert code == base.replace("amp=[0.8, 0.4, 0.5]", "amp=0.7")  # Byte for byte, comment with umlauts kept
    assert undone == ["b1", "c1", modification.OTHER_LINES]


def test_apply_param_values_adds_missing_keywords() -> None:
    base = 'k1 >> play("x...")\na1 >> pads([0, 2], dur=8)\nf1 >> play()'
    applied = modification.apply_param_values(base, {"a1": {"hpf": "200", "amp": "0.35"}, "f1": {"amp": "0.3"}})
    assert applied == 'k1 >> play("x...")\na1 >> pads([0, 2], dur=8, hpf=200, amp=0.35)\nf1 >> play(amp=0.3)'
    assert modification.changed_params(base, applied) == [
        ("a1", "hpf", None, "200"),
        ("a1", "amp", None, "0.35"),
        ("f1", "amp", None, "0.3"),
    ]


def test_attribute_line_values_are_edited_where_they_are_set() -> None:
    base = 'c1 >> play("..o.", amp=1)\nc1.amp = 0.9'
    assert modification.apply_param_values(base, {"c1": {"amp": "0.6"}}) == 'c1 >> play("..o.", amp=1)\nc1.amp = 0.6'

