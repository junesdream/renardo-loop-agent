"""Tests for the system prompt builder (persona + rules + explanation level)."""

from __future__ import annotations

import pytest

from renardo_loop_agent.agent.prompts import (
    EXPLANATION_RULES,
    LANGUAGE_INSTRUCTION_PREFIX,
    LANGUAGE_RULE,
    PERSONA,
    PLAN_CONTEXT_PREFIX,
    PLANNER_SYSTEM_PROMPT,
    SECURITY_RULE,
    SYSTEM_PROMPT,
    VARIATION_RULE,
    WHY_MAX_WORDS_BY_LEVEL,
    build_planner_prompt,
    build_system_prompt,
)


def test_prompt_starts_with_persona() -> None:
    prompt = build_system_prompt()
    assert prompt.startswith("## Persona\n" + PERSONA)
    assert prompt.index(PERSONA) < prompt.index(SYSTEM_PROMPT)


@pytest.mark.parametrize("level", ["short", "detailed"])
def test_prompt_contains_all_existing_rules_unchanged(level: str) -> None:
    prompt = build_system_prompt(level)  # type: ignore[arg-type]
    assert SYSTEM_PROMPT in prompt
    assert LANGUAGE_RULE in prompt
    assert "reply_only" in prompt
    assert "Player names have exactly 2 characters" in prompt
    assert "The code guard rejects" in prompt


def test_explanation_rule_comes_last() -> None:
    prompt = build_system_prompt("detailed")
    assert prompt.index(SYSTEM_PROMPT) < prompt.index(EXPLANATION_RULES["detailed"])


def test_short_and_detailed_differ() -> None:
    short = build_system_prompt("short")
    detailed = build_system_prompt("detailed")
    assert short != detailed
    assert EXPLANATION_RULES["short"] in short and EXPLANATION_RULES["detailed"] not in short
    assert EXPLANATION_RULES["detailed"] in detailed and EXPLANATION_RULES["short"] not in detailed


def test_default_is_short() -> None:
    assert build_system_prompt() == build_system_prompt("short")


def test_unknown_level_raises() -> None:
    with pytest.raises(ValueError):
        build_system_prompt("verbose")  # type: ignore[arg-type]


@pytest.mark.parametrize("level", ["short", "detailed"])
def test_variation_rule_in_prompt(level: str) -> None:
    prompt = build_system_prompt(level)  # type: ignore[arg-type]
    assert VARIATION_RULE in SYSTEM_PROMPT
    assert VARIATION_RULE in prompt
    assert "templates, not final code" in prompt


@pytest.mark.parametrize(
    "part",
    [
        "sound colour",
        "different drum character",
        "sample=N",
        "ghost notes",
        "offbeat accents",
        "a fill at the end of the pattern",
        "keep the core of the style",
        "four-on-the-floor",
    ],
)
def test_variation_rule_covers_sound_colour_and_patterns(part: str) -> None:
    assert part in VARIATION_RULE
    assert part in build_system_prompt()


def test_variation_rule_limits_drum_characters_and_samples_to_sources() -> None:
    assert "Only use drum characters, sample values" in VARIATION_RULE
    assert "appear in the snippets or docs; never invent new ones." in VARIATION_RULE


def test_never_invent_rule_still_present() -> None:
    prompt = build_system_prompt()
    assert "Never invent functions, synths or attributes." in prompt
    assert "never invent new ones" in VARIATION_RULE


# ---------------------------------------------------------------- planner prompt


def test_agent_and_planner_share_the_security_rule() -> None:
    assert SECURITY_RULE in SYSTEM_PROMPT
    assert SECURITY_RULE in build_planner_prompt()


def test_planner_prompt_starts_with_the_agent_persona() -> None:
    prompt = build_planner_prompt()
    assert prompt.startswith("## Persona\n" + PERSONA)
    assert prompt.index(PERSONA) < prompt.index(PLANNER_SYSTEM_PROMPT)


def test_planner_prompt_forbids_code_and_requires_submit_plan() -> None:
    prompt = build_planner_prompt()
    assert "write NO Renardo code" in prompt
    assert "submit_plan" in prompt
    assert "submit_code" not in prompt


def test_planner_prompt_explains_the_application_messages() -> None:
    prompt = build_planner_prompt()
    assert LANGUAGE_RULE in prompt
    assert LANGUAGE_INSTRUCTION_PREFIX in prompt
    assert PLAN_CONTEXT_PREFIX in prompt


# ---------------------------------------------------------------- Decision 36


def test_player_names_come_from_the_arrangement_convention() -> None:
    from renardo_loop_agent.music.arrangement import player_names_text

    assert f"Give each layer its own player name ({player_names_text()})" in SYSTEM_PROMPT
    assert "k1 kick, h1 hats, c1 percussion, b1 bass, s1 synth, a1 pad, f1 fx" in SYSTEM_PROMPT


def test_fx_rule_forbids_loop() -> None:
    assert "Build fx layers with play() and sample characters" in SYSTEM_PROMPT
    assert "never use loop()" in SYSTEM_PROMPT


# ---------------------------------------------------------------- Step 55: explanation level with player notes


def test_short_level_keeps_one_sentence_and_30_word_notes() -> None:
    rule = EXPLANATION_RULES["short"]
    assert "one short sentence" in rule
    assert f"at most {WHY_MAX_WORDS_BY_LEVEL['short']} words" in rule and WHY_MAX_WORDS_BY_LEVEL["short"] == 30


def test_detailed_level_puts_the_details_into_player_notes() -> None:
    rule = EXPLANATION_RULES["detailed"]
    assert "summary of one or two sentences" in rule
    assert "do not describe the players one by one" in rule
    assert f"at most {WHY_MAX_WORDS_BY_LEVEL['detailed']} words" in rule and WHY_MAX_WORDS_BY_LEVEL["detailed"] == 50
    assert "Explain each player line" not in build_system_prompt("detailed")  # The old per-line rule is gone


@pytest.mark.parametrize("level", ["short", "detailed"])
def test_both_levels_name_player_notes_why(level: str) -> None:
    prompt = build_system_prompt(level)  # type: ignore[arg-type]
    assert "player_notes.why" in prompt
    assert "without player-by-player text" in prompt
