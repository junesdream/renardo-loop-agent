"""Tests for the system prompt builder (persona + rules + explanation level)."""

from __future__ import annotations

import pytest

from renardo_loop_agent.prompts import (
    EXPLANATION_RULES,
    LANGUAGE_RULE,
    PERSONA,
    SYSTEM_PROMPT,
    VARIATION_RULE,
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
