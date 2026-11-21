"""Tests for the code-driven variation directives."""

from __future__ import annotations

import random

import pytest

from renardo_loop_agent.agent import variation
from renardo_loop_agent.agent.prompts import (
    VARIATION_INSTRUCTION_INTRO,
    VARIATION_INSTRUCTION_PREFIX,
)
from renardo_loop_agent.agent.variation import (
    EFFECT_DIRECTIVES,
    KICK_STEADY,
    NOT_THE_KICK,
    RHYTHM_DIRECTIVES,
    SOUND_DIRECTIVES,
    VARIATION_DIRECTIVES,
    pick_variations,
    variation_message,
)

SEEDS = range(50)


# ---------------------------------------------------------------- categories


def test_categories_hold_the_expected_directives() -> None:
    sound = "\n".join(SOUND_DIRECTIVES)
    rhythm = "\n".join(RHYTHM_DIRECTIVES)
    effect = "\n".join(EFFECT_DIRECTIVES)
    assert "sample=" in sound and "kick character" in sound
    for feature in ("ghost note", "offbeat", "fill", "dur list"):
        assert feature in rhythm, feature
    for feature in ("linvar", "pan=[", "amp=[", "stutter"):
        assert feature in effect, feature


def test_categories_are_disjoint_and_form_all_directives() -> None:
    groups = (SOUND_DIRECTIVES, RHYTHM_DIRECTIVES, EFFECT_DIRECTIVES)
    assert VARIATION_DIRECTIVES == SOUND_DIRECTIVES + RHYTHM_DIRECTIVES + EFFECT_DIRECTIVES
    assert len(set(VARIATION_DIRECTIVES)) == sum(len(g) for g in groups)


def test_dur_directive_needs_two_different_values() -> None:
    [dur] = [d for d in RHYTHM_DIRECTIVES if "dur list" in d]
    assert "at least two different values" in dur
    assert "dur=[1/4, 1/4, 1/2]" in dur
    assert "whole number of beats" in dur


# ---------------------------------------------------------------- picking


@pytest.mark.parametrize("seed", SEEDS)
def test_pick_always_has_one_sound_and_one_rhythm(seed: int) -> None:
    picked = pick_variations(random.Random(seed))
    assert picked[0] in SOUND_DIRECTIVES
    assert picked[1] in RHYTHM_DIRECTIVES
    assert sum(d in SOUND_DIRECTIVES for d in picked) == 1
    assert sum(d in RHYTHM_DIRECTIVES for d in picked) == 1


@pytest.mark.parametrize("seed", SEEDS)
def test_effect_is_optional_and_at_most_one(seed: int) -> None:
    picked = pick_variations(random.Random(seed))
    assert len(picked) in (2, 3)
    effects = [d for d in picked if d in EFFECT_DIRECTIVES]
    assert len(effects) == len(picked) - 2
    if effects:
        assert picked[2] in EFFECT_DIRECTIVES


def test_effect_appears_sometimes_but_not_always() -> None:
    lengths = {len(pick_variations(random.Random(seed))) for seed in SEEDS}
    assert lengths == {2, 3}


def test_effect_chance_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(variation, "EFFECT_CHANCE", 0.0)
    assert all(len(pick_variations(random.Random(s))) == 2 for s in SEEDS)
    monkeypatch.setattr(variation, "EFFECT_CHANCE", 1.0)
    assert all(len(pick_variations(random.Random(s))) == 3 for s in SEEDS)


def test_pick_is_deterministic_with_a_seed() -> None:
    for seed in SEEDS:
        assert pick_variations(random.Random(seed)) == pick_variations(random.Random(seed))


def test_different_seeds_can_give_different_picks() -> None:
    picks = {tuple(pick_variations(random.Random(seed))) for seed in SEEDS}
    assert len(picks) > 1


def test_default_uses_the_injectable_module_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(variation, "variation_rng", random.Random(3))
    first = pick_variations()
    monkeypatch.setattr(variation, "variation_rng", random.Random(3))
    assert pick_variations() == first


# ---------------------------------------------------------------- message


def test_variation_message_format() -> None:
    message = variation_message(["Use sample=2.", "Add a fill."])
    assert message.startswith(VARIATION_INSTRUCTION_PREFIX)
    assert "Apply these variations to the snippets" in message
    assert message.endswith("\n- Use sample=2.\n- Add a fill.")


def test_instruction_demands_an_audible_change() -> None:
    assert "audible change compared to the snippet" in VARIATION_INSTRUCTION_INTRO
    assert "audible change compared to the snippet" in variation_message(["x"])


# ---------------------------------------------------------------- style: four-on-the-floor kick


@pytest.mark.parametrize("directive", RHYTHM_DIRECTIVES)
def test_rhythm_directives_never_touch_the_kick(directive: str) -> None:
    assert NOT_THE_KICK in directive
    assert "Never change the kick pattern or the kick dur" in directive
    for player in ("snare/clap", "hihat", "percussion", "bass", "synth"):
        assert player in directive


@pytest.mark.parametrize("directive", SOUND_DIRECTIVES + EFFECT_DIRECTIVES)
def test_sound_and_effect_directives_keep_the_kick_steady(directive: str) -> None:
    assert "kick" in directive
    assert "steady" in directive


def test_kick_steady_mentions_four_on_the_floor() -> None:
    assert "four-on-the-floor" in KICK_STEADY
    assert "punchy" in KICK_STEADY


def test_kick_examples_are_four_on_the_floor() -> None:
    """Examples in the directives must pass the guard's kick check themselves."""
    from renardo_loop_agent.security.code_guard import check_code

    assert check_code('k1 >> play("x...x...x...x...", dur=1/4, sample=2)').ok
    assert 'play("x...x...x...x...", dur=1/4, sample=2)' in SOUND_DIRECTIVES[0]


def test_instruction_keeps_the_style() -> None:
    sentence = (
        "Keep the character of the requested style; apply the directives so they fit the style, "
        "not against it."
    )
    assert sentence in VARIATION_INSTRUCTION_INTRO
    assert sentence in variation_message(["x"])


# ---------------------------------------------------------------- kick_rule (arrangement sections)


def all_directives(kick_rule: str) -> tuple[str, ...]:
    sound, rhythm, effect = variation.DIRECTIVES_BY_KICK_RULE[kick_rule]
    return sound + rhythm + effect


def test_four_on_the_floor_set_is_unchanged() -> None:
    assert variation.DIRECTIVES_BY_KICK_RULE["four_on_floor"] == (
        SOUND_DIRECTIVES,
        RHYTHM_DIRECTIVES,
        EFFECT_DIRECTIVES,
    )


def test_default_pick_equals_four_on_the_floor_pick() -> None:
    for seed in SEEDS:
        assert pick_variations(random.Random(seed)) == pick_variations(random.Random(seed), kick_rule="four_on_floor")


@pytest.mark.parametrize("directive", all_directives("none"))
def test_no_kick_directives_never_ask_for_a_kick(directive: str) -> None:
    assert variation.NO_KICK in directive
    assert NOT_THE_KICK not in directive
    assert KICK_STEADY not in directive
    assert "k1" not in directive
    assert "four-on-the-floor" not in directive


@pytest.mark.parametrize("directive", all_directives("free"))
def test_free_kick_directives_allow_a_broken_kick(directive: str) -> None:
    assert variation.FREE_KICK in directive
    assert NOT_THE_KICK not in directive
    assert KICK_STEADY not in directive
    assert "(four-on-the-floor)" not in directive


@pytest.mark.parametrize("kick_rule", ["none", "free"])
def test_section_sets_keep_the_categories(kick_rule: str) -> None:
    sound, rhythm, effect = variation.DIRECTIVES_BY_KICK_RULE[kick_rule]
    assert len(sound) == len(SOUND_DIRECTIVES)
    assert len(rhythm) == len(RHYTHM_DIRECTIVES)
    assert len(effect) == len(EFFECT_DIRECTIVES)
    for feature in ("ghost note", "offbeat", "fill", "dur list"):
        assert feature in "\n".join(rhythm), feature


@pytest.mark.parametrize("kick_rule", ["none", "free"])
@pytest.mark.parametrize("seed", SEEDS)
def test_pick_uses_the_kick_rule_set(kick_rule: str, seed: int) -> None:
    sound, rhythm, effect = variation.DIRECTIVES_BY_KICK_RULE[kick_rule]
    picked = pick_variations(random.Random(seed), kick_rule=kick_rule)  # type: ignore[arg-type]
    assert picked[0] in sound
    assert picked[1] in rhythm
    assert all(p in effect for p in picked[2:])


# ---------------------------------------------------------------- Decision 36: the kick in the first proposal


@pytest.mark.parametrize("seed", SEEDS)
def test_opening_adds_one_kick_directive_first(seed: int) -> None:
    picked = pick_variations(random.Random(seed), opening=True)
    assert picked[0] in variation.KICK_DIRECTIVES
    assert sum(d in variation.KICK_DIRECTIVES for d in picked) == 1
    assert picked[1] in SOUND_DIRECTIVES and picked[2] in RHYTHM_DIRECTIVES


def test_kick_directives_cover_sample_filter_and_accents() -> None:
    text = "\n".join(variation.KICK_DIRECTIVES)
    for feature in ("sample=", "lpf", "hpf", "amp=["):
        assert feature in text, feature
    assert all("four-on-the-floor" in d for d in variation.KICK_DIRECTIVES)


def test_kick_directive_examples_pass_the_kick_check() -> None:
    from renardo_loop_agent.security.code_guard import check_code

    for example in (
        'k1 >> play("x...x...x...x...", dur=1/4, sample=3)',
        'k1 >> play("x...x...x...x...", dur=1/4, lpf=900)',
        'k1 >> play("x", dur=1, amp=[1, 0.8, 0.9, 0.8])',
    ):
        assert any(example in d for d in variation.KICK_DIRECTIVES)
        assert check_code(example).ok


@pytest.mark.parametrize("seed", SEEDS)
def test_fixed_kick_never_touches_the_kick(seed: int) -> None:
    picked = pick_variations(random.Random(seed), kick_fixed=True)
    assert not any(d in variation.KICK_DIRECTIVES for d in picked)
    for directive in picked:
        assert variation.KICK_FIXED in directive or NOT_THE_KICK in directive or "other than the kick" in directive


def test_no_kick_section_gets_no_kick_directive_even_as_opening() -> None:
    for seed in SEEDS:
        assert not any(
            d in variation.KICK_DIRECTIVES for d in pick_variations(random.Random(seed), kick_rule="none", opening=True)
        )


def test_set_seed_makes_picks_reproducible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(variation, "variation_rng", variation.variation_rng)  # Restored afterwards
    variation.set_seed(11)
    first = [pick_variations(opening=True) for _ in range(5)]
    variation.set_seed(11)
    assert [pick_variations(opening=True) for _ in range(5)] == first


def test_kick_request_after_keep_replaces_the_fixed_kick_note() -> None:
    """Step 44: 'make the kick harder' after a Keep: no directive varies the kick or forbids the request."""
    for seed in range(20):
        picked = variation.pick_variations(random.Random(seed), kick_fixed=True, kick_requested=True)
        assert not any(variation.KICK_FIXED in d for d in picked)
        assert not any(d in variation.KICK_DIRECTIVES for d in picked)
        plain = variation.pick_variations(random.Random(seed), kick_fixed=True)
        assert [d.replace(variation.KICK_FIXED, variation.KICK_BY_REQUEST) for d in plain] == picked
