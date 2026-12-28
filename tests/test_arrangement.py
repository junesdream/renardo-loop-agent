"""Tests for arrangement plans: models, timing, plan check, stop lines and style templates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from renardo_loop_agent.music import arrangement
from renardo_loop_agent.music.arrangement import (
    MAX_SECTIONS,
    ArrangementPlan,
    Section,
    bars_for_minutes,
    check_plan,
    load_templates,
    section_timing,
    stop_lines,
    template_plan,
)
from renardo_loop_agent.rag.sound_library import STYLES

DRUMS = ["kick", "hihat"]


def section(name: str = "main", bars: int = 16, **kwargs: Any) -> Section:
    return Section(name=name, bars=bars, layers=kwargs.pop("layers", DRUMS), **kwargs)


def plan(sections: list[Section], minutes: float = 3, bpm: int = 130) -> ArrangementPlan:
    return ArrangementPlan(style="hypnotic", bpm=bpm, minutes=minutes, sections=sections)


def valid_plan() -> ArrangementPlan:
    """3 minutes at 130 BPM = 98 bars; the sections add up to 96."""
    return plan(
        [
            section("intro", 16),
            section("build", 16, layers=["kick", "hihat", "bass"]),
            section("main", 32, layers=["kick", "hihat", "bass", "synth"]),
            section("breakdown", 16, layers=["pad"], kick_rule="none"),
            section("outro", 16),
        ]
    )


# ---------------------------------------------------------------- timing


def test_bars_for_minutes() -> None:
    assert bars_for_minutes(3, 130) == 98  # 3 * 130 / 4 = 97.5
    assert bars_for_minutes(6, 128) == 192
    assert bars_for_minutes(10, 180) == 450


def test_sixteen_bars_at_130_bpm() -> None:
    timing = section_timing(plan([section("main", 16)]))
    assert len(timing) == 1
    assert round(timing[0].duration_s, 2) == 29.54
    assert timing[0].start_s == 0
    assert (timing[0].start_bar, timing[0].end_bar) == (1, 16)


def test_start_bars_and_times_over_several_sections() -> None:
    timing = section_timing(valid_plan())
    assert [t.index for t in timing] == [1, 2, 3, 4, 5]
    assert [t.name for t in timing] == ["intro", "build", "main", "breakdown", "outro"]
    assert [(t.start_bar, t.end_bar) for t in timing] == [(1, 16), (17, 32), (33, 64), (65, 80), (81, 96)]
    bar_s = 4 * 60 / 130
    assert [round(t.start_s, 2) for t in timing] == [round(bar * bar_s, 2) for bar in (0, 16, 32, 64, 80)]
    assert [round(t.duration_s, 2) for t in timing] == [29.54, 29.54, 59.08, 29.54, 29.54]


# ---------------------------------------------------------------- check_plan


def test_valid_plan_has_no_errors() -> None:
    assert check_plan(valid_plan()) == []


def test_repeated_section_names_are_allowed() -> None:
    sections = [section("main", 48), section("breakdown", 4, layers=["pad"], kick_rule="none"), section("main", 44)]
    assert check_plan(plan(sections)) == []


def test_plan_too_short() -> None:
    errors = check_plan(plan([section("main", 64)]))  # Target 98
    assert len(errors) == 1
    assert "64 bars" in errors[0]
    assert "too short" in errors[0]


def test_plan_too_long() -> None:
    errors = check_plan(plan([section("main", 128)]))
    assert len(errors) == 1
    assert "too long" in errors[0]


def test_plan_within_tolerance_passes() -> None:
    assert check_plan(plan([section("main", 92), section("outro", 4)])) == []  # 96 of 98
    assert check_plan(plan([section("main", 104)])) == []  # 104 of 98: +6


def test_plan_without_main() -> None:
    errors = check_plan(plan([section("intro", 48), section("outro", 48)]))
    assert errors == ["The plan needs at least one 'main' section."]


def test_kick_rule_none_in_main_is_an_error() -> None:
    errors = check_plan(plan([section("main", 96, layers=["pad"], kick_rule="none")]))
    assert len(errors) == 1
    assert "Section 1 (main)" in errors[0]
    assert "kick_rule 'none'" in errors[0]


def test_kick_rule_none_with_kick_layer_is_an_error() -> None:
    sections = [section("main", 80), section("breakdown", 16, layers=["kick", "pad"], kick_rule="none")]
    errors = check_plan(plan(sections))
    assert len(errors) == 1
    assert "Section 2 (breakdown)" in errors[0]
    assert "'kick'" in errors[0]


def test_free_kick_rule_is_allowed_everywhere() -> None:
    assert check_plan(plan([section("main", 96, kick_rule="free")])) == []


# ---------------------------------------------------------------- model limits


@pytest.mark.parametrize("bars", [6, 18, 0, 132, 2])
def test_invalid_bars(bars: int) -> None:
    with pytest.raises(ValidationError):
        section("main", bars)


def test_empty_layers() -> None:
    with pytest.raises(ValidationError):
        Section(name="main", bars=16, layers=[])


def test_unknown_layer_and_section_name() -> None:
    with pytest.raises(ValidationError):
        Section(name="main", bars=16, layers=["guitar"])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        Section(name="drop", bars=16, layers=DRUMS)  # type: ignore[arg-type]


@pytest.mark.parametrize("minutes", [0, -1, arrangement.MAX_PLAN_MINUTES + 1])
def test_minutes_out_of_range(minutes: float) -> None:
    with pytest.raises(ValidationError):
        plan([section()], minutes=minutes)


@pytest.mark.parametrize("minutes", [0.5, 2, 11])
def test_plan_minutes_follow_the_bars_below_and_above_the_request_range(minutes: float) -> None:
    """Step 73: an edited plan's length comes from its bars, so it is not limited to 3-10 minutes
    (requests still are: ArrangeRequest)."""
    assert plan([section()], minutes=minutes).minutes == minutes


@pytest.mark.parametrize("bpm", [99, 181])
def test_bpm_out_of_range(bpm: int) -> None:
    with pytest.raises(ValidationError):
        plan([section()], bpm=bpm)


def test_section_count_limits() -> None:
    with pytest.raises(ValidationError):
        plan([])
    with pytest.raises(ValidationError):
        plan([section("main", 8)] * (MAX_SECTIONS + 1))
    assert len(plan([section("main", 8)] * MAX_SECTIONS).sections) == MAX_SECTIONS  # Step 75: 32 (was 12)


# ---------------------------------------------------------------- stop_lines

PREV = 'k1 >> play("x...x...", dur=1/4)\nh1 >> play("-.-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'


def test_dropped_player_gets_a_stop_line() -> None:
    curr = 'h1 >> play("-.-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
    assert stop_lines(PREV, curr) == ["k1.stop()"]


def test_kept_players_get_no_stop_line() -> None:
    curr = 'k1 >> play("x...x...", dur=1/4)\nh1 >> play("--", dur=1/4)\nb1 >> bass([0, 5]).every(4, "reverse")'
    assert stop_lines(PREV, curr) == []


def test_several_dropped_players_in_source_order() -> None:
    assert stop_lines(PREV, "p1 >> pads([0, 2], dur=4)") == ["k1.stop()", "h1.stop()", "b1.stop()"]


def test_players_stopped_in_the_current_code_are_skipped() -> None:
    curr = 'k1.stop()\nh1 >> play("-.-.", dur=1/4)'
    assert stop_lines(PREV, curr) == ["b1.stop()"]


def test_player_set_twice_gets_one_stop_line() -> None:
    prev = 'k1 >> play("x")\nk1 >> play("x...")'
    assert stop_lines(prev, 'h1 >> play("-")') == ["k1.stop()"]


@pytest.mark.parametrize(("prev", "curr"), [("k1 >> play(", 'h1 >> play("-")'), (PREV, "h1 >> play(")])
def test_invalid_code_gives_no_stop_lines(prev: str, curr: str) -> None:
    assert stop_lines(prev, curr) == []


# ---------------------------------------------------------------- templates


def test_templates_cover_all_styles() -> None:
    templates = load_templates()
    assert set(templates) == set(STYLES)
    for template in templates.values():
        assert template.notes
        assert any(s.name == "main" for s in template.sections)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("minutes", [3, 6, 10])
@pytest.mark.parametrize("bpm", [None, 100, 180])
def test_template_plan_passes_check_plan(style: str, minutes: float, bpm: int | None) -> None:
    """Default tempo and both tempo limits: the plan passes check_plan() and every section is an
    8-bar phrase within the section limits."""
    result = template_plan(style, minutes, bpm)  # type: ignore[arg-type]
    assert result.style == style
    assert result.minutes == minutes
    assert result.bpm == (bpm if bpm is not None else load_templates()[style].default_bpm)
    assert check_plan(result) == []
    for s in result.sections:
        assert s.bars % arrangement.TEMPLATE_BAR_STEP == 0
        assert arrangement.TEMPLATE_BAR_STEP <= s.bars <= arrangement.MAX_SECTION_BARS


def test_template_bar_step_is_eight() -> None:
    assert arrangement.TEMPLATE_BAR_STEP == 8
    assert arrangement.BAR_STEP == 4  # The Section model still allows 4-bar fills
    assert section("main", 12).bars == 12


def test_template_plan_keeps_layers_and_kick_rules() -> None:
    template = load_templates()["detroit"]
    result = template_plan("detroit", 6)
    assert [s.name for s in result.sections] == [s.name for s in template.sections]
    assert [s.layers for s in result.sections] == [s.layers for s in template.sections]
    assert [s.kick_rule for s in result.sections] == [s.kick_rule for s in template.sections]


def test_template_shares_must_add_up(tmp_path: Any) -> None:
    path = tmp_path / "templates.json"
    path.write_text(
        '{"hypnotic": {"default_bpm": 130, "notes": "x", "sections": '
        '[{"name": "main", "share": 0.5, "layers": ["kick"]}]}}',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="add up to 1"):
        load_templates(path)


def test_templates_must_match_the_styles(tmp_path: Any) -> None:
    path = tmp_path / "templates.json"
    path.write_text(
        '{"hypnotic": {"default_bpm": 130, "notes": "x", "sections": '
        '[{"name": "main", "share": 1.0, "layers": ["kick"]}]}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing"):
        load_templates(path)


def test_template_sections_are_capped_at_the_section_limit(tmp_path: Any) -> None:
    """A section that would need more than 128 bars is capped; the rest is not forced in."""
    templates = json.loads(arrangement.DEFAULT_TEMPLATES_PATH.read_text(encoding="utf-8"))
    templates["hypnotic"]["sections"] = [
        {"name": "main", "share": 0.9, "layers": ["kick"]},  # 405 of 450 bars at 10 min, 180 BPM
        {"name": "outro", "share": 0.1, "layers": ["kick"]},
    ]
    path = tmp_path / "templates.json"
    path.write_text(json.dumps(templates), encoding="utf-8")
    result = template_plan("hypnotic", 10, 180, path=path)
    assert [s.bars for s in result.sections] == [128, 128]


# ---------------------------------------------------------------- kick continuity

KICK = 'k1 >> play("x...x...x...x...", dur=1/4)'
WITH_KICK = KICK + '\nh1 >> play("..-.", dur=1/4)'


def test_restore_kick_line_identical_line_needs_no_repair() -> None:
    assert arrangement.restore_kick_line(WITH_KICK, WITH_KICK + "\nb1 >> bass([0])") is None


def test_restore_kick_line_ignores_spacing_and_quotes() -> None:
    assert arrangement.restore_kick_line(WITH_KICK, "k1 >> play('x...x...x...x...', dur = 1/4)") is None


@pytest.mark.parametrize(
    "kick",
    [
        'k1 >> play("V...V...V...V...", dur=1/4)',  # Other pattern (CLI test 3)
        'k1 >> play("x...x...x...x...", dur=1/4, amp=1.2)',  # Other arguments
        'd1 >> play("X...X...X...X...", dur=1/4)',  # Other player name: the previous one is used
    ],
)
def test_restore_kick_line_replaces_a_changed_kick_in_place(kick: str) -> None:
    code = f'h1 >> play("..-.", dur=1/4)\n{kick}\nb1 >> bass([0, 3])'
    assert arrangement.restore_kick_line(WITH_KICK, code) == f'h1 >> play("..-.", dur=1/4)\n{KICK}\nb1 >> bass([0, 3])'


def test_restore_kick_line_replaces_a_kick_over_several_lines() -> None:
    code = 'k1 >> play("V...V...",\n           dur=1/4)\nh1 >> play("-")'
    assert arrangement.restore_kick_line(WITH_KICK, code) == f'{KICK}\nh1 >> play("-")'


def test_restore_kick_line_inserts_a_missing_kick_at_the_top() -> None:
    code = 'h1 >> play("..-.", dur=1/4)\nb1 >> bass([0, 3])'
    assert arrangement.restore_kick_line(WITH_KICK, code) == f"{KICK}\n{code}"


def test_restore_kick_line_removes_a_stop_of_the_kick_player() -> None:
    code = 'k1.stop()\nh1 >> play("..-.", dur=1/4)'
    assert arrangement.restore_kick_line(WITH_KICK, code) == f'{KICK}\nh1 >> play("..-.", dur=1/4)'


@pytest.mark.parametrize(
    ("previous", "code"),
    [
        ('h1 >> play("-")', 'k1 >> play("x")'),  # No kick in the previous section
        (WITH_KICK, 'k1 >> play("V...'),  # Code does not parse: the guard reports it
    ],
)
def test_restore_kick_line_without_previous_kick_or_valid_code_is_none(previous: str, code: str) -> None:
    assert arrangement.restore_kick_line(previous, code) is None


def test_mentions_kick_in_any_comment() -> None:
    assert arrangement.mentions_kick_in(["remove the hi-hat", "make the kick softer"])
    assert not arrangement.mentions_kick_in(["remove the hi-hat", "louder bass"])
    assert not arrangement.mentions_kick_in([])


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("harder kick", True),
        ("Kicks too loud", True),
        ("Die Bassdrum leiser", True),
        ("more bass drum", True),
        ("bd softer", True),
        ("bass synth arpeggio up", False),
        ("kickstart the energy", False),
        ("", False),
        (None, False),
    ],
)
def test_mentions_kick(comment: str | None, expected: bool) -> None:
    assert arrangement.mentions_kick(comment) is expected


def test_needs_same_kick_only_after_the_first_section_with_kick_layer() -> None:
    kick = arrangement.Section(name="main", bars=32, layers=["kick", "hihat"])
    no_layer = arrangement.Section(name="main", bars=32, layers=["hihat"])
    free = arrangement.Section(name="build", bars=32, layers=["kick"], kick_rule="free")
    assert arrangement.needs_same_kick(kick, 1)
    assert not arrangement.needs_same_kick(kick, 0)
    assert not arrangement.needs_same_kick(no_layer, 1)
    assert not arrangement.needs_same_kick(free, 1)


# ---------------------------------------------------------------- Decision 36: kick source, explanation, layers


def sections(*rules: str) -> list[arrangement.Section]:
    return [
        arrangement.Section(name="main", bars=16, layers=["hihat"] if rule == "none" else ["kick"], kick_rule=rule)
        for rule in rules
    ]


@pytest.mark.parametrize(
    ("rules", "index", "expected"),
    [
        (("four_on_floor", "four_on_floor"), 1, 0),
        (("four_on_floor", "none", "four_on_floor"), 2, 0),  # Skips the breakdown
        (("four_on_floor", "none", "none", "four_on_floor"), 3, 0),
        (("none", "four_on_floor"), 1, None),
        (("four_on_floor", "free", "none", "four_on_floor"), 3, 1),
    ],
)
def test_kick_source_is_the_last_section_with_kick(rules: tuple[str, ...], index: int, expected: int | None) -> None:
    assert arrangement.kick_source_index(sections(*rules), index) == expected


NOTE = "Kick kept from the previous section."


@pytest.mark.parametrize(
    ("explanation", "expected"),
    [
        ("I made the kick punchier. Added hats.", f"Added hats. {NOTE}"),
        ("Bass drum is darker now! Hats roll.", f"Hats roll. {NOTE}"),
        ("k1 uses sample 3. h1 is new.", f"h1 is new. {NOTE}"),
        ("Der Kick ist härter. Neue Hats.", f"Neue Hats. {NOTE}"),
        ("킥을 바꿨어요. 베이스를 추가했어요.", f"베이스를 추가했어요. {NOTE}"),
        ("キックを変えました。ベースを追加しました。", f"ベースを追加しました。 {NOTE}"),
        ("New kick.", NOTE),
        ("", NOTE),
    ],
)
def test_explanation_without_kick(explanation: str, expected: str) -> None:
    assert arrangement.explanation_without_kick(explanation, "k1", NOTE) == expected


def test_player_prefix_convention_is_defined_once() -> None:
    assert arrangement.LAYER_PLAYER_PREFIX == {
        "kick": "k", "hihat": "h", "percussion": "c", "bass": "b", "synth": "s", "pad": "a", "fx": "f",
    }
    assert arrangement.player_names_text() == "k1 kick, h1 hats, c1 percussion, b1 bass, s1 synth, a1 pad, f1 fx"


def test_prefix_convention_matches_the_library_snippets() -> None:
    import re

    lines = (Path(__file__).resolve().parents[1] / "data" / "sound_library.jsonl").read_text(encoding="utf-8").splitlines()
    for snippet in (json.loads(line) for line in lines if line.strip()):
        if snippet["instrument"] in arrangement.LAYER_PLAYER_PREFIX:
            players = re.findall(r"\b([a-z][a-z0-9])\s*>>", snippet["code"])
            assert players and all(p[0] == arrangement.LAYER_PLAYER_PREFIX[snippet["instrument"]] for p in players), snippet["id"]


LAYER_CODE = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("-", dur=1/4)'


def test_layer_errors_none_when_the_players_match() -> None:
    assert arrangement.layer_errors(LAYER_CODE, ["kick", "hihat"], []) == []


def test_layer_errors_missing_layer() -> None:
    assert arrangement.layer_errors(LAYER_CODE, ["kick", "hihat", "bass"], []) == [
        "Section plan requires layer 'bass' (player b1) but it is missing."
    ]


def test_layer_errors_missing_layer_allowed_by_comment() -> None:
    assert arrangement.layer_errors(LAYER_CODE, ["kick", "hihat", "bass"], ["leave out the bassline"]) == []


def test_layer_errors_stopped_player_does_not_count() -> None:
    code = LAYER_CODE + "\nb1 >> bass([0])\nb1.stop()"
    assert arrangement.layer_errors(code, ["kick", "hihat", "bass"], []) == [
        "Section plan requires layer 'bass' (player b1) but it is missing."
    ]


def test_layer_errors_unplanned_layer_and_comment() -> None:
    code = LAYER_CODE + "\na1 >> pads([0, 2], dur=8)"
    [error] = arrangement.layer_errors(code, ["kick", "hihat"], [])
    assert error.startswith("Layer 'pad' (player a1) is not in this section's plan")
    assert arrangement.layer_errors(code, ["kick", "hihat"], ["add some warm pads"]) == []


def test_layer_errors_allow_stop_lines_and_unknown_prefixes() -> None:
    code = LAYER_CODE + "\nb1.stop()\nf1.stop()\nd1 >> play('o')"
    assert arrangement.layer_errors(code, ["kick", "hihat"], []) == []
