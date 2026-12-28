"""Tests for bars per section (Step 73): block rule in check_plan and the planner rules, block-aware
template_plan, the editor's length from bars, the length note and Fit to length."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from renardo_loop_agent.agent.nodes.planner import plan_context_message, validate_plan
from renardo_loop_agent.agent.state import ArrangeRequest
from renardo_loop_agent.music import arrangement, plan_blocks
from renardo_loop_agent.music.arrangement import (
    ArrangementPlan,
    Section,
    bars_for_minutes,
    check_plan,
    load_templates,
    template_plan,
)
from renardo_loop_agent.rag.sound_library import STYLES

DRUMS = ["kick", "hihat"]


def row(name: str, bars: int, layers: list[str] | None = None, kick_rule: str = "four_on_floor") -> dict[str, Any]:
    return {"name": name, "bars": bars, "layers": layers or list(DRUMS), "kick_rule": kick_rule}


def sixteens() -> list[dict[str, Any]]:
    """The user's plan: everything set to 16 bars."""
    return [
        row("intro", 16, ["hihat"], "none"),
        row("build", 16),
        row("main", 16, ["kick", "bass"]),
        row("breakdown", 16, ["pad"], "none"),
        row("main", 16, ["kick", "bass"]),
        row("outro", 16, ["hihat"], "none"),
    ]


def plan_of(sections: list[dict[str, Any]], minutes: float = 6, bpm: int = 130) -> dict[str, Any]:
    return {"style": "hypnotic", "bpm": bpm, "minutes": minutes, "sections": sections}


# ---------------------------------------------------------------- request and planner rules


def test_request_block_size_defaults_to_16_and_allows_8_16_32() -> None:
    assert ArrangeRequest(style="hypnotic", minutes=6).block_bars == 16
    for block in arrangement.BLOCK_SIZES:
        assert ArrangeRequest(style="hypnotic", minutes=6, block_bars=block).block_bars == block
    with pytest.raises(ValidationError):
        ArrangeRequest(style="hypnotic", minutes=6, block_bars=12)  # type: ignore[arg-type]


def test_old_requests_without_block_size_get_the_default() -> None:
    assert ArrangeRequest.model_validate({"style": "hypnotic", "minutes": 3}).block_bars == arrangement.DEFAULT_BLOCK_BARS


@pytest.mark.parametrize("block", arrangement.BLOCK_SIZES)
def test_planner_rules_name_the_block_size_and_repetition(block: int) -> None:
    request = ArrangeRequest(style="hypnotic", minutes=6, block_bars=block)
    text = plan_context_message(request, template_plan("hypnotic", 6, block_bars=block))
    assert f"{block}-bar blocks" in text
    assert f"{block}, {2 * block}, {3 * block}, {4 * block}" in text
    assert "repeating sections" in text


def test_check_plan_with_a_block_size_reports_other_lengths() -> None:
    plan = ArrangementPlan.model_validate(plan_of([row("intro", 24), row("main", 56), row("outro", 40)], minutes=3.7))
    assert check_plan(plan) == []  # Multiples of 4 are fine without a block size (the user's edit)
    errors = check_plan(plan, 16)
    assert len(errors) == 3
    assert errors[0].startswith("Section 1 (intro) has 24 bars")
    assert "multiple of 16" in errors[0] and "repeat one (e.g. main)" in errors[0]


def test_tolerance_is_half_a_block_for_32_bar_blocks() -> None:
    assert arrangement.bar_tolerance(None) == arrangement.bar_tolerance(16) == 8
    assert arrangement.bar_tolerance(32) == 16
    # 6.4 minutes at 130 BPM need 208 bars; in 32-bar blocks 192 is the closest (16 off)
    plan = ArrangementPlan.model_validate(plan_of([row("main", 96), row("main", 96)], minutes=6.4))
    assert any("too short" in error for error in check_plan(plan))
    assert check_plan(plan, 32) == []


# ---------------------------------------------------------------- template_plan


@pytest.mark.parametrize("block", arrangement.BLOCK_SIZES)
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize(("minutes", "bpm"), [(3, None), (3, 100), (6, 180), (10, 100), (10, 180)])
def test_template_plan_in_blocks_passes_the_block_check(block: int, style: str, minutes: float, bpm: int | None) -> None:
    result = template_plan(style, minutes, bpm, block_bars=block)  # type: ignore[arg-type]
    assert result.minutes == minutes
    assert all(section.bars % block == 0 for section in result.sections)
    assert check_plan(result, block) == []


def test_template_plan_leaves_out_inner_sections_that_do_not_fit() -> None:
    """3 minutes at 100 BPM are 75 bars: six 16-bar blocks are too long, so the breakdown (the
    smallest inner share) goes; intro and outro stay."""
    names = [s.name for s in template_plan("hypnotic", 3, 100, block_bars=16).sections]
    assert names == ["intro", "build", "main", "main", "outro"]
    assert [s.name for s in template_plan("hypnotic", 3, 100, block_bars=8).sections] == [
        s.name for s in load_templates()["hypnotic"].sections
    ]  # 8-bar blocks still fit all sections


def test_template_plan_keeps_one_main_at_least() -> None:
    result = template_plan("hypnotic", 3, 100, block_bars=32)
    assert any(section.name == "main" for section in result.sections)


# ---------------------------------------------------------------- editor: length from bars


def test_the_users_bars_win_and_the_length_follows() -> None:
    """The reported case: everything set to 16 gave 'The plan is too short'."""
    edited = plan_of(sixteens(), minutes=6)
    assert any("too short" in error for error in validate_plan(edited)[1])
    fixed = plan_blocks.with_length_from_bars(edited)
    assert fixed["minutes"] == 2.95  # 96 bars at 130 BPM
    assert validate_plan(fixed)[1] == []
    assert fixed["sections"] == edited["sections"]


def test_length_from_bars_needs_bars_and_a_tempo() -> None:
    empty = plan_of([{"name": "main", "bars": None, "layers": [], "kick_rule": "free"}])
    assert plan_blocks.with_length_from_bars(empty) == empty
    assert plan_blocks.with_length_from_bars({**plan_of(sixteens()), "bpm": None})["minutes"] == 6


def test_length_note_for_equal_and_mixed_sections() -> None:
    assert plan_blocks.length_note(sixteens(), 130) == "16 × 6 = 96 bars ≈ 2:57 at 130 BPM"
    mixed = [row("intro", 24), row("main", 56), row("outro", 40)]
    assert plan_blocks.length_note(mixed, 130, 6) == "24 + 56 + 40 = 120 bars ≈ 3:42 at 130 BPM (requested: 6 min)"
    assert plan_blocks.length_note([], 130) == ""


# ---------------------------------------------------------------- Fit to length


def test_fit_to_length_repeats_main_in_blocks() -> None:
    rows = sixteens()
    target = bars_for_minutes(6, 130)  # 195
    fitted = plan_blocks.fit_to_length(rows, target, 16)
    assert plan_blocks.total_bars(fitted) == 192  # 12 x 16, the section limit
    assert [r["name"] for r in fitted][:4] == ["intro", "build", "main", "breakdown"]
    assert fitted[-1]["name"] == "outro"
    added = fitted[5:-1]
    assert all(r["name"] == "main" and r["bars"] == 16 for r in added)
    assert all(r["layers"] == ["kick", "bass"] for r in added)  # Copies of the last main
    assert rows == sixteens()  # The input stays


def test_fit_to_length_grows_mains_once_the_section_limit_is_reached() -> None:
    rows = [row("main", 16) for _ in range(arrangement.max_sections())]
    target = plan_blocks.total_bars(rows) + 64  # Longer than the full plan, so it has to grow
    fitted = plan_blocks.fit_to_length(rows, target, 16)
    assert len(fitted) == arrangement.max_sections()
    assert plan_blocks.total_bars(fitted) == target


def test_fit_to_length_shortens_a_too_long_plan() -> None:
    rows = [row("intro", 16), row("main", 64), row("main", 16), row("outro", 16)]
    fitted = plan_blocks.fit_to_length(rows, 64, 16)
    assert [(r["name"], r["bars"]) for r in fitted] == [("intro", 16), ("main", 32), ("outro", 16)]


def test_fit_to_length_stays_when_already_close_or_without_main() -> None:
    rows = sixteens()
    assert plan_blocks.fit_to_length(rows, 100, 16) == rows  # 96 of 100: one block more is further away
    no_main = [row("intro", 16), row("outro", 16)]
    assert plan_blocks.fit_to_length(no_main, 195, 16) == no_main


def test_fitted_plan_passes_the_check_and_the_block_rule() -> None:
    fitted = plan_blocks.fit_to_length(sixteens(), bars_for_minutes(3, 130), 16)
    plan = ArrangementPlan.model_validate(plan_of(fitted, minutes=3))
    assert check_plan(plan, 16) == []
    assert all(isinstance(Section.model_validate(r), Section) for r in fitted)
