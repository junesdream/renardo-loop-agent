"""Tests for tracks up to 10 minutes (Step 75): loop take lengths, the track's bar cap and length
note, and arrangement plans with up to 32 sections. Pure logic, no Streamlit, no Renardo."""

from __future__ import annotations

from string import ascii_lowercase, digits
from typing import Any

import pytest
from pydantic import ValidationError

from renardo_loop_agent.agent.nodes.planner import plan_context_message, validate_plan
from renardo_loop_agent.agent.state import ArrangeRequest
from renardo_loop_agent.music import (
    arrangement,
    mastering,
    plan_blocks,
    recording,
    track,
)
from renardo_loop_agent.music.arrangement import (
    MAX_SECTIONS,
    ArrangementPlan,
    bars_for_minutes,
    check_plan,
    seconds_per_bar,
    template_plan,
)
from renardo_loop_agent.music.track import TrackLoop

TEN_MINUTES = 600.0
LOOP = 'k1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
DRUMS = ["kick", "hihat"]


def row(name: str, bars: int = 16, kick_rule: str = "four_on_floor") -> dict[str, Any]:
    layers = ["hihat"] if kick_rule == "none" else list(DRUMS)
    return {"name": name, "bars": bars, "layers": layers, "kick_rule": kick_rule}


def ten_minute_rows(bpm: int = 130, block: int = 16) -> list[dict[str, Any]]:
    """intro, mains, outro in `block`-bar sections, about 10 minutes at `bpm`."""
    count = round(bars_for_minutes(10, bpm) / block)
    return [row("intro", block, "none")] + [row("main", block) for _ in range(count - 2)] + [row("outro", block, "none")]


# ---------------------------------------------------------------- loop takes


def test_loop_take_lengths_go_from_30_seconds_to_10_minutes() -> None:
    assert recording.LOOP_LENGTHS_S == (30.0, 60.0, 120.0, 300.0, 600.0)
    assert recording.LOOP_SECONDS in recording.LOOP_LENGTHS_S  # The default is a choice
    assert recording.MAX_LOOP_SECONDS == TEN_MINUTES


@pytest.mark.parametrize(
    ("seconds", "label"), [(30, "30 s"), (60, "1 min"), (120, "2 min"), (300, "5 min"), (600, "10 min"), (90, "1:30 min")]
)
def test_length_labels(seconds: float, label: str) -> None:
    assert recording.length_label(seconds) == label


@pytest.mark.parametrize("seconds", [0, -1, TEN_MINUTES + 1])
def test_record_loop_refuses_lengths_outside_the_range(seconds: float) -> None:
    with pytest.raises(recording.RecordingError, match="at most 10 min"):
        recording.record_loop(seconds)


def test_loop_recording_reports_how_far_it_is(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setattr(recording.LoopRecording, "_record", lambda self, seconds: None)  # No real take
    rec = recording.LoopRecording(tmp_path / "take.aiff")
    assert rec.elapsed() == 0.0  # Not started
    rec.run(TEN_MINUTES)
    assert rec.seconds == TEN_MINUTES
    assert rec.started is not None
    rec.started -= 125  # As if it had run for 2:05
    assert rec.elapsed() == pytest.approx(125, abs=1)
    rec.started -= 10_000
    assert rec.elapsed() == TEN_MINUTES  # Never past the end


# ---------------------------------------------------------------- track


def test_one_loop_can_fill_ten_minutes_at_any_tempo() -> None:
    bars_at_fastest = TEN_MINUTES / seconds_per_bar(200)  # 500 bars
    assert track.MAX_BARS >= bars_at_fastest
    assert track.normalize_bars(track.MAX_BARS + 100) == track.MAX_BARS
    assert track.normalize_bars(track.MAX_BARS) == track.MAX_BARS


def test_a_ten_minute_track_plays_to_the_end_with_correct_cue_times() -> None:
    bpm, bars = 130, 16
    count = round(TEN_MINUTES / (bars * seconds_per_bar(bpm)))  # 20 loops of 16 bars ~ 9:51
    names = [f"h{c}" for c in (digits + ascii_lowercase)[:count]]  # h0..h9, ha..: players have 2 characters
    items = [TrackLoop(origin=f"{LOOP}\n{name} >> play('-.-.', dur=1/4)", bars=bars) for name in names]
    cues = track.track_cues(items, bpm, None)
    assert len(cues) == count + 1  # One per loop + the final Clock.clear()
    assert cues[-1].offset == pytest.approx(track.track_seconds(items, bpm))
    assert track.track_seconds(items, bpm) >= TEN_MINUTES - bars * seconds_per_bar(bpm)
    assert track.length_note(items, bpm) is None  # Ten minutes can still be mastered


def test_a_track_longer_than_the_mastering_limit_gets_a_note() -> None:
    bpm = 120  # 2 s per bar: 512 bars = 17 min
    items = [TrackLoop(origin=LOOP, bars=track.MAX_BARS)]
    assert track.track_seconds(items, bpm) > track.MASTERING_LIMIT_S
    note = track.length_note(items, bpm)
    assert note is not None and "cannot be mastered" in note and "15 minutes" in note


def test_track_mastering_limit_matches_mastering() -> None:
    assert track.MASTERING_LIMIT_S == mastering.MAX_SECONDS
    assert mastering.MAX_SECONDS >= TEN_MINUTES  # A 10-minute take can be mastered


# ---------------------------------------------------------------- arrangement


def test_plans_allow_32_sections() -> None:
    assert MAX_SECTIONS == 32 and arrangement.max_sections() == MAX_SECTIONS
    plan = ArrangementPlan(style="hypnotic", bpm=130, minutes=10, sections=[row("main", 8)] * MAX_SECTIONS)
    assert len(plan.sections) == MAX_SECTIONS
    with pytest.raises(ValidationError):
        ArrangementPlan(style="hypnotic", bpm=130, minutes=10, sections=[row("main", 8)] * (MAX_SECTIONS + 1))


@pytest.mark.parametrize(("bpm", "block"), [(130, 16), (180, 16), (100, 8)])
def test_a_ten_minute_plan_in_blocks_passes_the_check(bpm: int, block: int) -> None:
    rows = ten_minute_rows(bpm, block)  # 20, 28 and 31 sections
    assert len(rows) <= MAX_SECTIONS
    plan, errors = validate_plan({"style": "hypnotic", "bpm": bpm, "minutes": 10, "sections": rows})
    assert plan is not None and errors == []
    assert check_plan(plan, block) == []
    assert len(rows) > 12  # Needed more than the old limit


def test_ten_minutes_at_130_bpm_in_16_bar_blocks_needs_about_20_sections() -> None:
    assert len(ten_minute_rows(130, 16)) == 20


def test_planner_rules_name_the_new_limit_and_the_block_count() -> None:
    request = ArrangeRequest(style="hypnotic", minutes=10, bpm=130, block_bars=16)
    text = plan_context_message(request, template_plan("hypnotic", 10, 130, block_bars=16))
    assert f"At most {MAX_SECTIONS} sections" in text
    assert "about 20 blocks of 16 bars" in text  # 325 bars / 16


def test_fit_to_length_reaches_ten_minutes_with_16_bar_sections() -> None:
    sections = [row("intro", 16, "none"), row("main"), row("outro", 16, "none")]
    target = bars_for_minutes(10, 130)
    fitted = plan_blocks.fit_to_length(sections, target, 16)
    assert abs(plan_blocks.total_bars(fitted) - target) <= 8
    assert all(section["bars"] == 16 for section in fitted)  # Repeated mains, no longer sections
    assert len(fitted) <= MAX_SECTIONS


@pytest.mark.parametrize("bpm", [100, 130, 180])
@pytest.mark.parametrize("block", [8, 16, 32])
def test_ten_minute_templates_pass_the_check(bpm: int, block: int) -> None:
    plan = template_plan("hypnotic", 10, bpm, block_bars=block)
    assert check_plan(plan, block) == []
