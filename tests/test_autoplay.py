"""Tests for auto-play: schedule from the arrangement state and the background player
(runner, clock and sleep mocked; no Renardo, no real waiting)."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from renardo_loop_agent.music import autoplay, playback
from renardo_loop_agent.music.arrangement import ArrangementPlan, section_timing
from renardo_loop_agent.music.autoplay import (
    STOP_ALL,
    AutoPlayer,
    build_cues,
    build_schedule,
)

SECTIONS = [
    {"name": "main", "bars": 48, "layers": ["kick", "hihat"]},
    {"name": "breakdown", "bars": 16, "layers": ["hihat"], "kick_rule": "none"},
    {"name": "main", "bars": 32, "layers": ["kick", "bass"]},
]
PLAN = {"style": "hypnotic", "bpm": 130, "minutes": 3, "sections": SECTIONS}
S1 = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
S2 = 'k1.stop()\nh1 >> play("-.-.", dur=1/4)'
S3 = 'k1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
TIMING = section_timing(ArrangementPlan.model_validate(PLAN))
# Step 58: the first cue starts with the plan's tempo, then its code (one send)
FIRST = f"Clock.update_tempo_now(130)\n{S1}"  # Immediate: Clock.bpm = N only schedules for the next bar


def state(codes: list[str]) -> dict[str, Any]:
    return {"mode": "arrange", "plan": PLAN, "section_codes": codes, "section_index": len(codes)}


class FakeTime:
    """clock() and sleep(); sleep advances the clock instead of waiting."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.on_sleep: Any = None  # Called with the new time after each sleep

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self.now)


class Sender:
    def __init__(self, result: str = "OK: sent.") -> None:
        self.sent: list[tuple[float, str, str | None]] = []
        self.result = result
        self.time: FakeTime | None = None

    def __call__(self, code: str, playing: str | None) -> str:
        self.sent.append((self.time.now if self.time else 0.0, code, playing))
        return self.result


def make_player(time: FakeTime, sender: Sender, server: bool = True) -> AutoPlayer:
    sender.time = time
    return AutoPlayer(send=sender, clock=time.clock, server_check=lambda: server, sleep=time.sleep)


# ---------------------------------------------------------------- build_schedule


def test_schedule_uses_section_timing_and_ends_with_a_stop() -> None:
    schedule = build_schedule(state([S1, S2, S3]))
    assert [offset for offset, _ in schedule] == [
        TIMING[0].start_s,
        TIMING[1].start_s,
        TIMING[2].start_s,
        TIMING[2].start_s + TIMING[2].duration_s,
    ]
    assert schedule[-1][1] == STOP_ALL


def test_schedule_adds_stop_lines_before_each_section() -> None:
    codes = [code for _, code in build_schedule(state([S1, S2, S3]))]
    assert codes[0] == FIRST  # Nothing plays before (Step 58: the plan's tempo first)
    assert codes[1] == S2  # S2 stops k1 itself: no extra stop line
    assert codes[2] == "h1.stop()\n" + S3  # h1 of the breakdown is not in S3


def test_schedule_skips_sections_that_are_not_built() -> None:
    gapped = state([S1, "", S3])
    schedule = build_schedule(gapped)
    assert [offset for offset, _ in schedule[:2]] == [TIMING[0].start_s, TIMING[2].start_s]
    assert schedule[1][1] == "h1.stop()\n" + S3  # Stop lines relative to S1, which kept playing


def test_schedule_ends_after_the_last_finished_section() -> None:
    schedule = build_schedule(state([S1]))
    assert schedule == [(0.0, FIRST), (TIMING[0].duration_s, STOP_ALL)]  # Step 58: tempo in the first cue


def test_schedule_without_finished_sections_or_plan_is_empty() -> None:
    assert build_schedule(state([])) == []
    assert build_schedule({"mode": "arrange", "plan": None}) == []


def test_cues_have_section_labels() -> None:
    cues = build_cues(state([S1, S2]))
    assert [cue.label for cue in cues] == ["Section 1/3: main", "Section 2/3: breakdown", autoplay.END_LABEL]


# ---------------------------------------------------------------- AutoPlayer


def test_player_sends_the_cues_in_order_at_their_times() -> None:
    time, sender = FakeTime(), Sender()
    player = make_player(time, sender)
    assert player.start(build_cues(state([S1, S2, S3]))) is None
    assert player.wait(5)
    assert [code for _, code, _ in sender.sent] == [code for _, code in build_schedule(state([S1, S2, S3]))]
    offsets = [now - 1000.0 for now, _, _ in sender.sent]
    expected = [offset for offset, _ in build_schedule(state([S1, S2, S3]))]
    assert offsets == pytest.approx(expected)  # From one start point: no drift
    assert [playing for _, _, playing in sender.sent] == [S1, S2, S3, ""]
    status = player.status()
    assert not status.running and not status.cancelled
    assert status.label == "Section 3/3: main"


def test_cancel_in_the_middle_stops_everything() -> None:
    time, sender = FakeTime(), Sender()
    player = make_player(time, sender)
    cut = 1000.0 + TIMING[1].start_s + 5  # During the breakdown
    time.on_sleep = lambda now: player.cancel() if now >= cut else None
    finished: list[bool] = []
    player.start(build_cues(state([S1, S2, S3])), on_finish=finished.append)
    assert player.wait(5)
    assert [code for _, code, _ in sender.sent] == [FIRST, S2, STOP_ALL]  # Step 58: tempo with the first cue
    assert finished == [True]
    assert player.status().cancelled is True


def test_second_start_while_running_is_refused() -> None:
    release = threading.Event()
    time, sender = FakeTime(), Sender()
    player = AutoPlayer(send=sender, clock=time.clock, server_check=lambda: True, sleep=lambda s: release.wait(1))
    cues = build_cues(state([S1, S2]))
    assert player.start(cues) is None
    try:
        assert player.start(cues) == autoplay.ALREADY_RUNNING
    finally:
        player.cancel()
        release.set()
    assert player.wait(5)


def test_server_down_sends_nothing() -> None:
    time, sender = FakeTime(), Sender()
    player = make_player(time, sender, server=False)
    from renardo_loop_agent.music import sc_server

    assert player.start(build_cues(state([S1]))) == sc_server.SERVER_NOT_RUNNING
    assert sender.sent == []
    assert not player.running


def test_nothing_to_play() -> None:
    player = make_player(FakeTime(), Sender())
    assert player.start([]) == autoplay.NOTHING_TO_PLAY


def test_runner_error_stops_the_run() -> None:
    time, sender = FakeTime(), Sender(result="ERROR: Renardo reported an error:\nboom")
    player = make_player(time, sender)
    player.start(build_cues(state([S1, S2])))
    assert player.wait(5)
    assert [code for _, code, _ in sender.sent] == [FIRST, STOP_ALL]  # Step 58: tempo with the first cue
    assert player.status().error is not None


def test_default_send_uses_the_playback_lock_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """AutoPlayer() sends through playback.send_app_code (lock, last played code)."""
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(playback, "send_app_code", lambda code, playing=None: calls.append((code, playing)) or "OK")
    time = FakeTime()
    player = AutoPlayer(clock=time.clock, server_check=lambda: True, sleep=time.sleep)
    player.start(build_cues(state([S1])))
    assert player.wait(5)
    assert calls == [(FIRST, S1), (STOP_ALL, "")]  # Step 58: tempo first; S1 is what plays


# ---------------------------------------------------------------- defense in depth: guard before sending

OLD_LOOP_SECTION = 'k1 >> play("x...x...x...x...", dur=1/4)\nf1 >> loop("foxdot", dur=4)'


def test_section_that_fails_the_guard_is_skipped_with_a_note() -> None:
    cues, notes = autoplay.plan_cues(state([S1, S2, OLD_LOOP_SECTION]))
    assert [cue.label for cue in cues] == ["Section 1/3: main", "Section 2/3: breakdown", autoplay.END_LABEL]
    assert all("loop(" not in cue.code for cue in cues)
    [note] = notes
    assert note.startswith("Section 3/3 (main) was skipped: its code does not pass the code guard")
    assert autoplay.skipped_sections(state([S1, S2, OLD_LOOP_SECTION])) == notes


def test_guard_check_uses_the_section_kick_rule() -> None:
    """A kick in the breakdown (kick_rule none) is skipped, the same code in a main section plays."""
    cues, notes = autoplay.plan_cues(state([S1, S1, S3]))
    assert len(notes) == 1 and "Section 2/3 (breakdown)" in notes[0]
    assert [cue.label for cue in cues][:2] == ["Section 1/3: main", "Section 3/3: main"]


def test_player_never_sends_a_skipped_section() -> None:
    time, sender = FakeTime(), Sender()
    player = make_player(time, sender)
    player.start(build_cues(state([S1, OLD_LOOP_SECTION])))
    assert player.wait(5)
    assert [code for _, code, _ in sender.sent] == [FIRST, STOP_ALL]  # Step 58: tempo with the first cue
