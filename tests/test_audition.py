"""Tests for the audition CLI's play time (runner, time and input mocked; no Renardo)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from renardo_loop_agent.devtools import audition
from renardo_loop_agent.music.renardo_runner import RunResult
from renardo_loop_agent.rag.sound_library import SoundSnippet

KICK = SoundSnippet(
    id="hypnotic_kick_01",
    name="Kick",
    description="A kick.",
    instrument="kick",
    style="hypnotic",
    bpm=130,
    code='k1 >> play("x...x...x...x...", dur=1/4)',
    source="own",
    license="own",
)


class FakeRunner:
    """Records everything sent; every block succeeds."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, code: str) -> RunResult:
        self.sent.append(code)
        return RunResult(ok=True, stdout="", stderr="")


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """time.sleep is recorded instead of waiting."""
    calls: list[float] = []
    monkeypatch.setattr(audition.time, "sleep", calls.append)
    return calls


def answers(monkeypatch: pytest.MonkeyPatch, *lines: str) -> None:
    it: Iterator[str] = iter(lines)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))


def test_seconds_option_default_is_unlimited() -> None:
    assert audition.parse_args([]).seconds is None
    assert audition.parse_args(["--seconds", "8"]).seconds == 8.0


def test_with_seconds_each_play_stops_after_n_seconds_and_replay_plays_again(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    runner = FakeRunner()
    answers(monkeypatch, "r", "4", "")  # Replay once, then rate 4, no comment
    result = audition.audition(runner, KICK, 6)  # type: ignore[arg-type]
    assert result == {"status": "keep", "rating": 4}
    assert sleeps == [6, 6]  # Played twice for N seconds
    play_and_stop = ["Clock.bpm = 130", KICK.code, audition.STOP_CODE]
    assert runner.sent == play_and_stop * 2  # Stopped after each play, before the answer


def test_full_loop_plays_twice_as_long(monkeypatch: pytest.MonkeyPatch, sleeps: list[float]) -> None:
    loop = KICK.model_copy(update={"instrument": "full_loop"})
    answers(monkeypatch, "d", "")
    audition.audition(FakeRunner(), loop, 5)  # type: ignore[arg-type]
    assert sleeps == [10]


def test_without_seconds_it_plays_until_the_answer(monkeypatch: pytest.MonkeyPatch, sleeps: list[float]) -> None:
    runner = FakeRunner()
    answers(monkeypatch, "c", "nice", "5", "")  # A comment while it plays, then the rating
    result = audition.audition(runner, KICK, None)  # type: ignore[arg-type]
    assert result == {"status": "keep", "rating": 5, "comment": "nice"}
    assert sleeps == []  # No timer
    assert runner.sent == ["Clock.bpm = 130", KICK.code, audition.STOP_CODE]  # Stopped once, after the answer
