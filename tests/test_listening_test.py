"""Tests for the listening test player (parser, tempo line, guard, session; no real Renardo)."""

from __future__ import annotations

from typing import Any

import pytest

from renardo_loop_agent.devtools import listening_test
from renardo_loop_agent.devtools.listening_test import (
    DEFAULT_BPM,
    STOP_CODE,
    ListeningLoop,
    Player,
    QuitSession,
    parse_loops,
    run_session,
    select_from,
    with_bpm,
)
from renardo_loop_agent.music.renardo_runner import RunResult

GOOD = 'k1 >> play("x...x...x...x...", dur=1/4)'
BAD = "import os\nos.system('rm -rf /')"

SAMPLE = f"""# Listening test

## Loops

### L01 · `hypnotic_kick_hats`

**Prompt:** A hypnotic loop.

```python
{GOOD}
```

| Rhythmic coherence | Notes |
|---|---|

### L02 · acid_bass

**Prompt:** Acid techno.

```python
Clock.bpm = 128
b1 >> sawbass([0, 3], dur=1/2)
```

## Key (open after rating)

| Loop | Case | Model |
|---|---|---|
| L01 | `hypnotic_kick_hats` | `secret` |
"""


class FakeRunner:
    def __init__(self, ok: bool = True) -> None:
        self.sent: list[str] = []
        self.ok = ok

    def send(self, code: str) -> RunResult:
        self.sent.append(code)
        failed = not self.ok and code not in (STOP_CODE,)
        return RunResult(ok=not failed, stdout="", stderr="NameError: boom" if failed else "")


class NoTimer:
    """Stands in for threading.Timer: records the auto-stop, never fires."""

    created: list[float] = []  # noqa: RUF012

    def __init__(self, seconds: float, function: Any, args: Any = ()) -> None:
        NoTimer.created.append(seconds)
        self.daemon = False

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        pass


def answers(*keys: str) -> Any:
    queue = list(keys)
    return lambda prompt: queue.pop(0)


# ---------------------------------------------------------------- parser


def test_parser_finds_the_ten_loops_of_the_listening_test() -> None:
    loops = parse_loops(listening_test.DEFAULT_FILE.read_text(encoding="utf-8"))
    assert [loop.id for loop in loops] == [f"L{n:02d}" for n in range(1, 11)]
    assert loops[2].case == "deep_pad_bass"
    assert {loop.case for loop in loops} == {
        "hypnotic_kick_hats",
        "acid_bass",
        "deep_pad_bass",
        "detroit_pad_synth",
        "industrial_percussion",
    }
    assert all(loop.code and loop.prompt for loop in loops)
    assert all(">>" in loop.code and "```" not in loop.code for loop in loops)


def test_parser_reads_case_prompt_and_code_and_stops_at_the_key() -> None:
    loops = parse_loops(SAMPLE)
    assert loops == [
        ListeningLoop("L01", "hypnotic_kick_hats", "A hypnotic loop.", GOOD),
        ListeningLoop("L02", "acid_bass", "Acid techno.", "Clock.bpm = 128\nb1 >> sawbass([0, 3], dur=1/2)"),
    ]
    assert "secret" not in str(loops)  # The key section is never read


def test_section_without_code_is_left_out() -> None:
    assert parse_loops("### L01 · `x`\n\n**Prompt:** no code here\n") == []


def test_start_selects_from_a_loop_on() -> None:
    loops = parse_loops(SAMPLE)
    assert [loop.id for loop in select_from(loops, "l02")] == ["L02"]
    assert select_from(loops, None) == loops
    with pytest.raises(ValueError, match="Unknown loop"):
        select_from(loops, "L99")


# ---------------------------------------------------------------- tempo


def test_bpm_line_is_added_only_when_missing() -> None:
    assert with_bpm(GOOD) == f"Clock.bpm = {DEFAULT_BPM}\n{GOOD}"
    own = "Clock.bpm = 128\n" + GOOD
    assert with_bpm(own) == own
    assert with_bpm("  Clock.bpm=135\n" + GOOD).count("Clock.bpm") == 1


# ---------------------------------------------------------------- session


def test_guard_failure_skips_the_loop() -> None:
    runner = FakeRunner()
    loops = [ListeningLoop("L01", "bad", "p", BAD), ListeningLoop("L02", "good", "p", GOOD)]
    outcome = run_session(loops, Player(runner, timer_factory=NoTimer), 40, read=answers(""))
    assert outcome["L01"].startswith("skipped:")
    assert outcome["L02"] == "played"
    assert not any("import os" in code for code in runner.sent)  # Never sent to Renardo
    assert f"Clock.bpm = {DEFAULT_BPM}\n{GOOD}" in runner.sent


def test_each_loop_starts_with_clock_clear_and_stops_after_the_answer() -> None:
    runner = FakeRunner()
    NoTimer.created = []
    loop = ListeningLoop("L01", "x", "p", GOOD)
    run_session([loop], Player(runner, timer_factory=NoTimer), 40, read=answers("r", ""))
    assert runner.sent == [STOP_CODE, with_bpm(GOOD), STOP_CODE] * 2  # Played, replayed
    assert NoTimer.created == [40, 40]  # Auto-stop after --seconds


def test_seconds_zero_plays_until_the_answer() -> None:
    NoTimer.created = []
    run_session([ListeningLoop("L01", "x", "p", GOOD)], Player(FakeRunner(), timer_factory=NoTimer), 0, read=answers(""))
    assert NoTimer.created == []


def test_quit_stops_the_music() -> None:
    runner = FakeRunner()
    with pytest.raises(QuitSession):
        run_session([ListeningLoop("L01", "x", "p", GOOD)], Player(runner, timer_factory=NoTimer), 40, read=answers("q"))
    assert runner.sent[-1] == STOP_CODE


def test_renardo_error_is_reported_and_the_session_goes_on() -> None:
    runner = FakeRunner(ok=False)
    outcome = run_session([ListeningLoop("L01", "x", "p", GOOD)], Player(runner, timer_factory=NoTimer), 40, read=answers(""))
    assert outcome["L01"] == "error: NameError: boom"
    assert runner.sent[-1] == STOP_CODE


def test_main_stops_with_a_clear_message_without_supercollider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any
) -> None:
    from renardo_loop_agent.music import sc_server

    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: False)
    started: list[bool] = []
    monkeypatch.setattr(listening_test, "RenardoRunner", lambda: started.append(True))
    path = tmp_path / "listening.md"
    path.write_text(SAMPLE, encoding="utf-8")
    assert listening_test.main(["--file", str(path)]) == 1
    assert sc_server.SERVER_NOT_RUNNING in capsys.readouterr().out
    assert started == []  # No runtime started
