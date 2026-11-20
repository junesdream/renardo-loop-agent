"""Tests for RenardoRunner (unit tests with a fake process, plus one opt-in integration test)."""

from __future__ import annotations

import io
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from renardo_loop_agent.music.renardo_runner import READY_LINE, SENTINEL, RenardoRunner

MODULE = "renardo_loop_agent.music.renardo_runner"


@pytest.fixture
def fake_proc() -> MagicMock:
    """A fake Popen object that looks like a running, ready process."""
    proc = MagicMock()
    proc.poll.return_value = None
    proc.stdin = MagicMock()
    proc.stdout = io.StringIO(READY_LINE + "\n")
    proc.stderr = io.StringIO()
    proc.pid = 1234
    return proc


@pytest.fixture
def mock_popen(fake_proc: MagicMock) -> Iterator[MagicMock]:
    """Patch Popen and the exec_loop lookup so no real process is started."""
    with (
        patch(f"{MODULE}.subprocess.Popen", return_value=fake_proc) as popen,
        patch(f"{MODULE}._find_exec_loop", return_value=Path("/fake/exec_loop.py")),
    ):
        yield popen


@pytest.fixture
def runner(mock_popen: MagicMock) -> RenardoRunner:
    """A fast RenardoRunner backed by the fake process (not started yet)."""
    return RenardoRunner(ready_timeout=1, error_wait=0.05)


def emit(
    runner: RenardoRunner,
    proc: MagicMock,
    stdout: list[str] | None = None,
    stderr: list[str] | None = None,
) -> None:
    """Make the next stdin.write() produce the given output lines."""

    def fake_write(_data: str) -> None:
        # Runs after send() has drained the queues
        for line in stdout or []:
            runner._stdout_q.put(line)
        for line in stderr or []:
            runner._stderr_q.put(line)

    proc.stdin.write.side_effect = fake_write


def test_send_before_start_raises(runner: RenardoRunner) -> None:
    """send() without start() raises RuntimeError."""
    with pytest.raises(RuntimeError):
        runner.send("d1 >> play('x')")


def test_start_twice_raises(runner: RenardoRunner) -> None:
    """Calling start() while running raises RuntimeError."""
    runner.start()
    with pytest.raises(RuntimeError):
        runner.start()


def test_send_writes_code_and_sentinel(runner: RenardoRunner, fake_proc: MagicMock) -> None:
    """send() writes the code plus the sentinel line and flushes stdin."""
    runner.start()
    runner.send('d1 >> play("x-o-")')

    fake_proc.stdin.write.assert_called_once_with('d1 >> play("x-o-")\n' + SENTINEL + "\n")
    fake_proc.stdin.flush.assert_called_once()


def test_send_ok_when_stderr_empty(runner: RenardoRunner, fake_proc: MagicMock) -> None:
    """Empty stderr gives ok=True and the stdout text."""
    runner.start()
    emit(runner, fake_proc, stdout=["hello", "world"])

    result = runner.send('d1 >> play("x-o-")')

    assert result.ok is True
    assert result.stdout == "hello\nworld"
    assert result.stderr == ""


def test_send_not_ok_on_error(runner: RenardoRunner, fake_proc: MagicMock) -> None:
    """An error line on stderr gives ok=False and the stderr text."""
    runner.start()
    error = "NameError: name 'gibtsnicht' is not defined"
    emit(runner, fake_proc, stderr=[error])

    result = runner.send("p1 >> gibtsnicht([0, 2, 4])")

    assert result.ok is False
    assert error in result.stderr


def test_send_ignores_theme_warning(runner: RenardoRunner, fake_proc: MagicMock) -> None:
    """The harmless themes/default.json line does not count as an error."""
    runner.start()
    emit(runner, fake_proc, stderr=["Could not load themes/default.json"])

    result = runner.send('d1 >> play("x-o-")')

    assert result.ok is True
    assert "themes/default.json" in result.stderr


def test_start_raises_when_runtime_crashes(mock_popen: MagicMock, fake_proc: MagicMock) -> None:
    """start() raises RuntimeError with the stderr text if the process exited."""
    fake_proc.poll.return_value = 1
    fake_proc.stdout = io.StringIO()
    fake_proc.stderr = io.StringIO("FileNotFoundError: missing resources\n")
    runner = RenardoRunner(ready_timeout=1, error_wait=0.05)

    with pytest.raises(RuntimeError, match="(?s)failed to start.*missing resources"):
        runner.start()


def test_start_raises_when_supercollider_not_ready(
    mock_popen: MagicMock, fake_proc: MagicMock
) -> None:
    """start() kills the process and explains how to start SuperCollider."""
    fake_proc.stdout = io.StringIO("SuperCollider not ready. Retrying every 5s (up to 120s)...\n")
    runner = RenardoRunner(ready_timeout=1, error_wait=0.05)

    with pytest.raises(RuntimeError, match="Renardo.start"):
        runner.start()
    fake_proc.kill.assert_called_once()


def test_start_raises_on_ready_timeout(mock_popen: MagicMock, fake_proc: MagicMock) -> None:
    """start() kills the process if no ready line arrives in time."""
    fake_proc.stdout = io.StringIO("some unrelated output\n")
    runner = RenardoRunner(ready_timeout=0.2, error_wait=0.05)

    with pytest.raises(RuntimeError, match="not ready after 0.2 s"):
        runner.start()
    fake_proc.kill.assert_called_once()


def test_stop_sends_clear_and_terminates(runner: RenardoRunner, fake_proc: MagicMock) -> None:
    """stop() sends Clock.clear() and terminates if wait() times out."""
    runner.start()
    fake_proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="renardo", timeout=5), 0]

    runner.stop()

    fake_proc.stdin.write.assert_called_once_with("Clock.clear()\n" + SENTINEL + "\n")
    fake_proc.stdin.close.assert_called_once()
    fake_proc.terminate.assert_called_once()
    fake_proc.kill.assert_not_called()


def test_context_manager_calls_stop(mock_popen: MagicMock) -> None:
    """Leaving the with-block calls stop()."""
    with patch.object(RenardoRunner, "stop") as stop:
        with RenardoRunner(ready_timeout=1, error_wait=0.05) as r:
            assert r.is_running
        stop.assert_called_once()


@pytest.mark.skipif(
    os.environ.get("RENARDO_INTEGRATION") != "1",
    reason="Needs a real Renardo runtime; set RENARDO_INTEGRATION=1 to run",
)
def test_integration_real_renardo() -> None:
    """Valid code runs, invalid code reports a NameError (real runtime)."""
    with RenardoRunner(ready_timeout=15, error_wait=1) as r:
        good = r.send('d1 >> play("x-o-")')
        assert good.ok is True, good.stderr

        bad = r.send("p1 >> gibtsnicht([0, 2, 4])")
        assert bad.ok is False
        assert "NameError" in bad.stderr

    assert not r.is_running
