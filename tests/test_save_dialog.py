"""Tests for the native Save dialog (osascript is always mocked, no dialog opens)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from renardo_loop_agent.ui import save_dialog
from renardo_loop_agent.ui.save_dialog import SaveDialogError


def osascript(path: str = "/usr/bin/osascript") -> Any:
    return lambda name: path if name == "osascript" else None


class FakeRun:
    """Stands in for subprocess.run: records the call and returns a fixed answer."""

    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "", raises: Exception | None = None) -> None:
        self.answer = subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)
        self.raises = raises
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((args, kwargs))
        if self.raises is not None:
            raise self.raises
        return self.answer


@pytest.fixture
def take(tmp_path: Path) -> Path:
    source = tmp_path / "temp" / "hypnotic_arrangement_2026-11-20_1839.wav"
    source.parent.mkdir()
    source.write_bytes(b"RIFF....WAVE audio")
    return source


def test_save_copies_the_file_to_the_chosen_path(take: Path, tmp_path: Path) -> None:
    target = tmp_path / "Music" / "my set.wav"
    target.parent.mkdir()
    run = FakeRun(stdout=f"{target}\n")
    assert save_dialog.save_as(take, run=run, which=osascript()) == target
    assert target.read_bytes() == take.read_bytes()
    assert take.exists()  # Copied, the temp take stays until it is discarded


def test_dialog_runs_osascript_without_shell_and_with_timeout(take: Path, tmp_path: Path) -> None:
    run = FakeRun(stdout=str(tmp_path / "x.wav"))
    save_dialog.choose_save_path(take.name, run=run, which=osascript())
    [(args, kwargs)] = run.calls
    assert args[0] == "/usr/bin/osascript"
    assert args[-1] == "hypnotic_arrangement_2026-11-20_1839.wav"  # argv, not in the script
    script = " ".join(args[1:-1])
    assert "choose file name" in script and "path to downloads folder" in script
    assert take.name not in script
    assert kwargs.get("shell", False) is False
    assert kwargs["timeout"] == save_dialog.DIALOG_TIMEOUT_S


def test_cancel_saves_nothing(take: Path, tmp_path: Path) -> None:
    run = FakeRun(returncode=1, stderr="execution error: User canceled. (-128)")
    assert save_dialog.save_as(take, run=run, which=osascript()) is None
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == [take.name]


@pytest.mark.parametrize(
    ("typed", "expected"),
    [("my set", "my set.wav"), ("my set.wav", "my set.wav"), ("my set.WAV", "my set.WAV"), ("my set.mp3", "my set.mp3.wav")],
)
def test_extension_is_added(take: Path, tmp_path: Path, typed: str, expected: str) -> None:
    run = FakeRun(stdout=str(tmp_path / typed))
    saved = save_dialog.save_as(take, run=run, which=osascript())
    assert saved == tmp_path / expected
    assert saved.exists()


def test_dialog_error_is_raised_not_swallowed(take: Path) -> None:
    run = FakeRun(returncode=1, stderr="execution error: something else (-1700)")
    with pytest.raises(SaveDialogError, match="-1700"):
        save_dialog.save_as(take, run=run, which=osascript())


def test_dialog_timeout_is_an_error(take: Path) -> None:
    run = FakeRun(raises=subprocess.TimeoutExpired("osascript", 1))
    with pytest.raises(SaveDialogError, match="longer than"):
        save_dialog.choose_save_path(take.name, run=run, which=osascript())


def test_missing_osascript_is_an_error(take: Path) -> None:
    with pytest.raises(SaveDialogError, match="macOS"):
        save_dialog.choose_save_path(take.name, run=FakeRun(), which=lambda name: None)


def test_available_only_on_macos_with_osascript() -> None:
    assert save_dialog.available(platform="darwin", which=osascript()) is True
    assert save_dialog.available(platform="linux", which=osascript()) is False
    assert save_dialog.available(platform="win32", which=osascript()) is False
    assert save_dialog.available(platform="darwin", which=lambda name: None) is False
