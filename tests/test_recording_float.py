"""The 32-bit float take kept for mastering (<name>_float.wav) and the cleanup of float and master
files. afconvert is replaced by a fake: no audio device, no SuperCollider."""

from __future__ import annotations

import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from renardo_loop_agent.music import recording
from renardo_loop_agent.music.recording import RecordingResult


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    temp = tmp_path / "recordings-temp"
    temp.mkdir()
    monkeypatch.setattr(recording, "_temp_dir", temp)
    return temp


class Afconvert:
    """Fake afconvert: writes a small WAV for every .wav output, bytes for anything else."""

    def __init__(self, fail_float: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail_float = fail_float

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(args)
        output = Path(args[-1])
        if output.name.endswith("_float.wav") and self.fail_float:
            raise subprocess.CalledProcessError(1, args)
        if output.suffix == ".wav":
            with wave.open(str(output), "wb") as target:
                target.setnchannels(2)
                target.setsampwidth(2)
                target.setframerate(44100)
                target.writeframes(struct.pack("<hh", 1, -1) * 100)
        else:
            output.write_bytes(b"converted")
        return subprocess.CompletedProcess(args, 0)


def convert(folder: Path, monkeypatch: pytest.MonkeyPatch, fake: Afconvert) -> tuple[Path, RecordingResult]:
    monkeypatch.setattr(recording.shutil, "which", lambda name: "/usr/bin/afconvert")
    monkeypatch.setattr(recording.subprocess, "run", fake)
    monkeypatch.setattr(recording, "encode_mp3", lambda wav, mp3: mp3.write_bytes(b"mp3"))
    source = folder / "take.aiff"
    source.write_bytes(b"FORM....AIFC")
    return source, recording.convert(source)


def test_convert_also_keeps_a_32_bit_float_wav(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Afconvert()
    source, result = convert(folder, monkeypatch, fake)
    assert fake.calls[-1] == ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEF32", str(source), str(folder / "take_float.wav")]
    assert result.float_wav == folder / "take_float.wav" and result.float_wav.exists()
    # The saved/played files are the same as before: the float take is only for mastering
    assert result.files == [folder / "take.wav", folder / "take.mp3"]
    assert result.warnings == [] and result.error is None
    assert not source.exists()


def test_a_failed_float_conversion_is_only_a_warning(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, result = convert(folder, monkeypatch, Afconvert(fail_float=True))
    assert result.float_wav is None and result.error is None
    assert result.warnings == [recording.NO_FLOAT]
    assert result.files == [folder / "take.wav", folder / "take.mp3"]
    assert not (folder / "take_float.wav").exists()


def test_float_and_master_are_recording_suffixes() -> None:
    assert recording.FLOAT_SUFFIX in recording.SUFFIXES and recording.MASTER_SUFFIX in recording.SUFFIXES
    from renardo_loop_agent.music import mastering

    assert recording.FLOAT_SUFFIX == mastering.FLOAT_STEM + ".wav"
    assert recording.MASTER_SUFFIX == mastering.MASTER_STEM + ".wav"


@pytest.mark.parametrize("existing", ["take_float.wav", "take_master.wav"])
def test_a_new_recording_does_not_reuse_the_name_of_a_float_or_master_file(folder: Path, existing: str) -> None:
    (folder / existing).write_bytes(b"x")
    assert recording.new_recording_path("take", folder).name == "take_2.aiff"


def test_discard_removes_the_float_take_and_every_master(folder: Path) -> None:
    rec = recording.Recording(folder / "take.aiff")
    mine = [folder / name for name in ("take.wav", "take.mp3", "take_float.wav", "take_master.wav", "take_master_2.wav", "take_master_3.wav")]
    others = [folder / name for name in ("take_2.wav", "take_2_master.wav", "other_float.wav", "other_master.wav")]
    for path in [*mine, *others]:
        path.write_bytes(b"x")
    rec.result = RecordingResult(files=[folder / "take.wav", folder / "take.mp3"], float_wav=folder / "take_float.wav")
    rec.done.set()

    deleted = recording.discard(rec)
    assert sorted(deleted) == sorted(mine)
    assert not any(path.exists() for path in mine)
    assert all(path.exists() for path in others)  # Another take's files stay


def test_discard_keeps_a_master_that_was_saved_elsewhere(folder: Path, tmp_path: Path) -> None:
    saved = tmp_path / "outputs" / "take_master.wav"
    saved.parent.mkdir()
    saved.write_bytes(b"keep")
    rec = recording.Recording(folder / "take.aiff")
    rec.result = RecordingResult(files=[saved], float_wav=folder / "take_float.wav")
    rec.done.set()
    recording.discard(rec)
    assert saved.read_bytes() == b"keep"
