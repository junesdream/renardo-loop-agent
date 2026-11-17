"""Tests for recording: safe paths, Renardo commands, conversion (runner, subprocess, lameenc and
time mocked; no SuperCollider)."""

from __future__ import annotations

import struct
import subprocess
import sys
import time as real_time
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from renardo_loop_agent import autoplay, playback, recording, sc_server, tools
from renardo_loop_agent.autoplay import AutoPlayer
from renardo_loop_agent.code_guard import check_code
from renardo_loop_agent.recording import RecordingError, RecordingResult

S1 = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
PLAN = {
    "style": "hypnotic",
    "bpm": 130,
    "minutes": 3,
    "sections": [{"name": "main", "bars": 96, "layers": ["kick", "hihat"]}],
}
STATE = {"mode": "arrange", "plan": PLAN, "section_codes": [S1], "section_index": 1}


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """outputs/ in tmp_path; recordings go to outputs/recordings."""
    monkeypatch.setattr(tools, "TRACKS_DIR", tmp_path / "outputs")
    return tmp_path / "outputs" / "recordings"


class Renardo:
    """Fake send: records the commands and the sclang scripts they load; a start script creates
    the AIFF like sclang would."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.scripts: list[str] = []

    def __call__(self, code: str, playing: str | None = None) -> str:
        self.sent.append(code)
        if code.startswith("Server.loadSynthDef("):
            script = Path(code.removeprefix("Server.loadSynthDef(").rstrip(")").strip("'\""))
            text = script.read_text(encoding="utf-8")
            self.scripts.append(text)
            if ".record(" in text:
                Path(text.split('.record("')[1].split('", numChannels')[0]).write_bytes(b"FORM....AIFC")
        return "OK: sent."


@pytest.fixture
def renardo(monkeypatch: pytest.MonkeyPatch) -> Renardo:
    fake = Renardo()
    monkeypatch.setattr(playback, "send_app_code", fake)
    monkeypatch.setattr(recording, "wait_for_file", lambda path, *args, **kwargs: path.exists())
    return fake


# ---------------------------------------------------------------- paths


def test_recording_path_is_clean_and_inside_the_folder(folder: Path) -> None:
    path = recording.new_recording_path("My Set: Night!")
    assert path == folder.resolve() / "my_set_night.aiff"


@pytest.mark.parametrize("name", ["../../evil", "/etc/passwd", "..\\\\..\\\\evil", "a/b/c"])
def test_recording_path_never_leaves_the_folder(folder: Path, name: str) -> None:
    path = recording.new_recording_path(name)
    assert path.parent == folder.resolve()
    assert path.suffix == ".aiff"


def test_recording_path_never_overwrites(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / "take.wav").write_bytes(b"old")  # Only the WAV of an earlier take exists
    path = recording.new_recording_path("take")
    assert path.name == "take_2.aiff"  # All files of one recording share a free name
    assert (folder / "take.wav").read_bytes() == b"old"


# ---------------------------------------------------------------- Renardo commands


def test_recording_runs_on_renardos_server_with_the_app_path(folder: Path, renardo: Renardo) -> None:
    """Not Renardo's Server.record (sclang's default server, path lost): an sclang script that
    records Renardo's server, loaded with Renardo's own file loader."""
    path = recording.new_recording_path("take")
    recording.start_recording(path)
    assert len(renardo.sent) == 1 and renardo.sent[0].startswith("Server.loadSynthDef(")
    assert renardo.scripts[0].startswith(
        f'(Server.named[\\renardo] ?? Server.default).record("{path}", numChannels: 2);'
    )
    assert path.exists()  # The fake sclang wrote it to exactly this path
    assert recording.stop_recording() == "OK: sent."
    assert renardo.scripts[-1].startswith("(Server.named[\\renardo] ?? Server.default).stopRecording;")
    assert not any("Server.record(" in code or "loadRecorder" in code for code in renardo.sent)


def test_sclang_string_is_escaped() -> None:
    assert recording.sc_string('a "b" \\c') == '"a \\"b\\" \\\\c"'


def test_scripts_are_written_to_new_files(tmp_path: Path) -> None:
    first = recording.write_script("1;", tmp_path)
    second = recording.write_script("2;", tmp_path)
    assert first != second
    assert first.read_text(encoding="utf-8") == "1;" and first.suffix == ".scd"


def test_missing_file_message_names_the_real_cause() -> None:
    assert "Renardo's server" in recording.NO_FILE
    assert "Renardo.start;" in recording.NO_FILE


def test_start_recording_without_server_raises(folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: False)
    with pytest.raises(RecordingError, match="SuperCollider server is not running"):
        recording.start_recording(recording.new_recording_path("take"))
    assert renardo.sent == []


def test_server_record_stays_blocked_for_llm_code() -> None:
    for code in ("Server.record('x.aiff')", "Server.stopRecording()", "Server.loadRecorder()"):
        assert not check_code(code, kick_rule="free").ok


# ---------------------------------------------------------------- conversion


class Calls:
    def __init__(self, fail_m4a: bool = False) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.fail_m4a = fail_m4a

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append((args, kwargs))
        Path(args[-1]).write_bytes(b"converted")  # The output file
        return subprocess.CompletedProcess(args, 0)


def fake_afconvert(monkeypatch: pytest.MonkeyPatch, available: bool = True) -> Calls:
    calls = Calls()
    monkeypatch.setattr(recording.shutil, "which", lambda name: "/usr/bin/afconvert" if available else None)
    monkeypatch.setattr(recording.subprocess, "run", calls)
    return calls


def aiff(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "take.aiff"
    path.write_bytes(b"FORM....AIFC")
    return path


def test_aiff_to_wav_without_shell_and_with_timeout(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_afconvert(monkeypatch)
    monkeypatch.setattr(recording, "encode_mp3", lambda wav, mp3: mp3.write_bytes(b"mp3"))
    source = aiff(folder)
    result = recording.convert(source)
    args, kwargs = calls.calls[0]
    assert args == ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16", str(source), str(folder / "take.wav")]
    assert "shell" not in kwargs or kwargs["shell"] is False
    assert kwargs["timeout"] == recording.CONVERT_TIMEOUT_S
    assert result.files == [folder / "take.wav", folder / "take.mp3"]
    assert result.warnings == [] and result.error is None
    assert not source.exists()  # The WAV holds the audio now


def test_mp3_is_encoded_with_lameenc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    encoded: dict[str, Any] = {}

    class Encoder:
        def set_bit_rate(self, value: int) -> None:
            encoded["bit_rate"] = value

        def set_in_sample_rate(self, value: int) -> None:
            encoded["rate"] = value

        def set_channels(self, value: int) -> None:
            encoded["channels"] = value

        def set_quality(self, value: int) -> None:
            encoded["quality"] = value

        def encode(self, data: bytes) -> bytes:
            encoded["frames"] = len(data)
            return b"mp3-data"

        def flush(self) -> bytes:
            return b"-end"

    monkeypatch.setitem(sys.modules, "lameenc", types.SimpleNamespace(Encoder=Encoder))
    wav_path = tmp_path / "take.wav"
    with wave.open(str(wav_path), "wb") as target:
        target.setnchannels(2)
        target.setsampwidth(2)
        target.setframerate(44100)
        target.writeframes(struct.pack("<hh", 1, -1) * 100)
    recording.encode_mp3(wav_path, tmp_path / "take.mp3")
    assert (tmp_path / "take.mp3").read_bytes() == b"mp3-data-end"
    assert encoded == {"bit_rate": recording.MP3_BITRATE, "rate": 44100, "channels": 2, "quality": 2, "frames": 400}
    with pytest.raises(FileExistsError):  # Never overwrites
        recording.encode_mp3(wav_path, tmp_path / "take.mp3")


def test_without_lameenc_an_m4a_is_made(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_afconvert(monkeypatch)

    def no_lameenc(wav: Path, mp3: Path) -> None:
        raise ImportError("No module named 'lameenc'")

    monkeypatch.setattr(recording, "encode_mp3", no_lameenc)
    result = recording.convert(aiff(folder))
    assert calls.calls[1][0] == [
        "/usr/bin/afconvert", "-f", "m4af", "-d", "aac", str(folder / "take.wav"), str(folder / "take.m4a"),
    ]
    assert result.files == [folder / "take.wav", folder / "take.m4a"]
    assert result.warnings == [recording.NO_LAMEENC]


def test_without_afconvert_the_aiff_stays_with_a_warning(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_afconvert(monkeypatch, available=False)
    source = aiff(folder)
    result = recording.convert(source)
    assert calls.calls == []
    assert result.files == [source] and source.exists()
    assert result.warnings == [recording.NO_AFCONVERT]


def test_failed_wav_conversion_keeps_the_aiff(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recording.shutil, "which", lambda name: "/usr/bin/afconvert")

    def fail(args: list[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(args, 1)

    monkeypatch.setattr(recording.subprocess, "run", fail)
    source = aiff(folder)
    result = recording.convert(source)
    assert result.files == [source] and source.exists()
    assert result.error is not None and "WAV" in result.error


# ---------------------------------------------------------------- recordings


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def converted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recording, "convert", lambda path: RecordingResult(files=[path.with_suffix(".wav")]))


def test_record_arrangement_records_while_auto_playing(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch
) -> None:
    converted(monkeypatch)
    monkeypatch.setattr(recording, "TAIL_S", 0)
    time = FakeTime()
    player = AutoPlayer(clock=time.clock, server_check=lambda: True, sleep=time.sleep)
    rec = recording.record_arrangement(STATE, player=player)
    result = rec.wait(5)
    assert result is not None and not result.cancelled
    assert result.files == [rec.path.with_suffix(".wav")]
    assert ".record(" in renardo.scripts[0] and "stopRecording" in renardo.scripts[-1]
    assert renardo.sent[1:3] == [S1, autoplay.STOP_ALL]  # Between start and stop script


def test_cancelled_recording_keeps_the_part_so_far(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch
) -> None:
    converted(monkeypatch)
    time = FakeTime()
    # The fake clock never reaches the end: the run lasts until cancel()
    player = AutoPlayer(clock=time.clock, server_check=lambda: True, sleep=lambda seconds: real_time.sleep(0.01))
    rec = recording.record_arrangement(STATE, player=player)
    rec.cancel()
    result = rec.wait(5)
    assert result is not None and result.cancelled is True
    assert result.files == [rec.path.with_suffix(".wav")]  # Converted all the same
    assert "stopRecording" in renardo.scripts[-1]
    assert autoplay.STOP_ALL in renardo.sent


def test_record_arrangement_without_finished_sections_is_refused(folder: Path, renardo: Renardo) -> None:
    with pytest.raises(RecordingError, match="No finished section"):
        recording.record_arrangement({**STATE, "section_codes": []})
    assert renardo.sent == []


def test_record_loop_needs_a_playing_loop(folder: Path, renardo: Renardo) -> None:
    playback.set_last_played("")
    with pytest.raises(RecordingError, match="Nothing is playing"):
        recording.record_loop(1)
    assert renardo.sent == []


def test_record_loop_records_for_the_given_time(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch
) -> None:
    converted(monkeypatch)
    playback.set_last_played(S1)
    try:
        rec = recording.record_loop(0.05)
        result = rec.wait(5)
    finally:
        playback.set_last_played("")
    assert result is not None and not result.cancelled
    assert "stopRecording" in renardo.scripts[-1]


def test_missing_file_is_reported(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(playback, "send_app_code", lambda code, playing=None: "OK: sent.")
    monkeypatch.setattr(recording, "wait_for_file", lambda path, *args, **kwargs: False)
    result = recording.finish(folder / "never.aiff", cancelled=False)
    assert result.error == recording.NO_FILE
    assert result.files == []


# ---------------------------------------------------------------- defense in depth (guard before sending)

LOOP_CODE = 'f1 >> loop("foxdot", dur=4)'  # Blocked since Decision 36; old sessions may hold it


def test_record_loop_refuses_a_code_that_fails_the_guard(folder: Path, renardo: Renardo) -> None:
    playback.set_last_played(LOOP_CODE)
    try:
        with pytest.raises(RecordingError, match="does not pass the code guard"):
            recording.record_loop(1)
    finally:
        playback.set_last_played("")
    assert renardo.sent == []


def test_record_arrangement_skips_invalid_sections(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch
) -> None:
    converted(monkeypatch)
    monkeypatch.setattr(recording, "TAIL_S", 0)
    plan = {**PLAN, "sections": [PLAN["sections"][0], {"name": "main", "bars": 96, "layers": ["kick", "fx"]}]}
    state = {**STATE, "plan": plan, "section_codes": [S1, S1 + "\n" + LOOP_CODE], "section_index": 2}
    time = FakeTime()
    player = AutoPlayer(clock=time.clock, server_check=lambda: True, sleep=time.sleep)
    rec = recording.record_arrangement(state, player=player)
    assert rec.wait(5) is not None
    assert LOOP_CODE not in "\n".join(renardo.sent)
