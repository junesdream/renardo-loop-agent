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

from renardo_loop_agent.agent import tools
from renardo_loop_agent.music import autoplay, playback, recording, sc_server
from renardo_loop_agent.music.autoplay import AutoPlayer
from renardo_loop_agent.music.recording import RecordingError, RecordingResult
from renardo_loop_agent.security.code_guard import check_code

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
    """The process's temporary recordings folder, in tmp_path. outputs/ is in tmp_path too: a
    recording must never write there."""
    monkeypatch.setattr(tools, "TRACKS_DIR", tmp_path / "outputs")
    temp = tmp_path / "recordings-temp"
    monkeypatch.setattr(recording, "_temp_dir", temp)
    return temp


def write_wav(path: Path, frames: int = 100) -> None:
    with wave.open(str(path), "wb") as target:
        target.setnchannels(2)
        target.setsampwidth(2)
        target.setframerate(44100)
        target.writeframes(struct.pack("<hh", 1, -1) * frames)


class Renardo:
    """Fake send: records the commands and the sclang scripts they load; a start script creates
    the AIFF and the started marker, a stop script the done marker, like sclang would."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.scripts: list[str] = []
        self.confirm_start = True  # False: sclang never runs the start script (lost message)

    def __call__(self, code: str, playing: str | None = None) -> str:
        self.sent.append(code)
        if code.startswith("Server.loadSynthDef("):
            script = Path(code.removeprefix("Server.loadSynthDef(").rstrip(")").strip("'\""))
            text = script.read_text(encoding="utf-8")
            self.scripts.append(text)
            if ".record(" in text and self.confirm_start:
                aiff = Path(text.split('.record("')[1].split('", numChannels')[0])
                aiff.write_bytes(b"FORM....AIFC")
                recording.started_marker_path(aiff).write_text("started")  # sclang ran it
            if "stopRecording" in text:
                Path(text.split('File.use("')[1].split('", "w"')[0]).write_text("done")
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
    assert renardo.scripts[0].startswith("var server = (Server.named[\\renardo] ?? Server.default);\n")
    assert f'server.record("{path}", numChannels: 2, node: RootNode(server));' in renardo.scripts[0]
    assert path.exists()  # The fake sclang wrote it to exactly this path
    assert recording.stop_recording(path) == "OK: sent."
    assert "var server = (Server.named[\\renardo] ?? Server.default);" in renardo.scripts[-1]
    assert not any("Server.record(" in code or "loadRecorder" in code for code in renardo.sent)


def test_start_script_places_the_record_synth_on_renardos_server(tmp_path: Path) -> None:
    """Without node:, Server.record puts the record synth on Server.default (57110, not running):
    the AIFF stays at its 88-byte header. node: RootNode(<same server>) records Renardo's output."""
    script = recording.start_script(tmp_path / "take.aiff")
    server_line = f"var server = {recording.RENARDO_SERVER_SC};"
    assert server_line == "var server = (Server.named[\\renardo] ?? Server.default);"
    assert script.startswith(server_line + "\n")
    assert "node: RootNode(" in script
    assert "node: RootNode(server)" in script
    assert "server.record(" in script and "Server.default.record(" not in script
    assert script.count(".record(") == 1


def test_loop_and_arrangement_recordings_send_the_same_start_script(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One helper for both: each start script is exactly start_script(path), with RootNode."""
    converted(monkeypatch)
    monkeypatch.setattr(recording, "TAIL_S", 0)
    playback.set_last_played(S1)
    try:
        loop_rec = recording.record_loop(0.01, name="loop_take")
        assert loop_rec.wait(5) is not None
    finally:
        playback.set_last_played("")
    time = FakeTime()
    player = AutoPlayer(clock=time.clock, server_check=lambda: True, sleep=time.sleep)
    arrangement_rec = recording.record_arrangement(STATE, name="arrangement_take", player=player)
    assert arrangement_rec.wait(5) is not None
    starts = [script for script in renardo.scripts if ".record(" in script]
    assert starts == [recording.start_script(loop_rec.path), recording.start_script(arrangement_rec.path)]
    assert all("node: RootNode(server)" in script for script in starts)


def test_stop_script_waits_for_the_server_then_writes_the_marker(tmp_path: Path) -> None:
    """stopRecording only sends the close command; the frame count is in the AIFF header only once
    the server has closed the file, so server.sync comes before the marker, inside a Routine."""
    path = tmp_path / "take.aiff"
    script = recording.stop_script(path)
    assert script.startswith("fork {")
    stop, sync = script.index("server.stopRecording;"), script.index("server.sync;")
    marker = script.index(f'File.use("{tmp_path / "take.aiff.done"}", "w"')
    assert stop < sync < marker
    assert recording.marker_path(path) == tmp_path / "take.aiff.done"


def test_start_recording_removes_an_old_marker(folder: Path, renardo: Renardo) -> None:
    path = recording.new_recording_path("take")
    recording.marker_path(path).write_text("done")  # Left from a crashed run
    recording.start_recording(path)
    assert not recording.marker_path(path).exists()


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
    def __init__(self, frames: int = 100) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.frames = frames

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append((args, kwargs))
        output = Path(args[-1])
        if output.suffix == ".wav":
            write_wav(output, self.frames)
        else:
            output.write_bytes(b"converted")
        return subprocess.CompletedProcess(args, 0)


def fake_afconvert(monkeypatch: pytest.MonkeyPatch, available: bool = True, frames: int = 100) -> Calls:
    calls = Calls(frames)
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
    write_wav(wav_path)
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


def test_empty_wav_is_an_error_and_keeps_the_aiff(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A WAV with only its header (afconvert read 0 frames) is no recording: no MP3, AIFF kept."""
    calls = fake_afconvert(monkeypatch, frames=0)
    encoded: list[Path] = []
    monkeypatch.setattr(recording, "encode_mp3", lambda wav, mp3: encoded.append(mp3))
    source = aiff(folder)
    result = recording.convert(source)
    assert result.error == recording.EMPTY_RECORDING
    assert result.files == [source] and source.exists()
    assert not (folder / "take.wav").exists()
    assert encoded == [] and len(calls.calls) == 1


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
    # Between start and stop script; Step 58: the plan's tempo (130) goes out with the first section
    assert renardo.sent[1:3] == [f"Clock.update_tempo_now(130)\n{S1}", autoplay.STOP_ALL]  # Immediate tempo change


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


def test_record_cues_records_any_cues_while_auto_playing(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 70: the general helper behind record_arrangement, also used for the track."""
    converted(monkeypatch)
    monkeypatch.setattr(recording, "TAIL_S", 0)
    time = FakeTime()
    player = AutoPlayer(clock=time.clock, server_check=lambda: True, sleep=time.sleep)
    cues = [autoplay.Cue(0.0, S1, "Loop 1/1", S1), autoplay.Cue(4.0, autoplay.STOP_ALL, autoplay.END_LABEL, "")]
    rec = recording.record_cues(cues, "track_take", player=player)
    result = rec.wait(5)
    assert result is not None and not result.cancelled
    assert rec.path.name == "track_take.aiff"
    assert isinstance(rec, recording.CueRecording)
    assert ".record(" in renardo.scripts[0] and "stopRecording" in renardo.scripts[-1]
    assert renardo.sent[1:3] == [S1, autoplay.STOP_ALL]  # Between start and stop script, in order


def test_record_cues_without_cues_is_refused(folder: Path, renardo: Renardo) -> None:
    with pytest.raises(RecordingError, match="No finished section"):
        recording.record_cues([], "track_take")
    assert renardo.sent == []  # Nothing recorded, nothing played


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
    monkeypatch.setattr(recording, "wait_for_marker", lambda path, *args, **kwargs: True)
    monkeypatch.setattr(recording, "wait_for_file", lambda path, *args, **kwargs: False)
    result = recording.finish(folder / "never.aiff", cancelled=False)
    assert result.error == recording.NO_FILE
    assert result.files == []


def test_no_marker_means_no_conversion(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SuperCollider never confirmed the close: the AIFF header may still say 0 frames."""
    monkeypatch.setattr(playback, "send_app_code", lambda code, playing=None: "OK: sent.")
    monkeypatch.setattr(recording, "wait_for_marker", lambda path, *args, **kwargs: False)
    converts: list[Path] = []
    monkeypatch.setattr(recording, "convert", lambda path: converts.append(path))
    source = aiff(folder)
    recording.marker_path(source).write_text("stale")
    result = recording.finish(source, cancelled=False)
    assert result.error == recording.NOT_FINISHED
    assert "did not finish writing the recording" in result.error
    assert converts == [] and source.exists()
    assert not recording.marker_path(source).exists()  # Cleaned up


def test_finish_converts_after_the_marker(folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch) -> None:
    converted(monkeypatch)
    path = recording.new_recording_path("take")
    recording.start_recording(path)
    result = recording.finish(path, cancelled=False)
    assert result.error is None and result.files == [path.with_suffix(".wav")]
    assert not recording.marker_path(path).exists()


def test_wait_for_marker_polls_until_timeout(tmp_path: Path) -> None:
    path = tmp_path / "take.aiff"
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        real_time.sleep(0.01)

    assert recording.wait_for_marker(path, timeout=0.05, sleep=sleep) is False
    assert sleeps and all(s == recording.POLL_S for s in sleeps)
    recording.marker_path(path).write_text("done")
    assert recording.wait_for_marker(path, timeout=0.05) is True
    assert recording.STOP_TIMEOUT_S == 10.0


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


# ---------------------------------------------------------------- no silent failure (live test 20.11.2026)


def error_records(caplog: pytest.LogCaptureFixture) -> list[Any]:
    return [r for r in caplog.records if r.levelname == "ERROR" and r.name.startswith("renardo_loop_agent")]


def test_exception_in_recording_thread_is_reported_and_logged(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(path: Path, cancelled: bool) -> RecordingResult:
        raise RuntimeError("boom")

    monkeypatch.setattr(recording, "finish", broken)
    playback.set_last_played(S1)
    try:
        rec = recording.record_loop(0.01)
        result = rec.wait(5)
    finally:
        playback.set_last_played("")
    assert rec.done.is_set()
    assert result is not None and result.error is not None
    assert "RuntimeError: boom" in result.error
    logged = [r for r in error_records(caplog) if r.exc_info is not None]
    assert logged and "boom" in str(logged[0].exc_info[1])  # With traceback


def test_unconfirmed_start_raises_at_once_and_is_logged(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """sclang never ran the start script (the live bug): no music, a clear error, a log line."""
    monkeypatch.setattr(recording, "START_TIMEOUT_S", 0.05)
    renardo.confirm_start = False
    time = FakeTime()
    player = AutoPlayer(clock=time.clock, server_check=lambda: True, sleep=time.sleep)
    with pytest.raises(RecordingError) as raised:
        recording.record_arrangement(STATE, player=player)
    assert str(raised.value) == recording.NOT_STARTED
    assert "did not start the recording" in recording.NOT_STARTED
    assert recording.RESTART_HINT in recording.NOT_STARTED
    assert S1 not in renardo.sent  # Auto-play never started
    assert "stopRecording" in renardo.scripts[-1]  # Best-effort stop for a late message
    assert error_records(caplog)
    assert recording.latest() is None


def test_start_script_confirms_with_a_marker(tmp_path: Path) -> None:
    path = tmp_path / "take.aiff"
    script = recording.start_script(path)
    assert script.index(".record(") < script.index(f'File.use("{tmp_path / "take.aiff.started"}", "w"')
    assert recording.started_marker_path(path) == tmp_path / "take.aiff.started"


def test_confirmed_start_removes_the_started_marker(folder: Path, renardo: Renardo) -> None:
    path = recording.new_recording_path("take")
    recording.start_recording(path)
    assert not recording.started_marker_path(path).exists()


def test_failed_finish_is_logged(folder: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(playback, "send_app_code", lambda code, playing=None: "OK: sent.")
    monkeypatch.setattr(recording, "wait_for_marker", lambda path, *args, **kwargs: False)
    result = recording.finish(folder / "never.aiff", cancelled=False)
    assert result.error == recording.NO_FILE
    assert recording.RESTART_HINT in recording.NO_FILE
    assert any("never.aiff" in r.getMessage() for r in error_records(caplog))


def test_renardo_without_sclang_connection_is_an_error(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Renardo prints a failed send on stdout, which the runner does not count as an error."""
    from renardo_loop_agent.music.renardo_runner import RunResult

    class NoConnection:
        is_running = True

        def send(self, code: str) -> RunResult:
            return RunResult(ok=True, stdout="Error: No connection made to SuperCollider server instance.", stderr="")

    tools.set_runner(NoConnection())
    try:
        assert playback.send_app_code("Server.loadSynthDef('x.scd')") == playback.SC_NO_CONNECTION_ERROR
    finally:
        tools.set_runner(None)
    assert error_records(caplog)


def test_auto_play_exception_is_logged_and_finishes(caplog: pytest.LogCaptureFixture) -> None:
    """A send that raises must not kill the thread silently: status.error, on_finish runs."""

    def broken(code: str, playing: str | None = None) -> str:
        raise ValueError("bad send")

    finished: list[bool] = []
    time = FakeTime()
    player = AutoPlayer(send=broken, clock=time.clock, server_check=lambda: True, sleep=time.sleep)
    assert player.start(autoplay.build_cues(STATE), on_finish=finished.append) is None
    assert player.wait(5)
    assert finished == [True]
    status = player.status()
    assert status.error is not None and "ValueError: bad send" in status.error
    assert any(r.exc_info is not None for r in error_records(caplog))


# ---------------------------------------------------------------- timestamped names


def test_recordings_get_timestamped_names(folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime

    converted(monkeypatch)
    monkeypatch.setattr(recording, "TAIL_S", 0)
    monkeypatch.setattr(recording, "_now", lambda: datetime(2026, 11, 20, 14, 30))
    time = FakeTime()
    player = AutoPlayer(clock=time.clock, server_check=lambda: True, sleep=time.sleep)
    arrangement = recording.record_arrangement(STATE, player=player)
    assert arrangement.wait(5) is not None
    assert arrangement.path.name == "hypnotic_arrangement_2026-11-20_1430.aiff"
    assert recording.latest() is arrangement

    playback.set_last_played(S1)
    try:
        first = recording.record_loop(0.01)
        first.wait(5)
        second = recording.record_loop(0.01)  # Same minute: never overwrites
        second.wait(5)
    finally:
        playback.set_last_played("")
    assert first.path.name == "loop_2026-11-20_1430.aiff"
    assert second.path.name == "loop_2026-11-20_1430_2.aiff"
    assert recording.latest() is second


def test_arrangement_without_style_is_named_arrangement(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime

    monkeypatch.setattr(recording, "_now", lambda: datetime(2026, 1, 2, 3, 4))
    assert recording.timestamped("arrangement_arrangement") == "arrangement_arrangement_2026-01-02_0304"
    assert recording.timestamped("loop") == "loop_2026-01-02_0304"


# ---------------------------------------------------------------- temporary folder


def test_recordings_go_to_the_temp_folder_not_outputs(
    folder: Path, renardo: Renardo, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    converted(monkeypatch)
    playback.set_last_played(S1)
    try:
        rec = recording.record_loop(0.01)
        rec.wait(5)
    finally:
        playback.set_last_played("")
    assert rec.path.parent == folder.resolve()
    assert not (tmp_path / "outputs").exists()  # Nothing stored without a Save


def test_temp_folder_is_created_once_and_removed_at_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import atexit

    registered: list[Any] = []
    monkeypatch.setattr(recording, "_temp_dir", None)
    monkeypatch.setattr(atexit, "register", registered.append)
    monkeypatch.setattr(recording.tempfile, "mkdtemp", lambda prefix: str(tmp_path / f"{prefix}x"))
    (tmp_path / f"{recording.TEMP_PREFIX}x").mkdir()

    first = recording.recordings_dir()
    assert recording.recordings_dir() == first  # One folder per process
    assert registered == [recording.cleanup_temp_dir]
    (first / "take.wav").write_bytes(b"x")
    recording.cleanup_temp_dir()
    assert not first.exists()


def test_discard_deletes_the_temp_files_of_a_take(folder: Path) -> None:
    folder.mkdir(parents=True)
    rec = recording.Recording(folder / "take.aiff")
    files = [folder / name for name in ("take.wav", "take.mp3", "take.aiff", "take.aiff.done")]
    for path in files:
        path.write_bytes(b"x")
    rec.result = RecordingResult(files=[folder / "take.wav", folder / "take.mp3"])
    rec.done.set()
    other = folder / "other.wav"
    other.write_bytes(b"x")

    recording.discard(rec)
    assert not any(path.exists() for path in files)
    assert other.exists()  # Another take stays


def test_discard_never_touches_a_running_take_or_outputs(folder: Path, tmp_path: Path) -> None:
    folder.mkdir(parents=True)
    running = recording.Recording(folder / "live.aiff")
    (folder / "live.aiff").write_bytes(b"x")
    assert recording.discard(running) == []
    assert (folder / "live.aiff").exists()

    outputs = tmp_path / "outputs" / "recordings"
    outputs.mkdir(parents=True)
    saved = outputs / "take.wav"
    saved.write_bytes(b"keep")
    old = recording.Recording(outputs / "take.aiff")
    old.result = RecordingResult(files=[saved])
    old.done.set()
    assert recording.discard(old) == []
    assert saved.read_bytes() == b"keep"
