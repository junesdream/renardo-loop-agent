"""Record what Renardo plays: a whole arrangement (with auto-play) or the current loop.

How Renardo records (renardo/sc_backend/server_manager.py, special_sccode/Record.scd):
- Server.loadRecorder() makes sclang load Record.scd, an OSCFunc for '/foxdot-record'. Renardo
  never calls it on its own, so it is sent before every recording.
- Server.record(path) sends [1, path] to it, sclang runs s.record(path); Server.stopRecording()
  sends [0, ""]. Server.record joins the path with Renardo's RECORDING_DIR, so an absolute path
  is used as it is.
- SuperCollider writes its default header format, AIFF (32-bit float), whatever the file
  extension says. So the file is named .aiff and converted afterwards.

The commands are app code sent straight to the runner (playback.send_app_code); the code guard
keeps blocking Server / record for LLM code. Paths are only made here: outputs/recordings/, with
the safe_files rules (clean names, no path traversal, never overwrite).

Conversion (macOS afconvert, subprocess without a shell and with a timeout):
AIFF -> WAV (16-bit PCM); MP3 from the WAV with lameenc; without lameenc an M4A (AAC) with
afconvert instead. Without afconvert (not macOS) the AIFF stays and the result says so.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from renardo_loop_agent import autoplay, playback, sc_server, tools
from renardo_loop_agent.safe_files import free_stem, inside, sanitize_name

logger = logging.getLogger(__name__)

RECORDINGS_SUBDIR = "recordings"  # Under the tracks folder (outputs/, git-ignored)
SUFFIXES = (".aiff", ".wav", ".mp3", ".m4a")  # One recording's files share a free name
TAIL_S = 2.0  # Reverb tail after the last section
LOOP_SECONDS = 30.0
CONVERT_TIMEOUT_S = 300
FILE_WAIT_S = 5.0  # sclang writes the file asynchronously
MP3_BITRATE = 192

NOTHING_PLAYING = "Nothing is playing: start a loop first, then record it."
NO_FILE = (
    "SuperCollider wrote no recording file. Check the SuperCollider post window "
    "(Renardo records with sclang's default server)."
)
NO_AFCONVERT = "afconvert was not found (it is part of macOS): the recording stays an AIFF file."
NO_LAMEENC = "lameenc is not installed: wrote an M4A (AAC) file instead of MP3."


class RecordingError(Exception):
    """A recording could not start (server not running, nothing to record, Renardo error)."""


@dataclass
class RecordingResult:
    files: list[Path] = field(default_factory=list)  # WAV and MP3/M4A, or the AIFF
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    cancelled: bool = False  # Stopped early: the files hold the part recorded so far


# ---------------------------------------------------------------- paths


def recordings_dir() -> Path:
    """outputs/recordings (read at call time, so a changed tools.TRACKS_DIR is used)."""
    return Path(tools.TRACKS_DIR) / RECORDINGS_SUBDIR


def new_recording_path(name: str, directory: Path | None = None) -> Path:
    """A new .aiff path: clean name, inside the folder, no file of this recording exists yet."""
    folder = (directory or recordings_dir()).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stem = free_stem(folder, sanitize_name(name, "recording"), SUFFIXES)
    return inside(folder, f"{stem}.aiff")


# ---------------------------------------------------------------- Renardo commands


def start_recording(path: Path, send: Callable[[str, str | None], str] | None = None) -> None:
    """Load the recorder and start recording to `path` (an app-made path, see above)."""
    send = send or playback.send_app_code
    if not sc_server.server_running():
        raise RecordingError(sc_server.SERVER_NOT_RUNNING)
    result = send(f"Server.loadRecorder()\nServer.record({str(path)!r})", None)
    if result.startswith("ERROR"):
        raise RecordingError(result)


def stop_recording(send: Callable[[str, str | None], str] | None = None) -> str:
    """Stop the recording; returns the runner's 'OK: ...' or 'ERROR: ...'."""
    return (send or playback.send_app_code)("Server.stopRecording()", None)


def wait_for_file(path: Path, timeout: float = FILE_WAIT_S, sleep: Callable[[float], None] = time.sleep) -> bool:
    """True once the file exists and its size no longer changes."""
    deadline = time.monotonic() + timeout
    last_size = -1
    while time.monotonic() < deadline:
        if path.exists():
            size = path.stat().st_size
            if size > 0 and size == last_size:
                return True
            last_size = size
        sleep(0.25)
    return path.exists() and path.stat().st_size > 0


# ---------------------------------------------------------------- conversion


def _afconvert(args: list[str]) -> None:
    subprocess.run(args, check=True, capture_output=True, timeout=CONVERT_TIMEOUT_S)  # No shell


def encode_mp3(wav_path: Path, mp3_path: Path) -> None:
    """MP3 from a 16-bit WAV with lameenc (ImportError if lameenc is missing)."""
    import lameenc

    with wave.open(str(wav_path), "rb") as source:
        channels, sample_rate = source.getnchannels(), source.getframerate()
        frames = source.readframes(source.getnframes())
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(MP3_BITRATE)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(channels)
    encoder.set_quality(2)
    data = encoder.encode(frames) + encoder.flush()
    with mp3_path.open("xb") as target:  # Never overwrites
        target.write(data)


def convert(aiff_path: Path) -> RecordingResult:
    """AIFF -> WAV + MP3 (or M4A); without afconvert the AIFF stays (with a warning)."""
    result = RecordingResult()
    afconvert = shutil.which("afconvert")
    if afconvert is None:
        result.files = [aiff_path]
        result.warnings.append(NO_AFCONVERT)
        return result
    wav_path = aiff_path.with_suffix(".wav")
    try:
        _afconvert([afconvert, "-f", "WAVE", "-d", "LEI16", str(aiff_path), str(wav_path)])
    except (subprocess.SubprocessError, OSError) as exc:
        result.files = [aiff_path]
        result.error = f"Converting to WAV failed: {exc}"
        return result
    result.files.append(wav_path)
    try:
        encode_mp3(wav_path, aiff_path.with_suffix(".mp3"))
        result.files.append(aiff_path.with_suffix(".mp3"))
    except ImportError:
        result.warnings.append(NO_LAMEENC)
        m4a_path = aiff_path.with_suffix(".m4a")
        try:
            _afconvert([afconvert, "-f", "m4af", "-d", "aac", str(wav_path), str(m4a_path)])
            result.files.append(m4a_path)
        except (subprocess.SubprocessError, OSError) as exc:
            result.warnings.append(f"Converting to M4A failed: {exc}")
    aiff_path.unlink(missing_ok=True)  # WAV holds the same audio
    return result


def finish(aiff_path: Path, cancelled: bool, send: Callable[[str, str | None], str] | None = None) -> RecordingResult:
    """Stop the recording, wait for the file and convert it; a cancelled recording keeps the
    part recorded so far."""
    stop_result = stop_recording(send)
    if not wait_for_file(aiff_path):
        error = NO_FILE if not stop_result.startswith("ERROR") else stop_result
        return RecordingResult(error=error, cancelled=cancelled)
    result = convert(aiff_path)
    result.cancelled = cancelled
    return result


# ---------------------------------------------------------------- recordings


class Recording:
    """A running recording; `done` is set when the files are ready (see `result`)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.done = threading.Event()
        self.result: RecordingResult | None = None
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def wait(self, timeout: float | None = None) -> RecordingResult | None:
        self.done.wait(timeout)
        return self.result

    def _complete(self, cancelled: bool) -> None:
        try:
            self.result = finish(self.path, cancelled)
        except Exception as exc:  # Background thread: report, never crash silently
            logger.exception("Recording failed")
            self.result = RecordingResult(error=f"{type(exc).__name__}: {exc}", cancelled=cancelled)
        finally:
            self.done.set()


class ArrangementRecording(Recording):
    """Recording + auto-play: stops TAIL_S after the last section, or at once on cancel()."""

    def __init__(self, path: Path, player: autoplay.AutoPlayer) -> None:
        super().__init__(path)
        self.player = player

    def cancel(self) -> None:
        super().cancel()
        self.player.cancel()

    def _after_play(self, cancelled: bool) -> None:
        if not cancelled and not self._cancel.is_set():
            self._cancel.wait(TAIL_S)  # Reverb tail; a cancel() shortens it
        self._complete(cancelled or self._cancel.is_set())


def record_arrangement(
    state: dict[str, Any], name: str | None = None, player: autoplay.AutoPlayer | None = None
) -> ArrangementRecording:
    """Start recording, then auto-play the finished sections; returns at once (see `done`).
    Raises RecordingError if it cannot start."""
    player = player or autoplay.player
    cues = autoplay.build_cues(state)
    if not cues:
        raise RecordingError(autoplay.NOTHING_TO_PLAY)
    if player.running:
        raise RecordingError(autoplay.ALREADY_RUNNING)
    plan = state.get("plan") or {}
    path = new_recording_path(name or f"{plan.get('style', 'arrangement')}_arrangement")
    start_recording(path)
    recording = ArrangementRecording(path, player)
    error = player.start(cues, on_finish=recording._after_play)
    if error is not None:
        recording._complete(cancelled=True)  # Stops the recording again
        raise RecordingError(error)
    return recording


class LoopRecording(Recording):
    """Records the loop that plays now for a fixed time (cancel() stops early)."""

    def run(self, seconds: float) -> None:
        threading.Thread(target=self._record, args=(seconds,), daemon=True).start()

    def _record(self, seconds: float) -> None:
        cancelled = self._cancel.wait(seconds)
        self._complete(cancelled)


def record_loop(seconds: float = LOOP_SECONDS, name: str = "loop") -> LoopRecording:
    """Record the loop that is playing for `seconds`; returns at once (see `done`)."""
    if not playback.last_played_code():
        raise RecordingError(NOTHING_PLAYING)
    path = new_recording_path(name)
    start_recording(path)
    recording = LoopRecording(path)
    recording.run(seconds)
    return recording
