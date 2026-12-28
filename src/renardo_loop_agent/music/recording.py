"""Record what Renardo plays: a whole arrangement (with auto-play) or the current loop.

Why not Renardo's own Server.record / stopRecording (renardo/sc_backend/server_manager.py,
special_sccode/Record.scd)? Tested with real SuperCollider, it never records:
- Record.scd calls s.record, i.e. sclang's default server, but Renardo plays on its own server
  (Server(\renardo, port 57000) unless sc_backend.USE_DEFAULT_SERVER is on).
- Server.loadRecorder() only asks sclang to load Record.scd (asynchronously); a record message
  sent right after it arrives before the OSCFunc exists and is lost. Only the later stop message
  ([0, ""]) arrives: "Started recording to" with an empty path, then "WARNING: Not Recording".

So the app uses the mechanism Renardo uses for every SynthDef instead: Server.loadSynthDef(file)
sends '/foxdot' to sclang, which interprets the file (Renardo.oscAddSynthDefFromFile). The app
writes a small .scd that records on Renardo's server, Server.named[\renardo] (the default server
if Renardo uses that one), with the path in the same file: no race, no change to the Renardo
package, nothing to set up. SuperCollider writes its default header format, AIFF (32-bit float),
so the file is named .aiff and converted afterwards.

Starting is confirmed: the start script writes a marker "<name>.aiff.started" right after
server.record. Server.loadSynthDef is a UDP message to sclang, so "OK: sent." from the runner
only means Python sent it; if sclang never runs the script (message lost, sclang on another port
after a SuperCollider restart, Renardo.start missing), no marker appears and start_recording
raises NOT_STARTED within START_TIMEOUT_S, before any music plays (live test 20.11.2026: without
this check the arrangement played 3 minutes and nothing was recorded, silently).

Stopping: Server.stopRecording only sends the close command (/b_close) to the server; scsynth
writes the frame count into the AIFF header when it closes the file. Converting before that reads
0 frames (a WAV with only its header). So the stop script runs in a Routine: stopRecording, then
server.sync (returns once the server has done the close), then it writes a marker file
"<name>.aiff.done" next to the AIFF. Python waits for the marker (STOP_TIMEOUT_S), then for a
stable file size, and only then converts; the WAV is checked for frames afterwards.

The commands are app code sent straight to the runner (playback.send_app_code); the code guard
keeps blocking Server, record and loadSynthDef for LLM code. Paths are only made here, with the
safe_files rules (clean names, no path traversal, never overwrite).

Nothing is stored permanently without a user action: takes go to a temporary folder (one per app
process, removed at exit by atexit). The UI keeps the latest take per browser session (discard()
deletes the older one when a new recording starts) and copies a file out only when the user picks
a place in the Save dialog (save_dialog.py). outputs/recordings/ is never written or touched.

Conversion (macOS afconvert, subprocess without a shell and with a timeout):
AIFF -> WAV (16-bit PCM); MP3 from the WAV with lameenc; without lameenc an M4A (AAC) with
afconvert instead. Without afconvert (not macOS) the AIFF stays and the result says so.

Mastering source: the 16-bit WAV is already clipped where the float take went over 0 dBFS, so a
third file keeps the take as it was recorded: <name>_float.wav (32-bit float, same sample rate).
It is not in RecordingResult.files (no Save button, no player); RecordingResult.float_wav holds it
and music/mastering.py reads it. Masters (<name>_master.wav, <name>_master_2.wav, ...) are
temporary too and are deleted with the take (discard()).
"""

from __future__ import annotations

import atexit
import glob
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from renardo_loop_agent.music import autoplay, playback, sc_server
from renardo_loop_agent.security.code_guard import check_code
from renardo_loop_agent.security.safe_files import free_stem, inside, sanitize_name

logger = logging.getLogger(__name__)

TEMP_PREFIX = "renardo-loop-agent-recordings-"  # Temp folder of this app process
FLOAT_SUFFIX = "_float.wav"  # 32-bit float copy of the take, the source for mastering
MASTER_SUFFIX = "_master.wav"  # Mastered copy (music/mastering.py); more masters: _master_2.wav, ...
SUFFIXES = (".aiff", ".wav", ".mp3", ".m4a", FLOAT_SUFFIX, MASTER_SUFFIX)  # One recording's files share a free name
TAIL_S = 2.0  # Reverb tail after the last section
LOOP_SECONDS = 30.0  # Default length of a loop take
# Step 75: lengths to choose for a loop take, up to 10 minutes (a 10-min take: ~230 MB float AIFF
# while recording, then ~115 MB 16-bit WAV + ~230 MB float WAV + ~14 MB MP3)
LOOP_LENGTHS_S: tuple[float, ...] = (30.0, 60.0, 120.0, 300.0, 600.0)
MAX_LOOP_SECONDS = max(LOOP_LENGTHS_S)
CONVERT_TIMEOUT_S = 300
FILE_WAIT_S = 5.0  # sclang writes the file asynchronously
STOP_TIMEOUT_S = 10.0  # Wait for the stop script's marker (stopRecording + server.sync done)
POLL_S = 0.25
MARKER_SUFFIX = ".done"  # take.aiff -> take.aiff.done
STARTED_SUFFIX = ".started"  # take.aiff -> take.aiff.started (written by the start script)
START_TIMEOUT_S = 5.0  # Wait for the start script's marker (sclang ran server.record)
MP3_BITRATE = 192
TIMESTAMP_FORMAT = "%Y-%m-%d_%H%M"  # hypnotic_arrangement_2026-11-20_1430

RESTART_HINT = (
    "Run Renardo.start; only once per SuperCollider session; if it ran twice, restart "
    "SuperCollider and the app."
)

NOTHING_PLAYING = "Nothing is playing: start a loop first, then record it."
NO_FILE = (
    "SuperCollider wrote no recording file. The recorder runs in sclang on Renardo's server: make "
    "sure Renardo.start; ran in this SuperCollider session, and look for 'Recording channels' or "
    f"an error in the SuperCollider post window. {RESTART_HINT}"
)
NOT_STARTED = (
    "SuperCollider did not start the recording (no confirmation within "
    f"{START_TIMEOUT_S:.0f} s): sclang never ran the record command. Look in the SuperCollider post "
    "window for 'Loading SynthDef from ...': if it is missing, sclang does not get Renardo's messages "
    "(NetAddr.langPort; must be 57120). After restarting SuperCollider, restart the app too. "
    f"{RESTART_HINT}"
)
# sclang: Renardo's server (the default server if Renardo uses that one)
RENARDO_SERVER_SC = "(Server.named[\\renardo] ?? Server.default)"
SCRIPT_DIR_NAME = "renardo-loop-agent-sc"  # In the system temp folder; sclang reads the files
NOT_FINISHED = (
    "SuperCollider did not finish writing the recording (no confirmation within "
    f"{STOP_TIMEOUT_S:.0f} s after stopRecording). Look for an error in the SuperCollider post window. "
    f"{RESTART_HINT}"
)
EMPTY_RECORDING = (
    "The recording is empty (0 audio frames): SuperCollider recorded nothing. Check that sound was "
    "playing on Renardo's server; the AIFF file is kept."
)
NO_AFCONVERT = "afconvert was not found (it is part of macOS): the recording stays an AIFF file."
NO_LAMEENC = "lameenc is not installed: wrote an M4A (AAC) file instead of MP3."
NO_FLOAT = "Could not keep the 32-bit float take, so mastering is not available for this recording."


class RecordingError(Exception):
    """A recording could not start (server not running, nothing to record, Renardo error)."""


@dataclass
class RecordingResult:
    files: list[Path] = field(default_factory=list)  # WAV and MP3/M4A, or the AIFF
    float_wav: Path | None = None  # 32-bit float WAV of the take (source for mastering), not in `files`
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    cancelled: bool = False  # Stopped early: the files hold the part recorded so far


# ---------------------------------------------------------------- paths

_temp_dir: Path | None = None  # Created on first use; tests replace it


def recordings_dir() -> Path:
    """The temporary recordings folder of this app process (created on first use, removed at
    exit). Never outputs/: a take is kept only when the user saves it."""
    global _temp_dir
    if _temp_dir is None:
        _temp_dir = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))
        atexit.register(cleanup_temp_dir)
        logger.info("Temporary recordings folder: %s", _temp_dir)
    return _temp_dir


def cleanup_temp_dir() -> None:
    """Delete the temporary recordings folder with every take that was not saved (atexit)."""
    global _temp_dir
    folder, _temp_dir = _temp_dir, None
    if folder is not None:
        shutil.rmtree(folder, ignore_errors=True)


def _in_temp_dir(path: Path) -> bool:
    """True if `path` lies inside the temporary recordings folder (the only place discard() and
    cleanup delete files)."""
    if _temp_dir is None:
        return False
    try:
        return path.resolve().is_relative_to(_temp_dir.resolve())
    except OSError:
        return False


def new_recording_path(name: str, directory: Path | None = None) -> Path:
    """A new .aiff path: clean name, inside the folder, no file of this recording exists yet."""
    folder = (directory or recordings_dir()).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stem = free_stem(folder, sanitize_name(name, "recording"), SUFFIXES)
    return inside(folder, f"{stem}.aiff")


def marker_path(aiff_path: Path) -> Path:
    """The file the stop script writes once SuperCollider has closed the AIFF."""
    return aiff_path.with_name(aiff_path.name + MARKER_SUFFIX)


def started_marker_path(aiff_path: Path) -> Path:
    """The file the start script writes once sclang has run server.record."""
    return aiff_path.with_name(aiff_path.name + STARTED_SUFFIX)


def _now() -> datetime:
    """Local time (tests replace it)."""
    return datetime.now()


def timestamped(name: str) -> str:
    """<name>_YYYY-MM-DD_HHMM, so takes are never overwritten and sort by time."""
    return f"{name}_{_now().strftime(TIMESTAMP_FORMAT)}"


def discard(rec: Any) -> list[Path]:
    """Delete the temp files of a finished recording (AIFF, WAV, MP3/M4A, markers); returns the
    deleted paths. A running recording and files outside the temp folder are never touched."""
    done = getattr(rec, "done", None)
    if rec is None or (done is not None and not done.is_set()):
        return []
    path = Path(rec.path)
    candidates = {path.with_name(path.stem + suffix) for suffix in SUFFIXES}
    candidates |= {marker_path(path), started_marker_path(path)}
    # More masters of this take: <stem>_master_2.wav, ... (never another take's <stem>_2_master.wav)
    candidates |= set(path.parent.glob(f"{glob.escape(path.stem)}_master_*.wav"))
    result = getattr(rec, "result", None)
    if result is not None:
        candidates |= {Path(p) for p in result.files}
        if result.float_wav is not None:
            candidates.add(Path(result.float_wav))
    deleted: list[Path] = []
    for candidate in sorted(candidates):
        if candidate.is_file() and _in_temp_dir(candidate):
            try:
                candidate.unlink()
                deleted.append(candidate)
            except OSError:
                logger.exception("Could not delete the temporary recording file %s", candidate)
    return deleted


# ---------------------------------------------------------------- Renardo commands


def sc_string(text: str) -> str:
    """A sclang string literal ("..." with backslash and quote escaped)."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def start_script(path: Path) -> str:
    """sclang code that records Renardo's server to `path` (stereo).

    The only start script: record_loop and record_arrangement both use it (via start_recording).
    node: RootNode(server) is required: without a node, Server.record places the record synth on
    the default server (port 57110, not running with Renardo), so the file is created on Renardo's
    server but never grows past its header (88 bytes). Verified in SuperCollider."""
    target = sc_string(str(path))
    return (
        f"var server = {RENARDO_SERVER_SC};\n"
        "// node: the record synth must run on this server, not on Server.default\n"
        f"server.record({target}, numChannels: 2, node: RootNode(server));\n"
        f'("renardo-loop-agent: recording to " ++ {target}).postln;\n'
        "// Confirmation for the app: sclang ran this script\n"
        f'File.use({sc_string(str(started_marker_path(path)))}, "w", {{ |file| file.write("started") }});\n'
    )


def stop_script(path: Path) -> str:
    """sclang code that stops the recording on Renardo's server and, once the server has closed
    the file (server.sync after stopRecording), writes the marker next to `path`."""
    marker = sc_string(str(marker_path(path)))
    return (
        "fork {\n"
        f"    var server = {RENARDO_SERVER_SC};\n"
        "    server.stopRecording;\n"
        "    server.sync;\n"
        f'    File.use({marker}, "w", {{ |file| file.write("done") }});\n'
        '    "renardo-loop-agent: recording stopped".postln;\n'
        "};\n"
    )


def write_script(code: str, directory: Path | None = None) -> Path:
    """Write sclang code to a new file for Server.loadSynthDef (sclang reads it later)."""
    folder = directory or Path(tempfile.gettempdir()) / SCRIPT_DIR_NAME
    folder.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(suffix=".scd", dir=folder)
    with os.fdopen(handle, "w", encoding="utf-8") as target:
        target.write(code)
    return Path(name)


def run_script(code: str, send: Callable[[str, str | None], str] | None = None) -> str:
    """Let sclang run `code` through Renardo's file loader ('/foxdot', as for SynthDefs)."""
    script = write_script(code)
    return (send or playback.send_app_code)(f"Server.loadSynthDef({str(script)!r})", None)


def wait_for_started(
    path: Path, timeout: float | None = None, sleep: Callable[[float], None] = time.sleep
) -> bool:
    """True once the start script wrote its marker for `path` (sclang ran server.record).
    timeout None: START_TIMEOUT_S, read at call time."""
    marker = started_marker_path(path)
    deadline = time.monotonic() + (START_TIMEOUT_S if timeout is None else timeout)
    while time.monotonic() < deadline:
        if marker.exists():
            return True
        sleep(POLL_S)
    return marker.exists()


def start_recording(path: Path, send: Callable[[str, str | None], str] | None = None) -> None:
    """Start recording Renardo's server to `path` (an app-made path, see above) and wait until
    sclang confirms it. Raises RecordingError (logged) if it could not start."""
    if not sc_server.server_running():
        logger.error("Recording not started: %s", sc_server.SERVER_NOT_RUNNING)
        raise RecordingError(sc_server.SERVER_NOT_RUNNING)
    marker_path(path).unlink(missing_ok=True)  # An old marker would end the wait at once
    started_marker_path(path).unlink(missing_ok=True)
    result = run_script(start_script(path), send)
    if result.startswith("ERROR"):
        logger.error("Recording not started, Renardo answered: %s", result)
        raise RecordingError(result)
    try:
        if not wait_for_started(path):
            logger.error("Recording not started: no confirmation from sclang for %s", path)
            # In case the message arrives late: a stop leaves no recorder running (best effort)
            stop_result = stop_recording(path, send)
            if stop_result.startswith("ERROR"):
                logger.error("Stopping the unconfirmed recording failed: %s", stop_result)
            raise RecordingError(NOT_STARTED)
    finally:
        started_marker_path(path).unlink(missing_ok=True)
    logger.info("Recording started: %s", path)


def stop_recording(path: Path, send: Callable[[str, str | None], str] | None = None) -> str:
    """Stop the recording to `path`; returns the runner's 'OK: ...' or 'ERROR: ...'."""
    return run_script(stop_script(path), send)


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
        sleep(POLL_S)
    return path.exists() and path.stat().st_size > 0


def wait_for_marker(
    path: Path, timeout: float = STOP_TIMEOUT_S, sleep: Callable[[float], None] = time.sleep
) -> bool:
    """True once the stop script wrote the marker for `path` (the AIFF is closed)."""
    marker = marker_path(path)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if marker.exists():
            return True
        sleep(POLL_S)
    return marker.exists()


def wait_until_written(path: Path) -> None:
    """Wait until SuperCollider has closed the AIFF (marker) and its size is stable.
    Raises RecordingError with NOT_FINISHED or NO_FILE; the marker is removed either way."""
    try:
        if not wait_for_marker(path):
            raise RecordingError(NOT_FINISHED if path.exists() else NO_FILE)
        if not wait_for_file(path):
            raise RecordingError(NO_FILE)
    finally:
        marker_path(path).unlink(missing_ok=True)


def wav_frames(wav_path: Path) -> int:
    """Number of audio frames in a WAV (0 if the file cannot be read as WAV)."""
    try:
        with wave.open(str(wav_path), "rb") as source:
            return source.getnframes()
    except (wave.Error, EOFError, OSError):
        return 0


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


def _keep_float_take(afconvert: str, aiff_path: Path, result: RecordingResult) -> Path | None:
    """<name>_float.wav: the AIFF as 32-bit float WAV (keeps the sample rate and peaks above
    0 dBFS). A failure is only a warning: the take itself is fine, only mastering is missing."""
    float_path = aiff_path.with_name(aiff_path.stem + FLOAT_SUFFIX)
    try:
        _afconvert([afconvert, "-f", "WAVE", "-d", "LEF32", str(aiff_path), str(float_path)])
    except (subprocess.SubprocessError, OSError):
        logger.exception("Converting %s to a float WAV failed", aiff_path)
        result.warnings.append(NO_FLOAT)
        float_path.unlink(missing_ok=True)
        return None
    return float_path


def convert(aiff_path: Path) -> RecordingResult:
    """AIFF -> WAV + MP3 (or M4A) + float WAV; without afconvert the AIFF stays (with a warning)."""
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
        logger.exception("Converting %s to WAV failed", aiff_path)
        result.files = [aiff_path]
        result.error = f"Converting to WAV failed: {exc}"
        return result
    if wav_frames(wav_path) == 0:  # Header only: no MP3, keep the AIFF for a look
        logger.error("Recording %s is empty (0 audio frames)", aiff_path)
        wav_path.unlink(missing_ok=True)
        result.files = [aiff_path]
        result.error = EMPTY_RECORDING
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
            logger.exception("Converting %s to M4A failed", wav_path)
            result.warnings.append(f"Converting to M4A failed: {exc}")
    result.float_wav = _keep_float_take(afconvert, aiff_path, result)
    aiff_path.unlink(missing_ok=True)  # The WAVs hold the same audio
    return result


def finish(aiff_path: Path, cancelled: bool, send: Callable[[str, str | None], str] | None = None) -> RecordingResult:
    """Stop the recording, wait until SuperCollider has written the file and convert it; a
    cancelled recording keeps the part recorded so far."""
    stop_result = stop_recording(aiff_path, send)
    if stop_result.startswith("ERROR"):
        logger.error("Stopping the recording %s failed: %s", aiff_path, stop_result)
        return RecordingResult(error=stop_result, cancelled=cancelled)
    try:
        wait_until_written(aiff_path)
    except RecordingError as exc:  # No conversion of a file that is not closed yet
        logger.error("Recording %s failed: %s", aiff_path, exc)
        return RecordingResult(error=str(exc), cancelled=cancelled)
    result = convert(aiff_path)
    result.cancelled = cancelled
    return result


# ---------------------------------------------------------------- recordings

_latest: Recording | None = None  # The process's newest recording (one Renardo runtime)


def latest() -> Recording | None:
    """The newest recording of this process, running or done; a new browser session (reload)
    picks it up, so its result is not lost with the old session state."""
    return _latest


def _remember(recording: Recording) -> None:
    global _latest
    _latest = recording


def forget_latest() -> None:
    """Forget the newest recording (tests)."""
    global _latest
    _latest = None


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
            logger.exception("Recording %s failed", self.path)
            self.result = RecordingResult(
                error=f"Recording failed ({type(exc).__name__}: {exc}). Details are in the terminal.",
                cancelled=cancelled,
            )
        finally:
            if self.result is not None and self.result.error is None:
                logger.info("Recording done: %s", ", ".join(str(p) for p in self.result.files))
            self.done.set()


class CueRecording(Recording):
    """Recording + auto-play of cues (an arrangement or a track): stops TAIL_S after the last
    cue, or at once on cancel()."""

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


ArrangementRecording = CueRecording  # The name from before Step 70


def record_cues(cues: list[autoplay.Cue], name: str, player: autoplay.AutoPlayer | None = None) -> CueRecording:
    """Start recording, then auto-play `cues`; returns at once (see `done`). Raises
    RecordingError if it cannot start. Used by the arrangement and the track (Step 70)."""
    player = player or autoplay.player
    if not cues:
        raise RecordingError(autoplay.NOTHING_TO_PLAY)
    if player.running:
        raise RecordingError(autoplay.ALREADY_RUNNING)
    path = new_recording_path(name)
    start_recording(path)
    recording = CueRecording(path, player)
    error = player.start(cues, on_finish=recording._after_play)
    if error is not None:
        logger.error("Recording stopped, auto-play could not start: %s", error)
        recording._complete(cancelled=True)  # Stops the recording again
        raise RecordingError(error)
    _remember(recording)
    return recording


def record_arrangement(
    state: dict[str, Any], name: str | None = None, player: autoplay.AutoPlayer | None = None
) -> CueRecording:
    """Record the finished sections of an arrangement while auto-playing them (see record_cues)."""
    plan = state.get("plan") or {}
    name = name or timestamped(f"{plan.get('style') or 'arrangement'}_arrangement")
    return record_cues(autoplay.build_cues(state), name, player)


def length_label(seconds: float) -> str:
    """30 -> '30 s', 120 -> '2 min', 90 -> '1:30 min'."""
    total = round(seconds)
    if total < 60:
        return f"{total} s"
    minutes, rest = divmod(total, 60)
    return f"{minutes} min" if not rest else f"{minutes}:{rest:02d} min"


class LoopRecording(Recording):
    """Records the loop that plays now for a fixed time (cancel() stops early)."""

    seconds: float = 0.0  # Length of the take (progress display)
    started: float | None = None  # time.monotonic() at the start

    def elapsed(self) -> float:
        """Seconds recorded so far (at most `seconds`)."""
        if self.started is None:
            return 0.0
        return min(time.monotonic() - self.started, self.seconds)

    def run(self, seconds: float) -> None:
        self.seconds, self.started = seconds, time.monotonic()
        threading.Thread(target=self._record, args=(seconds,), daemon=True).start()

    def _record(self, seconds: float) -> None:
        cancelled = False
        try:
            cancelled = self._cancel.wait(seconds)
        finally:
            self._complete(cancelled)  # Never leaves `done` unset


def record_loop(seconds: float = LOOP_SECONDS, name: str | None = None) -> LoopRecording:
    """Record the loop that is playing for `seconds` (0 < seconds <= MAX_LOOP_SECONDS); returns
    at once (see `done`)."""
    if not 0 < seconds <= MAX_LOOP_SECONDS:
        raise RecordingError(f"A loop take must be longer than 0 s and at most {length_label(MAX_LOOP_SECONDS)}, got {seconds:g} s.")
    code = playback.last_played_code()
    if not code:
        raise RecordingError(NOTHING_PLAYING)
    # Defense in depth, as for auto-play. kick_rule "free": the code may be an arrangement section
    # without a kick; security, player and name checks run all the same.
    check = check_code(code, kick_rule="free")
    if not check.ok:
        raise RecordingError(f"The playing code does not pass the code guard: {check.to_feedback()}")
    path = new_recording_path(name or timestamped("loop"))
    start_recording(path)
    recording = LoopRecording(path)
    _remember(recording)
    recording.run(seconds)
    return recording
