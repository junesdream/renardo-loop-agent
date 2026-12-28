"""Streamlit controls for auto-play and recording (arrangement view and loop view).

The work runs in background threads (autoplay.player, recording.*); the page shows their progress
with a fragment that reruns every second while something runs, then once more for the result.
Errors (SuperCollider not running, afconvert or lameenc missing) are shown as st.error /
st.warning, never as a traceback; unexpected exceptions are logged with their traceback too.
No silent failure: a recording that ends without a result shows an error as well.

Saving: a take lives in a temporary folder (recording.recordings_dir) until the user clicks
"Save WAV…" / "Save MP3…", which opens the native macOS Save dialog (save_dialog.py) and copies
the file to the chosen place. Only the latest take per browser session is kept; a new recording
deletes the older temp files. Without macOS / osascript the buttons fall back to browser downloads.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import streamlit as st

from renardo_loop_agent.music import autoplay, recording
from renardo_loop_agent.music.export import clock
from renardo_loop_agent.ui import mastering as ui_mastering
from renardo_loop_agent.ui import save_dialog

logger = logging.getLogger(__name__)

MIME = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".aiff": "audio/aiff"}
NO_RESULT = "The recording ended without a result. Details are in the terminal."
TEMPORARY_NOTE = "The recording is temporary: it is deleted with the next recording or when the app stops. Save it to keep it."
FALLBACK_NOTE = (
    "The native Save dialog needs macOS (osascript). Download the files in the browser instead; "
    "they go to the browser's download folder."
)
CANCELLED_TEXT = "Not saved (cancelled)."
TRACK_TAKE_KEY = "track_take"  # The recording ui/track.py started (its result is shown there)
LOOP_LENGTH_KEY = "record_loop_seconds"  # Step 75: the chosen length of a loop take


def init_state() -> None:
    defaults: dict[str, Any] = {
        # recording.Recording while it runs and after it is done. A new browser session (reload,
        # app tab reopened) starts with the process's newest recording, so its result stays visible.
        "perf_recording": recording.latest(),
        "perf_error": None,  # Why auto-play / recording could not start
        "perf_save_message": None,  # (kind, text) of the last Save: success / info / error
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _recording_running() -> bool:
    rec = st.session_state.get("perf_recording")
    return rec is not None and not rec.done.is_set()


def busy() -> bool:
    """True while auto-play or a recording runs."""
    return autoplay.player.running or _recording_running()


def start_recording(start: Callable[[], recording.Recording]) -> None:
    """Start a recording with `start`; every failure ends in perf_error (shown as st.error), an
    unexpected one is logged with its traceback as well."""
    # Only the latest take per browser session: the older temp files go now
    old = st.session_state.get("perf_recording")
    if old is not None:
        try:
            recording.discard(old)
        except Exception:  # Cleaning up must never block a new recording
            logger.exception("Could not delete the previous temporary recording")
    st.session_state.perf_save_message = None
    st.session_state.perf_master_message = None
    try:
        st.session_state.perf_recording = start()
        st.session_state.perf_error = None
    except recording.RecordingError as exc:  # Already logged in recording.py
        st.session_state.perf_recording = None  # No player/downloads of an older take
        st.session_state.perf_error = str(exc)
    except Exception as exc:
        logger.exception("Recording could not start")
        st.session_state.perf_recording = None
        st.session_state.perf_error = (
            f"The recording could not start ({type(exc).__name__}: {exc}). Details are in the terminal."
        )


def finished_view(rec: Any, key_prefix: str, style: str | None = None) -> None:
    """The result of a finished recording; an error if there is none (never silent)."""
    if rec.result is None:
        logger.error("Recording %s finished without a result", getattr(rec, "path", "?"))
        st.error(NO_RESULT)
        return
    result_view(rec.result, key_prefix, style)


def _file_reader(path: Path) -> Callable[[], bytes]:
    """Reads the file only when its download button is clicked (large WAVs)."""
    return lambda: path.read_bytes()


def _type_label(path: Path) -> str:
    return path.suffix.lstrip(".").upper()


def save_file(path: Path) -> None:
    """Open the native Save dialog for `path` and remember the outcome for the page."""
    try:
        target = save_dialog.save_as(path)
    except (save_dialog.SaveDialogError, OSError) as exc:  # Logged in save_dialog
        st.session_state.perf_save_message = ("error", f"Saving failed: {exc}")
        return
    except Exception as exc:
        logger.exception("Saving %s failed", path)
        st.session_state.perf_save_message = (
            "error",
            f"Saving failed ({type(exc).__name__}: {exc}). Details are in the terminal.",
        )
        return
    if target is None:
        st.session_state.perf_save_message = ("info", CANCELLED_TEXT)
    else:
        st.session_state.perf_save_message = ("success", f"Saved to {target}")


def save_buttons(files: list[Path], key_prefix: str) -> None:
    """"Save WAV…" / "Save MP3…" (native dialog), or browser downloads without macOS."""
    native = save_dialog.available()
    if not native:
        st.caption(FALLBACK_NOTE)
    columns = st.columns(len(files))
    for column, path in zip(columns, files, strict=True):
        kind = _type_label(path)
        key = f"{key_prefix}_save_{kind.lower()}"
        if native:
            if column.button(f"Save {kind}…", key=key, width="stretch"):
                save_file(path)
        else:
            column.download_button(
                f"Download {kind}",
                data=_file_reader(path),
                file_name=path.name,
                mime=MIME.get(path.suffix, "application/octet-stream"),
                key=f"{key_prefix}_download_{kind.lower()}",
                width="stretch",
            )
    message = st.session_state.get("perf_save_message")
    if message:
        kind, text = message
        {"success": st.success, "info": st.info}.get(kind, st.error)(text)


def result_view(result: recording.RecordingResult | None, key_prefix: str, style: str | None = None) -> None:
    """A player, the Save buttons and the Master section for a finished recording."""
    if result is None:
        return
    if result.error:  # A failed recording: only the error, no player or Save buttons
        st.error(result.error)
        return
    for warning in result.warnings:
        st.warning(warning)
    if result.cancelled and result.files:
        st.info("Stopped early: the files hold the part recorded so far.")
    files = [Path(p) for p in result.files if Path(p).exists()]
    if not files:
        return
    st.audio(files[0].read_bytes(), format=MIME.get(files[0].suffix, "audio/wav"))
    st.caption(TEMPORARY_NOTE)
    save_buttons(files, key_prefix)
    ui_mastering.master_section(result, key_prefix, save_buttons, style)


def _progress() -> None:
    """Auto-play progress (current section, time); reruns the page once everything is done."""
    status = autoplay.player.status()
    if status.running:
        share = min(status.elapsed / status.total, 1.0) if status.total else 0.0
        label = status.label or "Starting ..."
        st.progress(share, text=f"{label} · {clock(status.elapsed)} of {clock(status.total)}")
    elif _recording_running():
        st.caption("Finishing the recording (reverb tail, converting) ...")
    elif st.session_state.get("perf_was_busy"):
        st.session_state.perf_was_busy = False
        st.rerun(scope="app")  # Show the result and enable the buttons again
    if status.error:
        st.error(status.error)


def progress_panel() -> None:
    """The progress, refreshed every second while something runs."""
    if busy():
        st.session_state.perf_was_busy = True
        st.fragment(run_every=1)(_progress)()
    else:
        _progress()


def stop() -> None:
    """Stop auto-play and a running recording (the part recorded so far is kept)."""
    rec = st.session_state.get("perf_recording")
    if rec is not None and not rec.done.is_set():
        rec.cancel()
    autoplay.player.cancel()


def arrangement_controls(values: dict[str, Any]) -> None:
    """Auto-play / Record / Stop for an arrangement with at least one finished section."""
    init_state()
    if not any(values.get("section_codes") or []):
        return
    running = busy()
    with st.container(border=True):
        st.subheader("Perform")
        for note in autoplay.skipped_sections(values):
            st.warning(note)
        columns = st.columns(3)
        if columns[0].button("▶ Auto-play arrangement", key="auto_play", disabled=running):
            st.session_state.perf_error = autoplay.player.start(autoplay.build_cues(values))
            st.session_state.playing = st.session_state.perf_error is None
            st.rerun()
        if columns[1].button("⏺ Record arrangement (WAV + MP3)", key="record_arrangement", disabled=running):
            start_recording(lambda: recording.record_arrangement(values))
            st.rerun()
        if columns[2].button("■ Stop", key="perf_stop", disabled=not running):
            stop()
            st.rerun()
        if st.session_state.perf_error:
            st.error(st.session_state.perf_error)
        progress_panel()
        rec = st.session_state.perf_recording
        if rec is not None and rec.done.is_set():
            finished_view(rec, "arrangement_recording", (values.get("plan") or {}).get("style"))


def loop_controls() -> None:
    """Record the loop that is playing for a chosen length (30 s to 10 min, Step 75). A take of
    the track (Step 70, marked under TRACK_TAKE_KEY) is shown in the Track expander, not here."""
    init_state()
    rec = st.session_state.perf_recording
    if rec is not None and rec is st.session_state.get(TRACK_TAKE_KEY):  # Shown in the Track expander
        rec = None
    running = rec is not None and not rec.done.is_set()
    columns = st.columns([2, 3, 2], vertical_alignment="center")
    seconds = float(
        columns[0].selectbox(
            "Take length",
            recording.LOOP_LENGTHS_S,
            index=recording.LOOP_LENGTHS_S.index(recording.LOOP_SECONDS),
            format_func=recording.length_label,
            key=LOOP_LENGTH_KEY,
            disabled=busy(),
            label_visibility="collapsed",
            help="How long the loop take is",
        )
    )
    if columns[1].button(
        f"⏺ Record loop ({recording.length_label(seconds)})",
        key="record_loop",
        disabled=busy() or not st.session_state.get("playing"),
        help="Play a loop first",
    ):
        start_recording(lambda: recording.record_loop(seconds))
        st.rerun()
    if running and columns[2].button("■ Stop recording", key="record_loop_stop"):
        rec.cancel()
        st.rerun()
    if st.session_state.perf_error:
        st.error(st.session_state.perf_error)
    if running:
        st.session_state.perf_was_busy = True
        st.fragment(run_every=1)(_loop_progress)()
    elif rec is not None and rec.done.is_set():
        finished_view(rec, "loop_recording")


def _loop_progress() -> None:
    rec = st.session_state.get("perf_recording")
    if rec is not None and rec is not st.session_state.get(TRACK_TAKE_KEY) and not rec.done.is_set():
        total = float(getattr(rec, "seconds", 0) or 0)
        elapsed = float(rec.elapsed()) if total and hasattr(rec, "elapsed") else 0.0
        if total:  # Long takes (up to 10 min) show how far they are
            st.progress(min(elapsed / total, 1.0), text=f"Recording the loop · {clock(elapsed)} of {clock(total)}")
        else:
            st.caption("Recording the loop ...")
    elif st.session_state.get("perf_was_busy"):
        st.session_state.perf_was_busy = False
        st.rerun(scope="app")
