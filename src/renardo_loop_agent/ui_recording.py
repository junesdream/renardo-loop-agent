"""Streamlit controls for auto-play and recording (arrangement view and loop view).

The work runs in background threads (autoplay.player, recording.*); the page shows their progress
with a fragment that reruns every second while something runs, then once more for the result.
Errors (SuperCollider not running, afconvert or lameenc missing) are shown as st.error /
st.warning, never as a traceback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from renardo_loop_agent import autoplay, recording
from renardo_loop_agent.export import clock

MIME = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".aiff": "audio/aiff"}


def init_state() -> None:
    defaults: dict[str, Any] = {
        "perf_recording": None,  # recording.Recording while it runs and after it is done
        "perf_error": None,  # Why auto-play / recording could not start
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


def result_view(result: recording.RecordingResult | None, key_prefix: str) -> None:
    """Downloads and a player for the files of a finished recording."""
    if result is None:
        return
    if result.error:  # A failed recording: only the error, no player or downloads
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
    columns = st.columns(len(files))
    for column, path in zip(columns, files, strict=True):
        column.download_button(
            f"Download {path.suffix.lstrip('.').upper()}",
            data=path.read_bytes(),
            file_name=path.name,
            mime=MIME.get(path.suffix, "application/octet-stream"),
            key=f"{key_prefix}_download_{path.suffix.lstrip('.')}",
            width="stretch",
        )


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
            try:
                st.session_state.perf_recording = recording.record_arrangement(values)
                st.session_state.perf_error = None
            except recording.RecordingError as exc:
                st.session_state.perf_recording = None  # No player/downloads of an older take
                st.session_state.perf_error = str(exc)
            st.rerun()
        if columns[2].button("■ Stop", key="perf_stop", disabled=not running):
            stop()
            st.rerun()
        if st.session_state.perf_error:
            st.error(st.session_state.perf_error)
        progress_panel()
        rec = st.session_state.perf_recording
        if rec is not None and rec.done.is_set():
            result_view(rec.result, "arrangement_recording")


def loop_controls() -> None:
    """Record the loop that is playing for 30 seconds."""
    init_state()
    rec = st.session_state.perf_recording
    running = _recording_running()
    columns = st.columns(2)
    seconds = int(recording.LOOP_SECONDS)
    if columns[0].button(
        f"⏺ Record loop ({seconds} s)",
        key="record_loop",
        disabled=running or not st.session_state.get("playing"),
        help="Play a loop first",
    ):
        try:
            st.session_state.perf_recording = recording.record_loop(recording.LOOP_SECONDS)
            st.session_state.perf_error = None
        except recording.RecordingError as exc:
            st.session_state.perf_recording = None  # No player/downloads of an older take
            st.session_state.perf_error = str(exc)
        st.rerun()
    if running and columns[1].button("■ Stop recording", key="record_loop_stop"):
        rec.cancel()
        st.rerun()
    if st.session_state.perf_error:
        st.error(st.session_state.perf_error)
    if running:
        st.session_state.perf_was_busy = True
        st.fragment(run_every=1)(_loop_progress)()
    elif rec is not None and rec.done.is_set():
        result_view(rec.result, "loop_recording")


def _loop_progress() -> None:
    if _recording_running():
        st.caption("Recording the loop ...")
    elif st.session_state.get("perf_was_busy"):
        st.session_state.perf_was_busy = False
        st.rerun(scope="app")
