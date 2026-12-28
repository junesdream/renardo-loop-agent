"""Streamlit view of the track from kept loops (Step 70): the expander "🎼 Track" in loop mode.

The logic is in music/track.py; playing and recording reuse auto-play (autoplay.player) and the
recording helpers of ui/recording.py, so "■ Stop playback" in the control bar stops the track too
(ui_recording.stop cancels auto-play and a running recording).

Order, lengths and removed loops live in st.session_state per open session (thread_id); the loops
themselves are read from the long-term memory on every rerun, so a loop kept a moment ago is
appended at once and a reopened session shows its kept loops again.

Step 71: ▶ Play per loop (agent.play_code at the track tempo, so ■ Stop playback stops it) and a
code editor per loop (Save after the code guard, Reset to the kept code). Widget keys come from the
loop's origin (TrackLoop.key), so they stay with the loop when it moves or is edited. Save and
Reset run as on_click callbacks: only there may they set the editor's text before it is drawn.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.music import autoplay, playback, recording, tempo, track
from renardo_loop_agent.music.arrangement import BAR_STEP
from renardo_loop_agent.music.export import clock
from renardo_loop_agent.ui import playback as ui_playback
from renardo_loop_agent.ui import recording as ui_recording

logger = logging.getLogger(__name__)

STATE_KEY = "track_state"
LOAD_ERROR = "The kept loops could not be loaded. Details are in the terminal."
EDITED_MARK = "✎ edited"
UNSAVED_NOTE = "Unsaved changes: the track plays the saved code until you click Save."
# Code in the editors in a monospace font (the containers get the class st-key-<key>)
EDITOR_CSS = '<style>[class*="st-key-track_editor_"] textarea { font-family: monospace; }</style>'


def _state(thread_id: str) -> dict[str, Any]:
    """The track of `thread_id`; a new one when another session is open."""
    state = st.session_state.get(STATE_KEY)
    if not state or state.get("thread") != thread_id or "errors" not in state:  # "errors": since Step 71
        # removed: origins of loops taken out; errors: TrackLoop.key -> message shown at its block
        state = {"thread": thread_id, "items": [], "removed": set(), "errors": {}}
        st.session_state[STATE_KEY] = state
    return state


def _default_bpm(loop_tempo: dict[str, Any] | None) -> int:
    return tempo.tempo_bpm(loop_tempo) or tempo.DEFAULT_BPM


def _code_key(item: track.TrackLoop) -> str:
    return f"track_code_{item.key}"


def _save(state: dict[str, Any], origin: str) -> None:
    """on_click of Save: store the editor's code if it passes the code guard."""
    index = track.index_of(state["items"], origin)
    if index is None:
        return
    item = state["items"][index]
    items, error = track.edit(state["items"], index, st.session_state.get(_code_key(item), item.code))
    if error is not None:
        state["errors"][item.key] = f"Not saved: {error}"
        return
    state["items"] = items
    state["errors"].pop(item.key, None)
    st.session_state[_code_key(item)] = items[index].code  # Without tempo lines, as saved


def _reset(state: dict[str, Any], origin: str) -> None:
    """on_click of Reset: back to the code that was kept."""
    index = track.index_of(state["items"], origin)
    if index is None:
        return
    item = state["items"][index]
    state["items"] = track.reset(state["items"], index)
    state["errors"].pop(item.key, None)
    st.session_state[_code_key(item)] = item.origin


def _play_one(state: dict[str, Any], item: track.TrackLoop, bpm: int) -> None:
    """Play only this loop at the track tempo, the way ▶ Play in the app does (code guard first)."""
    result = agent.play_code(item.code, kick_rule="free", bpm=bpm)
    if agent.is_error(result):  # e.g. SuperCollider not running
        state["errors"][item.key] = result
        return
    state["errors"].pop(item.key, None)
    st.session_state.playing = True
    st.session_state.play_error = None
    ui_playback.mark_played()  # ■ Stop playback in the control bar stops it


def _editor(state: dict[str, Any], item: track.TrackLoop, running: bool) -> None:
    """The loop's code in a text area with Save / Reset."""
    key = _code_key(item)
    if key not in st.session_state:  # Set once; afterwards only the user, Save and Reset change it
        st.session_state[key] = item.code
    with st.container(key=f"track_editor_{item.key}"):
        lines = st.session_state[key].count("\n") + 1
        st.text_area(
            "Code", key=key, height=max(120, min(400, 24 * lines + 40)), label_visibility="collapsed", disabled=running
        )
    if st.session_state[key] != item.code:
        st.caption(UNSAVED_NOTE)
    columns = st.columns(2)
    columns[0].button(
        "Save", key=f"track_save_{item.key}", on_click=_save, args=(state, item.origin), disabled=running, width="stretch"
    )
    columns[1].button(
        "Reset",
        key=f"track_reset_{item.key}",
        on_click=_reset,
        args=(state, item.origin),
        disabled=running or not item.edited,
        help="Back to the code you kept",
        width="stretch",
    )


def _loop_row(state: dict[str, Any], index: int, running: bool, bpm: int) -> None:
    """One loop: title, length in bars, ▶ Play, ↑ / ↓ / ✕, an error and the code editor."""
    items: list[track.TrackLoop] = state["items"]
    item = items[index]
    with st.container(border=True):
        columns = st.columns([4, 2, 2, 1, 1, 1], vertical_alignment="center")
        mark = f" · {EDITED_MARK}" if item.edited else ""
        columns[0].markdown(f"**{index + 1}.** {item.title or 'Loop'}{mark}")
        bars = columns[1].number_input(
            "Bars",
            min_value=track.MIN_BARS,
            max_value=track.MAX_BARS,
            step=BAR_STEP,
            value=item.bars,
            key=f"track_bars_{item.key}",
            disabled=running,
            help="Length of this loop in the track (4/4 bars)",
        )
        if bars != item.bars:
            state["items"] = track.set_bars(items, index, bars)
        if columns[2].button("▶ Play", key=f"track_play_one_{item.key}", disabled=running, help="Play only this loop"):
            _play_one(state, state["items"][index], bpm)
            st.rerun()
        if columns[3].button("↑", key=f"track_up_{item.key}", disabled=running or index == 0, help="Move up"):
            state["items"] = track.move(state["items"], index, -1)
            st.rerun()
        if columns[4].button("↓", key=f"track_down_{item.key}", disabled=running or index == len(items) - 1, help="Move down"):
            state["items"] = track.move(state["items"], index, 1)
            st.rerun()
        if columns[5].button("✕", key=f"track_remove_{item.key}", disabled=running, help="Remove from the track"):
            state["items"] = track.remove(state["items"], index)
            state["removed"].add(item.origin)
            st.rerun()
        error = state["errors"].get(item.key)
        if error:
            st.error(error)
        with st.expander("Code", expanded=bool(error)):
            _editor(state, item, running)


def _play(items: list[track.TrackLoop], bpm: int) -> None:
    cues = track.track_cues(items, bpm, playback.last_played_code())
    st.session_state.perf_error = autoplay.player.start(cues)
    if st.session_state.perf_error is None:
        st.session_state.playing = True
        ui_playback.mark_played()  # The control bar (■ Stop playback) stays visible


def _record(items: list[track.TrackLoop], bpm: int) -> None:
    previous = playback.last_played_code()
    ui_recording.start_recording(
        lambda: recording.record_cues(track.track_cues(items, bpm, previous), recording.timestamped("track"))
    )
    if st.session_state.perf_recording is not None:
        st.session_state[ui_recording.TRACK_TAKE_KEY] = st.session_state.perf_recording  # Shown here
        st.session_state.playing = True
        ui_playback.mark_played()


def _controls(items: list[track.TrackLoop], bpm: int, running: bool) -> None:
    """▶ Play / ⏺ Record / Download .py, the progress and the result of a track recording."""
    for note in track.skipped_loops(items):
        st.warning(note)
    bars = track.total_bars(items)
    st.caption(f"{bars} bars · {clock(track.track_seconds(items, bpm))} at {bpm} BPM")
    note = track.length_note(items, bpm)
    if note:
        st.info(note)
    nothing = bars == 0
    columns = st.columns(3)
    if columns[0].button("▶ Play track", key="track_play", disabled=running or nothing, width="stretch"):
        _play(items, bpm)
        st.rerun()
    if columns[1].button("⏺ Record track (WAV + MP3)", key="track_record", disabled=running or nothing, width="stretch"):
        _record(items, bpm)
        st.rerun()
    columns[2].download_button(
        "Download .py",
        data=track.build_track_py(items, bpm),
        file_name=f"track_{bpm}bpm.py",
        mime="text/x-python",
        key="track_export_py",
        disabled=nothing,
        width="stretch",
    )
    if st.session_state.perf_error:
        st.error(st.session_state.perf_error)
    ui_recording.progress_panel()
    rec = st.session_state.perf_recording
    if rec is not None and rec is st.session_state.get(ui_recording.TRACK_TAKE_KEY) and rec.done.is_set():
        ui_recording.finished_view(rec, "track_recording")


def track_section(session: Any, loop_tempo: dict[str, Any] | None) -> None:
    """The "🎼 Track" expander of the open loop-mode session; nothing before a loop is kept."""
    if session is None:
        return
    ui_recording.init_state()
    thread_id = str(session.config["configurable"]["thread_id"])
    try:
        kept = track.session_loops(
            thread_id, getattr(session, "db_path", None), user_id=getattr(session, "user_id", None)
        )
    except Exception:
        logger.exception("Loading the kept loops of %s failed", thread_id)
        st.warning(LOAD_ERROR)
        return
    state = _state(thread_id)
    state["items"] = track.sync(state["items"], kept, state["removed"])
    if not kept:
        return
    running = ui_recording.busy()
    count = len(state["items"])
    with st.expander(f"🎼 Track ({count} loop{'' if count == 1 else 's'})", expanded=running):
        st.caption("Your kept loops, played from top to bottom. Each loop switches at a bar boundary.")
        if state["removed"] and st.button("Restore removed loops", key="track_restore", disabled=running):
            state["removed"] = set()
            st.rerun()
        bpm = int(
            st.number_input(
                "Track tempo (BPM)",
                min_value=tempo.MIN_BPM,
                max_value=tempo.MAX_BPM,
                value=_default_bpm(loop_tempo),
                key=f"track_bpm_{thread_id}",
                disabled=running,
            )
        )
        st.markdown(EDITOR_CSS, unsafe_allow_html=True)
        for index in range(len(state["items"])):
            _loop_row(state, index, running, bpm)
        _controls(state["items"], bpm, running)
